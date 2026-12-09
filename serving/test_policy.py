#!/usr/bin/env python3
"""serving/policy.py 的檢查（不用 Ray、不用 GPU，< 1 秒）。用法：python serving/test_policy.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from policy import BLOCK, HeteroPolicy, TypeProfile, block_hashes  # noqa: E402

PROF = {"small": TypeProfile(prefill_tps=12000, budget_tokens=10000), "big": TypeProfile(prefill_tps=45000, budget_tokens=40000)}
X = {"small": {"256": 1.0, "3072": 0.0}, "big": {"256": 0.0, "3072": 1.0}}
OUT = {256: 64, 3072: 64}


def pol(**kw):
    p = HeteroPolicy(X, [256, 3072], PROF, OUT, rng=random.Random(1), **kw)
    p.set_replicas({"s1": "small", "s2": "small", "b1": "big"})
    return p


# 1. 靜態分流：短 → small、長 → big
p = pol(spill=False)
assert all(p.rep[p.choose(256)] == "small" for _ in range(200)) and all(p.choose(3072) == "b1" for _ in range(50))

# 2. 2.2 的例子：A 有 1 筆 3000-token、B 有 2 筆 128-token，P2C 要選 B（只看請求數會選 A）
p = pol(spill=False)
p.on_routed("a", "s1", 3000)
p.on_routed("b", "s2", 128)
p.on_routed("c", "s2", 128)
assert all(p.choose(256) == "s2" for _ in range(50))

# 3. 2.1 溢流：small 池 > hi、big 池 < lo → 短請求改送 big；條件不成立就立刻回到隔離（HackMD，沒有遲滯）
p = pol(hi=0.8, lo=0.4)
for k in range(2):
    p.on_routed(f"f{k}", f"s{k + 1}", 8500)  # 每張 8564/10000 = 0.86 > 0.8
assert p.choose(256) == "b1" and p.stats["spill"] == 1
p.on_done("f1")
p.on_routed("g", "s2", 7000)  # small 池 = (8564 + 7064) / 20000 = 0.78 ≤ 0.8 → 立刻停止溢流
assert p.rep[p.choose(256)] == "small"
p = pol(hi=0.8, lo=0.4)
p.observe_metrics("s1", 0.5, 0, waiting=5)  # 正向溢流只看 > hi，小卡有 waiting 不算
assert all(p.rep[p.choose(256)] == "small" for _ in range(20))

# 4. 截止時間：big 池擁擠時，長請求不能倒進 TTFT 一定超標的 small（預估 3072 / 12000 = 0.256 s + 前面排的）
x2 = {"small": {"256": 1.0, "3072": 0.0}, "big": {"256": 0.0, "3072": 1.0}}
p = HeteroPolicy(x2, [256, 3072], PROF, OUT, hi=0.8, lo=0.4, deadline=0.5, rng=random.Random(2))
p.set_replicas({"s1": "small", "s2": "small", "b1": "big"})
p.on_routed("big0", "b1", 34000)  # big 池 0.85 > 0.8
p.on_routed("q1", "s1", 3000)  # s1 已排 3000 token：(3000 + 3072) / 12000 = 0.51 s > 0.5
p.on_routed("q2", "s2", 3000)
assert p.choose(3072) == "b1" and p.stats["deadline_block"] == 1  # 不溢流，留在 big（ok 但慢）
p.on_done("q2")  # s2 空了：3072 / 12000 = 0.256 s ≤ 0.5 → 可以溢流到 s2
assert p.choose(3072) == "s2"

# 5. 2.4 預算閘門：池滿了回傳 None，有請求完成後就能選
p = pol(spill=False)
p.on_routed("h1", "s1", 9900)
p.on_routed("h2", "s2", 9900)
assert p.choose(256) is None
p.on_done("h1")
assert p.choose(256) == "s1"

# 6. 多路由器：快照 + 快照之後自己的變動
p = pol(spill=False)
p.on_routed("m1", "s1", 1000, t=1.0)
p.observe("s1", tokens=5000, prefill=4000, seqs=3, t=2.0)  # 別的路由器也送了，replica 回報 3 筆
p.on_routed("m2", "s1", 500, t=3.0)
assert p.load["s1"].tokens == 5000 + 564 and p.load["s1"].seqs == 4
p.observe("s1", tokens=6000, prefill=4500, seqs=4, t=3.5)  # 新快照已含 m2
assert p.load["s1"].tokens == 6000 and p.load["s1"].since == []
p.on_done("m1", t=4.0)
assert p.load["s1"].tokens == 6000 - 1064 and p.load["s1"].seqs == 3
# 7. D20 的分桶邊界：1100 → 1536、2100 → 3072（對到最近的代表值會是 768、1536）
q = HeteroPolicy({"small": {"256": 1.0, "768": 1.0, "1536": 1.0, "3072": 1.0}}, [256, 768, 1536, 3072], PROF,
                 {}, upper=[512, 1024, 2048, 4096])
assert [q.bucket(v) for v in (100, 512, 513, 1100, 2048, 2100, 9000)] == [256, 256, 768, 1536, 1536, 3072, 3072]

# 8. 2.1 反向填補看即時 KV：big 池有 waiting（積壓）、small 池 < lo，但剩餘 KV 放不下 → 不填補
p = pol(hi=0.8, lo=0.4)
p.observe_metrics("b1", 0.5, 0, waiting=3)
for r in ("s1", "s2"):
    p.observe_metrics(r, 0.9, 0, kv_tokens=10000)  # 剩 1000 token < 3072 + 64
assert p.choose(3072) == "b1" and p.stats["kv_block"] == 1 and p.stats["spill"] == 0
p.observe_metrics("s2", 0.2, 0, kv_tokens=10000)  # 剩 8000
assert p.choose(3072) == "s2" and p.stats["spill"] == 1

# 9. 2.3 情境 A：s1 有這段前綴 → 選 s1；s1 排太多（負載 > 省下的重算）時溢到同池 s2
blk = block_hashes(list(range(1024)))  # 64 塊
p = pol(spill=False)
p.on_routed("w", "s1", 1024, blocks=blk)
p.on_done("w")
blk2 = block_hashes(list(range(1040)))  # 前 64 塊一樣
assert p.cached("s1", blk2) == 1024 and p.cached("s2", blk2) == 0
assert all(p.choose(1040, blocks=blk2) == "s1" for _ in range(30))
p.on_routed("x", "s1", 3000)  # score(s1) = 3000 − 1024 + 64 > score(s2) = 0
assert all(p.choose(1040, blocks=blk2) == "s2" for _ in range(30))
# LRU：small 的容量 = 10000 / 16 = 625 塊；再寫 600 塊別的，最舊的 39 塊（blk 的尾巴）被淘汰，前綴的頭還在
p.on_routed("y", "s1", 9600, blocks=block_hashes(list(range(10 ** 6, 10 ** 6 + 9600))))
assert p.cached("s1", blk) == (64 - 39) * BLOCK

# 10. 2.3 情境 B：前綴在 s1（慢卡），這輪長到主卡型是 big
blk = block_hashes(list(range(3000)))
p = pol(spill=False)
p.on_routed("t1", "s1", 2900, blocks=block_hashes(list(range(2900))))
p.on_done("t1")
# L_cached = 181 × 16 = 2896，ΔL = 104：stay = 104 / 12000 = 0.009 s < migrate = 3000 / 45000 = 0.067 s → 留守
assert p.choose(3000, blocks=blk) == "s1" and p.stats["sticky"] == 1
p.on_routed("q", "s1", 2000)  # s1 排了 2000 token：stay = 0.167 + 0.009 > 0.067 → 遷移
assert p.choose(3000, blocks=blk) == "b1" and p.stats["migrate"] == 1
p.on_done("q")
p.observe_metrics("s1", 0.8, 0)  # kv_usage ≥ 75% → 不黏滯
assert p.choose(3000, blocks=blk) == "b1" and p.stats["migrate"] == 2
q = pol(spill=False, sticky=False)  # 關掉時同樣的請求一律遷移，但仍記成 migrate（比較時用同一個定義挑）
q.on_routed("t1", "s1", 2900, blocks=block_hashes(list(range(2900))))
q.on_done("t1")
assert q.choose(3000, blocks=blk) == "b1" and q.stats == {**q.stats, "sticky": 0, "migrate": 1}

# 11. 2.4：preemption 增加 → 該卡型的預算 × 0.9（第一次讀到只當基準）
p = pol(spill=False)
p.observe_metrics("s1", 0.5, 3)
p.observe_metrics("s1", 0.5, 3)
assert p.budget("s1") == 10000
p.observe_metrics("s1", 0.6, 5)
assert p.budget("s1") == p.budget("s2") == 9000 and p.budget("b1") == 40000 and p.stats["budget_cut"] == 1
# 12. 審查（12-10）：遷移過一次之後，後續輪次留在 4090（HackMD「後續輪次切換至 4090 池接手」），不再回 5060、也不再標成 B
p = pol(spill=False)
p.on_routed("t1", "s1", 688, blocks=block_hashes(list(range(688))))
p.on_done("t1")
p.on_routed("t2", "b1", 1200, blocks=block_hashes(list(range(1200))))  # 上一輪遷移到 b1
p.on_done("t2")
before = dict(p.stats)
assert p.choose(3000, blocks=block_hashes(list(range(1300)))) == "b1" and p.stats == before
# 13. 2.4 閘門也看 /metrics 的 kv_usage：預算還沒滿、但 vLLM 回報 KV 已用 80% → 不收（空的卡照收）
p = pol(spill=False)
p.on_routed("k1", "s1", 1000)
p.on_routed("k2", "s2", 1000)
p.observe_metrics("s1", 0.8, 0)
assert all(p.choose(256) == "s2" for _ in range(20))
p.observe_metrics("s2", 0.8, 0)
assert p.choose(256) is None
p.on_done("k1")
assert p.choose(256) == "s1"
# 14. 前綴一樣長（共用的 system prompt）時，兩台都會被挑到
p = pol(spill=False)
sp = block_hashes(list(range(512)))
p.on_routed("a", "s1", 512, blocks=sp)
p.on_routed("b", "s2", 512, blocks=sp)
p.on_done("a")
p.on_done("b")
assert {p.choose(600, blocks=block_hashes(list(range(600)))) for _ in range(40)} == {"s1", "s2"}
print("OK  (靜態分流、token 級 P2C、溢流（立即恢復隔離）、截止時間檢查、預算閘門、快照 + 自己的差額、D20 分桶、"
      "反向填補的 KV 檢查、2.3 情境 A/B、LRU、preemption 回饋、遷移後留在 4090、閘門看 kv_usage、前綴並列)")
