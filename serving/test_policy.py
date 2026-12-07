#!/usr/bin/env python3
"""serving/policy.py 的檢查（不用 Ray、不用 GPU，< 1 秒）。用法：python serving/test_policy.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from policy import HeteroPolicy, TypeProfile  # noqa: E402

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

# 3. 2.1 溢流與遲滯：small 池 > hi、big 池 < lo → 短請求改送 big；降到 (hi+lo)/2 與 hi 之間仍溢流，低於才停
p = pol(hi=0.8, lo=0.4)
for k in range(2):
    p.on_routed(f"f{k}", f"s{k + 1}", 8500)  # 每張 8564/10000 = 0.86 > 0.8
assert p.choose(256) == "b1" and p.stats["spill"] == 1
p.on_done("f0")  # small 池 = 8564 / 20000 = 0.43：低於 0.6 → 停止溢流
assert p.rep[p.choose(256)] == "small"
p = pol(hi=0.8, lo=0.4)
p.on_routed("f0", "s1", 8500)
p.on_routed("f1", "s2", 8500)
p.choose(256)  # 開始溢流
p.on_done("f1")
p.on_routed("g", "s2", 4000)  # small 池 = (8564 + 4064) / 20000 = 0.63：在 0.6–0.8 之間，遲滯 → 繼續溢流
assert p.choose(256) == "b1"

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
print("OK  (靜態分流、token 級 P2C、溢流與遲滯、截止時間檢查、預算閘門、快照 + 自己的差額、D20 分桶)")
