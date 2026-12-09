# 現況：HackMD 12/06 計畫對照 repo（2026-12-10）

照 HackMD「12/06 筆記：實作與實驗計畫書」的順序。✅ 做完、🟡 程式好了、要在叢集上跑、⬜ 還沒做。
HackMD 最後修改 2026-12-06 22:36（+08，2026-12-10 核對，之後沒有改）；12-10 逐條對照程式，補齊 2.3、2.4 的 /metrics、
2.1 的反向填補條件與 `ray.nodes()` 卡型、1.3 的 PrefixCacheAffinityRouter 對照組，實驗指令改成 HackMD 指定的組合（見下）。
數字只來自叢集上的實測；本機模擬器（`serving/fake_vllm.py`）的結果只用來檢查程式，不當數據。

## 第一階段：靜態線性規劃分流

| HackMD | 狀態 | 在哪裡 / 怎麼跑 |
|---|---|---|
| 1.1 單卡在 SLO 下的容量 $C_{g,i}$（B1–B4、Strict / Relaxed） | 🟡 | `profiling/capacity.py`：往上找到不合格、再補到 5% 以內；兩個 SLO 共用同一批量測；p95 附信賴區間；積壓變大也算不合格（`analysis/estimate.py` D18–D20）。叢集上：`MODE=capacity scripts/profile_incluster.sh`（指令見下）。本機模擬器上收斂正確。**量之前已公布預測**：用 11/24 掃描校準的 vLLM 步進模型（`docs/twin.md` 第 5 節）；回放 12/03 的真實多卡結果，每個分桶的 p95 誤差中位數約 1.2 倍，但離 SLO 門檻 10% 內的判定不可靠。 |
| 1.1 的前置：吞吐量 ν | ✅ | 兩種卡、15 類都量到飽和（`results/profiling/20261125t12*`）。4090 / 5060 = 3.4–4.1 倍，**不**隨長度變大。 |
| 1.2 LP（不退回） | ✅ | `analysis/upper_bound.solve`；`analysis/fleet_plan.py --capacity ... --slo strict` 由 $C$ 產生分流計畫，並記錄比較優勢的順序、是不是單一長度門檻。 |
| 1.2 LP（含退回，三向分流） | ✅ | `upper_bound.solve_admission`（HackMD 的目標：收下的請求數；或 token 數）與 `fair_admission`（每類退回同樣比例，不犧牲長請求）。HackMD 對退回有疑問，所以兩種都做成選項。 |
| 1.3 對照組：RR、Ray Serve Default（P2C、PrefixCacheAffinityRouter）、LP 門檻、LP 門檻 + 退回；LP 兩種都「同卡型內遍歷 RR 與 Ray 內建」 | 🟡 | `profiling/fleet.py`：`rr`、`p2c`、`prefix`（照 Ray 2.60 `PrefixCacheAffinityRouter` 的預設：命中率 ≥ 10% 送命中最長的、否則送記錄最少的，再選佇列最短的）、`lp` 與 `lp_admit`，同卡型內 `--intra random / rr / p2c / prefix`。`fleet_compare.sh` 的名稱：`lp_rr`、`lp_p2c`、`lp_prefix`、`lp_admit_rr`、`lp_admit_p2c`、`lp_admit_prefix`。Ray 內建的其他路由器見第二階段 2.0。 |
| 1.3 卡數配置 1/12、3/12、3/6、1/4 | ⬜ | 要 13–15 個節點；`scripts/fleet_compare.sh` 的 `NODES_5060`、`NODES_4090` 給節點即可。 |
| 1.3 負載 50 / 80 / 100 / 120 / 150 % | 🟡 | `LOADS=0.5,0.8,1,1.2,1.5 scripts/fleet_compare.sh`（速率 = 比例 × LP 的 $\Lambda_{\max}$）。 |
| 1.3 指標：goodput、token goodput、SLO 達成率、p50/p95/p99 | ✅ | `analysis/fleet_report.py --hackmd 0.5,0.05`（整體 p50/p95/p99、每個分桶的 p95 與判定；`rate_real` = 實際送出的速率）。 |

**已經有的多卡結果（12/03，2 × 5060 + 1 × 4090，LP 用 ν 解、只跑一次）用 HackMD 的 SLO 重算**：

| 策略 | goodput 速率，Strict（0.5 s / 50 ms） | Relaxed（1.5 s / 100 ms） |
|---|---|---|
| RR | 12 | 12 |
| weighted（依速度加權） | 18 | 36 |
| P2C（即時請求數） | 18 | 36 |
| LP | **30** | 36 |

（判定照 `estimate.py` D18：去掉前 30 秒、p95、積壓不能一直變大。）
Strict 下 weighted 在 24 req/s 不合格，只因為 3072 分桶的 **TTFT p95**（0.547 s > 0.5 s；不是 TPOT）。
ν 解的 LP 把 128、512、2048、3072 全部送 4090，5060 只收 70% 的 1024，所以它同時做了「長請求不進慢卡」與「每張 5060 只收一類、不混合」兩件事，這次的資料分不開。
吞吐量上兩種卡的比值跟長度無關，SLO 下卻有關：`docs/model.md` 10.2 用「慢卡的無負載延遲逼近截止時間」解釋，10.3 寫了量 $C$ 之前的預測 S1、S1b、S2、S3。
**這是看過資料後的重算，只是假說的來源；S3 要用新的實驗確認。**

## 第二階段：Ray Serve 路由器的延伸

| HackMD | 狀態 | 在哪裡 |
|---|---|---|
| 2.0 內建 P2C 與其他內建路由器 | ✅ 調查 | Ray 2.60 內建：`PowerOfTwoChoicesRequestRouter`（預設）、`PrefixCacheAffinityRouter`、`KVAwareRouter`（ray.llm，NVIDIA Dynamo：KV 重疊 + token 負載，還會把選擇廣播給其他 ingress）、`CapacityQueueRouter`（experimental，集中式容量佇列）、`ConsistentHashRouter`、`RoundRobinRouter`。**2.2 與 2.3 情境 A 在同質卡上已經內建**，所以我們只做異質卡才有的部分，內建的當對照組。 |
| 2.1 分池隔離 + 條件式跨池溢流 | ✅ 程式、🟡 實驗 | `serving/policy.py`：正向溢流 = 5060 池 > 80% 且 4090 池 < 40%；反向填補 = 4090 池積壓（> 80% 或 vLLM 有 waiting）且 5060 池 < 40%，**而且目標 5060 的即時剩餘 KV（/metrics）放得下這筆**；條件每筆重判，不成立立刻恢復隔離（12-10 拿掉了遲滯）。卡型：replica metadata，或 `type_resource` 由 `ray.nodes()` 的自訂 resource 對 `node_id`（HackMD 的作法）。可選的截止時間檢查（`--deadline`，HackMD 沒有，預設關）。 |
| 2.2 同卡型池內的 token 級 P2C | ✅ 程式、🟡 實驗 | `serving/policy.py`，HackMD 的 Load = prefill token + α × 請求數。 |
| 2.3 情境 A（同池：快取 vs 負載） | ✅ 程式、🟡 實驗 | `serving/policy.py`：每台一個前綴 LRU（16 token 一塊、鏈式雜湊、容量 = 該卡 KV token 數，4090 大 5060 小），`on_routed` 時寫入；P2C 的兩個候選 = 快取最長的那台 + 隨機另一台，比 EffectiveLoad = prefill − $L_{\text{cached}}$ + α × 請求數。 |
| 2.3 情境 B（5060 留守 vs 搬到 4090） | ✅ 程式、🟡 實驗 | `serving/policy.py`：HackMD 的 $\text{Cost}_{\text{stay}}$ / $\text{Cost}_{\text{migrate}}$，kv_usage < 75% 且剩餘 KV ≥ ΔL + 預估輸出才留守；遷移過一次後 4090 有了快取，後續輪次留在 4090（HackMD「後續輪次切換至 4090 池接手」）。負載：ShareGPT（HackMD 列的 `ShareGPT_Vicuna_unfiltered`，`scripts/fetch_sharegpt.sh` 驗 sha256）→ `profiling/sharegpt_sessions.json`（3000 個對話、平均 4.6 輪，`analysis/sharegpt_sessions.py`）；`fleet.py --sessions`：下一輪帶 vLLM 真的生成的回答，前綴快取跟真的聊天一樣命中；閉迴路（等到回答才問下一句），所以實際速率低於名目、越慢的策略收到越少（報表的 `rate_real`），量測前先暖身 60 秒。 |
| 2.4 token 預算閘門（不退回、在路由器排隊） | ✅ 程式、🟡 實驗 | `serving/policy.py`；`fleet.py` 用 asyncio 等完成；Ray Serve 版等完成事件（最多 50 ms）再回傳空清單讓 Ray 重試。**背景輪詢 /metrics**（`fleet.py --poll 0.5`）：閘門也看 `kv_cache_usage_perc`（≥ 75% 或剩餘 KV 放不下就不收）；`num_preemptions_total` 增加 → 該卡型預算 × 0.9。**跟 HackMD 不同的地方**：(1) 預算預設 = KV 的 75%，HackMD 要用第一階段的「甜蜜點」，1.1 量完後用 `--profile` 換；(2) Ray 版要 replica 在 `record_routing_stats` 回報 kv_usage 等值，Ray Serve LLM 的 `LLMServer` 不回報（它回傳 KV events 端點），所以 Ray 版目前沒有 /metrics 回饋，只用路由器自己的 in-flight 估（Ray 版本來就卡在跨節點網路，見下）。 |
| 多個路由器（多個 ingress replica）時的狀態 | ✅ 程式、✅ 模擬、⬜ 叢集 | HackMD 2.2 / 2.4 的計數是每個路由器自己的，多個路由器時每個只看得到自己送的。`policy.observe` 把 replica 回報的快照加上快照之後自己的變動：**選哪一台**的估計準了，但模擬顯示**閘門**仍會超收（羊群效應），多路由器的閘門要集中協調（`docs/router.md` 11.1）。 |

同一份策略（`serving/policy.py`）有兩個入口：負載產生器當路由器（`fleet.py --policy hetero`，現在就能在叢集上跑），
與 Ray Serve 的 `serving/hetero_router.py`（Ray 跨節點修好後用）。後者在本機 Ray Serve 上有端對端檢查（`serving/test_hetero_router.py`）。

## 卡住的事

1. **Ray Serve 跨節點**：節點位址是 WireGuard、星狀繞經 AWS（節點間 135 ms），跨節點 pod IP 不通（`research/env_check.md`）。
   HackMD 1.3 要「相同的 Ray Serve 部署架構」、第二階段全在 Ray Serve 裡。現在的替代：`fleet.py` 當路由器（hostNetwork、實體 IP）。
   可能的解法：Ray pod 用 hostNetwork、`--node-ip-address` 設成實體 IP；要管理者確認能不能用 hostNetwork。
2. **Ray Serve LLM 的串流打包**：每 50 ms 才送一次 token，TTFT 最多多 50 ms（Strict 門檻的 10%）。
   量 SLO 前設 `LLMConfig(experimental_configs={"stream_batching_interval_ms": ...})` 或環境變數 `RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS`（Ray 2.60 `llm_server.py` 第 324 行）。
3. **SLO 門檻**：HackMD 寫「標準要再確認」。程式兩組都算，量測不用重做。

## 下一步要在叢集上跑的指令（Ivan）

照 HackMD 12/06 的順序：1.1 量 $C$ → 1.2 解 LP → 1.3 基本實驗（4 種卡數 × 5 個負載）→ 第二階段。
所有指令在 repo 根目錄、正式機上跑；結果 commit 前 `scripts/check_no_cluster_info.sh`。

```bash
# 1.1：每種卡一個 vLLM pod（同 smoke），負載 pod 同節點；兩種卡可以同時跑。twin 估計 5060 約 43 次、4090 約 39 次量測（每次約 5.5 分鐘），約 4 小時。
TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
  CAPACITY_ARGS="--start 256=16,768=5.5,1536=2.2,3072=0.32" scripts/profile_incluster.sh
TARGET=vllm-smoke-4090 GPU=rtx4090 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
  CAPACITY_ARGS="--start 256=78,768=23,1536=11,3072=6.9" scripts/profile_incluster.sh

# 1.2：由 C 解 LP，HackMD 的 4 種卡數配置（4090 / 5060 = 1/12、3/12、3/6、1/4）各一個 plan
C=results/profiling/<5060>/capacity.json,results/profiling/<4090>/capacity.json
for n in 12:1 12:3 6:3 4:1; do a=${n%:*}; b=${n#*:}
  python analysis/fleet_plan.py --capacity $C --slo strict --n rtx5060=$a,rtx4090=$b --out results/fleet/plan_strict_${a}x5060_${b}x4090.json
done

# 1.3 基本實驗（HackMD 的 4 組對照；LP 兩組都在同卡型內遍歷 RR 與 Ray 內建 P2C、PrefixCacheAffinity）
#     每種卡數配置跑一次：11 個策略 × 5 個負載，每次約 3.5 分鐘，約 3.3 小時
#     其他三種配置換 PLAN（plan_strict_12x5060_1x4090、6x5060_3x4090、4x5060_1x4090）與對應數量的 NODES_5060 / NODES_4090
PLAN=results/fleet/plan_strict_12x5060_3x4090.json LOADS=0.5,0.8,1,1.2,1.5 \
  POLICIES=rr,p2c,prefix,lp,lp_rr,lp_p2c,lp_prefix,lp_admit,lp_admit_rr,lp_admit_p2c,lp_admit_prefix \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
python analysis/fleet_report.py results/fleet/<run> --hackmd 0.5,0.05   # Strict；Relaxed 用 --hackmd 1.5,0.1

# 第二階段（HackMD 沒寫實驗設計；這裡依 2.0 → 2.1/2.2/2.4 → 2.3 逐項加上去，再各拿掉一項）
#   a. 單輪（Azure）：2.1、2.2、2.4
PLAN=results/fleet/plan_strict_12x5060_3x4090.json LOADS=0.5,0.8,1,1.2,1.5 \
  POLICIES=lp_p2c,hetero,hetero_nospill,hetero_nogate NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
#   b. 多輪對話（ShareGPT）：2.3 情境 A、B。λ_i 照 ShareGPT 的長度分布重解 LP；每次多 60 秒暖身，7 個策略 × 5 個負載約 2.8 小時
python analysis/fleet_plan.py --capacity $C --slo strict --n rtx5060=12,rtx4090=3 \
  --sessions profiling/sharegpt_sessions.json --out results/fleet/plan_strict_sessions_12x5060_3x4090.json
PLAN=results/fleet/plan_strict_sessions_12x5060_3x4090.json SESSIONS=profiling/sharegpt_sessions.json THINK=5 \
  LOADS=0.5,0.8,1,1.2,1.5 POLICIES=p2c,prefix,lp_p2c,lp_prefix,hetero_noprefix,hetero_nosticky,hetero \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
```

`--start` 是 0.7 × twin（v1）預測的 Strict $C$（`docs/twin.md` 第 5 節）；猜錯只是多量幾格，猜高時會自動往下補。
量完後跟 twin 的預測比（T4，判準在 `docs/twin.md` 第 3 節）：`results/twin/capacity.json`。
hetero 的參數（`HETERO_ARGS="--profile rtx5060=prefill:budget:α:kv,..."`）預設見 `profiling/fleet.py` 的 `DEFAULT_PROFILE`；
KV 容量執行時從各 vLLM 的 `/metrics` 讀，prefill 速度可以換成 1.1 量到的 c=1 值。
2.3 的預測（量之前寫定）在 `docs/research_log.md` 2026-12-10。

**額外（不在 HackMD）**：`docs/model.md` 10.3 的 S3（`lp` 對 `weighted`，負載 0.3 × 1.1^k、3 個種子，每個配置約 5.2 小時），
只在上面都跑完、還有時間時做：
```bash
PLAN=results/fleet/plan_strict_12x5060_3x4090.json SEEDS=3 POLICIES=lp,weighted \
  LOADS=$(python3 -c 'print(",".join(f"{0.3*1.1**k:.3f}" for k in range(16)))') \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
```
（weighted 要 ν 的速度比時，1.2 的 `fleet_plan.py` 加 `--nu results/profiling/20261125t120618z-sweep-rtx4090/nu_merged_both_gpus.txt`。）
