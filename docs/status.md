# 現況：HackMD 12/06 計畫對照 repo（2026-12-07）

照 HackMD「12/06 筆記：實作與實驗計畫書」的順序。✅ 做完、🟡 程式好了、要在叢集上跑、⬜ 還沒做。
數字只來自叢集上的實測；本機模擬器（`serving/fake_vllm.py`）的結果只用來檢查程式，不當數據。

## 第一階段：靜態線性規劃分流

| HackMD | 狀態 | 在哪裡 / 怎麼跑 |
|---|---|---|
| 1.1 單卡在 SLO 下的容量 $C_{g,i}$（B1–B4、Strict / Relaxed） | 🟡 | `profiling/capacity.py`：往上找到不合格、再補到 5% 以內；兩個 SLO 共用同一批量測；p95 附信賴區間；積壓變大也算不合格（`analysis/estimate.py` D18–D20）。叢集上：`MODE=capacity scripts/profile_incluster.sh`（指令見下）。本機模擬器上收斂正確。**量之前已公布預測**：用 11/24 掃描校準的 vLLM 步進模型（`docs/twin.md` 第 5 節）；回放 12/03 的真實多卡結果，每個分桶的 p95 誤差中位數約 1.2 倍，但離 SLO 門檻 10% 內的判定不可靠。 |
| 1.1 的前置：吞吐量 ν | ✅ | 兩種卡、15 類都量到飽和（`results/profiling/20261125t12*`）。4090 / 5060 = 3.4–4.1 倍，**不**隨長度變大。 |
| 1.2 LP（不退回） | ✅ | `analysis/upper_bound.solve`；`analysis/fleet_plan.py --capacity ... --slo strict` 由 $C$ 產生分流計畫，並記錄比較優勢的順序、是不是單一長度門檻。 |
| 1.2 LP（含退回，三向分流） | ✅ | `upper_bound.solve_admission`（HackMD 的目標：收下的請求數；或 token 數）與 `fair_admission`（每類退回同樣比例，不犧牲長請求）。HackMD 對退回有疑問，所以兩種都做成選項。 |
| 1.3 對照組：RR、Ray Serve 預設 P2C、LP、LP + 退回 | 🟡 | `profiling/fleet.py`：`rr`、`weighted`、`p2c`、`lp`（同卡型內 random / rr / p2c）、`lp_admit`（三種目標）。Ray 2.60 內建的其他路由器見下面「Ray Serve 內建」。 |
| 1.3 卡數配置 1/12、3/12、3/6、1/4 | ⬜ | 要 13–15 個節點；`scripts/fleet_compare.sh` 的 `NODES_5060`、`NODES_4090` 給節點即可。 |
| 1.3 負載 50 / 80 / 100 / 120 / 150 % | 🟡 | `LOADS=0.5,0.65,0.8,0.9,1,1.1,1.2,1.5 SEEDS=3 scripts/fleet_compare.sh`（速率 = 比例 × LP 的 $\Lambda_{\max}$）。 |
| 1.3 指標：goodput、token goodput、SLO 達成率、p50/p95/p99 | ✅ | `analysis/fleet_report.py --hackmd 0.5,0.05`。 |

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
| 2.1 分池隔離 + 條件式跨池溢流 | ✅ 程式、🟡 實驗 | `serving/policy.py`：高低水位 + 遲滯（避免在門檻附近來回切）；**溢流前檢查截止時間**：預估 TTFT 超過 SLO 的卡不收（長請求不會被倒進一定超標的 5060）。 |
| 2.2 同卡型池內的 token 級 P2C | ✅ 程式、🟡 實驗 | `serving/policy.py`，HackMD 的 Load = prefill token + α × 請求數。 |
| 2.3 情境 B（5060 留守 vs 搬到 4090） | ⬜ | 要多輪對話的資料（Azure trace 沒有文字、沒有 session）；HackMD 提到 ShareGPT。 |
| 2.4 token 預算閘門（不退回、在路由器排隊） | ✅ 程式、🟡 實驗 | `serving/policy.py`；`fleet.py` 用 asyncio 等完成；Ray Serve 版回傳空清單讓 Ray 退避重試。 |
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

```bash
# 1.1：每種卡一個 vLLM pod（同 smoke），負載 pod 同節點；兩種卡可以同時跑。twin 估計 5060 約 43 次、4090 約 39 次量測（每次約 5.5 分鐘），約 4 小時。
TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
  CAPACITY_ARGS="--start 256=16,768=5.5,1536=2.2,3072=0.32" scripts/profile_incluster.sh
TARGET=vllm-smoke-4090 GPU=rtx4090 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
  CAPACITY_ARGS="--start 256=78,768=23,1536=11,3072=6.9" scripts/profile_incluster.sh
# 1.2：由 C 解 LP（每種卡數配置一個 plan）
#     （--nu：weighted 用 ν 的速度比，S3 的對照組；每種卡數配置一個 plan：12/3、12/1、6/3、4/1）
python analysis/fleet_plan.py --capacity results/profiling/<5060>/capacity.json,results/profiling/<4090>/capacity.json \
  --slo strict --nu results/profiling/20261125t120618z-sweep-rtx4090/nu_merged_both_gpus.txt \
  --n rtx5060=12,rtx4090=3 --out results/fleet/plan_strict_12x5060_3x4090.json
# S3（主實驗）：lp 對 weighted，0.3 × 1.1^k 倍的 Λ_max（k = 0..15），3 個種子；每個配置約 5.2 小時
PLAN=results/fleet/plan_strict_12x5060_3x4090.json SEEDS=3 POLICIES=lp,weighted \
  LOADS=$(python3 -c 'print(",".join(f"{0.3*1.1**k:.3f}" for k in range(16)))') \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
# 其他策略（描述性，較粗的格點）
PLAN=... LOADS=0.5,0.65,0.8,0.9,1,1.1,1.2,1.5 POLICIES=rr,p2c,lp_admit,lp_admit_fair,lp_admit_tok,hetero \
  HETERO_ARGS="--deadline 0.5" NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
python analysis/fleet_report.py results/fleet/<run> --hackmd 0.5,0.05
```

`--start` 是 0.7 × twin（v1）預測的 Strict $C$（`docs/twin.md` 第 5 節）；猜錯只是多量幾格，猜高時會自動往下補。
量完後跟 twin 的預測比（T4，判準在 `docs/twin.md` 第 3 節）：`results/twin/capacity.json`。
