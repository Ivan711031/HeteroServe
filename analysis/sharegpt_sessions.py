#!/usr/bin/env python3
"""ShareGPT → 多輪對話的長度序列（HackMD 12/06 2.3 情境 B 的負載：對話隨輪次變長，前幾輪的前綴快取在某張卡上）。

輸入：ShareGPT_V3_unfiltered_cleaned_split.json（HackMD 列的 anon8231489123/ShareGPT_Vicuna_unfiltered，
      sha256 35f0e213…，見 scripts/fetch_sharegpt.sh）。
輸出：JSON {"meta": {...}, "sessions": [[[u, a], ...], ...]}，每輪 = (這輪使用者的 token 數, 回答的 token 數)。
      第 k 輪的 prompt = 前面所有輪的 u + a 再加這輪的 u；只留 prompt + a ≤ --max-len 的輪次，至少 2 輪的對話。
      只存長度、不存文字（profiling/fleet.py 用每個 session 固定的亂數 token 產生 prompt，前綴關係跟真的對話一樣）。

ponytail: token 數 = 字元數 / 4（HackMD 2.1 的「依字元數比例估算」），英文約 ±20%；要準改用模型的 tokenizer。
用法：python analysis/sharegpt_sessions.py data/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json \
        profiling/sharegpt_sessions.json [--n 3000] [--max-len 4096] [--seed 0]
"""
import argparse
import json
import random
import statistics


def tok(text: str) -> int:
    return max(1, len(text) // 4)


def session(conv: list[dict], max_len: int) -> list[list[int]]:
    turns, ctx, k = [], 0, 0
    while k + 1 < len(conv) and conv[k]["from"] == "human" and conv[k + 1]["from"] == "gpt":
        u, a = tok(conv[k]["value"]), tok(conv[k + 1]["value"])
        if ctx + u + a > max_len:
            break
        turns.append([u, a])
        ctx += u + a
        k += 2
    return turns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--max-len", type=int, default=4096, help="vLLM 的 --max-model-len（scripts/fleet_compare.sh 用 4096）")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = json.load(open(a.src))
    ok = [s for s in (session(c["conversations"], a.max_len) for c in data) if len(s) >= 2]
    pick = random.Random(a.seed).sample(ok, min(a.n, len(ok)))
    prompts = [sum(u + v for u, v in s[:k]) + s[k][0] for s in pick for k in range(len(s))]
    meta = dict(source="ShareGPT_V3_unfiltered_cleaned_split.json", sha256="35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4",
                tokens="chars/4", max_len=a.max_len, seed=a.seed, conversations=len(data), eligible=len(ok), n=len(pick),
                turns_mean=round(statistics.mean(len(s) for s in pick), 2),
                prompt_p50=int(statistics.median(prompts)), prompt_p90=int(statistics.quantiles(prompts, n=10)[-1]),
                out_mean=round(statistics.mean(v for s in pick for _, v in s), 1))
    with open(a.out, "w") as f:
        json.dump(dict(meta=meta, sessions=pick), f, separators=(",", ":"))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
