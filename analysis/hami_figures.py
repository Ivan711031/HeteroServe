#!/usr/bin/env python3
"""HAMi 切片 P6、P7 的報告用圖（docs/status.md 的 HAMi 一節；2026-12-14 的量測）。

數字全部用 estimate.p6_runs / p7_runs 從 results/profiling/ 的結果檔重算，不寫死。
用法：python analysis/hami_figures.py [--results results/profiling] [--out docs/figures]
輸出：hami_p6_throughput.png、hami_p7_tpot.png（白底，給報告與投影片）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import estimate as E  # noqa: E402

# 2026-12-14 的結果目錄（RUN_ID 的時間戳）；capped P6 用 t0 相差最小的那次重跑，只是描述性結果
RUNS = dict(
    whole_decode="20261214t073124z", whole_prefill="20261214t074500z",
    free_decode=["20261214t080137z", "20261214t080138z", "20261214t080139z"],
    free_prefill=["20261214t081704z", "20261214t081705z", "20261214t081706z"],
    capped_decode=["20261214t091538z", "20261214t091539z", "20261214t091540z"],
    capped_prefill=["20261214t094308z", "20261214t094309z", "20261214t094310z"],
    p7=dict(free_alone="free-v-alone", free_loaded="free-v-loaded",
            capped_alone="capped-v-alone", capped_loaded="capped-v-loaded"),
)

# 參考調色盤（dataviz skill references/palette.md）前三個類別色，依固定順序；已用 validate_palette.js 驗證
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def find(results: Path, key: str) -> Path:
    hits = [p for p in results.iterdir() if p.is_dir() and (p.name.startswith(key) or p.name.endswith(key))
            and p.name.startswith("20261214t")]
    if len(hits) != 1:
        raise SystemExit(f"{results} 裡符合 {key} 的結果目錄有 {len(hits)} 個，要剛好 1 個")
    return hits[0]


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label(ax, bar, text):
    x = bar.get_x() + bar.get_width() / 2
    ax.annotate(text, (x, bar.get_height()), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=9, color=TEXT, linespacing=1.15)


def p6_figure(results: Path, out: Path) -> dict:
    whole = (find(results, RUNS["whole_decode"]), find(results, RUNS["whole_prefill"]))
    free = E.p6_runs(*whole, [find(results, t) for t in RUNS["free_decode"]],
                     [find(results, t) for t in RUNS["free_prefill"]])
    capped = E.p6_runs(*whole, [find(results, t) for t in RUNS["capped_decode"]],
                       [find(results, t) for t in RUNS["capped_prefill"]])
    groups = [("decode-heavy\n(128 in / 1024 out)", "decode"), ("prefill-heavy\n(3072 in / 64 out)", "prefill")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    w, gap = 0.2, 0.03
    for gi, (_, name) in enumerate(groups):
        cls = free[name]["cls"]
        vals = [free["whole"][cls], free[name]["sum"], capped[name]["sum"]]
        for k, (v, c) in enumerate(zip(vals, (BLUE, ORANGE, AQUA))):
            x = gi + (k - 1) * (w + gap)
            b = ax.bar(x, v, w, color=c, hatch="////" if k == 2 else None, edgecolor="white", linewidth=0)
            ratio = "" if k == 0 else f"\n×{v / vals[0]:.2f}"
            label(ax, b[0], f"{v:.1f}{ratio}")
    ax.set_xticks(range(len(groups)), [g for g, _ in groups], color=TEXT, fontsize=10)
    ax.set_ylabel("saturated completion rate (req/s)", color=TEXT2, fontsize=9)
    ax.set_ylim(0, 19)
    style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Rectangle((0, 0), 1, 1, color=AQUA, hatch="////", ec="white", lw=0)]
    ax.legend(handles, ["whole RTX 4090", "3 HAMi slices, free (sum)", "3 HAMi slices, capped 33% (sum, descriptive)"],
              frameon=False, fontsize=8.5, loc="upper right", labelcolor=TEXT)
    ax.set_title("P6: throughput of one RTX 4090 split into 3 HAMi vGPUs", loc="left", fontsize=11, color=TEXT)
    fig.text(0.01, 0.01, "Open-loop Poisson at 2× capacity, completions in seconds 60–240; one run each, 2026-12-14.\n"
             "×: ratio to the whole card. P6 passes (decode ≤ 0.8, prefill ≥ decode + 0.1).",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "hami_p6_throughput.png")
    plt.close(fig)
    return dict(free=free, capped=capped)


def p7_figure(results: Path, out: Path) -> dict:
    r = E.p7_runs(*(find(results, RUNS["p7"][k]) for k in ("free_alone", "free_loaded", "capped_alone", "capped_loaded")))
    tp = {k: v * 1000 for k, v in r["tpot_p50_s"].items()}
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    w, gap = 0.22, 0.03
    modes = [("free\n(gpucores 0)", "free"), ("capped\n(gpucores 33)", "capped")]
    for gi, (_, m) in enumerate(modes):
        for k, (state, c) in enumerate((("alone", BLUE), ("loaded", ORANGE))):
            v = tp[f"{m}_{state}"]
            b = ax.bar(gi + (k - 0.5) * (w + gap), v, w, color=c)
            ratio = f"\n×{v / tp[f'{m}_alone']:.2f}" if state == "loaded" else ""
            label(ax, b[0], f"{v:.2f} ms{ratio}")
    ax.set_xticks(range(len(modes)), [g for g, _ in modes], color=TEXT, fontsize=10)
    ax.set_ylabel("victim slice TPOT, median (ms)", color=TEXT2, fontsize=9)
    ax.set_ylim(0, 23)
    style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    ax.legend(handles, ["other 2 slices idle", "other 2 slices fully loaded"], frameon=False, fontsize=8.5,
              loc="upper left", labelcolor=TEXT)
    ax.set_title("P7: a busy neighbour slows a HAMi slice ~4×, with or without the compute cap",
                 loc="left", fontsize=10, color=TEXT)
    fig.text(0.01, 0.01, "Victim: 128 in / 512 out, concurrency 1; neighbours at 2× capacity. One run each, 2026-12-14.\n"
             "Predicted: free ≥ 1.5×, capped ≤ 1.2× and slower than free when idle → P7 fails.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "hami_p7_tpot.png")
    plt.close(fig)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(Path(__file__).parents[1] / "results/profiling"))
    ap.add_argument("--out", default=str(Path(__file__).parents[1] / "docs/figures"))
    a = ap.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p6 = p6_figure(results, out)
    p7 = p7_figure(results, out)
    print(f"P6 free: decode ×{p6['free']['ratio_decode']:.3f}, prefill ×{p6['free']['ratio_prefill']:.3f}; "
          f"P7: free ×{p7['ratio_free']:.2f}, capped ×{p7['ratio_capped']:.2f}")
    print(f"wrote {out / 'hami_p6_throughput.png'}, {out / 'hami_p7_tpot.png'}")


if __name__ == "__main__":
    main()
