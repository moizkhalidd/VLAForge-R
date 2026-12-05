"""
analyze_results.py - turn the cached scores into every table and figure for the
report / slides. Never runs the model, takes seconds, safe to re-run any time.

    python analyze_results.py                # reads results/, writes results/report/
    python analyze_results.py --results results --no-flip

Writes:
  results/report/summary.md                  all key tables in one readable file
  results/report/tables/*.csv                every number (open in Excel)
  results/report/figures/*.png               figures for the report and slides
  results/improved_head.json                 settings of the improved model (for the demo)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn import metrics  # noqa: E402

from improve.analysis import (  # noqa: E402
    QNAMES_DEFAULT, bootstrap_delta_auc, branch, evaluate, fused,
    has_flip, load_scores, qaf_crossval, temporal_smooth,
)

GRAY, BLUE, ORANGE, AQUA = "#9c9c9c", "#257de0", "#f47230", "#00b894"
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True, "figure.dpi": 150,
    "legend.frameon": False,
})
AGGS = ["mean", "median", "logit_mean", "top50"]


def md_table(df, floatfmt="{:.3f}"):
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-flip", action="store_true", help="ignore flip views even if present")
    ap.add_argument("--C", type=float, default=0.3, help="inverse L2 strength of the learned fusion heads (A3/A4)")
    ap.add_argument("--window", type=int, default=1, help="temporal smoothing: frames on each side (fixed, not tuned)")
    args = ap.parse_args()

    rd = Path(args.results)
    out = rd / "report"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    data, conds, meta = load_scores(rd)
    qnames = meta.get("quality_names", QNAMES_DEFAULT)
    ref = data[(conds[0], "orig")]
    labels, videos = ref["label"], ref["video"]
    stress = [c for c in conds if c != "clean"]
    tta = has_flip(data, conds) and not args.no_flip
    print(f"{len(conds)} conditions, {len(labels)} frames, {len(np.unique(videos))} videos, flip TTA: {tta}")
    if "clean" not in conds:
        raise SystemExit("The 'clean' condition is needed (it is the reference and the tuning set).")

    # ------------------------------------------------------------------ 1. baseline stress test
    base = {c: fused(data, c, 0.5, False) for c in conds}
    rows = {c: evaluate(base[c], labels, videos) for c in conds}
    bt = pd.DataFrame(rows).T
    bt.index.name = "condition"
    for m in ["frame_auc", "video_auc", "frame_acc"]:
        bt[f"{m}_drop"] = bt[m] - bt.loc["clean", m]
    bt.to_csv(out / "tables" / "1_baseline_stress.csv")

    # ------------------------------------------------------------------ 2. root cause: which branch breaks?
    br = pd.DataFrame({c: {
        "AUC global s_g": metrics.roc_auc_score(labels, branch(data, c, "s_g")),
        "AUC VLA s_vla": metrics.roc_auc_score(labels, branch(data, c, "s_vla")),
        "AUC fused (paper)": metrics.roc_auc_score(labels, base[c]),
        "mean s (real)": float(base[c][labels == 0].mean()),
        "mean s (fake)": float(base[c][labels == 1].mean()),
    } for c in conds}).T
    br.index.name = "condition"
    br.to_csv(out / "tables" / "2_branch_analysis.csv")

    alphas = np.round(np.linspace(0, 1, 11), 1)
    sweep = pd.DataFrame({c: [metrics.roc_auc_score(labels, fused(data, c, a, tta)) for a in alphas] for c in conds},
                         index=alphas).T
    sweep.index.name = "condition"
    sweep.to_csv(out / "tables" / "3_alpha_sweep_frame_auc.csv")
    alpha_star = float(sweep.loc["clean"].idxmax())  # tuned on CLEAN only

    # ------------------------------------------------------------------ 3. improvements + ablation
    paths = ref["path"]
    W = args.window
    methods = {"A0 Baseline (paper)": base}
    if tta:
        methods["A1 + flip TTA"] = {c: fused(data, c, 0.5, True) for c in conds}
    reweighted = {c: fused(data, c, alpha_star, tta) for c in conds}
    methods[f"A2 + alpha*={alpha_star:.1f} (clean-tuned)"] = reweighted
    methods["A3 learned fusion, no quality (negative result)"] = qaf_crossval(data, conds, tta, use_quality=False, C=args.C)
    methods["A4 quality-aware learned fusion (negative result)"] = qaf_crossval(data, conds, tta, use_quality=True, C=args.C)
    methods[f"A5 baseline + temporal smoothing only (w={W})"] = {c: temporal_smooth(base[c], videos, paths, W) for c in conds}
    ours = {c: temporal_smooth(reweighted[c], videos, paths, W) for c in conds}
    ours_name = f"A6 OURS: A2 + temporal smoothing (w={W})"
    methods[ours_name] = ours

    # video aggregation rule for OURS, chosen on CLEAN video AUC only (ties -> plain mean)
    agg_scores = {a: evaluate(ours["clean"], labels, videos, a)["video_auc"] for a in AGGS}
    agg_star = max(AGGS, key=lambda a: (round(agg_scores[a], 6), a == "mean"))

    abl = {}
    for name, sc in methods.items():
        for c in conds:
            abl[(name, c)] = evaluate(sc[c], labels, videos, agg_star if name == ours_name else "mean")
    abl = pd.DataFrame(abl).T
    abl.index.names = ["method", "condition"]
    abl.to_csv(out / "tables" / "4_ablation_long.csv")
    wide = {}
    for m in ["frame_auc", "video_auc", "frame_acc", "frame_eer"]:
        w = abl[m].unstack("condition").loc[list(methods), conds]
        w["stress mean"] = w[stress].mean(axis=1)
        w["all mean"] = w[conds].mean(axis=1)
        w.index.name = "method"
        w.to_csv(out / "tables" / f"5_ablation_{m}.csv")
        wide[m] = w

    final = abl.xs(ours_name, level="method")
    cmp = pd.DataFrame({
        "base frame AUC": bt["frame_auc"], "ours frame AUC": final["frame_auc"],
        "base video AUC": bt["video_auc"], "ours video AUC": final["video_auc"],
        "base ACC": bt["frame_acc"], "ours ACC": final["frame_acc"],
        "base EER": bt["frame_eer"], "ours EER": final["frame_eer"],
    })
    cmp["dAUC frame"] = cmp["ours frame AUC"] - cmp["base frame AUC"]
    cmp["dAUC video"] = cmp["ours video AUC"] - cmp["base video AUC"]
    cmp.index.name = "condition"

    # paired bootstrap over videos for the frame-AUC gain
    ci = {}
    for c in conds:
        lo, hi, p = bootstrap_delta_auc(base[c], ours[c], labels, videos)
        ci[c] = f"[{lo:+.3f}, {hi:+.3f}] P(gain)={p:.2f}"
    if stress:
        cat = lambda d: np.concatenate([d[c] for c in stress])  # noqa: E731
        lo, hi, p = bootstrap_delta_auc(cat(base), cat(ours), np.tile(labels, len(stress)), np.tile(videos, len(stress)))
        ci["ALL STRESS (pooled)"] = f"[{lo:+.3f}, {hi:+.3f}] P(gain)={p:.2f}"
    cmp["95% CI dAUC frame"] = pd.Series(ci)
    cmp.to_csv(out / "tables" / "6_baseline_vs_improved.csv")

    head = {"type": "reweighted_fusion_temporal_smoothing", "alpha": alpha_star, "window": W,
            "tta_flip": bool(tta), "video_aggregation": agg_star,
            "note": "alpha = weight on the global branch s_g (paper: 0.5); chosen on clean data only"}
    json.dump(head, open(rd / "improved_head.json", "w"), indent=2)

    # ------------------------------------------------------------------ figures
    x = np.arange(len(conds))
    worst = min(stress, key=lambda c: bt.loc[c, "frame_auc"]) if stress else "clean"

    def bars(ax, series, names, colors, ylabel):
        w = 0.8 / len(series)
        for i, (s, n, col) in enumerate(zip(series, names, colors)):
            ax.bar(x + (i - (len(series) - 1) / 2) * w, s, w * 0.92, label=n, color=col)
        ax.set_xticks(x, conds, rotation=30, ha="right")
        ax.set_ylabel(ylabel)
        lo = min(min(np.min(s) for s in series) - 0.05, 0.5)
        ax.set_ylim(max(0, lo), 1.0)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=len(series))

    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars(ax, [bt["frame_auc"], bt["video_auc"]], ["frame AUC", "video AUC"], [BLUE, ORANGE], "AUROC")
    ax.set_title("Baseline VLAForge under stress (Celeb-DF-v2 subset)", loc="left")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig1_baseline_stress.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars(ax, [br["AUC global s_g"], br["AUC VLA s_vla"], br["AUC fused (paper)"]],
         ["global branch s_g", "ID-aware VLA branch s_vla", "fused (alpha=0.5)"], [BLUE, ORANGE, AQUA], "frame AUROC")
    ax.set_title("Root cause: the two branches degrade differently", loc="left")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig2_branch_robustness.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 0.45 * len(conds) + 1.4))
    im = ax.imshow(sweep.values, cmap="Blues", aspect="auto", vmin=max(0.5, sweep.values.min()), vmax=sweep.values.max())
    ax.set_xticks(range(len(alphas)), [f"{a:.1f}" for a in alphas]); ax.set_yticks(range(len(conds)), conds)
    ax.set_xlabel("alpha (weight on global branch; paper uses 0.5)"); ax.grid(False)
    for i in range(len(conds)):
        j = int(np.argmax(sweep.values[i]))
        ax.text(j, i, f"{sweep.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white")
    fig.colorbar(im, ax=ax, label="frame AUROC")
    ax.set_title("Best fusion weight changes with the degradation", loc="left")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig3_alpha_sweep.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    bars(axes[0], [cmp["base frame AUC"], cmp["ours frame AUC"]], ["baseline", "improved"], [GRAY, BLUE], "frame AUROC")
    bars(axes[1], [cmp["base ACC"], cmp["ours ACC"]], ["baseline", "improved"], [GRAY, BLUE], "frame accuracy @0.5")
    axes[0].set_title("Baseline vs improved: AUROC", loc="left"); axes[1].set_title("Baseline vs improved: accuracy", loc="left")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig4_baseline_vs_improved.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, c in zip(axes, ["clean", worst]):
        for s, n, col in [(base[c], "baseline", GRAY), (ours[c], "improved", BLUE)]:
            fpr, tpr, _ = metrics.roc_curve(labels, s)
            ax.plot(fpr, tpr, color=col, lw=2, label=f"{n} (AUC {metrics.auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], color="#dddddd", lw=1)
        ax.set_title(f"ROC - {c}", loc="left"); ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
        ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig5_roc_clean_vs_worst.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, (s, n) in zip(axes, [(base[worst], "baseline"), (ours[worst], "improved")]):
        ax.hist(s[labels == 0], bins, color=BLUE, alpha=0.75, label="real")
        ax.hist(s[labels == 1], bins, color=ORANGE, alpha=0.75, label="fake")
        ax.axvline(0.5, color=TEXT2, lw=1, ls="--")
        ax.set_title(f"{n} scores - {worst}", loc="left"); ax.set_xlabel("fake score")
    axes[0].set_ylabel("frames"); axes[0].legend()
    fig.tight_layout(); fig.savefig(out / "figures" / "fig6_score_distribution_worst.png"); plt.close(fig)

    sel = ["A0 Baseline (paper)", [n for n in methods if n.startswith("A2")][0], ours_name]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars(ax, [wide["frame_auc"].loc[n, conds] for n in sel], ["baseline", "+ clean-tuned alpha", "+ temporal smoothing (ours)"],
         [GRAY, ORANGE, BLUE], "frame AUROC")
    ax.set_title("Ablation: what each step adds", loc="left")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig7_ablation.png"); plt.close(fig)

    # qualitative grid: first frame of the saved example videos, baseline vs improved score
    ex_root = rd / "examples"
    if (ex_root / "clean").exists():
        files = sorted((ex_root / "clean").glob("*.jpg"))
        show = ["clean"] + ([worst] if worst != "clean" else []) + [c for c in stress if c != worst][:3]
        first_idx = {}
        for i, v in enumerate(videos):
            first_idx.setdefault(v.split("/")[-1], i)
        fig, axes = plt.subplots(len(files), len(show), figsize=(2.1 * len(show), 2.35 * len(files)), squeeze=False)
        for r, f in enumerate(files):
            vid = f.stem.split("_", 1)[1]
            j = first_idx.get(vid)
            for k, c in enumerate(show):
                ax = axes[r, k]
                p = ex_root / c / f.name
                if p.exists():
                    ax.imshow(plt.imread(p))
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                if j is not None:
                    y = labels[j]
                    b, o = base[c][j], ours[c][j]
                    ok = lambda s: "ok" if (s > 0.5) == bool(y) else "WRONG"  # noqa: E731
                    ax.set_xlabel(f"base {b:.2f} {ok(b)}\nours {o:.2f} {ok(o)}", fontsize=7.5)
                if r == 0:
                    ax.set_title(c, fontsize=9)
                if k == 0:
                    ax.set_ylabel(f.stem.split("_")[0].upper(), fontsize=9)
        fig.tight_layout(); fig.savefig(out / "figures" / "fig8_examples.png"); plt.close(fig)

    # ------------------------------------------------------------------ summary.md
    lines = [
        "# VLAForge stress test and improvement - results",
        "",
        f"Subset: `{meta.get('json', '?')}` - {len(labels)} frames, {len(np.unique(videos))} videos "
        f"({int((labels == 0).sum())} real / {int((labels == 1).sum())} fake frames). Flip TTA: {tta}.",
        f"Fusion weight tuned on clean data only: alpha* = {alpha_star:.1f}. "
        f"Video aggregation chosen on clean data only: `{agg_star}` (clean video AUC per rule: "
        + ", ".join(f"{a}={v:.3f}" for a, v in agg_scores.items()) + ").",
        f"Temporal smoothing window fixed in advance: {W} sampled frame(s) on each side. "
        "Learned fusion heads (A3, A4) are evaluated out-of-fold with GroupKFold by video.",
        f"Worst baseline condition: **{worst}**.",
        "",
        "## 1. Baseline under stress", "", md_table(bt[["frame_auc", "video_auc", "frame_acc", "frame_eer", "frame_auc_drop"]]),
        "", "## 2. Branch analysis (root cause)", "", md_table(br),
        "", "## 3. Ablation - frame AUROC", "", md_table(wide["frame_auc"]),
        "", "## 4. Ablation - video AUROC", "", md_table(wide["video_auc"]),
        "", "## 5. Ablation - frame accuracy @0.5", "", md_table(wide["frame_acc"]),
        "", "## 6. Baseline vs improved (full method)", "", md_table(cmp),
        "", "Figures: `figures/fig1..fig8*.png`. All numbers: `tables/*.csv`.",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\nFrame AUROC (ablation):\n", wide["frame_auc"].round(3).to_string())
    print("\nVideo AUROC (ablation):\n", wide["video_auc"].round(3).to_string())
    print(f"\nWrote {out / 'summary.md'}, tables/, figures/ and {rd / 'improved_head.json'}")


if __name__ == "__main__":
    main()
