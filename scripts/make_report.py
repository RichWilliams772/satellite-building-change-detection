"""Turn results into paper-ready tables and figures.

Reads results/metrics.csv and checkpoints/*/log.csv; writes
    paper/tables/main_results.tex   clean test precision / recall / F1 / IoU
    paper/tables/robustness.tex     F1 under each degradation
    paper/figures/robustness.png    F1 vs. severity for each degradation family
    paper/figures/training_curves.png
    results/summary.md              the same numbers as a Markdown table (for the README)

Usage:
    python scripts/make_report.py
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"diff": "Image differencing", "unet": "U-Net", "unet_aug": "U-Net + quality aug."}
COLORS = {"diff": "#8c8c8c", "unet": "#2a6fdb", "unet_aug": "#e07b1a"}
KIND_LABEL = {"brightness": "Brightness factor", "blur": "Gaussian blur $\\sigma$ (px)",
              "jpeg": "JPEG quality"}


def read_metrics(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("precision", "recall", "f1", "iou", "oa"):
            r[k] = float(r[k])
    return rows


def bold_best(vals):
    best = max(vals)
    return [f"\\textbf{{{v * 100:.2f}}}" if v == best else f"{v * 100:.2f}" for v in vals]


def main_table(rows, out):
    clean = [r for r in rows if r["condition"] == "clean"]
    methods = [m for m in NAMES if any(r["method"] == m for r in clean)]
    by = {r["method"]: r for r in clean}
    cols = {k: bold_best([by[m][k] for m in methods]) for k in ("precision", "recall", "f1", "iou")}
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Method & Precision & Recall & F1 & IoU \\\\", "\\midrule"]
    for i, m in enumerate(methods):
        lines.append(f"{NAMES[m]} & " + " & ".join(cols[k][i] for k in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")

    md = ["| Method | Precision | Recall | F1 | IoU |", "|---|---|---|---|---|"]
    for m in methods:
        r = by[m]
        md.append(f"| {NAMES[m]} | " + " | ".join(f"{r[k] * 100:.2f}" for k in
                                                     ("precision", "recall", "f1", "iou")) + " |")
    return methods, "\n".join(md)


def _delta(d):
    """Signed change in points, printing 0.0 rather than -0.0."""
    d = round(d, 1)
    return "0.0" if d == 0 else f"{d:+.1f}"


def robustness_table(rows, methods, out):
    conds = []
    for r in rows:
        if r["condition"] not in conds:
            conds.append(r["condition"])
    f1 = {(r["condition"], r["method"]): r["f1"] for r in rows}
    clean = {m: f1[("clean", m)] for m in methods}
    lines = ["\\begin{tabular}{l" + "c" * len(methods) + "}", "\\toprule",
             "Test condition & " + " & ".join(NAMES[m] for m in methods) + " \\\\", "\\midrule"]
    md = ["| Condition | " + " | ".join(NAMES[m] for m in methods) + " |",
          "|---" * (len(methods) + 1) + "|"]
    for c in conds:
        vals = [f1[(c, m)] for m in methods]
        cells = bold_best(vals)
        if c != "clean":
            cells = [f"{cell} ({_delta((v - clean[m]) * 100)})" for cell, v, m in zip(cells, vals, methods)]
        label = c.replace("brightness=", "Brightness $\\times$").replace("blur=", "Blur $\\sigma$=") \
                 .replace("jpeg=", "JPEG q=").replace("clean", "Clean")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        md.append(f"| {c} | " + " | ".join(f"{v * 100:.2f}" for v in vals) + " |")
        if c == "clean":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")
    return "\n".join(md)


def robustness_plot(rows, methods, out):
    clean = {r["method"]: r["f1"] for r in rows if r["condition"] == "clean"}
    series = defaultdict(list)
    for r in rows:
        if r["kind"] != "clean":
            series[(r["kind"], r["method"])].append((float(r["level"]), r["f1"]))
    kinds = [k for k in ("brightness", "blur", "jpeg") if any(s[0] == k for s in series)]
    fig, axes = plt.subplots(1, len(kinds), figsize=(4 * len(kinds), 3.2), squeeze=False)
    clean_x = {"brightness": 1.0, "blur": 0.0, "jpeg": 100.0}
    for ax, kind in zip(axes[0], kinds):
        for m in methods:
            pts = sorted(series[(kind, m)] + [(clean_x[kind], clean[m])])
            ax.plot([p[0] for p in pts], [p[1] * 100 for p in pts], "o-",
                    color=COLORS[m], label=NAMES[m])
        ax.set_xlabel(KIND_LABEL[kind])
        ax.set_ylabel("Test F1 (%)")
        ax.grid(alpha=0.3)
        if kind == "jpeg":
            ax.invert_xaxis()
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")


def training_plot(ckpt_dir, out):
    logs = {m: Path(ckpt_dir) / m / "log.csv" for m in ("unet", "unet_aug")}
    logs = {m: p for m, p in logs.items() if p.exists()}
    if not logs:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for m, p in logs.items():
        with open(p) as f:
            rows = list(csv.DictReader(f))
        ep = [int(r["epoch"]) for r in rows]
        axes[0].plot(ep, [float(r["train_loss"]) for r in rows], color=COLORS[m], label=NAMES[m])
        axes[1].plot(ep, [float(r["val_f1"]) * 100 for r in rows], color=COLORS[m], label=NAMES[m])
    axes[0].set_ylabel("Training loss (BCE + Dice)")
    axes[1].set_ylabel("Validation F1 (%)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics.csv")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--paper", default="paper")
    args = ap.parse_args()

    tables = Path(args.paper) / "tables"
    figs = Path(args.paper) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    rows = read_metrics(args.metrics)
    methods, md_main = main_table(rows, tables / "main_results.tex")
    md_rob = robustness_table(rows, methods, tables / "robustness.tex")
    if any(r["condition"] != "clean" for r in rows):
        robustness_plot(rows, methods, figs / "robustness.png")
    training_plot(args.checkpoints, figs / "training_curves.png")
    summary = Path(args.metrics).parent / "summary.md"
    summary.write_text("## Clean test set\n\n" + md_main +
                       "\n\n## Test F1 (%) under degradation of the after image\n\n" + md_rob + "\n")
    print(f"Wrote tables to {tables}, figures to {figs}, and {summary}")


if __name__ == "__main__":
    main()
