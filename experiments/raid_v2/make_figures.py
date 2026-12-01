"""Figures for the v7 manuscript, from results/metrics.json and the score caches.

Fig. 1  AUROC with 95% bootstrap CIs, every detector x condition (raw text).
Fig. 2  Score distributions of clean and attacked human and machine texts against
        the deployed threshold tau: the two failure directions.
Fig. 3  AUROC by domain and by generator for every detector, on clean,
        homoglyph and zero-width text (cividis heatmaps).

Colours: Okabe-Ito and cividis (colour-blind safe). Each figure is written as a 600 dpi PNG
and a vector PDF in ``results/figures/``.

Usage:
    python -I experiments/raid_v2/make_figures.py
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import RESULTS, load_data, pairs, text_hash, load_cache  # noqa: E402

OUT = os.path.join(RESULTS, "figures")
OKABE = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F"}
CONDS = [("none", "Clean", OKABE["grey"], "o"), ("homoglyph", "Homoglyph", OKABE["vermillion"], "s"),
         ("zero_width_space", "Zero-width", OKABE["blue"], "D"), ("whitespace", "Whitespace (control)",
                                                                   OKABE["green"], "^")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig1(metrics):
    dets = list(metrics["detectors"].items())
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(dets) + 0.9))
    y = 0
    ticks, labels = [], []
    for name, d in dets:
        for k, (cond, lab, col, mk) in enumerate(CONDS):
            r = d["conditions"][f"{cond}|raw"]
            lo, hi = r["auroc_ci"]
            yy = y - k * 0.17
            ax.plot([lo, hi], [yy, yy], color=col, lw=1.1)
            ax.plot(r["auroc"], yy, marker=mk, color=col, ms=3.6, mec="black", mew=0.3,
                    label=lab if name == dets[0][0] else None, ls="none")
        ticks.append(y - 0.255)
        labels.append(NAME.get(name, d["display"]))
        y -= 1
    ax.axvline(0.5, color="black", lw=0.6, ls=(0, (3, 2)))
    ax.text(0.5, 0.75, "chance", ha="center", va="bottom", fontsize=7)
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("AUROC (95% bootstrap CI)")
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(y + 0.4, 1.0)
    ax.grid(axis="x", color="#DDDDDD", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handletextpad=0.3)
    save(fig, "fig1_auroc")


def fig2(metrics, panels):
    evals, _ = load_data()
    src = list(pairs(evals).values())
    fig, axes = plt.subplots(len(panels), 2, figsize=(7.0, 1.55 * len(panels) + 0.3), squeeze=False)
    for row, (det, fam, key) in enumerate(panels):
        cache = load_cache(fam)
        tau = metrics["detectors"][det]["thresholds"]["raw"]

        def sc(t):
            rec = cache[text_hash(t)]
            return rec["s"][key] if rec["s"] else np.nan

        for col, attack in enumerate(("homoglyph", "zero_width_space")):
            ax = axes[row][col]
            series = []
            for cls, lab_c in ((0, "human"), (1, "machine")):
                for cond, ls in (("none", "dashed"), (attack, "solid")):
                    vals = np.array([sc(v[cond].text) for v in src if v["none"].label == cls])
                    series.append((vals[np.isfinite(vals)], cls, cond, ls))
            allv = np.concatenate([s[0] for s in series])
            lo, hi = np.percentile(allv, [0.5, 99.5])
            bins = np.linspace(lo, hi, 60)
            for vals, cls, cond, ls in series:
                color = OKABE["blue"] if cls == 0 else OKABE["orange"]
                name = f"{'Human' if cls == 0 else 'Machine'}, {'clean' if cond == 'none' else 'attacked'}"
                ax.hist(np.clip(vals, lo, hi), bins=bins, histtype="step", density=True, color=color, ls=ls,
                        lw=1.1, label=name)
            ax.axvline(tau, color="black", lw=0.8)
            x0, x1 = ax.get_xlim()
            left = (tau - x0) / (x1 - x0) > 0.9  # near the right edge: label on the left, clear of the bars there
            ax.text(tau, ax.get_ylim()[1] * 0.97, r"$\tau$ " if left else r" $\tau$", ha="right" if left else "left",
                    va="top", fontsize=7)
            disp = NAME.get(det, metrics["detectors"][det]["display"])
            r = metrics["detectors"][det]["conditions"][f"{attack}|raw"]
            ax.set_title(f"{disp}: {'homoglyph' if col == 0 else 'zero-width'} "
                         f"(FPR {r['fpr']['rate']:.2f}, evasion {r['evasion']['rate']:.2f})")
            ax.set_yticks([])
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            if row == len(panels) - 1:
                ax.set_xlabel("Detector score (higher = more likely machine)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, "fig2_distributions")


GEN_ORDER = ["chatgpt", "gpt4", "gpt3", "gpt2", "cohere", "cohere-chat", "llama-chat", "mistral", "mistral-chat",
             "mpt", "mpt-chat"]
GEN_LABEL = {"chatgpt": "ChatGPT", "gpt4": "GPT-4", "gpt3": "GPT-3", "gpt2": "GPT-2", "cohere": "Cohere",
             "cohere-chat": "Cohere-chat", "llama-chat": "Llama-chat", "mistral": "Mistral",
             "mistral-chat": "Mistral-chat", "mpt": "MPT", "mpt-chat": "MPT-chat"}
SHORT = {"loglik": "Loglik", "logrank": "Logrank", "entropy": "Entropy", "fast-detectgpt": "FDG",
         "qwen-fast-detectgpt": "FDG-Q", "binoculars": "Bino", "roberta-openai": "RoB", "radar": "RADAR"}


def fig3(metrics):
    dets = list(metrics["detectors"])
    first = metrics["detectors"][dets[0]]
    domains = sorted(first["by_domain"])
    rows = [("domain", d, d.capitalize()) for d in domains] + \
           [("generator", g, GEN_LABEL[g]) for g in GEN_ORDER if g in first["by_generator"]]
    conds = [("none", "Clean"), ("homoglyph", "Homoglyph"), ("zero_width_space", "Zero-width")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 0.19 * len(rows) + 1.0), sharey=True)
    for ax, (cond, title) in zip(axes, conds):
        grid = np.array([[metrics["detectors"][d]["by_" + kind][key][cond]["auroc"] for d in dets]
                         for kind, key, _ in rows])
        im = ax.imshow(grid, cmap="cividis", vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid[i, j]
                ax.text(j, i, f"{v:.2f}".lstrip("0") if v < 1 else "1.0", ha="center", va="center", fontsize=5.2,
                        color="black" if v > 0.55 else "white")
        ax.axhline(len(domains) - 0.5, color="white", lw=1.2)
        ax.set_xticks(range(len(dets)), [SHORT.get(d, d) for d in dets], rotation=60, ha="right")
        ax.set_title(title)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(rows)), [lab for _, _, lab in rows])
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("AUROC")
    save(fig, "fig3_breakdown")


MAIN = ["loglik", "logrank", "entropy", "fast-detectgpt", "qwen-fast-detectgpt", "binoculars", "roberta-openai",
        "radar"]
# the names the paper's text and tables use
NAME = {"loglik": "Log-likelihood", "logrank": "Log-rank", "entropy": "Entropy", "fast-detectgpt": "Fast-DetectGPT",
        "qwen-fast-detectgpt": "Fast-DetectGPT (Qwen)", "binoculars": "Binoculars (Qwen)",
        "roberta-openai": "RoBERTa-base classifier", "radar": "RADAR"}


def main():
    with open(os.path.join(RESULTS, "metrics.json"), encoding="utf-8") as fh:
        metrics = json.load(fh)
    # the paper's eight detectors only (analyze.py --extra adds more Qwen scores)
    metrics["detectors"] = {k: metrics["detectors"][k] for k in MAIN if k in metrics["detectors"]}
    fig1(metrics)
    fig3(metrics)
    panels = [p for p in (("loglik", "gpt2", "loglik"), ("fast-detectgpt", "gpt2", "fast-detectgpt"),
                          ("roberta-openai", "roberta-openai", "roberta-openai"))
              if p[0] in metrics["detectors"]]
    fig2(metrics, panels)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
