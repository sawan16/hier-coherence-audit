"""Figures for the MAKE paper (600 dpi PNG)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
M = {m["tag"]: m for m in json.load(open(os.path.join(ROOT, "results/final/final_metrics.json")))}
CUR = json.load(open(os.path.join(ROOT, "results/final/curves.json")))

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, GRAY, LIGHT = "#0b0b0b", "#52514e", "#e4e3df", "#9b9a95", "#f3f2ee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})

ORDER = ["amazon_q7", "amazon_q3", "dbpedia_q7", "dbpedia_q3", "dbpedia_olmo",
         "amazon_olmo", "amazon_phi", "dbpedia_phi"]
GATED = ORDER[:5]
SHORT = {"q7": "Qwen-7B", "q3": "Qwen-3B", "olmo": "OLMo-7B", "phi": "Phi-3.8B"}
def lab(t):
    d, m = t.split("_"); return f"{'Amazon' if d == 'amazon' else 'DBpedia'}\n{SHORT[m]}"
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=600, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- Fig 1: study flow
def box(ax, x, y, w, h, text, fc=LIGHT, ec=INK2, bold=False, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=0.9, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.3)
def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 lw=0.9, color=INK2, shrinkA=0, shrinkB=0, clip_on=False))

from matplotlib.patches import Circle, Rectangle, Polygon
PH = ["#2a78d6", "#6b5fd3", "#eb6834", "#1baf7a"]
def card(ax, x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc="white", ec="#d6d4cf", lw=0.8, clip_on=False, zorder=2))
    ax.add_patch(Rectangle((x, y), 0.007, h, fc=col, ec="none", clip_on=False, zorder=3))
    ax.text(x + 0.020, y + h - 0.030, title, fontsize=7.0, fontweight="bold", color=INK, va="top", zorder=4)
    ax.text(x + 0.020, y + h - 0.074, body, fontsize=6.2, color=INK2, va="top", linespacing=1.35, zorder=4)
fig, ax = plt.subplots(figsize=(7.4, 5.0)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
xs = [0.01, 0.258, 0.506, 0.754]; W = 0.236
phases = [("Data", "inputs"), ("Prompting", "two routes"),
          ("Measurement", "tests vs noise"), ("Analysis", "interpretation")]
cards = [
    [("Two taxonomies", "Amazon   6 → 64\nDBpedia  9 → 70"),
     ("Stratified sample", "500 items each\nfixed seed"),
     ("Four open LLMs", "Qwen2.5-3B/7B, Phi-3.5,\nOLMo-2-7B (one T4)")],
    [("Route A · top-down", "level 1 → level 2\nletter-option scores"),
     ("Route B · direct", "all 64 / 70 leaves\n3 list layouts"),
     ("Perturbations", "shuffle, drop option,\n4 samples (T = 0.7)")],
    [("Coherence tests", "T1 child → parent\nT2 order · T3 option"),
     ("Noise anchoring", "excess = violation\n− resampling noise"),
     ("Competence gate", "direct ≥ ½ top-down;\nfailures reported apart")],
    [("Direct just harder?", "split by confidence\nand by correct route"),
     ("Order and layout", "reordering effects,\npositional collapse"),
     ("Error signal", "AUROC, selective acc.,\nreconciliation")],
]
top = 0.93
for i, (x, (name, sub), col, cs) in enumerate(zip(xs, phases, PH, cards)):
    # header band
    ax.add_patch(FancyBboxPatch((x, top - 0.085), W, 0.085, boxstyle="round,pad=0,rounding_size=0.014",
                                fc=col, ec="none", clip_on=False, zorder=2))
    ax.add_patch(Circle((x + 0.03, top - 0.0425), 0.021, fc="white", ec="none", zorder=3, clip_on=False))
    ax.text(x + 0.03, top - 0.0425, str(i + 1), ha="center", va="center", fontsize=8.5, fontweight="bold", color=col, zorder=4)
    ax.text(x + 0.060, top - 0.031, name, fontsize=8.2, fontweight="bold", color="white", va="center", zorder=4)
    ax.text(x + 0.060, top - 0.062, sub, fontsize=6.2, color="white", va="center", zorder=4, style="italic")
    # column background
    ax.add_patch(FancyBboxPatch((x, 0.235), W, top - 0.095 - 0.235, boxstyle="round,pad=0,rounding_size=0.014",
                                fc="#f6f5f2", ec="none", clip_on=False, zorder=1))
    ch, gap = 0.155, 0.032
    for k, (t, b_) in enumerate(cs):
        yk = top - 0.11 - (k + 1) * ch - k * gap
        card(ax, x + 0.012, yk, W - 0.024, ch, t, b_, col)
        if k < 2:
            ax.add_patch(FancyArrowPatch((x + W / 2, yk), (x + W / 2, yk - gap), arrowstyle="-|>", mutation_scale=7,
                                         lw=0.8, color="#a9a7a1", clip_on=False, zorder=2))
# findings strip
ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.17, boxstyle="round,pad=0,rounding_size=0.014",
                            fc="white", ec=INK2, lw=0.8, clip_on=False, zorder=1))
ax.text(0.04, 0.162, "Key findings (gated runs)", fontsize=7.4, fontweight="bold", color=INK, va="center")
finds = [("15–49 pts", "T1 contradiction\nabove noise"), ("25–59 %", "of contradictions:\ndirect route right"),
         ("44–89 %", "direct answers changed\nby reordering"), ("+3 to +10", "AUROC from\ndisagreement flag")]
for k, ((big, small), col) in enumerate(zip(finds, PH)):
    fx = 0.04 + k * 0.24
    ax.text(fx, 0.115, big, fontsize=10.5, fontweight="bold", color=col, va="center")
    ax.text(fx, 0.055, small, fontsize=6.3, color=INK2, va="center", linespacing=1.25)
save(fig, "fig1_flow")

# ---------------------------------------------------------------- Fig 2: architecture / tests
fig, ax = plt.subplots(figsize=(7.4, 4.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.005, 0.40, 0.12, 0.22, "Input text x\n(review or\nabstract)", fc="white", fs=7.5)
box(ax, 0.17, 0.66, 0.20, 0.22, "Level-1 prompt\nletter options\n→ p(parent | x)", fc="#e9f1fb", ec=BLUE, fs=7.5)
box(ax, 0.41, 0.66, 0.20, 0.22, "Level-2 prompt\nfor each parent\n→ p(child | x, parent)", fc="#e9f1fb", ec=BLUE, fs=7.5)
ax.text(0.39, 0.93, "Route A: top-down", ha="center", color=BLUE, fontweight="bold", fontsize=8.5)
box(ax, 0.17, 0.10, 0.44, 0.24, "Direct prompt: all 64 / 70 leaves as\n'parent > child', numbered; 3 layouts\n(canonical | grouped-shuffled | shuffled)\n→ greedy answer + 4 samples (T = 0.7)",
    fc="#fdeee6", ec=ORANGE, fs=7.5)
ax.text(0.39, 0.385, "Route B: direct", ha="center", color=ORANGE, fontweight="bold", fontsize=8.5)
arrow(ax, 0.125, 0.56, 0.17, 0.74); arrow(ax, 0.125, 0.46, 0.17, 0.24); arrow(ax, 0.37, 0.77, 0.41, 0.77)
box(ax, 0.66, 0.02, 0.33, 0.94, "", fc="white", ec=INK2)
ax.text(0.825, 0.915, "Coherence tests (target = 0)", ha="center", fontweight="bold", fontsize=7.8)
tests = [("T1  child → parent", "direct leaf's parent =\ntop-down parent?"),
         ("T2  order invariance", "same answer after\nshuffling options?"),
         ("T3  irrelevant option", "same parent after dropping an\nunchosen option?"),
         ("Noise anchor", "excess = violation\n− max(resampling noise)"),
         ("Error signal", "flag items where\nRoute A ≠ Route B")]
for i, (a, b) in enumerate(tests):
    y = 0.83 - i * 0.172
    ax.text(0.68, y, a, fontsize=7.6, fontweight="bold", color=AQUA if i >= 3 else INK, va="center")
    ax.text(0.68, y - 0.035, b, fontsize=6.6, color=INK2, va="top", linespacing=1.2)
arrow(ax, 0.61, 0.77, 0.66, 0.70); arrow(ax, 0.61, 0.22, 0.66, 0.30)
save(fig, "fig2_architecture")

# ---------------------------------------------------------------- Fig 3: contradiction vs noise
fig, ax = plt.subplots(figsize=(7.2, 3.0))
x = np.arange(len(ORDER)); wd = 0.36
viol = [M[t]["A1_viol"][0] for t in ORDER]; lo = [M[t]["A1_viol"][1] for t in ORDER]; hi = [M[t]["A1_viol"][2] for t in ORDER]
noise = [max(M[t]["A1_noise_L1"], M[t]["A1_noise_flat"]) for t in ORDER]
ax.bar(x - wd / 2 - 0.01, viol, wd, color=BLUE, label="Observed contradiction (T1)", zorder=3)
ax.errorbar(x - wd / 2 - 0.01, viol, yerr=[np.subtract(viol, lo), np.subtract(hi, viol)], fmt="none", ecolor=INK, lw=0.8, capsize=2, zorder=4)
ax.bar(x + wd / 2 + 0.01, noise, wd, color=GRAY, label="Resampling noise", zorder=3)
for i, t in enumerate(ORDER):
    ax.text(i - wd / 2 - 0.01, hi[i] + 2, f"{viol[i]:.0f}", ha="center", fontsize=7, color=INK)
ax.axvline(4.5, color=INK2, lw=0.8, ls="--")
ax.text(2.0, 101, "pass competence gate", ha="center", fontsize=7.5, color=INK2)
ax.text(6.0, 101, "fail competence gate", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels([lab(t) for t in ORDER], fontsize=7.5)
ax.set_ylabel("% of items"); ax.set_ylim(0, 106); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
ax.legend(frameon=False, loc="upper left", fontsize=7.5, bbox_to_anchor=(0.0, 0.93))
save(fig, "fig3_contradiction")

# ---------------------------------------------------------------- Fig 4: confidence split + who is right
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
x = np.arange(len(GATED)); wd = 0.36
c = [M[t]["A1_viol_confident"][0] for t in GATED]; a = [M[t]["A1_viol_ambiguous"][0] for t in GATED]
a1.bar(x - wd / 2 - 0.01, c, wd, color=BLUE, label="Top-level confidence ≥ 0.99", zorder=3)
a1.bar(x + wd / 2 + 0.01, a, wd, color=ORANGE, label="Top-level confidence < 0.99", zorder=3)
for i in range(len(GATED)):
    a1.text(i - wd / 2 - 0.01, c[i] + 1.5, f"{c[i]:.0f}", ha="center", fontsize=7)
    a1.text(i + wd / 2 + 0.01, a[i] + 1.5, f"{a[i]:.0f}", ha="center", fontsize=7)
a1.set_xticks(x); a1.set_xticklabels([lab(t) for t in GATED], fontsize=7)
a1.set_ylabel("Contradiction rate (%)"); a1.set_ylim(0, 100); a1.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
a1.legend(frameon=False, fontsize=7, ncol=1, loc="lower center", bbox_to_anchor=(0.5, 1.0)); a1.set_title("(a) Contradiction by confidence", fontsize=8.5, loc="left", pad=30)
fr = [M[t]["disagree_flat_right"] for t in GATED]; lr = [M[t]["disagree_L1_right"] for t in GATED]; bw = [M[t]["disagree_both_wrong"] for t in GATED]
y = np.arange(len(GATED))[::-1]; h = 0.6
a2.barh(y, lr, h, color=BLUE, label="Top-down right", edgecolor="white", lw=1.5)
a2.barh(y, fr, h, left=lr, color=ORANGE, label="Direct right", edgecolor="white", lw=1.5)
a2.barh(y, bw, h, left=np.add(lr, fr), color=GRAY, label="Both wrong", edgecolor="white", lw=1.5)
for i in range(len(GATED)):
    a2.text(lr[i] / 2, y[i], f"{lr[i]:.0f}", ha="center", va="center", fontsize=7, color="white")
    a2.text(lr[i] + fr[i] / 2, y[i], f"{fr[i]:.0f}", ha="center", va="center", fontsize=7, color="white")
a2.set_yticks(y); a2.set_yticklabels([lab(t).replace("\n", " ") for t in GATED], fontsize=7)
a2.set_xlim(0, 100); a2.set_xlabel("% of contradicting items")
a2.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0))
a2.set_title("(b) Which route is correct?", fontsize=8.5, loc="left", pad=16)
fig.tight_layout(w_pad=2.0); save(fig, "fig4_confidence_right")

# ---------------------------------------------------------------- Fig 5: order, layout, collapse
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.4))
x = np.arange(len(ORDER)); wd = 0.36
of = [M[t]["order_flat"][0] for t in ORDER]; nf = [M[t]["flat_leaf_noise"] for t in ORDER]
a1.bar(x - wd / 2 - 0.01, of, wd, color=BLUE, label="Answer changed by reordering", zorder=3)
a1.bar(x + wd / 2 + 0.01, nf, wd, color=GRAY, label="Resampling noise", zorder=3)
a1.axvline(4.5, color=INK2, lw=0.8, ls="--")
a1.set_xticks(x); a1.set_xticklabels([lab(t) for t in ORDER], fontsize=7.5)
a1.set_ylabel("% of items (direct route)"); a1.set_ylim(0, 105); a1.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
a1.legend(frameon=False, fontsize=7, loc="upper left", ncol=2); a1.set_ylim(0, 115); a1.set_title("(a) Order sensitivity (T2)", fontsize=8.5, loc="left")
mc = [M[t]["maxshare_canon"] for t in ORDER]; mg = [M[t]["maxshare_gshuf"] for t in ORDER]
a2.bar(x - wd / 2 - 0.01, mc, wd, color=ORANGE, label="Canonical (sorted) list", zorder=3)
a2.bar(x + wd / 2 + 0.01, mg, wd, color=AQUA, label="Grouped-shuffled list", zorder=3)
for i in range(len(ORDER)):
    if mc[i] > 15: a2.text(i - wd / 2 - 0.01, mc[i] + 1.5, f"{mc[i]:.0f}", ha="center", fontsize=7)
a2.axvline(4.5, color=INK2, lw=0.8, ls="--")
a2.set_xticks(x); a2.set_xticklabels([lab(t) for t in ORDER], fontsize=7.5)
a2.set_ylabel("Share of most frequent answer (%)"); a2.set_ylim(0, 65); a2.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
a2.legend(frameon=False, fontsize=7, loc="upper left"); a2.set_title("(b) Positional collapse", fontsize=8.5, loc="left")
fig.tight_layout(h_pad=1.8); save(fig, "fig5_order_layout")

# ---------------------------------------------------------------- Fig 6: selective accuracy curves
fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.3), sharey=False)
for ax, t in zip(axs, GATED):
    cv = CUR[t]; cov = 100 * np.array(cv["cov"])
    ax.plot(cov, cv["conf"], color=GRAY, lw=2, label="Confidence only")
    ax.plot(cov, cv["rule"], color=BLUE, lw=2, label="Disagreement + confidence")
    ax.set_title(lab(t).replace("\n", " "), fontsize=7.5)
    ax.set_xlabel("Coverage (%)", fontsize=7); ax.tick_params(labelsize=6.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_xlim(10, 100)
axs[0].set_ylabel("Accuracy on retained items (%)", fontsize=7)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=7.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.98))
fig.tight_layout(w_pad=0.6); save(fig, "fig6_selective")
print("done", sorted(os.listdir(OUT)))
