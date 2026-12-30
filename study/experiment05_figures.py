"""Optional Matplotlib figures from verified Experiment 05 scores."""
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .experiment05_diagnostics import matched_words, semantic_contrasts, word_effect

INK, GRAY, LINE = "#142e43", "#486073", "#dce5eb"
BEFORE, AFTER = "#00796b", "#bb460a"
METRICS = ("target_next", "correct")


def canvas(title, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.1))
    fig.text(.035, .94, title, size=20, weight="bold", color=INK)
    fig.text(.035, .885, subtitle, size=12, color=GRAY)
    for ax, name in zip(axes, ("Switched immediately to the rival", "Completed the exact proof")):
        ax.set_title(name, loc="left", size=13, weight="bold", color=INK, pad=13)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=GRAY, labelsize=10)
        ax.set_axisbelow(True)
    fig.add_artist(Line2D([.035, .965], [.123, .123], transform=fig.transFigure, color=LINE))
    return fig, axes


def save(fig, folder, name, notes):
    for y, line in zip((.075, .032), notes):
        fig.text(.035, y, line, size=9.6, color=GRAY)
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=150, metadata={"CreationDate": None} if suffix=="pdf" else {})
    plt.close(fig)


def draw(rows, folder):
    folder.mkdir(exist_ok=True, parents=True)
    fig, axes = canvas("When does moving the rival disrupt a proof?",
                       "Qwen3.5-4B   /   Experiment 05      •      The model was given the correct first rule (S).")
    fig.subplots_adjust(left=.077, right=.972, top=.68, bottom=.21, wspace=.23)
    for ax, metric in zip(axes, METRICS):
        for later, color, style, text in ((True, AFTER, "o-", "after"), (False, BEFORE, "s--", "before")):
            vals = [100*mean(r[metric] for r in rows if r["live"] and (r["dn"]>0)==later
                             and (r["dr"]>0)==side) for side in (False, True)]
            ax.plot([0,1], vals, style, color=color, lw=2.7, ms=9,
                    label=f"Correct continuation (N) {text} S")
            for x, v in enumerate(vals):
                above = (x == 1) == later if metric == "target_next" else (x == 0) == later
                ax.annotate(f"{v:.1f}%", (x,v), xytext=(0, 10 if above else -19),
                            textcoords="offset points", ha="center", color=color, weight="bold", size=11)
        ax.set(xlim=(-.19,1.19), ylim=(0,80))
        ax.set_xticks([0,1], ["Rival before S","Rival after S"])
        ax.set_yticks(range(0,81,20), [f"{i}%" for i in range(0,81,20)])
        ax.grid(axis="y", color=LINE)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(.03,.81),
               frameon=False, ncol=2, labelcolor="linecolor", prop={"weight":"bold","size":11})
    save(fig, folder, "order-interaction", [
        "Each point pools 384 trials across 48 graphs with a competing rule. Both distance assignments have equal weight.",
        "The same graphs contribute to multiple points. Source is the verified Experiment 05 run."])

    fig, axes = canvas("When does familiar wording help?",
                       "Qwen3.5-4B   /   Experiment 05      •      Semantic minus permuted control, in percentage points")
    fig.subplots_adjust(left=.198, right=.97, top=.715, bottom=.26, wspace=.19)
    contrasts = semantic_contrasts(matched_words(rows))[1:4]
    for ax, metric in zip(axes, METRICS):
        ax.set(xlim=(-20,20), ylim=(-.56,2.7))
        ax.set_xticks(range(-20,21,10))
        ax.set_yticks([2,1,0], ["N before S", "N after S", "Before minus after"] if ax is axes[0] else [])
        ax.grid(axis="x", color=LINE)
        ax.axvline(0, color=GRAY, lw=1.2)
        ax.axhline(.5, color=LINE)
        for y, color, (_, pairs, factors) in zip((2,1,0), (BEFORE, AFTER, INK), contrasts):
            result = word_effect(pairs, metric, *factors)
            v = 100*result["estimate"]
            lo, hi = [100*x for x in result["interval95"]]
            ax.errorbar(v, y, xerr=[[v-lo],[hi-v]], color=color, lw=2, capsize=4,
                        fmt="D" if y==0 else "o", ms=8)
            ax.annotate(f"{v:+.2f}" if abs(v) > .001 else "0.00", (v,y), xytext=(0,12),
                        textcoords="offset points", ha="center", weight="bold", size=11, color=color,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.set_xlabel("← Fewer switches" if ax is axes[0] else "More exact proofs →", labelpad=9, color=GRAY)
    fig.text(.035,.807,"N is the correct continuation. S is the supplied first rule. Each position includes 384 matched pairs.",
             color=INK, size=11)
    save(fig, folder, "semantic-position", [
        "Whiskers show exploratory 95% intervals from 5,000 paired bootstrap draws over 16 categories. All layouts have a live rival.",
        "The bottom row compares the two effects directly. This split was identified after inspecting the data."])
