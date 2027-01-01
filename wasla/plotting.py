"""Plots of one episode (a day): activity, link used, dropped calls, data left, cost."""
import matplotlib.pyplot as plt  # no backend forced here: demo.py needs a real window
import numpy as np

from wasla.env import ACT_NAMES, CAP, SHORT_NAMES

LINK_COLORS = ["#2E7DD7", "#8E6CC8", "#E0703C", "#2BA6A0", "#555555"]
ACT_COLORS = ["#EDEDED", "#B5D4F4", "#F0997B", "#3BA55C", "#EF9F27", "#D4537E"]


def episode_figure(history, title=None, total_steps=144):
    n = len(history)
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(11, 5.4), sharex=True,
                                     gridspec_kw={"height_ratios": [0.5, 0.9, 1.4]})
    for i, h in enumerate(history):
        a0.add_patch(plt.Rectangle((i, 0), 1, 1, color=ACT_COLORS[h["activity"]], lw=0))
        a1.add_patch(plt.Rectangle((i, 0.1), 1, 0.8, color=LINK_COLORS[h["link"]], lw=0))
        if not h["up"][0]:
            a1.add_patch(plt.Rectangle((i, 0.92), 1, 0.08, color="#D64545", lw=0))
        if h["dropped"]:
            a1.plot(i + 0.5, 0.5, marker="x", color="white", ms=7, mew=2.5)
            a1.plot(i + 0.5, 0.5, marker="x", color="#D64545", ms=6, mew=1.6)
    a0.set_ylim(0, 1); a0.set_yticks([]); a0.set_ylabel("Activity", rotation=0, ha="right", va="center")
    a1.set_ylim(0, 1); a1.set_yticks([]); a1.set_ylabel("Link used", rotation=0, ha="right", va="center")
    h0 = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ACT_COLORS[1:]]
    a0.legend(h0, ACT_NAMES[1:], ncol=5, fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    h1 = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LINK_COLORS]
    a1.legend(h1 + [plt.Line2D([], [], marker="x", color="#D64545", ls="", mew=1.6)],
              SHORT_NAMES + ["call dropped"], ncol=6, fontsize=7.5, frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.0))
    x = np.arange(n) + 0.5
    used = np.array([h["used_gb"] for h in history])
    for i, lab in [(1, "Private (10 GB fair use)"), (2, "Alfa (3 GB)"), (3, "Touch (2 GB)")]:
        a2.plot(x, 100 * np.clip(1 - used[:, i] / CAP[i], 0, 1), color=LINK_COLORS[i], lw=2, label=f"{lab} left")
    a2.set_ylim(0, 105); a2.set_ylabel("Data left (%)")
    ax2 = a2.twinx()
    ax2.plot(x, np.cumsum([h["cost"] for h in history]), color="#222222", lw=1.5, ls="--", label="cost so far ($)")
    ax2.set_ylabel("Cost ($)")
    l1, b1 = a2.get_legend_handles_labels(); l2, b2 = ax2.get_legend_handles_labels()
    a2.legend(l1 + l2, b1 + b2, fontsize=7.5, frameon=False, loc="lower left", ncol=2)
    ticks = list(range(0, max(n, total_steps) + 1, 18))
    a2.set_xticks(ticks); a2.set_xticklabels([f"{(t * 10 // 60) % 24:02d}h" for t in ticks])
    a2.set_xlim(0, max(n, total_steps))
    a2.set_xlabel("Time of day (red line on top of 'Link used' = Ogero down)")
    for a in (a0, a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    if title:
        a0.set_title(title, fontsize=10.5, loc="left", pad=22)
    fig.tight_layout()
    return fig


def fig_to_array(fig):
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return arr
