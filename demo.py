"""
Wasla live demo (GUI): watch the router choose a link every 10 minutes.

    python demo.py                           # DQN (history 4, seed 0) on test day 10003
    python demo.py --agent compare           # DQN and the hand-written rule on the same day
    python demo.py --day 10012 --history 8 --seed 2
    python demo.py --agent compare --save demo.gif      # save an animation for the video

In the window: Play/Pause (SPACE), < Step / Step > (LEFT / RIGHT), Restart (R),
< Day / Day > (test days 10000-10029), History 1/4/8, Seed 0-4, Agent DQN / Rule / Compare.
Uses the trained models in runs/history<H>/seed<S>/model.zip; nothing is retrained.
"""
import argparse
import os

import matplotlib
import numpy as np


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["dqn", "rule", "compare"], default="dqn")
    p.add_argument("--history", type=int, choices=[1, 4, 8], default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--day", type=int, default=10003, help="test day 10000-10029 (never seen in training)")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--speed", type=float, default=4.0, help="steps per second")
    p.add_argument("--save", default=None, help="save an animation (.gif or .mp4) instead of opening the window")
    return p.parse_args()


args = parse()
if args.save:
    matplotlib.use("Agg")
else:
    try:  # make sure a real window opens (Tk ships with the standard Python on Windows)
        matplotlib.use("TkAgg")
    except Exception:
        pass
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.widgets import Button, RadioButtons  # noqa: E402

from wasla.baselines import RulePolicy  # noqa: E402
from wasla.env import ACTIVITIES, CAP, LATENCY, PRICE, SHORT_NAMES, WaslaEnv  # noqa: E402
from wasla.evaluation import baseline_policy  # noqa: E402
from wasla.explain import explain_episode  # noqa: E402
from wasla.plotting import ACT_COLORS, LINK_COLORS  # noqa: E402

DARK, GREY = "#22272E", "#D9D9D9"
DAYS = list(range(10000, 10030))
_models = {}
S = {"agent": args.agent, "h": args.history, "seed": args.seed, "day": args.day, "t": 0, "playing": True,
     "eps": [], "msg": ""}


def model_path(h, s):
    return os.path.join(args.runs_dir, f"history{h}", f"seed{s}", "model.zip")


def load_model(h, s):
    if (h, s) not in _models:
        from stable_baselines3 import DQN
        p = model_path(h, s)
        _models[(h, s)] = DQN.load(p, device="cpu") if os.path.exists(p) else None
    return _models[(h, s)]


def recompute():
    S["t"], S["msg"], eps = 0, "", []
    if S["agent"] in ("dqn", "compare"):
        m = load_model(S["h"], S["seed"])
        if m is None:
            S["msg"] = f"No model at {model_path(S['h'], S['seed'])}: showing the rule."
        else:
            from wasla.evaluation import q_values, sb3_policy
            rows, _ = explain_episode(WaslaEnv(history=S["h"]), sb3_policy(m), S["day"], qfun=lambda o: q_values(m, o))
            eps.append((rows, f"DQN (history {S['h']}, seed {S['seed']})"))
    if S["agent"] in ("rule", "compare") or not eps:
        rows, _ = explain_episode(WaslaEnv(history=S["h"]), baseline_policy(RulePolicy()), S["day"])
        eps.append((rows, "Hand-written rule"))
    S["eps"] = eps


# ============================================================================ drawing
def draw_net(ax, rows, t, name):
    ax.clear(); ax.set_xlim(0, 10); ax.set_ylim(0, 6.3); ax.axis("off")
    r = rows[t]
    a = r["link_id"]
    ax.text(0.05, 6.05, name, fontsize=11, weight="bold", color=DARK)
    left = {1: r["private_left_%"], 2: r["alfa_left_%"], 3: r["touch_left_%"]}
    for i in range(5):
        y = 4.9 - i * 1.15
        down = (i == 0 and not r["ogero_up"])
        on = i == a
        fc = LINK_COLORS[i] if on else ("#F3D6D6" if down else "#EEF0F3")
        ax.add_patch(FancyBboxPatch((0.1, y), 2.9, 0.95, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc,
                                    ec=DARK if on else "#AAB", lw=2 if on else 0.8))
        tc = "white" if on else DARK
        ax.text(0.25, y + 0.66, SHORT_NAMES[i] + ("  (in use)" if on else ""), fontsize=9.5, weight="bold", color=tc)
        status = "DOWN (power cut)" if down else f"{r[f'measured_{SHORT_NAMES[i]}']:.1f} Mbps measured"
        price = "flat" if PRICE[i] == 0 else f"${PRICE[i]:.2f}/GB"
        ax.text(0.25, y + 0.25, f"{status} · {price} · {LATENCY[i]:.0f} ms", fontsize=7.6, color=tc)
        if i in left:
            ax.add_patch(Rectangle((2.25, y + 0.62), 0.65, 0.12, fc="white", ec=tc, lw=0.6))
            ax.add_patch(Rectangle((2.25, y + 0.62), 0.65 * left[i] / 100, 0.12, fc="#3BA55C" if left[i] > 20 else "#E08A3C"))
        ax.plot([3.0, 4.3], [y + 0.47, 2.95], color=LINK_COLORS[i] if on else "#C8CCD2", lw=3.5 if on else 0.8,
                ls="-" if on else (":" if down else "--"), zorder=0)
    ax.add_patch(FancyBboxPatch((4.3, 2.4), 1.6, 1.1, boxstyle="round,pad=0.03,rounding_size=0.15", fc="#E4E0F6", ec=DARK))
    ax.text(5.1, 3.05, "Router", ha="center", fontsize=10.5, weight="bold"); ax.text(5.1, 2.65, "agent", ha="center", fontsize=8.5)
    ax.plot([5.9, 7.0], [2.95, 2.95], color=LINK_COLORS[a], lw=3.5)
    act = r["activity"]
    q = r["quality"]
    bad = r["dropped"] or q < 0.5
    ax.add_patch(FancyBboxPatch((7.0, 1.9), 2.8, 2.1, boxstyle="round,pad=0.03,rounding_size=0.15",
                                fc="#FBE3E3" if bad else "#E3F3E6", ec=DARK, lw=1.5))
    ax.text(8.4, 3.6, "House", ha="center", fontsize=10.5, weight="bold")
    ax.text(8.4, 3.15, act, ha="center", fontsize=10, color=DARK)
    need = ACTIVITIES[[x[0] for x in ACTIVITIES].index(act)][1]
    ax.text(8.4, 2.75, f"needs {need:.0f} Mbps" if need else "nothing to do", ha="center", fontsize=8.5)
    status = "CALL DROPPED" if r["dropped"] else ("idle" if need == 0 else f"quality {100 * q:.0f}%")
    ax.text(8.4, 2.25, status, ha="center", fontsize=10, weight="bold", color="#C0392B" if bad else "#2E7D32")
    cost = sum(x["cost_$"] for x in rows[: t + 1]); drops = sum(x["dropped"] for x in rows[: t + 1])
    ax.text(9.95, 0.35, f"cost today ${cost:.2f}  |  calls dropped {drops}", ha="right", fontsize=9.5,
            color="#C0392B" if drops else DARK)
    rd = r["reading"]
    ax.text(3.3, 0.35, rd if len(rd) < 70 else rd[:67] + "...", fontsize=8.5, style="italic", color="#333")


def draw_q(ax, rows, t):
    ax.clear()
    r = rows[t]
    if "Q[Ogero]" not in r:
        ax.axis("off"); ax.text(0.5, 0.5, "The hand-written rule has no Q-values:\nit follows fixed if/else rules.",
                                ha="center", va="center", fontsize=10, color="#555"); return
    q = np.array([r[f"Q[{n}]"] for n in SHORT_NAMES])
    b = int(np.argmax(q)); base = q.min() - 0.5
    ax.barh(range(5), q - base, left=base, color=[LINK_COLORS[i] if i == b else "#C3CEDB" for i in range(5)])
    for i, v in enumerate(q):
        ax.text(v + 0.03, i, f"{v:.2f}" + ("  <- chosen" if i == b else ""), va="center", fontsize=8.5, weight="bold" if i == b else None)
    ax.set_yticks(range(5)); ax.set_yticklabels(SHORT_NAMES, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(base, q.max() + 1.2); ax.tick_params(axis="x", labelsize=8)
    ax.set_title("Q-values this step (expected future return)", fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)


def draw_hist(ax, rows, t):
    ax.clear()
    H = S["h"] if S["agent"] != "rule" else 1
    k0 = max(0, t - 7)
    xs = np.arange(k0, t + 1)
    for i in range(5):
        ys = [rows[k][f"measured_{SHORT_NAMES[i]}"] for k in xs]
        ax.plot(xs - t, ys, color=LINK_COLORS[i], lw=1.8, marker="o", ms=3, label=SHORT_NAMES[i])
    ax.axvspan(-H + 0.5, 0.5, color="#FFF2B3", alpha=0.6, lw=0)
    ax.set_yscale("log"); ax.set_ylim(0.3, 150); ax.set_xlim(-7.5, 0.5)
    ax.set_xticks(range(-7, 1)); ax.set_xticklabels([f"{10 * k}m" if k else "now" for k in range(-7, 1)], fontsize=7.5)
    ax.set_ylabel("Mbps (log)", fontsize=8.5); ax.tick_params(axis="y", labelsize=7.5)
    who = "rule sees only 'now'" if S["agent"] == "rule" else f"yellow = the {H} the agent sees"
    ax.set_title(f"Measured speeds, last 80 min ({who})", fontsize=9, loc="left")
    ax.legend(fontsize=7, ncol=5, frameon=False, loc="lower left", bbox_to_anchor=(0, -0.42))
    ax.spines[["top", "right"]].set_visible(False)


def draw_strip(ax, t):
    ax.clear()
    eps = S["eps"]; n = len(eps[0][0])
    for k, (rows, name) in enumerate(eps):
        y = 2 * (len(eps) - 1 - k)
        for i in range(n):
            ax.add_patch(Rectangle((i, y + 1.05), 1, 0.7, fc=ACT_COLORS[[x[0] for x in ACTIVITIES].index(rows[i]["activity"])]
                                   if i <= t else "#F4F4F4", lw=0))
            ax.add_patch(Rectangle((i, y + 0.1), 1, 0.85, fc=LINK_COLORS[rows[i]["link_id"]] if i <= t else "#F4F4F4", lw=0))
            if i <= t and rows[i]["dropped"]:
                ax.plot(i + 0.5, y + 0.5, marker="x", color="#C0392B", ms=6, mew=2)
        ax.text(-1, y + 1.4, "activity", ha="right", va="center", fontsize=7.5)
        ax.text(-1, y + 0.5, "DQN" if name.startswith("DQN") else "Rule", ha="right", va="center", fontsize=9, weight="bold")
        qual = [x["quality"] for x in rows[: t + 1] if ACTIVITIES[[a[0] for a in ACTIVITIES].index(x["activity"])][1] > 0]
        ax.text(n + 1, y + 0.9, f"${sum(x['cost_$'] for x in rows[: t + 1]):.2f}\n{sum(x['dropped'] for x in rows[: t + 1])} dropped\n"
                f"quality {100 * np.mean(qual) if qual else 100:.0f}%", fontsize=8, va="center")
    ax.axvline(t + 1, color=DARK, lw=1.2)
    ax.set_xlim(0, n); ax.set_ylim(0, 2 * len(eps)); ax.set_yticks([])
    ticks = list(range(0, n + 1, 18)); ax.set_xticks(ticks); ax.set_xticklabels([f"{(k * 10 // 60) % 24:02d}h" for k in ticks], fontsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    hs = [Rectangle((0, 0), 1, 1, color=c) for c in LINK_COLORS]
    ax.legend(hs, SHORT_NAMES, ncol=5, fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))


fig = plt.figure(figsize=(15, 9))
try:
    fig.canvas.manager.set_window_title("Wasla - live demo")
except Exception:
    pass
ax_head = fig.add_axes([0.03, 0.94, 0.94, 0.045]); ax_head.axis("off")
ax_n1 = fig.add_axes([0.02, 0.36, 0.6, 0.56])
ax_n2 = fig.add_axes([0.02, 0.36, 0.6, 0.0])
ax_q = fig.add_axes([0.70, 0.66, 0.27, 0.25])
ax_hs = fig.add_axes([0.70, 0.40, 0.27, 0.18])
ax_s = fig.add_axes([0.07, 0.13, 0.80, 0.14])


def render():
    eps = S["eps"]; n = len(eps[0][0]); t = min(S["t"], n - 1)
    r0 = eps[0][0][t]
    mode = {"dqn": "DQN agent", "rule": "Hand-written rule", "compare": "DQN vs rule"}[S["agent"]]
    ax_head.clear(); ax_head.axis("off")
    ax_head.text(0, 0.5, f"Test day #{S['day']} (never seen in training)   ·   {r0['time']}   ·   step {t + 1}/{n}   ·   "
                 f"{mode}   ·   history {S['h']}   ·   training seed {S['seed']}", fontsize=12, weight="bold", va="center")
    if S["msg"]:
        ax_head.text(1, -0.7, S["msg"], fontsize=9, color="#C0392B", ha="right", transform=ax_head.transAxes)
    if len(eps) == 2:
        ax_n1.set_position([0.02, 0.645, 0.6, 0.285]); ax_n2.set_position([0.02, 0.33, 0.6, 0.285]); ax_n2.set_visible(True)
        draw_net(ax_n1, eps[0][0], t, eps[0][1]); draw_net(ax_n2, eps[1][0], t, eps[1][1])
    else:
        ax_n1.set_position([0.02, 0.33, 0.6, 0.6]); ax_n2.set_visible(False)
        draw_net(ax_n1, eps[0][0], t, eps[0][1])
    draw_q(ax_q, eps[0][0], t)
    draw_hist(ax_hs, eps[0][0], t)
    draw_strip(ax_s, t)


recompute()

if args.save:
    from matplotlib.animation import FFMpegWriter, PillowWriter
    n = len(S["eps"][0][0]); frames = list(range(n)) + [n - 1] * 6

    def frame(i):
        S["t"] = frames[i]; render(); return []
    anim = FuncAnimation(fig, frame, frames=len(frames), interval=1000 / args.speed)
    anim.save(args.save, writer=PillowWriter(fps=args.speed) if args.save.endswith(".gif") else FFMpegWriter(fps=args.speed), dpi=80)
    print("saved", args.save)
    raise SystemExit


def ctrl(x, w, label):
    return Button(fig.add_axes([x, 0.03, w, 0.045]), label)


b_prev, b_play, b_next, b_rest = ctrl(0.03, 0.07, "< Step"), ctrl(0.105, 0.08, "Pause"), ctrl(0.19, 0.07, "Step >"), ctrl(0.265, 0.07, "Restart")
b_dp, b_dn = ctrl(0.36, 0.08, "< Day"), ctrl(0.445, 0.08, "Day >")
fig.text(0.56, 0.085, "History", fontsize=9, weight="bold")
r_h = RadioButtons(fig.add_axes([0.56, 0.01, 0.06, 0.07]), ["1", "4", "8"], active=[1, 4, 8].index(S["h"]))
fig.text(0.635, 0.085, "Seed", fontsize=9, weight="bold")
r_s = RadioButtons(fig.add_axes([0.635, 0.01, 0.13, 0.07]), ["0", "1", "2", "3", "4"], active=S["seed"])
fig.text(0.785, 0.085, "Agent", fontsize=9, weight="bold")
r_a = RadioButtons(fig.add_axes([0.785, 0.01, 0.19, 0.07]), ["DQN", "Rule", "Compare"], active=["dqn", "rule", "compare"].index(S["agent"]))
for rb in (r_h, r_s, r_a):
    try:
        rb.ax.set_xticks([]); rb.ax.set_yticks([])
    except Exception:
        pass


def redraw():
    render(); fig.canvas.draw_idle()


def toggle(_=None):
    S["playing"] = not S["playing"]; b_play.label.set_text("Pause" if S["playing"] else "Play"); fig.canvas.draw_idle()


def step(d):
    S["playing"] = False; b_play.label.set_text("Play")
    S["t"] = int(np.clip(S["t"] + d, 0, len(S["eps"][0][0]) - 1)); redraw()


def reset_t(_=None):
    S["t"] = 0; redraw()


def change(**kw):
    S.update(kw); recompute(); redraw()


def day(d):
    i = (DAYS.index(S["day"]) + d) % len(DAYS) if S["day"] in DAYS else 0
    change(day=DAYS[i])


b_prev.on_clicked(lambda _: step(-1)); b_next.on_clicked(lambda _: step(1))
b_play.on_clicked(toggle); b_rest.on_clicked(reset_t)
b_dp.on_clicked(lambda _: day(-1)); b_dn.on_clicked(lambda _: day(1))
r_h.on_clicked(lambda lab: change(h=int(lab)))
r_s.on_clicked(lambda lab: change(seed=int(lab)))
r_a.on_clicked(lambda lab: change(agent=lab.lower()))
keys = {" ": toggle, "right": lambda: step(1), "left": lambda: step(-1), "r": reset_t}
fig.canvas.mpl_connect("key_press_event", lambda e: keys[e.key]() if e.key in keys else None)


def tick(_):
    if S["playing"] and S["t"] < len(S["eps"][0][0]) - 1:
        S["t"] += 1
        render()
    return []


render()
anim = FuncAnimation(fig, tick, interval=1000 / args.speed, cache_frame_data=False)
plt.show()
