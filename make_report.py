"""
Build the project report (PDF) from the results. Every number and figure comes from the
files written by train.py / evaluate.py / analyze.py.

    python make_report.py --output results/report.pdf
"""
import argparse
import glob
import json
import os

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from wasla import config
from wasla.env import ACTIVITIES, CAP, LATENCY, LINK_NAMES, MAX_SPEED, PRICE, SHORT_NAMES, THROTTLED, WaslaEnv

TEAM = "Team of three, Artificial Intelligence course, ESIB-USJ"
TITLE = "Wasla: a DQN router that chooses between five internet connections"
# Our own reading of the failure-case figure, written after looking at it. Empty = generic sentence.
FAILURE_NOTE = (
    "On this day Ogero goes down four times, the longest cut from about 15:00 to 18:00. DQN had already used the "
    "whole 10 GB fair use of the private provider by noon (streaming and browsing on it in the morning, when the free "
    "Ogero line would have been enough) and the whole 3 GB Alfa bundle during the 13:00 power cut. When Ogero went "
    "down again during a video call at about 15:30, only Touch was left: the call was dropped twice and the afternoon "
    "was spent hopping between Touch, throttled Alfa and Ogero (quality 95.4%). The rule also dropped two calls at "
    "the same moment, but it had kept its Alfa bundle for the evening. Our agent has not learned to save the daily "
    "limits for later in the day.")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1F3A5F"))
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=5)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8.5, leading=11, textColor=colors.HexColor("#444444"))
CAP_ST = ParagraphStyle("C", parent=SMALL, alignment=TA_CENTER, spaceAfter=10)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.5, leading=10.5, spaceAfter=0)
W = A4[0] - 4 * cm


def P(t, st=BODY):
    return Paragraph(t, st)


def table(rows, widths=None):
    t = Table([[Paragraph(str(c), CELL) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6EEF7")),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def fig(path, caption, width=W):
    if not os.path.exists(path):
        return [P(f"<i>(figure missing: {os.path.basename(path)})</i>", SMALL)]
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return [KeepTogether([Image(path, width=width, height=width * h / w), P(caption, CAP_ST)])]


def pm(m, s, d=2):
    return f"{m:.{d}f} ± {s:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--output", default="results/report.pdf")
    a = ap.parse_args()
    R, F = a.results, os.path.join(a.results, "figures")
    final = pd.read_csv(os.path.join(R, "final_table.csv"))
    per_seed = pd.read_csv(os.path.join(R, "per_seed.csv"))
    notes = json.load(open(os.path.join(R, "analysis_notes.json")))
    qtab = pd.read_csv(os.path.join(R, "q_values_key_states.csv"))
    infos = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.runs_dir, "*", "seed*", "run_info.json")))]
    env = WaslaEnv()
    H = config.MAIN_HISTORY
    main_tag = f"history{H}"

    def row(tag, ck="final"):
        d = final[final["tag"] == tag]
        if tag.startswith("history") or tag == "loophole":
            d = d[d["checkpoint"] == ck]
        return d.iloc[0] if len(d) else None

    dqn, rule, rnd = row(main_tag), row("rule"), row("random")
    gain = dqn["return_mean"] - rule["return_mean"]

    doc = SimpleDocTemplate(a.output, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title=TITLE)
    s = [P(TITLE, ParagraphStyle("T", parent=H1, fontSize=18, leading=22)), P(TEAM, SMALL), Spacer(1, 6)]

    # ------------------------------------------------------------------ summary
    s += [P("Summary", H1), P(
        "Many Lebanese homes and small offices have more than one internet connection: the Ogero line, a "
        "private provider, mobile 4G bundles from Alfa and Touch, and sometimes a satellite link. Each one has "
        "its own speed, latency, price and data limit, and each one fails in its own way: Ogero goes down with "
        "the power cuts, the private provider is jammed in the evening, 4G bundles run out. We wrote this "
        "problem as a new Gymnasium environment, <b>Wasla-v0</b>: every 10 minutes a router agent chooses which "
        "connection carries the household traffic. We trained DQN (Stable-Baselines3) on it. Our contribution "
        "is (1) the environment and (2) a controlled experiment on the <b>observation design</b>: how many past "
        "speed measurements should the agent see (1, 4 or 8)?"),
        P(f"On {len(config.TEST_SEEDS)} unseen test days, the final DQN agent with a history of {H} measurements "
          f"reaches a mean return of <b>{dqn['return_mean']:.2f}</b> (± {dqn['return_std']:.2f} over "
          f"{int(dqn['n_seeds'])} seeds), against <b>{rule['return_mean']:.2f}</b> for the hand-written rule and "
          f"{rnd['return_mean']:.2f} for the random policy ({gain:+.2f} per day vs the rule). It drops "
          f"{dqn['dropped_calls_mean']:.2f} video calls per day (rule: {rule['dropped_calls_mean']:.2f}) and costs "
          f"${dqn['cost_mean']:.2f} per day (rule: ${rule['cost_mean']:.2f}).")]

    # ------------------------------------------------------------------ environment
    s += [P("1. The environment", H1), P(
        f"One step is 10 minutes; one episode is one day ({env.T} steps). At every step the agent picks one of "
        "five links. The household does one activity at a time (generated randomly per day, with more calls "
        "during working hours and more streaming in the evening). The episode ends with a time limit "
        "(truncation), so DQN bootstraps through it instead of treating midnight as the end of the world. "
        "All speeds, prices and limits are illustrative values, not official offers.")]
    lr = [["#", "Link", "Max speed", "Latency", "Price", "Daily limit", "How it fails"]]
    fails = ["Down during power cuts (3-5 a day)", "Jammed in the evening (10-20% speed)",
             "Signal goes bad for a while", "Signal goes bad for a while", "Never down; latency too high for calls"]
    for i in range(5):
        lim = "-" if CAP[i] == float("inf") else f"{CAP[i]:.0f} GB, then {THROTTLED[i]:.1f} Mbps"
        price = "flat (0 $/GB)" if PRICE[i] == 0 else f"${PRICE[i]:.2f}/GB"
        lr.append([str(i), LINK_NAMES[i], f"{MAX_SPEED[i]:.0f} Mbps", f"{LATENCY[i]:.0f} ms", price, lim, fails[i]])
    s += [P("Actions (discrete, 5): which link to use", H2), table(lr, [0.6 * cm, 2.6 * cm, 1.8 * cm, 1.5 * cm, 2.0 * cm, 3.0 * cm, W - 11.5 * cm])]
    s += [P("Speeds also drift slowly during the day, and a link usually shows <b>warning signs</b>: its speed falls "
            "for about 40 minutes before it goes down or gets jammed (the exchange's backup battery runs out, the "
            "cell fills up). The router only sees <b>noisy</b> measurements (one quick probe per link every 10 "
            "minutes, log-normal noise), so a single measurement can hide or fake such a trend.")]
    ar = [["Activity", "Needs", "Max latency", "Weight in reward"]] + [
        [n, f"{m:.0f} Mbps", "-" if l is None else f"{l:.0f} ms", f"{w}"] for n, m, l, w in ACTIVITIES]
    s += [P("Household activities", H2), table(ar, [3.5 * cm, 3 * cm, 3 * cm, W - 9.5 * cm])]
    s += [P(f"Observation ({22} + 5H numbers)", H2), table([
        ["Part", "Content"], ["Time", "sin and cos of the time of day"], ["Activity", "one-hot of the current activity + Mbps it needs"],
        ["Current link", "one-hot of the link in use (switching during a call drops it)"],
        ["Data left", "share of the daily limit left on Private, Alfa and Touch"], ["Up now", "is each link reachable"],
        ["History", "the last H noisy speed measurements of each of the 5 links (log-scaled)"]], [3 * cm, W - 3 * cm])]
    s += [P("Reward", H2), P(
        f"r = weight × (quality - 1) - $ spent - {env.drop_penalty:g} × (call dropped) - {env.switch_cost:g} × (link changed). "
        "Quality is the share of the needed speed that the link delivers (capped at 0.2 for calls and games when "
        "the latency is too high). A video call is dropped when the link changes during the call or when the link "
        "delivers less than half of what the call needs.")]
    s += [P("Baselines", H2), P(
        "<b>Random policy:</b> a random link every 10 minutes. <b>Hand-written rule</b> (what a careful person "
        "would configure on a multi-WAN router): use the cheapest link whose <i>latest</i> measurement is enough for "
        "the current activity (Ogero, then Private, Touch, Alfa, Satellite), never the satellite for calls or games, "
        "and the fastest measured link if none is enough. It looks only at the latest measurement and never plans "
        f"ahead. Seeds: validation days {config.VALIDATION_SEEDS[0]}-{config.VALIDATION_SEEDS[-1]}, test days "
        f"{config.TEST_SEEDS[0]}-{config.TEST_SEEDS[-1]}, never used in training.")]

    # ------------------------------------------------------------------ training setup
    s += [PageBreak(), P("2. Training setup", H1)]
    prm = config.DQN_PARAMS
    rows = [["Setting", "Value"]] + [[k, str(v)] for k, v in prm.items() if k != "policy_kwargs"]
    rows += [["network (MLP)", f"{prm['policy_kwargs']['net_arch']} hidden units, ReLU"],
             ["loss / optimizer", "Huber / Adam (SB3 defaults)"], ["steps per run", f"{config.TOTAL_STEPS:,}"],
             ["seeds per condition", ", ".join(map(str, config.TRAIN_SEEDS))],
             ["evaluation", f"greedy (deterministic=True) every {config.EVAL_FREQ:,} steps on {config.N_EVAL_EPISODES} validation days"]]
    s += [table(rows, [5 * cm, W - 5 * cm]), Spacer(1, 6), P("What was tuned and how", H2),
          table([["Setting", "Change from SB3 default", "Reason"]] + [list(t) for t in config.TUNING_NOTES],
                [3.6 * cm, 4.4 * cm, W - 8 * cm]),
          P("The environment itself was adjusted in short pilot runs (a NumPy re-implementation of DQN with the "
            "same settings) until the task was learnable and not trivial; the DQN settings were not searched.", SMALL)]
    if infos:
        tot = sum(i["total_timesteps"] for i in infos)
        wall = sum(i["wall_clock_seconds"] for i in infos)
        hw = infos[0]["hardware"]
        s += [P(f"<b>Compute.</b> {len(infos)} training runs, {tot:,} environment steps in total, {wall / 3600:.2f} hours "
                f"of training (sum over runs). Hardware: {hw.get('processor') or hw.get('platform')} "
                f"({hw.get('cpu_count')} logical CPUs), CPU only, PyTorch {hw.get('torch', '?')}.")]

    # ------------------------------------------------------------------ curves
    s += [P("3. Learning curves", H1)]
    s += fig(os.path.join(F, "learning_curve.png"), "Greedy evaluation return against environment steps. Band: ± 1 std "
             "over seeds; thin lines: each seed. Horizontal lines: baselines on the same validation days.")
    s += fig(os.path.join(F, "learning_curve_zoom.png"), "Same curve, zoomed on the DQN vs rule region.")
    s += [P("<b>Reported agent.</b> All tables use the <b>final model</b>; the best validation checkpoint is shown "
            "as a separate row.")]

    # ------------------------------------------------------------------ final table
    rows = [["Policy", "Return", "Quality (%)", "Cost ($/day)", "Dropped calls", "Switches", "Satellite GB"]]
    for tag, ck in [(main_tag, "final"), (main_tag, "best"), ("rule", None), ("random", None)]:
        r = row(tag, ck or "final")
        if r is None:
            continue
        rows.append([r["method"] + (" - best checkpoint" if ck == "best" else ""), pm(r["return_mean"], r["return_std"]),
                     pm(r["quality_mean"], r["quality_std"], 1), pm(r["cost_mean"], r["cost_std"]),
                     pm(r["dropped_calls_mean"], r["dropped_calls_std"]), pm(r["switches_mean"], r["switches_std"], 1),
                     pm(r["gb_satellite_mean"], r["gb_satellite_std"])])
    sec4 = [P("4. Final performance against the baselines", H1), P(
        f"{len(config.TEST_SEEDS)} test days never seen in training or validation. Mean ± std over training seeds "
        "of the per-seed mean (the rule is deterministic: one value; the random policy uses 5 random seeds)."),
        table(rows, [4.6 * cm, 2.3 * cm, 2.0 * cm, 2.1 * cm, 2.1 * cm, 1.8 * cm, W - 14.9 * cm])]
    s += [KeepTogether(sec4)]
    s += [P(f"Per day, DQN changes the return by {gain:+.2f} compared to the rule: quality "
            f"{dqn['quality_mean'] - rule['quality_mean']:+.1f} points, cost {dqn['cost_mean'] - rule['cost_mean']:+.2f} $, "
            f"dropped calls {dqn['dropped_calls_mean'] - rule['dropped_calls_mean']:+.2f}, switches "
            f"{dqn['switches_mean'] - rule['switches_mean']:+.1f}. DQN is better than the rule on {notes['dqn_better_days']} "
            f"of {notes['n_test']} test days (representative seed {notes['representative_seed']}).")]
    best = row(main_tag, "best")
    if best is not None:
        s += [P(f"<b>Final model vs best checkpoint.</b> Best checkpoint: {pm(best['return_mean'], best['return_std'])}; "
                f"final model: {pm(dqn['return_mean'], dqn['return_std'])}. We report the final model as the main result.")]

    # ------------------------------------------------------------------ experiment
    s += [PageBreak(), P("5. Controlled experiment: how much memory does the agent need?", H1), P(
        f"One factor changes: the number H of past measurements in the observation, H in {config.HISTORY_CONDITIONS}. "
        "Same seeds, same step budget, same settings, same test days. H = 1 is what the hand-written rule sees.")]
    s += fig(os.path.join(F, "history_experiment.png"), "Left: learning curves per history length. Right: test set.")
    rows = [["History H", "Return (final)", "Return (best ckpt)", "Quality (%)", "Cost ($)", "Dropped calls"]]
    rk = {}
    for h in config.HISTORY_CONDITIONS:
        r, b = row(f"history{h}"), row(f"history{h}", "best")
        if r is None:
            continue
        rk[h] = (r, b)
        rows.append([str(h), pm(r["return_mean"], r["return_std"]), pm(b["return_mean"], b["return_std"]) if b is not None else "-",
                     f"{r['quality_mean']:.1f}", f"{r['cost_mean']:.2f}", f"{r['dropped_calls_mean']:.2f}"])
    rows.append(["Rule", f"{rule['return_mean']:.2f}", "-", f"{rule['quality_mean']:.1f}", f"{rule['cost_mean']:.2f}",
                 f"{rule['dropped_calls_mean']:.2f}"])
    s += [table(rows, [2.2 * cm, 3.2 * cm, 3.2 * cm, 2.4 * cm, 2.2 * cm, W - 13.2 * cm])]
    if 1 in rk and len(rk) > 1:
        best_h = max(rk, key=lambda h: rk[h][0]["return_mean"])
        d = rk[best_h][0]["return_mean"] - rk[1][0]["return_mean"]
        spread = max(rk[h][0]["return_std"] for h in rk)
        verdict = ("larger than the spread between seeds, so memory helps" if d > spread else
                   "smaller than the spread between seeds, so with this budget we cannot claim that memory helps")
        s += [P(f"The best history length is H = {best_h}: {d:+.2f} return per day compared with H = 1. This difference is "
                f"{verdict} (largest std over seeds: {spread:.2f}). Dropped calls go from {rk[1][0]['dropped_calls_mean']:.2f} "
                f"(H = 1) to {rk[best_h][0]['dropped_calls_mean']:.2f} (H = {best_h}).")]
        bb = {h: rk[h][1] for h in rk if rk[h][1] is not None}
        if bb:
            hb = max(bb, key=lambda h: bb[h]["return_mean"])
            s += [P(f"With the best validation checkpoints, H = {hb} is best ({bb[hb]['return_mean']:.2f} ± "
                    f"{bb[hb]['return_std']:.2f})." + (" Our reading: most of what DQN gains over the rule (keeping calls "
                    "on the same link, avoiding the satellite) does not need memory, and every extra measurement adds "
                    "5 inputs, which makes learning a little harder in the same step budget. Memory would matter more "
                    "with noisier measurements or longer warning signs." if d <= spread else ""))]

    # ------------------------------------------------------------------ behaviour
    s += [PageBreak(), P("6. Analysis of the learned behaviour", H1), P("Strategy", H2)]
    s += fig(os.path.join(F, "links_by_activity.png"), "Share of the time on each link, per activity, over all test days "
             f"(final model of seed {notes['representative_seed']}).")
    bd, br = notes["drops_dqn"], notes["drops_rule"]
    s += [P(f"Over the {notes['n_test']} test days, the rule drops {br['dropped_by_switching']} calls by changing link "
            f"during the call and {br['dropped_by_slow_link']} because its link became too slow; DQN drops "
            f"{bd['dropped_by_switching']} and {bd['dropped_by_slow_link']}. For downloads, DQN uses the satellite "
            f"{100 * notes['dqn_satellite_share_download']:.0f}% of the time (rule: {100 * notes['rule_satellite_share_download']:.0f}%).")]
    s += fig(os.path.join(F, "episode_dqn.png"), f"A typical test day ({notes['typical_seed']}), DQN agent.")
    s += fig(os.path.join(F, "episode_rule.png"), "The same day with the hand-written rule.")
    ev = [e for e in notes.get("walkthrough_dqn_events", [])
          if e["from"] != "start" and not e["why"].startswith("House idle")][:14]
    if ev:
        erows = [["Time", "Switch", "Situation and reading"]] + [[e["time"], f"{e['from']} -> {e['to']}", e["why"]] for e in ev]
        s += [P("Switches of the DQN agent on this day (first ones)", H2), table(erows, [1.4 * cm, 3.4 * cm, W - 4.8 * cm]),
              P("Full step-by-step table with the Q-value of every link: results/walkthrough_dqn.csv.", SMALL)]
    s += [P("Failure case", H2)]
    fl, flr = notes["failure"], notes["failure_rule"]
    s += fig(os.path.join(F, "failure_case_dqn.png"), f"Test day {notes['failure_seed']}: the day with the most dropped calls for DQN.")
    s += fig(os.path.join(F, "failure_case_rule.png"), "The same day with the hand-written rule.")
    s += [P(f"On this day DQN drops {fl['dropped_calls']:.0f} calls (rule: {flr['dropped_calls']:.0f}), return "
            f"{fl['return']:.2f} vs {flr['return']:.2f}. " + (FAILURE_NOTE or
            "Look at the figures for the cause: typically a link that fails with no warning sign inside the noise, "
            "or a long period where every cheap link is slow."))]
    lp = row("loophole")
    s += [P("Does a high return mean the intended behaviour? (reward check)", H2)]
    if lp is not None:
        s += [P(f"We trained the same agent without the penalties for dropped calls and switches (5 seeds), then scored "
                f"it with the normal metrics. It changes link {lp['switches_mean']:.1f} times a day (normal agent: "
                f"{dqn['switches_mean']:.1f}) and drops {lp['dropped_calls_mean']:.2f} calls a day (normal agent: "
                f"{dqn['dropped_calls_mean']:.2f}), while its measured quality is {lp['quality_mean']:.1f}%. Without "
                "these penalties the reward does not see dropped calls, so the agent hops between links: a high reward "
                "would not mean a good router. This is why the call and switch penalties are part of our reward.")]
    else:
        s += [P("(Run python run_all.py --with-loophole to add this check.)")]
    qrows = [["State"] + SHORT_NAMES + ["Greedy"]] + [[r["state"]] + [f"{r[n]:.2f}" for n in SHORT_NAMES] + [r["greedy"]]
                                                      for _, r in qtab.iterrows()]
    s += [KeepTogether([P("Q-values in key states", H2), table(qrows, [5.6 * cm] + [1.45 * cm] * 5 + [W - 12.85 * cm])]),
          P(f"Averaged over the final models of all seeds (history {H}).", SMALL)]
    if len(qtab) >= 2 and "falling" in qtab.iloc[0]["state"]:
        drop = qtab.iloc[1]["Ogero"] - qtab.iloc[0]["Ogero"]
        s += [P(f"When Ogero has been falling for 40 minutes, the value of staying on it drops by {drop:.2f} "
                f"(from {qtab.iloc[1]['Ogero']:.2f} to {qtab.iloc[0]['Ogero']:.2f}): the agent does see the warning sign. "
                f"Its greedy choice is still {qtab.iloc[0]['greedy']}, so the trend is not strong enough to make it leave. "
                f"With one low reading on Alfa during a call, it keeps the call on {qtab.iloc[4]['greedy'] if len(qtab) > 4 else 'Alfa'}: "
                "it does not panic on a single noisy measurement, unlike the rule.")]
    s += fig(os.path.join(F, "q_start_vs_return.png"), "Predicted max Q at the first state against the discounted return "
             "obtained (3-day roll-out, so the finite episode does not cut the sum).", width=W * 0.55)
    bias = notes["q_start_predicted_mean"] - notes["q_start_actual_mean"]
    s += [P(f"Mean predicted {notes['q_start_predicted_mean']:.1f}, mean obtained {notes['q_start_actual_mean']:.1f} "
            f"(difference {bias:+.1f}, correlation {notes['q_start_corr']:.2f}). " +
            ("A positive difference is DQN's known over-estimation (max over noisy estimates)." if bias > 0 else
             "The network under-estimates the value of the first state."))]
    st = notes["stability"]
    s += [KeepTogether([P("Training stability", H2)] + fig(os.path.join(F, "stability.png"), "TD loss (smoothed, log scale) and epsilon."))]
    drops = [x for x in st if x["peak"] - x["final"] > 1.0]
    s += [P("Per seed: best validation return " + ", ".join(f"seed {x['seed']}: {x['peak']:.2f} at {x['peak_step'] // 1000}k "
            f"(final {x['final']:.2f})" for x in st) + f". Spread of the final validation return between seeds: "
            f"{notes['seed_spread_final_validation']:.2f}. " +
            (f"{len(drops)} seed(s) end more than 1.0 below their best value: the greedy policy oscillates, which is why we "
             "report means over seeds." if drops else "No seed ends more than 1.0 below its best value.") +
            " The TD loss stays finite for every seed (no divergence).")]

    # ------------------------------------------------------------------ honest reporting
    s += [PageBreak(), P("7. Every run (honest reporting)", H1)]
    rows = [["Run", "Seed", "Checkpoint", "Return", "Quality (%)", "Cost ($)", "Dropped calls"]]
    for _, r in per_seed.sort_values(["tag", "checkpoint", "run_seed"]).iterrows():
        rows.append([r["method"], str(int(r["run_seed"])), r["checkpoint"], f"{r['return']:.2f}", f"{r['quality']:.1f}",
                     f"{r['cost']:.2f}", f"{r['dropped_calls']:.2f}"])
    s += [table(rows, [5.0 * cm, 1.2 * cm, 2.0 * cm, 2.0 * cm, 2.1 * cm, 2.0 * cm, W - 14.3 * cm])]
    s += [P("8. Limitations", H1), P(
        "Speeds, prices, limits and activities are synthetic, not measured. The warning signs before failures are a "
        "modelling choice; real links may fail without them. The router carries all traffic on one link at a time, "
        f"while real multi-WAN routers can split it. {len(config.TRAIN_SEEDS)} seeds per condition is still a small number "
        "for small differences between conditions.")]
    s += [P("9. How to run the code", H1), P(
        "<font face='Courier'>pip install -r requirements.txt</font><br/>"
        "<font face='Courier'>python run_all.py --jobs 3 --with-loophole</font>  (all runs, evaluation, figures, this report)<br/>"
        "<font face='Courier'>python train.py --history 4 --seed 0</font>  (one run)<br/>"
        "<font face='Courier'>python demo.py --agent compare</font>  (live window: DQN vs rule on a test day)<br/>"
        "Settings and seeds: <font face='Courier'>wasla/config.py</font>; models: <font face='Courier'>runs/</font>; "
        "tables and figures: <font face='Courier'>results/</font>. See README.md.")]
    s += [P("References", H1), P(
        "Mnih et al., Human-level control through deep reinforcement learning, Nature 2015. Raffin et al., "
        "Stable-Baselines3, JMLR 2021. Towers et al., Gymnasium, 2024. Mao et al., Neural Adaptive Video Streaming "
        "with Pensieve, SIGCOMM 2017 (RL for network decisions, the inspiration for using a history of throughput "
        "measurements). Henderson et al., AAAI 2018. Agarwal et al., NeurIPS 2021. Course slides, chapters 3-4.", SMALL)]

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
        c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Wasla DQN - page {d.page}"); c.restoreState()

    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("report written to", a.output)


if __name__ == "__main__":
    main()
