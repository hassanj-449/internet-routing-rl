"""
Run the whole project with one command: train every run, evaluate, analyse, build the report.

    python run_all.py --quick                 # 2-minute smoke test (tiny runs, results meaningless)
    python run_all.py --jobs 3                # full experiment: history 1/4/8 x 5 seeds x 300k steps
    python run_all.py --jobs 3 --with-loophole   # + the reward-check runs (5 more)
    python run_all.py --skip-training         # only evaluate / analyse / report existing runs
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from wasla import config


def sh(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--steps", type=int, default=config.TOTAL_STEPS)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--with-loophole", action="store_true")
    p.add_argument("--skip-training", action="store_true")
    a = p.parse_args()
    steps = 6_000 if a.quick else a.steps
    runs_dir = "runs_quick" if a.quick else "runs"
    out = "results_quick" if a.quick else "results"
    seeds = config.TRAIN_SEEDS[:2] if a.quick else config.TRAIN_SEEDS
    py = sys.executable

    jobs = [[py, "train.py", "--history", str(h), "--seed", str(s), "--steps", str(steps), "--runs-dir", runs_dir]
            for h in config.HISTORY_CONDITIONS for s in seeds]
    if a.with_loophole:
        jobs += [[py, "train.py", "--history", str(config.MAIN_HISTORY), "--seed", str(s), "--steps", str(steps),
                  "--loophole", "--runs-dir", runs_dir] for s in seeds]
    if not a.skip_training:
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            list(ex.map(sh, jobs))
    sh([py, "evaluate.py", "--runs-dir", runs_dir, "--out", out])
    sh([py, "analyze.py", "--runs-dir", runs_dir, "--out", out])
    sh([py, "make_report.py", "--runs-dir", runs_dir, "--results", out, "--output", os.path.join(out, "report.pdf")])
    print(f"\nAll done. Report: {os.path.join(out, 'report.pdf')}")


if __name__ == "__main__":
    main()
