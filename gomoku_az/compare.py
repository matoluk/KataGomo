#!/usr/bin/env python3
"""Compare the checkpoints of a run: with each other, and with pure MCTS (random playouts).

  python gomoku_az/compare.py RUN nets [--games 400] [--jobs 2]
      each checkpoint against the previous one and against the one 4 steps earlier, then a
      rating for every checkpoint fitted to all these matches
  python gomoku_az/compare.py RUN mcts --playouts 100000 [--only 02h00 08h00] [--games 100]
      checkpoints against pure MCTS (default: 00h30 and every full hour)
  python gomoku_az/compare.py RUN report

Every match is kept in RUN/compare/<name>/. A match that already has a result is not played
again, so an interrupted comparison can be started again, and matches of the same pair played
later (a different --games) are added to the earlier ones. Nets play with --visits visits and
no openings; colours alternate and games differ through the move temperature.
"""
import argparse, concurrent.futures as cf, csv, json, math, re, shutil, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ELO = 400 / math.log(10)


def checkpoints(run):
    found = sorted(d.name for d in (run / "checkpoints").iterdir() if (d / "model.bin.gz").exists() and not d.name.endswith(".tmp"))
    if not found:
        sys.exit(f"no checkpoints in {run / 'checkpoints'}")
    return found


def play(run, name, info, cmd):
    """Run one match unless it has a result already."""
    out = run / "compare" / name
    if (out / "match.json").exists():
        return
    shutil.rmtree(out, ignore_errors=True)
    r = subprocess.run([sys.executable, str(HERE / cmd[0]), str(out), *map(str, cmd[1:])],
                       capture_output=True, text=True)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "result.txt").exists():           # match.py only prints its result
        (out / "result.txt").write_text(r.stdout)
    m = re.search(r"A: (\d+) wins (\d+) losses (\d+) draws", (out / "result.txt").read_text())
    if r.returncode or not m:
        print(f"{name}: FAILED\n{r.stdout[-500:]}{r.stderr[-500:]}", flush=True)
        return
    w, l, d = map(int, m.groups())
    (out / "match.json").write_text(json.dumps({**info, "wins": w, "losses": l, "draws": d}))
    print(f"{name}: {w} wins, {l} losses, {d} draws", flush=True)


def ratings(matches):
    """Bradley-Terry ratings in Elo, relative to the first net, with 95% intervals.
    Games count as independent, which is optimistic when the same openings repeat."""
    names = sorted({m[k] for m in matches for k in ("a", "b")})
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    pts = np.zeros((k, k))
    for m in matches:
        i, j = idx[m["a"]], idx[m["b"]]
        pts[i, j] += m["wins"] + m["draws"] / 2
        pts[j, i] += m["losses"] + m["draws"] / 2
    pts += 0.25 * ((pts + pts.T) > 0)               # keeps a net that lost every game finite
    n = pts + pts.T
    p = np.ones(k)
    for _ in range(20000):
        new = pts.sum(1) / np.array([(n[i] / (p[i] + p)).sum() for i in range(k)])
        new /= np.exp(np.log(new).mean())
        done = np.abs(np.log(new / p)).max() < 1e-11
        p = new
        if done:
            break
    w = n * np.outer(p, p) / (p[:, None] + p[None, :]) ** 2
    cov = np.linalg.pinv(np.diag(w.sum(1)) - w)
    theta = np.log(p)
    out = []
    for i, name in enumerate(names):
        se = math.sqrt(max(cov[i, i] + cov[0, 0] - 2 * cov[0, i], 0))
        step = step_pm = None
        if i:
            step = ELO * (theta[i] - theta[i - 1])
            step_pm = 1.96 * ELO * math.sqrt(max(cov[i, i] + cov[i - 1, i - 1] - 2 * cov[i, i - 1], 0))
        out.append((name, ELO * (theta[i] - theta[0]), 1.96 * ELO * se, step, step_pm, int(n[i].sum() - 0.5 * (n[i] > 0).sum())))
    return out


def mcts_table(matches):
    """Score of each checkpoint against each MCTS strength, with a Wilson interval."""
    rows = {}
    for m in matches:
        key = (m["playouts"], m["a"])
        w, l, d = rows.get(key, (0, 0, 0))
        rows[key] = (w + m["wins"], l + m["losses"], d + m["draws"])
    out = []
    for (playouts, cp), (w, l, d) in sorted(rows.items()):
        n = w + l + d
        s = (w + d / 2) / n
        z = 1.96
        centre = (s + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(s * (1 - s) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        q = min(max(s, 1 / (2 * n)), 1 - 1 / (2 * n))
        out.append((playouts, cp, w, l, d, s, centre - half, centre + half, ELO * math.log(q / (1 - q))))
    return out


def report(run):
    matches = [json.loads(f.read_text()) for f in sorted((run / "compare").glob("*/match.json"))]
    nets = [m for m in matches if m["kind"] == "nets"]
    if nets:
        rows = ratings(nets)
        print(f"\nratings of the checkpoints of {run.name} (Elo, {rows[0][0]} = 0, 95% intervals; step = gain over the previous checkpoint)")
        print("  checkpoint      Elo       ±      step       ±   games")
        for name, elo, pm, step, step_pm, games in rows:
            print(f"  {name}      {elo:+7.0f}  {pm:4.0f}  " + ("" if step is None else f"{step:+7.0f}  {step_pm:6.0f}") + f"   {games}")
        with open(run / "compare" / "ratings.csv", "w", newline="") as f:
            csv.writer(f).writerows([("checkpoint", "elo", "plus_minus_95", "step", "step_plus_minus_95", "games"),
                                     *[(a, f"{b:.1f}", f"{c:.1f}", "" if d is None else f"{d:.1f}", "" if e is None else f"{e:.1f}", g)
                                       for a, b, c, d, e, g in rows]])
    table = mcts_table([m for m in matches if m["kind"] == "mcts"])
    if table:
        print(f"\ncheckpoints of {run.name} against pure MCTS (score = wins + draws/2, 95% Wilson interval)")
        for playouts, cp, w, l, d, s, lo, hi, elo in table:
            print(f"  mcts {playouts:>8}  {cp}  {w:3d} W {l:3d} L {d:3d} D   score {s:.2f} [{lo:.2f}, {hi:.2f}]   Elo vs MCTS {elo:+5.0f}")
        with open(run / "compare" / "mcts.csv", "w", newline="") as f:
            csv.writer(f).writerows([("playouts", "checkpoint", "wins", "losses", "draws", "score", "lo", "hi", "elo"),
                                     *[(p, c, w, l, d, f"{s:.3f}", f"{lo:.3f}", f"{hi:.3f}", f"{e:.0f}") for p, c, w, l, d, s, lo, hi, e in table]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("what", choices=["nets", "mcts", "report"])
    p.add_argument("--games", type=int, help="games per match; default 400 (nets, half for the 4-step pairs) or 100 (mcts)")
    p.add_argument("--visits", type=int, default=100, help="visits per move of the nets")
    p.add_argument("--jobs", type=int, default=2, help="matches played at the same time")
    p.add_argument("--playouts", type=int, help="mcts: playouts per move of the MCTS player")
    p.add_argument("--only", nargs="+", metavar="CHECKPOINT", help="mcts: these checkpoints only")
    p.add_argument("--parallel", type=int, default=8, help="mcts: games played at the same time in a match")
    x = p.parse_args()
    run = Path(x.run).resolve()
    cps = checkpoints(run)
    todo = []
    if x.what == "nets":
        g = x.games or 400
        pairs = [(cps[i], cps[i - 1], g) for i in range(1, len(cps))] + [(cps[i], cps[i - 4], g // 2) for i in range(4, len(cps))]
        for a, b, n in pairs:
            todo.append((f"nets_{a}_vs_{b}_{n}g", {"kind": "nets", "a": a, "b": b},
                         ["match.py", run / "checkpoints" / a / "model.bin.gz", run / "checkpoints" / b / "model.bin.gz",
                          "--games", n, "--visits", x.visits]))
    elif x.what == "mcts":
        if not x.playouts:
            sys.exit("mcts needs --playouts")
        chosen = x.only or [c for c in cps if c.endswith("h00") or c == cps[0]]
        unknown = [c for c in chosen if c not in cps]
        if unknown:
            sys.exit(f"no such checkpoint: {', '.join(unknown)}")
        n = x.games or 100
        for c in chosen:
            todo.append((f"mcts{x.playouts}_{c}_{n}g", {"kind": "mcts", "a": c, "playouts": x.playouts},
                         ["arena.py", "--a", f"net:{run / 'checkpoints' / c / 'model.bin.gz'}:{x.visits}",
                          "--b", f"mcts:{x.playouts}", "--games", n, "--parallel", x.parallel]))
    with cf.ThreadPoolExecutor(x.jobs) as pool:
        list(pool.map(lambda job: play(run, *job), todo))
    report(run)


if __name__ == "__main__":
    main()
