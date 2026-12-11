#!/usr/bin/env python3
"""Compare the checkpoints of a run: with each other, and with pure MCTS (random playouts).

  python gomoku_az/compare.py RUN nets [--games 400] [--jobs 2]
      each checkpoint against the previous one and against the one 4 steps earlier, then a
      rating for every checkpoint fitted to all these matches
  python gomoku_az/compare.py RUN mcts --playouts 100000 [--only 02h00 08h00] [--games 100]
      checkpoints against pure MCTS (default: 00h30 and every full hour)
  python gomoku_az/compare.py RUN report
      prints the tables again, with the pure MCTS strengths placed on the Elo scale of the checkpoints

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


class Ratings:
    """Bradley-Terry ratings in Elo of all players in the matches, relative to one reference player.
    Players that are not linked to the reference through matches get no rating.
    Games count as independent, which is optimistic when the same openings repeat."""

    def __init__(self, matches, reference):
        links = {}
        for m in matches:
            links.setdefault(m["a"], set()).add(m["b"])
            links.setdefault(m["b"], set()).add(m["a"])
        linked, todo = {reference}, [reference]
        while todo:
            for x in links.get(todo.pop(), ()):
                if x not in linked:
                    linked.add(x)
                    todo.append(x)
        self.names = sorted(linked)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.reference = reference
        k = len(self.names)
        pts = np.zeros((k, k))
        for m in matches:
            if m["a"] in linked:
                i, j = self.idx[m["a"]], self.idx[m["b"]]
                pts[i, j] += m["wins"] + m["draws"] / 2
                pts[j, i] += m["losses"] + m["draws"] / 2
        self.never_won = pts.sum(1) == 0                # such a rating is only an upper bound
        self.never_lost = pts.sum(0) == 0               # and this one only a lower bound
        pts += 0.25 * ((pts + pts.T) > 0)               # keeps a player that lost every game finite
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
        theta = np.log(p)
        self.elo = ELO * (theta - theta[self.idx[reference]])
        self.cov = ELO ** 2 * np.linalg.pinv(np.diag(w.sum(1)) - w)
        self.games = np.rint(n.sum(1) - 0.5 * (n > 0).sum(1)).astype(int)

    def difference(self, a, b):
        """Elo of a minus Elo of b, with its 95% interval."""
        i, j = self.idx[a], self.idx[b]
        return self.elo[i] - self.elo[j], 1.96 * math.sqrt(max(self.cov[i, i] + self.cov[j, j] - 2 * self.cov[i, j], 0))


def mcts_ratings(matches, rt):
    """Elo of each pure MCTS strength on the scale of the checkpoints. The checkpoints keep the ratings
    that the net-vs-net matches gave them (rt), and for every MCTS strength the one number is looked for
    that fits its games against the checkpoints best. The interval includes the uncertainty of the
    ratings of those checkpoints. Returns {playouts: (elo, plus_minus_95, games, note)}."""
    out = {}
    top = np.log(10) / 400
    for playouts in sorted({m["playouts"] for m in matches}):
        data = {}                                       # checkpoint -> [points of the checkpoint, games]
        for m in matches:
            if m["playouts"] == playouts and m["a"] in rt.idx:
                d = data.setdefault(m["a"], [0.0, 0])
                d[0] += m["wins"] + m["draws"] / 2
                d[1] += m["wins"] + m["losses"] + m["draws"]
        if not data:
            continue
        cps = list(data)
        e = np.array([rt.elo[rt.idx[c]] for c in cps])
        pts = np.array([data[c][0] for c in cps]) + 0.25    # 0.25 points each way keep the rating finite
        n = np.array([data[c][1] for c in cps]) + 0.5
        lo, hi = -20000.0, 20000.0                      # the checkpoints' expected points fall as the MCTS strength rises
        for _ in range(100):
            x = (lo + hi) / 2
            if (n / (1 + 10 ** ((x - e) / 400))).sum() > pts.sum():
                lo = x
            else:
                hi = x
        s_exp = 1 / (1 + 10 ** ((x - e) / 400))
        info = n * s_exp * (1 - s_exp) * top ** 2
        v = np.zeros(len(rt.names))                     # how the MCTS rating moves with the ratings of the checkpoints
        for c, w in zip(cps, info / info.sum()):
            v[rt.idx[c]] += w
        v[rt.idx[rt.reference]] -= 1
        pm = 1.96 * math.sqrt(1 / info.sum() + v @ rt.cov @ v)
        games = sum(d[1] for d in data.values())
        won = sum(d[0] for d in data.values())          # points of the checkpoints
        note = "upper bound (won no game)" if won == games else "lower bound (lost every game)" if won == 0 else ""
        out[playouts] = (x, pm, games, note)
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
    mcts = [m for m in matches if m["kind"] == "mcts"]
    rows = []                                           # (player, elo, plus_minus, step, step_plus_minus, games, note)
    if nets:
        cps = sorted({m[k] for m in nets for k in ("a", "b")})
        rt = Ratings(nets, cps[0])
        print(f"\nratings of the checkpoints of {run.name} from the matches between them (Elo, {cps[0]} = 0, 95% intervals; step = gain over the previous checkpoint)")
        previous = None
        for c in [c for c in cps if c in rt.idx]:
            step = step_pm = None
            if previous:
                step, step_pm = rt.difference(c, previous)
            rows.append((c, *rt.difference(c, cps[0]), step, step_pm, int(rt.games[rt.idx[c]]), ""))
            print(f"  {c}  {rows[-1][1]:+7.0f}  ±{rows[-1][2]:4.0f}  " + ("" if step is None else f"step {step:+5.0f} ±{step_pm:3.0f}  ") + f"{rows[-1][5]:5d} games")
            previous = c
        levels = mcts_ratings(mcts, rt)
        if levels:
            print("\npure MCTS on the scale of the checkpoints (their ratings kept as above; ± also holds their uncertainty)")
            print("  Elo against MCTS is not fully transitive: the same MCTS gets different ratings from different checkpoints, so this is only a rough anchor")
            for playouts, (elo, pm, games, note) in levels.items():
                rows.append((f"mcts {playouts} playouts", elo, pm, None, None, games, note))
                print(f"  mcts {playouts:>8}  {elo:+7.0f}  ±{pm:4.0f}  {games:5d} games  {note}")
        with open(run / "compare" / "ratings.csv", "w", newline="") as f:
            csv.writer(f).writerows([("player", "elo", "plus_minus_95", "step", "step_plus_minus_95", "games", "note"),
                                     *[(a, f"{b:.1f}", f"{c:.1f}", "" if d is None else f"{d:.1f}", "" if e is None else f"{e:.1f}", g, h)
                                       for a, b, c, d, e, g, h in rows]])
    table = mcts_table(mcts)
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
    if x.what == "report":                              # needs the results only, not the checkpoints
        return report(run)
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
