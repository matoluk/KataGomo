#!/usr/bin/env python3
"""Compare the checkpoints of runs: with each other, with those of another run, and with outside players.

  python gomoku_az/compare.py RUN nets [--games 400] [--jobs 2]
      each checkpoint against the previous one and against the one 4 steps earlier, then a
      rating for every checkpoint fitted to all these matches
  python gomoku_az/compare.py RUN cross OTHER [--shift -60 0 60] [--games 200]
      each checkpoint of RUN against the checkpoint of the run OTHER from the same training time,
      and from that many minutes earlier or later; OTHER's matches among its own checkpoints
      (its compare/ folder) tie the two runs together on one Elo scale
  python gomoku_az/compare.py RUN mcts --playouts 100000 [--only 02h00 08h00] [--games 100]
      checkpoints against pure MCTS (default: 00h30 and every full hour)
  python gomoku_az/compare.py RUN rapfi --ms 10 100 --engine "PATH/pbrain-rapfi" [--only 08h00]
      checkpoints against Rapfi (or another Gomocup engine) thinking that long per move
  python gomoku_az/compare.py RUN report [--with OTHER ...]
      prints the tables again; with --with, the runs of the list and RUN are rated together,
      and Elo 0 is the first checkpoint of the first of them

Every match is kept in RUN/compare/<name>/. A match that already has a result is not played
again, so an interrupted comparison can be started again, and matches of the same pair played
later (a different --games) are added to the earlier ones. Nets play with --visits visits and
no openings; colours alternate and games differ through the move temperature.
"""
import argparse, concurrent.futures as cf, csv, json, math, os, re, shutil, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ELO = 400 / math.log(10)


def checkpoints(run):
    found = sorted(d.name for d in (run / "checkpoints").iterdir() if (d / "model.bin.gz").exists() and not d.name.endswith(".tmp"))
    if not found:
        sys.exit(f"no checkpoints in {run / 'checkpoints'}")
    return found


def minutes(checkpoint):
    """Training time of a checkpoint name: '02h30' is 150."""
    hours, mins = checkpoint.split("h")
    return int(hours) * 60 + int(mins)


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


def opponent(m):
    """Which outside player a match was against: 'mcts:100000' (playouts) or 'rapfi:100' (ms per move)."""
    return f"mcts:{m['playouts']}" if m["kind"] == "mcts" else f"rapfi:{m['ms']}"


def label(opp):
    kind, n = opp.split(":")
    return f"mcts {int(n):>8} playouts" if kind == "mcts" else f"rapfi {int(n):>7} ms/move"


def opponent_order(opp):
    kind, n = opp.split(":")
    return kind, int(n)


def outside_ratings(matches, rt):
    """Elo of each outside player (pure MCTS of some strength, Rapfi with some time) on the scale of the
    checkpoints. The checkpoints keep the ratings that the net-vs-net matches gave them (rt), and for every
    outside player the one number is looked for that fits its games against the checkpoints best. The
    interval includes the uncertainty of the ratings of those checkpoints.
    Returns {opponent: (elo, plus_minus_95, games, note)}."""
    out = {}
    top = np.log(10) / 400
    for opp in sorted({opponent(m) for m in matches}, key=opponent_order):
        data = {}                                       # checkpoint -> [points of the checkpoint, games]
        for m in matches:
            if opponent(m) == opp and m["a"] in rt.idx:
                d = data.setdefault(m["a"], [0.0, 0])
                d[0] += m["wins"] + m["draws"] / 2
                d[1] += m["wins"] + m["losses"] + m["draws"]
        if not data:
            continue
        cps = list(data)
        e = np.array([rt.elo[rt.idx[c]] for c in cps])
        pts = np.array([data[c][0] for c in cps]) + 0.25    # 0.25 points each way keep the rating finite
        n = np.array([data[c][1] for c in cps]) + 0.5
        lo, hi = -20000.0, 20000.0                      # the checkpoints' expected points fall as the opponent's strength rises
        for _ in range(100):
            x = (lo + hi) / 2
            if (n / (1 + 10 ** ((x - e) / 400))).sum() > pts.sum():
                lo = x
            else:
                hi = x
        s_exp = 1 / (1 + 10 ** ((x - e) / 400))
        info = n * s_exp * (1 - s_exp) * top ** 2
        v = np.zeros(len(rt.names))                     # how the opponent's rating moves with the ratings of the checkpoints
        for c, w in zip(cps, info / info.sum()):
            v[rt.idx[c]] += w
        v[rt.idx[rt.reference]] -= 1
        pm = 1.96 * math.sqrt(1 / info.sum() + v @ rt.cov @ v)
        games = sum(d[1] for d in data.values())
        won = sum(d[0] for d in data.values())          # points of the checkpoints
        note = "upper bound (won no game)" if won == games else "lower bound (lost every game)" if won == 0 else ""
        out[opp] = (x, pm, games, note)
    return out


def outside_table(matches):
    """Score of each checkpoint against each outside player, with a Wilson interval."""
    rows = {}
    for m in matches:
        key = (opponent(m), m["a"])
        w, l, d = rows.get(key, (0, 0, 0))
        rows[key] = (w + m["wins"], l + m["losses"], d + m["draws"])
    out = []
    for (opp, cp), (w, l, d) in sorted(rows.items(), key=lambda kv: (opponent_order(kv[0][0]), kv[0][1])):
        n = w + l + d
        s = (w + d / 2) / n
        z = 1.96
        centre = (s + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(s * (1 - s) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        q = min(max(s, 1 / (2 * n)), 1 - 1 / (2 * n))
        out.append((opp, cp, w, l, d, s, centre - half, centre + half, ELO * math.log(q / (1 - q))))
    return out


def load(run):
    """The matches kept in RUN/compare, with the players named RUN/checkpoint (those of the matches
    between two runs are named so already)."""
    matches = []
    for f in sorted((run / "compare").glob("*/match.json")):
        m = json.loads(f.read_text())
        if m["kind"] != "cross":
            m["a"] = f"{run.name}/{m['a']}"
            if m["kind"] == "nets":
                m["b"] = f"{run.name}/{m['b']}"
        matches.append(m)
    return matches


def report(run, others=()):
    runs = [*others, run]
    matches = [m for r in runs for m in load(r)]
    nets = [m for m in matches if m["kind"] in ("nets", "cross")]
    outside = [m for m in matches if m["kind"] in ("mcts", "rapfi")]
    order = {r.name: i for i, r in enumerate(runs)}
    rows = []                                           # (player, elo, plus_minus, step, step_plus_minus, games, note)
    (run / "compare").mkdir(exist_ok=True)
    if nets:
        players = sorted({m[k] for m in nets for k in ("a", "b")},
                         key=lambda p: (order.get(p.split("/")[0], len(runs)), minutes(p.split("/")[1])))
        rt = Ratings(nets, players[0])
        print(f"\nratings of the checkpoints from the matches between them (Elo, {players[0]} = 0, 95% intervals; "
              "step = gain over the previous checkpoint of the same run)")
        previous = {}
        for c in [c for c in players if c in rt.idx]:
            name = c.split("/")[0]
            step = step_pm = None
            if name in previous:
                step, step_pm = rt.difference(c, previous[name])
            rows.append((c, *rt.difference(c, players[0]), step, step_pm, int(rt.games[rt.idx[c]]), ""))
            print(f"  {c:>9}  {rows[-1][1]:+7.0f}  ±{rows[-1][2]:4.0f}  " + ("" if step is None else f"step {step:+5.0f} ±{step_pm:3.0f}  ") + f"{rows[-1][5]:5d} games")
            previous[name] = c
        if len(runs) > 1:
            base = runs[0].name
            same = []                                   # the same training time in two runs
            for r in runs[1:]:
                for p in players:
                    q = f"{base}/{p.split('/')[1]}"
                    if p.startswith(r.name + "/") and p in rt.idx and q in rt.idx:
                        same.append((p.split("/")[1], r.name, base, *rt.difference(p, q)))
            if same:
                print(f"\nat the same training time: Elo difference to {base} (95% interval)")
                for c, r, b, d, pm in same:
                    print(f"  {c}  {r} - {b}  {d:+6.0f}  ±{pm:4.0f}")
                with open(run / "compare" / "same_time.csv", "w", newline="") as f:
                    csv.writer(f).writerows([("checkpoint", "run", "base", "elo_difference", "plus_minus_95"),
                                             *[(c, r, b, f"{d:.1f}", f"{pm:.1f}") for c, r, b, d, pm in same]])
        levels = outside_ratings(outside, rt)
        if levels:
            print("\noutside players on the scale of the checkpoints (their ratings kept as above; ± also holds their uncertainty)")
            print("  Elo against such a player is not fully transitive: the same one gets different ratings from different checkpoints, so this is only a rough anchor")
            for opp, (elo, pm, games, note) in levels.items():
                rows.append((label(opp).replace("  ", " "), elo, pm, None, None, games, note))
                print(f"  {label(opp)}  {elo:+7.0f}  ±{pm:4.0f}  {games:5d} games  {note}")
        with open(run / "compare" / "ratings.csv", "w", newline="") as f:
            csv.writer(f).writerows([("player", "elo", "plus_minus_95", "step", "step_plus_minus_95", "games", "note"),
                                     *[(a, f"{b:.1f}", f"{c:.1f}", "" if d is None else f"{d:.1f}", "" if e is None else f"{e:.1f}", g, h)
                                       for a, b, c, d, e, g, h in rows]])
    table = outside_table(outside)
    if table:
        print("\ncheckpoints against outside players (score = wins + draws/2, 95% Wilson interval)")
        for opp, cp, w, l, d, s, lo, hi, elo in table:
            print(f"  {label(opp)}  {cp:>9}  {w:3d} W {l:3d} L {d:3d} D   score {s:.2f} [{lo:.2f}, {hi:.2f}]   Elo vs that player {elo:+5.0f}")
        with open(run / "compare" / "outside.csv", "w", newline="") as f:
            csv.writer(f).writerows([("opponent", "checkpoint", "wins", "losses", "draws", "score", "lo", "hi", "elo"),
                                     *[(o, c, w, l, d, f"{s:.3f}", f"{lo:.3f}", f"{hi:.3f}", f"{e:.0f}") for o, c, w, l, d, s, lo, hi, e in table]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("what", choices=["nets", "cross", "mcts", "rapfi", "report"])
    p.add_argument("other", nargs="?", help="cross: the run to play against")
    p.add_argument("--with", dest="others", nargs="+", default=[], metavar="OTHER", help="report: rate these runs together with RUN")
    p.add_argument("--games", type=int, help="games per match; default 400 (nets, half for the 4-step pairs), 200 (cross), 100 (mcts) or 50 (rapfi)")
    p.add_argument("--visits", type=int, default=100, help="visits per move of the nets")
    p.add_argument("--jobs", type=int, default=2, help="matches played at the same time")
    p.add_argument("--shift", type=int, nargs="+", default=[-60, 0, 60], metavar="MINUTES",
                   help="cross: also play the checkpoint of OTHER from this many minutes earlier (negative) or later; default -60 0 60")
    p.add_argument("--playouts", type=int, help="mcts: playouts per move of the MCTS player")
    p.add_argument("--ms", type=int, nargs="+", help="rapfi: milliseconds per move of Rapfi")
    p.add_argument("--engine", help="rapfi: command of the Gomocup engine, default $RAPFI_ENGINE")
    p.add_argument("--only", nargs="+", metavar="CHECKPOINT", help="mcts, rapfi: these checkpoints only")
    p.add_argument("--parallel", type=int, default=8, help="mcts, rapfi: games played at the same time in a match")
    x = p.parse_args()
    run = Path(x.run).resolve()
    others = [Path(o).resolve() for o in x.others]
    if x.what == "report":                              # needs the results only, not the checkpoints
        return report(run, others)
    cps = checkpoints(run)
    todo = []
    if x.what == "nets":
        g = x.games or 400
        pairs = [(cps[i], cps[i - 1], g) for i in range(1, len(cps))] + [(cps[i], cps[i - 4], g // 2) for i in range(4, len(cps))]
        for a, b, n in pairs:
            todo.append((f"nets_{a}_vs_{b}_{n}g", {"kind": "nets", "a": a, "b": b},
                         ["match.py", run / "checkpoints" / a / "model.bin.gz", run / "checkpoints" / b / "model.bin.gz",
                          "--games", n, "--visits", x.visits]))
    elif x.what == "cross":
        if not x.other:
            sys.exit("cross needs the run to play against")
        other = Path(x.other).resolve()
        theirs = {minutes(c): c for c in checkpoints(other)}
        n = x.games or 200
        for a in cps:
            for shift in x.shift:
                b = theirs.get(minutes(a) + shift)
                if b:
                    todo.append((f"cross_{other.name}_{a}_vs_{b}_{n}g", {"kind": "cross", "a": f"{run.name}/{a}", "b": f"{other.name}/{b}"},
                                 ["match.py", run / "checkpoints" / a / "model.bin.gz", other / "checkpoints" / b / "model.bin.gz",
                                  "--games", n, "--visits", x.visits]))
        others = [other]
    else:
        if x.what == "mcts":
            if not x.playouts:
                sys.exit("mcts needs --playouts")
            players = [(f"mcts{x.playouts}", {"playouts": x.playouts}, f"mcts:{x.playouts}", [])]
        else:
            engine = x.engine or os.environ.get("RAPFI_ENGINE")
            if not x.ms or not engine:
                sys.exit("rapfi needs --ms and --engine (or $RAPFI_ENGINE)")
            players = [(f"rapfi{ms}ms", {"ms": ms}, f"gomocup:{engine}", ["--info-b", f"timeout_turn={ms}"]) for ms in x.ms]
        chosen = x.only or [c for c in cps if c.endswith("h00") or c == cps[0]]
        unknown = [c for c in chosen if c not in cps]
        if unknown:
            sys.exit(f"no such checkpoint: {', '.join(unknown)}")
        n = x.games or (100 if x.what == "mcts" else 50)
        for c in chosen:
            for name, info, spec, flags in players:
                todo.append((f"{name}_{c}_{n}g", {"kind": x.what, "a": c, **info},
                             ["arena.py", "--a", f"net:{run / 'checkpoints' / c / 'model.bin.gz'}:{x.visits}",
                              "--b", spec, *flags, "--games", n, "--parallel", x.parallel]))
    with cf.ThreadPoolExecutor(x.jobs) as pool:
        list(pool.map(lambda job: play(run, *job), todo))
    report(run, others)


if __name__ == "__main__":
    main()
