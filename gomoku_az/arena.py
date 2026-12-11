#!/usr/bin/env python3
"""Matches on 15x15 freestyle gomoku between a trained net and any other player.

Players (--a, --b):
  net:MODEL.bin.gz[:VISITS]  a net, played by the KataGomo engine over GTP (default 100 visits,
                             the same plain search as match.py)
  mcts:PLAYOUTS              pure MCTS with random playouts (pure_mcts.cpp, compiled when needed)
  gomocup:COMMAND            any engine that speaks the Gomocup protocol, e.g. Rapfi

Colours alternate and there are no openings; games differ through the net's move temperature
and the random playouts. Games are written to OUT/games.txt.

Examples (from the repository root):
  python gomoku_az/arena.py runs/m1 --a net:runs/az1/checkpoints/01h00/model.bin.gz --b mcts:100000
  python gomoku_az/arena.py runs/m2 --a net:MODEL --b gomocup:/path/to/rapfi --info-b timeout_turn=100
"""
import argparse, math, os, queue, re, shlex, subprocess, sys, threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent                                      # repository root
ENGINE = Path(os.environ.get("KATAGO_ENGINE", SRC / "cpp" / "build" / "katago"))
LIBS = os.environ.get("KATAGO_LIBS")                   # directory with CUDA libraries, if not system-wide
SIZE = 15
GTP_COLS = "ABCDEFGHJKLMNOP"

GTP_CONFIG = """logSearchInfo = false
logAllGTPCommunication = false
logToStderr = false
ponderingEnabled = false
allowResignation = false
resignThreshold = -0.95
resignConsecTurns = 6
basicRule = FREESTYLE
VCNRule = NOVC
firstPassWin = false
useVCFInput = false
numSearchThreads = 1
nnMaxBatchSize = 8
nnCacheSizePowerOfTwo = 18
nnMutexPoolSizePowerOfTwo = 14
numNNServerThreadsPerModel = 1
nnRandomize = true
chosenMoveTemperatureEarly = 0.60
chosenMoveTemperature = 0.20
rootSymmetryPruning = false
useUncertainty = false
useNoisePruning = false
cpuctUtilityStdevScale = 0.0
subtreeValueBiasFactor = 0.0
valueWeightExponent = 0.0
useGraphSearch = false
useLcbForSelection = false
"""


class Engine:
    """A child process that is talked to line by line, with a time limit on answers."""

    def __init__(self, cmd, log_path, env=None, cwd=None, timeout=600):
        self.cmd, self.timeout = cmd, timeout
        self.log = open(log_path, "a")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  env=env, cwd=cwd, text=True)
        self.lines = queue.Queue()
        threading.Thread(target=self.pump, daemon=True).start()

    def pump(self):
        for line in self.p.stdout:
            self.lines.put(line)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def readline(self):
        waited = 0
        while True:
            try:
                return self.lines.get(timeout=1).strip()
            except queue.Empty:
                waited += 1
                if self.p.poll() is not None and self.lines.empty():
                    raise RuntimeError(f"{self.cmd[0]} exited with {self.p.returncode}, see {self.log.name}")
                if waited >= self.timeout:
                    raise RuntimeError(f"{self.cmd[0]} did not answer in {self.timeout} s")

    def close(self, goodbye):
        try:
            self.send(goodbye)
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


class NetPlayer:
    def __init__(self, model, config, log_path):
        env = {**os.environ, **({"LD_LIBRARY_PATH": LIBS} if LIBS else {})}
        self.e = Engine([str(ENGINE), "gtp", "-model", model, "-config", str(config)], log_path, env=env)
        self.gtp(f"boardsize {SIZE}")

    def gtp(self, command):
        self.e.send(command)
        lines = []
        while True:
            line = self.e.readline()
            if line == "" and lines:
                break
            if line:
                lines.append(line)
        if not lines[0].startswith("="):
            raise RuntimeError(f"GTP command '{command}' failed: {lines[0]}")
        return lines[0][1:].strip()

    def new_game(self):
        self.gtp("clear_board")

    def move(self, color):
        vertex = self.gtp(f"genmove {color}").upper()
        if vertex[:1] not in GTP_COLS or not vertex[1:].isdigit():
            raise RuntimeError(f"net answered '{vertex}' instead of a move")
        return GTP_COLS.index(vertex[0]), int(vertex[1:]) - 1

    def other_moved(self, color, x, y):
        self.gtp(f"play {color} {GTP_COLS[x]}{y + 1}")

    def close(self):
        self.e.close("quit")


class GomocupPlayer:
    def __init__(self, cmd, info, log_path):
        cwd = str(Path(cmd[0]).resolve().parent) if os.path.sep in cmd[0] else None
        if cwd:
            cmd = [str(Path(cmd[0]).resolve()), *cmd[1:]]
        self.e = Engine(cmd, log_path, cwd=cwd)
        self.info = ["rule=0", *info]                     # rule 0: freestyle
        self.expect_ok(f"START {SIZE}")
        self.last = None

    def reply(self):
        while True:
            line = self.e.readline()
            if line and not line.upper().startswith(("MESSAGE", "DEBUG")):
                return line

    def expect_ok(self, command):
        self.e.send(command)
        answer = self.reply()
        if answer.upper() != "OK":
            raise RuntimeError(f"'{command}' answered '{answer}'")

    def new_game(self):
        self.expect_ok("RESTART")
        for item in self.info:
            key, value = item.split("=", 1)
            self.e.send(f"INFO {key} {value}")
        self.last = None

    def move(self, color):
        self.e.send("BEGIN" if self.last is None else "TURN %d,%d" % self.last)
        answer = self.reply()
        m = re.fullmatch(r"(\d+)\s*,\s*(\d+)", answer)
        if not m:
            raise RuntimeError(f"engine answered '{answer}' instead of a move")
        return int(m.group(1)), int(m.group(2))

    def other_moved(self, color, x, y):
        self.last = (x, y)

    def close(self):
        self.e.close("END")


def five(board, x, y):
    side = board[y][x]
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            i, j = x + sign * dx, y + sign * dy
            while 0 <= i < SIZE and 0 <= j < SIZE and board[j][i] == side:
                count, i, j = count + 1, i + sign * dx, j + sign * dy
        if count >= 5:
            return True
    return False


def play_game(black, white):
    """Return (winning side 0=black 1=white or None, list of moves, how it ended)."""
    players, colors = (black, white), "BW"
    for p in players:
        p.new_game()
    board = [[None] * SIZE for _ in range(SIZE)]
    moves = []
    for ply in range(SIZE * SIZE):
        side = ply % 2
        x, y = players[side].move(colors[side])
        if not (0 <= x < SIZE and 0 <= y < SIZE) or board[y][x] is not None:
            return 1 - side, moves, f"illegal move {x},{y}"
        board[y][x] = side
        moves.append((x, y))
        if five(board, x, y):
            return side, moves, "five"
        players[1 - side].other_moved(colors[side], x, y)
    return None, moves, "full board"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="new directory for the results")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--parallel", type=int, default=4, help="games played at the same time")
    p.add_argument("--info-a", action="append", default=[], metavar="KEY=VALUE", help="INFO lines for a gomocup player")
    p.add_argument("--info-b", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE", help="engine config override for nets")
    x = p.parse_args()
    out = Path(x.out).resolve()
    out.mkdir(parents=True)

    def factory(spec, info, name):
        kind, _, rest = spec.partition(":")
        if kind == "net":
            model, _, visits = rest.rpartition(":")
            if not model or not visits.isdigit():
                model, visits = rest, "100"
            if not Path(model).is_file():
                sys.exit(f"no such model file: {model}")
            overrides = dict(kv.split("=", 1) for kv in [f"maxVisits={visits}", *x.cfg])
            overrides.setdefault("logDir", str(out / "gtp_logs"))
            lines = [l for l in GTP_CONFIG.splitlines() if l.split("=")[0].strip() not in overrides]
            config = out / f"{name}.cfg"
            config.write_text("\n".join(lines + [f"{k} = {v}" for k, v in overrides.items()]) + "\n")
            return lambda i: NetPlayer(str(Path(model).resolve()), config, out / f"{name}{i}.log")
        if kind == "mcts":
            binary = out / "pure_mcts"
            if not binary.exists():
                subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-o", str(binary),
                                str(HERE / "pure_mcts.cpp")], check=True)
            return lambda i: GomocupPlayer([str(binary), "--playouts", str(int(rest))], info, out / f"{name}{i}.log")
        if kind == "gomocup":
            return lambda i: GomocupPlayer(shlex.split(rest), info, out / f"{name}{i}.log")
        sys.exit(f"unknown player '{spec}' (net:..., mcts:..., gomocup:...)")

    make_a, make_b = factory(x.a, x.info_a, "a"), factory(x.b, x.info_b, "b")
    todo = queue.Queue()
    for g in range(x.games):
        todo.put(g)
    results, errors, lock = [], [], threading.Lock()
    games_file = open(out / "games.txt", "w")

    def worker(i):
        a = b = None
        try:
            a, b = make_a(i), make_b(i)
            while not errors:
                try:
                    g = todo.get_nowait()
                except queue.Empty:
                    break
                a_black = g % 2 == 0
                winner, moves, how = play_game(a, b) if a_black else play_game(b, a)
                score = 0.5 if winner is None else float((winner == 0) == a_black)
                with lock:
                    results.append((a_black, score, len(moves)))
                    games_file.write(f"{g} a_black={int(a_black)} a_score={score} {how} "
                                     + " ".join(f"{mx},{my}" for mx, my in moves) + "\n")
                    games_file.flush()
                    if len(results) % 10 == 0 or len(results) == x.games:
                        print(f"{len(results)}/{x.games}  A {sum(s for _, s, _ in results):g} points", flush=True)
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")
        finally:
            for player in (a, b):
                if player:
                    player.close()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(min(x.parallel, x.games))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        sys.exit("match failed after %d games:\n  %s" % (len(results), "\n  ".join(errors)))

    def wld(rs):
        return sum(s == 1 for _, s, _ in rs), sum(s == 0 for _, s, _ in rs), sum(s == 0.5 for _, s, _ in rs)

    n = len(results)
    w, l, d = wld(results)
    score = (w + d / 2) / n
    se = math.sqrt(max((w + d / 4) / n - score ** 2, 1e-12) / n)
    elo = lambda s: -400 * math.log10(1 / min(max(s, 1 / (2 * n)), 1 - 1 / (2 * n)) - 1)
    summary = (f"A = {x.a}\nB = {x.b}\n"
               f"games {n}  A: {w} wins {l} losses {d} draws  Elo(A-B) {elo(score):+.0f} "
               f"[{elo(score - 1.96 * se):+.0f}, {elo(score + 1.96 * se):+.0f}]\n"
               + "".join(f"  A as {name}: %d wins %d losses %d draws\n" % wld([r for r in results if r[0] == black])
                         for name, black in (("black", True), ("white", False)))
               + f"mean game length {sum(m for _, _, m in results) / n:.0f} moves\n")
    (out / "result.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
