#!/usr/bin/env python3
"""Play two nets against each other (15x15 freestyle, from the empty board: no openings, the games differ
through the temperature of the chosen move, 0.6 early in the game and 0.2 later).

  python gomoku_az/match.py OUTDIR A.bin.gz B.bin.gz [--games 400] [--visits 100]
Prints wins/losses/draws of A and the Elo difference A - B with a 95% interval.
"""
import argparse, math, os, re, subprocess, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent          # repository root
ENGINE = Path(os.environ.get("KATAGO_ENGINE", SRC / "cpp" / "build" / "katago"))
LIBS = os.environ.get("KATAGO_LIBS")                  # directory with CUDA libraries, if not system-wide
ENGINE_ENV = {**os.environ, **({"LD_LIBRARY_PATH": LIBS} if LIBS else {})}
p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("a"); p.add_argument("b")
p.add_argument("--games", type=int, default=400)
p.add_argument("--visits", type=int, default=100)
p.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE", help="match config override")
x = p.parse_args()
out = Path(x.out).resolve()
(out / "sgfs").mkdir(parents=True)
cfg = f"""logSearchInfo = false
logMoves = false
logGamesEvery = 100
logToStdout = true
numBots = 2
botName0 = A
botName1 = B
nnModelFile0 = {Path(x.a).resolve()}
nnModelFile1 = {Path(x.b).resolve()}
numGameThreads = 128
numGamesTotal = {x.games}
maxMovesPerGame = 300
allowResignation = false
resignThreshold = -0.95
resignConsecTurns = 6
allowEarlyDraw = false
earlyDrawThreshold = 0.99
earlyDrawConsecTurns = 4
earlyDrawProbSelfplay = 0.9
basicRules = FREESTYLE
VCNRules = NOVC
firstPassWinRules = false
moveLimitProb = 0.0
bSizes = 15
bSizeRelProbs = 1
maxVisits = {x.visits}
numSearchThreads = 1
nnMaxBatchSize = 128
nnCacheSizePowerOfTwo = 21
nnMutexPoolSizePowerOfTwo = 17
nnRandomize = true
numNNServerThreadsPerModel = 1
chosenMoveTemperatureEarly = 0.60
chosenMoveTemperature = 0.20
# The same plain search for every net, whatever it was trained with. Without these lines
# "match" enables KataGo extras by default, one of them reading an output that gomoku data never trains.
useUncertainty = false
useNoisePruning = false
cpuctUtilityStdevScale = 0.0
subtreeValueBiasFactor = 0.0
valueWeightExponent = 0.0
useGraphSearch = false
useLcbForSelection = false
"""
for kv in x.cfg:
    key, value = kv.split("=", 1)
    cfg = "".join(l + "\n" for l in cfg.splitlines() if l.split("=")[0].strip() != key) + f"{key} = {value}\n"
(out / "match.cfg").write_text(cfg)
with open(out / "match.log", "w") as log:
    r = subprocess.run([str(ENGINE), "match", "-config", str(out / "match.cfg"),
                        "-log-file", str(out / "engine.log"), "-sgf-output-dir", str(out / "sgfs")],
                       env=ENGINE_ENV, stdout=log, stderr=subprocess.STDOUT)
if r.returncode:
    sys.exit("match failed:\n" + "".join((out / "match.log").read_text().splitlines(True)[-15:]))
w = l = d = 0
for f in (out / "sgfs").glob("*.sgfs"):
    for line in f.read_text(errors="ignore").splitlines():
        pb = re.search(r"PB\[([^\]]*)\]", line).group(1)
        res = re.search(r"RE\[([^\]]*)\]", line).group(1)
        if res in ("B+", "W+"):
            if (res == "B+") == (pb == "A"):
                w += 1
            else:
                l += 1
        else:
            d += 1
n = w + l + d
score = (w + d / 2) / n
se = math.sqrt(max((w + d / 4) / n - score ** 2, 1e-12) / n)
elo = lambda s: -400 * math.log10(1 / min(max(s, 1 / (2 * n)), 1 - 1 / (2 * n)) - 1)
print(f"games {n}  A: {w} wins {l} losses {d} draws  Elo(A-B) {elo(score):+.0f} "
      f"[{elo(score - 1.96 * se):+.0f}, {elo(score + 1.96 * se):+.0f}]")
