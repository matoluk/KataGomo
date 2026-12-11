#!/usr/bin/env python3
"""Check KataGomo gomoku self-play output for built-in tactical shortcuts.

Usage: python check_pure_rules.py RUN_DIR   (RUN_DIR holds */sgfs and */tdata)

With the shortcuts active the engine cannot miss a five, ignore a single
four of the opponent, or skip an open four. The training inputs also carry
VCF / winning-point features.
"""
import re
import sys
from pathlib import Path

import numpy as np

N = 15
DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))


def run_length(board, x, y, dx, dy, c):
    k = 0
    x, y = x + dx, y + dy
    while 0 <= x < N and 0 <= y < N and board[y][x] == c:
        k, x, y = k + 1, x + dx, y + dy
    return k


def makes_five(board, x, y, c):
    return any(1 + run_length(board, x, y, dx, dy, c) + run_length(board, x, y, -dx, -dy, c) >= 5
               for dx, dy in DIRS)


def makes_open_four(board, x, y, c):
    for dx, dy in DIRS:
        a = run_length(board, x, y, dx, dy, c)
        b = run_length(board, x, y, -dx, -dy, c)
        if 1 + a + b != 4:
            continue
        ends = ((x + (a + 1) * dx, y + (a + 1) * dy), (x - (b + 1) * dx, y - (b + 1) * dy))
        if all(0 <= i < N and 0 <= j < N and board[j][i] == 0 for i, j in ends):
            return True
    return False


def cells(board, c, test):
    return {(x, y) for y in range(N) for x in range(N) if board[y][x] == 0 and test(board, x, y, c)}


def check_games(files):
    s = dict.fromkeys(("games", "black_wins", "white_wins", "draws", "moves", "five_available",
                       "five_missed", "one_threat", "block_missed", "open_four_available",
                       "open_four_skipped", "passes", "bad_endings"), 0)
    for f in files:
        for line in f.read_text(errors="ignore").splitlines():
            s["games"] += 1
            assert f"SZ[{N}]" in line and "FREESTYLE" in line, "unexpected rules"
            result = re.search(r"RE\[([^\]]*)\]", line).group(1)
            start = int(re.search(r"startTurnIdx=(\d+)", line).group(1))
            moves = re.findall(r";([BW])\[([a-o]{2}|)\]", line)
            board = [[0] * N for _ in range(N)]
            five_at = None
            for i, (col, mv) in enumerate(moves):
                me, opp = (1, 2) if col == "B" else (2, 1)
                if mv == "":
                    s["passes"] += 1
                    continue
                x, y = ord(mv[0]) - 97, ord(mv[1]) - 97
                assert board[y][x] == 0, "move on an occupied point"
                if i >= start:
                    s["moves"] += 1
                    mine = cells(board, me, makes_five)
                    theirs = cells(board, opp, makes_five)
                    if mine:
                        s["five_available"] += 1
                        s["five_missed"] += (x, y) not in mine
                    elif len(theirs) == 1:
                        s["one_threat"] += 1
                        s["block_missed"] += (x, y) not in theirs
                    elif not theirs:
                        fours = cells(board, me, makes_open_four)
                        if fours:
                            s["open_four_available"] += 1
                            s["open_four_skipped"] += (x, y) not in fours
                if five_at is None and makes_five(board, x, y, me):
                    five_at = i
                board[y][x] = me
            if result in ("B+", "W+"):
                s["black_wins" if result == "B+" else "white_wins"] += 1
                s["bad_endings"] += five_at != len(moves) - 1 or moves[-1][0] != result[0]
            else:
                s["draws"] += 1
                s["bad_endings"] += five_at is not None
    return s


if __name__ == "__main__":
    run = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    nets = sorted((d for d in run.iterdir() if d.is_dir()),
                  key=lambda d: int(re.search(r"-s(\d+)", d.name).group(1)) if "-s" in d.name else -1)
    for d in nets:
        files = sorted(d.glob("sgfs/*.sgfs"))
        if limit:   # first `limit` games of this net
            import tempfile
            lines = [l for f in files for l in f.read_text(errors="ignore").splitlines()][:limit]
            tmp = Path(tempfile.mkstemp()[1]); tmp.write_text("\n".join(lines)); files = [tmp]
        s = check_games(files)
        if s["games"]:
            print(f"{d.name:28s} games {s['games']:6d} len {s['moves']/s['games']:5.1f} "
                  f"B/W/D {s['black_wins']}/{s['white_wins']}/{s['draws']} "
                  f"five_missed {s['five_missed']}/{s['five_available']} "
                  f"block_missed {s['block_missed']}/{s['one_threat']} "
                  f"open4_skipped {s['open_four_skipped']}/{s['open_four_available']} "
                  f"passes {s['passes']} bad_end {s['bad_endings']}")
    z = [np.load(f) for f in run.glob("*/tdata/*.npz")]
    rows = vcf = win = 0
    for a in z:
        b = np.unpackbits(a["binaryInputNCHWPacked"], axis=2)[:, :, :N * N]
        g = a["globalInputNC"]
        rows += len(g)
        win += int((b[:, 5].sum(axis=1) > 0).sum())
        vcf += int(((g[:, 7:13] != 0).any(axis=1) | (g[:, 38] != 0)).sum())
    print("training rows", rows, "rows with VCF/winning-point inputs", win, vcf)
