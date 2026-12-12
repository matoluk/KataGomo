#!/bin/bash
# Memory test of the self-play engine. It runs the engine alone with fewer game threads (so that it can run beside a
# training), replaces the net every NET_PERIOD seconds as the training does, and logs what TCMalloc holds. With
# MEMHEAP_SO it also writes heap samples, which memheap.py reads.
#
#   memtest.sh ENGINE RUN_DIR OUT_DIR [MINUTES=15] [NET_PERIOD=60]
#
#   ENGINE    the katago binary, built with TCMalloc (README)
#   RUN_DIR   a run of run.py: its selfplay.cfg and its newest net are used
#   OUT_DIR   a new directory for everything that the test writes
#
# Environment:
#   KATAGO_LIBS       library directories of the engine, as for run.py
#   NET_DIR           a net directory to use instead of the newest net of RUN_DIR
#   MEMLOG_SO         memlog.so (required), the library that writes OUT_DIR/tcmalloc.csv
#   MEMHEAP_SO        memheap.so, optional: heap samples to OUT_DIR/heap/s.<seconds>.heap, every HEAP_PERIOD seconds (120)
#   FULL_TCMALLOC_DIR directory with the full TCMalloc as libtcmalloc_minimal.so.4 and its libunwind.so.8; needed for
#                     MEMHEAP_SO, because libtcmalloc_minimal has the sampling compiled out
set -eu

ENGINE=$(realpath "$1")
RUN=$(realpath "$2")
OUT=$3
MINUTES=${4:-15}
NET_PERIOD=${5:-60}
: "${KATAGO_LIBS:?set KATAGO_LIBS}" "${MEMLOG_SO:?set MEMLOG_SO}"

mkdir -p "$OUT"
OUT=$(realpath "$OUT")
if [ -n "$(ls -A "$OUT")" ]; then
  echo "$OUT is not empty" >&2
  exit 1
fi
mkdir -p "$OUT/models" "$OUT/selfplay" "$OUT/stage" "$OUT/heap"

# Fewer game threads and a smaller batch than in the real self-play, one thread for the net.
sed -e 's/^numGameThreads *=.*/numGameThreads = 64/' \
    -e 's/^nnMaxBatchSize *=.*/nnMaxBatchSize = 64/' \
    -e 's/^numNNServerThreadsPerModel *=.*/numNNServerThreadsPerModel = 1/' \
    -e '/^gpuToUseThread1/d' "$RUN/selfplay.cfg" > "$OUT/selfplay.cfg"

SRC=${NET_DIR:-$(ls -td "$RUN"/models/*/ | head -n 1)}
echo "net: $SRC"

# A copy of the net under a new name, as if the training had written a new one (the engine loads it and, once the games
# of the old net are over, frees the old one together with its cache).
new_net() {
  name=$(printf 'b6c96-s%d-d%d' $((9000000 + $1)) $((9000000 + $1)))
  mkdir -p "$OUT/stage/$name"
  cp "$SRC/model.bin.gz" "$OUT/stage/$name/"
  mv "$OUT/stage/$name" "$OUT/models/$name"
}
new_net 1
(
  n=1
  while sleep "$NET_PERIOD"; do
    n=$((n + 1))
    new_net "$n"
  done
) &
LOOP=$!
trap 'kill $LOOP 2>/dev/null || true' EXIT

export LD_LIBRARY_PATH="${FULL_TCMALLOC_DIR:+$FULL_TCMALLOC_DIR:}$KATAGO_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PRELOAD="$MEMLOG_SO"
if [ -n "${MEMHEAP_SO:-}" ]; then
  PRELOAD="$PRELOAD:$MEMHEAP_SO"
  export TCMALLOC_SAMPLE_PARAMETER=${TCMALLOC_SAMPLE_PARAMETER:-131072}
  export MEMHEAP_PREFIX="$OUT/heap/s"
  export MEMHEAP_PERIOD=${HEAP_PERIOD:-120}
fi
export MEMLOG_FILE="$OUT/tcmalloc.csv"
export MEMLOG_PERIOD=${MEMLOG_PERIOD:-15}
export MEMLOG_RELEASE=${MEMLOG_RELEASE:-60}

date
# nice and timeout come first, so that the preloaded libraries are loaded only by the engine
nice -n 19 timeout "${MINUTES}m" env LD_PRELOAD="$PRELOAD" "$ENGINE" selfplay \
  -config "$OUT/selfplay.cfg" -models-dir "$OUT/models" -output-dir "$OUT/selfplay" > "$OUT/selfplay.log" 2>&1 \
  && code=0 || code=$?
date
echo "engine exit code $code (124 is the end of the time limit)"

python3 - "$OUT/tcmalloc.csv" <<'EOF'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1]))]
t = [float(r["elapsed_s"]) for r in rows]
y = [float(r["in_use"]) for r in rows]
half = [(a, b) for a, b in zip(t, y) if a >= t[-1] / 2]
n = len(half)
if n > 3:
    mx = sum(a for a, _ in half) / n
    my = sum(b for _, b in half) / n
    slope = sum((a - mx) * (b - my) for a, b in half) / sum((a - mx) ** 2 for a, _ in half)
    print(f"in_use: {y[0]:.2f} GB at {t[0]:.0f} s, {y[-1]:.2f} GB at {t[-1]:.0f} s; "
          f"slope over the second half {slope * 3600:.2f} GB/h (the nets are replaced, so it is noisy)")
EOF
