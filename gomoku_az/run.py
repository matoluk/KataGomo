#!/usr/bin/env python3
"""One training run with a fixed wall-clock budget.

Self-play runs the whole time and picks up each new net; shuffle -> train -> export
repeat next to it on the same GPU. Training is throttled to a fixed number of
training samples per generated row, so runs differ only in what you change.

KataGo's improvements are switches (see features.py): start from a preset, then
turn single ones on or off.

Examples (from the repository root, with PyTorch installed):
  python gomoku_az/run.py runs/az1 --hours 3                        # classic AlphaZero
  python gomoku_az/run.py runs/az_soft --hours 3 --on soft-policy
  python gomoku_az/run.py runs/kg1 --hours 3 --preset katagomo --off lcb
"""
import argparse, csv, glob, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

import features

SRC = Path(__file__).resolve().parent.parent          # repository root
ENGINE = Path(os.environ.get("KATAGO_ENGINE", SRC / "cpp" / "build" / "katago"))
LIBS = os.environ.get("KATAGO_LIBS")                  # directory with CUDA libraries, if not system-wide
ENGINE_ENV = {**os.environ, **({"LD_LIBRARY_PATH": LIBS} if LIBS else {})}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("run", help="new run directory")
p.add_argument("--hours", type=float, required=True)
p.add_argument("--preset", choices=sorted(features.PRESETS), default="az")
p.add_argument("--on", action="append", default=[], metavar="SWITCH", help="turn a feature on (repeatable)")
p.add_argument("--off", action="append", default=[], metavar="SWITCH", help="turn a feature off (repeatable)")
p.add_argument("--size", default="b6c96", choices=["b6c96", "b10c128"])
p.add_argument("--model", help="exact name from modelconfigs.py; overrides --size and the net switches")
p.add_argument("--window", type=int, default=1_000_000, help="data rows kept when growing-window is off")
p.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE", help="self-play config override")
p.add_argument("--train-arg", action="append", default=[], help="extra argument for train.py (repeatable)")
p.add_argument("--ratio", type=float, default=4.0, help="training samples per new data row")
p.add_argument("--epoch", type=int, default=500_000, help="training samples between exports")
p.add_argument("--min-rows", type=int, default=150_000)
p.add_argument("--batch", type=int, default=256)
a = p.parse_args()
enabled, settings = features.resolve(a.preset, a.on, a.off)
a.model = a.model or features.net_name(a.size, settings)
train_args = [x for k, v in settings.items() if k.startswith("train:") for x in (k[6:], v)]

run = Path(a.run).resolve()
if run.exists():
    sys.exit(f"{run} already exists; every run gets its own directory")
for d in ("models", "selfplay", "shuffled", "toexport", "exporting", "train", "tmp", "logs"):
    (run / d).mkdir(parents=True)

# self-play config: base file, measured speed settings for this GPU, then --cfg
overrides = {"numNNServerThreadsPerModel": "2", "gpuToUseThread0": "0", "gpuToUseThread1": "0",
             "nnMaxBatchSize": "256", "numGameThreads": "512", "logGamesEvery": "500"}
overrides.update((k[4:], str(v)) for k, v in settings.items() if k.startswith("cfg:"))
overrides.update(kv.split("=", 1) for kv in a.cfg)
cfg = (SRC / "scripts" / "selfplay_freestyle15.cfg").read_bytes().decode("latin-1")
cfg = "\n".join(l for l in cfg.splitlines()
                if not any(re.match(rf"\s*{re.escape(k)}\s*=", l) for k in overrides))
cfg += "\n\n# run.py\n" + "".join(f"{k} = {v}\n" for k, v in overrides.items())
(run / "selfplay.cfg").write_bytes(cfg.encode("latin-1"))
(run / "run.json").write_text(json.dumps({**vars(a), "overrides": overrides,
    "features_on": enabled, "settings": settings,
    "commit": subprocess.getoutput(f"git -C {SRC} rev-parse HEAD")}, indent=2))
print(f"preset {a.preset}, net {a.model}, on: {', '.join(enabled) or 'nothing'}", flush=True)

pyenv = {**os.environ, "PYTHONPATH": str(SRC / "python"), "PYTHONDONTWRITEBYTECODE": "1",
         "PYTHONUNBUFFERED": "1"}

start = time.time()
deadline = start + a.hours * 3600
events = open(run / "events.csv", "w", newline="")
writer = csv.writer(events)
writer.writerow(["elapsed_s", "event", "name", "train_samples", "data_rows"])


def log(event, name="", samples="", rows=""):
    writer.writerow([round(time.time() - start), event, name, samples, rows])
    events.flush()
    print(f"[{time.time() - start:7.0f}s] {event} {name} {samples} {rows}", flush=True)


def py(script, args, logname, timeout=None):
    with open(run / "logs" / logname, "a") as f:
        r = subprocess.run([sys.executable, str(SRC / "python" / script), *map(str, args)],
                           env=pyenv, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{script} failed (exit {r.returncode}), see {run}/logs/{logname}")


def shuffle(n):
    out = run / "shuffled" / f"{n:05d}"
    out.mkdir()
    for part, keep, lo, hi in (("train", int(a.epoch * 1.2), 0.0, 0.97), ("val", 51200, 0.97, 1.0)):
        (run / "tmp" / part).mkdir(exist_ok=True)
        window = ["-max-rows", a.window] if settings["window:capped"] else []
        py("shuffle.py", [run / "selfplay", "-expand-window-per-row", settings["window:expand"],
            "-taper-window-exponent", settings["window:exponent"], *window,
            "-out-dir", out / part, "-out-tmp-dir", run / "tmp" / part,
            "-approx-rows-per-out-file", 50000, "-num-processes", 8, "-batch-size", a.batch,
            "-min-rows", a.min_rows, "-keep-target-rows", keep,
            "-only-include-md5-path-prop-lbound", lo, "-only-include-md5-path-prop-ubound", hi,
            "-output-npz"], "shuffle.log")
    if not (out / "train.json").exists():      # not enough data yet
        shutil.rmtree(out)
        return None
    link = run / "shuffled" / "current_tmp"
    link.symlink_to(out.name)
    link.replace(run / "shuffled" / "current")
    for old in sorted(d for d in (run / "shuffled").iterdir() if d.name.isdigit())[:-2]:
        shutil.rmtree(old)
    return json.loads((out / "train.json").read_text())["range"][1]


def export():
    done = 0
    for src in sorted((run / "toexport").iterdir(), key=lambda d: d.stat().st_mtime):
        if src.name.endswith(".tmp"):
            continue
        dst = run / "exporting" / src.name
        swa = ["-use-swa"] if settings["export:swa"] else []
        py("export_model_pytorch.py", ["-checkpoint", src / "model.ckpt", "-export-dir", dst,
            "-model-name", src.name, "-filename-prefix", "model", *swa], "export.log")
        subprocess.run(["gzip", str(dst / "model.bin")], check=True)
        shutil.move(src / "model.ckpt", dst / "model.ckpt")
        src.rmdir()
        dst.rename(run / "models" / src.name)   # atomic: self-play sees a complete net
        s, d = re.search(r"-s(\d+)-d(\d+)$", src.name).groups()
        log("net", src.name, s, d)
        done += 1
    return done


def data_files():
    return len(glob.glob(str(run / "selfplay" / "*" / "tdata" / "*.npz")))


selfplay_log = open(run / "logs" / "selfplay.log", "w")
selfplay = subprocess.Popen([str(ENGINE), "selfplay", "-config", str(run / "selfplay.cfg"),
    "-models-dir", str(run / "models"), "-output-dir", str(run / "selfplay")],
    env=ENGINE_ENV, stdout=selfplay_log, stderr=subprocess.STDOUT)
signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
log("start")

try:
    n, seen_files, trainable = 0, 0, False
    while time.time() < deadline:
        if selfplay.poll() is not None:
            raise RuntimeError(f"self-play stopped (exit {selfplay.returncode}), see {run}/logs/selfplay.log")
        # reshuffle before every epoch if self-play has written new data
        files = data_files()
        if files != seen_files:
            seen_files = files
            n += 1
            rows = shuffle(n)
            if rows is not None:
                log("shuffle", f"{n:05d}", "", rows)
                trainable = True
        if not trainable:
            time.sleep(15)
            continue
        py("train.py", ["-traindir", run / "train" / "t0", "-datadir", run / "shuffled" / "current",
            "-exportdir", run / "toexport", "-exportprefix", a.model, "-pos-len", 15,
            "-batch-size", a.batch, "-model-kind", a.model, "-samples-per-epoch", a.epoch,
            "-max-epochs-this-instance", 1, "-max-train-bucket-per-new-data", a.ratio,
            "-max-train-bucket-size", 4 * a.epoch, "-stop-when-train-bucket-limited",
            "-quit-if-no-data", "-lr-scale", 1, "-value-loss-scale", 0.6, "-use-fp16",
            *train_args, *a.train_arg], "train.log")
        if not export():
            trainable = False                   # train bucket empty: wait for data
    log("deadline")
finally:
    selfplay.send_signal(signal.SIGINT)         # finishes and writes buffered data
    try:
        selfplay.wait(timeout=300)
    except subprocess.TimeoutExpired:
        selfplay.kill()
    log("stopped", f"selfplay exit {selfplay.returncode}")
