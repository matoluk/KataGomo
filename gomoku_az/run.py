#!/usr/bin/env python3
"""One training run with a fixed wall-clock budget, which can be continued later.

Self-play runs the whole time and picks up each new net; shuffle -> train -> export
repeat next to it on the same GPU. Training is throttled to a fixed number of
training samples per generated row, so runs differ only in what you change.

KataGo's improvements are switches (see features.py): start from a preset, then
turn single ones on or off.

Every --checkpoint-minutes of training time, the newest net that existed at that
moment is copied to RUN/checkpoints/HHhMM/. --resume continues a finished or
interrupted run for another --hours with its saved settings. To stop early but
cleanly, create the file RUN/STOP (it is checked between training epochs).

Memory use is written to RUN/memory.csv every 30 s. Self-play is started again if
it dies, and restarted cleanly if it grows above $SELFPLAY_MAX_GB (default 20).
With $SELFPLAY_PRELOAD set to the library built from memlog.c, the engine also logs what
TCMalloc holds to RUN/logs/tcmalloc.csv, and $MEMLOG_RELEASE=60 gives free memory back.

Examples (from the repository root, with PyTorch installed):
  python gomoku_az/run.py runs/az1 --hours 8                        # classic AlphaZero
  python gomoku_az/run.py runs/az1 --hours 4 --resume               # 4 more hours
  python gomoku_az/run.py runs/az_soft --hours 3 --on soft-policy
  python gomoku_az/run.py runs/kg1 --hours 3 --preset katagomo --off lcb
"""
import argparse, csv, glob, json, os, re, shutil, signal, subprocess, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # some Pythons do not add the script's folder
import features

SRC = Path(__file__).resolve().parent.parent          # repository root
ENGINE = Path(os.environ.get("KATAGO_ENGINE", SRC / "cpp" / "build" / "katago"))
LIBS = os.environ.get("KATAGO_LIBS")                  # directory with CUDA libraries, if not system-wide
ENGINE_ENV = {**os.environ, **({"LD_LIBRARY_PATH": LIBS} if LIBS else {})}
SELFPLAY_MAX_GB = float(os.environ.get("SELFPLAY_MAX_GB", 20))   # restart self-play above this
SELFPLAY_MAX_RESTARTS = 5                                        # after it died, per session
SELFPLAY_PRELOAD = os.environ.get("SELFPLAY_PRELOAD")            # memlog.so, optional
NN_CACHE = 21     # self-play evaluation cache of 2^21 entries, 0.55 to 0.6 GB per loaded net when it is full (measured)

# settings fixed when a run is created; --resume reads them back from run.json
DEFAULTS = {"preset": "az", "size": "b6c96", "model": None, "window": 1_000_000, "ratio": 4.0,
            "epoch": 500_000, "min_rows": 150_000, "batch": 256, "checkpoint_minutes": 30.0}
LISTS = ("on", "off", "cfg", "train_arg")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("run", help="run directory (new, unless --resume)")
p.add_argument("--hours", type=float, required=True, help="wall-clock time of this session")
p.add_argument("--resume", action="store_true", help="continue RUN with its saved settings")
p.add_argument("--preset", choices=sorted(features.PRESETS), help="default az")
p.add_argument("--on", action="append", default=[], metavar="SWITCH", help="turn a feature on (repeatable)")
p.add_argument("--off", action="append", default=[], metavar="SWITCH", help="turn a feature off (repeatable)")
p.add_argument("--size", choices=["b6c96", "b10c128"], help="default b6c96")
p.add_argument("--model", help="exact name from modelconfigs.py; overrides --size and the net switches")
p.add_argument("--window", type=int, help="data rows kept when growing-window is off, default 1000000")
p.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE", help="self-play config override")
p.add_argument("--train-arg", action="append", default=[], help="extra argument for train.py (repeatable)")
p.add_argument("--ratio", type=float, help="training samples per new data row, default 4")
p.add_argument("--epoch", type=int, help="training samples between exports, default 500000")
p.add_argument("--min-rows", type=int, help="data rows before training starts, default 150000")
p.add_argument("--batch", type=int, help="default 256")
p.add_argument("--checkpoint-minutes", type=float, help="how often to keep a copy of the net, default 30")
p.add_argument("--nn-cache", type=int, metavar="LOG2", help="self-play evaluation cache of 2^LOG2 entries "
               f"(speed and memory only, so --resume may change it), default {NN_CACHE}")
a = p.parse_args()

run = Path(a.run).resolve()
commit = subprocess.getoutput(f"git -C {SRC} rev-parse HEAD")
if a.resume:
    if not (run / "run.json").exists():
        sys.exit(f"nothing to resume: {run / 'run.json'} not found")
    given = [k for k in DEFAULTS if getattr(a, k) is not None] + [k for k in LISTS if getattr(a, k)]
    if given:
        sys.exit("--resume keeps the saved settings; remove: " + ", ".join("--" + k.replace("_", "-") for k in given))
    saved = json.loads((run / "run.json").read_text())
    for k in (*DEFAULTS, *LISTS):
        setattr(a, k, saved.get(k, DEFAULTS.get(k, [])))
    enabled, settings = saved["features_on"], saved["settings"]
    if saved["commit"] != commit:
        print(f"note: run started at commit {saved['commit'][:8]}, code is now at {commit[:8]}")
else:
    if run.exists():
        sys.exit(f"{run} already exists; use --resume to continue it, or another directory")
    for k, v in DEFAULTS.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    enabled, settings = features.resolve(a.preset, a.on, a.off)
    a.model = a.model or features.net_name(a.size, settings)
train_args = [x for k, v in settings.items() if k.startswith("train:") for x in (k[6:], v)]

for d in ("models", "selfplay", "shuffled", "toexport", "exporting", "train", "tmp", "logs", "checkpoints"):
    (run / d).mkdir(parents=True, exist_ok=True)

if a.resume:
    # leftovers of an interrupted session: redo a half-done export, drop partial files
    for d in (run / "exporting").iterdir():
        if (d / "model.ckpt").exists():
            (run / "toexport" / d.name).mkdir(exist_ok=True)
            (d / "model.ckpt").rename(run / "toexport" / d.name / "model.ckpt")
        shutil.rmtree(d)
    for d in (run / "toexport").iterdir():
        if d.name.endswith(".tmp") or not (d / "model.ckpt").exists():
            shutil.rmtree(d)
    (run / "STOP").unlink(missing_ok=True)
    if a.nn_cache is not None:
        cfg = (run / "selfplay.cfg").read_bytes().decode("latin-1")
        cfg = re.sub(r"(?m)^\s*nnCacheSizePowerOfTwo\s*=.*\n?", "", cfg).rstrip("\n")
        (run / "selfplay.cfg").write_bytes(f"{cfg}\nnnCacheSizePowerOfTwo = {a.nn_cache}\n".encode("latin-1"))
else:
    # self-play config: base file, measured speed settings for this GPU, then --cfg
    # nodeTableShardsPowerOfTwo: each game makes its own search, which by default allocates 65536 shards
    # (a map and two mutexes each, 8 MB, 4 GB for 512 games); one thread per game does with 256
    # shards. It only changes memory, not the search.
    overrides = {"numNNServerThreadsPerModel": "2", "gpuToUseThread0": "0", "gpuToUseThread1": "0",
                 "nnMaxBatchSize": "256", "numGameThreads": "512", "logGamesEvery": "500",
                 "nodeTableShardsPowerOfTwo": "8", "nnCacheSizePowerOfTwo": str(a.nn_cache or NN_CACHE)}
    overrides.update((k[4:], str(v)) for k, v in settings.items() if k.startswith("cfg:"))
    overrides.update(kv.split("=", 1) for kv in a.cfg)
    cfg = (SRC / "scripts" / "selfplay_freestyle15.cfg").read_bytes().decode("latin-1")
    cfg = "\n".join(l for l in cfg.splitlines()
                    if not any(re.match(rf"\s*{re.escape(k)}\s*=", l) for k in overrides))
    cfg += "\n\n# run.py\n" + "".join(f"{k} = {v}\n" for k, v in overrides.items())
    (run / "selfplay.cfg").write_bytes(cfg.encode("latin-1"))
    saved = {**{k: getattr(a, k) for k in (*DEFAULTS, *LISTS)}, "hours": a.hours, "overrides": overrides,
             "features_on": enabled, "settings": settings, "commit": commit}

history = []
if a.resume and (run / "events.csv").exists():
    with open(run / "events.csv", newline="") as f:
        history = list(csv.DictReader(f))
offset = max((float(r["elapsed_s"]) for r in history), default=0.0)    # training time so far
nets = [(float(r["elapsed_s"]), r["name"]) for r in history if r["event"] == "net"]
if a.resume:
    saved.setdefault("resumed", []).append({"after_s": offset, "hours": a.hours, "commit": commit,
                                            "date": time.strftime("%Y-%m-%d %H:%M"),
                                            **({"nn_cache": a.nn_cache} if a.nn_cache is not None else {})})
(run / "run.json").write_text(json.dumps(saved, indent=2))
print(f"preset {a.preset}, net {a.model}, on: {', '.join(enabled) or 'nothing'}"
      + (f", continuing after {offset / 3600:.2f} h" if a.resume else ""), flush=True)

pyenv = {**os.environ, "PYTHONPATH": str(SRC / "python"), "PYTHONDONTWRITEBYTECODE": "1",
         "PYTHONUNBUFFERED": "1"}

start = time.time()
deadline = start + a.hours * 3600
events = open(run / "events.csv", "a" if history else "w", newline="")
writer = csv.writer(events)
if not history:
    writer.writerow(["elapsed_s", "event", "name", "train_samples", "data_rows"])


def elapsed():
    return offset + time.time() - start


def log(event, name="", samples="", rows=""):
    t = elapsed()
    writer.writerow([round(t, 1), event, name, samples, rows])
    events.flush()
    print(f"[{t:7.0f}s] {event} {name} {samples} {rows}", flush=True)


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
    link.unlink(missing_ok=True)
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
        shutil.rmtree(dst, ignore_errors=True)
        swa = ["-use-swa"] if settings["export:swa"] else []
        py("export_model_pytorch.py", ["-checkpoint", src / "model.ckpt", "-export-dir", dst,
            "-model-name", src.name, "-filename-prefix", "model", *swa], "export.log")
        subprocess.run(["gzip", str(dst / "model.bin")], check=True)
        shutil.move(src / "model.ckpt", dst / "model.ckpt")
        src.rmdir()
        dst.rename(run / "models" / src.name)   # atomic: self-play sees a complete net
        s, d = re.search(r"-s(\d+)-d(\d+)$", src.name).groups()
        nets.append((elapsed(), src.name))
        log("net", src.name, s, d)
        done += 1
    return done


def checkpoint():
    """Keep the net that was newest at each multiple of --checkpoint-minutes of training time."""
    step = a.checkpoint_minutes * 60
    for k in range(1, int(elapsed() // step) + 1) if step > 0 else ():
        minutes = round(k * step / 60)
        out = run / "checkpoints" / f"{minutes // 60:02d}h{minutes % 60:02d}"
        ready = [name for t, name in nets if t <= k * step]
        if out.exists() or not ready:
            continue
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(run / "models" / ready[-1], tmp)
        (tmp / "net.txt").write_text(ready[-1] + "\n")
        tmp.rename(out)
        log("checkpoint", f"{out.name} {ready[-1]}")


def data_files():
    return len(glob.glob(str(run / "selfplay" / "*" / "tdata" / "*.npz")))


def start_selfplay():
    env = dict(ENGINE_ENV)
    if SELFPLAY_PRELOAD:
        env.update(LD_PRELOAD=SELFPLAY_PRELOAD, MEMLOG_FILE=str(run / "logs" / "tcmalloc.csv"))
    return subprocess.Popen([str(ENGINE), "selfplay", "-config", str(run / "selfplay.cfg"),
        "-models-dir", str(run / "models"), "-output-dir", str(run / "selfplay")],
        env=env, stdout=selfplay_log, stderr=subprocess.STDOUT)


def stop_selfplay():
    selfplay.send_signal(signal.SIGINT)         # finishes and writes buffered data
    try:
        selfplay.wait(timeout=300)
    except subprocess.TimeoutExpired:
        selfplay.kill()
        selfplay.wait()


def memory_gb():
    """Resident memory of self-play and of this run's other processes, and what the machine has free."""
    parent, rss = {}, {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/status") as f:
                status = dict(line.split(":", 1) for line in f)
        except OSError:                          # the process ended meanwhile
            continue
        parent[int(d)] = int(status["PPid"])
        rss[int(d)] = int(status.get("VmRSS", "0").split()[0]) / 2**20
    others = 0.0
    for pid in rss:
        up = pid
        while up and up != os.getpid():
            up = parent.get(up, 0)
        if up and pid != selfplay.pid:
            others += rss[pid]
    with open("/proc/meminfo") as f:
        free = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:")) / 2**20
    return rss.get(selfplay.pid, 0.0), others, free


def memory_log(finished):
    with open(run / "memory.csv", "a") as f:
        if f.tell() == 0:
            f.write("elapsed_s,selfplay_gb,others_gb,available_gb\n")
        while True:
            f.write("{:.0f},{:.2f},{:.2f},{:.2f}\n".format(elapsed(), *memory_gb()))
            f.flush()
            if finished.wait(30):
                return


selfplay_log = open(run / "logs" / "selfplay.log", "a")
selfplay = start_selfplay()
restarts = 0
signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
log("start")
finished = threading.Event()
threading.Thread(target=memory_log, args=(finished,), daemon=True).start()

try:
    n = max((int(d.name) for d in (run / "shuffled").iterdir() if d.name.isdigit()), default=0)
    seen_files, trainable = 0, False
    while time.time() < deadline:
        checkpoint()
        if (run / "STOP").exists():
            log("stop-requested")
            break
        if selfplay.poll() is not None:
            if restarts == SELFPLAY_MAX_RESTARTS:
                raise RuntimeError(f"self-play stopped (exit {selfplay.returncode}), see {run}/logs/selfplay.log")
            restarts += 1
            log("selfplay-restart", f"after exit {selfplay.returncode}")
            selfplay = start_selfplay()
        elif memory_gb()[0] > SELFPLAY_MAX_GB:
            log("selfplay-restart", f"above {SELFPLAY_MAX_GB:g} GB")
            stop_selfplay()
            selfplay = start_selfplay()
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
    else:
        log("deadline")
finally:
    stop_selfplay()
    finished.set()
    checkpoint()
    log("stopped", f"selfplay exit {selfplay.returncode}")
