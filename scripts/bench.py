#!/usr/bin/env python3
"""Measure what each obs-smartcam feature costs in CPU and GPU time.

Plays the same clip through the whole app (--replay) with different flags and samples the app's own
counters in /proc, so the numbers stay useful while other programs run. Frame rate and latency do
depend on the load of the machine: such runs are marked "noisy". Needs Linux and ffmpeg.

  scripts/bench.py --out result.json            all scenarios, twice (10 to 25 minutes)
  scripts/bench.py --out r.json --only base,emotion
  scripts/bench.py --out r.json --compare       is the analysis the same with --remove-background?
"""
import argparse
import collections
import glob
import http.client
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TICKS = os.sysconf("SC_CLK_TCK")
CORES = os.cpu_count() or 1
FPS = 30
CLIP_SECONDS = 10
KIB = {"MiB": 1024, "GiB": 1024 * 1024}
PLAIN = ["--no-auto-frame", "--no-emotion", "--no-reactions"]

# name: (flags, /video clients, model for --remove-background). Every feature is added to "base".
SCENARIOS = {
    "no-client": (PLAIN, 0, None),
    "base": (PLAIN, 1, None),
    "auto-frame": (["--no-emotion", "--no-reactions"], 1, None),
    "emotion": (["--no-auto-frame", "--no-reactions"], 1, None),
    "reactions": (["--no-auto-frame", "--no-emotion"], 1, None),
    "capture-1080p": (PLAIN + ["--width", "1920", "--height", "1080", "--frame-size", "1280x720"], 1, None),
    "enhance": (PLAIN + ["--enhance"], 1, None),
    "background-pphumanseg": (PLAIN + ["--remove-background"], 1, "pphumanseg"),
    "background-rvm": (PLAIN + ["--remove-background"], 1, "rvm"),
    "background-rvm-blur": (PLAIN + ["--background", "blur"], 1, "rvm"),
    "defaults": ([], 1, None),
    "defaults-no-client": ([], 0, None),  # e.g. OBS has shut down its hidden browser sources
    "defaults+enhance": (["--enhance"], 1, None),
    "defaults+background": (["--remove-background"], 1, "rvm"),
    "everything": (["--enhance", "--remove-background"], 1, "rvm"),
    "everything-2-clients": (["--enhance", "--remove-background"], 2, "rvm"),
    "everything-cpu": (["--enhance", "--remove-background", "--cpu"], 1, "rvm"),
}


def make_clip(folder, width, height):
    """Slow, seamless pan and zoom over the test photo, with camera-like noise."""
    path = os.path.join(folder, f"clip-{width}x{height}.mjpeg")
    if os.path.exists(path):
        return path
    frames = FPS * CLIP_SECONDS
    phase = f"2*PI*on/{frames}"
    # Zooming on a large picture keeps the movement smooth: zoompan moves in whole pixels.
    zoom = (f"crop=640:360:0:20,scale=3840:2160,zoompan=z='1.3+0.25*sin({phase})':d=1:fps={FPS}:s={width}x{height}"
            f":x='(iw-iw/zoom)*(0.55+0.3*cos({phase}))':y='(ih-ih/zoom)*(0.35+0.2*sin(2*{phase}))'"
            ",noise=alls=7:allf=t,format=yuvj422p")
    part = path + ".part"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", str(FPS), "-i",
                    os.path.join(ROOT, "models/test.jpg"), "-vf", zoom, "-frames:v", str(frames),
                    "-c:v", "mjpeg", "-q:v", "5", "-f", "mjpeg", part], check=True)
    os.rename(part, path)
    return path


# ---- counters in /proc ----

def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def thread_cpu(pid):
    """CPU seconds per thread id, with a readable role."""
    out = {}
    for path in glob.glob(f"/proc/{pid}/task/*/stat"):
        text = read(path)
        if not text:
            continue
        tid = int(path.split("/")[4])
        name = text[text.index("(") + 1:text.rindex(")")]
        fields = text[text.rindex(")") + 2:].split()
        role = "main" if tid == pid else "helpers" if name == "obs-smartcam" else name
        out[tid] = (role, (int(fields[11]) + int(fields[12])) / TICKS)
    return out


def process_cpu(pid):
    fields = read(f"/proc/{pid}/stat").rpartition(")")[2].split()
    return (int(fields[11]) + int(fields[12])) / TICKS


def gpu_counters(pid):
    """GPU engine seconds and VRAM MiB of one process. Several files can share one DRM client."""
    clients = {}
    for path in glob.glob(f"/proc/{pid}/fdinfo/*"):
        # The kernel prints memory in the largest unit that divides it: "1500 KiB", but "2 MiB".
        info = {key: int(value) * KIB.get(unit, 1)
                for key, value, unit in re.findall(r"^(drm-[\w-]+):\s*(\d+)(?: (\w+))?", read(path), re.M)}
        if "drm-client-id" in info:
            clients[info["drm-client-id"]] = info
    total = lambda key: sum(c.get(key, 0) for c in clients.values())
    return {"compute": total("drm-engine-compute") / 1e9, "gfx": total("drm-engine-gfx") / 1e9,
            "vram": (total("drm-resident-vram") or total("drm-memory-vram")) / 1024}


def all_gpu_seconds():
    pids = [p for p in os.listdir("/proc") if p.isdigit() and os.access(f"/proc/{p}/fdinfo", os.R_OK)]
    return {p: c["compute"] + c["gfx"] for p in pids for c in [gpu_counters(p)] if c["compute"] + c["gfx"] > 0}


def machine_cpu():
    v = [int(x) for x in read("/proc/stat").split("\n", 1)[0].split()[1:9]]
    return (sum(v) - v[3] - v[4]) / TICKS


def gpu_clocks_mhz():
    """Core and memory clock (amdgpu). At a lower clock the same work keeps the GPU busy for longer."""
    read_all = lambda n: [read(p) for p in glob.glob(f"/sys/class/drm/card*/device/hwmon/hwmon*/freq{n}_input")]
    return [max((int(v) / 1e6 for v in read_all(n) if v.strip()), default=0) for n in (1, 2)]


def wait_for_quiet(limit_s, max_busy=0.25):
    """Waits until other programs use little CPU, but not longer than limit_s."""
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        before, t = machine_cpu(), time.monotonic()
        time.sleep(2)
        if (machine_cpu() - before) / (time.monotonic() - t) / CORES < max_busy:
            return


# ---- clients and the app ----

class Client(threading.Thread):
    """Reads /video or an event stream and keeps (time, data) of everything that arrives."""

    def __init__(self, port, path):
        super().__init__(daemon=True)
        self.path = path
        self.got = []
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.conn.request("GET", path)
        self.response = self.conn.getresponse()
        self.start()

    def run(self):
        try:
            if self.path == "/video":
                self.read_pictures()
            while line := self.response.readline():
                if line.startswith(b"data: "):
                    self.got.append((time.monotonic(), json.loads(line[6:])))
        except (OSError, ValueError, http.client.HTTPException):
            pass  # the app has been stopped

    def read_pictures(self):
        size, last = 0, b""
        while chunk := self.response.read1(1 << 16):
            # Every picture ends with the JPEG end marker, which appears nowhere else in it.
            parts = (last + chunk).split(b"\xff\xd9")
            size += len(chunk)
            for _ in parts[1:]:
                self.got.append((time.monotonic(), size))
                size = 0
            last = parts[-1][-1:]

    def between(self, t0, t1):
        return [(t, d) for t, d in self.got if t0 <= t <= t1]


class App:
    def __init__(self, args, flags, model):
        self.output = []
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        flags = flags + args.extra.split()
        big = "--enhance" in flags or "1920" in flags
        clip = make_clip(args.clips, *((1920, 1080) if big else (1280, 720)))
        env = dict(os.environ)
        if model == "pphumanseg":  # hide an installed Robust Video Matting model
            env["XDG_DATA_HOME"] = args.empty
        self.command = [args.binary, "--replay", clip, "--port", str(self.port), *flags]
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        self.pid = self.process.pid
        threading.Thread(target=self.collect, daemon=True).start()

    def collect(self):
        while chunk := os.read(self.process.stdout.fileno(), 65536):
            self.output.append((time.monotonic(), chunk.decode(errors="replace")))

    def text(self):
        return "".join(c for _, c in list(self.output))

    def background_model(self):
        m = re.search(r"Background +: replaced, using (.+)", self.text())
        return m[1].strip() if m else None

    def wait_ready(self):
        end = time.monotonic() + 60
        while "Press Ctrl+C" not in self.text():
            if self.process.poll() is not None or time.monotonic() > end:
                raise RuntimeError("the app did not start:\n" + self.text())
            time.sleep(0.05)

    def status(self, t0, t1):
        """The status lines printed between two moments, as (time, fields)."""
        out = []
        for t, chunk in list(self.output):
            for line in chunk.split("\r"):
                m = re.search(r"\[frame +(\d+)\]", line)
                if m and t0 <= t <= t1:
                    out.append((t, int(m[1]), dict(re.findall(r"(det|emo|hand)=([\d.]+)ms", line))))
        return out

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def overlay_costs(args):
    """Drawing time per 1280x720 frame of the virtual camera overlays, as printed by overlay_test."""
    test = os.path.join(os.path.dirname(args.binary), "overlay_test")
    if not os.path.exists(test):
        return {}
    texts = [subprocess.run([test], capture_output=True, text=True).stdout for _ in range(3)]
    found = [dict(re.findall(r"^([\w -]+): ([\d.e-]+) ms/frame", t, re.M)) for t in texts]
    return {k: min(float(f[k]) for f in found) for k in found[0]}  # the lowest is the least disturbed


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def run_scenario(args, name):
    flags, clients, model = SCENARIOS[name]
    wait_for_quiet(args.quiet_wait)
    app = App(args, flags, model)
    try:
        app.wait_ready()
        videos = [Client(app.port, "/video") for _ in range(clients)]
        time.sleep(args.warmup)
        t0, cpu0, threads0, gpu0 = time.monotonic(), process_cpu(app.pid), thread_cpu(app.pid), gpu_counters(app.pid)
        machine0, others0, clocks = machine_cpu(), all_gpu_seconds(), []
        while time.monotonic() - t0 < args.seconds:
            time.sleep(0.5)
            clocks.append(gpu_clocks_mhz())
        t1, cpu1, threads1, gpu1 = time.monotonic(), process_cpu(app.pid), thread_cpu(app.pid), gpu_counters(app.pid)
        machine1, others1 = machine_cpu(), all_gpu_seconds()
        memory = {k: int(v) / 1024 for k, v in re.findall(r"(VmRSS|RssAnon):\s*(\d+)", read(f"/proc/{app.pid}/status"))}
        if app.process.poll() is not None:
            raise RuntimeError("the app stopped early:\n" + app.text()[-2000:])
    finally:
        app.stop()

    dt = t1 - t0
    roles = collections.Counter()
    for tid, (role, seconds) in threads1.items():
        roles[role] += seconds - threads0.get(tid, (role, 0.0))[1]
    status = app.status(t0, t1)
    processed = (status[-1][1] - status[0][1]) / (status[-1][0] - status[0][0]) if len(status) > 1 else 0.0
    result = {
        "scenario": name,
        "command": " ".join(app.command[1:]),
        "cpu_percent": (cpu1 - cpu0) / dt * 100,
        "cpu_percent_by_thread": {k: round(v / dt * 100, 1) for k, v in roles.most_common()},
        "gpu_percent": (gpu1["compute"] + gpu1["gfx"] - gpu0["compute"] - gpu0["gfx"]) / dt * 100,
        "gpu_gfx_percent": (gpu1["gfx"] - gpu0["gfx"]) / dt * 100,
        "rss_anon_mib": memory.get("RssAnon", 0),  # without the mapped clip and the binary with its models
        "rss_mib": memory.get("VmRSS", 0),
        "vram_mib": gpu1["vram"],
        "processed_fps": processed,
        "load_average": os.getloadavg()[0],
        "other_cpu_percent_of_machine": ((machine1 - machine0) - (cpu1 - cpu0)) / dt / CORES * 100,
        "other_gpu_percent": sum(v - others0.get(p, v) for p, v in others1.items() if p != str(app.pid)) / dt * 100,
        "gpu_clock_mhz": statistics.mean(c[0] for c in clocks),
        "gpu_memory_clock_mhz": statistics.mean(c[1] for c in clocks),
    }
    if processed > 0:
        result["cpu_ms_per_frame"] = result["cpu_percent"] * 10 / processed
        result["gpu_ms_per_frame"] = result["gpu_percent"] * 10 / processed
    for key, label in (("det", "face_ms"), ("emo", "emotion_ms"), ("hand", "hands_ms")):
        values = [float(s[2][key]) for s in status if key in s[2]]
        if values:
            result[label] = statistics.median(values)
    if videos:
        streams = [v.between(t0, t1) for v in videos]
        gaps = [(b[0] - a[0]) * 1000 for s in streams for a, b in zip(s, s[1:])]
        result["video_fps"] = sum(len(s) for s in streams) / dt / len(streams)
        if gaps:
            result.update(video_gap_median_ms=statistics.median(gaps), video_gap_p95_ms=percentile(gaps, 0.95),
                          video_kib_per_frame=statistics.mean(d for s in streams for _, d in s) / 1024)
    if model:
        result["background_model"] = app.background_model()
    result["warnings"] = sorted({w.strip() for w in re.findall(r"Warning: .*", app.text())})
    result["noisy"] = result["other_cpu_percent_of_machine"] > 30 or result["other_gpu_percent"] > 10
    return result


# ---- report ----

COLUMNS = (("CPU %", "cpu_percent", 0), ("CPU ms/frame", "cpu_ms_per_frame", 1), ("GPU %", "gpu_percent", 0),
           ("GPU ms/frame", "gpu_ms_per_frame", 1), ("RSS anon MiB", "rss_anon_mib", 0), ("VRAM MiB", "vram_mib", 0),
           ("FPS", "processed_fps", 1), ("/video FPS", "video_fps", 1), ("gap median ms", "video_gap_median_ms", 0),
           ("gap p95 ms", "video_gap_p95_ms", 0), ("face ms", "face_ms", 1), ("emotion ms", "emotion_ms", 1),
           ("hands ms", "hands_ms", 1))


def table(runs):
    """Mean of the runs of each scenario, with half the distance between lowest and highest."""
    lines = ["| Scenario | " + " | ".join(c[0] for c in COLUMNS) + " | noisy runs |", "|---" * (len(COLUMNS) + 2) + "|"]
    for name in SCENARIOS:
        same = [r for r in runs if r["scenario"] == name]
        if not same:
            continue
        cells = []
        for _, key, digits in COLUMNS:
            v = [r[key] for r in same if r.get(key) is not None]
            cells.append(f"{statistics.mean(v):.{digits}f} ± {(max(v) - min(v)) / 2:.{digits}f}" if v else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {sum(r['noisy'] for r in same)}/{len(same)} |")
    return "\n".join(lines)


# ---- does --remove-background change the analysis? ----

def watch_analysis(args, name, flags, model):
    """Runs the app and sorts its events by position in the clip."""
    wait_for_quiet(args.quiet_wait)
    app = App(args, flags, model)
    try:
        app.wait_ready()
        started = int(re.search(r"started at (\d+) ms", app.text())[1])
        video = Client(app.port, "/video")
        streams = {k: Client(app.port, f"/api/{k}/events") for k in ("framing", "emotion", "reactions")}
        time.sleep(args.warmup)
        t0 = time.monotonic()
        time.sleep(args.seconds)
        t1 = time.monotonic()
    finally:
        app.stop()
    camera_fps = int(re.search(r"@ (\d+) FPS", app.text())[1])
    clip_ms = FPS * CLIP_SECONDS * 1000 / camera_fps
    events = {k: [d for _, d in s.between(t0, t1)] for k, s in streams.items()}
    faces = [e for e in events["framing"] if e["tracking"]]
    emotions = events["emotion"]
    # An emotion event comes with every frame; the values change only with a new prediction.
    fresh = [b for a, b in zip(emotions, emotions[1:]) if (a["emotion"], a["confidence"]) != (b["emotion"], b["confidence"])]
    hands = events["reactions"]

    def by_position(items, value):
        slots = collections.defaultdict(list)
        for e in items:
            slots[int((e["ts"] - started) % clip_ms // 250)].append(value(e))
        return {k: statistics.mean(v) for k, v in sorted(slots.items())}

    status = app.status(t0, t1)
    ms = lambda key: statistics.median(float(s[2][key]) for s in status)
    return {
        "name": name,
        "background_model": app.background_model(),
        "frames_per_s": len(events["framing"]) / (t1 - t0),
        "video_fps": len(video.between(t0, t1)) / (t1 - t0),
        "face_found_share": len(faces) / max(1, len(events["framing"])),
        "emotion_predictions_per_s": len(fresh) / (t1 - t0),
        "emoji_visible_share": sum(e["visible"] for e in emotions) / max(1, len(emotions)),
        "top_emotions": dict(collections.Counter(e["emotion"] for e in fresh).most_common()),
        "hand_updates_per_s": len(hands) / (t1 - t0),
        "hands_found_share": sum(e["hands"] > 0 for e in hands) / max(1, len(hands)),
        "gestures": dict(collections.Counter(e["candidate"] for e in hands).most_common()),
        "face_ms": ms("det"), "emotion_ms": ms("emo"), "hands_ms": ms("hand"),
        "load_average": os.getloadavg()[0],
        "face_x": by_position(faces, lambda e: e["face"]["x"] + e["face"]["w"] / 2),
        "face_h": by_position(faces, lambda e: e["face"]["h"]),
        "confidence": by_position(fresh, lambda e: e["confidence"]),
        "visible": by_position(emotions, lambda e: float(e["visible"])),
        "hands": by_position(hands, lambda e: float(e["hands"])),
    }


def compare(args, has_rvm):
    kinds = [("off", [], None), ("rvm", ["--remove-background"], "rvm"), ("pphumanseg", ["--remove-background"], "pphumanseg")]
    if not has_rvm:
        kinds.pop(1)
    runs = []
    for rep in range(args.reps):
        for kind in kinds[::-1] if rep % 2 else kinds:
            runs.append(watch_analysis(args, *kind))
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in runs[-1].items() if k not in SERIES}, flush=True)
    # Two runs without background removal also differ a little; only a larger difference means something.
    differences = {}
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            pair = "off against " + (b["name"] if a["name"] == "off" else a["name"])
            if "off" in (a["name"], b["name"]):
                for key in SERIES:
                    shared = a[key].keys() & b[key].keys()
                    if shared:
                        differences.setdefault(pair, {}).setdefault(key, []).append(
                            statistics.mean(abs(a[key][k] - b[key][k]) for k in shared))
    differences = {p: {k: round(statistics.mean(v), 4) for k, v in d.items()} for p, d in differences.items()}
    print("Mean difference at the same clip position:")
    for pair, d in differences.items():
        print(f"  {pair}: {d}")
    return {"runs": runs, "differences": differences}


SERIES = ("face_x", "face_h", "confidence", "visible", "hands")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="JSON file to write")
    p.add_argument("--only", help="comma-separated scenarios: " + ", ".join(SCENARIOS))
    p.add_argument("--compare", action="store_true", help="compare face, emotion and hand results with and without --remove-background")
    p.add_argument("--reps", type=int, default=2, help="runs of each scenario, every other time in reverse order (default: 2)")
    p.add_argument("--seconds", type=float, default=12, help="sampling time of a run (default: 12)")
    p.add_argument("--warmup", type=float, default=4, help="time before sampling (default: 4)")
    p.add_argument("--quiet-wait", type=float, default=30, help="wait at most this long for other programs to calm down (default: 30)")
    p.add_argument("--extra", default="", help="more flags for the app in every run")
    p.add_argument("--binary", default=os.path.join(ROOT, "build/obs-smartcam"))
    p.add_argument("--clips", default=os.path.join(ROOT, "build/bench"), help="folder for the generated clips")
    args = p.parse_args()
    names = args.only.split(",") if args.only else list(SCENARIOS)
    if unknown := set(names) - set(SCENARIOS):
        p.error("unknown scenario: " + ", ".join(sorted(unknown)))
    os.makedirs(args.clips, exist_ok=True)

    result = {"started": time.strftime("%F %T"), "settings": {k: v for k, v in vars(args).items() if k != "empty"},
              "cores": CORES, "runs": [], "skipped": []}
    rvm = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
                       "obs-smartcam/models/rvm_mobilenetv3.ncnn.bin")
    has_rvm = os.path.exists(rvm)
    if not has_rvm:  # the app would use PP-HumanSeg instead
        result["skipped"] = ["rvm"] if args.compare else [n for n in names if SCENARIOS[n][2] == "rvm"]
        names = [n for n in names if n not in result["skipped"]]
        if result["skipped"]:
            print("Robust Video Matting is not installed; skipping", ", ".join(result["skipped"]))
    with tempfile.TemporaryDirectory() as args.empty:
        if args.compare:
            result.update(compare(args, has_rvm))
        else:
            for rep in range(args.reps):
                for name in names[::-1] if rep % 2 else names:
                    run = run_scenario(args, name)
                    result["runs"].append(run)
                    print(f"{len(result['runs'])}/{args.reps * len(names)} {name}: CPU {run['cpu_percent']:.0f}% GPU {run['gpu_percent']:.0f}% "
                          f"{run['processed_fps']:.1f} FPS, video {run.get('video_fps', 0):.1f} FPS" + (" (noisy)" if run["noisy"] else ""), flush=True)
                    with open(args.out, "w") as f:
                        json.dump(result, f, indent=1)
            result["table"] = table(result["runs"])
            print("\n" + result["table"])
            if not args.only:
                result["overlay_ms_per_frame"] = overlay_costs(args)
                print("\nVirtual camera overlays, ms per 1280x720 frame:", result["overlay_ms_per_frame"])
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
