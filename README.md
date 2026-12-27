<div align="center">

# obs-smartcam

**Headless Linux AI Webcam Studio for OBS Studio**  
*Gimbal-smooth auto-framing · Flat animated gesture reactions and emotion emojis · Fluid masks · Background removal*

[![Live Site](https://img.shields.io/badge/site-Interactive%20Demo-0ea5e9?style=flat-square)](https://worxbend.github.io/obs-smartcam/)
[![Release](https://img.shields.io/github/v/release/worxbend/obs-smartcam?style=flat-square&color=38bdf8)](https://github.com/worxbend/obs-smartcam/releases/latest)
[![Build](https://img.shields.io/github/actions/workflow/status/worxbend/obs-smartcam/release.yml?branch=main&style=flat-square&label=CI)](https://github.com/worxbend/obs-smartcam/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-4ade80?style=flat-square)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-6366f1?style=flat-square)](CMakeLists.txt)
[![Vulkan GPU](https://img.shields.io/badge/ncnn-Vulkan%20GPU%20%2B%20CPU-f43f5e?style=flat-square)](https://github.com/Tencent/ncnn)
[![Linux amd64 + arm64](https://img.shields.io/badge/Linux-amd64%20%7C%20arm64%20(glibc%20%E2%89%A5%202.35)-f59e0b?style=flat-square)](https://github.com/worxbend/obs-smartcam/releases/latest)

[Live Microsite](https://worxbend.github.io/obs-smartcam/) · [Quick Start](#-quick-start-run--connect-to-obs-in-60-seconds) · [OBS Options](#-obs-browser-source-options) · [Gesture Reactions](#-hand-gesture-reactions) · [Architecture](#-architecture) · [HTTP API](#-live-http--sse-api) · [CLI Reference](#-cli-reference) · [Build](#-build-from-source)

</div>

---

On Linux, opening a V4L2 webcam from an AI tool normally locks OBS Studio out of the camera. **`obs-smartcam`** turns that into a superpower: it opens your webcam **once**, runs local **Vulkan GPU** inference (with automatic CPU fallback) in a single portable C++20 binary, and serves **independent, zero-plugin OBS Browser Sources** over localhost — working identically in native OBS and **OBS Studio Flatpak** with zero cloud calls, zero WebSocket passwords, and zero Python/runtime bloat.

## ✨ Features

| Module | OBS Route | What It Does | Optional Toggle |
|---|---|---|---|
| **Gimbal Auto-Framing** | `/camera`, `/video` | **SCRFD_10G_KPS** 5-point landmark face tracking + 1-Euro filter + 2nd-order critically-damped gimbal spring + async TurboJPEG MJPEG streaming. Zero mouth-movement zoom pump, circle/rounded/fluid shapes, mirror mode, debug minimap. | `--camera` / `--no-camera`<br>`--auto-frame` / `--no-auto-frame` |
| **Gesture Reactions** | `/reactions` | **MediaPipe Hands** (BlazePalm + 21-point 3D landmarks for up to 2 hands) driving **8 flat animated effects** (hearts, balloons, confetti, fireworks, meteor shower, music, thumbs up and down). | `--reactions` / `--no-reactions` |
| **Background Removal** | `/camera`, `/video`, virtual camera | Shows only you, on green for OBS's **Chroma Key** filter, or in front of a blurred room, a plain color or your own picture. Runs on the Vulkan GPU. If it ever fails, your room stays hidden. | `--remove-background` / `--no-remove-background` (off by default)<br>`--background blur` |
| **Sharper Picture** | `/camera`, `/video`, virtual camera | Captures at 1080p, so zooming in keeps real detail, and sharpens on the GPU. | `--enhance` / `--no-enhance` (off by default) |
| **Watermark** | `/camera`, `/all`, virtual camera | The Linux logo, "linux-camera" and the name of your distribution in the corner of the picture. | `--watermark` (off by default) |
| **Virtual Camera** | V4L2 device | Sends the auto-framed video to a `v4l2loopback` device, so Zoom, Meet, Discord and OBS see it as a normal webcam. Best-effort: if the device is missing or busy, everything else keeps running and it reconnects by itself. | `--virtual-cam` / `--no-virtual-cam` (off by default) |
| **Animated Emotion Overlays** | `/emotion` *(alias `/`)* | **EmotiEffLib** 8-class facial expression classifier with neutral baseline calibration, hysteresis + hold smoothing, and **flat rounded-square faces** that blink, look around and morph between 40+ expressions at random. | `--emotion` / `--no-emotion` |
| **Fluid, Flame & Fireball Masks** | `/mask`, `/camera` | Movement-reactive **Fluid Organic**, **Flame**, and **360° Comet Fireball** masks driven at 30 FPS by real-time face velocity + body motion — sloshing liquid ripples, wind-sheared flames, trailing meteor sparks, and 5 color palettes (`fire`, `blue`, `plasma`, `emerald`, `void`). | Always available |

> Every module is independently toggleable — `--no-emotion` and `--no-reactions` skip loading those neural networks completely.

---

## ⚡ Quick Start: Run & Connect to OBS in 60 Seconds

Every release is a **100% self-contained single Linux binary** (`amd64` & `arm64`) with **zero non-glibc shared libraries**, static **ncnn Vulkan + CPU**, static **libturbojpeg**, built-in pthread OpenMP, and **all AI models embedded directly in demand-paged `.rodata`** (unselected models are never paged into RAM).

### 1. Install

```bash
curl -fsSL https://worxbend.github.io/obs-smartcam/install.sh | sh
```

<details>
<summary><strong>Or download standalone binary / <code>.deb</code> / <code>.tar.gz</code> directly</strong></summary>

```bash
# Standalone single executable (x86_64 — swap amd64 -> arm64 for ARM64)
curl -fLO https://github.com/worxbend/obs-smartcam/releases/latest/download/obs-smartcam-linux-amd64
chmod +x obs-smartcam-linux-amd64
./obs-smartcam-linux-amd64 --version

# Debian / Ubuntu .deb package (check Releases for exact version filename)
# sudo apt install ./obs-smartcam_0.6.0_amd64.deb

# Verify Sigstore SLSA build provenance
gh attestation verify obs-smartcam-linux-amd64 --repo worxbend/obs-smartcam
```

</details>

### 2. Run `obs-smartcam`

> **Important:** Make sure no other app or OBS **Video Capture Device (V4L2)** source currently holds your webcam — `obs-smartcam` opens the camera once and feeds OBS over localhost.

```bash
# List available cameras
obs-smartcam --list-devices

# Start interactively (prompts to pick a camera)
obs-smartcam

# Or launch directly on camera 0 (auto-framing + gesture reactions + emotions)
obs-smartcam --device 0 --quiet
```

<details>
<summary><strong>More launch modes (camera-only, 1:1 square, no-emotion, calibration, background removal)</strong></summary>

```bash
# Auto-framing camera ONLY (skip loading emotion & hand models)
obs-smartcam --device 0 --no-emotion --no-reactions --frame-aspect 1:1

# Auto-framing + gesture reactions (no emotion model)
obs-smartcam --device 0 --no-emotion

# Emotion overlay ONLY with resting-face calibration
obs-smartcam --device 0 --no-camera --no-reactions --calibrate --emotions Happiness,Surprise,Anger

# Only you on a green background (add a Chroma Key filter to the camera source in OBS)
obs-smartcam --device 0 --remove-background

# Keep the room, but blurred, and a sharper picture
obs-smartcam --device 0 --background blur --enhance
```

</details>

### 3. Connect to OBS Studio

In **OBS Studio** (works identically in native OBS and **OBS Flatpak**), add **Sources → `+` → Browser** for each layer you want, stacked in this order (top to bottom):

1. **Gesture Reactions** *(top overlay, transparent)*
   - **URL:** `http://127.0.0.1:8787/reactions?framed=1&mirror=1`
   - **Width / Height:** `1280` × `720` *(match your canvas)*
2. **Emotion Emoji** *(middle overlay, transparent — floats beside your tracked face)*
   - **URL:** `http://127.0.0.1:8787/emotion?track=1&framed=1&mirror=1`
   - **Width / Height:** `1280` × `720` *(or `400` × `400` without `track=1` for a fixed corner badge)*
3. **Auto-Framed Webcam** *(bottom camera layer)*
   - **URL:** `http://127.0.0.1:8787/camera?mirror=1`
   - **Width / Height:** `1280` × `720` *(or `600` × `600` with `?shape=circle` or `?shape=fluid`)*
   - With `--remove-background`: right-click the source → **Filters → `+` → Chroma Key**, key color **Green**

> Leave **Custom CSS** empty so OBS preserves full alpha transparency. All pages automatically pause when hidden in OBS and reconnect seamlessly if you restart `obs-smartcam`.

---

## 🎥 OBS Browser Source Options

| Layer | Browser Source URL | Recommended Size | Useful Query Options |
|---|---|---|---|
| **Auto-Framed Webcam** | `http://127.0.0.1:8787/camera?mirror=1` | `1280×720` or `600×600` | `?shape=circle` · `?shape=rounded&radius=28` · `?shape=fluid` · `?shape=flame` · `?shape=fireball` · `?palette=fire\|blue\|plasma\|emerald\|void` · `?border=0\|1` · `?debug=1` |
| **Gesture Reactions VFX** | `http://127.0.0.1:8787/reactions?framed=1&mirror=1` | `1280×720` *(match canvas)* | `?framed=1` *(thumbs appear at your hand in the auto-framed `/camera`)* · `?debug=1` *(shows hands, detected poses, hold bar; keys `1`–`8` preview all 8 VFX)* |
| **Emotion Emoji Overlay** | `http://127.0.0.1:8787/emotion?track=1&framed=1&mirror=1` | `1280×720` *(over `/camera`)* or `400×400` *(fixed badge)* | `?label=1` · `?style=unicode` · `?debug=1` *(keys `1`–`8` preview, `0` hide, `c` calibrate)* |
| **Fluid, Flame & Fireball Mask** | `http://127.0.0.1:8787/mask?style=fireball&mode=ring&mirror=1` | `600×600` | `?style=fluid\|flame\|fireball` · `?mode=mask\|ring\|fire` · `?palette=fire\|blue\|plasma\|emerald\|void` · `?motion=0\|1` · `?reactive=1` · `?intensity=1.0` · `?preview=1` |
| **Everything together** | `http://127.0.0.1:8787/all` | any | Camera, emotion and reactions stacked, for checking in a normal browser tab |

**Interactive Controls (OBS Right-Click → *Interact*):**
- On `/camera`: **`r`** recenter framing · **`m`** toggle mirror · **`s`** cycle shapes (`rect → circle → rounded → fluid → flame → fireball`) · **`p`** cycle color palette
- On `/mask`: **`1`** fluid · **`2`** flame · **`3`** fireball · **`v`** cycle mode (`mask / ring / fire`) · **`p`** cycle palette · **`m`** toggle mirror *(move mouse in `?preview=1` or `?debug=1` to test movement reactivity)*
- On `/reactions?debug=1`: **`1`–`8`** preview all 8 animations live
- On `/emotion?debug=1`: **`1`–`8`** preview all 8 faces (each stays 5 s) · **`0`** hide · **`c`** calibrate resting neutral baseline

> **Tip:** For raw MJPEG or single-frame capture, use `/video` or `/snapshot.jpg`. For file-based OBS Image Sources, pass `--out-svg /tmp/emotion.svg`. You can also build custom OBS URLs visually on the **[Interactive Microsite](https://worxbend.github.io/obs-smartcam/#obs-setup)**.

> **Using many sources?** Browsers allow only 6 open connections per address, shared by all browser sources, and `/camera` alone needs 2. If an extra source stays blank, use `http://localhost:8787/...` instead of `127.0.0.1` for some of them.

---

## 🙌 Hand Gesture Reactions

Hold any gesture clearly in frame for **~0.75 s** (configurable via `--reaction-hold-ms`) to fire full-screen transparent animations — with automatic 1-hand→2-hand promotion, flicker tolerance, and 4 s cooldown + release debounce to prevent accidental triggers:

| Gesture | Hands | Reaction | Animation Effect |
|---|---|---|---|
| 👍 **Thumbs Up** | 1 hand | `thumbs_up` | Small flat thumbs-up emoji that pops in and nods |
| 👎 **Thumbs Down** | 1 hand | `thumbs_down` | Small flat thumbs-down emoji that pops in and nods |
| ✌️ **Peace / Victory** | 1 hand | `balloons` | Two-tone balloons rising at three depths |
| ✌️✌️ **Double Peace** | 2 hands | `confetti` | Cannons from both corners: tumbling paper, curling ribbons and stars |
| 👍👍 **Double Thumbs Up** | 2 hands | `fireworks` | Comets bursting into peonies, double rings and golden willows |
| 👎👎 **Double Thumbs Down** | 2 hands | `rain` | Meteor shower across a starry sky |
| 🫶 **Two-Hand Heart** | 2 hands | `hearts` | Folded two-tone hearts rising at three depths, with sparkles |
| 🤘🤘 **Double Rock-On** | 2 hands | `lasers` | Small music notes, guitars, microphones and sound waves floating up the sides, leaving the middle clear |

---

## 🏗 Architecture

```mermaid
flowchart LR
    CAM["V4L2 Camera (/dev/video*)"] --> CAP["capture/\nV4L2Camera"]
    CAP --> FACE["vision/\nFaceDetector (SCRFD / RetinaFace)"]
    CAP --> HAND["vision/\nHandDetector (BlazePalm + 21-pt)"]
    FACE --> AF["features/\nAutoFramer\n(1-Euro + Gimbal Spring)"]
    FACE --> EMO["vision/ + features/\nEmotionClassifier + Trigger"]
    HAND --> REACT["features/\nReactionTrigger (8 Gestures)"]
    AF --> WORKER["capture/\nAsyncVideoWorker\n(Bilinear Crop + TurboJPEG)"]
    WORKER <-- "optional" --> FX["vision/\nBackgroundRemover, then FrameSharpener"]
    WORKER --> VCAM["Virtual camera (optional)\nwith src/overlay/ drawing"]
    WORKER --> SRV["server/\nObsServer (:8787)"]
    AF --> SRV
    EMO --> SRV
    REACT --> SRV
    SRV --> P1["/camera & /video\n(MJPEG + Framing SSE)"]
    SRV --> P2["/reactions\n(60 FPS Canvas VFX SSE)"]
    SRV --> P3["/emotion & /\n(Animated Emotion SSE)"]
    SRV --> P4["/mask\n(Fluid Mask)"]
```

- `src/capture/` — single V4L2 camera owner (`v4l2_camera`), reusable TurboJPEG compressor (`jpeg_encoder`), and single-slot latest-frame `AsyncVideoWorker` thread so encoding never stalls capture. `AnalysisWorker` (`src/vision/`) likewise runs emotion and hand inference off the capture thread.
- `src/vision/` — unified `FaceDetector` (`scrfd_10g_kps`, `scrfd_2.5g_kps`, `RetinaFace_mobile320`), `HandDetector` (MediaPipe BlazePalm + upright pure-C++ bilinear affine warp + 21-point landmarks), and optional `EmotionClassifier`, `BackgroundRemover` (PP-HumanSeg or Robust Video Matting) and `FrameSharpener`.
- `src/features/` — pure-C++ zero-dependency feature logic (`AutoFramer`, `EmotionTrigger` / `NeutralCalibrator`, `ReactionTrigger`) compiled into `obs_smartcam_core` for fast millisecond unit testing.
- `src/overlay/` — native drawing of the reactions and emotion faces for the virtual camera, with the same shapes as the browser pages.
- `src/server/` — `ObsServer` with isolated SSE channels, threaded MJPEG broadcaster (0% encoding overhead when idle), REST control API, and the overlay pages in `src/server/web/*.html` with the scripts they share, built into the binary.

---

## 🔌 Live HTTP & SSE API

Integrate with **Stream Deck**, OBS scripts, or shell hotkeys:

| Method & Endpoint | Description |
|---|---|
| `GET /api/status` *(or `/health`)* | JSON health check + active feature flags (`emotion`, `camera`, `auto_frame`, `reactions`) |
| `GET /video` *(aliases `/stream`, `/camera.mjpg`)* | Cropped, auto-framed `multipart/x-mixed-replace` MJPEG stream |
| `GET /snapshot.jpg` | Single live cropped, auto-framed JPEG frame |
| `GET /api/framing/state` & `GET /api/framing/events` | Current framing JSON snapshot / live SSE stream (crop box, zoom, tracking state) |
| `POST /api/framing/reset` | Smoothly unlock deadzone and recenter auto-framing |
| `GET /api/reactions/state` & `GET /api/reactions/events` | Current hand/reaction JSON snapshot / live SSE stream |
| `POST /api/reactions/trigger?name=<id>` | Manually trigger any reaction (`thumbs_up`, `thumbs_down`, `balloons`, `confetti`, `fireworks`, `rain`, `hearts`, `lasers`) |
| `GET /api/emotion/state` & `GET /api/emotion/events` | Current emotion JSON snapshot / live SSE stream *(legacy aliases: `/api/state`, `/events`)* |
| `POST /api/calibrate` & `POST /api/calibrate/reset` | Live neutral-face calibration (fixes high-mounted webcam resting-Anger bias) |
| `GET /emoji/<Emotion>.svg` | Flat SVG face that blinks, for any of the 8 emotions |
| `GET /watermark.svg` | The `--watermark` picture; empty without that option |
| `GET /emoji/art.json` | Outlines and expressions used by the overlay pages |

---

## ⚙ CLI Reference

<details>
<summary><strong>Click to expand all CLI flags and defaults</strong></summary>

### Feature Modules
| Flag | Default | Description |
|---|---|---|
| `--camera` / `--no-camera` | on | Enable/disable `/camera`, `/video`, and `/snapshot.jpg` streaming |
| `--auto-frame` / `--no-auto-frame` | on | Enable/disable dynamic face-tracking crop/zoom on `/camera` |
| `--reactions` / `--no-reactions` | on | Enable/disable MediaPipe hand gesture `/reactions` (`--no-reactions` skips loading hand models) |
| `--emotion` / `--no-emotion` | on | Enable/disable emotion model & `/emotion` overlay (`--no-emotion` skips loading emotion model) |

### Virtual Camera
| Flag | Default | Description |
|---|---|---|
| `--virtual-cam` / `--no-virtual-cam` | off | Also send the auto-framed video to a `v4l2loopback` virtual camera. The web feed stays on; add `--no-camera` to turn it off |
| `--virtual-cam-reactions` | off | Draw gesture reactions into the virtual camera video (implies `--virtual-cam`) |
| `--virtual-cam-emotion` | off | Draw the emotion emoji into the virtual camera video (implies `--virtual-cam`) |
| `--virtual-cam-name <name>` | `Worxbend Camera (<your camera>)` | Name shown in other apps, up to 31 bytes (implies `--virtual-cam`) |
| `--virtual-cam-device </dev/...>` | auto | Use this existing device as is, with its own name (implies `--virtual-cam`) |

### Camera & Face Detection
| Flag | Default | Description |
|---|---|---|
| `-l, --list-devices` | — | List available V4L2 video capture devices and exit |
| `-d, --device <idx\|/dev/...>` | interactive | Camera index (`0`) or device path (`/dev/video0`) |
| `--width` / `--height` / `--fps` | `1280` / `720` / `30` | V4L2 capture resolution and frame rate |
| `--face-model <name>` | `scrfd_10g_kps` | `scrfd_10g_kps` (best accuracy & 5-pt landmarks), `scrfd_2.5g_kps` (fast), or `retinaface_320` |
| `--face-size <px>` | `480` | SCRFD input long-edge size, `256`..`960` in steps of 32 (`640` for distant faces) |
| `--face-conf <0..1>` | `0.45` | Face detector confidence threshold |
| `--image <file.jpg>` | — | Print the detections in one JPEG image and exit. There is no video, so options that change the picture have no effect |
| `--replay <file.mjpeg>` | — | For developers: play an MJPEG file in a loop at `--fps` instead of a camera. Its picture size is used as is |

### Auto-Framing & Camera Stream (`/camera`, `/video`)
| Flag | Default | Description |
|---|---|---|
| `--frame-aspect <w:h>` | `auto` | Target crop aspect ratio (`auto`, `16:9`, `4:3`, `1:1`, `9:16`, or float) |
| `--enhance` / `--no-enhance` | off | Sharper picture: capture at 1080p so zooming in keeps real detail, output up to 720p, and sharpen on the Vulkan GPU (CPU if there is none). `--width`/`--height` and `--frame-size` override the sizes |
| `--sharpness <0..1>` | `0.5` | Sharpening strength (implies `--enhance`) |
| `--remove-background` / `--no-remove-background` | off | Show only you, on a green background, in the web feed and the virtual camera. In OBS, add a **Chroma Key** filter to make it transparent |
| `--background <what>` | `green` | What to show behind you: `green`, `blur`, a color like `#1e1e2e`, or a JPEG file (implies `--remove-background`) |
| `--watermark` | off | Show the Linux logo, "linux-camera" and your distribution's name over `/camera` (always readable, also with `?mirror=1`) and in the virtual camera. `/video` and `/snapshot.jpg` stay clean |
| `--frame-size <WxH>` | `auto` | Output stream resolution (e.g. `1280x720`, `720x720`) |
| `--frame-fill <0.12..0.85>` | `0.34` | Desired face height fraction in framed output |
| `--frame-headroom <0.18..0.65>` | `0.42` | Vertical face anchor from top of crop |
| `--frame-min-zoom` / `--frame-max-zoom` | `1.0` / `2.4` | Digital zoom bounds relative to full fitted crop |
| `--frame-smooth <sec>` | `0.45` | Critically-damped gimbal spring pan time constant, `0.05`..`3` (`2.2×` for zoom) |
| `--frame-deadzone <0..0.35>` | `0.045` | Soft anti-jitter deadzone radius |
| `--frame-lost-ms <ms>` | `2000` | Hold last crop after face disappears before smoothly zooming out |
| `--jpeg-quality <30..98>` | `85` | MJPEG stream compression quality |

**Cleaner edges for `--remove-background`:** the built-in PP-HumanSeg model is fast but simple. For steadier edges and hair, install
[Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) once; it is picked up automatically. It is a separate 7.5 MB
download because it is licensed under GPL-3.0, unlike this project:

```bash
# Into ~/.local/share/obs-smartcam/models. In a source checkout: ./scripts/fetch-rvm.sh
curl -fsSL https://raw.githubusercontent.com/worxbend/obs-smartcam/main/scripts/fetch-rvm.sh | bash
```

If background removal fails while running, only the new background is shown, never your room. If the GPU keeps failing, it continues on the CPU.

### Hand Gesture Reactions (`/reactions`)
| Flag | Default | Description |
|---|---|---|
| `--reaction-hold-ms <ms>` | `750` | Steady gesture hold duration before firing (`0`..`600000`; `0` fires as soon as the gesture is seen) |
| `--reaction-cooldown-ms <ms>` | `4000` | Minimum cooldown between triggers (`0`..`600000`; `0` = none, but the gesture must still be released first) |
| `--hand-conf <0..1>` | `0.42` | BlazePalm palm detection threshold |
| `--hand-skip <n>` | `1` | Run hand detection at most every N frames. Emotion and hands run on their own thread, up to ~15 times per second, so values above `2` are needed to lower GPU cost further |

### Emotion Overlay (`/emotion`)
| Flag | Default | Description |
|---|---|---|
| `-m, --model <name>` | `enet_b0_8_best_vgaf` | `enet_b0_8_best_vgaf` (best accuracy) or `mbf_va_mtl` (fastest + Valence/Arousal) |
| `-t, --threshold <0..1>` | `0.65` | Confidence threshold to show emoji, used within `0.01`..`0.99` |
| `--hysteresis <0..1>` | `0.10` | Release hysteresis below threshold to prevent flicker, at most `0.9` × threshold |
| `--hold-ms <ms>` | `1500` | Minimum emoji display duration |
| `--smooth <0..0.95>` | `0.45` | EMA probability smoothing factor |
| `--emotions <csv>` | non-Neutral | Subset (`Anger,Contempt,Disgust,Fear,Happiness,Neutral,Sadness,Surprise,all`) |
| `--include-neutral` | off | Also allow `Neutral` to trigger an emoji |
| `--calibrate` / `--calibrate-ms` | off / `2500` | Record resting neutral face at startup (for `200`..`60000` ms) and subtract baseline logit bias |
| `--neutral-bias <f>` | `2.5` | Neutral logit prior after calibration |
| `--out-svg <path>` | — | Optional atomic SVG file output for OBS Image Source |

### Server & Runtime
| Flag | Default | Description |
|---|---|---|
| `--host` / `-p, --port` | `127.0.0.1` / `8787` | HTTP / SSE / MJPEG server bind address. **`0.0.0.0` lets anyone on your network watch the webcam, with no login**; open it by IP address, machine name or a local name such as `obs.lan` (public domain names are refused) |
| `--models-dir <dir>` | auto-detected | Directory containing `.ncnn.param` / `.ncnn.bin` files |
| `--cpu` / `--threads <n>` | Vulkan GPU / `8` | Force CPU inference (happens by itself if Vulkan is unavailable or keeps failing) |
| `--max-frames <n>` | `0` (unlimited) | Stop after N frames |
| `-q, --quiet` | off | Suppress live terminal status line |

</details>

---

## 📹 Virtual Camera

```bash
# Virtual camera + web feed
obs-smartcam --device 0 --virtual-cam

# ...with gesture reactions and the emotion emoji drawn into the video
obs-smartcam --device 0 --virtual-cam-reactions --virtual-cam-emotion

# Virtual camera only (no /camera, /video or /snapshot.jpg)
obs-smartcam --device 0 --virtual-cam --no-camera
```

The camera shows up in Zoom, Meet, Discord and OBS as **Worxbend Camera (_your camera_)**; change it with `--virtual-cam-name`. The driver allows 31 bytes, so long camera names are shortened.

**One-time setup.** Install the `v4l2loopback` package for your distro (0.13 or newer), then load it at every boot and let the logged-in user create virtual cameras, so that `obs-smartcam` can add its own next to any you already have:

```bash
sudo modprobe v4l2loopback
echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf
echo 'KERNEL=="v4l2loopback", GROUP="video", MODE="0660", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/60-v4l2loopback.rules
sudo udevadm control --reload && sudo udevadm trigger --name-match=v4l2loopback
```

- Without that permission, `obs-smartcam` uses any free loopback device, which keeps its existing name.
- Over SSH or in a service there is no desktop login to grant access to: run `sudo usermod -aG video "$USER"`, then log in again.
- The camera it creates stays until you reboot or unload the module, so apps remember it. After a reboot, `obs-smartcam` creates it again.
- Reactions and emotions in the virtual camera are drawn natively, with the same art and animation as the browser overlays. The web feed is unchanged. In OBS, use either the browser overlays or a virtual camera with these flags, or you will see both.
- If the device is missing, busy or fails mid-stream, `obs-smartcam` prints a warning, keeps running and retries every 1–10 seconds.

---

## 💡 Linux Webcam Tips

If your webcam continuously hunts autofocus when you raise your hand for gestures, lock focus on your face live using `v4l2-ctl`:

```bash
# Inspect current focus & zoom controls
v4l2-ctl -d /dev/video0 --list-ctrls

# Lock autofocus at your current value (example: 555)
v4l2-ctl -d /dev/video0 -c focus_automatic_continuous=0 -c focus_absolute=555

# Optional: reset built-in hardware zoom to 1x for wider auto-framing headroom
v4l2-ctl -d /dev/video0 -c zoom_absolute=100
```

---

## 🛠 Build From Source

> `main` may describe options that are not released yet (see the [latest release](https://github.com/worxbend/obs-smartcam/releases/latest)). The website is published with each stable release. A build without `-DSMARTCAM_VERSION` reports the next version with `-dev`.

```bash
# Ubuntu / Debian build dependencies
sudo apt-get install build-essential cmake ninja-build pkg-config libturbojpeg0-dev

# Configure, build (Release + Vulkan GPU), and run unit & server integration tests
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Package self-contained binary, .tar.gz, .deb, and SHA256SUMS into dist/
./scripts/package.sh
```

### Check the code

```bash
# Look for bugs (.clang-tidy); a configured build directory is enough
cmake -S . -B build -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
git ls-files 'src/*.cpp' | xargs -P "$(nproc)" -n 1 clang-tidy -p build --quiet

# Check the format of the C++ lines changed since origin/main
./scripts/check_format.sh

# Feed random input to the HTTP parser (or mjpeg_replay_fuzz) for a minute; needs Clang
cmake -S . -B build-fuzz -G Ninja -DSMARTCAM_FUZZERS=ON -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
cmake --build build-fuzz && mkdir -p build-fuzz/new
build-fuzz/tests/fuzz/http_protocol_fuzz -max_total_time=60 build-fuzz/new tests/fuzz/corpus/http

# See which lines the tests run; needs gcovr
cmake -S . -B build-coverage -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSMARTCAM_COVERAGE=ON
cmake --build build-coverage && ctest --test-dir build-coverage
gcovr --root . --filter src/ build-coverage
```

### Measure performance

`scripts/bench.py` measures the CPU and GPU cost of each feature, alone and combined, without a camera. See **[docs/PERFORMANCE.md](docs/PERFORMANCE.md)** for results, how to run it, and what to turn off first on a slow computer.

---

## 🙏 Credits & License

- **Face detection:** [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) (`scrfd_10g_kps`, `scrfd_2.5g_kps`) via [nihui/ncnn-android-scrfd](https://github.com/nihui/ncnn-android-scrfd), with [RetinaFace](https://github.com/biubug6/Pytorch_Retinaface) fallback
- **Hand gesture tracking:** [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (`palm_full`, `hand_full`) via [FeiGeChuanShu/ncnn-Android-mediapipe_hand](https://github.com/FeiGeChuanShu/ncnn-Android-mediapipe_hand)
- **Emotion recognition:** [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib) (`enet_b0_8_best_vgaf`, `mbf_va_mtl`)
- **Background removal:** [PP-HumanSeg](https://github.com/PaddlePaddle/PaddleSeg) and, optionally, [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting)
- **Inference engine:** [Tencent/ncnn](https://github.com/Tencent/ncnn) (Vulkan GPU + x86 SIMD)
- **Graphics & VFX:** Original flat vector art, drawn on an HTML5 canvas in the browser and natively for the virtual camera

The source code is released under the **[MIT License](LICENSE)**. The pretrained models have their own terms: the default SCRFD face models are for **non-commercial research only**. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
