**English** | [日本語](README.ja.md)

# AI Video Enhance

Makes a sharper copy of a video with AI: upscaling and denoising for anime and live action, plus frame interpolation. The original file is never changed until you choose to replace it.

## How to use

1. Open "AI Video Enhance" from the icon panel and choose how to enhance under "Current settings" on the left (upscale model, max output height, frame interpolation, output quality, engine). Changes are saved right away. Combinations you use often can be loaded from "Preset" (see "Current settings and presets" below).
2. Right-click one or more videos and choose "Send to AI Video Enhance". They are added to the queue as "Not started" with the current settings without asking, and a notification shows how many were added (videos already in the queue as not started, waiting, running or paused are skipped). Sending alone does not start processing.
3. The right side of the page is the queue. Each row shows the settings it will be made with (e.g. "Real-ESRGAN animevideov3 · 1080p · no interpolation"), progress and estimated time left. Click rows to check them (Shift for a range), then use the buttons at the top to start / pause / resume / redo with current settings / remove.
4. "Start" turns the selected items that have not started into "Waiting" and puts them at the end of the waiting line. They are processed one at a time in the background, in that order. You can press it while another item is running (they follow it). For paused items it is the same as resume; failed items are redone from the segments that were kept. "10-second preview" works for items that have not started, too.
5. "10-second preview" makes a short sample from the middle of the video (with that row's settings) so you can check the effect before processing the whole video.
6. When a video is done, "Compare" plays the original and the enhanced version side by side, in sync. (If the original is a format this screen cannot play, such as WMV or AVI, it is converted once for viewing, at the same size and frame rate. The converted file stays in the cache and is removed with the result when you discard, replace or save it as a copy.) Then choose:
   - **Replace** — the enhanced file takes the original's place. The original goes to the WhiteCanvas trash; tags, rating and notes stay on the item.
   - **Save as copy** — the enhanced file is placed next to the original under a new name (tags, rating and notes are copied).
   - **Discard** — the result is deleted.

Pausing keeps the finished segments, so resuming continues where it left off (also after restarting the app).

"Redo with current settings" replaces the selected rows' settings with the current settings and puts them back to waiting (stopping them first if running; items that have not started only get the new settings and stay not started). Segments and results made with the previous settings stay in the cache and are reused if you switch back and redo again (file names carry a mark of the settings, so each set of settings is kept separately).

## How long does it take?

Processing time depends heavily on your GPU, the video length, the source resolution and the preset. Measured on an NVIDIA GeForce RTX 4070 SUPER, 30 fps videos, output height 1080p (for TensorRT see "Faster on NVIDIA GPUs" below):

| Source | Preset | Per minute of video (DirectML) | Per minute of video (TensorRT) |
|---|---|---|---|
| 640x360 | Anime | about 4–5 min | about 4 min |
| 640x360 | Live action (2x interpolation to 60 fps) | about 7–8 min | about 6 min |
| 1080x608 | Live action (2x interpolation to 60 fps) | about 20–24 min | about 14 min |

Higher source resolutions and frame interpolation take longer, and slower GPUs can take several times as long. Use "10-second preview" first to see how long it takes on your PC.

## Current settings and presets

The "Current settings" fields on the left:

- **Upscale model** — models that are not downloaded yet can be chosen too (marked "not downloaded"; fetched on first use)
- **Blend with** — choose a model with the same scale to blend the two outputs by ratio (slider)
- **Max output resolution (short side)** — 720 / 1080 / 1440 / 2160. It applies to the height of landscape videos and the width of portrait ones (720 gives 1280x720 landscape or 720x1280 portrait). The other side follows the source’s display aspect ratio (videos with non-square pixels, such as DVD sources stored at 720x480 and shown at 16:9, are corrected to their display ratio before upscaling; videos with rotation metadata, such as portrait phone clips, are made upright). Videos whose short side is already at least this size are shrunk to half of it first, then enhanced back up to it (for high-resolution but rough sources; about a quarter of the time of running the model at full size). The list shows each source’s resolution, frame rate, codecs, length and bit rate
- **Frame interpolation** — off / ×2 / ×3 / ×4 and max fps (if the factor would exceed max fps, a lower factor is used)
- **Output quality (CQ)** — choose Best (19) / High (23, default) / Standard (26) / Small (28), or type a number from 1 to 51. Lower numbers look better. The result is an H.264 MP4; higher quality makes larger files. At 1080p, High is about 60% of the size of Best, Standard about 45% and Small about 35% (interpolation makes each about 1.7 times larger). High looks almost the same as Best. Items queued by an earlier version are still made at Best
- **Engine** — Auto / DirectML / TensorRT (the same setting as "Engine" under Settings → Extensions; takes effect after restarting the app). Below it, the page shows whether the chosen engine can be used on this PC (for Auto, which one it will actually use and why) and a download button when something is needed

Built-in presets:

| Preset | Upscaling | Max height | Frame interpolation | Quality |
|---|---|---|---|---|
| Anime | realesr-animevideov3 | 1080p | Off | 23 |
| Live action | realesr-general-x4v3 | 1080p | 2x, up to 60 fps | 23 |

Choosing a preset copies it into the current settings. "Save current settings…" saves them as your own preset under a name, and your presets can be removed with "Delete" (the built-in Anime and Live action presets cannot). Queue items keep a copy of the settings they were queued with, so deleting a preset does not affect them.

Items queued by an earlier version (which only remembered a preset name) are converted to a copy of that preset's settings when the queue is read. If the preset no longer exists, items that have not started are removed from the queue, and started ones are kept as failed (use "Redo with current settings" to give them settings).

## Where files are kept

- **Models and ONNX Runtime**: `<profile>/ext-data/video-enhance/` (`models/` and `runtime/`). They are downloaded on first use (ONNX Runtime + DirectML about 40 MB; each model is a few MB to a few tens of MB). The "Models" tab shows what is installed and lets you download or delete models.
- **Unfinished segments, results and previews**: the WhiteCanvas cache (the extension's own cache area). Everything made for a video, with any settings, is deleted when you replace, save a copy, discard or remove it. The left side of the page shows how much space is used.

Processing runs on the GPU through DirectML. If no usable GPU is found it falls back to the CPU, which is much slower.

## Faster on NVIDIA GPUs (TensorRT)

**Available on NVIDIA GPUs (GeForce RTX 20 series and newer, for example). It makes videos about 1.2–1.5× faster than DirectML** (the gap grows with higher source resolution; the picture quality is the same — see "How long does it take?" above).

- Setting "Engine": **Auto** (default; TensorRT when an NVIDIA GPU is present and the TensorRT package is installed, DirectML otherwise) / DirectML / TensorRT
- The TensorRT package (ONNX Runtime GPU build, the CUDA runtime parts it needs, cuDNN and TensorRT; **about 1.3 GB to download, about 2.0 GB on disk**) is downloaded only when processing (including a preview) starts after you chose TensorRT in the setting, or when you press "Install the fast engine for NVIDIA" under "Engine" on the left of the page (changing the setting alone does not download it). "Auto" never downloads it. It is stored in `<profile>/ext-data/video-enhance/runtime-trt/`
- It is downloaded directly from NVIDIA's and Microsoft's official servers to your PC. **It is not included in the extension** (the NVIDIA components are under their own licenses; see "Licenses"). Download sources: [ONNX Runtime 1.24.4 GPU build](https://github.com/microsoft/onnxruntime/releases/tag/v1.24.4), [CUDA (cudart, cuBLAS, cuFFT)](https://developer.download.nvidia.com/compute/cuda/redist/), [cuDNN](https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/), [TensorRT](https://developer.nvidia.com/tensorrt)
- Restart the app for an engine change to take effect (ONNX Runtime cannot be swapped inside one process)
- **The first time a model is used at a given size, TensorRT builds an engine tuned for your GPU (tens of seconds to a few minutes each)**. The page shows "first-time setup (a few minutes)" meanwhile. Built engines are kept in `trt-cache/`, so later runs start right away
- If TensorRT fails, processing does not switch to the CPU: the queue stops with "Restart the app to continue with DirectML from where it stopped" (finished segments are kept). After a restart "Auto" uses DirectML (if the setting is TensorRT, change it to Auto or DirectML). A crash of the app while preparing TensorRT has the same effect. Reinstalling tries TensorRT again

## Adding models

On the "Models" tab, choose "Browse…" and select a model descriptor (`.json`) together with the `.onnx` file it names. The descriptor looks like this:

```json
{
  "id": "my-model",
  "name": "My model",
  "kind": "frame",
  "io": "sr-nchw",
  "file": "my-model.onnx",
  "scale": 2,
  "frames": 1,
  "fp16": false,
  "tile": 256,
  "license": "MIT"
}
```

| Field | Meaning |
|---|---|
| `id` | Lowercase letters, digits, `-` `_` `.` (up to 64 characters) |
| `name` | Name shown in the app |
| `kind` | `frame` (upscale from one frame), `video` (upscale from a window of frames), `interpolate` (frame interpolation) |
| `io` | Input / output shape the extension knows (below). Any model with a known `io` can be added without changing code |
| `file` | The `.onnx` file name |
| `scale` | Upscale factor 1–4 (`interpolate` is 1) |
| `frames` | `frame`: 1 / `video`: odd number 3–15 / `interpolate`: 2 |
| `fp16` | `true` if the model takes half-precision input |
| `tile` | Tile size in pixels (64–4096; 0 = no tiling). Smaller tiles use less GPU memory |
| `license` | License of the model (shown on the Models tab) |
| `url` / `sha256` / `size` | Optional: where to download the model; `sha256` is required with `url` |

`io` profiles:

| `io` | `kind` | Input | Output |
|---|---|---|---|
| `sr-nchw` | `frame` | `[1, 3, H, W]` RGB 0–1 | `[1, 3, H×scale, W×scale]` |
| `vsr-ntchw` | `video` | `[1, frames, 3, H, W]` | `[1, 3, H×scale, W×scale]` (or all frames; the middle one is used) |
| `rife-v4` | `interpolate` | `[1, 7, H, W]` (frame A RGB, frame B RGB, a plane filled with t) | `[1, 3, H, W]` |

## Licenses

This extension is MIT licensed. The components it downloads on first use are not included in the extension and are under their own licenses:

| Component | License |
|---|---|
| Real-ESRGAN models (realesr-animevideov3, realesr-general-x4v3) | BSD-3-Clause |
| RIFE v4 | MIT |
| ONNX Runtime | MIT |
| DirectML (`DirectML.dll`) | Microsoft DirectML redistributable license (not MIT). Downloaded from NuGet; not bundled |
| ONNX Runtime GPU build (only when TensorRT is chosen) | MIT |
| NVIDIA TensorRT, CUDA (cudart, cuBLAS, cuFFT), cuDNN (only when TensorRT is chosen) | NVIDIA license agreements (not open source): [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html), [CUDA](https://docs.nvidia.com/cuda/eula/index.html), [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html). Downloaded from NVIDIA's servers; not bundled |

See `THIRD-PARTY-NOTICES.txt` for details and download sources.
