# UE_Python

The data-generation half of [UnrealGen](../). A Python client that talks to the
[`UE_Bridge`](../UE_Bridge/) plugin over TCP, drives a running Unreal level to
produce randomized scenes, captures labeled frames, extracts 2D bounding boxes,
and exports a YOLO dataset.

This runs **locally**, on the same machine as the Unreal Editor (it connects to
`UE_Bridge` over a local TCP socket). The dataset it exports is what gets copied
to the AWS GPU box for [`yolo_train`](../yolo_train/).

## Requirements

- Python 3.10+
- Unreal Editor running with the `UE_Bridge` plugin enabled, in Play-In-Editor
  (scene commands need an active play world).
- Python packages:

```bash
pip install numpy pillow scipy
```

All three are optional but strongly recommended:
- `numpy` + `pillow` — fast image decode and bbox extraction
- `scipy` — fast connected-components labeling for segmentation (falls back to a
  slower pure-Python flood fill if missing)

## Files

| File | Purpose |
|---|---|
| `ue_bridge_client.py` | TCP/NDJSON client + scene orchestration (the core). |
| `export_yolo_dataset.py` | Convert `renders/` runs into a YOLO dataset. |
| `draw_bboxes.py` | Debug tool: overlay `bboxes.json` boxes onto `rgb.png`. |

## `ue_bridge_client.py`

`UEBridgeClient` wraps the wire protocol with one Python method per bridge
command (`spawn_character`, `move_character`, `capture_rgb`,
`capture_segmentation`, `capture_depth`, `set_sun_lighting`, `set_camera_pose`,
…). On top of those primitives it builds the scene-recording orchestration:

- **`record_multi_agent_scene(...)`** — spawn N agents of varied types at
  sampled positions inside the camera frustum, optionally domain-randomize
  camera / sun / sky / post-process, send the agents on randomized walks, and
  capture frames. For each frame it saves `rgb.png` + `seg.png` and extracts
  per-character bounding boxes into `bboxes.json`.
- **`record_randomized_batches(...)`** — run many batches into a single run
  directory. Each batch reloads characters and re-jitters the scene, so a run
  contains diverse "scenes." Writes a `scene_manifest.json` after every batch
  (so progress survives a crash / `Ctrl+C`). Can run for a fixed
  `total_frames` or unbounded until interrupted.
- **`rebuild_bboxes_in_run(...)`** — re-extract `bboxes.json` for an existing
  run from its saved `seg.png` files (e.g. after tuning the extraction
  parameters), without re-rendering.

### Domain randomization

Each batch can randomize: number of agents and their types/poses, spawn and goal
positions, camera pose + FOV, sun angle/intensity/temperature, sky fog &
scattering, and post-process (exposure, contrast, saturation, white balance,
vignette). A fixed authored camera + sun "baseline" is captured once up front and
every batch jitters *relative* to it, so the scene doesn't random-walk away over
a long run.

### Bounding boxes from segmentation

`extract_bboxes_from_seg` reads the segmentation PNG, and for each character's
stencil ID finds the largest connected component (with a small dilation
tolerance to bridge aliasing gaps), then records its pixel bbox. Output
`bboxes.json` per frame:

```json
{
  "width": 4032,
  "height": 3024,
  "bboxes": {
    "agent_00": { "stencil_id": 255, "x_min": 2752, "y_min": 2397,
                  "x_max": 2790, "y_max": 2498, "w": 39, "h": 102,
                  "area": 1511, "total_pixels": 1511, "num_components": 1 }
  }
}
```

### Output layout

By default runs are written under `~/ue_renders` (override per client). A run
looks like:

```
renders/run_XXXX/
  scene_manifest.json                 # batches, randomization params, timing
  scene_manifest_batch_NNNN.json      # per-batch agent + randomization record
  frame_XXXX/
    rgb.png            # final-color RGB
    seg.png            # segmentation (stencil buffer)
    seg_color.png      # colorized seg (optional, for viewing)
    bboxes.json        # per-character 2D boxes
    rgb_bboxes.png     # boxes drawn on rgb (optional overlay)
```

A small example run (`renders/run_0124/`) is included for reference.

### Default camera / character IDs

```python
DEFAULT_RGB_CAMERA_ID   = "RGBSceneCapture2D"
DEFAULT_SEG_CAMERA_ID   = "SegSceneCapture2D"
DEFAULT_DEPTH_CAMERA_ID = "DepthSceneCapture2D"
```

Character blueprints (under `/Game/Characters/mw_characters/...`) and their
posture sets are defined in `CHARACTER_TYPES` near the top of the file — edit
these to match the assets in your level.

### Example

```python
from ue_bridge_client import UEBridgeClient, record_randomized_batches

with UEBridgeClient(host="127.0.0.1", port=8765) as c:
    print("bridge:", c.get_bridge_version())
    summary = record_randomized_batches(
        c,
        total_frames=300,      # None = run until Ctrl+C
        frames_per_jitter=3,
        num_agents_range=(3, 6),
    )
    print(summary)
```

(Run this with the Unreal Editor playing and `UE_Bridge` listening.)

## `export_yolo_dataset.py`

Converts one or more `renders/run_*` directories into the standard Ultralytics
YOLO layout (`images/{train,val}/`, `labels/{train,val}/`, `dataset.yaml`).

Key behavior:
- **Single `person` class** by default (identity-agnostic detector).
- **Scene-aware split** — every frame from a capture batch goes entirely to
  train *or* val. Frames within a batch are near-identical, so a per-frame split
  would leak val into train and inflate metrics. Scenes are derived from each
  run's `scene_manifest.json`.
- **Min-box filter** drops sub-threshold noise boxes.
- **Empty frames kept as negatives** by default (reduces false positives); use
  `--drop-empty` to exclude them.
- Optional `--downscale` to shrink the long side on export.

```bash
python3 export_yolo_dataset.py \
  --src ~/ue_renders \
  --out ~/yolo_dataset \
  --val-frac 0.2 \
  --min-box-px 10
```

The resulting `~/yolo_dataset` is what you copy to the GPU box for
[`yolo_train`](../yolo_train/).

## `draw_bboxes.py`

Debug visualizer. For every `frame_*` folder with both `rgb.png` and
`bboxes.json`, writes `rgb_bboxes.png` with each box drawn and labeled
(character id, stencil id, area):

```bash
python3 draw_bboxes.py renders/run_0124 --pad 4 --thickness 2
```
