# yolo_train

Person-detection training with [Ultralytics YOLO](https://docs.ultralytics.com/).
This is one part of the `UnrealGen` pipeline and lives in the `yolo_train/`
subfolder of the repo. Trained and verified on an NVIDIA A10G (23 GB, CUDA 13).

All commands below assume you're inside this `yolo_train/` folder.

## Status

Trained `yolo11m` at `imgsz=1280`, single class (`person`), 100 epochs.

Final validation (best checkpoint):

| metric | value |
|---|---|
| mAP50 | 0.881 |
| mAP50-95 | 0.576 |
| precision | 0.851 |
| recall | 0.830 |

Best weights: `runs/person_1280-2/weights/best.pt`

## Environment

A `.venv/` is already set up here. Use it by prefixing commands with
`.venv/bin/python` (recommended), or activate it:

```bash
source .venv/bin/activate
```

> Note: the `.venv/` was created in-place. `.venv/bin/python` works regardless of
> location, but if `source .venv/bin/activate` misbehaves after a move, just
> recreate it (below) — it's git-ignored.

Sanity-check the install and GPU:

```bash
.venv/bin/python scripts/check_env.py
```

Recreate from scratch:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Project layout

```
configs/data.yaml      # generic dataset config template
dataset/               # training data (git-ignored)
  dataset.yaml         # active dataset config (tracked): single class 'person'
  images/{train,val}/  labels/{train,val}/
real_videos/           # real test videos (git-ignored)
scripts/train.py       # training entrypoint
scripts/val.py         # evaluate a trained model
scripts/predict.py     # run inference
scripts/compare_videos.py  # baseline-vs-ours side-by-side on video frames
scripts/check_env.py
runs/                  # training/inference outputs (git-ignored)
weights/               # base weights (git-ignored)
```

The dataset uses the standard YOLO layout — one `.txt` label per image, each line
`<class_id> <cx> <cy> <w> <h>` normalized to `[0, 1]`.

## Training

The trained run was produced with:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python scripts/train.py \
  --model yolo11m.pt \
  --data dataset/dataset.yaml \
  --epochs 100 \
  --imgsz 1280 \
  --batch 8 \
  --device 0 \
  --name person_1280
```

Notes:
- `--batch 8` fits in ~15 GB at 1280px with headroom. Auto-batch (`--batch -1`)
  tends to underestimate here due to memory fragmentation, hence the explicit value.
- Outputs land in `runs/<name>/`; best checkpoint at `runs/<name>/weights/best.pt`.
- Resume an interrupted run with `--resume`.

Model size guide (A10G): `yolo11n`/`yolo11s` are fast; `yolo11m` is a good
accuracy/speed balance; `yolo11l`/`yolo11x` are most accurate but need smaller batches.

## Evaluate

```bash
.venv/bin/python scripts/val.py --weights runs/person_1280-2/weights/best.pt --split val
```

## Inference

```bash
.venv/bin/python scripts/predict.py \
  --weights runs/person_1280-2/weights/best.pt \
  --source path/to/images_or_video \
  --save
```

## Baseline vs. trained comparison

Sample random frames from each video in `real_videos/`, run both the stock COCO
baseline (person class only) and our trained model, and write side-by-side images
(**left = baseline, right = ours**), each panel labeled in the top-left corner:

```bash
.venv/bin/python scripts/compare_videos.py --frames 10
```

Useful flags:
- `--seed N` — choose a different random set of frames (default `0`)
- `--conf` — baseline confidence threshold (default `0.25`)
- `--conf-ours` — separate threshold for our model (defaults to `--conf`)
- `--out DIR` — output folder (default `runs/compare`); use a fresh folder per
  seed to keep sets separate

Outputs: `runs/compare/<video>_frame<NNNNNN>.jpg`.
