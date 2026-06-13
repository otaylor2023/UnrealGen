# UnrealGen

A synthetic data-generation pipeline for training object detectors from
[Unreal Engine](https://www.unrealengine.com/). UnrealGen drives a running
Unreal level to spawn and pose characters, randomize the scene, and capture
labeled frames (RGB + per-actor segmentation + depth). It then turns those
frames into a [YOLO](https://docs.ultralytics.com/) detection dataset and trains
a `person` detector on it.

The end goal: generate large amounts of automatically-labeled "people in a
scene" imagery (with full control over camera, lighting, weather, poses, and
crowd density) so a detector can be trained without any hand-labeling.

## Sample generated data

Frames captured straight out of Unreal via the pipeline. The same scene is
domain-randomized across time of day, weather, camera pose, and crowd layout so
the detector sees wide variety — note how the people range from large foreground
figures to tiny distant specks:

| | |
|---|---|
| ![Daytime field with scattered distant figures under trees](UE_Python/assets/datagen_1.png) | ![Near-night scene, very low light, faint figures beside a tree](UE_Python/assets/datagen_3.png) |
| ![Overcast dusk, several people running across an open field](UE_Python/assets/datagen_5.png) | ![High-angle view of a crowd spread across a grassy clearing](UE_Python/assets/datagen_6.png) |

## Pipeline at a glance

```
            ┌──────────────────────── your local machine ────────────────────────┐
            │                                                                     │
  Unreal Editor (PIE)                  UE_Python                                  │
  + UE_Bridge plugin   ◄──TCP/NDJSON──►  ue_bridge_client.py                      │
  (TCP server :8765)                     - randomize scene (camera/sun/agents)    │
            │                            - capture rgb + seg + depth              │
            │                            - extract 2D bboxes from seg mask        │
            │                                      │                              │
            │                                      ▼                              │
            │                            renders/run_XXXX/                        │
            │                              frame_XXXX/{rgb,seg,depth}.png         │
            │                              frame_XXXX/bboxes.json                 │
            │                              scene_manifest.json                    │
            │                                      │                              │
            │                            export_yolo_dataset.py                   │
            │                                      │                              │
            └──────────────────────────────────────┼──────────────────────────────┘
                                                    │  (copy dataset to GPU box)
                                                    ▼
                            ┌──────────────── AWS GPU box ────────────────┐
                            │  yolo_train                                  │
                            │   - train.py / val.py / predict.py           │
                            │   - Ultralytics YOLO (A10G)                  │
                            └──────────────────────────────────────────────┘
```

### Why three pieces (and why two of them run in different places)

The pipeline is split across two machines on purpose:

- **`UE_Bridge` + `UE_Python` run locally**, on the same machine as the Unreal
  Editor. The Python client talks to Unreal over a local TCP socket, so it has
  to live next to the engine. This is the data-*generation* half.
- **`yolo_train` runs on AWS**, on a box with a real GPU (an NVIDIA A10G). Model
  training needs the compute, so the exported dataset is copied up to the GPU
  box and trained there. This is the *training* half.

The two halves are decoupled by a simple on-disk contract: `UE_Python` writes a
`renders/` tree of images + `bboxes.json`, and `export_yolo_dataset.py` turns
that into a standard YOLO dataset folder that `yolo_train` consumes. You can run
them on the same machine too — the split is about compute, not a hard
dependency.

## Components

| Folder | Runs on | What it does |
|---|---|---|
| [`UE_Bridge/`](UE_Bridge/) | local (inside Unreal) | C++ Unreal plugin. Opens a TCP/NDJSON server inside the editor exposing scene-control + capture commands. |
| [`UE_Python/`](UE_Python/) | local | Python client + scene orchestration. Drives `UE_Bridge`, captures frames, extracts bounding boxes, and exports YOLO datasets. |
| [`yolo_train/`](yolo_train/) | AWS GPU box | Ultralytics YOLO training, evaluation, and inference on the exported dataset. |

See each folder's `README.md` for setup and usage details.

## End-to-end workflow

1. **Generate data (local).** Open the Unreal project with the `UE_Bridge`
   plugin enabled and Play-In-Editor. Run a capture from `UE_Python` (e.g.
   `record_randomized_batches`) to produce `renders/run_XXXX/`.
2. **Export a dataset (local).** Run `UE_Python/export_yolo_dataset.py` to
   convert the runs into a YOLO dataset (`images/`, `labels/`, `dataset.yaml`)
   with a scene-aware train/val split.
3. **Train (AWS).** Copy the dataset to the GPU box and run
   `yolo_train/scripts/train.py`.
4. **Evaluate / infer (AWS).** Use `val.py`, `predict.py`, and
   `compare_videos.py` to measure accuracy and compare against the stock COCO
   baseline.

## Repo layout

```
UnrealGen/
  UE_Bridge/      Unreal C++ plugin (TCP bridge + capture)  [local]
  UE_Python/      Python client, scene orchestration, dataset export  [local]
  yolo_train/     YOLO training / eval / inference  [AWS GPU]
```
