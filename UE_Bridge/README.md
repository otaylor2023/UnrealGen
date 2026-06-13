# UE_Bridge

A C++ Unreal Engine plugin that exposes a running level to an external Python
process over a TCP socket. It's the bottom layer of the [UnrealGen](../) data-gen
pipeline: [`UE_Python`](../UE_Python/) connects to it to spawn characters,
randomize the scene, and capture labeled frames.

The plugin runs **locally**, inside the Unreal Editor on the same machine as the
Python client.

## How it works

`UUEBridgeEngineSubsystem` is a `UEngineSubsystem` + `FTickableGameObject`. On
startup it opens a non-blocking TCP listen socket and, every tick, accepts
clients and processes incoming requests. The subsystem is created early via the
module's `StartupModule` (and an `OnPostEngineInit` hook), so the server is
listening as soon as the editor is up — no Play-In-Editor required to connect,
though scene commands need an active play world.

### Wire protocol — NDJSON over TCP

- Transport: a raw TCP stream on port **8765** (configurable, see below).
- Framing: **newline-delimited JSON** (NDJSON). One JSON object per line in,
  one JSON object per line out.
- Request shape: `{"id": <int>, "cmd": "<command>", "args": { ... }}`
- Reply shape: `{"id": <int>, "ok": true, ...}` or
  `{"id": <int>, "ok": false, "error": "<reason>"}`

The `id` is echoed back so the client can match replies to requests.

### Segmentation via custom-depth stencils

Per-actor segmentation is done with Unreal's custom-depth stencil buffer. Every
relevant actor's primitives get a `CustomDepthStencilValue`, and a dedicated
segmentation camera renders that buffer. Reserved class IDs:

| Stencil ID | Meaning |
|---|---|
| `1` | sky |
| `2` | ground / landscape / terrain |
| `3`+ | scene actors (assigned upward from 3) |
| `255` down | spawned characters (assigned downward from 255) |

Characters get IDs from the top and scene actors from the bottom so the two
ranges stay visually separated and don't collide. The Python side reads these
IDs back from the seg PNG to cut out per-character bounding boxes. Child actors
(weapons/gear/`ChildActorComponent` spawns) are walked and stamped with their
owner's ID so each character is a single ID in the mask.

## Commands

All commands take an optional `args` object. Coordinates are Unreal world units
(cm); rotations are `[pitch, yaw, roll]` in degrees.

**Connection / meta**
- `ping`, `get_bridge_version`, `echo`

**Characters**
- `spawn_character` — spawn by blueprint/mesh at a location, with yaw + scale
- `move_character` — AI `MoveTo` a world location
- `set_character_location`, `set_character_rotation`, `get_character_location`,
  `get_character_rotation`
- `set_character_movement_state`, `get_character_movement_state` (Stand / Crouch
  / Prone, via the blueprint's movement-state enum)
- `set_character_speed`, `get_character_state`
- `list_characters`, `destroy_character`

**Cameras / capture**
- `list_cameras`, `get_camera_pose`, `set_camera_pose` (location/rotation/FOV)
- `capture_rgb` — final-color LDR PNG
- `capture_segmentation` — stencil-buffer PNG
- `capture_depth` — 16-bit grayscale depth PNG (centimeters)
- `get_positions_in_camera_view`, `get_positions_in_radius` — sample
  ground-projected spawn points
- `debug_segmentation_info`, `get_stencil_map`, `refresh_scene_stencils`

**World / look**
- `set_sun_lighting` (pitch/yaw/intensity/temperature; getter with no args)
- `set_sky` (fog density, sky-light intensity, Rayleigh scattering)
- `set_capture_post_process` (exposure bias, contrast, saturation, white
  balance, vignette)
- `line_trace`, `set_random_seed`, `set_paused`

Captures either return a base64 PNG in `data`, or write to `save_path` and
return `saved_path`.

## Installing into an Unreal project

This folder is the plugin's **`Source/`** module. A full Unreal plugin also
needs a `.uplugin` descriptor and the standard plugin folder layout:

```
<YourProject>/Plugins/UE_Bridge/
  UE_Bridge.uplugin
  Source/
    UE_Bridge/
      UE_Bridge.Build.cs
      Public/   Private/
```

In this repo the contents of `UE_Bridge/` correspond to
`Source/UE_Bridge/` in that layout. To use it:

1. Place the module under `Plugins/UE_Bridge/Source/UE_Bridge/` in your project
   (the original development project is `Mirkwood_Unreal`).
2. Add a `UE_Bridge.uplugin` descriptor with a module entry named `UE_Bridge`
   whose `LoadingPhase` is `Default` (or earlier).
3. Regenerate project files and build from your IDE (or let the editor compile
   it on launch).
4. Enable the plugin in **Edit → Plugins** if it isn't already, and restart.

On launch you'll see a log line like:

```
UE_Bridge v0.7.9: listening on 0.0.0.0:8765 (Python: connect and send NDJSON)
```

### Module dependencies

Declared in `UE_Bridge.Build.cs`: `Core`, `AIModule`, `NavigationSystem`,
`ImageWrapper`, `RenderCore` (public) and `CoreUObject`, `Engine`, `Json`,
`Networking`, `Sockets`, `Slate`, `SlateCore` (private).

## Configuration

The listen port is exposed as a console variable:

```
ue.bridge.Port 8765
```

Change it from the console, then restart the editor (or disable/re-enable the
plugin) to rebind.

## Scene requirements

For capture to work the level needs `SceneCapture2D` actors with render targets
assigned. `UE_Python` defaults to these camera IDs (actor label / name / tag):

- `RGBSceneCapture2D` — RGB (final color LDR)
- `SegSceneCapture2D` — segmentation (renders custom-depth stencils)
- `DepthSceneCapture2D` — depth (`RTF_RGBA16f` recommended for accurate readback)

Lighting/sky commands expect a `DirectionalLight`, `SkyLight`,
`ExponentialHeightFog`, and `SkyAtmosphere` in the level (each optional —
commands no-op if the actor is missing).

## Source files

```
UE_Bridge.Build.cs              module build rules / dependencies
Public/UE_Bridge.h              IModuleInterface (startup/shutdown)
Private/UE_Bridge.cpp           module impl; ensures the subsystem is created
Public/UEBridgeEngineSubsystem.h    subsystem declaration
Private/UEBridgeEngineSubsystem.cpp TCP server, command dispatch, capture, stencils
```
