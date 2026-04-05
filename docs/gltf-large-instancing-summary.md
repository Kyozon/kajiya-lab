# Large glTF Instancing Summary

This document captures the current large-scene glTF instancing work across two codebases:

- Blender 5.1 built-in glTF addon edits made in the local Blender install
- Kajiya repository changes made in this repo

The Blender edits are not part of this repository and are therefore not included in the git commit below. They are summarized here so the full workflow can be reconstructed later.

## Blender Side

Local addon root:

- `C:\Program Files\Blender Foundation\Blender 5.1\5.1\scripts\addons_core\io_scene_gltf2`

Modified files:

- `__init__.py`
- `blender/exp/tree.py`
- `blender/exp/nodes.py`
- `blender/imp/vnode.py`
- `blender/imp/node.py`

### Export changes

- Added a new UI toggle under Scene Graph:
  - `GPU Instances`
  - `Optimize Large Instanced Scenes`
- `GPU Instances` keeps Blender's normal EXT_mesh_gpu_instancing path.
- `Optimize Large Instanced Scenes` enables the custom fast path.
- The custom path aggregates repeated meshes before vnode explosion instead of relying on Blender's late child-node folding pass.
- Aggregation is used for:
  - repeated child mesh instances
  - dupli instances
  - Geometry Nodes mesh instances
- Aggregated batches are emitted directly as glTF nodes with `EXT_mesh_gpu_instancing`.
- The custom export path is gated behind the new toggle so stock Blender behavior remains available for benchmarking.

### Import changes

- Added a matching import-side UI toggle:
  - `Optimize Large Instanced Scenes`
- Added a threshold control:
  - `Compact Instance Threshold`
- With the toggle off, Blender uses default import behavior.
- With the toggle on, large `EXT_mesh_gpu_instancing` batches import as compact carrier objects instead of one Blender object per instance.
- Carrier objects store per-instance data in point attributes:
  - positions in mesh vertices
  - scale in `gltf_instance_scale`
  - rotation in `gltf_instance_rotation`
- This import path is intended for scale and benchmarking, not for a fully editable object-per-instance authoring representation.

## Kajiya Side

Modified repository files:

- `crates/lib/kajiya-asset/Cargo.toml`
- `crates/lib/kajiya-asset/src/mesh.rs`
- `crates/lib/kajiya-asset-pipe/src/lib.rs`
- `crates/lib/kajiya-backend/src/vulkan/ray_tracing.rs`
- `crates/bin/view/src/persisted.rs`
- `crates/bin/view/src/runtime.rs`
- `crates/bin/view/src/gui.rs`

### Asset import changes

- Enabled raw glTF extension access in `kajiya-asset` by adding the `extensions` feature to the `gltf` crate.
- Refactored mesh loading so primitive decoding is shared by:
  - the old flatten-to-one-mesh path
  - a new scene-instancing path
- Added parsing for `EXT_mesh_gpu_instancing` in `kajiya-asset/src/mesh.rs`.
- Added `load_gltf_scene_with_instancing()` returning:
  - one prototype mesh per glTF mesh
  - one transform entry per instance

### Asset pipeline changes

- Added `process_gltf_scene_asset()` in `kajiya-asset-pipe`.
- The scene pipeline now writes:
  - one cached `.mesh` per prototype
  - all referenced hashed `.image` assets needed by those prototypes
- Image writing is shared with the older single-mesh path to avoid missing cache assets.

### Viewer/runtime changes

- Dropped `.gltf` and `.glb` files now load as instanced scenes instead of one flattened baked mesh.
- The view runtime creates one renderer instance per glTF instance while reusing prototype cached meshes.
- The persisted scene model was changed so imported glTF scenes appear as one logical scene element in the GUI instead of one row per instance.
- Batched glTF scene entries keep:
  - one top-level scene transform
  - internal sub-instance transforms
  - runtime instance handles hidden behind that logical entry

### Ray tracing robustness fix

- Large instanced scenes exceeded the fixed TLAS scratch buffer.
- The TLAS rebuild path now grows the persistent scratch buffer on demand instead of panicking with `todo: scratch`.

## Validated issues fixed during integration

- Missing cached texture `.image` files for prototype meshes in the new scene-instancing path.
- TLAS scratch-buffer overflow for large instance counts.
- GUI clutter from one visible scene row per imported instance.

## Operational note

The Blender addon edits are external machine-local modifications. If they need to be versioned later, the safest next step is to mirror them into a dedicated repository or generate a patchset against Blender's stock addon.