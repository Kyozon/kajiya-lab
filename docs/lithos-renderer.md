# Lithos renderer integration

The standalone viewer, baker and Lithos use the same asset pipeline. Lithos vendors the required subset so its Windows build does not depend on another checkout. The Lithos repository owns the Studio UI, Metal host code, terrain recipes and frozen-asset checks.

## Build this fork

Use Rust stable, a Vulkan SDK and a desktop with a Vulkan ray-tracing driver. Run these commands from the fork root.

```sh
cargo fetch --locked
cargo build --locked --release -p view -p bake -p hello
```

The Windows compiler path uses dxcompiler.dll with SPIR-V support. The Linux path uses the DXC executable on PATH or the path specified by `DXC`. Keep the shader manifest with its eleven SPIR-V modules. They ship with the source. The separate Rust GPU shader builder is only needed to regenerate them.

## What changed

- Cache format v3 stores packed colors, UVs and tangents. Use `versioned_mesh_name` to locate the output of `process_mesh_asset`. Regenerate caches from source. The flat terrain path keeps the vertex order of the original GLB and supports a matching `masks.bin`.
- Repeated nodes and `EXT_mesh_gpu_instancing` use prototype meshes with per-instance transforms. The standalone viewer uses this path for scene drops and instanced `--mesh` inputs.
- The Vulkan backend supports large terrain uploads, sector rendering and optional NVIDIA cluster acceleration. The frozen 30C path uses ordinary ray-tracing acceleration structures.
- `RIVER_30C` selects the vertex-color and roughness-ramp material layout. `STONE_PT` selects the opaque stone integrator and display transform for reference mode. Other scenes keep the general renderer.
- The Metal shader adapter in `metal/trace.metal` shares the stone, atmosphere and display shader sources with Vulkan. Lithos Studio supplies the Swift host, buffer layout, shader assembly and camera. This repository's standalone viewer uses Vulkan.

## Verify the integration

In Lithos, follow `docs/WINDOWS_PASS30C.md`. The Studio preset sets the required material and renderer flags. Opening the file in the general viewer checks import only. The Lithos camera test compares Scout, center wall and river frames. The separate `verify_kajiya` example checks 100,001 transforms against one cached prototype and can bake the full 30C GLB.

When updating the Lithos snapshot, use a reviewed revision from Kyozon/kajiya-lab. Keep the two Cargo workspaces distinct. The complete fork also builds the baker, sample and shader sources.
