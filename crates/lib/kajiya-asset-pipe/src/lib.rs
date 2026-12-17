use async_channel::unbounded;
use async_executor::Executor;
use easy_parallel::Parallel;
use glam::{Affine3A, Quat};
use kajiya_asset::mesh::{
    load_gltf_scene_with_instancing, pack_triangle_mesh, GpuImage, LoadGltfScene, PackedTriMesh,
};
use smol::future;
use std::{
    collections::hash_map::DefaultHasher,
    collections::HashSet,
    fs::File,
    hash::Hash,
    hash::Hasher,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
};

use turbosloth::*;

use anyhow::Result;

/// Bumped whenever the packed `.mesh` on-disk layout changes
/// (e.g. `colors` switched from RGBA32F to RGBA8 + `masks.bin` per-vertex roughness),
/// so stale cached assets are automatically re-packed.
pub const MESH_ASSET_FORMAT_VERSION: u32 = 3;

pub fn versioned_mesh_name(output_name: &str) -> String {
    format!("{}.v{MESH_ASSET_FORMAT_VERSION}", output_name)
}

pub struct MeshAssetProcessParams {
    pub path: PathBuf,
    pub output_name: String,
    pub scale: f32,
}

pub struct ProcessedGltfSceneInstance {
    pub mesh_path: PathBuf,
    pub transform: Affine3A,
}

// Both names are public in the fork and the workstation patch.
pub type ProcessedGltfInstance = ProcessedGltfSceneInstance;

fn calculate_hash(path: &PathBuf, opt: &MeshAssetProcessParams) -> u64 {
    let mut state = DefaultHasher::new();
    path.hash(&mut state);
    if let Ok(meta) = std::fs::metadata(path) {
        meta.len().hash(&mut state);
        meta.modified().ok().hash(&mut state);
    }
    opt.output_name.hash(&mut state);
    opt.scale.to_bits().hash(&mut state);
    state.finish()
}

fn write_packed_mesh_images(
    lazy_cache: &Arc<LazyCache>,
    unique_images: Vec<Lazy<GpuImage::Proto>>,
) -> Result<()> {
    let ex = &Executor::new();
    let (signal, shutdown) = unbounded::<()>();

    let images = unique_images.iter().cloned().map(|img| async move {
        let loaded = img.eval(lazy_cache).await?;
        let img_dst = PathBuf::from(format!("cache/{:8.8x}.image", img.identity()));

        match File::create(&img_dst) {
            Ok(file) => {
                let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
                loaded.flatten_into(&mut writer);
                writer.flush()?;
            }
            Err(err) => {
                if img_dst.exists() {
                    log::info!("Could not create {:?}; ignoring", img_dst);
                } else {
                    return Err(anyhow::anyhow!(err));
                }
            }
        };

        anyhow::Result::<()>::Ok(())
    });

    let images = images.map(|task| ex.spawn(task));
    let image_count = images.len();

    if image_count > 0 {
        let all_images = futures::future::try_join_all(images);

        println!("Processing {} images...", image_count);

        let (_, loaded) = Parallel::new()
            .each(0..num_cpus::get(), |_| {
                future::block_on(ex.run(shutdown.recv()))
            })
            .finish(|| {
                future::block_on(async {
                    let result = all_images.await;
                    drop(signal);
                    result
                })
            });
        loaded?;
    }

    Ok(())
}

fn write_mesh(mesh: &PackedTriMesh::Proto, name: &str) -> Result<()> {
    let mut file = BufWriter::with_capacity(
        8 * 1024 * 1024,
        File::create(format!("cache/{}.mesh", name))?,
    );
    mesh.flatten_into(&mut file);
    file.flush()?;
    Ok(())
}

pub fn process_mesh_asset(opt: MeshAssetProcessParams) -> Result<()> {
    let lazy_cache = LazyCache::create();

    std::fs::create_dir_all("cache")?;

    {
        println!("Loading {:?}...", opt.path);

        let mesh = LoadGltfScene {
            path: opt.path,
            scale: opt.scale,
            //rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            rotation: Quat::IDENTITY,
        }
        .into_lazy();

        let mesh = &*smol::block_on(mesh.eval(&lazy_cache))?;

        println!("Packing the mesh...");
        let mesh: PackedTriMesh::Proto = pack_triangle_mesh(mesh);

        let name = versioned_mesh_name(&opt.output_name);
        write_mesh(&mesh, &name)?;
        let unique_images: Vec<Lazy<GpuImage::Proto>> = mesh
            .maps
            .into_iter()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();

        write_packed_mesh_images(&lazy_cache, unique_images)?;

        println!("Done.");
    }

    Ok(())
}

pub fn process_gltf_scene_asset(
    opt: MeshAssetProcessParams,
) -> Result<Vec<ProcessedGltfSceneInstance>> {
    let lazy_cache = LazyCache::create();

    std::fs::create_dir_all("cache")?;

    let scene = load_gltf_scene_with_instancing(&opt.path, opt.scale, Quat::IDENTITY)?;
    let scene_hash = match opt.path.canonicalize() {
        Ok(canonical) => calculate_hash(&canonical, &opt),
        Err(_) => calculate_hash(&opt.path, &opt),
    };

    let mut prototype_paths = Vec::with_capacity(scene.prototypes.len());
    let mut unique_images: HashSet<Lazy<GpuImage::Proto>> = HashSet::new();
    for prototype in scene.prototypes {
        let output_name = versioned_mesh_name(&format!(
            "{:016x}_{:04x}",
            scene_hash, prototype.source_mesh_index
        ));
        let output_path = PathBuf::from(format!("cache/{}.mesh", output_name));
        let virtual_path = PathBuf::from(format!("/cache/{}.mesh", output_name));
        let packed: PackedTriMesh::Proto = pack_triangle_mesh(&prototype.mesh);

        unique_images.extend(packed.maps.iter().cloned());

        if !output_path.exists() {
            write_mesh(&packed, &output_name)?;
        }

        prototype_paths.push(virtual_path);
    }

    write_packed_mesh_images(&lazy_cache, unique_images.into_iter().collect())?;

    println!("Done.");
    Ok(scene
        .instances
        .into_iter()
        .map(|instance| ProcessedGltfSceneInstance {
            mesh_path: prototype_paths[instance.prototype_index].clone(),
            transform: instance.transform,
        })
        .collect())
}
