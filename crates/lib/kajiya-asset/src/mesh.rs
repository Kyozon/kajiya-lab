#![allow(dead_code)]
#![allow(unused_imports)]

use byteorder::{ByteOrder, NativeEndian, WriteBytesExt};
use glam::{Affine3A, Mat4, Quat, Vec3, Vec4};
use gltf::texture::TextureTransform;
use kajiya_backend::bytes::into_byte_vec;
/*use render_core::{
    constants::MAX_VERTEX_STREAMS,
    device::RenderDevice,
    state::{build, RenderBindingBuffer},
    types::{
        RayTracingGeometryDesc, RayTracingGeometryPart, RayTracingGeometryType, RenderBindFlags,
        RenderBufferDesc, RenderDrawBindingSetDesc, RenderFormat, RenderResourceType,
        RenderShaderViewsDesc,
    },
};*/
use anyhow::Context as _;
use std::{
    hash::Hash,
    mem::size_of,
    path::{Path, PathBuf},
};
use turbosloth::*;

use crate::image::ImageSource;

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum TexGamma {
    Linear,
    Srgb,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum TexCompressionMode {
    None,
    Rgba,
    Rg,
}

impl TexCompressionMode {
    pub fn supports_alpha(&self) -> bool {
        match self {
            TexCompressionMode::None => true,
            TexCompressionMode::Rgba => true,
            TexCompressionMode::Rg => false,
        }
    }
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct TexParams {
    pub gamma: TexGamma,
    pub use_mips: bool,
    pub compression: TexCompressionMode,
    pub channel_swizzle: Option<[usize; 4]>,
}

#[derive(Clone, Hash, PartialEq, Eq)]
pub enum MeshMaterialMap {
    Image {
        source: ImageSource,
        params: TexParams,
    },
    Placeholder([u8; 4]),
}

pub struct MeshMaterialFlags;
impl MeshMaterialFlags {
    pub const MESH_MATERIAL_FLAG_EMISSIVE_USED_AS_LIGHT: u32 = 1;
    /// Per-vertex roughness stored in `colors[..][3]` (RGBA8 alpha, from a sibling `masks.bin`).
    pub const MESH_MATERIAL_FLAG_VERTEX_ALPHA_ROUGHNESS: u32 = 2;
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct MeshMaterial {
    pub base_color_mult: [f32; 4],
    pub maps: [u32; 4],
    pub roughness_mult: f32,
    pub metalness_factor: f32,
    pub emissive: [f32; 3],
    pub flags: u32,
    pub map_transforms: [[f32; 6]; 4],
}

#[derive(Clone, Default)]
pub struct TriangleMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub tangents: Vec<[f32; 4]>,
    pub material_ids: Vec<u32>, // per index, but can be flat shaded
    pub indices: Vec<u32>,
    pub materials: Vec<MeshMaterial>, // global
    pub maps: Vec<MeshMaterialMap>,   // global
    pub images: Vec<ImageSource>,
}

fn iter_gltf_node_tree<F: FnMut(&gltf::scene::Node, Mat4)>(
    node: &gltf::scene::Node,
    xform: Mat4,
    f: &mut F,
) {
    let node_xform = Mat4::from_cols_array_2d(&node.transform().matrix());
    let xform = xform * node_xform;

    f(node, xform);
    for child in node.children() {
        iter_gltf_node_tree(&child, xform, f);
    }
}

fn append_gltf_mesh(
    res: &mut TriangleMesh,
    mesh: gltf::Mesh,
    xform: Mat4,
    buffers: &[bytes::Bytes],
    imgs: &[ImageSource],
    material_cache: &mut std::collections::HashMap<Option<usize>, u32>,
    path: &Path,
) {
    let flip_winding_order = xform.determinant() < 0.0;

    for prim in mesh.primitives() {
        let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));

        let res_material_index = match material_cache.entry(prim.material().index()) {
            std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let idx = res.materials.len() as u32;
                let (mut maps, mut material) = load_gltf_material(&prim.material(), imgs);

                let map_base = res.maps.len() as u32;
                for id in material.maps.iter_mut() {
                    *id += map_base;
                }

                res.materials.push(material);
                res.maps.append(&mut maps);
                entry.insert(idx);
                idx
            }
        };

        // Collect positions (required)
        let positions = if let Some(iter) = reader.read_positions() {
            iter.collect::<Vec<_>>()
        } else {
            continue;
        };

        // Collect normals (required)
        let normals = if let Some(iter) = reader.read_normals() {
            iter.collect::<Vec<_>>()
        } else {
            continue;
        };

        // Collect tangents (optional; supports `KHR_mesh_quantization` I8/I16 VEC4).
        // NOTE: quantized tangents must be handled via the raw accessor below —
        // this crate's `read_tangents()` panics (or returns `None`) for I16.
        let tangent_acc = prim.get(&gltf::Semantic::Tangents).filter(|acc| {
            matches!(
                acc.data_type(),
                gltf::accessor::DataType::I16 | gltf::accessor::DataType::I8
            )
        });
        let (mut tangents, tangents_found) = if let Some(acc) = tangent_acc {
            read_quantized_tangent_accessor(&acc, buffers, positions.len())
        } else if let Some(iter) = reader.read_tangents() {
            (iter.collect::<Vec<_>>(), true)
        } else {
            (vec![[1.0, 0.0, 0.0, 0.0]; positions.len()], false)
        };

        // Collect uvs (optional)
        let (mut uvs, uvs_found) = if let Some(iter) = reader.read_tex_coords(0) {
            (iter.into_f32().collect::<Vec<_>>(), true)
        } else {
            (vec![[0.0, 0.0]; positions.len()], false)
        };

        // Collect colors (optional)
        let mut colors = if let Some(iter) = reader.read_colors(0) {
            iter.into_rgba_f32().collect::<Vec<_>>()
        } else {
            vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]
        };

        // Collect material ids
        let mut material_ids = vec![res_material_index; positions.len()];

        // Collect indices
        let mut indices: Vec<u32>;
        {
            if let Some(indices_reader) = reader.read_indices() {
                indices = indices_reader.into_u32().collect();
            } else {
                if positions.is_empty() {
                    continue;
                }

                match prim.mode() {
                    gltf::mesh::Mode::Triangles => {
                        indices = (0..positions.len() as u32).collect();
                    }
                    _ => {
                        panic!("Primitive mode {:?} not supported yet", prim.mode());
                    }
                }
            }

            if flip_winding_order {
                for tri in indices.chunks_exact_mut(3) {
                    tri.swap(0, 2);
                }
            }
        }

        // 30C's UV is a 1D roughness lookup, with no tangent-space map.
        let ramp = path.file_name().and_then(|s| s.to_str()) == Some("Zion_30C_River.glb");
        if !tangents_found && uvs_found && !ramp {
            log::trace!("Mesh had UVs but no tangents. Calculating the tangents...");

            mikktspace::generate_tangents(&mut TangentCalcContext {
                indices: indices.as_slice(),
                positions: positions.as_slice(),
                normals: normals.as_slice(),
                uvs: uvs.as_slice(),
                tangents: tangents.as_mut_slice(),
            });
        }

        // --------------------------------------------------------
        // Write it all to the output

        {
            // log::info!("Loading a mesh with {} indices", indices.len());
            let base_index = res.positions.len() as u32;
            for i in &mut indices {
                *i += base_index;
            }

            res.indices.append(&mut indices);
            res.colors.append(&mut colors);
            res.material_ids.append(&mut material_ids);
        }

        for v in positions {
            let pos = (xform * Vec3::from(v).extend(1.0)).truncate();
            res.positions.push(pos.into());
        }

        for v in normals {
            let norm = (xform * Vec3::from(v).extend(0.0)).truncate().normalize();
            res.normals.push(norm.into());
        }

        for v in tangents {
            let v = Vec4::from(v);
            let t = (xform * v.truncate().extend(0.0)).truncate().normalize();
            res.tangents.push(
                t.extend(v.w * if flip_winding_order { -1.0 } else { 1.0 })
                    .into(),
            );
        }

        res.uvs.append(&mut uvs);
    }
}

fn load_gltf_mesh(
    mesh: gltf::Mesh,
    buffers: &[bytes::Bytes],
    imgs: &[ImageSource],
    path: &Path,
) -> TriangleMesh {
    let mut res = TriangleMesh::default();
    append_gltf_mesh(
        &mut res,
        mesh,
        Mat4::IDENTITY,
        buffers,
        imgs,
        &mut Default::default(),
        path,
    );
    res
}

fn read_accessor_vec3(
    gltf: &gltf::Document,
    buffers: &[bytes::Bytes],
    accessor_index: usize,
) -> anyhow::Result<Vec<[f32; 3]>> {
    let accessor = gltf
        .accessors()
        .nth(accessor_index)
        .with_context(|| format!("Invalid glTF accessor {}", accessor_index))?;

    anyhow::ensure!(
        accessor.dimensions() == gltf::accessor::Dimensions::Vec3
            && accessor.data_type() == gltf::accessor::DataType::F32,
        "Expected VEC3 float instance attribute"
    );
    gltf::accessor::Iter::<[f32; 3]>::new(accessor, |buffer| Some(&buffers[buffer.index()]))
        .map(|iter| iter.collect::<Vec<_>>())
        .with_context(|| format!("Accessor {} is not a vec3 float accessor", accessor_index))
}

fn read_accessor_vec4(
    gltf: &gltf::Document,
    buffers: &[bytes::Bytes],
    accessor_index: usize,
) -> anyhow::Result<Vec<[f32; 4]>> {
    let accessor = gltf
        .accessors()
        .nth(accessor_index)
        .with_context(|| format!("Invalid glTF accessor {}", accessor_index))?;

    anyhow::ensure!(
        accessor.dimensions() == gltf::accessor::Dimensions::Vec4,
        "Expected VEC4 instance rotation"
    );
    // glTF allows normalized signed integer quaternions as well as float.
    use gltf::accessor::{DataType, Iter};
    let read = |buffer: gltf::Buffer| buffers.get(buffer.index()).map(|b| b.as_ref());
    let values = match accessor.data_type() {
        DataType::F32 => Iter::<[f32; 4]>::new(accessor, read).map(|it| it.collect()),
        DataType::I16 if accessor.normalized() => Iter::<[i16; 4]>::new(accessor, read).map(|it| {
            it.map(|v| v.map(|x| (x as f32 / 32767.).max(-1.)))
                .collect()
        }),
        DataType::I8 if accessor.normalized() => Iter::<[i8; 4]>::new(accessor, read)
            .map(|it| it.map(|v| v.map(|x| (x as f32 / 127.).max(-1.))).collect()),
        _ => None,
    };
    values.context("Invalid instance rotation accessor")
}

/// Read only the JSON chunk when deciding whether to use the prototype path.
/// Reading a multi-GB binary payload a second time would dominate terrain load.
pub fn needs_scene_instances(path: &Path) -> anyhow::Result<bool> {
    use std::io::{Read, Seek};
    let mut file = std::fs::File::open(path)?;
    let mut header = [0; 4];
    file.read_exact(&mut header)?;
    let mut json = Vec::new();
    if &header == b"glTF" {
        let mut rest = [0; 16];
        file.read_exact(&mut rest)?;
        anyhow::ensure!(&rest[12..] == b"JSON", "Expected GLB JSON chunk");
        let len = u32::from_le_bytes(rest[8..12].try_into()?) as u64;
        file.take(len).read_to_end(&mut json)?;
        anyhow::ensure!(json.len() as u64 == len, "Incomplete GLB JSON chunk");
    } else {
        file.rewind()?;
        file.read_to_end(&mut json)?;
    }
    let gltf = gltf::Gltf::from_slice_without_validation(&json)?;
    let mut meshes = std::collections::HashSet::new();
    for node in gltf.nodes() {
        if let Some(mesh) = node.mesh() {
            if node.extension_value("EXT_mesh_gpu_instancing").is_some()
                || !meshes.insert(mesh.index())
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn load_gpu_instancing_transforms(
    gltf: &gltf::Document,
    node: &gltf::scene::Node,
    buffers: &[bytes::Bytes],
) -> anyhow::Result<Option<Vec<Mat4>>> {
    let Some(extension) = node.extension_value("EXT_mesh_gpu_instancing") else {
        return Ok(None);
    };

    let attributes = extension
        .get("attributes")
        .and_then(|value| value.as_object())
        .context("Missing EXT_mesh_gpu_instancing attributes")?;
    let mut count = None;
    for index in attributes.values() {
        let idx = index.as_u64().context("Invalid instance accessor index")? as usize;
        let n = gltf
            .accessors()
            .nth(idx)
            .context("Missing instance accessor")?
            .count();
        anyhow::ensure!(
            n > 0 && count.unwrap_or(n) == n,
            "Mismatched instance attribute counts"
        );
        count = Some(n);
    }
    let instance_count = count.context("Empty instance attributes")?;

    let translations = attributes
        .get("TRANSLATION")
        .and_then(|value| value.as_u64())
        .map(|index| read_accessor_vec3(gltf, buffers, index as usize))
        .transpose()?;
    let rotations = attributes
        .get("ROTATION")
        .and_then(|value| value.as_u64())
        .map(|index| read_accessor_vec4(gltf, buffers, index as usize))
        .transpose()?;
    let scales = attributes
        .get("SCALE")
        .and_then(|value| value.as_u64())
        .map(|index| read_accessor_vec3(gltf, buffers, index as usize))
        .transpose()?;

    let mut transforms = Vec::with_capacity(instance_count);
    for instance_index in 0..instance_count {
        let translation = translations
            .as_ref()
            .map(|values| values[instance_index])
            .unwrap_or([0.0, 0.0, 0.0]);
        let rotation = rotations
            .as_ref()
            .map(|values| values[instance_index])
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let scale = scales
            .as_ref()
            .map(|values| values[instance_index])
            .unwrap_or([1.0, 1.0, 1.0]);

        let q = Quat::from_array(rotation);
        anyhow::ensure!(
            q.is_finite()
                && q.length_squared() > 1e-12
                && Vec3::from(translation).is_finite()
                && Vec3::from(scale).is_finite(),
            "Invalid instance transform"
        );
        transforms.push(Mat4::from_scale_rotation_translation(
            Vec3::from(scale),
            q.normalize(),
            Vec3::from(translation),
        ));
    }

    Ok(Some(transforms))
}

pub struct GltfScenePrototype {
    pub source_mesh_index: usize,
    pub mesh: TriangleMesh,
}

pub struct GltfSceneInstance {
    pub prototype_index: usize,
    pub transform: Affine3A,
}

pub struct LoadedGltfScene {
    pub prototypes: Vec<GltfScenePrototype>,
    pub instances: Vec<GltfSceneInstance>,
}

pub fn load_gltf_scene_with_instancing(
    path: &Path,
    scale: f32,
    rotation: Quat,
) -> anyhow::Result<LoadedGltfScene> {
    let (gltf, buffers, imgs) = crate::import_gltf::import(path)
        .with_context(|| format!("Loading GLTF scene from {:?}", path))?;

    let Some(scene) = gltf.default_scene().or_else(|| gltf.scenes().next()) else {
        return Err(anyhow::anyhow!("No default scene found in gltf"));
    };

    let mut prototypes = Vec::<GltfScenePrototype>::new();
    let mut prototype_by_mesh = std::collections::HashMap::<usize, usize>::new();
    let mut instances = Vec::<GltfSceneInstance>::new();

    fn ensure_prototype(
        prototypes: &mut Vec<GltfScenePrototype>,
        prototype_by_mesh: &mut std::collections::HashMap<usize, usize>,
        mesh: gltf::Mesh,
        buffers: &[bytes::Bytes],
        imgs: &[ImageSource],
        path: &Path,
    ) -> usize {
        let mesh_index = mesh.index();
        if let Some(index) = prototype_by_mesh.get(&mesh.index()) {
            return *index;
        }

        let prototype_index = prototypes.len();
        prototypes.push(GltfScenePrototype {
            source_mesh_index: mesh_index,
            mesh: load_gltf_mesh(mesh, buffers, imgs, path),
        });
        prototype_by_mesh.insert(mesh_index, prototype_index);
        prototype_index
    }

    fn visit_node(
        gltf: &gltf::Document,
        node: &gltf::scene::Node,
        path: &Path,
        xform: Mat4,
        buffers: &[bytes::Bytes],
        imgs: &[ImageSource],
        prototypes: &mut Vec<GltfScenePrototype>,
        prototype_by_mesh: &mut std::collections::HashMap<usize, usize>,
        instances: &mut Vec<GltfSceneInstance>,
    ) -> anyhow::Result<()> {
        let node_xform = xform * Mat4::from_cols_array_2d(&node.transform().matrix());

        if let Some(mesh) = node.mesh() {
            let prototype_index =
                ensure_prototype(prototypes, prototype_by_mesh, mesh, buffers, imgs, path);
            if let Some(instance_transforms) = load_gpu_instancing_transforms(gltf, node, buffers)?
            {
                for instance_xform in instance_transforms {
                    instances.push(GltfSceneInstance {
                        prototype_index,
                        transform: Affine3A::from_mat4(node_xform * instance_xform),
                    });
                }
            } else {
                instances.push(GltfSceneInstance {
                    prototype_index,
                    transform: Affine3A::from_mat4(node_xform),
                });
            }
        }

        for child in node.children() {
            visit_node(
                gltf,
                &child,
                path,
                node_xform,
                buffers,
                imgs,
                prototypes,
                prototype_by_mesh,
                instances,
            )?;
        }

        Ok(())
    }

    let root_xform =
        Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, Vec3::ZERO);
    for node in scene.nodes() {
        visit_node(
            &gltf,
            &node,
            path,
            root_xform,
            buffers.as_slice(),
            imgs.as_slice(),
            &mut prototypes,
            &mut prototype_by_mesh,
            &mut instances,
        )?;
    }

    Ok(LoadedGltfScene {
        prototypes,
        instances,
    })
}

fn get_gltf_texture_source(tex: gltf::texture::Texture) -> Option<String> {
    match tex.source().source() {
        gltf::image::Source::Uri { uri, .. } => Some(uri.to_string()),
        _ => None,
    }
}

fn load_gltf_material(
    mat: &gltf::material::Material,
    document_images: &[ImageSource],
) -> (Vec<MeshMaterialMap>, MeshMaterial) {
    const DEFAULT_MAP_TRANSFORM: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut map_transforms: [[f32; 6]; 4] = [DEFAULT_MAP_TRANSFORM; 4];

    fn texture_transform_to_matrix(xform: Option<TextureTransform>) -> [f32; 6] {
        if let Some(xform) = xform {
            let r = xform.rotation();
            let s = xform.scale();
            let o = xform.offset();

            [
                r.cos() * s[0],
                r.sin() * s[1],
                -r.sin() * s[0],
                r.cos() * s[1],
                o[0],
                o[1],
            ]
        } else {
            DEFAULT_MAP_TRANSFORM
        }
    }

    let (albedo_map, albedo_map_transform) = mat
        .pbr_metallic_roughness()
        .base_color_texture()
        .or_else(|| mat.pbr_specular_glossiness()?.diffuse_texture())
        .map_or(
            (
                MeshMaterialMap::Placeholder([255, 255, 255, 255]),
                DEFAULT_MAP_TRANSFORM,
            ),
            |tex| {
                let transform = texture_transform_to_matrix(tex.texture_transform());

                (
                    MeshMaterialMap::Image {
                        source: document_images[tex.texture().source().index()].clone(),
                        params: TexParams {
                            gamma: TexGamma::Srgb,
                            use_mips: true,
                            compression: TexCompressionMode::Rgba,
                            channel_swizzle: None,
                        },
                    },
                    transform,
                )
            },
        );

    map_transforms[0] = albedo_map_transform;

    // TODO: add texture transform to the normal map in the `gltf` crate
    let normal_map =
        mat.normal_texture()
            .map_or(MeshMaterialMap::Placeholder([127, 127, 255, 255]), |tex| {
                MeshMaterialMap::Image {
                    source: document_images[tex.texture().source().index()].clone(),
                    params: TexParams {
                        gamma: TexGamma::Linear,
                        use_mips: true,
                        compression: TexCompressionMode::Rg,
                        channel_swizzle: None,
                    },
                }
            });

    let (spec_map, spec_map_transform) = mat
        .pbr_metallic_roughness()
        .metallic_roughness_texture()
        .map_or_else(
            || {
                let roughness = 255;
                let metalness = 255;
                (
                    MeshMaterialMap::Placeholder([roughness, metalness, 127, 255]),
                    DEFAULT_MAP_TRANSFORM,
                )
            },
            |tex| {
                (
                    MeshMaterialMap::Image {
                        source: document_images[tex.texture().source().index()].clone(),
                        params: TexParams {
                            gamma: TexGamma::Linear,
                            use_mips: true,
                            compression: TexCompressionMode::Rg,
                            channel_swizzle: Some([1, 2, 0, 3]),
                        },
                    },
                    texture_transform_to_matrix(tex.texture_transform()),
                )
            },
        );

    map_transforms[2] = spec_map_transform;

    let mut emissive_map = MeshMaterialMap::Placeholder([255, 255, 255, 255]);
    if let Some(tex) = mat.emissive_texture() {
        map_transforms[3] = texture_transform_to_matrix(tex.texture_transform());
        emissive_map = MeshMaterialMap::Image {
            source: document_images[tex.texture().source().index()].clone(),
            params: TexParams {
                gamma: TexGamma::Srgb,
                use_mips: true,
                compression: TexCompressionMode::Rgba,
                channel_swizzle: None,
            },
        }
    }

    let emissive_strength = mat.emissive_strength().unwrap_or(1.0);
    let mut emissive = mat.emissive_factor();
    emissive
        .iter_mut()
        .for_each(|channel| *channel *= emissive_strength);

    let base_color_mult = mat.pbr_metallic_roughness().base_color_factor();
    let roughness_mult = mat.pbr_metallic_roughness().roughness_factor();
    let metalness_factor = mat.pbr_metallic_roughness().metallic_factor();

    //mata.normal_texture().and_then(|tex| tex.transform())

    (
        vec![normal_map, spec_map, albedo_map, emissive_map],
        MeshMaterial {
            base_color_mult,
            maps: [0, 1, 2, 3],
            roughness_mult,
            metalness_factor,
            emissive,
            flags: 0,
            map_transforms,
        },
    )
}

/// Reads a `KHR_mesh_quantization` quantized TANGENT accessor
/// (normalized `i16x4` or `i8x4`; the `gltf` crate returns `None` from `read_tangents()` for those).
fn read_quantized_tangent_accessor(
    acc: &gltf::Accessor,
    buffers: &[bytes::Bytes],
    vert_count: usize,
) -> (Vec<[f32; 4]>, bool) {
    let default = |out: &mut Vec<[f32; 4]>| {
        out.resize(vert_count, [1.0, 0.0, 0.0, 0.0]);
    };

    let (elems, elem_size, denom): (usize, usize, f32) = match acc.data_type() {
        gltf::accessor::DataType::I16 => (4, 2, 32767.0),
        gltf::accessor::DataType::I8 => (4, 1, 127.0),
        _ => return (vec![[1.0, 0.0, 0.0, 0.0]; vert_count], false),
    };

    let Some(view) = acc.view() else {
        let mut out = Vec::new();
        default(&mut out);
        return (out, false);
    };
    if acc.dimensions() != gltf::accessor::Dimensions::Vec4 {
        let mut out = Vec::new();
        default(&mut out);
        return (out, false);
    }

    let buffer: &[u8] = buffers[view.buffer().index()].as_ref();
    let stride = view.stride().unwrap_or(elems * elem_size);
    let base = view.offset() + acc.offset();
    let mut out = Vec::with_capacity(vert_count);

    for i in 0..vert_count {
        let o = base + i * stride;
        if o + elems * elem_size > buffer.len() {
            out.push([1.0, 0.0, 0.0, 0.0]);
            continue;
        }

        let raw = &buffer[o..o + elems * elem_size];
        let decode = |k: usize| -> f32 {
            let s = if elem_size == 2 {
                i16::from_le_bytes([raw[k * 2], raw[k * 2 + 1]]) as f32
            } else {
                raw[k] as i8 as f32
            };
            (s / denom).clamp(-1.0, 1.0)
        };

        out.push([decode(0), decode(1), decode(2), decode(3)]);
    }

    (out, true)
}

pub fn pack_color_rgba8(c: [f32; 4]) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32 & 255;
    q(c[0]) | (q(c[1]) << 8) | (q(c[2]) << 16) | (q(c[3]) << 24)
}

#[derive(Clone)]
pub struct LoadGltfScene {
    pub path: PathBuf,
    pub scale: f32,
    pub rotation: Quat,
}

impl Hash for LoadGltfScene {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.path.hash(state);
        self.scale.to_ne_bytes().hash(state);
        self.rotation.x.to_ne_bytes().hash(state);
        self.rotation.y.to_ne_bytes().hash(state);
        self.rotation.z.to_ne_bytes().hash(state);
        self.rotation.w.to_ne_bytes().hash(state);
    }
}

#[async_trait]
impl LazyWorker for LoadGltfScene {
    type Output = anyhow::Result<TriangleMesh>;

    async fn run(self, _ctx: RunContext) -> Self::Output {
        let (gltf, buffers, imgs) = crate::import_gltf::import(&self.path)
            .with_context(|| format!("Loading GLTF scene from {:?}", self.path))?;

        anyhow::ensure!(
            !gltf
                .nodes()
                .any(|n| n.extension_value("EXT_mesh_gpu_instancing").is_some()),
            "Use the scene importer for EXT_mesh_gpu_instancing"
        );
        if let Some(scene) = gltf.default_scene().or_else(|| gltf.scenes().next()) {
            let mut res: TriangleMesh = TriangleMesh::default();

            // Deduplicate materials across primitives (Pass 44/45 Zion GLBs have 43 primitives
            // all referencing `material: 0`, but with three 8192x8192 embedded maps each copy).
            let mut material_cache: std::collections::HashMap<Option<usize>, u32> =
                std::collections::HashMap::default();

            let mut process_node = |node: &gltf::scene::Node, xform: Mat4| {
                if let Some(mesh) = node.mesh() {
                    append_gltf_mesh(
                        &mut res,
                        mesh,
                        xform,
                        &buffers,
                        &imgs,
                        &mut material_cache,
                        &self.path,
                    );
                }
            };

            let xform = Mat4::from_scale_rotation_translation(
                Vec3::splat(self.scale),
                self.rotation,
                Vec3::ZERO,
            );
            for node in scene.nodes() {
                iter_gltf_node_tree(&node, xform, &mut process_node);
            }

            // Optional sibling `masks.bin`: 4 * total_verts bytes
            // `[varnish, oxide, fresh_or_salt, roughness_u8]` in exact primitive vertex order.
            // The roughness byte becomes the RGBA8 per-vertex color alpha; the shader-side
            // `MESH_MATERIAL_FLAG_VERTEX_ALPHA_ROUGHNESS` flag consumes it.
            if let Some(parent) = self.path.parent() {
                let masks_path = parent.join("masks.bin");
                match std::fs::read(&masks_path) {
                    Ok(masks) if masks.len() == res.positions.len() * 4 => {
                        for (v, c) in res.colors.iter_mut().enumerate() {
                            c[3] = masks[v * 4 + 3] as f32 / 255.0;
                        }
                        let flag = MeshMaterialFlags::MESH_MATERIAL_FLAG_VERTEX_ALPHA_ROUGHNESS;
                        for mat in res.materials.iter_mut() {
                            mat.flags |= flag;
                        }
                        log::info!(
                            "Loaded per-vertex roughness from {:?} ({} verts)",
                            masks_path,
                            res.positions.len()
                        );
                    }
                    Ok(masks) if !masks.is_empty() => {
                        log::warn!(
                            "Ignoring {:?}: expected {} bytes (4/vertex), got {}",
                            masks_path,
                            res.positions.len() * 4,
                            masks.len()
                        );
                    }
                    _ => {}
                }
            }

            Ok(res)
        } else {
            Err(anyhow::anyhow!("No default scene found in gltf"))
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct PackedVertex {
    pub pos: [f32; 3],
    pub normal: u32,
}

impl PackedVertex {
    #[inline(always)]
    pub fn from_pos_normal(pos: [f32; 3], n: [f32; 3]) -> Self {
        Self {
            pos,
            normal: pack_unit_direction_11_10_11(n[0], n[1], n[2]),
        }
    }

    #[inline(always)]
    pub fn unpack_normal(&self) -> [f32; 3] {
        unpack_unit_direction_11_10_11(self.normal)
    }
}

#[inline(always)]
pub fn pack_unit_direction_11_10_11(x: f32, y: f32, z: f32) -> u32 {
    let x = ((x.max(-1.0).min(1.0) * 0.5 + 0.5) * ((1u32 << 11u32) - 1u32) as f32) as u32;
    let y = ((y.max(-1.0).min(1.0) * 0.5 + 0.5) * ((1u32 << 10u32) - 1u32) as f32) as u32;
    let z = ((z.max(-1.0).min(1.0) * 0.5 + 0.5) * ((1u32 << 11u32) - 1u32) as f32) as u32;

    (z << 21) | (y << 11) | x
}

#[inline(always)]
pub fn unpack_unit_direction_11_10_11(pck: u32) -> [f32; 3] {
    [
        (pck & ((1u32 << 11u32) - 1u32)) as f32 * (2.0 / ((1u32 << 11u32) - 1u32) as f32) - 1.0,
        ((pck >> 11u32) & ((1u32 << 10u32) - 1u32)) as f32
            * (2.0 / ((1u32 << 10u32) - 1u32) as f32)
            - 1.0,
        (pck >> 21u32) as f32 * (2.0 / ((1u32 << 11u32) - 1u32) as f32) - 1.0,
    ]
}

#[repr(packed)]
pub struct FlatVec<T> {
    len: u64,
    offset: u64,
    marker: std::marker::PhantomData<T>,
}

impl<T> std::borrow::Borrow<[T]> for FlatVec<T> {
    fn borrow(&self) -> &[T] {
        unsafe {
            let data = (self as *const Self as *const u8).add(self.offset as usize);
            std::slice::from_raw_parts(data as *const T, self.len as usize)
        }
    }
}

impl<T> std::ops::Index<usize> for FlatVec<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<T> FlatVec<T> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        unsafe {
            let data = (std::ptr::addr_of!(self.offset) as *const u64 as *const u8)
                .add(self.offset as usize);
            std::slice::from_raw_parts(data as *const T, self.len as usize)
        }
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        unsafe {
            let data = (std::ptr::addr_of!(self.offset) as *const u64 as *const u8)
                .add(self.offset as usize);
            data as *const T
        }
    }

    #[inline(always)]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.as_slice().iter()
    }
}

pub fn flatten_vec_header(writer: &mut Vec<u8>, len: usize) -> usize {
    writer
        .write_u64::<byteorder::NativeEndian>(len as u64)
        .unwrap();
    writer.write_u64::<byteorder::NativeEndian>(0u64).unwrap();
    writer.len() - 8
}

pub fn flatten_plain_field<T: Copy + Sized>(writer: &mut impl std::io::Write, data: &T) {
    writer
        .write_all(unsafe {
            std::slice::from_raw_parts(data as *const T as *const u8, std::mem::size_of::<T>())
        })
        .unwrap();
}

pub fn flatten_bytes(writer: &mut impl std::io::Write, data: &[u8]) {
    writer.write_all(data).unwrap();
}

pub struct DeferredBlob {
    pub fixup_addr: usize, // offset within parent
    pub nested: FlattenCtx,
}

#[derive(Default)]
pub struct FlattenCtx {
    pub section_idx: Option<usize>,
    pub bytes: Vec<u8>,
    pub deferred: Vec<DeferredBlob>,
}

impl FlattenCtx {
    fn allocate_section_indices(&mut self) {
        let mut counter = 0;
        self.allocate_section_indices_impl(&mut counter);
    }

    fn allocate_section_indices_impl(&mut self, counter: &mut usize) {
        self.section_idx = Some(*counter);
        *counter += 1;

        for child in &mut self.deferred {
            child.nested.allocate_section_indices_impl(counter);
        }
    }

    fn finish(mut self, writer: &mut impl std::io::Write) {
        self.allocate_section_indices();

        type FixupAddr = usize;
        type SectionIdx = usize;

        struct Section {
            bytes: Vec<u8>,
            fixups: Vec<(FixupAddr, SectionIdx)>,
        }

        // Build flattened sections over the nested structures
        let mut sections: Vec<Section> = Vec::new();

        let mut ctx_list = vec![self];
        while !ctx_list.is_empty() {
            let mut next_ctx_list: Vec<Self> = vec![];

            for ctx in ctx_list {
                sections.push(Section {
                    bytes: ctx.bytes,
                    fixups: ctx
                        .deferred
                        .iter()
                        .map(|deferred| (deferred.fixup_addr, deferred.nested.section_idx.unwrap()))
                        .collect(),
                });

                for deferred in ctx.deferred {
                    next_ctx_list.push(deferred.nested);
                }
            }

            ctx_list = next_ctx_list;
        }

        // Lay out the sections
        let mut total_bytes = 0usize;
        let section_base_addr: Vec<usize> = sections
            .iter()
            .map(|s| {
                let base_addr = total_bytes;
                total_bytes += s.bytes.len();
                base_addr
            })
            .collect();

        // Apply fixups
        for (section, &section_addr) in sections.iter_mut().zip(&section_base_addr) {
            for &(fixup_addr, target_section) in &section.fixups {
                // Apply the fixup of the structure which was pointing at this deferred blob
                let fixup_target: u64 = section_base_addr[target_section] as u64;

                // The fixup is relative to the `offset` field itself
                let fixup_relative = fixup_target - (fixup_addr + section_addr) as u64;

                section.bytes[fixup_addr..fixup_addr + 8]
                    .copy_from_slice(&fixup_relative.to_ne_bytes());
            }
        }

        // Write sections out
        for section in sections {
            writer.write_all(section.bytes.as_slice()).unwrap();
        }
    }
}

macro_rules! def_asset {
    // Vector
    (@proto_ty Vec($($type:tt)+)) => {
        Vec<def_asset!(@proto_ty $($type)+ )>
    };
    (@flat_ty Vec($($type:tt)+)) => {
        FlatVec<def_asset!(@flat_ty $($type)+ )>
    };
    (@flatten $output:expr; $field:expr; Vec($($type:tt)+)) => {
        let fixup_addr = flatten_vec_header(&mut $output.bytes, $field.len());
        let mut nested = FlattenCtx::default();
        for item in $field.iter() {
            def_asset!(@flatten &mut nested; item; $($type)+ );
        }
        $output.deferred.push(DeferredBlob {
            fixup_addr,
            nested,
        });
    };

    // Bytes
    (@proto_ty Bytes) => {
        bytes::Bytes
    };
    (@flat_ty Bytes) => {
        FlatVec<u8>
    };
    (@flatten $output:expr; $field:expr; Bytes) => {
        let fixup_addr = flatten_vec_header(&mut $output.bytes, $field.len());
        let mut nested = FlattenCtx::default();
        flatten_bytes(&mut $output.bytes, $field);
        $output.deferred.push(DeferredBlob {
            fixup_addr,
            nested,
        });
    };

    // Asset
    (@proto_ty Asset($($type:tt)+)) => {
        Lazy<def_asset!(@proto_ty $($type)+ ::Proto)>
    };
    (@flat_ty Asset($($type:tt)+)) => {
        AssetRef<def_asset!(@flat_ty $($type)+ ::Flat)>
    };
    (@flatten $output:expr; $field:expr; Asset($($type:tt)+)) => {
        let asset_ref: AssetRef<$($type ::Flat)+> = AssetRef {
            identity: $field.identity(),
            marker: std::marker::PhantomData,
        };
        flatten_plain_field(&mut $output.bytes, &asset_ref)
    };


    // Plain type
    (@proto_ty $($type:tt)+) => {
        $($type)+
    };
    (@flat_ty $($type:tt)+) => {
        $($type)+
    };
    (@flatten $output:expr; $field:expr; $($type:tt)+) => {
        flatten_plain_field(&mut $output.bytes, $field)
    };

    (
        $(
            #[derive($($derive:tt)+)]
        )?
        $struct_name:ident {
            $(
                $name:ident { $($type:tt)+ }
            )+
        }
    ) => {
        #[allow(non_snake_case)]
        pub mod $struct_name {
            use super::*;

            $(#[derive($($derive)+)])?
            pub struct Proto {
                $(
                    pub $name: def_asset!(@proto_ty $($type)+ ),
                )*
            }

            #[repr(packed)]
            pub struct Flat {
                $(
                    pub $name: def_asset!(@flat_ty $($type)+ ),
                )*
            }

            impl Proto {
                pub fn flatten_into(&self, writer: &mut impl std::io::Write) {
                    let mut output = FlattenCtx {
                        bytes: Vec::new(),
                        deferred: Default::default(),
                        section_idx: None,
                    };

                    $(
                        def_asset!(@flatten &mut output; &self.$name; $($type)+ );
                    )*

                    output.finish(writer)
                }
            }
        }
    };
}

#[repr(C)]
pub struct AssetRef<T> {
    identity: u64,
    marker: std::marker::PhantomData<fn(&T)>,
}
impl<T> AssetRef<T> {
    pub fn identity(&self) -> u64 {
        self.identity
    }
}
impl<T> Clone for AssetRef<T> {
    fn clone(&self) -> Self {
        Self {
            identity: self.identity,
            marker: std::marker::PhantomData,
        }
    }
}
impl<T> Copy for AssetRef<T> {}
impl<T> PartialEq for AssetRef<T> {
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
    }
}
impl<T> Eq for AssetRef<T> {}
impl<T> Hash for AssetRef<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.identity)
    }
}
impl<T> PartialOrd for AssetRef<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.identity.partial_cmp(&other.identity)
    }
}
impl<T> Ord for AssetRef<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.identity.cmp(&other.identity)
    }
}

// TODO: use `rkyv` instead
def_asset! {
    GpuImage {
        format { kajiya_backend::ash::vk::Format }
        extent { [u32; 3] }
        mips { Vec(Vec(u8)) }
    }
}

// TODO: use `rkyv` instead
def_asset! {
    #[derive(Clone)]
    PackedTriMesh {
        verts { Vec(PackedVertex) }
        uvs { Vec([f32; 2]) }
        uvs_packed { Vec(u32) }
        tangents { Vec(u32) }
        colors { Vec(u32) }
        indices { Vec(u32) }
        material_ids { Vec(u32) }
        materials { Vec(MeshMaterial) }
        maps { Vec(Asset(GpuImage)) }
    }
}

/*#[derive(Clone)]
pub struct PackedTriangleMesh {
    pub verts: Vec<PackedVertex>,
    pub uvs: Vec<[f32; 2]>,
    pub tangents: Vec<[f32; 4]>,
    pub colors: Vec<u32>,
    pub indices: Vec<u32>,
    pub material_ids: Vec<u32>,
    pub materials: Vec<MeshMaterial>,
    pub maps: Vec<MeshMaterialMap>,
}*/

pub type PackedTriangleMesh = PackedTriMesh::Proto;

fn pack_uv_unorm16(uv: [f32; 2]) -> u32 {
    let u = (uv[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u32 & 0xffff;
    let v = (uv[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u32 & 0xffff;
    (v << 16) | u
}

fn pack_tangent_10_10_10_2(t: [f32; 4]) -> u32 {
    let x = ((t[0].clamp(-1.0, 1.0) * 0.5 + 0.5) * 1023.0 + 0.5) as u32 & 1023;
    let y = ((t[1].clamp(-1.0, 1.0) * 0.5 + 0.5) * 1023.0 + 0.5) as u32 & 1023;
    let z = ((t[2].clamp(-1.0, 1.0) * 0.5 + 0.5) * 1023.0 + 0.5) as u32 & 1023;
    let s = if t[3] >= 0.0 { 1u32 } else { 0u32 };
    (s << 30) | (z << 20) | (y << 10) | x
}

pub fn pack_triangle_mesh(mesh: &TriangleMesh) -> PackedTriangleMesh {
    let mut verts: Vec<PackedVertex> = Vec::with_capacity(mesh.positions.len());

    for (i, pos) in mesh.positions.iter().enumerate() {
        let n = mesh.normals[i];

        verts.push(PackedVertex {
            pos: *pos,
            normal: pack_unit_direction_11_10_11(n[0], n[1], n[2]),
        });
    }

    let maps = mesh
        .maps
        .iter()
        .map(|map| {
            let (image, params) = match map {
                MeshMaterialMap::Image { source, params } => (
                    super::image::LoadImage::new(source).unwrap().into_lazy(),
                    *params,
                ),
                MeshMaterialMap::Placeholder(values) => (
                    super::image::CreatePlaceholderImage::new(*values).into_lazy(),
                    TexParams {
                        gamma: crate::mesh::TexGamma::Linear,
                        use_mips: false,
                        compression: TexCompressionMode::None,
                        channel_swizzle: None,
                    },
                ),
            };

            crate::image::CreateGpuImage { image, params }.into_lazy()
        })
        .collect();

    // `colors` are packed as RGBA8 (4 B/vert). Keep the white elision only when no material
    // consumes the per-vertex alpha roughness flag (masks.bin may only modify the alpha).
    let vertex_roughness = mesh
        .materials
        .iter()
        .any(|m| m.flags & MeshMaterialFlags::MESH_MATERIAL_FLAG_VERTEX_ALPHA_ROUGHNESS != 0);
    let colors = if !vertex_roughness
        && mesh.colors.iter().all(|c| {
            (c[0] - 1.0).abs() < 1e-4
                && (c[1] - 1.0).abs() < 1e-4
                && (c[2] - 1.0).abs() < 1e-4
                && (c[3] - 1.0).abs() < 1e-4
        }) {
        Vec::new()
    } else {
        mesh.colors.iter().copied().map(pack_color_rgba8).collect()
    };

    let tangents: Vec<u32> = mesh
        .tangents
        .iter()
        .copied()
        .map(pack_tangent_10_10_10_2)
        .collect();

    let material_ids = if mesh.material_ids.iter().all(|&id| id == 0) {
        Vec::new()
    } else {
        mesh.material_ids.clone()
    };

    let (uvs, uvs_packed) = if mesh
        .uvs
        .iter()
        .all(|uv| uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0)
    {
        (
            Vec::new(),
            mesh.uvs.iter().copied().map(pack_uv_unorm16).collect(),
        )
    } else {
        (mesh.uvs.clone(), Vec::new())
    };

    PackedTriangleMesh {
        verts,
        uvs,
        uvs_packed,
        tangents,
        colors,
        indices: mesh.indices.clone(),
        material_ids,
        materials: mesh.materials.clone(),
        maps,
    }
}

#[derive(Copy, Clone)]
#[repr(C)]
struct GpuMaterial {
    base_color_mult: [f32; 4],
    maps: [u32; 4],
}

impl Default for GpuMaterial {
    fn default() -> Self {
        Self {
            base_color_mult: [0.0f32; 4],
            maps: [0; 4],
        }
    }
}

struct TangentCalcContext<'a> {
    indices: &'a [u32],
    positions: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    uvs: &'a [[f32; 2]],
    tangents: &'a mut [[f32; 4]],
}

impl<'a> mikktspace::Geometry for TangentCalcContext<'a> {
    fn num_faces(&self) -> usize {
        self.indices.len() / 3
    }

    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }

    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.positions[self.indices[face * 3 + vert] as usize]
    }

    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.normals[self.indices[face * 3 + vert] as usize]
    }

    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        self.uvs[self.indices[face * 3 + vert] as usize]
    }

    fn set_tangent_encoded(&mut self, tangent: [f32; 4], face: usize, vert: usize) {
        self.tangents[self.indices[face * 3 + vert] as usize] = tangent;
    }
}
