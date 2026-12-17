use crate::{
    bindless_descriptor_set::{
        create_bindless_descriptor_set, BINDLESS_DESCRIPTOR_SET_LAYOUT,
        BINDLESS_TEXURES_BINDING_INDEX,
    },
    buffer_builder::BufferBuilder,
    frame_desc::WorldFrameDesc,
    image_lut::{ComputeImageLut, ImageLut},
    renderers::{
        ibl::IblRenderer, ircache::IrcacheRenderer, lighting::LightingRenderer,
        post::PostProcessRenderer, raster_meshes::*, rtdgi::RtdgiRenderer, rtr::*,
        shadow_denoise::ShadowDenoiseRenderer, ssgi::*, taa::TaaRenderer,
    },
};
use glam::{Affine3A, Vec2, Vec3};
use kajiya_asset::mesh::{AssetRef, GpuImage, MeshMaterialFlags, PackedTriMesh, PackedVertex};
use kajiya_backend::{
    ash::vk::{self, ImageView},
    dynamic_constants::DynamicConstants,
    vk_sync::{self, AccessType},
    vulkan::{self, device, image::*, ray_tracing::*, shader::*, RenderBackend},
    BackendError,
};
use kajiya_rg::{self as rg};
#[allow(unused_imports)]
use log::{debug, error, info, trace, warn};
use parking_lot::Mutex;
use rg::renderer::FrameConstantsLayout;
use rust_shaders_shared::{
    camera::CameraMatrices,
    frame_constants::{FrameConstants, IrcacheCascadeConstants, IRCACHE_CASCADE_COUNT},
    render_overrides::RenderOverrides,
    view_constants::ViewConstants,
};
use std::{collections::HashMap, mem::size_of, sync::Arc};
use vulkan::buffer::{Buffer, BufferDesc};

const USE_TAA_JITTER: bool = true;

#[cfg(feature = "dlss")]
use crate::renderers::dlss::DlssRenderer;

#[repr(C)]
#[derive(Copy, Clone)]
struct GpuMesh {
    vertex_core_offset: u32,
    vertex_uv_offset: u32,
    vertex_mat_offset: u32,
    vertex_aux_offset: u32,
    vertex_tangent_offset: u32,

    mat_data_offset: u32,
    index_offset: u32,
    flags: u32,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
pub struct MeshHandle(pub usize);

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
pub struct InstanceHandle(pub usize);

impl InstanceHandle {
    pub const INVALID: InstanceHandle = InstanceHandle(!0);

    pub fn is_valid(&self) -> bool {
        *self != Self::INVALID
    }
}

impl Default for InstanceHandle {
    fn default() -> Self {
        Self::INVALID
    }
}

const MAX_GPU_MESHES: usize = 4096;
pub const STATIC_VERTEX_BUFFER_LIMIT: usize = 3840 * 1024 * 1024;
pub const DYNAMIC_MEGAGEO_OFFSET: usize = STATIC_VERTEX_BUFFER_LIMIT;
pub const DYNAMIC_MEGAGEO_CAPACITY: usize = 192 * 1024 * 1024;
const VERTEX_BUFFER_CAPACITY: usize = STATIC_VERTEX_BUFFER_LIMIT + DYNAMIC_MEGAGEO_CAPACITY;
const TLAS_PREALLOCATE_BYTES: usize = 1024 * 1024 * 64;

#[derive(Clone, Copy)]
pub struct InstanceDynamicParameters {
    pub emissive_multiplier: f32,
}

impl Default for InstanceDynamicParameters {
    fn default() -> Self {
        Self {
            emissive_multiplier: 1.0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct MeshInstance {
    pub transform: Affine3A,
    pub prev_transform: Affine3A,
    pub mesh: MeshHandle,
    pub dynamic_parameters: InstanceDynamicParameters,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RenderDebugMode {
    None,
    WorldRadianceCache,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct TriangleLight {
    pub verts: [[f32; 3]; 3],
    pub radiance: [f32; 3],
}

impl TriangleLight {
    pub fn transform(
        self,
        translation: Vec3,
        rotation: impl core::ops::Mul<Vec3, Output = Vec3> + Copy,
    ) -> Self {
        Self {
            verts: [
                (rotation * Vec3::from(self.verts[0]) + translation).into(),
                (rotation * Vec3::from(self.verts[1]) + translation).into(),
                (rotation * Vec3::from(self.verts[2]) + translation).into(),
            ],
            radiance: self.radiance,
        }
    }

    pub fn scale_radiance(self, scale: Vec3) -> Self {
        Self {
            verts: self.verts,
            radiance: (Vec3::from(self.radiance) * scale).into(),
        }
    }
}

pub struct MeshLightSet {
    pub lights: Vec<TriangleLight>,
}

pub struct WorldRenderer {
    device: Arc<device::Device>,

    pub(super) raster_simple_render_pass: Arc<RenderPass>,
    pub(super) bindless_descriptor_set: vk::DescriptorSet,
    pub(super) meshes: Vec<UploadedTriMesh>,

    pub(super) mesh_lights: Vec<MeshLightSet>,

    // ----
    // SoA
    pub(super) instances: Vec<MeshInstance>,
    pub(super) instance_handles: Vec<InstanceHandle>,
    // ----

    // The `usize` indexes into `instances` and `instance_handles`
    pub(super) instance_handle_to_index: HashMap<InstanceHandle, usize>,

    pub(super) vertex_buffer: Mutex<Arc<Buffer>>,
    vertex_buffer_written: u64,

    mesh_buffer: Mutex<Arc<Buffer>>,

    mesh_blas: Vec<Arc<RayTracingAcceleration>>,
    tlas: Option<Arc<RayTracingAcceleration>>,
    accel_scratch: RayTracingAccelerationScratchBuffer,

    bindless_images: Vec<Arc<Image>>,
    image_asset_cache: HashMap<u64, BindlessImageHandle>,
    next_bindless_image_id: usize,
    next_instance_handle: usize,
    bindless_texture_sizes: Buffer,

    clas_pool: Option<Mutex<ClusterAccelerationPoolNV>>,
    megageo_staging_buf: Option<Mutex<Buffer>>,
    megageo_mesh_handle: Option<MeshHandle>,
    megageo_inst_handle: Option<InstanceHandle>,

    image_luts: Vec<ImageLut>,
    frame_idx: u32,
    prev_camera_matrices: Option<CameraMatrices>,
    pub temporal_upscale_extent: [u32; 2],
    pub enable_motion_blur: bool,

    supersample_offsets: Vec<Vec2>,

    pub rg_debug_hook: Option<rg::GraphDebugHook>,
    pub render_mode: RenderMode,
    pub reset_reference_accumulation: bool,

    pub post: PostProcessRenderer,
    pub ssgi: SsgiRenderer,
    pub rtr: RtrRenderer,
    pub lighting: LightingRenderer,
    pub ircache: IrcacheRenderer,
    pub rtdgi: RtdgiRenderer,
    pub taa: TaaRenderer,
    pub shadow_denoise: ShadowDenoiseRenderer,
    pub ibl: IblRenderer,

    #[cfg(feature = "dlss")]
    pub dlss: DlssRenderer,
    #[cfg(feature = "dlss")]
    pub use_dlss: bool,

    pub debug_mode: RenderDebugMode,
    pub debug_shading_mode: usize,
    pub debug_show_wrc: bool,
    pub ev_shift: f32,
    pub dynamic_exposure: DynamicExposureState,
    pub contrast: f32,

    pub sun_size_multiplier: f32,
    pub sun_color_multiplier: Vec3,
    pub sky_ambient: Vec3,

    pub tex_lod_bias: f32,
    pub albedo_mult: f32,
    pub render_overrides: RenderOverrides,

    // One for each render mode
    pub(crate) exposure_state: [ExposureState; 2],
}

#[derive(Default, Clone, Copy)]
pub struct HistogramClipping {
    pub low: f32,
    pub high: f32,
}

#[derive(Default)]
pub struct DynamicExposureState {
    pub enabled: bool,
    pub speed_log2: f32,
    pub histogram_clipping: HistogramClipping,

    ev_fast: f32,
    ev_slow: f32,
}

const DYNAMIC_EXPOSURE_BIAS: f32 = -2.0;

impl DynamicExposureState {
    pub fn ev_smoothed(&self) -> f32 {
        if self.enabled {
            (self.ev_slow + self.ev_fast) * 0.5 + DYNAMIC_EXPOSURE_BIAS
        } else {
            0.0
        }
    }

    pub fn update(&mut self, ev: f32, dt: f32) {
        if !self.enabled {
            return;
        }

        let ev = ev.clamp(-16.0, 16.0);

        let dt = dt * self.speed_log2.exp2();

        let t_fast = 1.0 - (-1.0 * dt).exp();
        self.ev_fast = (ev - self.ev_fast) * t_fast + self.ev_fast;

        let t_slow = 1.0 - (-0.25 * dt).exp();
        self.ev_slow = (ev - self.ev_slow) * t_slow + self.ev_slow;
    }
}

#[derive(Clone, Copy)]
pub struct ExposureState {
    /// A value to multiply all lighting by in order to apply exposure compensation
    /// early in the pipeline, such that lighting values fit in small texture formats.
    pub pre_mult: f32,

    /// The remaining multiplier to apply in post.
    pub post_mult: f32,

    // The pre-multiplier in the previous frame.
    pub pre_mult_prev: f32,

    // `pre_mult / pre_mult_prev`
    pub pre_mult_delta: f32,
}

impl Default for ExposureState {
    fn default() -> Self {
        Self {
            pre_mult: 1.0,
            post_mult: 1.0,
            pre_mult_prev: 1.0,
            pre_mult_delta: 1.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderMode {
    Standard = 0,
    Reference = 1,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BindlessImageHandle(pub u32);

fn load_gpu_image_asset(
    device: Arc<kajiya_backend::Device>,
    asset: AssetRef<GpuImage::Flat>,
) -> Arc<Image> {
    let asset = crate::mmap::mmapped_asset::<GpuImage::Flat, _>(&format!(
        "/cache/{:8.8x}.image",
        asset.identity()
    ))
    .unwrap();

    let desc = ImageDesc::new_2d(asset.format, [asset.extent[0], asset.extent[1]])
        .usage(vk::ImageUsageFlags::SAMPLED)
        .mip_levels(asset.mips.len() as _);

    let initial_data = asset
        .mips
        .iter()
        .enumerate()
        .map(|(mip_level, mip)| ImageSubResourceData {
            data: mip.as_slice(),
            row_pitch: ((desc.extent[0] as usize) >> mip_level).max(1) * 4,
            slice_pitch: 0,
        })
        .collect::<Vec<_>>();

    Arc::new(device.create_image(desc, initial_data).unwrap())
}

#[derive(Default)]
pub struct AddMeshOptions {
    pub use_lights: bool,
}

impl AddMeshOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn use_lights(mut self, v: bool) -> Self {
        self.use_lights = v;
        self
    }
}

impl WorldRenderer {
    pub(crate) fn new_empty(
        // Internal render resolution, before any upsampling
        #[allow(unused_variables)] render_extent: [u32; 2],
        temporal_upscale_extent: [u32; 2],
        backend: &RenderBackend,
    ) -> Result<Self, BackendError> {
        let raster_simple_render_pass = create_render_pass(
            &backend.device,
            RenderPassDesc {
                color_attachments: &[
                    // view-space geometry normal; * 2 - 1 to decode
                    RenderPassAttachmentDesc::new(vk::Format::A2R10G10B10_UNORM_PACK32)
                        .garbage_input(),
                    // gbuffer
                    RenderPassAttachmentDesc::new(vk::Format::R32G32B32A32_SFLOAT).garbage_input(),
                    // velocity
                    RenderPassAttachmentDesc::new(vk::Format::R16G16B16A16_SFLOAT).garbage_input(),
                ],
                depth_attachment: Some(RenderPassAttachmentDesc::new(vk::Format::D32_SFLOAT)),
            },
        );

        let mesh_buffer = backend.device.create_buffer(
            BufferDesc::new_cpu_to_gpu(
                MAX_GPU_MESHES * size_of::<GpuMesh>(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
            ),
            "mesh buffer",
            None,
        )?;

        let vertex_buffer = backend.device.create_buffer(
            BufferDesc::new_gpu_only(
                VERTEX_BUFFER_CAPACITY,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            ),
            "vertex buffer",
            None,
        )?;

        let bindless_texture_sizes = backend
            .device
            .create_buffer(
                BufferDesc::new_cpu_to_gpu(
                    backend.device.max_bindless_descriptor_count() as usize
                        * std::mem::size_of::<[f32; 4]>(),
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                ),
                "bindless_texture_sizes",
                None,
            )
            .unwrap();

        let bindless_descriptor_set = create_bindless_descriptor_set(backend.device.as_ref());

        // `meshes`
        Self::write_descriptor_set_buffer(
            &backend.device.raw,
            bindless_descriptor_set,
            0,
            &mesh_buffer,
        );

        // `vertices`
        Self::write_descriptor_set_buffer(
            &backend.device.raw,
            bindless_descriptor_set,
            1,
            &vertex_buffer,
        );

        // `bindless_texture_sizes`
        Self::write_descriptor_set_buffer(
            &backend.device.raw,
            bindless_descriptor_set,
            2,
            &bindless_texture_sizes,
        );

        let supersample_count = 128;
        let supersample_offsets = (1..=supersample_count)
            .map(|i| Vec2::new(radical_inverse(i, 2) - 0.5, radical_inverse(i, 3) - 0.5))
            .collect();
        //let supersample_offsets = vec![Vec2::new(0.0, -0.5), Vec2::new(0.0, 0.5)];
        /*let supersample_offsets = vec![
            Vec2::new(0.25, 0.25),
            Vec2::new(0.25, -0.25),
            Vec2::new(-0.25, 0.25),
            Vec2::new(-0.25, -0.25),
        ];*/

        let accel_scratch = backend
            .device
            .create_ray_tracing_acceleration_scratch_buffer()?;

        #[cfg(feature = "dlss")]
        let dlss = DlssRenderer::new(backend, render_extent, temporal_upscale_extent);

        Ok(Self {
            raster_simple_render_pass,

            reset_reference_accumulation: false,
            //cube_index_buffer: Arc::new(cube_index_buffer),
            device: backend.device.clone(),
            meshes: Default::default(),
            instances: Default::default(),
            instance_handles: Default::default(),
            instance_handle_to_index: Default::default(),

            mesh_lights: Default::default(),

            mesh_blas: Default::default(),
            tlas: Default::default(),
            accel_scratch,

            mesh_buffer: Mutex::new(Arc::new(mesh_buffer)),
            vertex_buffer: Mutex::new(Arc::new(vertex_buffer)),
            vertex_buffer_written: 0,
            bindless_descriptor_set,
            bindless_images: Default::default(),
            image_asset_cache: Default::default(),
            image_luts: Default::default(),

            next_bindless_image_id: 0,
            next_instance_handle: 0,
            bindless_texture_sizes,

            clas_pool: None,
            megageo_staging_buf: None,
            megageo_mesh_handle: None,
            megageo_inst_handle: None,

            rg_debug_hook: None,
            render_mode: RenderMode::Standard,
            frame_idx: 0u32,
            prev_camera_matrices: None,

            supersample_offsets,

            post: PostProcessRenderer::new(backend.device.as_ref())?,
            ssgi: SsgiRenderer::default(),
            rtr: RtrRenderer::new(backend.device.as_ref())?,
            lighting: LightingRenderer::new(),
            ircache: IrcacheRenderer::new(backend.device.as_ref()),
            rtdgi: RtdgiRenderer::default(),
            taa: TaaRenderer::new(),
            shadow_denoise: ShadowDenoiseRenderer::default(),
            ibl: IblRenderer::default(),

            #[cfg(feature = "dlss")]
            dlss,
            #[cfg(feature = "dlss")]
            use_dlss: true,

            temporal_upscale_extent,
            enable_motion_blur: true,

            debug_mode: RenderDebugMode::None,
            debug_shading_mode: if backend.device.ray_tracing_enabled() {
                0
            } else {
                // RTX OFF; HACK: reflections buffers currently smear without ray tracing.
                4
            },
            debug_show_wrc: false,
            ev_shift: 0.0,
            dynamic_exposure: Default::default(),
            contrast: 1.0,

            sun_size_multiplier: 1.0, // Sun as seen from Earth
            sun_color_multiplier: Vec3::ONE,
            sky_ambient: Vec3::ZERO,

            tex_lod_bias: 0.0,
            albedo_mult: 1.0,
            render_overrides: Default::default(),

            exposure_state: Default::default(),
        })
    }

    fn write_descriptor_set_buffer(
        device: &kajiya_backend::ash::Device,
        set: vk::DescriptorSet,
        dst_binding: u32,
        buffer: &Buffer,
    ) {
        let buffer_info = vk::DescriptorBufferInfo::builder()
            .buffer(buffer.raw)
            .range(vk::WHOLE_SIZE)
            .build();

        let write_descriptor_set = vk::WriteDescriptorSet::builder()
            .dst_set(set)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .dst_binding(dst_binding)
            .buffer_info(std::slice::from_ref(&buffer_info))
            .build();

        unsafe {
            device.update_descriptor_sets(std::slice::from_ref(&write_descriptor_set), &[]);
        }
    }

    fn add_bindless_image_view(&mut self, view: ImageView) -> BindlessImageHandle {
        let handle = BindlessImageHandle(self.next_bindless_image_id as _);
        self.next_bindless_image_id += 1;

        let image_info = vk::DescriptorImageInfo::builder()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(view)
            .build();

        let write_descriptor_set = vk::WriteDescriptorSet::builder()
            .dst_set(self.bindless_descriptor_set)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .dst_binding(BINDLESS_TEXURES_BINDING_INDEX as _)
            .dst_array_element(handle.0 as _)
            .image_info(std::slice::from_ref(&image_info))
            .build();

        unsafe {
            self.device
                .raw
                .update_descriptor_sets(std::slice::from_ref(&write_descriptor_set), &[]);
        }

        handle
    }

    pub fn add_image_lut(&mut self, computer: impl ComputeImageLut + 'static, id: usize) {
        self.image_luts
            .push(ImageLut::new(self.device.as_ref(), Box::new(computer)));

        let handle = self.add_bindless_image_view(
            self.image_luts
                .last()
                .unwrap()
                .backing_image()
                .view(self.device.as_ref(), &ImageViewDesc::default())
                .unwrap(),
        );

        assert_eq!(handle.0 as usize, id);
    }

    pub fn add_image(&mut self, image: Arc<Image>) -> BindlessImageHandle {
        let image_size: [f32; 4] = image.desc.extent_inv_extent_2d();

        let handle = self.add_bindless_image_view(
            image
                .view(self.device.as_ref(), &ImageViewDesc::default())
                .unwrap(),
        );

        self.bindless_images.push(image);

        bytemuck::checked::cast_slice_mut::<u8, [f32; 4]>(
            self.bindless_texture_sizes
                .allocation
                .mapped_slice_mut()
                .unwrap(),
        )[handle.0 as usize] = image_size;

        handle
    }

    pub fn add_mesh(
        &mut self,
        mesh: &'static PackedTriMesh::Flat,
        opts: AddMeshOptions,
    ) -> MeshHandle {
        let mesh_idx = self.meshes.len();
        let mut unique_images: Vec<AssetRef<GpuImage::Flat>> = mesh.maps.as_slice().to_vec();
        unique_images.sort();
        unique_images.dedup();

        let missing_images: Vec<AssetRef<GpuImage::Flat>> = unique_images
            .iter()
            .copied()
            .filter(|a| !self.image_asset_cache.contains_key(&a.identity()))
            .collect();

        if !missing_images.is_empty() {
            let loaded_images = {
                let device = self.device.clone();
                easy_parallel::Parallel::new()
                    .each(missing_images.iter(), |&asset| {
                        load_gpu_image_asset(device, asset)
                    })
                    .run()
            };
            for (asset, img) in missing_images.into_iter().zip(loaded_images) {
                let handle = self.add_image(img);
                self.image_asset_cache.insert(asset.identity(), handle);
            }
        }

        let material_map_to_image: HashMap<AssetRef<GpuImage::Flat>, BindlessImageHandle> =
            unique_images
                .into_iter()
                .map(|a| (a, self.image_asset_cache[&a.identity()]))
                .collect();

        let mut materials = mesh.materials.as_slice().to_vec();
        {
            let mesh_map_gpu_ids: Vec<BindlessImageHandle> = mesh
                .maps
                .as_slice()
                .iter()
                .map(|map| material_map_to_image[map])
                .collect();

            for mat in &mut materials {
                for m in &mut mat.maps {
                    *m = mesh_map_gpu_ids[*m as usize].0;
                }
            }
        }

        // If using emissives as lights, flag it in the material parameters
        if opts.use_lights {
            for mat in materials.iter_mut() {
                mat.flags |= MeshMaterialFlags::MESH_MATERIAL_FLAG_EMISSIVE_USED_AS_LIGHT;
            }
        }

        let base_written = self.vertex_buffer_written;

        let mut buffer_builder = BufferBuilder::new();
        let append_u32 = |off: u64| -> u32 {
            let total = base_written + off;
            assert!(
                total < u32::MAX as u64,
                "vertex_buffer offset {total} exceeds u32::MAX"
            );
            total as u32
        };
        let vertex_index_offset = append_u32(buffer_builder.append(mesh.indices.as_slice()));
        let vertex_core_offset = append_u32(buffer_builder.append(mesh.verts.as_slice()));
        let (vertex_uv_offset, mesh_flags) = if !mesh.uvs_packed.is_empty() {
            (append_u32(buffer_builder.append(mesh.uvs_packed.as_slice())), 1u32)
        } else {
            (append_u32(buffer_builder.append(mesh.uvs.as_slice())), 0u32)
        };
        let vertex_mat_offset = if mesh.material_ids.is_empty() {
            0
        } else {
            append_u32(buffer_builder.append(mesh.material_ids.as_slice()))
        };
        let vertex_aux_offset = if mesh.colors.is_empty() {
            0
        } else {
            append_u32(buffer_builder.append(mesh.colors.as_slice()))
        };
        let vertex_tangent_offset = if mesh.tangents.is_empty() {
            0
        } else {
            append_u32(buffer_builder.append(mesh.tangents.as_slice()))
        };
        let mat_data_offset = append_u32(buffer_builder.append(materials));

        let total_buffer_size = buffer_builder.current_offset();
        assert!(
            base_written + total_buffer_size <= STATIC_VERTEX_BUFFER_LIMIT as u64,
            "static vertex_buffer overflow: {} + {} > {}",
            base_written,
            total_buffer_size,
            STATIC_VERTEX_BUFFER_LIMIT
        );
        let mut vertex_buffer = self.vertex_buffer.lock();
        buffer_builder
            .upload(
                self.device.as_ref(),
                Arc::get_mut(&mut *vertex_buffer).expect("refs may not be retained"),
                self.vertex_buffer_written,
            )
            .map_err(|err| self.device.report_error(err))
            .unwrap();
        self.vertex_buffer_written += total_buffer_size;

        let mesh_buffer_dst = unsafe {
            let mut mesh_buffer = self.mesh_buffer.lock();
            let mesh_buffer = Arc::get_mut(&mut *mesh_buffer).expect("refs may not be retained");
            let mesh_buffer_dst =
                mesh_buffer.allocation.mapped_ptr().unwrap().as_ptr() as *mut GpuMesh;
            std::slice::from_raw_parts_mut(mesh_buffer_dst, MAX_GPU_MESHES)
        };

        if self.device.ray_tracing_enabled() {
            let base_da = vertex_buffer.device_address(&self.device);
            let vertex_buffer_da = base_da + vertex_core_offset as u64;
            let index_buffer_da = base_da + vertex_index_offset as u64;

            let blas = self
                .device
                .create_ray_tracing_bottom_acceleration(&RayTracingBottomAccelerationDesc {
                    geometries: vec![RayTracingGeometryDesc {
                        geometry_type: RayTracingGeometryType::Triangle,
                        vertex_buffer: vertex_buffer_da,
                        index_buffer: index_buffer_da,
                        vertex_format: vk::Format::R32G32B32_SFLOAT,
                        vertex_stride: size_of::<PackedVertex>(),
                        parts: vec![RayTracingGeometryPart {
                            index_count: mesh.indices.len(),
                            index_offset: 0,
                            max_vertex: mesh
                                .indices
                                .as_slice()
                                .iter()
                                .copied()
                                .max()
                                .expect("mesh must not be empty"),
                        }],
                    }],
                })
                .expect("blas");

            self.mesh_blas.push(Arc::new(blas));
        }

        mesh_buffer_dst[mesh_idx] = GpuMesh {
            vertex_core_offset,
            vertex_uv_offset,
            vertex_mat_offset,
            vertex_aux_offset,
            vertex_tangent_offset,
            mat_data_offset,
            index_offset: vertex_index_offset,
            flags: mesh_flags,
        };

        self.meshes.push(UploadedTriMesh {
            index_buffer_offset: vertex_index_offset as u64,
            index_count: mesh.indices.len() as _,
        });

        let mesh_lights = if opts.use_lights {
            let emissive_materials = mesh
                .materials
                .iter()
                .map(|mat| mat.emissive[0] > 0.0 || mat.emissive[1] > 0.0 || mat.emissive[2] > 0.0)
                .collect::<Vec<bool>>();

            let mut mesh_lights: Vec<TriangleLight> = Vec::new();
            for indices in mesh.indices.as_slice().chunks_exact(3) {
                let mat_idx = mesh.material_ids[indices[0] as usize] as usize;
                if !emissive_materials[mat_idx] {
                    continue;
                }

                let v0 = mesh.verts[indices[0] as usize].pos;
                let v1 = mesh.verts[indices[1] as usize].pos;
                let v2 = mesh.verts[indices[2] as usize].pos;
                let radiance = mesh.materials[mat_idx].emissive;

                mesh_lights.push(TriangleLight {
                    verts: [v0, v1, v2],
                    radiance,
                });
            }

            mesh_lights
        } else {
            Vec::new()
        };

        self.mesh_lights.push(MeshLightSet {
            lights: mesh_lights,
        });

        MeshHandle(mesh_idx)
    }

    /// Uploads a single `PackedTriMesh::Flat`'s vertex streams + textures ONCE into `vertex_buffer`,
    /// while partitioning its triangles into `sector_ranges` (`(tri_start, tri_count, max_vertex)`)
    /// with batched hardware BLASes and zero duplicated vertex or texture memory.
    pub fn add_mesh_sectored(
        &mut self,
        mesh: &'static PackedTriMesh::Flat,
        reordered_indices: &'static [u32],
        sector_ranges: &[(u32, u32, u32)],
        opts: AddMeshOptions,
    ) -> (Vec<MeshHandle>, u32) {
        assert!(
            self.meshes.len() + sector_ranges.len() < MAX_GPU_MESHES,
            "sector count {} exceeds MAX_GPU_MESHES {}",
            self.meshes.len() + sector_ranges.len(),
            MAX_GPU_MESHES
        );

        let mut unique_images: Vec<AssetRef<GpuImage::Flat>> = mesh.maps.as_slice().to_vec();
        unique_images.sort();
        unique_images.dedup();

        let missing_images: Vec<AssetRef<GpuImage::Flat>> = unique_images
            .iter()
            .copied()
            .filter(|a| !self.image_asset_cache.contains_key(&a.identity()))
            .collect();

        if !missing_images.is_empty() {
            let loaded_images = {
                let device = self.device.clone();
                easy_parallel::Parallel::new()
                    .each(missing_images.iter(), |&asset| {
                        load_gpu_image_asset(device, asset)
                    })
                    .run()
            };
            for (asset, img) in missing_images.into_iter().zip(loaded_images) {
                let handle = self.add_image(img);
                self.image_asset_cache.insert(asset.identity(), handle);
            }
        }

        let material_map_to_image: HashMap<AssetRef<GpuImage::Flat>, BindlessImageHandle> =
            unique_images
                .into_iter()
                .map(|a| (a, self.image_asset_cache[&a.identity()]))
                .collect();

        let mut materials = mesh.materials.as_slice().to_vec();
        {
            let mesh_map_gpu_ids: Vec<BindlessImageHandle> = mesh
                .maps
                .as_slice()
                .iter()
                .map(|map| material_map_to_image[map])
                .collect();
            for mat in &mut materials {
                for m in &mut mat.maps {
                    *m = mesh_map_gpu_ids[*m as usize].0;
                }
            }
        }
        if opts.use_lights {
            for mat in materials.iter_mut() {
                mat.flags |= MeshMaterialFlags::MESH_MATERIAL_FLAG_EMISSIVE_USED_AS_LIGHT;
            }
        }

        let base_written = (self.vertex_buffer_written + 15) & !15;
        self.vertex_buffer_written = base_written;

        let mut buffer_builder = BufferBuilder::new();
        let append_u32 = |off: u64| -> u32 {
            let total = base_written + off;
            assert!(
                total < u32::MAX as u64,
                "vertex_buffer offset {total} exceeds u32::MAX"
            );
            total as u32
        };

        let base_index_offset = append_u32(buffer_builder.append(reordered_indices));
        let vertex_core_offset = append_u32(buffer_builder.append(mesh.verts.as_slice()));
        let (vertex_uv_offset, mesh_flags) = if !mesh.uvs_packed.is_empty() {
            (append_u32(buffer_builder.append(mesh.uvs_packed.as_slice())), 1u32)
        } else {
            (append_u32(buffer_builder.append(mesh.uvs.as_slice())), 0u32)
        };
        let vertex_mat_offset = if mesh.material_ids.is_empty() || materials.len() <= 1 {
            0
        } else {
            append_u32(buffer_builder.append(mesh.material_ids.as_slice()))
        };
        let vertex_aux_offset = if mesh.colors.is_empty() {
            0
        } else {
            append_u32(buffer_builder.append(mesh.colors.as_slice()))
        };
        let vertex_tangent_offset = if mesh.tangents.is_empty() {
            0
        } else {
            append_u32(buffer_builder.append(mesh.tangents.as_slice()))
        };
        let mat_data_offset = append_u32(buffer_builder.append(materials));

        let total_buffer_size = buffer_builder.current_offset();
        assert!(
            base_written + total_buffer_size <= STATIC_VERTEX_BUFFER_LIMIT as u64,
            "static vertex_buffer overflow: {} + {} > {}",
            base_written,
            total_buffer_size,
            STATIC_VERTEX_BUFFER_LIMIT
        );

        let base_da = {
            let mut vertex_buffer = self.vertex_buffer.lock();
            buffer_builder
                .upload(
                    self.device.as_ref(),
                    Arc::get_mut(&mut *vertex_buffer).expect("refs may not be retained"),
                    self.vertex_buffer_written,
                )
                .map_err(|err| self.device.report_error(err))
                .unwrap();
            self.vertex_buffer_written += total_buffer_size;
            vertex_buffer.device_address(&self.device)
        };

        if self.device.ray_tracing_enabled() {
            let vertex_buffer_da = base_da + vertex_core_offset as u64;
            let blas_descs: Vec<RayTracingBottomAccelerationDesc> = sector_ranges
                .iter()
                .map(|&(tri_start, tri_count, max_vertex)| {
                    let sec_idx_offset = base_index_offset as u64 + (tri_start as u64) * 12;
                    RayTracingBottomAccelerationDesc {
                        geometries: vec![RayTracingGeometryDesc {
                            geometry_type: RayTracingGeometryType::Triangle,
                            vertex_buffer: vertex_buffer_da,
                            index_buffer: base_da + sec_idx_offset,
                            vertex_format: vk::Format::R32G32B32_SFLOAT,
                            vertex_stride: size_of::<PackedVertex>(),
                            parts: vec![RayTracingGeometryPart {
                                index_count: (tri_count as usize) * 3,
                                index_offset: 0,
                                max_vertex,
                            }],
                        }],
                    }
                })
                .collect();
            let built_blases = self
                .device
                .create_ray_tracing_bottom_accelerations_batched(&blas_descs)
                .expect("batched sector blas");
            for b in built_blases {
                self.mesh_blas.push(Arc::new(b));
            }
        }

        let mesh_buffer_dst = unsafe {
            let mut mesh_buffer = self.mesh_buffer.lock();
            let mesh_buffer = Arc::get_mut(&mut *mesh_buffer).expect("refs may not be retained");
            let mesh_buffer_dst =
                mesh_buffer.allocation.mapped_ptr().unwrap().as_ptr() as *mut GpuMesh;
            std::slice::from_raw_parts_mut(mesh_buffer_dst, MAX_GPU_MESHES)
        };

        let mut handles = Vec::with_capacity(sector_ranges.len());
        for &(tri_start, tri_count, _) in sector_ranges {
            let mesh_idx = self.meshes.len();
            let sec_index_offset = base_index_offset + tri_start * 12;
            mesh_buffer_dst[mesh_idx] = GpuMesh {
                vertex_core_offset,
                vertex_uv_offset,
                vertex_mat_offset,
                vertex_aux_offset,
                vertex_tangent_offset,
                mat_data_offset,
                index_offset: sec_index_offset,
                flags: mesh_flags,
            };
            self.meshes.push(UploadedTriMesh {
                index_buffer_offset: sec_index_offset as u64,
                index_count: tri_count * 3,
            });
            self.mesh_lights.push(MeshLightSet { lights: Vec::new() });
            handles.push(MeshHandle(mesh_idx));
        }

        (handles, mat_data_offset)
    }

    pub fn has_clas_nv(&self) -> bool {
        self.device.clas_ext.is_some()
    }

    pub fn ensure_dynamic_megageo_slot(&mut self) -> anyhow::Result<(MeshHandle, InstanceHandle)> {
        if let (Some(mh), Some(ih)) = (self.megageo_mesh_handle, self.megageo_inst_handle) {
            return Ok((mh, ih));
        }
        const MAX_CLUSTERS: u32 = 16_384;
        const STAGING_CAP: usize = 64 * 1024 * 1024;
        let pool = self
            .device
            .create_cluster_acceleration_pool_nv(MAX_CLUSTERS)?
            .ok_or_else(|| anyhow::anyhow!("VK_NV_cluster_acceleration_structure not available"))?;
        let slot = pool.blas_address_slot.clone();
        let dyn_blas = self.device.create_dynamic_blas_handle(slot)?;

        let staging = self.device.create_buffer(
            BufferDesc::new_cpu_to_gpu(STAGING_CAP, vk::BufferUsageFlags::TRANSFER_SRC),
            "Dynamic MegaGeo staging buffer",
            None,
        )?;

        let mesh_idx = self.meshes.len();
        assert!(mesh_idx < MAX_GPU_MESHES);
        self.mesh_blas.push(Arc::new(dyn_blas));
        self.meshes.push(UploadedTriMesh {
            index_buffer_offset: DYNAMIC_MEGAGEO_OFFSET as u64,
            index_count: 0,
        });
        self.mesh_lights.push(MeshLightSet { lights: Vec::new() });

        let mh = MeshHandle(mesh_idx);
        let hidden_tf = Affine3A::from_scale_rotation_translation(
            Vec3::splat(0.0001),
            glam::Quat::IDENTITY,
            Vec3::new(0.0, -10000.0, 0.0),
        );
        let ih = self.add_instance(mh, hidden_tf);

        self.clas_pool = Some(Mutex::new(pool));
        self.megageo_staging_buf = Some(Mutex::new(staging));
        self.megageo_mesh_handle = Some(mh);
        self.megageo_inst_handle = Some(ih);
        Ok((mh, ih))
    }

    pub fn hide_dynamic_megageo(&mut self) {
        if let Some(ref pool) = self.clas_pool {
            pool.lock()
                .blas_address_slot
                .store(0, std::sync::atomic::Ordering::Release);
        }
        if let Some(mh) = self.megageo_mesh_handle {
            self.meshes[mh.0].index_count = 0;
        }
        if let Some(ih) = self.megageo_inst_handle {
            let hidden_tf = Affine3A::from_scale_rotation_translation(
                Vec3::splat(0.0001),
                glam::Quat::IDENTITY,
                Vec3::new(0.0, -10000.0, 0.0),
            );
            self.set_instance_transform(ih, hidden_tf);
        }
    }

    /// Uploads dynamic micropolygon streams into the reserved `DYNAMIC_MEGAGEO_OFFSET` ring slot
    /// and builds the hardware `VK_NV_cluster_acceleration_structure` CLAS + Cluster BLAS in a
    /// single setup command buffer submission (zero per-frame allocations or leaks).
    #[allow(clippy::too_many_arguments)]
    pub fn update_dynamic_megageo_clas(
        &mut self,
        indices_padded_64: &[u32],
        verts: &[PackedVertex],
        uvs_f32: &[[f32; 2]],
        colors_rgba8: &[u32],
        mat_data_offset: u32,
        clusters: &[ClasClusterSliceDesc],
        local_indices_u8: &[u8],
    ) -> anyhow::Result<u64> {
        let (mh, ih) = self.ensure_dynamic_megageo_slot()?;
        if clusters.is_empty() || verts.is_empty() || indices_padded_64.is_empty() {
            self.hide_dynamic_megageo();
            return Ok(0);
        }

        let align16 = |x: usize| (x + 15) & !15;
        let idx_bytes = indices_padded_64.len() * 4;
        let vert_bytes = verts.len() * size_of::<PackedVertex>();
        let uv_bytes = uvs_f32.len() * 8;
        let col_bytes = colors_rgba8.len() * 4;

        let off_idx = 0usize;
        let off_vert = align16(off_idx + idx_bytes);
        let off_uv = align16(off_vert + vert_bytes);
        let off_col = align16(off_uv + uv_bytes);
        let total_bytes = align16(off_col + col_bytes);

        let mut staging_guard = self.megageo_staging_buf.as_ref().unwrap().lock();
        if total_bytes > staging_guard.desc.size {
            anyhow::bail!(
                "Dynamic MegaGeo payload {} bytes exceeds staging capacity {} bytes",
                total_bytes,
                staging_guard.desc.size
            );
        }
        assert!(total_bytes <= DYNAMIC_MEGAGEO_CAPACITY);

        unsafe {
            let dst = staging_guard.allocation.mapped_slice_mut().unwrap();
            std::ptr::copy_nonoverlapping(
                indices_padded_64.as_ptr() as *const u8,
                dst.as_mut_ptr().add(off_idx),
                idx_bytes,
            );
            std::ptr::copy_nonoverlapping(
                verts.as_ptr() as *const u8,
                dst.as_mut_ptr().add(off_vert),
                vert_bytes,
            );
            std::ptr::copy_nonoverlapping(
                uvs_f32.as_ptr() as *const u8,
                dst.as_mut_ptr().add(off_uv),
                uv_bytes,
            );
            std::ptr::copy_nonoverlapping(
                colors_rgba8.as_ptr() as *const u8,
                dst.as_mut_ptr().add(off_col),
                col_bytes,
            );
        }

        let base_dyn = DYNAMIC_MEGAGEO_OFFSET as u32;
        let vertex_index_offset = base_dyn + off_idx as u32;
        let vertex_core_offset = base_dyn + off_vert as u32;
        let vertex_uv_offset = base_dyn + off_uv as u32;
        let vertex_aux_offset = base_dyn + off_col as u32;

        let (vb_raw, vb_base_da) = {
            let vb = self.vertex_buffer.lock();
            (vb.raw, vb.device_address(&self.device))
        };
        let staging_raw = staging_guard.raw;

        let mut pool_guard = self.clas_pool.as_ref().unwrap().lock();
        let blas_addr = unsafe {
            self.device.with_setup_cb(|cb| {
                self.device.raw.cmd_copy_buffer(
                    cb,
                    staging_raw,
                    vb_raw,
                    &[vk::BufferCopy::builder()
                        .src_offset(0)
                        .dst_offset(DYNAMIC_MEGAGEO_OFFSET as u64)
                        .size(total_bytes as u64)
                        .build()],
                );
                self.device.raw.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR
                        | vk::PipelineStageFlags::VERTEX_INPUT
                        | vk::PipelineStageFlags::VERTEX_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::builder()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                                | vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::INDEX_READ,
                        )
                        .build()],
                    &[],
                    &[],
                );
                pool_guard.record_build(
                    &self.device,
                    cb,
                    vb_base_da + vertex_core_offset as u64,
                    size_of::<PackedVertex>() as u16,
                    clusters,
                    local_indices_u8,
                );
            })?;
            pool_guard.commit_built_blas_address()
        };
        drop(pool_guard);
        drop(staging_guard);

        unsafe {
            let mut mesh_buffer = self.mesh_buffer.lock();
            let mesh_buffer = Arc::get_mut(&mut *mesh_buffer).expect("refs may not be retained");
            let mesh_buffer_dst =
                mesh_buffer.allocation.mapped_ptr().unwrap().as_ptr() as *mut GpuMesh;
            let slice = std::slice::from_raw_parts_mut(mesh_buffer_dst, MAX_GPU_MESHES);
            slice[mh.0] = GpuMesh {
                vertex_core_offset,
                vertex_uv_offset,
                vertex_mat_offset: 0,
                vertex_aux_offset,
                vertex_tangent_offset: 0,
                mat_data_offset,
                index_offset: vertex_index_offset,
                flags: 0, // f32x2 UVs
            };
        }

        self.meshes[mh.0] = UploadedTriMesh {
            index_buffer_offset: vertex_index_offset as u64,
            index_count: indices_padded_64.len() as u32,
        };
        self.set_instance_transform(ih, Affine3A::IDENTITY);
        Ok(blas_addr)
    }

    pub fn add_instance(&mut self, mesh: MeshHandle, transform: Affine3A) -> InstanceHandle {
        let handle = self.next_instance_handle;
        self.next_instance_handle += 1;
        let handle = InstanceHandle(handle);

        let index = self.instances.len();

        self.instances.push(MeshInstance {
            transform,
            prev_transform: transform,
            mesh,
            dynamic_parameters: InstanceDynamicParameters::default(),
        });
        self.instance_handles.push(handle);

        assert_eq!(self.instances.len(), self.instance_handles.len());

        self.instance_handle_to_index.insert(handle, index);

        handle
    }

    pub fn remove_instance(&mut self, inst: InstanceHandle) {
        let index = self
            .instance_handle_to_index
            .remove(&inst)
            .expect("no such instance");
        self.instances.swap_remove(index);
        self.instance_handles.swap_remove(index);

        // A new instance could have been moved into this slot in the vec.
        // Make sure `instance_handle_to_index` reflects this.
        if let Some(new_handle) = self.instance_handles.get(index).copied() {
            self.instance_handle_to_index.insert(new_handle, index);
        }
    }

    pub fn set_instance_transform(&mut self, inst: InstanceHandle, transform: Affine3A) {
        let index = self.instance_handle_to_index[&inst];
        self.instances[index].transform = transform;
    }

    pub fn get_instance_dynamic_parameters(
        &self,
        inst: InstanceHandle,
    ) -> &InstanceDynamicParameters {
        let index = self.instance_handle_to_index[&inst];
        &self.instances[index].dynamic_parameters
    }

    pub fn get_instance_dynamic_parameters_mut(
        &mut self,
        inst: InstanceHandle,
    ) -> &mut InstanceDynamicParameters {
        let index = self.instance_handle_to_index[&inst];
        &mut self.instances[index].dynamic_parameters
    }

    pub(crate) fn build_ray_tracing_top_level_acceleration(&mut self) {
        let tlas = self
            .device
            .create_ray_tracing_top_acceleration(
                &RayTracingTopAccelerationDesc {
                    //instances: self.mesh_blas.iter().collect::<Vec<_>>(),
                    instances: self
                        .instances
                        .iter()
                        .map(|inst| RayTracingInstanceDesc {
                            blas: self.mesh_blas[inst.mesh.0].clone(),
                            transformation: inst.transform,
                            mesh_index: inst.mesh.0 as u32,
                        })
                        .collect::<Vec<_>>(),
                    preallocate_bytes: TLAS_PREALLOCATE_BYTES,
                },
                &self.accel_scratch,
            )
            .expect("tlas");

        self.tlas = Some(Arc::new(tlas));
    }

    #[allow(dead_code)]
    pub fn reset_frame_idx(&mut self) {
        self.frame_idx = 0;
    }

    pub(super) fn prepare_top_level_acceleration(
        &mut self,
        rg: &mut rg::TemporalRenderGraph,
    ) -> rg::Handle<RayTracingAcceleration> {
        let mut tlas = rg.import(
            self.tlas.as_ref().unwrap().clone(),
            vk_sync::AccessType::AnyShaderReadOther,
        );

        let instances = self
            .instances
            .iter()
            .map(|inst| RayTracingInstanceDesc {
                blas: self.mesh_blas[inst.mesh.0].clone(),
                transformation: inst.transform,
                mesh_index: inst.mesh.0 as u32,
            })
            .collect::<Vec<_>>();

        let mut pass = rg.add_pass("rebuild tlas");
        let tlas_ref = pass.write(&mut tlas, AccessType::TransferWrite);

        let accel_scratch = self.accel_scratch.clone();

        pass.render(move |api| {
            //let device = &api.device().raw;
            let resources = &mut api.resources;
            let instance_buffer_address = resources
                .execution_params
                .device
                .fill_ray_tracing_instance_buffer(resources.dynamic_constants, &instances);
            let tlas = api.resources.rt_acceleration(tlas_ref);

            let cb = api.cb;
            api.device().rebuild_ray_tracing_top_acceleration(
                cb.raw,
                instance_buffer_address,
                instances.len(),
                tlas,
                &accel_scratch,
            );

            Ok(())
        });

        tlas
    }

    fn store_prev_mesh_transforms(&mut self) {
        for inst in &mut self.instances {
            inst.prev_transform = inst.transform;
        }
    }

    fn update_pre_exposure(&mut self) {
        let dt = 1.0 / 60.0; // TODO

        self.dynamic_exposure.update(-self.post.image_log2_lum, dt);
        let ev_mult = (self.ev_shift + self.dynamic_exposure.ev_smoothed()).exp2();

        let exposure_state = &mut self.exposure_state[self.render_mode as usize];

        exposure_state.pre_mult_prev = exposure_state.pre_mult;

        match self.render_mode {
            RenderMode::Standard => {
                // Smoothly blend the pre-exposure.
                // TODO: Ensure we correctly use the previous frame's pre-mult in temporal shaders,
                // and then nuke/speed-up this blending.
                exposure_state.pre_mult = exposure_state.pre_mult * 0.9 + ev_mult * 0.1;

                // Put the rest in post-exposure.
                exposure_state.post_mult = ev_mult / exposure_state.pre_mult;
            }
            RenderMode::Reference => {
                // The path tracer doesn't need pre-exposure.

                exposure_state.pre_mult = 1.0;
                exposure_state.post_mult = ev_mult;
            }
        }

        exposure_state.pre_mult_delta = exposure_state.pre_mult / exposure_state.pre_mult_prev;
    }

    pub fn exposure_state(&self) -> ExposureState {
        self.exposure_state[self.render_mode as usize]
    }

    pub fn prepare_render_graph(
        &mut self,
        rg: &mut rg::TemporalRenderGraph,
        frame_desc: &WorldFrameDesc,
    ) -> rg::Handle<Image> {
        self.update_pre_exposure();

        rg.predefined_descriptor_set_layouts.insert(
            1,
            rg::PredefinedDescriptorSet {
                bindings: BINDLESS_DESCRIPTOR_SET_LAYOUT.clone(),
            },
        );

        for image_lut in self.image_luts.iter_mut() {
            image_lut.compute_if_needed(rg);
        }

        match self.render_mode {
            RenderMode::Standard => {
                if USE_TAA_JITTER {
                    self.taa.current_supersample_offset = self.supersample_offsets
                        [self.frame_idx as usize % self.supersample_offsets.len()];
                } else {
                    self.taa.current_supersample_offset = Vec2::ZERO;
                }

                #[cfg(feature = "dlss")]
                {
                    self.dlss.current_supersample_offset = self.taa.current_supersample_offset;
                }

                self.prepare_render_graph_standard(rg, frame_desc)
            }
            RenderMode::Reference => {
                self.taa.current_supersample_offset = Vec2::ZERO;

                #[cfg(feature = "dlss")]
                {
                    self.dlss.current_supersample_offset = self.taa.current_supersample_offset;
                }

                self.prepare_render_graph_reference(rg, frame_desc)
            }
        }
    }

    pub fn prepare_frame_constants(
        &mut self,
        dynamic_constants: &mut DynamicConstants,
        frame_desc: &WorldFrameDesc,
        delta_time_seconds: f32,
    ) -> FrameConstantsLayout {
        let mut view_constants = ViewConstants::builder(
            frame_desc.camera_matrices,
            self.prev_camera_matrices
                .unwrap_or(frame_desc.camera_matrices),
            frame_desc.render_extent,
        )
        .build();

        // Re-shuffle the jitter sequence if we've just used it up
        /*if 0 == self.frame_idx % self.samples.len() as u32 && self.frame_idx > 0 {
            use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
            let mut rng = SmallRng::seed_from_u64(self.frame_idx as u64);

            let prev_sample = self.samples.last().copied();
            loop {
                // Will most likely shuffle only once. Re-shuffles if the first sample
                // in the new sequence is the same as the last sample in the last.
                self.samples.shuffle(&mut rng);
                if self.samples.first().copied() != prev_sample {
                    break;
                }
            }
        }*/

        view_constants.set_pixel_offset(
            self.taa.current_supersample_offset,
            frame_desc.render_extent.into(),
        );

        let triangle_lights: Vec<TriangleLight> = self
            .instances
            .iter()
            .flat_map(|inst| {
                let (_scale, rotation, translation) =
                    inst.transform.to_scale_rotation_translation();
                let inst_position = translation;
                let inst_rotation = rotation;

                let emissive_multiplier = Vec3::splat(inst.dynamic_parameters.emissive_multiplier);

                self.mesh_lights[inst.mesh.0]
                    .lights
                    .iter()
                    .map(move |light: &TriangleLight| {
                        light
                            .transform(inst_position, inst_rotation)
                            .scale_radiance(emissive_multiplier)
                    })
            })
            .collect();

        // Initialize constants for the maximum allowed cascade count, even if we're not using them,
        // so that we don't need to change the layout of frame constants up to this limit.
        let mut ircache_cascades: [IrcacheCascadeConstants; IRCACHE_CASCADE_COUNT] =
            Default::default();

        self.ircache
            .update_eye_position(view_constants.eye_position());

        // Actually set the cascade constants we're using
        for (i, c) in self.ircache.constants().iter().copied().enumerate() {
            ircache_cascades[i] = c;
        }

        let real_sun_angular_radius = 0.53f32.to_radians() * 0.5;

        let globals_offset = dynamic_constants.push(&FrameConstants {
            view_constants,
            sun_direction: frame_desc.sun_direction.extend(0.0),
            frame_index: self.frame_idx,
            delta_time_seconds,
            sun_angular_radius_cos: (self.sun_size_multiplier * real_sun_angular_radius).cos(),

            sun_color_multiplier: self.sun_color_multiplier.extend(0.0),
            sky_ambient: self.sky_ambient.extend(0.0),
            triangle_light_count: triangle_lights.len() as _,

            pre_exposure: self.exposure_state().pre_mult,
            pre_exposure_prev: self.exposure_state().pre_mult_prev,
            pre_exposure_delta: self.exposure_state().pre_mult_delta,
            pad0: 0.0,

            render_overrides: RenderOverrides {
                tex_lod_bias: self.tex_lod_bias,
                albedo_mult: self.albedo_mult,
                ..self.render_overrides
            },

            ircache_grid_center: self.ircache.grid_center().extend(1.0),
            ircache_cascades,
        });

        let instance_dynamic_parameters_offset = dynamic_constants
            .push_from_iter(self.instances.iter().map(|inst| inst.dynamic_parameters));

        let triangle_lights_offset: u32 =
            dynamic_constants.push_from_iter(triangle_lights.into_iter());

        self.prev_camera_matrices = Some(frame_desc.camera_matrices);

        rg::renderer::FrameConstantsLayout {
            globals_offset,
            instance_dynamic_parameters_offset,
            triangle_lights_offset,
        }
    }

    pub fn retire_frame(&mut self) {
        self.frame_idx = self.frame_idx.overflowing_add(1).0;
        self.store_prev_mesh_transforms();
    }
}

fn radical_inverse(mut n: u32, base: u32) -> f32 {
    let mut val = 0.0f32;
    let inv_base = 1.0f32 / base as f32;
    let mut inv_bi = inv_base;

    while n > 0 {
        let d_i = n % base;
        val += d_i as f32 * inv_bi;
        n = (n as f32 * inv_base) as u32;
        inv_bi *= inv_base;
    }

    val
}
