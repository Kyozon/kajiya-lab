use std::sync::Arc;

use crate::{dynamic_constants::DynamicConstants, BackendError, MAX_DESCRIPTOR_SETS};

use super::{
    device::Device,
    shader::{
        merge_shader_stage_layouts, DescriptorSetLayoutOpts, PipelineShader, ShaderPipelineCommon,
        ShaderPipelineStage,
    },
};
use ash::vk;
use byte_slice_cast::AsSliceOf;
use bytes::Bytes;
use glam::Affine3A;
use parking_lot::Mutex;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RayTracingGeometryType {
    Triangle = 0,
    BoundingBox = 1,
}

#[derive(Clone, Copy, Debug)]
pub struct RayTracingGeometryPart {
    pub index_count: usize,
    pub index_offset: usize, // offset into the index buffer in bytes
    pub max_vertex: u32, // the highest index of a vertex that will be addressed by a build command using this structure
}

#[derive(Clone, Debug)]
pub struct RayTracingGeometryDesc {
    pub geometry_type: RayTracingGeometryType,
    pub vertex_buffer: vk::DeviceAddress,
    pub index_buffer: vk::DeviceAddress,
    pub vertex_format: vk::Format,
    pub vertex_stride: usize,
    pub parts: Vec<RayTracingGeometryPart>,
}

#[derive(Clone)]
pub struct RayTracingInstanceDesc {
    pub blas: Arc<RayTracingAcceleration>,
    pub transformation: Affine3A,
    pub mesh_index: u32,
}

#[derive(Clone)]
pub struct RayTracingTopAccelerationDesc {
    pub instances: Vec<RayTracingInstanceDesc>,
    pub preallocate_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct RayTracingBottomAccelerationDesc {
    pub geometries: Vec<RayTracingGeometryDesc>,
}

#[derive(Clone, Debug)]
pub struct RayTracingShaderTableDesc {
    pub raygen_entry_count: u32,
    pub hit_entry_count: u32,
    pub miss_entry_count: u32,
}

pub struct RayTracingAcceleration {
    pub raw: vk::AccelerationStructureKHR,
    pub dynamic_address: Option<Arc<std::sync::atomic::AtomicU64>>,
    backing_buffer: super::buffer::Buffer,
}

#[derive(Clone)]
pub struct RayTracingAccelerationScratchBuffer {
    buffer: Arc<Mutex<super::buffer::Buffer>>,
}

const RT_TLAS_SCRATCH_BUFFER_SIZE: usize = 8 * 1024 * 1024;

// =============================================================================
// VK_NV_cluster_acceleration_structure (NVIDIA RTX Mega Geometry) FFI & Pool
// =============================================================================

pub const VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV: u32 = 1;
pub const VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV: u32 = 2;
pub const VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV: u32 = 0;
pub const VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV: u32 = 0x0000_0004;
pub const VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV: u32 = 0x0000_0001;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkClusterAccelerationStructureClustersBottomLevelInputNV {
    pub s_type: vk::StructureType,
    pub p_next: *const std::ffi::c_void,
    pub max_total_cluster_count: u32,
    pub max_cluster_count_per_acceleration_structure: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkClusterAccelerationStructureTriangleClusterInputNV {
    pub s_type: vk::StructureType,
    pub p_next: *const std::ffi::c_void,
    pub vertex_format: vk::Format,
    pub max_geometry_index_value: u32,
    pub max_cluster_unique_geometry_count: u32,
    pub max_cluster_triangle_count: u32,
    pub max_cluster_vertex_count: u32,
    pub max_total_triangle_count: u32,
    pub max_total_vertex_count: u32,
    pub min_position_truncate_bit_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union VkClusterAccelerationStructureOpInputNV {
    pub p_clusters_bottom_level: *const VkClusterAccelerationStructureClustersBottomLevelInputNV,
    pub p_triangle_clusters: *const VkClusterAccelerationStructureTriangleClusterInputNV,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkClusterAccelerationStructureInputInfoNV {
    pub s_type: vk::StructureType,
    pub p_next: *const std::ffi::c_void,
    pub max_acceleration_structure_count: u32,
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    pub op_type: u32,
    pub op_mode: u32,
    pub op_input: VkClusterAccelerationStructureOpInputNV,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkClusterAccelerationStructureCommandsInfoNV {
    pub s_type: vk::StructureType,
    pub p_next: *const std::ffi::c_void,
    pub input: VkClusterAccelerationStructureInputInfoNV,
    pub dst_implicit_data: vk::DeviceAddress,
    pub scratch_data: vk::DeviceAddress,
    pub dst_addresses_array: vk::StridedDeviceAddressRegionKHR,
    pub dst_sizes_array: vk::StridedDeviceAddressRegionKHR,
    pub src_infos_array: vk::StridedDeviceAddressRegionKHR,
    pub src_infos_count: vk::DeviceAddress,
    pub address_resolution_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV {
    pub cluster_references_count: u32,
    pub cluster_references_stride: u32,
    pub cluster_references: vk::DeviceAddress,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkClusterAccelerationStructureBuildTriangleClusterInfoNV {
    pub cluster_id: u32,
    pub cluster_flags: u32,
    pub counts_and_types: u32,
    pub base_geometry_index_and_flags: u32,
    pub index_buffer_stride: u16,
    pub vertex_buffer_stride: u16,
    pub geometry_index_and_flags_buffer_stride: u16,
    pub opacity_micromap_index_buffer_stride: u16,
    pub index_buffer: vk::DeviceAddress,
    pub vertex_buffer: vk::DeviceAddress,
    pub geometry_index_and_flags_buffer: vk::DeviceAddress,
    pub opacity_micromap_array: vk::DeviceAddress,
    pub opacity_micromap_index_buffer: vk::DeviceAddress,
}

impl VkClusterAccelerationStructureBuildTriangleClusterInfoNV {
    #[inline(always)]
    pub fn new_u8_opaque(
        cluster_id: u32,
        triangle_count: u32,
        vertex_count: u32,
        index_buffer: vk::DeviceAddress,
        vertex_buffer: vk::DeviceAddress,
        vertex_stride: u16,
    ) -> Self {
        debug_assert!(triangle_count >= 1 && triangle_count <= 256);
        debug_assert!(vertex_count >= 3 && vertex_count <= 256);
        let counts_and_types = (triangle_count & 0x1ff)
            | ((vertex_count & 0x1ff) << 9)
            | (VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV << 24);
        let base_geometry_index_and_flags =
            VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV << 29;
        Self {
            cluster_id,
            cluster_flags: 0,
            counts_and_types,
            base_geometry_index_and_flags,
            index_buffer_stride: 1,
            vertex_buffer_stride: vertex_stride,
            geometry_index_and_flags_buffer_stride: 0,
            opacity_micromap_index_buffer_stride: 0,
            index_buffer,
            vertex_buffer,
            geometry_index_and_flags_buffer: 0,
            opacity_micromap_array: 0,
            opacity_micromap_index_buffer: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV {
    pub s_type: vk::StructureType,
    pub p_next: *const std::ffi::c_void,
    pub allow_cluster_acceleration_structure: vk::Bool32,
}

const _: () = {
    assert!(std::mem::size_of::<VkClusterAccelerationStructureClustersBottomLevelInputNV>() == 24);
    assert!(std::mem::size_of::<VkClusterAccelerationStructureTriangleClusterInputNV>() == 48);
    assert!(std::mem::size_of::<VkClusterAccelerationStructureInputInfoNV>() == 40);
    assert!(std::mem::size_of::<VkClusterAccelerationStructureCommandsInfoNV>() == 160);
    assert!(
        std::mem::size_of::<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV>() == 16
    );
    assert!(
        std::mem::size_of::<VkClusterAccelerationStructureBuildTriangleClusterInfoNV>() == 64
    );
    assert!(
        std::mem::size_of::<VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV>() == 24
    );
};

#[derive(Clone, Copy)]
pub struct ClasClusterSliceDesc {
    pub triangle_count: u32,
    pub vertex_count: u32,
    pub first_vertex: u32,
}

pub struct ClusterAccelerationPoolNV {
    pub max_clusters: u32,
    local_idx_buf: super::buffer::Buffer,
    src_cluster_infos_buf: super::buffer::Buffer,
    clas_implicit_buf: super::buffer::Buffer,
    clas_addrs_buf: super::buffer::Buffer,
    blas_implicit_buf: super::buffer::Buffer,
    blas_dst_addr_buf: super::buffer::Buffer,
    meta_buf: super::buffer::Buffer,
    scratch_buf: super::buffer::Buffer,
    pub blas_address_slot: Arc<std::sync::atomic::AtomicU64>,
}

impl Device {
    // kajiya-lab scratch growth also covers the initial TLAS build.
    // Drain submitted uses before retiring the old allocation.
    fn ensure_tlas_scratch(&self, buffer: &mut super::buffer::Buffer, size: usize)
        -> Result<(), BackendError> {
        if size > buffer.desc.size {
            unsafe { self.raw.device_wait_idle()?; }
            let replacement = self.create_buffer(
                super::buffer::BufferDesc::new_gpu_only(
                    size, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                ).alignment(256),
                "Acceleration structure scratch buffer", None,
            )?;
            self.immediate_destroy_buffer(std::mem::replace(buffer, replacement));
        }
        Ok(())
    }

    pub fn create_ray_tracing_acceleration_scratch_buffer(
        &self,
    ) -> Result<RayTracingAccelerationScratchBuffer, BackendError> {
        let buffer = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only(
                RT_TLAS_SCRATCH_BUFFER_SIZE,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            ),
            "Acceleration structure scratch buffer",
            None,
        )?;

        Ok(RayTracingAccelerationScratchBuffer {
            buffer: Arc::new(Mutex::new(buffer)),
        })
    }

    pub fn create_ray_tracing_bottom_acceleration(
        &self,
        desc: &RayTracingBottomAccelerationDesc,
    ) -> Result<RayTracingAcceleration, BackendError> {
        //log::trace!("Creating ray tracing bottom acceleration: {:?}", desc);

        let geometries: Result<Vec<ash::vk::AccelerationStructureGeometryKHR>, BackendError> = desc
            .geometries
            .iter()
            .map(
                |desc| -> Result<ash::vk::AccelerationStructureGeometryKHR, BackendError> {
                    let part: RayTracingGeometryPart = desc.parts[0];

                    let geometry = ash::vk::AccelerationStructureGeometryKHR::builder()
                        .geometry_type(ash::vk::GeometryTypeKHR::TRIANGLES)
                        .geometry(ash::vk::AccelerationStructureGeometryDataKHR {
                            triangles:
                                ash::vk::AccelerationStructureGeometryTrianglesDataKHR::builder()
                                    .vertex_data(ash::vk::DeviceOrHostAddressConstKHR {
                                        device_address: desc.vertex_buffer,
                                    })
                                    .vertex_stride(desc.vertex_stride as _)
                                    .max_vertex(part.max_vertex)
                                    .vertex_format(desc.vertex_format)
                                    .index_data(ash::vk::DeviceOrHostAddressConstKHR {
                                        device_address: desc.index_buffer,
                                    })
                                    .index_type(ash::vk::IndexType::UINT32) // TODO
                                    .build(),
                        })
                        .flags(ash::vk::GeometryFlagsKHR::OPAQUE)
                        .build();

                    Ok(geometry)
                },
            )
            .collect();
        let geometries = geometries?;

        let build_range_infos: Vec<ash::vk::AccelerationStructureBuildRangeInfoKHR> = desc
            .geometries
            .iter()
            .map(|desc| {
                ash::vk::AccelerationStructureBuildRangeInfoKHR::builder()
                    .primitive_count(desc.parts[0].index_count as u32 / 3)
                    .build()
            })
            .collect();

        let geometry_info = ash::vk::AccelerationStructureBuildGeometryInfoKHR::builder()
            .ty(ash::vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(ash::vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(geometries.as_slice())
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .build();

        let max_primitive_counts: Vec<_> = desc
            .geometries
            .iter()
            .map(|desc| desc.parts[0].index_count as u32 / 3)
            .collect();

        // Create bottom-level acceleration structure

        let preallocate_bytes = 0;
        self.create_ray_tracing_acceleration(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            geometry_info,
            &build_range_infos,
            &max_primitive_counts,
            preallocate_bytes,
            None,
        )
    }

    pub fn create_ray_tracing_top_acceleration(
        &self,
        desc: &RayTracingTopAccelerationDesc,
        scratch_buffer: &RayTracingAccelerationScratchBuffer,
    ) -> Result<RayTracingAcceleration, BackendError> {
        //log::trace!("Creating ray tracing top acceleration: {:?}", desc);

        // Create instance buffer

        let instances: Vec<GeometryInstance> = desc
            .instances
            .iter()
            .map(|desc| {
                let hidden = desc.transformation.translation.y < -5000.0;
                let blas_address = if hidden {
                    0
                } else if let Some(ref dyn_addr) = desc.blas.dynamic_address {
                    dyn_addr.load(std::sync::atomic::Ordering::Acquire)
                } else {
                    unsafe {
                        self.acceleration_structure_ext
                            .get_acceleration_structure_device_address(
                                &ash::vk::AccelerationStructureDeviceAddressInfoKHR::builder()
                                    .acceleration_structure(desc.blas.raw)
                                    .build(),
                            )
                    }
                };

                let transform = [
                    desc.transformation.x_axis.x,
                    desc.transformation.y_axis.x,
                    desc.transformation.z_axis.x,
                    desc.transformation.translation.x,
                    desc.transformation.x_axis.y,
                    desc.transformation.y_axis.y,
                    desc.transformation.z_axis.y,
                    desc.transformation.translation.y,
                    desc.transformation.x_axis.z,
                    desc.transformation.y_axis.z,
                    desc.transformation.z_axis.z,
                    desc.transformation.translation.z,
                ];

                GeometryInstance::new(
                    transform,
                    desc.mesh_index, /* instance id */
                    if blas_address == 0 { 0x00 } else { 0xff },
                    0,
                    /*ash::vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                    | */
                    ash::vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE,
                    blas_address,
                )
            })
            .collect();

        let instance_buffer_size = std::mem::size_of::<GeometryInstance>() * instances.len().max(1);
        let instance_buffer = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only(
                instance_buffer_size,
                ash::vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | ash::vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            ),
            "TLAS instance buffer",
            unsafe {
                (!instances.is_empty()).then(|| {
                    std::slice::from_raw_parts(
                        instances.as_ptr() as *const u8,
                        instance_buffer_size,
                    )
                })
            },
        )?;

        let instance_buffer_address = instance_buffer.device_address(self);

        let geometry = ash::vk::AccelerationStructureGeometryKHR::builder()
            .geometry_type(ash::vk::GeometryTypeKHR::INSTANCES)
            .geometry(ash::vk::AccelerationStructureGeometryDataKHR {
                instances: ash::vk::AccelerationStructureGeometryInstancesDataKHR::builder()
                    .data(ash::vk::DeviceOrHostAddressConstKHR {
                        device_address: instance_buffer_address,
                    })
                    .build(),
            })
            .build();

        let build_range_infos = vec![ash::vk::AccelerationStructureBuildRangeInfoKHR::builder()
            .primitive_count(instances.len() as _)
            .build()];

        let geometry_info = ash::vk::AccelerationStructureBuildGeometryInfoKHR::builder()
            .ty(ash::vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(ash::vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(std::slice::from_ref(&geometry))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .build();

        let max_primitive_counts = [instances.len() as u32];

        // Create top-level acceleration structure

        self.create_ray_tracing_acceleration(
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            geometry_info,
            &build_range_infos,
            &max_primitive_counts,
            desc.preallocate_bytes,
            Some(scratch_buffer),
        )
    }

    fn create_ray_tracing_acceleration(
        &self,
        ty: vk::AccelerationStructureTypeKHR,
        mut geometry_info: vk::AccelerationStructureBuildGeometryInfoKHR,
        build_range_infos: &[vk::AccelerationStructureBuildRangeInfoKHR],
        max_primitive_counts: &[u32],
        preallocate_bytes: usize,
        scratch_buffer: Option<&RayTracingAccelerationScratchBuffer>,
    ) -> Result<RayTracingAcceleration, BackendError> {
        let memory_requirements = unsafe {
            self.acceleration_structure_ext
                .get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &geometry_info,
                    max_primitive_counts,
                )
        };

        log::info!(
            "Acceleration structure size: {}, scratch size: {}",
            memory_requirements.acceleration_structure_size,
            memory_requirements.build_scratch_size
        );

        let backing_buffer_size: usize =
            preallocate_bytes.max(memory_requirements.acceleration_structure_size as usize);

        let accel_buffer = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only(
                backing_buffer_size,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            ),
            "Acceleration structure buffer",
            None,
        )?;

        let accel_info = ash::vk::AccelerationStructureCreateInfoKHR::builder()
            .ty(ty)
            .buffer(accel_buffer.raw)
            .size(backing_buffer_size as u64)
            .build();

        let mut tmp_scratch_buffer = None;
        let mut scratch_buffer_lock;

        let scratch_buffer = if let Some(scratch_buffer) = scratch_buffer {
            scratch_buffer_lock = scratch_buffer.buffer.lock();
            self.ensure_tlas_scratch(&mut scratch_buffer_lock, memory_requirements.build_scratch_size as usize)?;
            &mut *scratch_buffer_lock
        } else {
            tmp_scratch_buffer = Some(
                self.create_buffer(
                    super::buffer::BufferDesc::new_gpu_only(
                        memory_requirements.build_scratch_size as usize,
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    // TODO: query minAccelerationStructureScratchOffsetAlignment
                    .alignment(256),
                    "Acceleration structure scratch buffer",
                    None,
                )?,
            );

            tmp_scratch_buffer.as_mut().unwrap()
        };

        let do_the_build = move || -> Result<RayTracingAcceleration, BackendError> {
            unsafe {
                let accel_raw = self
                .acceleration_structure_ext
                .create_acceleration_structure(&accel_info, None)
                //.context("create_acceleration_structure")?;
                ?;

                assert!(
                    memory_requirements.build_scratch_size as usize <= scratch_buffer.desc.size,
                    "TODO: resize scratch; see `RT_SCRATCH_BUFFER_SIZE`"
                );

                geometry_info.dst_acceleration_structure = accel_raw;
                geometry_info.scratch_data = ash::vk::DeviceOrHostAddressKHR {
                    device_address: self.raw.get_buffer_device_address(
                        &ash::vk::BufferDeviceAddressInfo::builder().buffer(scratch_buffer.raw),
                    ),
                };

                self.with_setup_cb(|cb| {
                    self.acceleration_structure_ext
                        .cmd_build_acceleration_structures(
                            cb,
                            std::slice::from_ref(&geometry_info),
                            std::slice::from_ref(&build_range_infos),
                        );

                    self.raw.cmd_pipeline_barrier(
                        cb,
                        ash::vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                        ash::vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                        ash::vk::DependencyFlags::empty(),
                        &[ash::vk::MemoryBarrier::builder()
                            .src_access_mask(
                                ash::vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                                    | ash::vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                            )
                            .dst_access_mask(
                                ash::vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                                    | ash::vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                            )
                            .build()],
                        &[],
                        &[],
                    );
                })?;

                Ok(RayTracingAcceleration {
                    raw: accel_raw,
                    dynamic_address: None,
                    backing_buffer: accel_buffer,
                })
            }
        };

        let res = do_the_build();

        if let Some(tmp_scratch_buffer) = tmp_scratch_buffer {
            self.immediate_destroy_buffer(tmp_scratch_buffer);
        }

        res
    }

    pub fn fill_ray_tracing_instance_buffer(
        &self,
        dynamic_constants: &mut DynamicConstants,
        instances: &[RayTracingInstanceDesc],
    ) -> vk::DeviceAddress {
        let instance_buffer_address = dynamic_constants.current_device_address(self);

        dynamic_constants.push_from_iter(instances.iter().map(|desc| {
            let hidden = desc.transformation.translation.y < -5000.0;
            let blas_address = if hidden {
                0
            } else if let Some(ref dyn_addr) = desc.blas.dynamic_address {
                dyn_addr.load(std::sync::atomic::Ordering::Acquire)
            } else {
                unsafe {
                    self.acceleration_structure_ext
                        .get_acceleration_structure_device_address(
                            &ash::vk::AccelerationStructureDeviceAddressInfoKHR::builder()
                                .acceleration_structure(desc.blas.raw)
                                .build(),
                        )
                }
            };

            let transform = [
                desc.transformation.x_axis.x,
                desc.transformation.y_axis.x,
                desc.transformation.z_axis.x,
                desc.transformation.translation.x,
                desc.transformation.x_axis.y,
                desc.transformation.y_axis.y,
                desc.transformation.z_axis.y,
                desc.transformation.translation.y,
                desc.transformation.x_axis.z,
                desc.transformation.y_axis.z,
                desc.transformation.z_axis.z,
                desc.transformation.translation.z,
            ];

            GeometryInstance::new(
                transform,
                desc.mesh_index, /* instance id */
                if blas_address == 0 { 0x00 } else { 0xff },
                0,
                /*ash::vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                | */
                ash::vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE,
                blas_address,
            )
        }));

        instance_buffer_address
    }

    pub fn rebuild_ray_tracing_top_acceleration(
        &self,
        cb: vk::CommandBuffer,
        instance_buffer_address: vk::DeviceAddress,
        instance_count: usize,
        tlas: &RayTracingAcceleration,
        scratch_buffer: &RayTracingAccelerationScratchBuffer,
    ) {
        let geometry = ash::vk::AccelerationStructureGeometryKHR::builder()
            .geometry_type(ash::vk::GeometryTypeKHR::INSTANCES)
            .geometry(ash::vk::AccelerationStructureGeometryDataKHR {
                instances: ash::vk::AccelerationStructureGeometryInstancesDataKHR::builder()
                    .data(ash::vk::DeviceOrHostAddressConstKHR {
                        device_address: instance_buffer_address,
                    })
                    .build(),
            })
            .build();

        let build_range_infos = vec![ash::vk::AccelerationStructureBuildRangeInfoKHR::builder()
            .primitive_count(instance_count as _)
            .build()];

        let geometry_info = ash::vk::AccelerationStructureBuildGeometryInfoKHR::builder()
            .ty(ash::vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(ash::vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(std::slice::from_ref(&geometry))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .build();

        let max_primitive_counts = [instance_count as u32];

        // Create top-level acceleration structure

        self.rebuild_ray_tracing_acceleration(
            cb,
            geometry_info,
            &build_range_infos,
            &max_primitive_counts,
            tlas,
            scratch_buffer,
        )
    }

    fn rebuild_ray_tracing_acceleration(
        &self,
        cb: vk::CommandBuffer,
        mut geometry_info: vk::AccelerationStructureBuildGeometryInfoKHR,
        build_range_infos: &[vk::AccelerationStructureBuildRangeInfoKHR],
        max_primitive_counts: &[u32],
        accel: &RayTracingAcceleration,
        scratch_buffer: &RayTracingAccelerationScratchBuffer,
    ) {
        let memory_requirements = unsafe {
            self.acceleration_structure_ext
                .get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &geometry_info,
                    max_primitive_counts,
                )
        };

        assert!(
            memory_requirements.acceleration_structure_size as usize
                <= accel.backing_buffer.desc.size,
            "todo: backing"
        );

        let mut scratch_buffer = scratch_buffer.buffer.lock();
        self.ensure_tlas_scratch(&mut scratch_buffer, memory_requirements.build_scratch_size as usize)
            .expect("resize acceleration structure scratch buffer");

        unsafe {
            geometry_info.dst_acceleration_structure = accel.raw;
            geometry_info.scratch_data = ash::vk::DeviceOrHostAddressKHR {
                device_address: self.raw.get_buffer_device_address(
                    &ash::vk::BufferDeviceAddressInfo::builder().buffer(scratch_buffer.raw),
                ),
            };

            self.acceleration_structure_ext
                .cmd_build_acceleration_structures(
                    cb,
                    std::slice::from_ref(&geometry_info),
                    std::slice::from_ref(&build_range_infos),
                );

            self.raw.cmd_pipeline_barrier(
                cb,
                ash::vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                ash::vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                ash::vk::DependencyFlags::empty(),
                &[ash::vk::MemoryBarrier::builder()
                    .src_access_mask(
                        ash::vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                            | ash::vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                    )
                    .dst_access_mask(
                        ash::vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                            | ash::vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                    )
                    .build()],
                &[],
                &[],
            );
        }
    }

    fn create_ray_tracing_shader_table(
        &self,
        desc: &RayTracingShaderTableDesc,
        pipeline: vk::Pipeline,
    ) -> Result<RayTracingShaderTable, BackendError> {
        log::trace!("Creating ray tracing shader table: {:?}", desc);

        let shader_group_handle_size = self
            .ray_tracing_pipeline_properties
            .shader_group_handle_size as usize;
        let group_count =
            (desc.raygen_entry_count + desc.miss_entry_count + desc.hit_entry_count) as usize;
        let group_handles_size = shader_group_handle_size * group_count;

        let group_handles: Vec<u8> = unsafe {
            self.ray_tracing_pipeline_ext
                .get_ray_tracing_shader_group_handles(
                    pipeline,
                    0,
                    group_count as _,
                    group_handles_size,
                )
                //.context("get_ray_tracing_shader_group_handles")
                ?
        };

        let prog_size = shader_group_handle_size;

        let create_binding_table =
            |entry_offset: u32,
             entry_count: u32|
             -> Result<Option<crate::vulkan::buffer::Buffer>, BackendError> {
                if 0 == entry_count {
                    return Ok(None);
                }

                let mut shader_binding_table_data =
                    vec![0u8; (entry_count as usize * prog_size) as _];

                for dst in 0..(entry_count as usize) {
                    let src = dst + entry_offset as usize;
                    shader_binding_table_data
                        [dst * prog_size..dst * prog_size + shader_group_handle_size]
                        .copy_from_slice(
                            &group_handles[src * shader_group_handle_size
                                ..src * shader_group_handle_size + shader_group_handle_size],
                        );
                }

                Ok(Some(self.create_buffer(
                    super::buffer::BufferDesc::new_gpu_only(
                        shader_binding_table_data.len(),
                        vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                            | vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR,
                    ),
                    "SBT sub-buffer",
                    Some(&shader_binding_table_data),
                )?))
            };

        let raygen_shader_binding_table = create_binding_table(0, desc.raygen_entry_count)?;
        let miss_shader_binding_table =
            create_binding_table(desc.raygen_entry_count, desc.miss_entry_count)?;
        let hit_shader_binding_table = create_binding_table(
            desc.raygen_entry_count + desc.miss_entry_count,
            desc.hit_entry_count,
        )?;

        Ok(RayTracingShaderTable {
            raygen_shader_binding_table: vk::StridedDeviceAddressRegionKHR {
                device_address: raygen_shader_binding_table
                    .as_ref()
                    .map(|b| b.device_address(self))
                    .unwrap_or(0),
                stride: prog_size as u64,
                size: (prog_size * desc.raygen_entry_count as usize) as u64,
            },
            raygen_shader_binding_table_buffer: raygen_shader_binding_table,
            miss_shader_binding_table: vk::StridedDeviceAddressRegionKHR {
                device_address: miss_shader_binding_table
                    .as_ref()
                    .map(|b| b.device_address(self))
                    .unwrap_or(0),
                stride: prog_size as u64,
                size: (prog_size * desc.miss_entry_count as usize) as u64,
            },
            miss_shader_binding_table_buffer: miss_shader_binding_table,
            hit_shader_binding_table: vk::StridedDeviceAddressRegionKHR {
                device_address: hit_shader_binding_table
                    .as_ref()
                    .map(|b| b.device_address(self))
                    .unwrap_or(0),
                stride: prog_size as u64,
                size: (prog_size * desc.hit_entry_count as usize) as u64,
            },
            hit_shader_binding_table_buffer: hit_shader_binding_table,
            callable_shader_binding_table_buffer: None,
            callable_shader_binding_table: vk::StridedDeviceAddressRegionKHR {
                device_address: Default::default(),
                stride: 0,
                size: 0,
            },
        })
    }
}

pub struct RayTracingPipeline {
    pub common: ShaderPipelineCommon,
    pub sbt: RayTracingShaderTable,
}

impl std::ops::Deref for RayTracingPipeline {
    type Target = ShaderPipelineCommon;

    fn deref(&self) -> &Self::Target {
        &self.common
    }
}

#[derive(Clone)]
pub struct RayTracingPipelineDesc {
    pub descriptor_set_opts: [Option<(u32, DescriptorSetLayoutOpts)>; MAX_DESCRIPTOR_SETS],
    pub max_pipeline_ray_recursion_depth: u32,
}

impl Default for RayTracingPipelineDesc {
    fn default() -> Self {
        Self {
            max_pipeline_ray_recursion_depth: 1,
            descriptor_set_opts: Default::default(),
        }
    }
}

impl RayTracingPipelineDesc {
    pub fn max_pipeline_ray_recursion_depth(
        mut self,
        max_pipeline_ray_recursion_depth: u32,
    ) -> Self {
        self.max_pipeline_ray_recursion_depth = max_pipeline_ray_recursion_depth;
        self
    }
}

pub(crate) fn sanitize_spirv_for_reflection(code: &[u8]) -> Vec<u8> {
    if code.len() < 20 || code.len() % 4 != 0 {
        return code.to_vec();
    }
    let mut words: Vec<u32> = code
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        // Map post-SPIR-V-1.5 capabilities (>= 5300, e.g. RayTracingClusterAccelerationStructureNV=5437)
        // to Capability::Shader (1) solely for rspirv_reflect descriptor-set extraction.
        if op == 17 && wc == 2 && words[i + 1] >= 5300 {
            words[i + 1] = 1;
        }
        // Map post-SPIR-V-1.5 BuiltIn decorations (>= 5300, e.g. ClusterIDNV=5436)
        // to BuiltIn::PrimitiveId (7) solely for rspirv_reflect descriptor-set extraction.
        if op == 71 && wc == 4 && words[i + 2] == 11 && words[i + 3] >= 5300 {
            words[i + 3] = 7;
        }
        i += wc;
    }
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub fn create_ray_tracing_pipeline(
    device: &Device,
    shaders: &[PipelineShader<Bytes>],
    desc: &RayTracingPipelineDesc,
) -> anyhow::Result<RayTracingPipeline> {
    let stage_layouts = shaders
        .iter()
        .map(|desc| {
            let clean = sanitize_spirv_for_reflection(&desc.code);
            rspirv_reflect::Reflection::new_from_spirv(&clean)
                .unwrap_or_else(|err| panic!("Failed compiling shader {:?}:\n{:?}", desc.desc, err))
                .get_descriptor_sets()
                .unwrap()
        })
        .collect::<Vec<_>>();

    //log::info!("{:#?}", stage_layouts);

    let (descriptor_set_layouts, set_layout_info) = super::shader::create_descriptor_set_layouts(
        device,
        &merge_shader_stage_layouts(stage_layouts),
        vk::ShaderStageFlags::ALL,
        //desc.descriptor_set_layout_flags.unwrap_or(&[]),  // TODO: merge flags
        &desc.descriptor_set_opts,
    );

    unsafe {
        let layout_create_info = vk::PipelineLayoutCreateInfo::builder()
            .set_layouts(&descriptor_set_layouts)
            .build();

        let pipeline_layout = device
            .raw
            .create_pipeline_layout(&layout_create_info, None)
            .unwrap();

        let mut shader_groups: Vec<vk::RayTracingShaderGroupCreateInfoKHR> = Vec::new();
        let mut shader_stages: Vec<vk::PipelineShaderStageCreateInfo> = Vec::new();

        // Keep entry point names alive, since build() forgets references.
        let mut entry_points: Vec<std::ffi::CString> = Vec::new();

        let mut raygen_entry_count = 0;
        let mut miss_entry_count = 0;
        let mut hit_entry_count = 0;

        let create_shader_module =
            |desc: &PipelineShader<Bytes>| -> (ash::vk::ShaderModule, String) {
                let shader_info = vk::ShaderModuleCreateInfo::builder()
                    .code(desc.code.as_slice_of::<u32>().unwrap());

                let shader_module = device
                    .raw
                    .create_shader_module(&shader_info, None)
                    .expect("Shader module error");

                (shader_module, desc.desc.entry.clone())
            };

        let mut prev_stage: Option<ShaderPipelineStage> = None;

        for desc in shaders {
            let group_idx = shader_stages.len();

            match desc.desc.stage {
                ShaderPipelineStage::RayGen => {
                    assert!(
                        prev_stage.is_none() || prev_stage == Some(ShaderPipelineStage::RayGen)
                    );
                    raygen_entry_count += 1;

                    let (module, entry_point) = create_shader_module(desc);

                    entry_points.push(std::ffi::CString::new(entry_point).unwrap());
                    let entry_point = &**entry_points.last().unwrap();

                    let stage = ash::vk::PipelineShaderStageCreateInfo::builder()
                        .stage(ash::vk::ShaderStageFlags::RAYGEN_KHR)
                        .module(module)
                        .name(entry_point)
                        .build();

                    let group = ash::vk::RayTracingShaderGroupCreateInfoKHR::builder()
                        .ty(ash::vk::RayTracingShaderGroupTypeKHR::GENERAL)
                        .general_shader(group_idx as _)
                        .closest_hit_shader(ash::vk::SHADER_UNUSED_KHR)
                        .any_hit_shader(ash::vk::SHADER_UNUSED_KHR)
                        .intersection_shader(ash::vk::SHADER_UNUSED_KHR)
                        .build();

                    shader_stages.push(stage);
                    shader_groups.push(group);
                }
                ShaderPipelineStage::RayMiss => {
                    assert!(
                        prev_stage == Some(ShaderPipelineStage::RayGen)
                            || prev_stage == Some(ShaderPipelineStage::RayMiss)
                    );
                    miss_entry_count += 1;

                    let (module, entry_point) = create_shader_module(desc);

                    entry_points.push(std::ffi::CString::new(entry_point).unwrap());
                    let entry_point = &**entry_points.last().unwrap();

                    let stage = ash::vk::PipelineShaderStageCreateInfo::builder()
                        .stage(ash::vk::ShaderStageFlags::MISS_KHR)
                        .module(module)
                        .name(entry_point)
                        .build();

                    let group = ash::vk::RayTracingShaderGroupCreateInfoKHR::builder()
                        .ty(ash::vk::RayTracingShaderGroupTypeKHR::GENERAL)
                        .general_shader(group_idx as _)
                        .closest_hit_shader(ash::vk::SHADER_UNUSED_KHR)
                        .any_hit_shader(ash::vk::SHADER_UNUSED_KHR)
                        .intersection_shader(ash::vk::SHADER_UNUSED_KHR)
                        .build();

                    shader_stages.push(stage);
                    shader_groups.push(group);
                }
                ShaderPipelineStage::RayClosestHit => {
                    assert!(
                        prev_stage == Some(ShaderPipelineStage::RayMiss)
                            || prev_stage == Some(ShaderPipelineStage::RayClosestHit)
                    );
                    hit_entry_count += 1;

                    let (module, entry_point) = create_shader_module(desc);

                    entry_points.push(std::ffi::CString::new(entry_point).unwrap());
                    let entry_point = &**entry_points.last().unwrap();

                    let stage = ash::vk::PipelineShaderStageCreateInfo::builder()
                        .stage(ash::vk::ShaderStageFlags::CLOSEST_HIT_KHR)
                        .module(module)
                        .name(entry_point)
                        .build();

                    let group = ash::vk::RayTracingShaderGroupCreateInfoKHR::builder()
                        .ty(ash::vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP)
                        .general_shader(ash::vk::SHADER_UNUSED_KHR)
                        .closest_hit_shader(group_idx as _)
                        .any_hit_shader(ash::vk::SHADER_UNUSED_KHR)
                        .intersection_shader(ash::vk::SHADER_UNUSED_KHR)
                        .build();

                    shader_stages.push(stage);
                    shader_groups.push(group);
                }
                _ => unimplemented!(),
            }

            prev_stage = Some(desc.desc.stage);
        }

        assert!(raygen_entry_count > 0);
        assert!(miss_entry_count > 0);

        let clas_pipe_info = VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV {
            s_type: vk::StructureType::from_raw(1000569007),
            p_next: std::ptr::null(),
            allow_cluster_acceleration_structure: vk::TRUE,
        };
        let mut pipe_ci = ash::vk::RayTracingPipelineCreateInfoKHR::builder()
            .stages(&shader_stages)
            .groups(&shader_groups)
            .max_pipeline_ray_recursion_depth(desc.max_pipeline_ray_recursion_depth)
            .layout(pipeline_layout)
            .build();
        if device.clas_ext.is_some() {
            pipe_ci.p_next = &clas_pipe_info as *const _ as *const std::ffi::c_void;
        }

        let pipeline = device
            .ray_tracing_pipeline_ext
            .create_ray_tracing_pipelines(
                vk::DeferredOperationKHR::null(),
                vk::PipelineCache::null(),
                &[pipe_ci],
                None,
            )
            .expect("create_ray_tracing_pipelines")[0];

        let mut descriptor_pool_sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for bindings in set_layout_info.iter() {
            for ty in bindings.values() {
                if let Some(dps) = descriptor_pool_sizes.iter_mut().find(|item| item.ty == *ty) {
                    dps.descriptor_count += 1;
                } else {
                    descriptor_pool_sizes.push(vk::DescriptorPoolSize {
                        ty: *ty,
                        descriptor_count: 1,
                    })
                }
            }
        }

        let sbt = device
            .create_ray_tracing_shader_table(
                &RayTracingShaderTableDesc {
                    raygen_entry_count,
                    hit_entry_count,
                    miss_entry_count,
                },
                pipeline,
            )
            .map_err(|err| device.report_error(err))?;

        Ok(RayTracingPipeline {
            common: ShaderPipelineCommon {
                pipeline_layout,
                pipeline,
                //render_pass: desc.render_pass.clone(),
                set_layout_info,
                descriptor_pool_sizes,
                descriptor_set_layouts,
                pipeline_bind_point: vk::PipelineBindPoint::RAY_TRACING_KHR,
            },
            sbt,
        })
    }
}

pub struct RayTracingShaderTable {
    pub raygen_shader_binding_table_buffer: Option<super::buffer::Buffer>,
    pub raygen_shader_binding_table: vk::StridedDeviceAddressRegionKHR,
    pub miss_shader_binding_table_buffer: Option<super::buffer::Buffer>,
    pub miss_shader_binding_table: vk::StridedDeviceAddressRegionKHR,
    pub hit_shader_binding_table_buffer: Option<super::buffer::Buffer>,
    pub hit_shader_binding_table: vk::StridedDeviceAddressRegionKHR,
    pub callable_shader_binding_table_buffer: Option<super::buffer::Buffer>,
    pub callable_shader_binding_table: vk::StridedDeviceAddressRegionKHR,
}

#[repr(C)]
#[derive(Clone, Debug, Copy)]
struct GeometryInstance {
    transform: [f32; 12],
    instance_id_and_mask: u32,
    instance_sbt_offset_and_flags: u32,
    blas_address: vk::DeviceAddress,
}

impl GeometryInstance {
    fn new(
        transform: [f32; 12],
        id: u32,
        mask: u8,
        sbt_offset: u32,
        flags: ash::vk::GeometryInstanceFlagsKHR,
        blas_address: vk::DeviceAddress,
    ) -> Self {
        let mut instance = GeometryInstance {
            transform,
            instance_id_and_mask: 0,
            instance_sbt_offset_and_flags: 0,
            blas_address,
        };
        instance.set_id(id);
        instance.set_mask(mask);
        instance.set_sbt_offset(sbt_offset);
        instance.set_flags(flags);
        instance
    }

    fn set_id(&mut self, id: u32) {
        let id = id & 0x00ffffff;
        self.instance_id_and_mask |= id;
    }

    fn set_mask(&mut self, mask: u8) {
        let mask = mask as u32;
        self.instance_id_and_mask |= mask << 24;
    }

    fn set_sbt_offset(&mut self, offset: u32) {
        let offset = offset & 0x00ffffff;
        self.instance_sbt_offset_and_flags |= offset;
    }

    fn set_flags(&mut self, flags: ash::vk::GeometryInstanceFlagsKHR) {
        let flags = flags.as_raw();
        self.instance_sbt_offset_and_flags |= flags << 24;
    }
}

impl Device {
    /// Batched static BLAS builder for spatial sector meshes: shares a single temporary
    /// scratch arena across batches of up to 48 BLASes per command-buffer submission.
    pub fn create_ray_tracing_bottom_accelerations_batched(
        &self,
        descs: &[RayTracingBottomAccelerationDesc],
    ) -> Result<Vec<RayTracingAcceleration>, BackendError> {
        let mut results = Vec::with_capacity(descs.len());
        if descs.is_empty() {
            return Ok(results);
        }

        const BATCH_SIZE: usize = 48;
        let mut max_batch_scratch = 4 * 1024 * 1024usize;
        let mut sizes_per_desc = Vec::with_capacity(descs.len());

        for desc in descs {
            let g = &desc.geometries[0];
            let part = g.parts[0];
            let prim_count = (part.index_count as u32) / 3;
            let vk_geom = ash::vk::AccelerationStructureGeometryKHR::builder()
                .geometry_type(ash::vk::GeometryTypeKHR::TRIANGLES)
                .geometry(ash::vk::AccelerationStructureGeometryDataKHR {
                    triangles: ash::vk::AccelerationStructureGeometryTrianglesDataKHR::builder()
                        .vertex_data(ash::vk::DeviceOrHostAddressConstKHR {
                            device_address: g.vertex_buffer,
                        })
                        .vertex_stride(g.vertex_stride as _)
                        .max_vertex(part.max_vertex)
                        .vertex_format(g.vertex_format)
                        .index_data(ash::vk::DeviceOrHostAddressConstKHR {
                            device_address: g.index_buffer,
                        })
                        .index_type(ash::vk::IndexType::UINT32)
                        .build(),
                })
                .flags(ash::vk::GeometryFlagsKHR::OPAQUE)
                .build();
            let geom_info = ash::vk::AccelerationStructureBuildGeometryInfoKHR::builder()
                .ty(ash::vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(ash::vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .geometries(std::slice::from_ref(&vk_geom))
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .build();
            let req = unsafe {
                self.acceleration_structure_ext
                    .get_acceleration_structure_build_sizes(
                        vk::AccelerationStructureBuildTypeKHR::DEVICE,
                        &geom_info,
                        &[prim_count],
                    )
            };
            sizes_per_desc.push((
                req.acceleration_structure_size as usize,
                ((req.build_scratch_size as usize) + 255) & !255,
            ));
        }

        for chunk in sizes_per_desc.chunks(BATCH_SIZE) {
            let sum_scratch: usize = chunk.iter().map(|&(_, sc)| sc).sum();
            max_batch_scratch = max_batch_scratch.max(sum_scratch + 4096);
        }

        let shared_scratch = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only(
                max_batch_scratch,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .alignment(256),
            "Batched sector BLAS scratch",
            None,
        )?;
        let base_scratch_da = (shared_scratch.device_address(self) + 255) & !255;

        for (chunk_idx, chunk) in descs.chunks(BATCH_SIZE).enumerate() {
            let base = chunk_idx * BATCH_SIZE;
            let mut batch_geoms = Vec::with_capacity(chunk.len());
            let mut batch_ranges = Vec::with_capacity(chunk.len());
            let mut batch_accels = Vec::with_capacity(chunk.len());

            for (i, desc) in chunk.iter().enumerate() {
                let (as_size, _) = sizes_per_desc[base + i];
                let accel_buf = self.create_buffer(
                    super::buffer::BufferDesc::new_gpu_only(
                        as_size.max(256),
                        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    ),
                    "Sector BLAS buffer",
                    None,
                )?;
                let accel_info = ash::vk::AccelerationStructureCreateInfoKHR::builder()
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                    .buffer(accel_buf.raw)
                    .size(as_size.max(256) as u64)
                    .build();
                let accel_raw = unsafe {
                    self.acceleration_structure_ext
                        .create_acceleration_structure(&accel_info, None)?
                };
                batch_accels.push(RayTracingAcceleration {
                    raw: accel_raw,
                    dynamic_address: None,
                    backing_buffer: accel_buf,
                });

                let g = &desc.geometries[0];
                let part = g.parts[0];
                let prim_count = (part.index_count as u32) / 3;
                batch_geoms.push(
                    ash::vk::AccelerationStructureGeometryKHR::builder()
                        .geometry_type(ash::vk::GeometryTypeKHR::TRIANGLES)
                        .geometry(ash::vk::AccelerationStructureGeometryDataKHR {
                            triangles:
                                ash::vk::AccelerationStructureGeometryTrianglesDataKHR::builder()
                                    .vertex_data(ash::vk::DeviceOrHostAddressConstKHR {
                                        device_address: g.vertex_buffer,
                                    })
                                    .vertex_stride(g.vertex_stride as _)
                                    .max_vertex(part.max_vertex)
                                    .vertex_format(g.vertex_format)
                                    .index_data(ash::vk::DeviceOrHostAddressConstKHR {
                                        device_address: g.index_buffer,
                                    })
                                    .index_type(ash::vk::IndexType::UINT32)
                                    .build(),
                        })
                        .flags(ash::vk::GeometryFlagsKHR::OPAQUE)
                        .build(),
                );
                batch_ranges.push([ash::vk::AccelerationStructureBuildRangeInfoKHR::builder()
                    .primitive_count(prim_count)
                    .build()]);
            }

            let mut scratch_cursor = base_scratch_da;
            let build_infos: Vec<ash::vk::AccelerationStructureBuildGeometryInfoKHR> = batch_geoms
                .iter()
                .enumerate()
                .map(|(i, geom)| {
                    let (_, sc_sz) = sizes_per_desc[base + i];
                    let my_scratch = scratch_cursor;
                    scratch_cursor += sc_sz as u64;
                    ash::vk::AccelerationStructureBuildGeometryInfoKHR::builder()
                        .ty(ash::vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(ash::vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                        .geometries(std::slice::from_ref(geom))
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .dst_acceleration_structure(batch_accels[i].raw)
                        .scratch_data(ash::vk::DeviceOrHostAddressKHR {
                            device_address: my_scratch,
                        })
                        .build()
                })
                .collect();
            let range_ptrs: Vec<&[ash::vk::AccelerationStructureBuildRangeInfoKHR]> =
                batch_ranges.iter().map(|r| r.as_slice()).collect();

            unsafe {
                self.with_setup_cb(|cb| {
                    self.acceleration_structure_ext
                        .cmd_build_acceleration_structures(cb, &build_infos, &range_ptrs);
                    self.raw.cmd_pipeline_barrier(
                        cb,
                        ash::vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                        ash::vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                        ash::vk::DependencyFlags::empty(),
                        &[ash::vk::MemoryBarrier::builder()
                            .src_access_mask(
                                ash::vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                                    | ash::vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                            )
                            .dst_access_mask(
                                ash::vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                                    | ash::vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                            )
                            .build()],
                        &[],
                        &[],
                    );
                })?;
            }

            results.extend(batch_accels);
        }

        self.immediate_destroy_buffer(shared_scratch);
        Ok(results)
    }

    pub fn create_dynamic_blas_handle(
        &self,
        slot: Arc<std::sync::atomic::AtomicU64>,
    ) -> Result<RayTracingAcceleration, BackendError> {
        let dummy_buf = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only(
                256,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            ),
            "Dynamic CLAS handle placeholder",
            None,
        )?;
        Ok(RayTracingAcceleration {
            raw: vk::AccelerationStructureKHR::null(),
            dynamic_address: Some(slot),
            backing_buffer: dummy_buf,
        })
    }

    pub fn create_cluster_acceleration_pool_nv(
        &self,
        max_clusters: u32,
    ) -> Result<Option<ClusterAccelerationPoolNV>, BackendError> {
        let Some(clas_ext) = self.clas_ext else {
            return Ok(None);
        };
        let max_clusters = max_clusters.max(64);
        let tri_in = VkClusterAccelerationStructureTriangleClusterInputNV {
            s_type: vk::StructureType::from_raw(1000569003),
            p_next: std::ptr::null(),
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_geometry_index_value: 0,
            max_cluster_unique_geometry_count: 1,
            max_cluster_triangle_count: 64,
            max_cluster_vertex_count: 192,
            max_total_triangle_count: max_clusters * 64,
            max_total_vertex_count: max_clusters * 192,
            min_position_truncate_bit_count: 0,
        };
        let in1 = VkClusterAccelerationStructureInputInfoNV {
            s_type: vk::StructureType::from_raw(1000569005),
            p_next: std::ptr::null(),
            max_acceleration_structure_count: max_clusters,
            flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
            op_type: VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV,
            op_mode: VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV,
            op_input: VkClusterAccelerationStructureOpInputNV {
                p_triangle_clusters: &tri_in,
            },
        };
        let mut sz1 = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            (clas_ext.get_build_sizes)(self.raw.handle(), &in1, &mut sz1);
        }

        let blas_in = VkClusterAccelerationStructureClustersBottomLevelInputNV {
            s_type: vk::StructureType::from_raw(1000569002),
            p_next: std::ptr::null(),
            max_total_cluster_count: max_clusters,
            max_cluster_count_per_acceleration_structure: max_clusters,
        };
        let in2 = VkClusterAccelerationStructureInputInfoNV {
            s_type: vk::StructureType::from_raw(1000569005),
            p_next: std::ptr::null(),
            max_acceleration_structure_count: 1,
            flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
            op_type: VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV,
            op_mode: VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV,
            op_input: VkClusterAccelerationStructureOpInputNV {
                p_clusters_bottom_level: &blas_in,
            },
        };
        let mut sz2 = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            (clas_ext.get_build_sizes)(self.raw.handle(), &in2, &mut sz2);
        }

        let input_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let as_addr_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;

        let local_idx_buf = self.create_buffer(
            super::buffer::BufferDesc::new_cpu_to_gpu((max_clusters as usize) * 192, input_usage),
            "CLAS u8 local indices",
            None,
        )?;
        let src_cluster_infos_buf = self.create_buffer(
            super::buffer::BufferDesc::new_cpu_to_gpu(
                (max_clusters as usize)
                    * std::mem::size_of::<VkClusterAccelerationStructureBuildTriangleClusterInfoNV>(),
                input_usage,
            ),
            "CLAS triangle cluster build infos",
            None,
        )?;
        let clas_implicit_buf = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only(
                (sz1.acceleration_structure_size as usize) + 4096,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .alignment(clas_ext.properties.cluster_byte_alignment.max(256) as u64),
            "CLAS implicit cluster storage",
            None,
        )?;
        let clas_addrs_buf = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only((max_clusters as usize) * 8 + 256, as_addr_usage),
            "CLAS cluster addresses",
            None,
        )?;
        let blas_implicit_buf = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only(
                (sz2.acceleration_structure_size as usize) + 4096,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .alignment(clas_ext.properties.cluster_bottom_level_byte_alignment.max(256) as u64),
            "CLAS cluster BLAS storage",
            None,
        )?;
        let blas_dst_addr_buf = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_to_cpu(256, as_addr_usage),
            "CLAS cluster BLAS dst address",
            None,
        )?;
        let meta_buf = self.create_buffer(
            super::buffer::BufferDesc::new_cpu_to_gpu(256, input_usage),
            "CLAS indirect counts and BLAS info",
            None,
        )?;
        let scratch_size = sz1.build_scratch_size.max(sz2.build_scratch_size) as usize + 8192;
        let scratch_buf = self.create_buffer(
            super::buffer::BufferDesc::new_gpu_only(
                scratch_size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .alignment(clas_ext.properties.cluster_scratch_byte_alignment.max(256) as u64),
            "CLAS build scratch",
            None,
        )?;

        Ok(Some(ClusterAccelerationPoolNV {
            max_clusters,
            local_idx_buf,
            src_cluster_infos_buf,
            clas_implicit_buf,
            clas_addrs_buf,
            blas_implicit_buf,
            blas_dst_addr_buf,
            meta_buf,
            scratch_buf,
            blas_address_slot: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }))
    }
}

impl ClusterAccelerationPoolNV {
    /// Writes CPU cluster build descriptors & local `u8` indices into mapped host-coherent buffers,
    /// then records both `vkCmdBuildClusterAccelerationStructureIndirectNV` passes (`BUILD_TRIANGLE_CLUSTER_NV`
    /// -> barrier -> `BUILD_CLUSTERS_BOTTOM_LEVEL_NV`) into `cb`.
    pub unsafe fn record_build(
        &mut self,
        device: &Device,
        cb: vk::CommandBuffer,
        base_vertex_da: vk::DeviceAddress,
        vertex_stride: u16,
        clusters: &[ClasClusterSliceDesc],
        local_indices_u8: &[u8],
    ) {
        let Some(clas_ext) = device.clas_ext else {
            self.blas_address_slot
                .store(0, std::sync::atomic::Ordering::Release);
            return;
        };
        let num_clusters = clusters.len().min(self.max_clusters as usize) as u32;
        if num_clusters == 0 {
            self.blas_address_slot
                .store(0, std::sync::atomic::Ordering::Release);
            return;
        }
        let idx_bytes = (num_clusters as usize) * 192;
        assert!(local_indices_u8.len() >= idx_bytes);
        self.local_idx_buf.allocation.mapped_slice_mut().unwrap()[..idx_bytes]
            .copy_from_slice(&local_indices_u8[..idx_bytes]);

        let local_idx_base_da = self.local_idx_buf.device_address(device);
        let info_stride =
            std::mem::size_of::<VkClusterAccelerationStructureBuildTriangleClusterInfoNV>();
        let infos_dst = std::slice::from_raw_parts_mut(
            self.src_cluster_infos_buf
                .allocation
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *mut VkClusterAccelerationStructureBuildTriangleClusterInfoNV,
            num_clusters as usize,
        );
        let mut total_tris = 0u32;
        let mut total_verts = 0u32;
        for (c, desc) in clusters[..num_clusters as usize].iter().enumerate() {
            total_tris += desc.triangle_count;
            total_verts += desc.vertex_count;
            infos_dst[c] = VkClusterAccelerationStructureBuildTriangleClusterInfoNV::new_u8_opaque(
                c as u32,
                desc.triangle_count,
                desc.vertex_count,
                local_idx_base_da + (c as u64) * 192,
                base_vertex_da + (desc.first_vertex as u64) * (vertex_stride as u64),
                vertex_stride,
            );
        }

        let clas_addrs_da = self.clas_addrs_buf.device_address(device);
        let meta_slice = self.meta_buf.allocation.mapped_slice_mut().unwrap();
        let blas_info = VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV {
            cluster_references_count: num_clusters,
            cluster_references_stride: 8,
            cluster_references: clas_addrs_da,
        };
        std::ptr::copy_nonoverlapping(
            &blas_info as *const _ as *const u8,
            meta_slice.as_mut_ptr(),
            std::mem::size_of::<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV>(),
        );
        meta_slice[64..68].copy_from_slice(&num_clusters.to_le_bytes());
        meta_slice[128..132].copy_from_slice(&1u32.to_le_bytes());

        self.blas_dst_addr_buf.allocation.mapped_slice_mut().unwrap()[..8]
            .copy_from_slice(&0u64.to_le_bytes());

        let cluster_align = (clas_ext.properties.cluster_byte_alignment.max(128) as u64) - 1;
        let blas_align =
            (clas_ext.properties.cluster_bottom_level_byte_alignment.max(256) as u64) - 1;
        let scratch_align =
            (clas_ext.properties.cluster_scratch_byte_alignment.max(256) as u64) - 1;

        let clas_implicit_da =
            (self.clas_implicit_buf.device_address(device) + cluster_align) & !cluster_align;
        let blas_implicit_da =
            (self.blas_implicit_buf.device_address(device) + blas_align) & !blas_align;
        let scratch_da = (self.scratch_buf.device_address(device) + scratch_align) & !scratch_align;
        let meta_da = self.meta_buf.device_address(device);

        let tri_in = VkClusterAccelerationStructureTriangleClusterInputNV {
            s_type: vk::StructureType::from_raw(1000569003),
            p_next: std::ptr::null(),
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_geometry_index_value: 0,
            max_cluster_unique_geometry_count: 1,
            max_cluster_triangle_count: 64,
            max_cluster_vertex_count: 192,
            max_total_triangle_count: total_tris.max(1),
            max_total_vertex_count: total_verts.max(3),
            min_position_truncate_bit_count: 0,
        };
        let cmd1 = VkClusterAccelerationStructureCommandsInfoNV {
            s_type: vk::StructureType::from_raw(1000569006),
            p_next: std::ptr::null(),
            input: VkClusterAccelerationStructureInputInfoNV {
                s_type: vk::StructureType::from_raw(1000569005),
                p_next: std::ptr::null(),
                max_acceleration_structure_count: num_clusters,
                flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
                op_type: VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV,
                op_mode: VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV,
                op_input: VkClusterAccelerationStructureOpInputNV {
                    p_triangle_clusters: &tri_in,
                },
            },
            dst_implicit_data: clas_implicit_da,
            scratch_data: scratch_da,
            dst_addresses_array: vk::StridedDeviceAddressRegionKHR {
                device_address: clas_addrs_da,
                stride: 8,
                size: (num_clusters as u64) * 8,
            },
            dst_sizes_array: vk::StridedDeviceAddressRegionKHR::default(),
            src_infos_array: vk::StridedDeviceAddressRegionKHR {
                device_address: self.src_cluster_infos_buf.device_address(device),
                stride: info_stride as u64,
                size: (num_clusters as u64) * (info_stride as u64),
            },
            src_infos_count: meta_da + 64,
            address_resolution_flags: 0,
        };
        (clas_ext.cmd_build_indirect)(cb, &cmd1);

        device.raw.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::builder()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(
                    vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                        | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                )
                .build()],
            &[],
            &[],
        );

        let blas_in = VkClusterAccelerationStructureClustersBottomLevelInputNV {
            s_type: vk::StructureType::from_raw(1000569002),
            p_next: std::ptr::null(),
            max_total_cluster_count: num_clusters,
            max_cluster_count_per_acceleration_structure: num_clusters,
        };
        let blas_info_stride =
            std::mem::size_of::<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV>()
                as u64;
        let cmd2 = VkClusterAccelerationStructureCommandsInfoNV {
            s_type: vk::StructureType::from_raw(1000569006),
            p_next: std::ptr::null(),
            input: VkClusterAccelerationStructureInputInfoNV {
                s_type: vk::StructureType::from_raw(1000569005),
                p_next: std::ptr::null(),
                max_acceleration_structure_count: 1,
                flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
                op_type: VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV,
                op_mode: VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV,
                op_input: VkClusterAccelerationStructureOpInputNV {
                    p_clusters_bottom_level: &blas_in,
                },
            },
            dst_implicit_data: blas_implicit_da,
            scratch_data: scratch_da,
            dst_addresses_array: vk::StridedDeviceAddressRegionKHR {
                device_address: self.blas_dst_addr_buf.device_address(device),
                stride: 8,
                size: 8,
            },
            dst_sizes_array: vk::StridedDeviceAddressRegionKHR::default(),
            src_infos_array: vk::StridedDeviceAddressRegionKHR {
                device_address: meta_da,
                stride: blas_info_stride,
                size: blas_info_stride,
            },
            src_infos_count: meta_da + 128,
            address_resolution_flags: 0,
        };
        (clas_ext.cmd_build_indirect)(cb, &cmd2);

        device.raw.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::builder()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(
                    vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::HOST_READ,
                )
                .build()],
            &[],
            &[],
        );
    }

    pub fn commit_built_blas_address(&self) -> u64 {
        let slice = self.blas_dst_addr_buf.allocation.mapped_slice().unwrap();
        let addr = u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]);
        self.blas_address_slot
            .store(addr, std::sync::atomic::Ordering::Release);
        addr
    }
}
