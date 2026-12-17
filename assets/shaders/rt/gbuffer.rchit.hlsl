#include "../inc/math.hlsl"
#include "../inc/samplers.hlsl"
#include "../inc/mesh.hlsl"
#include "../inc/pack_unpack.hlsl"
#include "../inc/frame_constants.hlsl"
#include "../inc/bindless.hlsl"
#include "../inc/rt.hlsl"
#include "../inc/zion_micro_detail.hlsl"

#if KAJIYA_HAS_CLAS_NV
[[vk::ext_capability(5437)]]
[[vk::ext_extension("SPV_NV_cluster_acceleration_structure")]]
[[vk::ext_builtin_input(5436)]]
static const int g_ClusterIDNV;
#endif

[[vk::binding(0, 3)]] RaytracingAccelerationStructure acceleration_structure;

struct RayHitAttrib {
    float2 bary;
};

float twice_triangle_area(float3 p0, float3 p1, float3 p2) {
    return length(cross(p1 - p0, p2 - p0));
}

float twice_uv_area(float2 t0, float2 t1, float2 t2) {
    return abs((t1.x - t0.x) * (t2.y - t0.y) - (t2.x - t0.x) * (t1.y - t0.y));
}

struct BindlessTextureWithLod {
    Texture2D tex;
    float lod;
};

// https://media.contentapi.ea.com/content/dam/ea/seed/presentations/2019-ray-tracing-gems-chapter-20-akenine-moller-et-al.pdf
BindlessTextureWithLod compute_texture_lod(uint bindless_texture_idx, float triangle_constant, float3 ray_direction, float3 surf_normal, float cone_width) {
    // Not using `GetDimensions` as it's buggy on AMD.
    float2 wh = bindless_texture_sizes[bindless_texture_idx].xy;

    float lambda = triangle_constant;
    lambda += log2(abs(cone_width));
    lambda += 0.5 * log2(wh.x * wh.y);

    // TODO: This blurs a lot at grazing angles; do aniso.
    lambda -= log2(abs(dot(normalize(ray_direction), surf_normal)));

    BindlessTextureWithLod res;
    res.tex = bindless_textures[NonUniformResourceIndex(bindless_texture_idx)];
    res.lod = lambda;
    return res;
}

[shader("closesthit")]
void main(inout GbufferRayPayload payload: SV_RayPayload, in RayHitAttrib attrib: SV_IntersectionAttributes) {
    float3 hit_point = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    const float hit_dist = length(hit_point - WorldRayOrigin());

    float3 barycentrics = float3(1.0 - attrib.bary.x - attrib.bary.y, attrib.bary.x, attrib.bary.y);

    //Mesh mesh = meshes[InstanceIndex() / 2];
    Mesh mesh = meshes[InstanceID()];

#if KAJIYA_HAS_CLAS_NV
    const uint prim_idx = (g_ClusterIDNV >= 0) ? (uint(g_ClusterIDNV) * 64u + PrimitiveIndex()) : PrimitiveIndex();
#else
    const uint prim_idx = PrimitiveIndex();
#endif

    // Indices of the triangle
    uint3 ind = uint3(
        vertices.Load((prim_idx * 3 + 0) * sizeof(uint) + mesh.index_offset),
        vertices.Load((prim_idx * 3 + 1) * sizeof(uint) + mesh.index_offset),
        vertices.Load((prim_idx * 3 + 2) * sizeof(uint) + mesh.index_offset)
    );

    Vertex v0 = unpack_vertex(VertexPacked(asfloat(vertices.Load4(ind.x * sizeof(float4) + mesh.vertex_core_offset))));
    Vertex v1 = unpack_vertex(VertexPacked(asfloat(vertices.Load4(ind.y * sizeof(float4) + mesh.vertex_core_offset))));
    Vertex v2 = unpack_vertex(VertexPacked(asfloat(vertices.Load4(ind.z * sizeof(float4) + mesh.vertex_core_offset))));
    float3 normal = v0.normal * barycentrics.x + v1.normal * barycentrics.y + v2.normal * barycentrics.z;

    const float3 surf_normal_os = normalize(cross(v1.position - v0.position, v2.position - v0.position));
    const float3 surf_normal_ws = normalize(mul(ObjectToWorld3x4(), float4(surf_normal_os, 0.0)));
    payload.geometric_normal = asuint(pack_normal_11_10_11(
        dot(surf_normal_ws, WorldRayDirection()) > 0 ? -surf_normal_ws : surf_normal_ws));

    if (frame_constants.render_overrides.has_flag(RenderOverrideFlags::FORCE_FACE_NORMALS)) {
        normal = surf_normal_os;
    }

    float4 v_color = 1.0.xxxx;
    if (mesh.vertex_aux_offset != 0) {
        float4 vc0 = unpack_color_rgba8(vertices.Load(ind.x * sizeof(uint) + mesh.vertex_aux_offset));
        float4 vc1 = unpack_color_rgba8(vertices.Load(ind.y * sizeof(uint) + mesh.vertex_aux_offset));
        float4 vc2 = unpack_color_rgba8(vertices.Load(ind.z * sizeof(uint) + mesh.vertex_aux_offset));
        v_color = vc0 * barycentrics.x + vc1 * barycentrics.y + vc2 * barycentrics.z;
    }

    float2 uv0 = (mesh.flags & 1u) != 0u
        ? unpack_uv_unorm16(vertices.Load(ind.x * sizeof(uint) + mesh.vertex_uv_offset))
        : asfloat(vertices.Load2(ind.x * sizeof(float2) + mesh.vertex_uv_offset));
    float2 uv1 = (mesh.flags & 1u) != 0u
        ? unpack_uv_unorm16(vertices.Load(ind.y * sizeof(uint) + mesh.vertex_uv_offset))
        : asfloat(vertices.Load2(ind.y * sizeof(float2) + mesh.vertex_uv_offset));
    float2 uv2 = (mesh.flags & 1u) != 0u
        ? unpack_uv_unorm16(vertices.Load(ind.z * sizeof(uint) + mesh.vertex_uv_offset))
        : asfloat(vertices.Load2(ind.z * sizeof(float2) + mesh.vertex_uv_offset));
    float2 uv = uv0 * barycentrics.x + uv1 * barycentrics.y + uv2 * barycentrics.z;

    const float cone_width = payload.ray_cone.width_at_t(hit_dist);
    const float3 v0_pos_ws = mul(ObjectToWorld3x4(), float4(v0.position, 1.0));
    const float3 v1_pos_ws = mul(ObjectToWorld3x4(), float4(v1.position, 1.0));
    const float3 v2_pos_ws = mul(ObjectToWorld3x4(), float4(v2.position, 1.0));
    const float lod_triangle_constant = 0.5 * log2(twice_uv_area(uv0, uv1, uv2) / twice_triangle_area(v0_pos_ws, v1_pos_ws, v2_pos_ws)) + frame_constants.render_overrides.tex_lod_bias;

    uint material_id = mesh.vertex_mat_offset != 0 ? vertices.Load(ind.x * sizeof(uint) + mesh.vertex_mat_offset) : 0;
    MeshMaterial material = vertices.Load<MeshMaterial>(mesh.mat_data_offset + material_id * sizeof(MeshMaterial));

    float2 albedo_uv = transform_material_uv(material, uv, 0);
    const BindlessTextureWithLod albedo_tex =
        compute_texture_lod(material.albedo_map, lod_triangle_constant, WorldRayDirection(), surf_normal_ws, cone_width);

    float3 albedo =
        albedo_tex.tex.SampleLevel(sampler_llr, albedo_uv, albedo_tex.lod).xyz
        * float4(material.base_color_mult).xyz
        * v_color.rgb
        * frame_constants.render_overrides.albedo_mult;

    float2 spec_uv = transform_material_uv(material, uv, 2);
    const BindlessTextureWithLod spec_tex =
        compute_texture_lod(material.spec_map, lod_triangle_constant, WorldRayDirection(), surf_normal_ws, cone_width);
    float4 metalness_roughness = spec_tex.tex.SampleLevel(sampler_llr, spec_uv, spec_tex.lod);
    float perceptual_roughness = material.roughness_mult * metalness_roughness.x;

    // Per-vertex roughness (masks.bin roughness_u8): the ORM G channel is centered at
    // 0.89, so modulating the sampled texel by (v_color.a - 0.89) reproduces the baked
    // per-vertex + high-pass grain roughness.
    if ((material.flags & MESH_MATERIAL_FLAG_VERTEX_ALPHA_ROUGHNESS) != 0u) {
        perceptual_roughness = saturate(v_color.a + (perceptual_roughness - 0.89));
    }

    if (frame_constants.render_overrides.has_flag(RenderOverrideFlags::RIVER_30C)) {
        // 30C encodes perceptual roughness at the centres of a 256-entry ramp.
        perceptual_roughness = saturate((uv.x * 256.0 - 0.5) / 255.0);
        albedo = v_color.rgb * frame_constants.render_overrides.albedo_mult;
        if (frame_constants.render_overrides.has_flag(RenderOverrideFlags::RIVER_CLAY)) {
            albedo = float3(.68,.64,.57);
            perceptual_roughness = .87;
        }
    }
    float roughness = clamp(perceptual_roughness_to_roughness(perceptual_roughness), 1e-4, 1.0);
    float metalness = metalness_roughness.y * material.metalness_factor;

    if (frame_constants.render_overrides.has_flag(RenderOverrideFlags::NO_METAL)) {
        metalness = 0;
    }

    if (frame_constants.render_overrides.material_roughness_scale <= 1) {
        roughness *= frame_constants.render_overrides.material_roughness_scale;
    } else {
        roughness = square(lerp(sqrt(roughness), 1.0, 1.0 - 1.0 / frame_constants.render_overrides.material_roughness_scale));
    }

    bool bedded = payload.path_length == 0
        && frame_constants.render_overrides.has_flag(RenderOverrideFlags::ZION_BEDDED)
        && (material.flags & MESH_MATERIAL_FLAG_VERTEX_ALPHA_ROUGHNESS) != 0u;
    bool use_normals = !frame_constants.render_overrides.has_flag(RenderOverrideFlags::NO_NORMAL_MAPS)
        && !frame_constants.render_overrides.has_flag(RenderOverrideFlags::FORCE_FACE_NORMALS);
    if (bedded && use_normals) {
        const BindlessTextureWithLod normal_tex =
            compute_texture_lod(material.normal_map, lod_triangle_constant, WorldRayDirection(), surf_normal_ws, cone_width);
        float2 slope = normal_tex.tex.SampleLevel(sampler_llr, uv, normal_tex.lod + .65).xy * 2.0 - 1.0;
        normal = zion_slab_normal(normalize(normal), slope);
    }

    float2 emissive_uv = transform_material_uv(material, uv, 3);
    const BindlessTextureWithLod emissive_tex =
        compute_texture_lod(material.emissive_map, lod_triangle_constant, WorldRayDirection(), surf_normal_ws, cone_width);

    float3 emissive = 0;

    // Only allow emissive if this is not a light
    // ... except then still allow it if the path is currently tracing from the eye,
    // since we need the direct contribution of the light's surface to the screen.
    if (0 == payload.path_length || 0 == (material.flags & MESH_MATERIAL_FLAG_EMISSIVE_USED_AS_LIGHT)) {
        emissive = 1.0.xxx
            * emissive_tex.tex.SampleLevel(sampler_llr, emissive_uv, emissive_tex.lod).rgb
            * float3(material.emissive)
            * instance_dynamic_parameters_dyn[InstanceIndex()].emissive_multiplier
            * frame_constants.pre_exposure;
    }

    GbufferData gbuffer = GbufferData::create_zero();
    gbuffer.albedo = albedo;
    gbuffer.normal = normalize(mul(ObjectToWorld3x4(), float4(normal, 0.0)));
    gbuffer.roughness = roughness;
    gbuffer.metalness = metalness;
    gbuffer.emissive = emissive;

    // Force double-sided
    if (dot(WorldRayDirection(), gbuffer.normal) > 0) {
        gbuffer.normal *= -1;
    }

    if (bedded) {
        float footprint = cone_width / (.3 * max(.24, abs(dot(WorldRayDirection(), surf_normal_ws))));
        zion_bedding(hit_point, footprint, use_normals,
            frame_constants.render_overrides.has_flag(RenderOverrideFlags::ZION_MINERAL),
            gbuffer.normal, gbuffer.albedo, gbuffer.roughness);
    }

    [branch]
    if (0 == payload.path_length
        && (material.flags & MESH_MATERIAL_FLAG_VERTEX_ALPHA_ROUGHNESS) != 0u
        && cone_width < 0.025
        && !frame_constants.render_overrides.has_flag(RenderOverrideFlags::DISABLE_SUB_MM_DETAIL)
        && !frame_constants.render_overrides.has_flag(RenderOverrideFlags::FORCE_FACE_NORMALS))
    {
        float grazing = max(0.24, abs(dot(normalize(WorldRayDirection()), surf_normal_ws)));
        float true_px = (cone_width * (1.0 / 0.3)) / grazing;
        int3 v0_m = int3(floor(v0_pos_ws));
        float3 rel_sum = (v0_pos_ws - float3(v0_m)) * barycentrics.x
            + (v1_pos_ws - float3(v0_m)) * barycentrics.y
            + (v2_pos_ws - float3(v0_m)) * barycentrics.z;
        int3 off_m = int3(floor(rel_sum));
        int3 base_m = v0_m + off_m;
        float3 rel_m = rel_sum - float3(off_m);
        zion_apply_sub_mm_detail(base_m, rel_m, true_px, gbuffer.normal, gbuffer.albedo, gbuffer.roughness);
        if (dot(WorldRayDirection(), gbuffer.normal) > 0) {
            gbuffer.normal = normalize(gbuffer.normal - WorldRayDirection() * dot(WorldRayDirection(), gbuffer.normal) * 1.05);
        }
    }

    //gbuffer.albedo = float3(0.966653, 0.802156, 0.323968); // Au from Mitsuba

    payload.gbuffer_packed = gbuffer.pack();
    payload.t = RayTCurrent();
}
