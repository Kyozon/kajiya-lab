#ifndef MESH_HLSL
#define MESH_HLSL

#include "pack_unpack.hlsl"

struct VertexPacked {
	float4 data0;
};

struct Mesh {
    uint vertex_core_offset;
    uint vertex_uv_offset;
    uint vertex_mat_offset;
    uint vertex_aux_offset;
    uint vertex_tangent_offset;
    uint mat_data_offset;
    uint index_offset;
    uint flags;
};

struct Vertex {
    float3 position;
    float3 normal;
};

// TODO: nuke
float3 unpack_unit_direction_11_10_11(uint pck) {
    return float3(
        float(pck & ((1u << 11u)-1u)) * (2.0f / float((1u << 11u)-1u)) - 1.0f,
        float((pck >> 11u) & ((1u << 10u)-1u)) * (2.0f / float((1u << 10u)-1u)) - 1.0f,
        float((pck >> 21u)) * (2.0f / float((1u << 11u)-1u)) - 1.0f
    );
}

Vertex unpack_vertex(VertexPacked p) {
    Vertex res;
    res.position = p.data0.xyz;
    res.normal = unpack_unit_direction_11_10_11(asuint(p.data0.w));
    return res;
}

VertexPacked pack_vertex(Vertex v) {
    VertexPacked p;
    p.data0.xyz = v.position;
    p.data0.w = pack_normal_11_10_11(v.normal);
    return p;
}

float2 unpack_uv_unorm16(uint p) {
    return float2(float(p & 0xffffu), float(p >> 16u)) * (1.0 / 65535.0);
}

float4 unpack_color_rgba8(uint p) {
    return float4(
        float(p & 255u),
        float((p >> 8u) & 255u),
        float((p >> 16u) & 255u),
        float((p >> 24u) & 255u)
    ) * (1.0 / 255.0);
}

float4 unpack_tangent_10_10_10_2(uint p) {
    float3 v = float3(
        float(p & 1023u),
        float((p >> 10u) & 1023u),
        float((p >> 20u) & 1023u)
    ) * (2.0 / 1023.0) - 1.0;
    float w = ((p >> 30u) & 1u) != 0u ? 1.0 : -1.0;
    return float4(normalize(v), w);
}

static const uint MESH_MATERIAL_FLAG_EMISSIVE_USED_AS_LIGHT = 1;
// Per-vertex roughness in the RGBA8 `COLOR_0` alpha (`masks.bin` roughness_u8).
static const uint MESH_MATERIAL_FLAG_VERTEX_ALPHA_ROUGHNESS = 2;

struct MeshMaterial {
    float base_color_mult[4];
    uint normal_map;
    uint spec_map;
    uint albedo_map;
    uint emissive_map;
    float roughness_mult;
    float metalness_factor;
    float emissive[3];
    uint flags;
    float map_transforms[6 * 4];
};

float2 transform_material_uv(MeshMaterial mat, float2 uv, uint map_idx) {
    uint xo = map_idx * 6;
    float2x2 rot_scl = float2x2(mat.map_transforms[xo+0], mat.map_transforms[xo+1], mat.map_transforms[xo+2], mat.map_transforms[xo+3]);
    float2 offset = float2(mat.map_transforms[xo+4], mat.map_transforms[xo+5]);
    return mul(rot_scl, uv) + offset;
}


#endif