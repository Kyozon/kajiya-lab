struct KjHit { float3 p, ng, n, color; float alpha; bool valid; };
KjHit kj_intersect(float3 p, float3 w, uint bounce) {
    GbufferPathVertex hit = GbufferRaytrace::with_ray(new_ray(p,w,1e-4,FLT_MAX))
        .with_cone(pixel_ray_cone_from_image_height(DispatchRaysDimensions().y))
        .with_cull_back_faces(false).with_path_length(bounce).trace(acceleration_structure);
    KjHit h = (KjHit)0;
    h.valid = hit.is_hit;
    if (h.valid) {
        GbufferData g = hit.gbuffer_packed.unpack();
        h.p = hit.position;
        h.ng = unpack_normal_11_10_11(asfloat(hit.geometric_normal));
        h.n = g.normal;
        h.color = g.albedo;
        h.alpha = g.roughness;
    }
    return h;
}
bool kj_occluded(float3 p, float3 w) {
    return rt_is_shadowed(acceleration_structure,new_ray(p,w,1e-4,FLT_MAX));
}
#include "stone.hlsl"
