#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
#define lerp mix
// @atmosphere
#undef lerp

struct Group {
    device const packed_float3 *p;
    device const packed_float3 *normal;
    device const ushort4 *color;
    device const ushort2 *uv;
    device const uint *indices;
};
struct KjHit { float3 p, ng, n, color; float alpha; bool valid; };

KjHit kj_intersect(float3 p, float3 w, uint bounce, instance_acceleration_structure scene,
                   device const Group *groups) {
    intersector<triangle_data,instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    auto hit = query.intersect(ray(p,w,.0001f,1e8f),scene,0xff);
    KjHit h = {};
    if (hit.type==intersection_type::none) return h;
    h.valid=true;
    device const Group& g = groups[hit.instance_id];
    device const uint* ix = g.indices + hit.primitive_id*3;
    float2 uv = hit.triangle_barycentric_coord;
    float3 b = float3(1-uv.x-uv.y,uv);
    float3 a = g.p[ix[0]], d = g.p[ix[1]], e = g.p[ix[2]];
    h.p = a*b.x+d*b.y+e*b.z;
    h.ng = normalize(cross(d-a,e-a));
    float rough = 0;
    for (uint i=0; i<3; ++i) {
        h.n += b[i]*float3(g.normal[ix[i]]);
        h.color += b[i]*float3(g.color[ix[i]].xyz)/65535.f;
        rough += b[i]*float(g.uv[ix[i]].x)/65535.f;
    }
    h.n = dot(h.n,h.n)>1e-10f ? normalize(h.n) : h.ng;
    rough = saturate((rough*256.f-.5f)/255.f);
    h.alpha = rough*rough;
    return h;
}

bool kj_occluded(float3 p, float3 w, instance_acceleration_structure scene,
                 device const Group *groups) {
    intersector<triangle_data,instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    query.accept_any_intersection(true);
    return query.intersect(ray(p,w,.0001f,1e8f),scene,0xff).type!=intersection_type::none;
}

// @stone
// @display
struct Camera { float4 eye, right, up, forward, sun, parameters, flags, options; };
kernel void stone_pt(instance_acceleration_structure scene [[buffer(0)]],
              device const Group *groups [[buffer(1)]],
              constant Camera &c [[buffer(2)]],
              texture2d<float,access::write> output [[texture(0)]],
              texture2d<float,access::read_write> accum [[texture(1)]],
              uint2 xy [[thread_position_in_grid]]) {
    uint width = output.get_width(), height = output.get_height();
    if (xy.x>=width || xy.y>=height) return;
    uint index = uint(c.options.z);
    uint state = (xy.x+xy.y*width) ^ ((index+1u)*0x9e3779b9u);
    float u = kj_random(state);
    float2 jitter = float2(u,kj_random(state));
    float2 st = ((float2(xy)+jitter)/float2(width,height))*2.f-1.f;
    float3 w = normalize(c.forward.xyz+c.right.xyz*st.x/c.right.w-c.up.xyz*st.y/c.up.w);
    float3 value = kj_stone(c.eye.xyz,w,normalize(c.sun.xyz),c.options.x,
                            c.options.y>0,c.flags.w>0,c.flags.y>0,c.parameters.w,state,scene,groups);
    if (!all(isfinite(value))) value=float3(0);
    float3 mean = index ? mix(accum.read(xy).xyz,value,1.f/(index+1.f)) : value;
    accum.write(float4(mean,1),xy);
    output.write(float4(kj_display(mean*c.parameters.y,c.parameters.z),1),xy);
}
