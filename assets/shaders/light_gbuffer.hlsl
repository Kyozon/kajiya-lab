#include "inc/samplers.hlsl"
#include "inc/frame_constants.hlsl"
#include "inc/pack_unpack.hlsl"
#include "inc/rt.hlsl"
#include "inc/brdf.hlsl"
#include "inc/brdf_lut.hlsl"
#include "inc/layered_brdf.hlsl"
#include "inc/uv.hlsl"
#include "inc/bindless_textures.hlsl"
#include "rtr/rtr_settings.hlsl"
#include "wrc/wrc_settings.hlsl"
#include "ircache/bindings.hlsl"
#include "wrc/bindings.hlsl"
#include "rtdgi/near_field_settings.hlsl"

#include "inc/hash.hlsl"
#include "inc/color.hlsl"

#define USE_RTR 1
#define USE_RTDGI 1

// Loses rim lighting on rough surfaces, but can be cleaner, especially without reflection restir
// ...
// Some of that rim lighting seems to be rtr ReSTIR artifacts though :S Needs investigation.
#define USE_DIFFUSE_GI_FOR_ROUGH_SPEC 0
#define USE_DIFFUSE_GI_FOR_ROUGH_SPEC_MIN_ROUGHNESS 0.7

[[vk::binding(0)]] Texture2D<float4> gbuffer_tex;
[[vk::binding(1)]] Texture2D<float> depth_tex;
[[vk::binding(2)]] Texture2D<float> shadow_mask_tex;
[[vk::binding(3)]] Texture2D<float4> rtr_tex;
[[vk::binding(4)]] Texture2D<float4> rtdgi_tex;
DEFINE_IRCACHE_BINDINGS(5, 6, 7, 8, 9, 10, 11, 12, 13)
DEFINE_WRC_BINDINGS(14)
[[vk::binding(15)]] RWTexture2D<float4> temporal_output_tex;
[[vk::binding(16)]] RWTexture2D<float4> output_tex;
[[vk::binding(17)]] TextureCube<float4> unconvolved_sky_cube_tex;
[[vk::binding(18)]] TextureCube<float4> sky_cube_tex;
[[vk::binding(19)]] cbuffer _ {
    float4 output_tex_size;
    uint debug_shading_mode;
    uint debug_show_wrc;
};

#define IRCACHE_LOOKUP_DONT_KEEP_ALIVE
#include "ircache/lookup.hlsl"
#include "wrc/lookup.hlsl"
#include "wrc/wrc_intersect_probe_grid.hlsl"

#define SHADING_MODE_DEFAULT 0
#define SHADING_MODE_NO_TEXTURES 1
#define SHADING_MODE_DIFFUSE_GI 2
#define SHADING_MODE_REFLECTIONS 3
#define SHADING_MODE_RTX_OFF 4
#define SHADING_MODE_IRCACHE 5

#include "inc/atmosphere.hlsl"
#include "inc/sun.hlsl"

float hlsl_hash3(float3 p) {
    p = frac(p * 0.3183099 + 0.1);
    p *= 17.0;
    return frac(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float hlsl_vnoise(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hlsl_hash3(i + float3(0, 0, 0));
    float n100 = hlsl_hash3(i + float3(1, 0, 0));
    float n010 = hlsl_hash3(i + float3(0, 1, 0));
    float n110 = hlsl_hash3(i + float3(1, 1, 0));
    float n001 = hlsl_hash3(i + float3(0, 0, 1));
    float n101 = hlsl_hash3(i + float3(1, 0, 1));
    float n011 = hlsl_hash3(i + float3(0, 1, 1));
    float n111 = hlsl_hash3(i + float3(1, 1, 1));
    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    float nxy0 = lerp(nx00, nx10, f.y);
    float nxy1 = lerp(nx01, nx11, f.y);
    return lerp(nxy0, nxy1, f.z);
}

float hlsl_fbm3(float3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * hlsl_vnoise(p);
        p = p * 2.03 + float3(13.7, 29.3, 7.1);
        a *= 0.5;
    }
    return v;
}

float3 srgb_to_kajiya_hdr(float3 c_srgb) {
    float3 c_lin = pow(saturate(c_srgb), 2.2);
    return c_lin / max(1.0 - 0.55 * c_lin, 0.25);
}

[numthreads(8, 8, 1)]
void main(in uint2 px : SV_DispatchThreadID) {
    float2 uv = get_uv(px, output_tex_size);
    uint rng = hash3(uint3(px, frame_constants.frame_index));

    RayDesc outgoing_ray;
    const ViewRayContext view_ray_context = ViewRayContext::from_uv(uv);
    {
        outgoing_ray = new_ray(
            view_ray_context.ray_origin_ws(), 
            view_ray_context.ray_dir_ws(),
            0.0,
            FLT_MAX
        );
    }

    const float depth = depth_tex[px];

    if (debug_show_wrc) {
        float4 hit_color = wrc_intersect_probe_grid(
            outgoing_ray.Origin,
            outgoing_ray.Direction,
            -depth_to_view_z(depth) * length(view_ray_context.ray_dir_vs_h.xyz)
        );

        if (hit_color.a != 0) {
            output_tex[px] = hit_color;
            return;
        }
    }

    if (depth == 0.0) {
        if (frame_constants.render_overrides.has_flag(RenderOverrideFlags::BLACK_BACKGROUND)) {
            temporal_output_tex[px] = float4(0, 0, 0, 1);
            output_tex[px] = float4(0, 0, 0, 1);
            return;
        }
        // Render the sun disk

        // Allow the size to be changed, but don't go below the real sun's size,
        // so that we have something in the sky.
        const float real_sun_angular_radius = 0.53 * 0.5 * PI / 180.0;
        const float sun_angular_radius_cos = min(cos(real_sun_angular_radius), frame_constants.sun_angular_radius_cos);

        // Conserve the sun's energy by making it dimmer as it increases in size
        // Note that specular isn't quite correct with this since we're not using area lights.
        float current_sun_angular_radius = acos(sun_angular_radius_cos);
        float sun_radius_ratio = real_sun_angular_radius / current_sun_angular_radius;

        float3 output = unconvolved_sky_cube_tex.SampleLevel(sampler_llr, outgoing_ray.Direction, 0).rgb;
        if (dot(outgoing_ray.Direction, SUN_DIRECTION) > sun_angular_radius_cos) {
            // TODO: what's the correct value?
            output += 800 * sun_color_in_direction(outgoing_ray.Direction) * sun_radius_ratio * sun_radius_ratio;
        }
        
        temporal_output_tex[px] = float4(output, 1);
        output_tex[px] = float4(output, 1);
        return;
    }

    float4 pt_cs = float4(uv_to_cs(uv), depth, 1.0);
    float4 pt_ws = mul(frame_constants.view_constants.view_to_world, mul(frame_constants.view_constants.sample_to_view, pt_cs));
    pt_ws /= pt_ws.w;

    const float3 to_light_norm = SUN_DIRECTION;
    /*const float3 to_light_norm = sample_sun_direction(
        float2(uint_to_u01_float(hash1_mut(rng)), uint_to_u01_float(hash1_mut(rng))),
        true
    );*/

    float shadow_mask = shadow_mask_tex[px].x;

    [branch]
    if (debug_shading_mode == SHADING_MODE_RTX_OFF) {
        shadow_mask = 1;
    }

    GbufferData gbuffer = GbufferDataPacked::from_uint4(asuint(gbuffer_tex[px])).unpack();

    [branch]
    if (debug_shading_mode == SHADING_MODE_NO_TEXTURES) {
        gbuffer.albedo = 0.5;
    }

    const float3x3 tangent_to_world = build_orthonormal_basis(gbuffer.normal);
    const float3 wi = mul(to_light_norm, tangent_to_world);
    float3 wo = mul(-outgoing_ray.Direction, tangent_to_world);

    // Hack for shading normals facing away from the outgoing ray's direction:
    // We flip the outgoing ray along the shading normal, so that the reflection's curvature
    // continues, albeit at a lower rate.
    if (wo.z < 0.0) {
        wo.z *= -0.25;
        wo = normalize(wo);
    }

    LayeredBrdf brdf = LayeredBrdf::from_gbuffer_ndotv(gbuffer, wo.z);
    const float3 brdf_value = brdf.evaluate_directional_light(wo, wi) * max(0.0, wi.z);
    const float3 light_radiance = shadow_mask * SUN_COLOR;
    float3 total_radiance = brdf_value * light_radiance;

    total_radiance += gbuffer.emissive;

    float3 gi_irradiance = 0.0.xxx;

    if (debug_shading_mode != SHADING_MODE_RTX_OFF) {
        if (USE_RTDGI) {
            gi_irradiance = rtdgi_tex[px].rgb;
        }
    }

    total_radiance += gi_irradiance
        * brdf.diffuse_brdf.albedo
        #if !LAYERED_BRDF_FORCE_DIFFUSE_ONLY
            * brdf.energy_preservation.preintegrated_transmission_fraction
        #endif
        ;

    if (USE_RTR && !LAYERED_BRDF_FORCE_DIFFUSE_ONLY && debug_shading_mode != SHADING_MODE_RTX_OFF) {
        float3 rtr_radiance;

        #if !RTR_RENDER_SCALED_BY_FG
            rtr_radiance = rtr_tex[px].xyz * brdf.energy_preservation.preintegrated_reflection;
        #else
            rtr_radiance = rtr_tex[px].xyz;
        #endif

        if (USE_DIFFUSE_GI_FOR_ROUGH_SPEC) {
            rtr_radiance = lerp(
                rtr_radiance,
                gi_irradiance * brdf.energy_preservation.preintegrated_reflection,
                smoothstep(USE_DIFFUSE_GI_FOR_ROUGH_SPEC_MIN_ROUGHNESS, lerp(USE_DIFFUSE_GI_FOR_ROUGH_SPEC_MIN_ROUGHNESS, 1.0, 0.5), gbuffer.roughness));
        }

        [branch]
        if (debug_shading_mode == SHADING_MODE_NO_TEXTURES) {
            GbufferData true_gbuffer = GbufferDataPacked::from_uint4(asuint(gbuffer_tex[px])).unpack();
            LayeredBrdf true_brdf = LayeredBrdf::from_gbuffer_ndotv(true_gbuffer, wo.z);
            rtr_radiance /= true_brdf.energy_preservation.preintegrated_reflection;
        }
        
        total_radiance += rtr_radiance;
    }

    temporal_output_tex[px] = float4(total_radiance, 1.0);

    float3 output = total_radiance;

    [branch]
    if (debug_shading_mode == SHADING_MODE_REFLECTIONS) {
        #if !RTR_RENDER_SCALED_BY_FG
            output = rtr_tex[px].xyz * brdf.energy_preservation.preintegrated_reflection;
        #else
            output = rtr_tex[px].xyz;
        #endif

        if (USE_DIFFUSE_GI_FOR_ROUGH_SPEC) {
            output = lerp(
                output,
                gi_irradiance * brdf.energy_preservation.preintegrated_reflection,
                smoothstep(USE_DIFFUSE_GI_FOR_ROUGH_SPEC_MIN_ROUGHNESS, 1.0, gbuffer.roughness));
        }

        GbufferData true_gbuffer = GbufferDataPacked::from_uint4(asuint(gbuffer_tex[px])).unpack();
        LayeredBrdf true_brdf = LayeredBrdf::from_gbuffer_ndotv(true_gbuffer, wo.z);
        output /= true_brdf.energy_preservation.preintegrated_reflection;
    }

    [branch]
    if (debug_shading_mode == SHADING_MODE_DIFFUSE_GI) {
        output = gi_irradiance;
    }

    [branch]
    if (debug_shading_mode == SHADING_MODE_IRCACHE) {
        output = brdf_value * light_radiance * 0;
        output += IrcacheLookupParams::create(get_eye_position(), pt_ws.xyz, gbuffer.normal).lookup(rng);

        if (px.y < 50) {
            const uint entry_count = ircache_meta_buf.Load(IRCACHE_META_ENTRY_COUNT);
            const uint entry_alloc_count = ircache_meta_buf.Load(IRCACHE_META_ALLOC_COUNT);
            
            const float u = float(px.x + 0.5) * output_tex_size.z;

            const uint MAX_ENTRY_COUNT = 64 * 1024;
            
            if (px.y < 25) {
                if (entry_alloc_count > u * MAX_ENTRY_COUNT) {
                    output = float3(0.05, 1, .2) * 4;
                }
            } else {
                if (entry_count > u * MAX_ENTRY_COUNT) {
                    output = float3(1, 0.1, 0.05) * 4;
                }
            }

            // Ticks every 16k
            if (frac(u * 16) < output_tex_size.z * 32) {
                output = float3(1, 1, 0) * 10;
            }
        }
    }

    //output = gbuffer.albedo;
    [branch]
    if (debug_shading_mode >= 10 && debug_shading_mode <= 19) {
        int2 max_px = int2(output_tex_size.xy) - 1;
        int2 px_l = clamp(int2(px) + int2(-1, 0), int2(0, 0), max_px);
        int2 px_r = clamp(int2(px) + int2( 1, 0), int2(0, 0), max_px);
        int2 px_d = clamp(int2(px) + int2( 0,-1), int2(0, 0), max_px);
        int2 px_u = clamp(int2(px) + int2( 0, 1), int2(0, 0), max_px);

        float3 N = normalize(gbuffer.normal);
        float3 N_lx = depth_tex[px_l] > 0.0 ? normalize(GbufferDataPacked::from_uint4(asuint(gbuffer_tex[px_l])).unpack().normal) : N;
        float3 N_rx = depth_tex[px_r] > 0.0 ? normalize(GbufferDataPacked::from_uint4(asuint(gbuffer_tex[px_r])).unpack().normal) : N;
        float3 N_dy = depth_tex[px_d] > 0.0 ? normalize(GbufferDataPacked::from_uint4(asuint(gbuffer_tex[px_d])).unpack().normal) : N;
        float3 N_uy = depth_tex[px_u] > 0.0 ? normalize(GbufferDataPacked::from_uint4(asuint(gbuffer_tex[px_u])).unpack().normal) : N;

        float curv = saturate(2.4 * (length(N_rx - N_lx) + length(N_uy - N_dy)));
        float clay_lit = lerp(0.36, 1.06, saturate(dot(N, to_light_norm) * 0.62 + 0.38) * lerp(0.52, 1.0, shadow_mask));

        bool is_km = abs(pt_ws.x) > 500.0 || abs(pt_ws.z) > 500.0;
        float3 P = is_km ? pt_ws.xyz : pt_ws.xyz * 22.0;

        if (debug_shading_mode == 10) {
            output = srgb_to_kajiya_hdr(N * 0.5 + 0.5);
        } else if (debug_shading_mode == 11) {
            float h_u = is_km ? saturate((pt_ws.y + 180.0) / 560.0) : saturate(pt_ws.y / 14.0);
            float3 elev_col = h_u < 0.5
                ? lerp(float3(0.04, 0.08, 0.20), float3(0.06, 0.28, 0.32), h_u * 2.0)
                : lerp(float3(0.06, 0.28, 0.32), float3(0.32, 0.24, 0.15), (h_u - 0.5) * 2.0);
            float curv_raw = length(N_rx - N_lx) + length(N_uy - N_dy);
            float sharp_curv = smoothstep(0.48, 1.25, curv_raw);
            float edge_glow = pow(sharp_curv, 1.4);
            output = min(elev_col * (0.65 + 0.35 * clay_lit) + edge_glow * float3(0.55, 0.92, 0.85), 0.95);
        } else if (debug_shading_mode == 12) {
            output = gbuffer.albedo * 1.35;
        } else if (debug_shading_mode == 13) {
            float r_u = saturate((gbuffer.roughness - 0.38) / 0.60);
            float3 r_col = r_u < 0.5
                ? lerp(float3(0.12, 0.68, 0.92), float3(0.35, 0.82, 0.42), r_u * 2.0)
                : lerp(float3(0.35, 0.82, 0.42), float3(0.88, 0.34, 0.22), (r_u - 0.5) * 2.0);
            output = srgb_to_kajiya_hdr(r_col * (0.78 + 0.22 * clay_lit));
        } else if (debug_shading_mode == 14) {
            float gi_ao = saturate(dot(gi_irradiance, float3(0.299, 0.587, 0.114)) * 1.65);
            float ao = saturate(gi_ao * (1.0 - 0.45 * curv));
            output = srgb_to_kajiya_hdr(pow(ao, 0.85).xxx);
        } else if (debug_shading_mode == 15) {
            float3 Pw = P + 4.5 * float3(hlsl_fbm3(P * 0.018), hlsl_fbm3(P * 0.018 + 17.3), hlsl_fbm3(P * 0.018 + 41.7));
            float p0 = Pw.x * cos(0.30) + Pw.z * sin(0.30);
            float p1 = Pw.x * cos(1.82) + Pw.z * sin(1.82);
            float p2 = Pw.x * cos(2.55) + Pw.z * sin(2.55);
            float d0 = abs(frac(p0 / 28.0) - 0.5) * 28.0;
            float d1 = abs(frac(p1 / 21.0) - 0.5) * 21.0;
            float d2 = abs(frac(p2 / 14.0) - 0.5) * 14.0;
            float master_joint = pow(1.0 - saturate(min(d0, d1) / 1.35), 2.5);
            float sec_fissure = pow(1.0 - saturate(d2 / 0.55), 2.5);
            float3 cell_p = Pw * float3(0.045, 0.022, 0.045) + 0.35 * float3(hlsl_fbm3(P * 0.03), hlsl_fbm3(P * 0.03 + 31.1), hlsl_fbm3(P * 0.03 + 67.4));
            float3 cell_d = abs(frac(cell_p) - 0.5);
            float block_cleav = smoothstep(0.43, 0.495, max(cell_d.x, max(cell_d.y, cell_d.z)));
            float steep_mask = smoothstep(0.18, 0.50, 1.0 - saturate(N.y));
            float curv_raw = length(N_rx - N_lx) + length(N_uy - N_dy);
            float sharp_curv = smoothstep(0.48, 1.25, curv_raw);
            float dihedral = pow(saturate(sharp_curv * 1.15), 1.8) * steep_mask;
            float f_act = saturate(0.95 * master_joint * (0.25 + 0.75 * steep_mask)
                + 0.65 * sec_fissure * steep_mask
                + 0.70 * block_cleav * steep_mask
                + 0.90 * dihedral);
            float3 base_lin = float3(0.06, 0.07, 0.09) * clay_lit * 0.55;
            float3 hot_col = f_act < 0.5
                ? lerp(float3(0.45, 0.05, 0.04), float3(0.95, 0.34, 0.05), f_act * 2.0)
                : lerp(float3(0.95, 0.34, 0.05), float3(1.0, 0.85, 0.35), (f_act - 0.5) * 2.0);
            float3 hot_lin = min(srgb_to_kajiya_hdr(hot_col), 0.95);
            output = lerp(base_lin, hot_lin, smoothstep(0.04, 0.85, f_act));
        } else if (debug_shading_mode == 16) {
            float steep = 1.0 - saturate(N.y);
            float overhang = saturate(-N.y * 2.8);
            float ridge_prom = saturate((is_km ? (pt_ws.y + 40.0) / 260.0 : pt_ws.y / 11.0)) * steep;
            float stress = saturate(0.55 * steep * steep + 0.65 * overhang + 0.38 * ridge_prom + 0.30 * curv * steep);
            float3 s_col = stress < 0.35
                ? lerp(float3(0.12, 0.18, 0.36), float3(0.18, 0.62, 0.58), stress / 0.35)
                : (stress < 0.70
                    ? lerp(float3(0.18, 0.62, 0.58), float3(0.92, 0.22, 0.42), (stress - 0.35) / 0.35)
                    : lerp(float3(0.92, 0.22, 0.42), float3(1.0, 0.94, 0.68), (stress - 0.70) / 0.30));
            output = srgb_to_kajiya_hdr(s_col * (0.68 + 0.32 * clay_lit));
        } else if (debug_shading_mode == 17) {
            float steep = 1.0 - saturate(N.y);
            float varn_glaze = saturate((0.80 - gbuffer.roughness) * 2.2) * smoothstep(0.22, 0.50, steep);
            float pat = saturate(0.42 - dot(gbuffer.albedo, float3(0.33, 0.33, 0.33))) * 2.4 * (is_km ? saturate((180.0 - pt_ws.y) / 140.0) : 0.5);
            float stream = smoothstep(0.46, 0.68, hlsl_fbm3(float3(P.x * 0.045, P.y * 0.003, P.z * 0.045))) * smoothstep(0.18, 0.48, steep);
            float hyd = saturate(0.85 * varn_glaze + 0.60 * pat + 0.55 * stream);
            float3 base_col = float3(0.26, 0.22, 0.19) * clay_lit;
            float3 hyd_col = lerp(float3(0.10, 0.38, 0.86), float3(0.18, 0.86, 0.98), hyd);
            output = srgb_to_kajiya_hdr(lerp(base_col, hyd_col, smoothstep(0.08, 0.82, hyd)));
        } else if (debug_shading_mode == 18) {
            float proj = P.x * 0.82 + P.z * 0.57 + P.y * 0.48 + 4.0 * hlsl_fbm3(P * 0.025);
            float lam = 0.5 + 0.5 * sin(proj * 1.15);
            float ex_win = smoothstep(0.38, 0.62, hlsl_fbm3(P * 0.012));
            float crossbed = lam * ex_win;
            float crest_polish = saturate(N.y - 0.55) * 2.2 * saturate((is_km ? (pt_ws.y + 30.0) / 220.0 : pt_ws.y / 10.0));
            float3 base_col = float3(0.15, 0.16, 0.19) * clay_lit;
            float3 c_srgb = lerp(base_col, float3(0.95, 0.74, 0.22) * (0.72 + 0.28 * clay_lit), crossbed * 0.88);
            c_srgb = lerp(c_srgb, float3(0.28, 0.88, 0.72) * (0.72 + 0.28 * clay_lit), saturate(crest_polish * 0.85));
            output = srgb_to_kajiya_hdr(c_srgb);
        } else {
            float steep = 1.0 - saturate(N.y);
            float talus_slope = smoothstep(0.06, 0.18, steep) * (1.0 - smoothstep(0.45, 0.65, steep));
            float silt_flat = smoothstep(0.72, 0.90, N.y) * gbuffer.roughness;
            float clast = 0.55 + 0.45 * hlsl_fbm3(P * 0.65);
            float t_amt = saturate(talus_slope * clast * 1.15);
            float3 base_col = float3(0.14, 0.15, 0.17) * clay_lit;
            float3 talus_col = lerp(float3(0.82, 0.44, 0.12), float3(0.78, 0.88, 0.24), t_amt) * (0.74 + 0.26 * clay_lit);
            float3 c_srgb = lerp(base_col, talus_col, smoothstep(0.08, 0.75, t_amt));
            c_srgb = lerp(c_srgb, float3(0.88, 0.68, 0.38) * (0.74 + 0.26 * clay_lit), saturate(silt_flat * 0.92));
            output = srgb_to_kajiya_hdr(c_srgb);
        }
    }

    temporal_output_tex[px] = float4(output, 1.0);
    output_tex[px] = float4(output, 1.0);
}
