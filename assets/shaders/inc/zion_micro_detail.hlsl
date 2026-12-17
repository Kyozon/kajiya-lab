#ifndef ZION_MICRO_DETAIL_HLSL
#define ZION_MICRO_DETAIL_HLSL

// Analytical sub-centimeter -> sub-millimeter Navajo sandstone laminae, flaking lips,
// and 3D jittered quartz crystal facets ported from Lithos Pass 40/44/45
// (`tools/zion_micro.cpp` + `tools/zion_granules.hpp`).
// Uses integer-meter split coordinates `(base_m, rel_m)` so float32 retains
// ~60 nanometer precision even at canyon world coordinates X ~ 4717 m.

float zion_hash_f(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return float(x >> 8u) * (1.0 / 8388608.0) - 1.0;
}

float zion_gate(float a, float b, float v) {
    float u = saturate((v - a) / (b - a));
    return u * u * (3.0 - 2.0 * u);
}

float zion_resolution(float pitch, float pixel) {
    return 1.0 - zion_gate(0.18 * pitch, 0.72 * pitch, pixel);
}

float3 zion_rotate_stone(float3 p) {
    return float3(
         0.36 * p.x - 0.48 * p.y + 0.80 * p.z,
         0.80 * p.x + 0.60 * p.y,
        -0.48 * p.x + 0.64 * p.y + 0.60 * p.z
    );
}

void zion_split_rotated_stone(int3 base_m, float3 rel_m, out int3 q_int, out float3 q_local) {
    // 25 * rotateStone(base_m) is an exact integer vector!
    int3 q25 = int3(
         9 * base_m.x - 12 * base_m.y + 20 * base_m.z,
        20 * base_m.x + 15 * base_m.y,
       -12 * base_m.x + 16 * base_m.y + 15 * base_m.z
    );
    q_int = q25 / 25;
    q_local = float3(q25 - q_int * 25) * 0.04 + zion_rotate_stone(rel_m);
}

float zion_noise_split(int3 cell_base, float3 scaled_local, uint seed, bool smooth_interp) {
    static const uint KX = 0x8da6b343u;
    static const uint KY = 0xd8163841u;
    static const uint KZ = 0xcb1ab31fu;
    float3 fl = floor(scaled_local);
    int3 ci = cell_base + int3(fl);
    float3 f = scaled_local - fl;
    if (smooth_interp) {
        // C^2 quintic Perlin fade eliminates cubic lattice derivative discontinuities
        f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    }
    uint a = uint(ci.x) * KX + uint(ci.y) * KY + uint(ci.z) * KZ + seed;
    float s00 = lerp(zion_hash_f(a), zion_hash_f(a + KX), f.x);
    float s10 = lerp(zion_hash_f(a + KY), zion_hash_f(a + KX + KY), f.x);
    float slice0 = lerp(s00, s10, f.y);
    uint az = a + KZ;
    float s01 = lerp(zion_hash_f(az), zion_hash_f(az + KX), f.x);
    float s11 = lerp(zion_hash_f(az + KY), zion_hash_f(az + KX + KY), f.x);
    float slice1 = lerp(s01, s11, f.y);
    return lerp(slice0, slice1, f.z);
}

// Same projection as zion_bake_landscape.frame. CLAS carries UVs but no tangents.
float3 zion_slab_normal(float3 n, float2 slope) {
    float3 t = cross(float3(-.29, -.92, .49), n);
    t *= rsqrt(max(1.e-8, dot(t,t)));
    float3 b = cross(n, t);
    t *= dot(t, float3(.86, .078, .51)) < 0 ? -1.0 : 1.0;
    return normalize(n + .74 * (t * slope.x + b * slope.y));
}

float zion_stratum(float3 p, uint seed) {
    return zion_noise_split(int3(0,0,0), p, seed, true);
}

// Metres, Y up. Follow the same migrating dune packages as zion_evolution.
float zion_scour(float2 uv, float layer) {
    return 10.0*layer + 3.2*sin(dot(uv, float2(.121,.045))-layer*1.72)
        + 1.45*sin(.065*uv.y+.35*layer);
}

void zion_mineral_skin(float3 p, float2 uv, float phase, float layer, float pixel,
                       bool use_normals, inout float3 n, inout float3 albedo, inout float roughness) {
    // Restrict the iron-rich coating to the sandstone unit, not the pale cap
    // or river floor. Distance filtering removes detail, not the mean pigment.
    float unit_weight = zion_gate(-150.,-60.,p.y)*(1.-zion_gate(90.,175.,p.y));
    if (unit_weight < .001) return;
    float3 q = zion_rotate_stone(p);
    float rind = zion_stratum(q*.39,3141u);
    float lens = zion_stratum(q*1.41,634u);
    float chip = zion_stratum(q*6.2,4991u)*zion_resolution(.16,pixel);
    float grit = zion_stratum(q.zxy*28.,512u)*zion_resolution(.068,pixel);
    float pits = zion_stratum(zion_rotate_stone(q.zxy)*38.,3103u)*zion_resolution(.055,pixel);
    float sand = zion_stratum(q*79.,3961u)*zion_resolution(.021,pixel);
    float drip = zion_stratum(float3(p.x*3.8,p.y*.23,p.z*3.3)+.17*lens,883u)*zion_resolution(.29,pixel);
    float film_edges = zion_stratum(float3(p.x*19.+p.y*3.,p.y*4.7,p.z*17.-p.y*6.)
        +.46*lens+.13*chip,571u)*zion_resolution(.082,pixel);
    // Same avalanche sheets and depositional clock as jointed strata.
    float azimuth = .83+.55*sin(1.64*layer);
    phase += -.39*dot(uv,float2(cos(azimuth),sin(azimuth)))+.24*sin(.44*uv.x+.17*uv.y+layer);
    float clock = 2.41*phase+.23*sin(2.69*phase+layer)+.11*sin(5.34*phase-.28*layer)
        +.18*sin(1.56*phase+1.17*uv.x-.74*uv.y)+.07*sin(3.2*phase+2.15*uv.y+.84*uv.x);
    float h = lerp(phase,clock/2.41,.60)+.005*chip+.001*grit;
    float bed = zion_stratum(float3(uv.x*.43,h*3.8,uv.y*.37),817u)*zion_resolution(.26,pixel);
    float lamina = zion_stratum(float3(uv.x*.95,h*16.,uv.y*.88),1081u)*zion_resolution(.083,pixel);
    float thread = zion_stratum(float3(uv.x*2.2,h*33.,uv.y*1.8),431u)*zion_resolution(.060,pixel);
    float vein = zion_stratum(float3(uv.x*7.,h*98.,uv.y*4.),128u)*zion_resolution(.015,pixel);
    float sorting = .22*bed+.32*lamina+.57*thread+.34*vein;
    float host = saturate((albedo.r-albedo.b)/max(.03,albedo.r));
    float runoff = drip+.39*film_edges;
    float exposure = .32*rind+.12*lens+.13*chip+.08*grit+.11*sand
        +sorting+.26*(host-.5)-.20*runoff;
    float bare = zion_gate(.15-.25*pixel,.32+.25*pixel,exposure);
    float ferric = zion_gate(-.45,.20,.21*exposure+.42*lens+.33*runoff+.19*bed);
    float3 film = lerp(float3(.23,.30,.46),float3(.47,.29,.295),ferric);
    float3 exposed = lerp(float3(.98,.94,.88),float3(1.37,.79,.49),ferric);
    float3 mineral = lerp(film,exposed,bare);
    float3 host_color = lerp(albedo,albedo.r*float3(1.,.53,.37),.66);
    // Rivulets cut into the film, not into freshly exposed sandstone.
    float relief = .12*chip+.53*grit+.54*pits+.62*sand+.56*sorting;
    relief -= .83*film_edges*(1.-bare)*zion_gate(-.68,.19,drip);
    albedo = lerp(albedo,saturate(host_color*mineral*exp2(relief)),unit_weight);
    roughness = clamp(roughness+unit_weight*(.09*bare-.12*(1.-ferric)+.075*relief),.08,1.);
    if (use_normals) {
        float2 dip = float2(.29*sin(1.31*layer),.27*cos(2.5*layer))-.39*float2(cos(azimuth),sin(azimuth));
        float3 up = float3(.82*dip.x+.57*dip.y,1.,.57*dip.x-.82*dip.y);
        float3 across = up-n*dot(up,n);
        float slope = .15*lamina+.19*thread+.14*vein+.11*chip+.23*grit+.17*sand;
        n = normalize(n+unit_weight*(slope*across+(.27*pits+.13*sand)*cross(n,across)));
    }
}

void zion_bedding(float3 world, float pixel, bool use_normals, bool mineral_skin,
                  inout float3 n, inout float3 albedo, inout float roughness) {
    float3 p = world-float3(4700,0,1350);
    float broad = zion_resolution(1.1, pixel);
    if (broad < .001 && !mineral_skin) return;
    float2 uv = float2(dot(p.xz,float2(.82,.57)), dot(p.xz,float2(.57,-.82)));
    float layer = floor((p.y+5.0)*.1);
    if (zion_scour(uv,layer)>p.y) layer -= 1.0;
    float h = p.y-zion_scour(uv,layer);
    float phase = h+.29*uv.x*sin(1.31*layer)+.27*uv.y*cos(2.5*layer)
        +.78*sin(.19*uv.x+.11*uv.y+2.0*layer);
    if (mineral_skin) {
        zion_mineral_skin(p,uv,phase,layer,pixel,use_normals,n,albedo,roughness);
        return;
    }
    float3 q = zion_rotate_stone(p);
    float mass = zion_stratum(q*.42,3381u);
    float lens = zion_stratum(q*1.33,838u);
    float3 r = zion_rotate_stone(q.zxy);
    float flakes = zion_stratum(r*6.1,927u)*zion_resolution(.16,pixel);
    float grit = zion_stratum(q*21.3+.55*flakes,127u)*zion_resolution(.046,pixel);
    float dip = phase+.065*lens+.017*flakes+.004*grit;
    float bed = zion_stratum(float3(uv.x*1.4,dip*6.8,uv.y*.91),712u)*zion_resolution(.15,pixel);
    float lamina = zion_stratum(float3(uv.x*3.8,dip*18.0,uv.y*2.9),835u)*zion_resolution(.056,pixel);
    float fine = zion_stratum(float3(uv.x*9.7,dip*53.0,uv.y*8.3),231u)*zion_resolution(.019,pixel);
    float pore = zion_stratum(r*87.0+.6*grit,713u)*zion_resolution(.0115,pixel);
    float sand = zion_stratum(q.yzx*286.0+.7*pore,171u)*zion_resolution(.0035,pixel);
    // Varnish follows water down through several sets. Bleaching and
    // mechanical loss interrupt it at permeable contacts and flake edges.
    float run = zion_stratum(float3(p.x*2.6+.34*lens,p.y*.18,p.z*2.1),537u);
    float wet = zion_gate(.15,.78,run+.42*mass+.31*flakes+.17*grit+.09*pore);
    float pale = zion_gate(.29,.69,.63*lens-.49*mass+.24*bed+.28*grit+.16*flakes);
    float broken = zion_gate(-.38,.42,lens-.47*mass+.45*flakes);
    float layers = (.095*bed+.16*lamina+.13*fine)*(.28+.82*broken);
    // Differential loss is local to porous lenses. Filter the threshold
    // before it becomes subpixel, instead of tracing every noise contour.
    float soft = .46*bed+.36*lamina+.27*flakes+.24*grit+.15*pore+.12*sand-.18*lens;
    float loss = zion_gate(.23,.64+min(.28,pixel*3.),soft)*zion_resolution(.19,pixel);
    float scale = .17*mass+.2*lens+.15*flakes+.18*grit+.13*pore+.22*sand+layers;
    float3 coat = albedo * float3(.82,.84,.91) * exp2(scale - .82*wet - .55*loss);
    coat = lerp(coat, float3(.55,.39,.27), .29*pale*(1.-wet));
    albedo = saturate(lerp(albedo,coat,broad));
    roughness = clamp(roughness+broad*(.08*flakes-.11*wet+.06*lamina),.08,1.);
    if (use_normals) {
        float3 bedding = float3(.12*sin(1.31*layer),1.,-.14*cos(2.5*layer));
        float3 tangent = bedding - n*dot(n,bedding);
        float slope = (.12*bed+.19*lamina+.14*fine)*(.32+.76*broken);
        slope += .11*grit+.09*pore-.17*loss;
        float across = .11*flakes+.09*grit+.13*sand;
        n = normalize(n+broad*(slope*tangent+across*cross(n,tangent)));
    }
}

struct ZionCrystalSample {
    float height;
    float light;
    float tone;
};

ZionCrystalSample zion_crystals_split(int3 q_int, float3 q_local, int scale_i) {
    static const uint KX = 0x8da6b343u;
    static const uint KY = 0xd8163841u;
    static const uint KZ = 0xcb1ab31fu;
    float3 sp = q_local * float(scale_i);
    float3 fl = floor(sp);
    int3 ci = q_int * scale_i + int3(fl);
    float3 uvw = sp - fl;
    uint key = uint(ci.x) * KX + uint(ci.y) * KY + uint(ci.z) * KZ + 17231u;

    ZionCrystalSample out_c;
    out_c.height = 0.0;
    out_c.light = 0.0;
    out_c.tone = 0.0;

    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        uint a = i & 1u;
        uint b = (i >> 1u) & 1u;
        uint c = (i >> 2u) & 1u;
        uint h = key + a * KX + b * KY + c * KZ;
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        h *= 0x846ca68bu;
        h ^= h >> 16u;

        float dx = abs(uvw.x - float(a) - (float(h & 127u) - 63.5) * 0.0068);
        float dy = abs(uvw.y - float(b) - (float((h >> 7u) & 127u) - 63.5) * 0.0068);
        float dz = abs(uvw.z - float(c) - (float((h >> 14u) & 127u) - 63.5) * 0.0068);
        float radius = 0.235 + 0.0044 * float((h >> 21u) & 63u);
        float dist = 0.28 * max(dx, max(dy, dz)) + 0.72 * sqrt(dx * dx + dy * dy + dz * dz);
        if (dist < radius) {
            float g = 1.0 - dist / radius;
            float top = zion_gate(0.0, 0.71, g);
            float tint = float(h >> 27u) * (1.0 / 31.0);
            if (!(tint > 0.40 && tint < 0.62)) {
                float val = (tint < 0.17) ? -0.56 : ((tint > 0.78) ? 0.94 : 0.55);
                out_c.height += val * (0.64 * top + 0.36 * g);
                out_c.light += top * ((tint < 0.17) ? -0.68 : ((tint > 0.78) ? 0.87 : 0.10));
                out_c.tone += top * (tint - 0.48);
            }
        }
    }
    return out_c;
}

float zion_micro_height_at(
    int3 base_m,
    float3 rel_m,
    float pixel,
    out float out_shade,
    out float out_spark,
    out float out_dust
) {
    int3 q_int;
    float3 q_loc;
    zion_split_rotated_stone(base_m, rel_m, q_int, q_loc);

    int3 r_int;
    float3 r_loc;
    zion_split_rotated_stone(int3(q_int.z, q_int.x, q_int.y), float3(q_loc.z, q_loc.x, q_loc.y), r_int, r_loc);

    // Nyquist-safe pixel footprint (prevents aliasing moire across oblique faces)
    float nyq_px = pixel * 2.6;
    float w_cm = zion_resolution(0.032, nyq_px);
    float w_mm = zion_resolution(0.011, nyq_px);
    float sheet = zion_noise_split(q_int * 29, q_loc * 29.0, 5604u, true) * w_cm;
    float ribbon = zion_noise_split(
        int3(q_int.x * 18, q_int.y * 94, q_int.z * 21),
        float3(q_loc.x * 18.0, q_loc.y * 94.0, q_loc.z * 21.0),
        634u,
        true
    ) * w_mm;
    float a126 = zion_noise_split(r_int * 113, r_loc * 113.0, 913u, true) * w_mm;
    // CLAS already cuts the geological seams. A second zero contour of
    // unrelated noise draws closed loops across otherwise intact slabs.
    float h = 0.00095 * sheet + 0.00055 * ribbon + 0.00038 * a126;
    float fleck = 0.08 * ribbon + 0.07 * sheet;
    float spark = 0.0;
    float dust = 0.0;

    // Sub-millimeter eolian Navajo sandstone granules & 3D quartz crystal facets
    [branch]
    if (nyq_px < 0.0055) {
        float a291 = zion_noise_split(q_int * 257, q_loc * 257.0, 3903u, true);
        float b689 = zion_noise_split(r_int * 541, r_loc * 541.0, 3192u, true);
        float w_sub = zion_resolution(0.0038, nyq_px);
        fleck += w_sub * (0.15 * a291 + 0.12 * b689);
        h += w_sub * (0.00020 * a291 + 0.00011 * b689);

        [branch]
        if (nyq_px < 0.0024) {
            float c_fade = zion_resolution(0.0022, nyq_px);
            ZionCrystalSample qz = zion_crystals_split(q_int, q_loc, 823);
            ZionCrystalSample fn = zion_crystals_split(r_int, r_loc, 1361);
            float fn_mix = zion_resolution(0.0013, nyq_px);
            float q_h = qz.height + 0.55 * fn_mix * fn.height;
            float q_l = qz.light + 0.78 * fn_mix * fn.light;
            h += 0.00019 * q_h * c_fade;
            fleck += 0.30 * q_l * c_fade;

            int3 t_int;
            float3 t_loc;
            zion_split_rotated_stone(int3(r_int.y, r_int.x, r_int.z), float3(r_loc.y, r_loc.x, r_loc.z), t_int, t_loc);
            float mineral = zion_noise_split(t_int * 1187, t_loc * 1187.0, 5821u, true) * zion_resolution(0.0016, nyq_px);
            float grit = zion_noise_split(r_int * 2137, r_loc * 2137.0, 275u, true) * zion_resolution(0.0009, nyq_px);
            h += 0.00007 * mineral + 0.00004 * grit;
            fleck += 0.16 * mineral + 0.13 * grit;
            spark = zion_gate(0.34, 0.82, mineral + 0.45 * grit + 0.24 * a291 + 0.42 * max(0.0, q_l)) * c_fade;
            dust += zion_gate(0.40, 0.92, 0.50 * a291 - 0.24 * b689 - 0.60 * grit) * c_fade;
        }
    }

    out_shade = clamp(1.0 + fleck - 0.38 * dust, 0.32, 1.55);
    out_spark = saturate(spark);
    out_dust = saturate(dust);
    return h;
}

void zion_apply_sub_mm_detail(
    int3 base_m,
    float3 rel_m,
    float cone_width,
    inout float3 normal_ws,
    inout float3 albedo,
    inout float roughness
) {
    float pixel = max(cone_width, 0.00005);
    float fade = 1.0 - zion_gate(0.032, 0.075, pixel);
    if (fade <= 0.001) {
        return;
    }

    float3 up_ref = abs(normal_ws.y) < 0.92 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t1 = normalize(cross(up_ref, normal_ws));
    float3 t2 = cross(normal_ws, t1);

    float eps = clamp(pixel * 0.55, 0.00008, 0.0035);
    float shade0, spark0, dust0;
    float s_dummy, sp_dummy, d_dummy;
    float h0 = zion_micro_height_at(base_m, rel_m, pixel, shade0, spark0, dust0);
    float h1 = zion_micro_height_at(base_m, rel_m + t1 * eps, pixel, s_dummy, sp_dummy, d_dummy);
    float h2 = zion_micro_height_at(base_m, rel_m + t2 * eps, pixel, s_dummy, sp_dummy, d_dummy);

    float inv_eps = fade / eps;
    float g1 = clamp((h1 - h0) * inv_eps, -0.85, 0.85);
    float g2 = clamp((h2 - h0) * inv_eps, -0.85, 0.85);
    normal_ws = normalize(normal_ws - g1 * t1 - g2 * t2);

    float eff_shade = lerp(1.0, shade0, fade);
    float eff_spark = spark0 * fade;
    float eff_dust = dust0 * fade;
    float3 quartz_tint = float3(0.74, 0.67, 0.60);
    albedo = clamp(albedo * eff_shade * (1.0 - 0.42 * eff_spark) + 0.42 * eff_spark * quartz_tint, 0.01, 0.96);
    roughness = clamp(roughness - 0.20 * eff_spark + 0.09 * eff_dust, 0.08, 0.99);
}

#endif // ZION_MICRO_DETAIL_HLSL
