// Lithos Kajiya reference integrator for opaque stone. Compiled as HLSL
// and MSL. The backend provides kj_intersect and kj_occluded.
#ifdef __METAL_VERSION__
#define KJ_ARGS , instance_acceleration_structure scene, device const Group* groups
#define KJ_SCENE , scene, groups
#define KJ_RNG thread uint& state
#else
#define KJ_ARGS
#define KJ_SCENE
#define KJ_RNG inout uint state
#endif

float kj_random(KJ_RNG) {
    state = state * 747796405u + 2891336453u;
    uint x = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return float((x >> 22u) ^ x) * (1.0f / 4294967296.0f);
}

float3 kj_sample(float3 axis, float cosine, float phi) {
    float3 up = abs(axis.y) < .999f ? float3(0,1,0) : float3(1,0,0);
    float3 t = normalize(cross(up, axis));
    return axis*cosine + sqrt(saturate(1.0f-cosine*cosine)) *
           (cos(phi)*t + sin(phi)*cross(axis,t));
}

// Lambert + dielectric GGX, height-correlated Smith visibility.
// The returned value includes N.L. The fourth component is the PDF
// of the diffuse / GGX half-vector mixture in solid angle.
float4 kj_eval(KjHit h, float3 v, float3 l) {
    float3 m = normalize(v+l);
    float nl = saturate(dot(h.n,l)), nv = saturate(dot(h.n,v));
    float nm = saturate(dot(h.n,m)), vm = saturate(dot(v,m));
    float a2 = h.alpha*h.alpha;
    float q = nm*nm*(a2-1.0f)+1.0f;
    float d = a2 / (3.14159265f*q*q);
    float vis = 0.5f / max(1e-6f, nl*sqrt(nv*nv*(1.0f-a2)+a2)
                                 + nv*sqrt(nl*nl*(1.0f-a2)+a2));
    float f = .04f + .96f*pow(1.0f-vm,5.0f);
    float pdf = .8f*nl*.318309886f + .2f*d*nm/max(1e-6f,4.0f*vm);
    return float4(nl*(h.color*((1.0f-f)*.318309886f) + d*f*vis),pdf);
}

float3 kj_stone(float3 p, float3 w, float3 sun, float sunCos, bool black,
                bool fastPath, bool flatNormal, float roughScale, uint state KJ_ARGS) {
    float3 result = float3(0,0,0), weight = float3(1,1,1);
    float3 daylight = 20.0f*Absorb(IntegrateOpticalDepth(float3(0,0,0),sun));
    for (uint bounce=0; bounce<(fastPath ? 3u : 12u); ++bounce) {
        KjHit h = kj_intersect(p,w,bounce KJ_SCENE);
        if (!h.valid) {
            if (bounce!=0u || !black) {
                float3 transmittance;
                result += weight * IntegrateScattering(float3(0,0,0),w,1e8f,
                                                       sun,float3(1,1,1),transmittance);
            }
            break;
        }
        if (dot(h.ng,w)>0.0f) h.ng = -h.ng;
        if (dot(h.n,h.ng)<0.0f) h.n = -h.n;
        if (dot(h.n,w)>=0.0f) h.n = h.ng;
        if (flatNormal) h.n = h.ng;
        if (roughScale<=1.0f) h.alpha *= roughScale;
        else {
            float a = 1.0f-(1.0f-sqrt(h.alpha))/roughScale;
            h.alpha = a*a;
        }
        h.alpha = clamp(h.alpha,.02f,1.0f);
        p = h.p + h.ng * max(.00015f, dot(abs(h.p),abs(h.ng))*2.3841858e-7f);

        float u = kj_random(state);
        float3 l = kj_sample(sun,1.0f-u*(1.0f-sunCos),6.2831853f*kj_random(state));
        if (dot(l,h.ng)>0.0f && dot(l,h.n)>0.0f) {
            if (!kj_occluded(p,l KJ_SCENE))
                result += weight*daylight*kj_eval(h,-w,l).xyz;
        }
        float r = kj_random(state);
        float phi = 6.2831853f*kj_random(state);
        if (kj_random(state)<.2f) {
            float c = sqrt((1.0f-r)/(1.0f-r+h.alpha*h.alpha*r));
            l = reflect(w,kj_sample(h.n,c,phi));
        } else {
            l = kj_sample(h.n,sqrt(1.0f-r),phi);
        }
        if (dot(l,h.ng)<=0.0f || dot(l,h.n)<=0.0f) break;
        float4 brdf = kj_eval(h,-w,l);
        weight *= brdf.xyz / max(brdf.w,1e-7f);
        w = l;
        if (bounce >= (fastPath ? 1u : 2u)) {
            float keep = clamp(max(weight.x,max(weight.y,weight.z)),.05f,.95f);
            if (kj_random(state)>keep) break;
            weight /= keep;
        }
    }
    return fastPath ? min(result,float3(12,12,12)) : result;
}
#undef KJ_ARGS
#undef KJ_SCENE
#undef KJ_RNG
