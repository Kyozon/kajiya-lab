// Linear scene radiance to display RGB. Kajiya sun irradiance is 20.
// AgX filmic display transform (compiled identically as HLSL and MSL).
float3 kj_display(float3 radiance, float contrast) {
    float3 x = max(float3(0.0f, 0.0f, 0.0f), radiance) * ((3.14159265f / 20.0f) * 2.05f);

    // AgX inset matrix (explicit dot products avoid HLSL/MSL matrix-layout differences).
    x = float3(
        dot(x, float3(0.84247906f, 0.07843360f, 0.07922375f)),
        dot(x, float3(0.04232824f, 0.87846864f, 0.07916613f)),
        dot(x, float3(0.04237565f, 0.07843360f, 0.87914297f))
    );

    const float min_ev = -12.47393f;
    const float max_ev = 4.026069f;
    x = clamp(log2(max(x, float3(1e-10f, 1e-10f, 1e-10f))),
              float3(min_ev, min_ev, min_ev),
              float3(max_ev, max_ev, max_ev));
    x = (x - float3(min_ev, min_ev, min_ev)) * (1.0f / (max_ev - min_ev));

    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    x = 15.5f * x4 * x2
      - 40.14f * x4 * x
      + 31.96f * x4
      - 6.868f * x2 * x
      + 0.4298f * x2
      + 0.1191f * x
      - float3(0.00232f, 0.00232f, 0.00232f);

    // AgX outset matrix.
    float3 val = saturate(float3(
        dot(x, float3( 1.19687900f, -0.09802088f, -0.09902975f)),
        dot(x, float3(-0.05289685f,  1.15190313f, -0.09896118f)),
        dot(x, float3(-0.05297164f, -0.09804345f,  1.15107367f))
    ));

    float gamma = 1.04f * clamp(contrast, 0.5f, 2.0f);
    val = pow(max(val, float3(1e-7f, 1e-7f, 1e-7f)), float3(gamma, gamma, gamma));
    float luma = dot(val, float3(0.2126f, 0.7152f, 0.0722f));
    float3 gray = float3(luma, luma, luma);
    return saturate(gray + 1.10f * (val - gray));
}
