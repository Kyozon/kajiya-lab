// Linear scene radiance to display RGB. Kajiya sun irradiance is 20.
// Use a white Lambertian under that sun as the exposure reference.
float3 kj_display(float3 radiance, float contrast) {
    float3 x = max(float3(0,0,0),radiance)*(3.14159265f/20.0f);
    float y = dot(x,float3(.2126f,.7152f,.0722f));
    // Gradual highlight roll-off with a neutral shoulder.
    float3 compressed = x/(x+0.38f);
    float neutral = y/(y+0.38f);
    float chroma = .80f - .20f*smoothstep(.4f,2.f,y);
    float3 rgb = neutral + chroma*(compressed-neutral);
    float exponent = contrast/2.2f;
    return pow(saturate(rgb),float3(exponent,exponent,exponent));
}
