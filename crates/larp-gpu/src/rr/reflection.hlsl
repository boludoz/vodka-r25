// Conservative firefly rejection before temporal resolve. Use four
// neighbours with similar positive t388.x. Do not mix across silhouettes.
Texture2D<float4> radiance : register(t0);
Texture2D<float4> edgeMap : register(t1);
RWTexture2D<float4> result : register(u0);

#ifdef TEMPORAL
Texture2D<uint4> previous : register(t2);
RWTexture2D<uint4> history : register(u1);
cbuffer Epoch : register(b0) { uint readStamp; uint writeStamp; };
[RootSignature("DescriptorTable(SRV(t0, numDescriptors=3), UAV(u0, numDescriptors=2)),RootConstants(num32BitConstants=2,b0)")]
#else
[RootSignature("DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0))")]
#endif
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    radiance.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    int2 p = id.xy;
    float4 c = radiance[p];
    uint dw, dh;
    edgeMap.GetDimensions(dw, dh);
    // Compare the same subpixel in adjacent traced cells on a half grid.
    int stride = (dw == w && dh == h) ? 1 : 2;
    // The native opaque resolve compares abs(X) to 10000. Preserve
    // exceptional values and the negative class without remapping them.
    float4 edge = edgeMap[p / stride];
    float d = edge.x;
#ifdef TEMPORAL
    uint4 next = 0;
    float3 lo = c.rgb, hi = c.rgb;
#endif
    if (all(p >= stride) && all(p + stride < int2(w, h)) &&
        d > 0 && d < 10000.0 && isfinite(d) && all(isfinite(c.rgb)) && all(c.rgb >= 0))
    {
        const int2 offsets[4] = { int2(-1,0), int2(1,0), int2(0,-1), int2(0,1) };
        float peak = 0;
        bool valid = true;
        [unroll] for (int i = 0; i < 4; ++i)
        {
            int2 q = p + stride * offsets[i];
            float t = edgeMap[q / stride].x;
            float3 a = radiance[q].rgb;
            valid = valid && isfinite(t) && t > 0 && t < 10000.0 && abs(t - d) <= 0.05 * d && all(isfinite(a)) && all(a >= 0);
#ifdef TEMPORAL
            lo = min(lo, a);
            hi = max(hi, a);
#endif
            peak = max(peak, max(a.r, max(a.g, a.b)));
        }
        float center = max(c.r, max(c.g, c.b));
        if (valid && peak > 0 && center > 4 * peak)
            c.rgb *= (2 * peak) / center;
#ifdef TEMPORAL
        // Static-camera stabilization before the title temporal pass. No
        // assumption about distances in metres, exposure or vector units.
        if (valid && all(isfinite(edge.yzw)) && all(abs(edge.yzw) <= 1.0)) {
            uint3 v = (uint3)round((edge.yzw + 1.0) * 511.5);
            uint vectorKey = v.x | (v.y << 10) | (v.z << 20);
            if (readStamp != 0) {
                uint4 old = previous[p];
                float od = f16tof32(old.y >> 16);
                float3 prior = float3(f16tof32(old.x & 65535), f16tof32(old.x >> 16), f16tof32(old.y & 65535));
                float3 limit = max(c.rgb, 0.01) * 0.25;
                if (old.w == readStamp && old.z == vectorKey && abs(od-d) < 0.01*d &&
                    all(isfinite(prior)) && all(abs(prior-c.rgb) <= limit))
                    c.rgb = lerp(c.rgb, clamp(prior,lo,hi), 0.25);
            }
            next = uint4(f32tof16(c.r) | (f32tof16(c.g)<<16), f32tof16(c.b) | (f32tof16(d)<<16), vectorKey, writeStamp);
        }
#endif
    }
#ifdef TEMPORAL
    history[p] = next;
#endif
    result[p] = c;
}
