// Shared SM 6.6 -O3 implementation for Checkerboard Tiled Cascade Shadows:
//   - be6ce5d849d51127: CS_ShadowRenderTiledCascadesCB_9945271c_Wrapped     (TILED_SHADOW_ALPHA_CB = 0)
//   - 922e1d0ee1e19a85: CS_ShadowRenderTiledCascadesAlphaCB_9945271c_Wrapped (TILED_SHADOW_ALPHA_CB = 1)
//
// 1:1 faithful to the console shaders:
//   - [numthreads(128, 1, 1)]: one 8x16 grid of 2x1 horizontal checkerboard pairs per 16x16 tile.
//   - Pass 0 evaluates Pixel 1 (px1, py), producing outShadow1, outShadow1_alt (rotated neighbor blue
//     noise sample when the wave is non-uniform), outColor, and tileMark.
//   - Depth-coherence check on 0x4a0 at (px1, py) & (px2, py) decides per-lane whether Pixel 2 needs
//     Pass 1 (also gated by e_1_e0 +396 and tile mask (1, 0xa0) bit 6). Coherent tiles exit after Pass 0.
//   - Pass 1 evaluates Pixel 2 (px2, py) when needed; otherwise Pixel 2 uses outShadow1_alt.
//   - Both pixels write sqrt(outShadow) to 0x7e0 and Pass 0's outColor to 0x7c0.
//   - PCSS (unrolled 8-tap / rolled 12-tap / 12-tap+6-tap translucent color) and 12-step contact shadows,
//     with double-buffered 64-lane wave exchange in groupshared memory (3 static barriers total).

#ifndef LARP_TILED_CASCADE_SHADOWS_INCLUDED
#define LARP_TILED_CASCADE_SHADOWS_INCLUDED

#include "view_heap_layout.hlsli"

#ifndef TILED_SHADOW_ALPHA_CB
#define TILED_SHADOW_ALPHA_CB 0
#endif

// ---------------------------------------------------------------------------------------------------
// Bindings: matches the translation's exact root signature (b0, t252/t253 space1, s0..s4).

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };   // ud[1].x table 0, .y table 1, .w Other(260)

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState           samp_0 : register(s0, space0);
SamplerState           samp_1 : register(s1, space0);
SamplerState           samp_2 : register(s2, space0);
SamplerComparisonState samp_3 : register(s3, space0);
SamplerState           samp_4 : register(s4, space0);

static const uint MAX_BYTE  = 2147483584u;
static const uint MAX_INDEX = 134217727u;

static const uint STRIDE_0_260 = 48u;
static const uint STRIDE_0_60  = 32u;
static const uint STRIDE_0_1e0 = 32u;
static const uint STRIDE_0_220 = 4u;
static const uint STRIDE_1_e0  = 16u;

// Two 64-lane console waves per 128-thread group, separate slots for Path A (0..1) and Path B (2..3),
// double-buffered across Pass 0 (0..3) and Pass 1 (4..7) to avoid WAR hazards; slot 8 = group_need_pass2.
groupshared uint wave_flags[9];

// ---------------------------------------------------------------------------------------------------
// Static lookup tables (bit-exact with console shader constants).

static const uint kMatFlags[32] = {
    0x00000u, 0x00001u, 0x00004u, 0x00002u, 0x00040u, 0x00010u, 0x00080u, 0x00008u,
    0x01000u, 0x00200u, 0x04000u, 0x08000u, 0x18000u, 0x00005u, 0x08001u, 0x18001u,
    0x00003u, 0x01001u, 0x0000cu, 0x0002cu, 0x0000au, 0x00422u, 0x00622u, 0x00240u,
    0x08040u, 0x08200u, 0x21000u, 0x21010u, 0x40000u, 0x02020u, 0x00000u, 0x00000u
};

// 8-tap spiral PCSS kernel: (c, s, radius, blockerWeight) — exact bit patterns from be6ce5d8 / 922e1d0e.
static const float4 kPcssTap8[8] = {
    float4( 0.382683426f, -0.923879504f, 0.0811898857f,  0.918810129f),
    float4(-0.923879504f,  0.382683426f, 0.174692824f,   0.825307190f),
    float4( 0.923879743f,  0.382682979f, 0.289379060f,   0.710620940f),
    float4(-0.382683903f, -0.923879325f, 0.421875000f,   0.578125000f),
    float4(-0.382683843f,  0.923879385f, 0.570044875f,   0.429955125f),
    float4( 0.923879325f, -0.382683903f, 0.732377589f,   0.267622411f),
    float4(-0.923879743f, -0.382682949f, 0.907730460f,   0.0922695398f),
    float4( 0.382683903f,  0.923879325f, 1.095199943f,  -0.0951999426f)
};

// Squared penumbra ring edges for the 8 PCSS taps.
static const float kPcssRing8[9] = {
    0.0009765625f,  0.00659179734f, 0.0305175837f, 0.0837402418f,
    0.177978516f,   0.324951172f,   0.536376953f,  0.823974609f,
    1.19946289f
};

#if TILED_SHADOW_ALPHA_CB
// 12-tap spiral PCSS kernel: (c, s, radius, blockerWeight) — exact bit patterns from 922e1d0e.
static const float4 kPcssTap12[12] = {
    float4( 0.258819073f, -0.965925813f, 0.0441941731f,  0.955805838f),
    float4(-0.707106650f,  0.707106888f, 0.0950907245f,  0.904909253f),
    float4( 0.965925813f, -0.258819163f, 0.157517999f,   0.842481971f),
    float4(-0.965925694f, -0.258819431f, 0.229639664f,   0.770360351f),
    float4( 0.707106829f,  0.707106769f, 0.310293138f,   0.689706862f),
    float4(-0.258819491f, -0.965925694f, 0.398655891f,   0.601344109f),
    float4(-0.258817255f,  0.965926290f, 0.494105875f,   0.505894125f),
    float4( 0.707106531f, -0.707107067f, 0.596151292f,   0.403848708f),
    float4(-0.965925634f,  0.258819818f, 0.704390585f,   0.295609415f),
    float4( 0.965926647f,  0.258816004f, 0.818487585f,   0.181512415f),
    float4(-0.707107961f, -0.707105637f, 0.938155591f,   0.0618444085f),
    float4( 0.258819222f,  0.965925753f, 1.063146472f,  -0.0631464720f)
};

// Squared penumbra ring edges for the 12 PCSS taps.
static const float kPcssRing12[13] = {
    0.0009765625f, 0.00195312488f, 0.00904224627f, 0.0248119198f,
    0.052734375f,  0.0962818339f,  0.158926517f,   0.24414061f,
    0.35539636f,   0.49616611f,    0.669921935f,   0.880135894f,
    1.13028038f
};

// 6-tap spiral translucent color PCSS kernel: (c, s, radius) — exact bit patterns from 922e1d0e.
static const float3 kTransTap6[6] = {
    float3(-0.866025388f, -0.500000060f, 0.125000000f),
    float3(-3.37766238e-07f, -1.000000000f, 0.268957138f),
    float3( 0.866025269f, -0.500000238f, 0.445528179f),
    float3( 0.866025031f,  0.500000715f, 0.649519026f),
    float3( 5.96244050e-08f,  1.000000000f, 0.877641559f),
    float3(-0.866024971f,  0.500000775f, 1.127569199f)
};

// Squared penumbra ring edges for the 6 translucent color PCSS taps.
static const float kTransRing6[7] = {
    0.0009765625f, 0.0156250000f, 0.0723379403f, 0.198495358f,
    0.421874970f,  0.770254731f,  1.27141225f
};
#endif

// ---------------------------------------------------------------------------------------------------
// View and heap helpers.

uint list_word(uint t, uint b)
{
    uint base = (t == 0u) ? ud[1].x : ud[1].y;
    return table_lists.Load(((base + b) >> 5u) << 2u);
}

uint view_shift(uint e)
{
    return view_shifts.Load(min(e, 2097151u) << 2u);
}

ByteAddressBuffer      heap_bab(uint i)           { ByteAddressBuffer      r = ResourceDescriptorHeap[i]; return r; }
Buffer<uint>           heap_buffer(uint i)        { Buffer<uint>           r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<uint>         heap_rwbuffer(uint i)      { RWBuffer<uint>         r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4>      heap_texture(uint i)       { Texture2D<float4>      r = ResourceDescriptorHeap[i]; return r; }
Texture2D<uint4>       heap_utexture(uint i)      { Texture2D<uint4>       r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_texture_array(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4>    heap_rwtexture(uint i)     { RWTexture2D<float4>    r = ResourceDescriptorHeap[i]; return r; }

uint2 cbv_at(uint e, uint off)
{
    bool placed = (e >> 31u) != 0u;
    uint slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    uint byteOff = placed ? min((e << 4u) + off, MAX_BYTE) : off;
    return uint2(slot, byteOff & 0xfffffffcu);
}

uint2 cbv_at_index(uint e, uint off)
{
    bool placed = (e >> 31u) != 0u;
    uint slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    uint byteOff = min((placed ? (e << 4u) : 0u) + (off & 0xfffffffcu), MAX_BYTE);
    return uint2(slot, byteOff & 0xfffffffcu);
}

uint2 raw_const(uint e, uint sh, uint off)
{
    return uint2(min(e, NULL_SLOT), (off + sh) & 0xfffffffcu);
}

uint2 raw_at(uint e, uint sh, uint off)
{
    uint x = off + sh;
    uint byteOff = min((x < sh) ? off : x, MAX_BYTE);
    return uint2(min(e, NULL_SLOT), byteOff & 0xfffffffcu);
}

uint  load1(uint2 w, uint byteOff = 0u) { return heap_bab(w.x).Load(w.y + byteOff); }
uint2 load2(uint2 w, uint byteOff = 0u) { return heap_bab(w.x).Load2(w.y + byteOff); }
uint3 load3(uint2 w, uint byteOff = 0u) { return heap_bab(w.x).Load3(w.y + byteOff); }
uint4 load4(uint2 w, uint byteOff = 0u) { return heap_bab(w.x).Load4(w.y + byteOff); }

uint typed_x(uint e, uint i)    { return heap_buffer(min(e, NULL_SLOT)).Load(min(i, MAX_INDEX)); }
uint typed_rw_x(uint e, uint i) { return heap_rwbuffer(min(e, NULL_SLOT))[min(i, MAX_INDEX)]; }
void mark_tile(uint e, uint i)  { InterlockedOr(heap_rwbuffer(min(e, NULL_SLOT))[min(i, MAX_INDEX)], 0x4000u); }

Texture2D<float4>      tex(uint e)       { return heap_texture(min(e, NULL_SLOT)); }
Texture2D<uint4>       utex(uint e)      { return heap_utexture(min(e, NULL_SLOT)); }
Texture2DArray<float4> tex_array(uint e) { return heap_texture_array(min(e, NULL_SLOT)); }
RWTexture2D<float4>    rwtex(uint e)     { return heap_rwtexture(min(e, NULL_SLOT)); }
Texture2D<float4>      heap_tex(uint x)  { return heap_texture(min(x >> 5u, TITLE_LIMIT)); }

// ---------------------------------------------------------------------------------------------------
// Console arithmetic helpers.

float max_zero(float x) { return x > 0.0f ? x : 0.0f; }

bool is_nan(float x) { return (asuint(x) & 0x7fffffffu) > 0x7f800000u; }

float med3_f32(float a, float b, float c)
{
    float lo = min(a, b);
    float hi = max(a, b);
    float median = max(lo, min(hi, c));
    float least = min(lo, c);
    return (is_nan(a) || is_nan(b) || is_nan(c)) ? least : median;
}

float fract_(float a)
{
    float r = frac(a);
    return r >= 1.0f ? asfloat(0x3f7fffffu) : r;
}

float sin_turns(float x)
{
    float part = (x == 0.0f) ? x : x - round(x);
    float r = sin(part * 6.28318548f);
    return abs(part) == 0.5f ? 0.0f : r;
}

float cos_turns(float x)
{
    float part = (x == 0.0f) ? x : x - round(x);
    float r = cos(part * 6.28318548f);
    return abs(part) == 0.25f ? 0.0f : r;
}

uint bfe_u32(uint a, uint off, uint w)
{
    uint m = w >= 32u ? 0xffffffffu : ((1u << (w & 31u)) - 1u);
    return (a >> (off & 31u)) & m;
}

uint med3_i32(uint a, uint b, uint c)
{
    int ia = int(a), ib = int(b), ic = int(c);
    int lo = min(ia, ib), hi = max(ia, ib);
    return uint(max(lo, min(hi, ic)));
}

uint mul_hi_u32(uint a, uint b)
{
    return uint((uint64_t(a) * uint64_t(b)) >> 32u);
}

// Decode 24-bit (12+12) octahedral normal stored across 3 unorm8 channels.
float3 decode_oct12(float3 rgb)
{
    uint r = uint(255.0f * rgb.x);
    uint g = uint(255.0f * rgb.y);
    uint b = uint(255.0f * rgb.z);
    uint packed = (g << 8u) | r;
    uint ox = packed & 0xfffu;
    uint oy = bfe_u32((b << 16u) | packed, 12u, 12u);
    float fx = mad(0.000488400517f, float(ox), -1.0f);
    float fy = mad(0.000488400517f, float(oy), -1.0f);
    float fz = (1.0f - abs(fx)) - abs(fy);
    float t  = saturate(-fz);
    fx += (fx >= 0.0f) ? -t : t;
    fy += (fy >= 0.0f) ? -t : t;
    float invLen = rsqrt(mad(fz, fz, mad(fx, fx, fy * fy)));
    return float3(fx * invLen, fy * invLen, fz * invLen);
}

// ---------------------------------------------------------------------------------------------------
// PCSS evaluators. Resolve the small 8-tap table at compile time.

// 8-tap opaque PCSS blocker search & variable-penumbra integration.
float eval_pcss8(
    Texture2D<float4> shadowMap,
    float2 baseUV, float baseZ,
    float rotSin, float rotCos,
    float2 texelScale,
    float maxRadius, float depthSlope, float blockerScale,
    float penumbraCtrl, float prePassAvg,
    bool nDotSunPos)
{
    float slopeMul = mad(penumbraCtrl, 0.5f, 0.5f) * 2.0f;
    float rcpMaxR  = 1.0f / maxRadius;
    float sinR     = maxRadius * rotSin;
    float cosR     = maxRadius * rotCos;
    float slopeZ   = (maxRadius * slopeMul) * depthSlope;

    float uSin = texelScale.x * sinR;
    float vSin = texelScale.y * sinR;
    float uCos = texelScale.x * cosR;
    float vCos = texelScale.y * cosR;

    float blockerDepthSum = 0.0f;
    float blockerWeightSum = 0.0f;
    uint blockedMask = 0u;

    [unroll]
    for (uint k = 0u; k < 8u; ++k)
    {
        float4 tap = kPcssTap8[k];
        float dx = mad(tap.x, uCos, tap.y * uSin);
        float dy = mad(tap.x, vSin, -tap.y * vCos);
        float2 uv = mad(tap.z, float2(dx, dy), baseUV);
        float zTest = mad(-tap.z, slopeZ, baseZ);
        float d = shadowMap.SampleLevel(samp_2, uv, 0.0f).x;
        if (zTest > d)
        {
            blockedMask |= (1u << k);
            blockerDepthSum = mad(tap.w, d, blockerDepthSum);
            blockerWeightSum += tap.w;
        }
    }

    float safeW = max(0.000010f, blockerWeightSum);
    float penumbra = 0.0f;
    if (blockerWeightSum != 0.0f)
    {
        float avgDiff = mad(1.0f / safeW, -blockerDepthSum, baseZ);
        penumbra = avgDiff * blockerScale;
    }
    penumbra = max(0.031250f, saturate(penumbra * rcpMaxR));
    float p2 = penumbra * penumbra;
    float smoothBlend = saturate(3.0f * penumbra) * penumbraCtrl;

    float litSum = nDotSunPos ? 0.0009765625f : (0.0009765625f * prePassAvg);
    float rcpP2 = 1.0f / p2;

    [unroll]
    for (uint j = 0u; j < 8u; ++j)
    {
        float ring = saturate(min(kPcssRing8[j + 1u], p2) - kPcssRing8[j]);
        if ((blockedMask & (1u << j)) == 0u)
        {
            litSum += ring;
        }
    }

    float vis = litSum * rcpP2;
    if (nDotSunPos)
    {
        vis *= prePassAvg;
    }
    float vis2 = vis * vis;
    float smoothStep = mad(vis, -2.0f, 3.0f);
    float delta = mad(vis2, smoothStep, -vis2);
    return mad(smoothBlend, delta, vis2);
}

#if TILED_SHADOW_ALPHA_CB
// 12-tap opaque PCSS blocker search & variable-penumbra integration.
float eval_pcss12(
    Texture2D<float4> shadowMap,
    float2 baseUV, float baseZ,
    float rotSin, float rotCos,
    float2 texelScale,
    float maxRadius, float depthSlope, float blockerScale,
    float penumbraCtrl, float prePassAvg,
    bool nDotSunPos)
{
    float slopeMul = mad(penumbraCtrl, 0.5f, 0.5f) * 2.0f;
    float rcpMaxR  = 1.0f / maxRadius;
    float sinR     = maxRadius * rotSin;
    float cosR     = maxRadius * rotCos;
    float slopeZ   = (maxRadius * slopeMul) * depthSlope;

    float uSin = texelScale.x * sinR;
    float vSin = texelScale.y * sinR;
    float uCos = texelScale.x * cosR;
    float vCos = texelScale.y * cosR;

    float blockerDepthSum = 0.0f;
    float blockerWeightSum = 0.0f;
    uint blockedMask = 0u;

    [loop]
    for (uint k = 0u; k < 12u; ++k)
    {
        float4 tap = kPcssTap12[k];
        float dx = mad(tap.x, uCos, tap.y * uSin);
        float dy = mad(tap.x, vSin, -tap.y * vCos);
        float2 uv = mad(tap.z, float2(dx, dy), baseUV);
        float zTest = mad(-tap.z, slopeZ, baseZ);
        float d = shadowMap.SampleLevel(samp_2, uv, 0.0f).x;
        if (zTest > d)
        {
            blockedMask |= (1u << k);
            blockerDepthSum = mad(tap.w, d, blockerDepthSum);
            blockerWeightSum += tap.w;
        }
    }

    float safeW = max(0.000010f, blockerWeightSum);
    float penumbra = 0.0f;
    if (blockerWeightSum != 0.0f)
    {
        float avgDiff = mad(1.0f / safeW, -blockerDepthSum, baseZ);
        penumbra = avgDiff * blockerScale;
    }
    penumbra = max(0.031250f, saturate(penumbra * rcpMaxR));
    float p2 = penumbra * penumbra;
    float smoothBlend = saturate(3.0f * penumbra) * penumbraCtrl;

    float litSum = nDotSunPos ? 0.0009765625f : (0.0009765625f * prePassAvg);
    float rcpP2 = 1.0f / p2;

    [loop]
    for (uint j = 0u; j < 12u; ++j)
    {
        float ring = saturate(min(kPcssRing12[j + 1u], p2) - kPcssRing12[j]);
        if ((blockedMask & (1u << j)) == 0u)
        {
            litSum += ring;
        }
    }

    float vis = litSum * rcpP2;
    if (nDotSunPos)
    {
        vis *= prePassAvg;
    }
    float vis2 = vis * vis;
    float smoothStep = mad(vis, -2.0f, 3.0f);
    float delta = mad(vis2, smoothStep, -vis2);
    return mad(smoothBlend, delta, vis2);
}

// 12-tap dual-map (opaque + translucent) PCSS + 6-tap colored translucent shadow PCSS (Pass 0 AlphaCB).
void eval_pcss12_alpha(
    Texture2D<float4> shadowMap,
    Texture2D<float4> transDepthMap,
    Texture2D<float4> colShadowMap,
    float2 baseUV, float baseZ,
    float2 pcfUV0, float2 pcfUV1, float2 pcfUV2,
    float rotSin, float rotCos,
    float2 texelScale,
    float maxRadius, float depthSlope, float blockerScale,
    float penumbraCtrl, float prePassAvg,
    bool nDotSunPos,
    out float outVis,
    out float3 outCol)
{
    float slopeMul = mad(penumbraCtrl, 0.5f, 0.5f) * 2.0f;
    float rcpMaxR  = 1.0f / maxRadius;
    float sinR     = maxRadius * rotSin;
    float cosR     = maxRadius * rotCos;
    float slopeZ   = (maxRadius * slopeMul) * depthSlope;

    float uSin = texelScale.x * sinR;
    float vSin = texelScale.y * sinR;
    float uCos = texelScale.x * cosR;
    float vCos = texelScale.y * cosR;

    float opDepthSum = 0.0f;
    float opWeightSum = 0.0f;
    uint  opBlockedMask = 0u;

    float trDepthSum = 0.0f;
    float trWeightSum = 0.0f;
    uint  trBlockedMask = 0u;

    [loop]
    for (uint k = 0u; k < 12u; ++k)
    {
        float4 tap = kPcssTap12[k];
        float dx = mad(tap.x, uCos, tap.y * uSin);
        float dy = mad(tap.x, vSin, -tap.y * vCos);
        float2 uv = mad(tap.z, float2(dx, dy), baseUV);
        float zTest = mad(-tap.z, slopeZ, baseZ);

        float dOp = shadowMap.SampleLevel(samp_2, uv, 0.0f).x;
        if (zTest > dOp)
        {
            opBlockedMask |= (1u << k);
            opDepthSum = mad(tap.w, dOp, opDepthSum);
            opWeightSum += tap.w;
        }

        float dTr = transDepthMap.SampleLevel(samp_2, uv, 0.0f).x;
        if (zTest > dTr)
        {
            trBlockedMask |= (1u << k);
            trDepthSum = mad(tap.w, dTr, trDepthSum);
            trWeightSum += tap.w;
        }
    }

    // Opaque 12-ring visibility.
    float safeOpW = max(0.000010f, opWeightSum);
    float opPen = 0.0f;
    if (opWeightSum != 0.0f)
    {
        float avgDiff = mad(-opDepthSum, 1.0f / safeOpW, baseZ);
        opPen = avgDiff * blockerScale;
    }
    opPen = max(0.031250f, saturate(opPen * rcpMaxR));
    float opP2 = opPen * opPen;
    float smoothBlend = saturate(3.0f * opPen) * penumbraCtrl;

    float litSum = nDotSunPos ? 0.0009765625f : (0.0009765625f * prePassAvg);
    float rcpOpP2 = 1.0f / opP2;

    [loop]
    for (uint j = 0u; j < 12u; ++j)
    {
        float ring = saturate(min(kPcssRing12[j + 1u], opP2) - kPcssRing12[j]);
        if ((opBlockedMask & (1u << j)) == 0u)
        {
            litSum += ring;
        }
    }

    float vis = litSum * rcpOpP2;
    if (nDotSunPos)
    {
        vis *= prePassAvg;
    }
    float vis2 = vis * vis;
    float smoothStep = mad(vis, -2.0f, 3.0f);
    float delta = mad(vis2, smoothStep, -vis2);
    outVis = mad(smoothBlend, delta, vis2);

    // Translucent 6-tap colored PCSS filter.
    float transCenterD = transDepthMap.SampleLevel(samp_2, baseUV, 0.0f).x;
    float3 colPre = float3(1.0f, 1.0f, 1.0f);
    if (baseZ > transCenterD)
    {
        float3 c0 = colShadowMap.SampleLevel(samp_1, pcfUV1, baseZ).xyz;
        float3 c1 = colShadowMap.SampleLevel(samp_1, pcfUV0, baseZ).xyz;
        float3 c2 = colShadowMap.SampleLevel(samp_1, pcfUV2, baseZ).xyz;
        float3 avg3 = c0 + c1 + c2;
        colPre = mad(mad(0.333333343f, avg3, -1.0f), prePassAvg, 1.0f);
    }

    float safeTrW = max(0.000010f, trWeightSum);
    float trPen = 0.0f;
    if (trWeightSum != 0.0f)
    {
        float avgDiff = mad(-trDepthSum, 1.0f / safeTrW, baseZ);
        trPen = avgDiff * blockerScale;
    }
    trPen = max(0.031250f, saturate(trPen * rcpMaxR));
    float trP2 = trPen * trPen;

    float3 colSum = 0.0009765625f * colPre;
    [loop]
    for (uint m = 0u; m < 6u; ++m)
    {
        float3 tap = kTransTap6[m];
        float dx = mad(tap.x, uCos, tap.y * uSin);
        float dy = mad(tap.x, vSin, -tap.y * vCos);
        float2 uv = mad(tap.z, float2(dx, dy), baseUV);
        float3 c = colShadowMap.SampleLevel(samp_2, uv, 0.0f).xyz;
        float ring = saturate(min(kTransRing6[m + 1u], trP2) - kTransRing6[m]);
        colSum += ((trBlockedMask & (1u << m)) != 0u) ? (ring * c) : float3(ring, ring, ring);
    }
    outCol = colSum * (1.0f / trP2);
}
#endif

// Single step visibility evaluation for screen-space contact shadow raymarch.
float eval_contact_step(
    float rawDepth, float zRay, float thick,
    bool allowPos, bool isLinearMode,
    float zBiasBase, float occNeg, float occPos,
    float scaleNeg, float scalePos, float thicknessMul)
{
    bool neg = (rawDepth < 0.0f);
    float absD = asfloat(0x7fffffffu & asuint(rawDepth));
    float occ = neg ? occNeg : (allowPos ? occPos : 0.0f);
    if (isLinearMode)
    {
        float onePlus = zBiasBase + 1.0f;
        float scale = neg ? scaleNeg : scalePos;
        float dSub = onePlus - absD;
        float rSub = onePlus - zRay;
        if (rSub < scale * dSub)
        {
            return (absD < zRay) ? 1.0f : mad(-1.0f, occ, 1.0f);
        }
        return 1.0f;
    }
    else
    {
        float halfThick = thicknessMul * thick;
        float zMid = mad(thicknessMul, thick, zRay);
        return (abs(zMid - absD) < halfThick) ? (1.0f - occ) : 1.0f;
    }
}

// ---------------------------------------------------------------------------------------------------
[numthreads(128, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gi : SV_GroupIndex)
{
    // Shared descriptors hoisted once per threadgroup.
    uint e_0_140 = list_word(0u, 0x140u);
    uint e_0_4a0 = list_word(0u, 0x4a0u);
    uint e_0_540 = list_word(0u, 0x540u);
    uint e_0_780 = list_word(0u, 0x780u);
    uint e_1_80  = list_word(1u, 0x80u);
    uint e_1_e0  = list_word(1u, 0xe0u);
    uint e_1_120 = list_word(1u, 0x120u);

    uint sh_0_140 = view_shift(e_0_140);
    uint sh_1_80  = view_shift(e_1_80);

    // Preload frequently used constant blocks.
    uint e_1_0 = list_word(1u, 0x0u);
    float3 sunDir = asfloat(load4(raw_const(e_1_0, view_shift(e_1_0), 272u))).xyz;

    uint2 w_e1_e0_80 = cbv_at(e_1_e0, 80u);
    float4 c_e1_e0_80 = asfloat(load4(w_e1_e0_80, 0u));
    float4 c_e1_e0_96 = asfloat(load4(w_e1_e0_80, 16u));

    uint2 w_e1_80_8 = raw_const(e_1_80, sh_1_80, 8u);
    float4 proj0 = asfloat(load4(w_e1_80_8, 0u));
    float4 proj1 = asfloat(load4(w_e1_80_8, 16u));
    float4 proj2 = asfloat(load4(raw_const(e_1_80, sh_1_80, 40u)));
    float  depthOff = proj0.y + 1.0f;

    // Read tile coordinates and flags.
    uint group = group_id.x + ud[1].w;
    uint listSlot = (load1(cbv_at(list_word(1u, 0xc0u), 0u)) & 31u) << 3u;
    uint e_1_20 = list_word(1u, 0x20u);
    uint tileBase = load1(raw_const(e_1_20, view_shift(e_1_20), listSlot));
    uint tile = typed_rw_x(e_0_780, tileBase + group);
    uint tileX = (tile & 0xffu) << 4u;
    uint tileY = ((tile >> 8u) & 0xffu) << 4u;
    uint tileFlags = tile >> 16u;

    // Clear double-buffered 64-lane wave exchange flags + Pass 2 group flag (all 128 threads meet).
    if (gi < 9u) wave_flags[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();

    // Checkerboard 2x1 pair coordinates (8x16 threads covering 16x16 tile).
    float4 screenDims = asfloat(load4(raw_const(e_1_80, sh_1_80, 68u)));
    uint frameIdx = load1(raw_const(e_0_140, sh_0_140, 1520u));
    uint localX   = (gi & 7u) << 1u;
    uint localY   = (gi >> 3u) & 15u;
    uint py       = tileY + localY;
    uint pairX1   = localX | ((frameIdx + localY) & 1u);
    uint px1      = tileX + pairX1;
    uint px2      = tileX + (pairX1 ^ 1u);
    bool inBounds = (float(px1) < screenDims.x) && (float(py) < screenDims.y);

    // Persistent outputs across Pass 0 (Pixel 1) and optional Pass 1 (Pixel 2).
    float  outShadow1     = 0.0f;
    float  outShadow1_alt = 0.0f;
    float  outShadow2     = 0.0f;
    float3 outColor1      = float3(0.0f, 0.0f, 0.0f);
    bool   tileMark1      = false;
    bool   doPass2        = false;

    [loop]
    for (uint pass = 0u; pass < 2u; ++pass)
    {
        bool active = (pass == 0u) ? inBounds : doPass2;
        uint px = (pass == 0u) ? px1 : px2;

        float  passShadowA = 0.0f;
        float  passShadowB = 0.0f;
        float3 passColor   = float3(0.0f, 0.0f, 0.0f);
        bool   passMark    = false;
        bool   doAmbientMix = false;

        bool   needWaveBranch2 = false;
        bool   probeHit = false;
        uint   waveSlot = (pass << 2u) | (gi >> 6u);

        // Saved contact-shadow state for Branch 2 post-barrier continuation (steps 4..11).
        uint   csHeapSlot = 0u;
        float  csVis = 1.0f;
        float3 csPos = float3(0.0f, 0.0f, 0.0f);
        float3 csStep = float3(0.0f, 0.0f, 0.0f);
        float  csThick = 0.0f;
        float  csStepScale = 1.0f;
        float  csJitter = 0.0f;
        bool   csLinearMode = false;
        float  csZBiasBase = 0.0f;
        float  csOccNeg = 0.0f;
        float  csOccPos = 0.0f;
        float  csScaleNeg = 0.0f;
        float  csScalePos = 0.0f;
        float  csThicknessMul = 1.0f;
        float  csFadeMul = 0.0f;
        float  csFadeLinZ = 0.0f;
        float  csBackfaceFlag = 0.0f;
        bool   csApplyFinal = false;

        if (active)
        {
            float2 pixF = float2(float(int(px)), float(int(py)));
            float2 uv = (pixF + 0.5f) * screenDims.zw;
            float2 ndc = float2(mad(uv.x, 2.0f, -1.0f), mad(uv.y, -2.0f, 1.0f));

            bool hasHalfResFlag = (tileFlags & 0x2004u) != 0u;
            bool hasCloudFlag   = (tileFlags & 0x8u) != 0u;

            // G-buffer loads.
            float4 g680   = tex(list_word(0u, 0x680u)).Load(int3(px, py, 0));
            float  g3c0_w = tex(list_word(0u, 0x3c0u)).Load(int3(px, py, 0)).w;
            float4 g560   = tex(list_word(0u, 0x560u)).Load(int3(px, py, 0));
            float  rawDepth = tex(e_0_540).Load(int3(px, py, 0)).x;
            uint   g320_y = utex(list_word(0u, 0x320u)).Load(int3(px, py, 0)).y;
            float4 g440   = tex(list_word(0u, 0x440u)).Load(int3(px, py, 0));

            // Frustum ray reconstruction.
            float4 frustum0 = asfloat(load4(cbv_at(e_1_120, 0u)));
            float4 frustum1 = asfloat(load4(cbv_at(e_1_120, 16u)));
            float4 frustum2 = asfloat(load4(cbv_at(e_1_120, 32u)));
            float2 ndcBias  = asfloat(load2(cbv_at(e_1_120, 64u)));
            float4 cascMat0 = asfloat(load4(cbv_at(e_1_e0, 0u)));
            float4 cascMat1 = asfloat(load4(cbv_at(e_1_e0, 16u)));
            float4 cascMat2 = asfloat(load4(cbv_at(e_1_e0, 32u)));
            float  roughParam = asfloat(load1(raw_const(e_0_140, sh_0_140, 308u)));

            float nxBias = (ndc.x + ndcBias.x) * frustum0.w;
            float nyBias = (ndc.y + ndcBias.y) * frustum1.w;
            float3 viewRay = mad(frustum1.xyz, nyBias, frustum0.xyz * nxBias) - frustum2.xyz;
            float3 cascRay = mad(cascMat2.xyz, viewRay.z, mad(cascMat1.xyz, viewRay.y, cascMat0.xyz * viewRay.x));

            // Shading normal, material ID, thickness/roughness param, object/mesh ID.
            float3 N = decode_oct12(g680.yzw);
            uint matId = uint(255.0f * g3c0_w) & 31u;
            uint matFlags = kMatFlags[matId];
            float absDepth = asfloat(0x7fffffffu & asuint(rawDepth));

            float rTerm = mad(g560.x, asfloat(0x40b84a12u), -2.879521f);
            float thickParam = roughParam * (rTerm * abs(mad(g560.x, 2.0f, -1.0f)));
            uint objPacked = (uint(255.0f * g560.w) << 8u) | uint(255.0f * g560.z);

            // Reconstruct linear depth, camera-relative world pos, and geometric normal from 2 neighbor depths.
            float maxXf = screenDims.x - 1.0f;
            float maxYf = screenDims.y - 1.0f;
            uint maxXi = uint(int(maxXf));
            uint maxYi = uint(int(maxYf));
            uint stepX = (pixF.x == maxXf) ? 0xffffffffu : 1u;
            uint stepY = (pixF.y == maxYf) ? 0xffffffffu : 1u;
            bool flipGeo = (stepX != stepY);

            uint cx0 = med3_i32(px, 0u, maxXi);
            uint cy0 = med3_i32(py, 0u, maxYi);
            uint cx1 = med3_i32(px + stepX, 0u, maxXi);
            uint cy1 = med3_i32(py + stepY, 0u, maxYi);
            float dNeighborX = tex(e_0_540).Load(int3(cx1, cy0, 0)).x;
            float dNeighborY = tex(e_0_540).Load(int3(cx0, cy1, 0)).x;

            float linZ = proj0.x / (depthOff - absDepth);
            float3 camPos = linZ * viewRay;

            float ndcX0 = mad((pixF.x + 0.5f) * 2.0f, screenDims.z, -1.0f);
            float ndcY0 = mad(-((pixF.y + 0.5f) * 2.0f), screenDims.w, 1.0f);
            float ndcX1 = mad(float(int(stepX)) * 2.0f, screenDims.z, ndcX0);
            float ndcY1 = mad(-(float(int(stepY)) * 2.0f), screenDims.w, ndcY0);

            float3 rayX = float3(
                mad(proj0.z, ndcX1, mad(proj0.w, ndcY0, proj1.x)),
                mad(proj1.y, ndcX1, mad(proj1.z, ndcY0, proj1.w)),
                mad(proj2.x, ndcX1, mad(proj2.y, ndcY0, proj2.z))
            );
            float3 rayY = float3(
                mad(proj0.z, ndcX0, mad(proj0.w, ndcY1, proj1.x)),
                mad(proj1.y, ndcX0, mad(proj1.z, ndcY1, proj1.w)),
                mad(proj2.x, ndcX0, mad(proj2.y, ndcY1, proj2.z))
            );

            float linZX = proj0.x / (depthOff - abs(dNeighborX));
            float linZY = proj0.x / (depthOff - abs(dNeighborY));
            float3 dPdx = mad(rayX, linZX, -camPos);
            float3 dPdy = mad(rayY, linZY, -camPos);

            float3 geoRaw = float3(
                mad(dPdy.y, dPdx.z, -(dPdy.z * dPdx.y)),
                mad(dPdy.z, dPdx.x, -(dPdy.x * dPdx.z)),
                mad(dPdy.x, dPdx.y, -(dPdy.y * dPdx.x))
            );
            float geoSign = flipGeo ? -1.0f : 1.0f;
            float invGeoLen = rsqrt(dot(geoRaw, geoRaw)) * geoSign;
            float3 geoTmp = geoRaw * invGeoLen;
            float invGeoLen2 = rsqrt(dot(geoTmp, geoTmp));
            float3 geoN = geoTmp * invGeoLen2;

            float g680_invX = 1.0f - g680.x;
            float subsurfFactor = g440.w;

            // Material-specific flag & normal adjustments.
            if ((matFlags & 0x80u) == 0u)
            {
                if ((matFlags & 0x2400u) == 0u)
                {
                    float outSub = 0.0f;
                    if ((matFlags & 0x5u) == 0x5u ||
                        (matFlags & 0x8001u) == 0x8001u ||
                        (matFlags & 0x3u) == 0x3u ||
                        (matFlags & 0x1001u) == 0x1001u)
                    {
                        outSub = 0.0f;
                    }
                    else if ((matFlags & 0xcu) == 0xcu || (matFlags & 0xau) == 0xau)
                    {
                        if (g440.w > 0.0f) matFlags |= 0x10u;
                        outSub = subsurfFactor;
                    }
                    else if ((matFlags & 0x8040u) == 0x8040u)
                    {
                        outSub = 0.0f;
                    }
                    else if ((matFlags & 0x1000u) == 0u)
                    {
                        if ((matFlags & 0x10u) == 0u)
                        {
                            if ((matFlags & 0x4201u) == 0u && matFlags != 0u && g440.w > 0.0f)
                            {
                                outSub = g440.w;
                                matFlags |= 0x10u;
                            }
                        }
                        else
                        {
                            if (matId == 0x1bu)
                            {
                                uint nib = bfe_u32(uint(255.0f * g440.w), 4u, 4u);
                                subsurfFactor = 0.0666666701f * float(nib & 0xffu);
                            }
                            outSub = subsurfFactor;
                        }
                    }
                    else
                    {
                        if ((matFlags & 0x20010u) == 0x20010u)
                        {
                            uint nib = bfe_u32(uint(255.0f * g440.w), 4u, 4u);
                            outSub = 0.0666666701f * float(nib & 0xffu);
                        }
                    }
                    subsurfFactor = outSub;
                }
                else
                {
                    // Decal / rain / wetness / hair overlay normal & flag adjustment.
                    uint linPix = uint(mad(screenDims.x, float(py), float(px)));
                    uint bitWord = typed_x(list_word(0u, 0xa0u), linPix >> 5u);
                    uint bitHit  = (1u << (linPix & 31u)) & bitWord;

                    float4 g480 = tex(list_word(0u, 0x480u)).Load(int3(px, py, 0));
                    float4 g740 = tex(list_word(0u, 0x740u)).Load(int3(px, py, 0));

                    float3 N2 = decode_oct12(g480.xyz);
                    float overlayW = 1.0f - g480.w;
                    float blendW = 0.0f;
                    uint  useOverlayN = 0u;
                    float outSub = 0.0f;

                    if ((matFlags & 0x2000u) == 0u)
                    {
                        if ((matFlags & 0x400u) != 0u)
                        {
                            useOverlayN = bfe_u32(uint(255.0f * g560.x), 6u, 1u);
                            uint idxLo = uint(255.0f * g740.x);
                            uint idxHi = uint(255.0f * g740.y);
                            uint surfIdx = ((idxHi << 8u) & 0x700u) | idxLo;
                            float wetAmt = ((idxHi & 8u) == 0u) ? g740.z : 0.0f;

                            float3 baseN = N;
                            float3 tX = float3(1.0f, 0.0f, 0.0f);
                            float3 tY = float3(0.0f, 0.0f, 0.0f);
                            float3 tZ = float3(0.0f, 1.0f, 0.0f);

                            if (surfIdx != 0x7ffu)
                            {
                                uint e_0_1e0 = list_word(0u, 0x1e0u);
                                uint sh_0_1e0 = view_shift(e_0_1e0);
                                float3 sVec = asfloat(load3(raw_at(e_0_1e0, sh_0_1e0, surfIdx * STRIDE_0_1e0 + 0u)));
                                float3 nVec = asfloat(load3(raw_at(e_0_1e0, sh_0_1e0, surfIdx * STRIDE_0_1e0 + 12u)));
                                tZ = nVec;
                                float dSN = dot(sVec, nVec);
                                float3 ortho = mad(nVec, -dSN, sVec);
                                float invO = rsqrt(dot(ortho, ortho));
                                tX = ortho * invO;
                                float3 bi = float3(
                                    mad(nVec.z, sVec.y, -(nVec.y * sVec.z)),
                                    mad(nVec.x, sVec.z, -(nVec.z * sVec.x)),
                                    mad(nVec.y, sVec.x, -(nVec.x * sVec.y))
                                );
                                float invB = rsqrt(dot(bi, bi));
                                tY = bi * invB;

                                if (g740.z < 1.0f)
                                {
                                    float2 ripParams = asfloat(load2(cbv_at(list_word(0u, 0x840u), 56u)));
                                    float ripW = 1.0f - g740.z;
                                    float2 ripUV = ripParams.y * g440.yz;
                                    float2 ripS = tex(list_word(0u, 0x2c0u)).SampleLevel(samp_0, ripUV, 0.0f).xy;
                                    float2 ripD = mad(ripS, 2.0f, -1.0f) * ripParams.x;
                                    float3 deltaN = mad(tX, ripD.x, tY * ripD.y);
                                    float3 pertN = mad(deltaN, ripW, N);
                                    float invP = rsqrt(dot(pertN, pertN));
                                    baseN = pertN * invP;
                                }
                            }

                            float3 mixedN = mad(N2 - baseN, overlayW, baseN);
                            float invM = rsqrt(dot(mixedN, mixedN));
                            N2 = mixedN * invM;

                            uint newFlags = matFlags | 0x1u;
                            if (surfIdx != 0x7ffu && wetAmt > 0.0196078438f)
                            {
                                uint e_0_840 = list_word(0u, 0x840u);
                                float2 g440_sn = mad(g440.yz, 2.0f, -1.0f);
                                float4 wetC = asfloat(load4(cbv_at(e_0_840, 80u)));
                                float  wetG680 = asfloat(load1(cbv_at(e_0_840, 64u)));
                                newFlags = matFlags | 0x805u;

                                float mag = sqrt(dot(g440_sn, g440_sn));
                                float3 dirW = mad(tY, g440_sn.y, tX * g440_sn.x);
                                float invD = rsqrt(dot(dirW, dirW));
                                float powTerm = exp2(wetC.z * log2(saturate(wetC.x * mag)));

                                float3 diffD = mad(-dirW, invD, -tZ);
                                float3 sDiff = wetC.y * diffD;
                                float3 tiltN = mad(-powTerm, sDiff, mad(wetC.y, diffD, tZ));
                                float invT = rsqrt(dot(tiltN, tiltN));
                                float3 wetN = mad(mad(tiltN, invT, -N), wetAmt, N);
                                float invWN = rsqrt(dot(wetN, wetN));
                                N = wetN * invWN;
                                g680_invX = wetG680;
                            }
                            matFlags = newFlags;
                            blendW = overlayW;
                            thickParam = 0.0f;
                        }
                        outSub = 0.0f;
                    }
                    else
                    {
                        matFlags |= 0x10u;
                        uint g740_x8 = uint(255.0f * g740.x);
                        if (((g740_x8 & 0x80u) | bitHit) != 0u)
                        {
                            useOverlayN = bfe_u32(uint(255.0f * g560.x), 6u, 1u);
                        }
                        if (bitHit != 0u)
                        {
                            float3 mixedN = mad(N2 - N, overlayW, N);
                            float invM = rsqrt(dot(mixedN, mixedN));
                            N2 = mixedN * invM;
                            blendW = overlayW;
                        }
                        thickParam = 0.0f;
                        outSub = g740.w;
                    }

                    if (useOverlayN != 0u && (((matFlags & 0x400u) | bitHit) != 0u))
                    {
                        float3 finalN = mad(N2 - N, blendW, N);
                        float invF = rsqrt(dot(finalN, finalN));
                        N = finalN * invF;
                    }
                    subsurfFactor = outSub;
                }
            }

            uint g320_low3 = g320_y & 7u;
            bool isSky = (g320_low3 == 7u);

            if (!isSky)
            {
                bool isSpecialMat = (matFlags & 0x490u) != 0u;
                waveSlot = (pass << 2u) | ((isSpecialMat ? 2u : 0u) + (gi >> 6u));

                // Path A skips shadow evaluation if backface-culled against sunDir; Path B always evaluates.
                bool evalShadow = true;
                if (!isSpecialMat)
                {
                    float backTest = (-dot(N, sunDir)) + 0.01f;
                    if (backTest < 0.0f) evalShadow = false;
                }

                if (evalShadow)
                {
                    doAmbientMix = true;

                    // Cloud / canopy shadow depth override.
                    float g4a0_x = tex(e_0_4a0).Load(int3(px, py, 0)).x;
                    uint  c120_280 = load1(cbv_at(e_1_120, 280u));
                    float4 camOrigin = asfloat(load4(cbv_at(e_1_120, 48u)));
                    bool  c120_bit1 = ((c120_280 >> 1u) & 1u) == 1u;

                    float shadowLinZ = linZ;
                    if (g680_invX == 0.0f && ((matFlags >> 6u) & 1u) == 1u)
                    {
                        shadowLinZ = proj0.x / (depthOff - g4a0_x);
                    }

                    float3 worldPos = mad(shadowLinZ, viewRay, camOrigin.xyz);
                    float canopyShadow = 1.0f;

                    if (hasCloudFlag)
                    {
                        uint e_0_120 = list_word(0u, 0x120u);
                        float2 cloudParams = asfloat(load2(raw_const(e_0_120, view_shift(e_0_120), 580u)));
                        uint2 w_e1_528 = cbv_at(e_1_e0, 528u);
                        float4 cm0 = asfloat(load4(w_e1_528, 0u));
                        float4 cm1 = asfloat(load4(w_e1_528, 16u));
                        float4 cm2 = asfloat(load4(cbv_at(e_1_e0, 560u)));

                        float cu = dot(cm0.xyz, worldPos) + cm0.w;
                        float cv = dot(cm1.xyz, worldPos) + cm1.w;
                        float cz = dot(cm2.xyz, worldPos) + cm2.w;
                        float2 cNdc = mad(float2(cu, cv), 2.0f, -1.0f);

                        float3 cSamp = float3(0.0f, 0.0f, 0.0f);
                        float cEdge = 1.0f;
                        if (abs(cNdc.x) <= 1.0f && abs(cNdc.y) <= 1.0f)
                        {
                            cSamp = tex(list_word(0u, 0x4e0u)).SampleLevel(samp_1, float2(cu, cv), 1.0f).xyz;
                            cEdge = saturate(10.0f * (max(abs(cNdc.x), abs(cNdc.y)) - 0.9f));
                        }
                        float att = min(cSamp.z, max_zero(mad(cSamp.y, cz, -cSamp.x)));
                        float cVis = saturate(exp2(-1.442695f * att) + cloudParams.y);
                        canopyShadow = mad(cloudParams.x - cVis, cEdge, cVis);
                    }

                    // Blue-noise temporal jitter & rotation.
                    bool  s89_nz = (c120_280 & 2u) != 0u;
                    float3 cascPos = shadowLinZ * cascRay;
                    Texture2DArray<float4> blueNoiseTex = tex_array(list_word(0u, 0x5e0u));
                    float blueNoise = blueNoiseTex.Load(int4(px & 63u, py & 63u, 0u, 0)).x;
                    float2 e1_136 = asfloat(load2(cbv_at(e_1_e0, 136u)));
                    uint  e1_452  = load1(cbv_at(e_1_e0, 452u));
                    bool  hasZBounds = (e1_452 != 0u);
                    bool  hasCascadeFade = (asuint(e1_136.x) != 0u);

                    float frameGold = 0.618034f * float(frameIdx & 63u);
                    float noise = fract_(frameGold + blueNoise);
                    float angle = noise - trunc(noise);
                    float rotSin = sin_turns(angle);
                    float rotCos = cos_turns(angle);

                    bool hasSubsurf = (subsurfFactor > 0.0f);
                    uint objBit20 = 0u;
                    uint objBit21Only = 0u;
                    if (g320_low3 == 0u && hasSubsurf)
                    {
                        uint e_0_260 = list_word(0u, 0x260u);
                        uint e_0_60  = list_word(0u, 0x60u);
                        uint meshId = load1(raw_at(e_0_260, view_shift(e_0_260), objPacked * STRIDE_0_260 + 12u)) >> 16u;
                        uint matWord = load1(raw_at(e_0_60, view_shift(e_0_60), meshId * STRIDE_0_60 + 24u));
                        objBit20 = bfe_u32(matWord, 20u, 1u);
                        objBit21Only = ((matWord & 0x300000u) == 0x200000u) ? 1u : 0u;
                    }
                    bool hasFolFade = (objBit20 != 0u);

                    float cascadeVis1 = 0.0f;
                    float cascadeVis2 = 0.0f;
                    float cascadeFade = 0.0f;
                    passColor = float3(1.0f, 1.0f, 1.0f);
                    passMark = false;

                    uint cascadesEnabled = load1(cbv_at(e_1_e0, 60u));
                    if (cascadesEnabled != 0u)
                    {
                        // Cascade selection & normal/slope bias.
                        float4 c_e1_336 = asfloat(load4(cbv_at(e_1_e0, 336u)));
                        float nDotView = -dot(N, viewRay);
                        float halfR = roughParam * 0.5f;
                        float clampedT = med3_f32(nDotView * thickParam, -halfR, halfR);
                        float baseBias = (matId != 6u) ? (min(abs(thickParam), halfR) * 0.5f) : 0.0f;
                        float totalBias = mad(1.5f, abs(clampedT), baseBias);

                        float ditherThresh = mad(-cascMat2.w, noise, 0.5f);
                        float2 texelScale = float2(c_e1_336.z, 0.25f * c_e1_336.w);
                        float3 cThresh = mad(c_e1_e0_96.xyz, -c_e1_336.z, ditherThresh);

                        uint2 w_sc = cbv_at(e_1_e0, 144u);
                        float4 sc0 = asfloat(load4(w_sc, 0u));
                        float4 sc1 = asfloat(load4(w_sc, 16u));
                        float4 sc2 = asfloat(load4(w_sc, 32u));
                        float4 sc3 = asfloat(load4(w_sc, 48u));

                        uint2 w_of = cbv_at(e_1_e0, 208u);
                        float4 of0 = asfloat(load4(w_of, 0u));
                        float4 of1 = asfloat(load4(w_of, 16u));
                        float4 of2 = asfloat(load4(w_of, 32u));
                        float4 of3 = asfloat(load4(w_of, 48u));

                        float3 cp0 = mad(sc0.xyz, cascPos, of0.xyz);
                        float3 cp1 = mad(sc1.xyz, cascPos, of1.xyz);
                        float3 cp2 = mad(sc2.xyz, cascPos, of2.xyz);
                        float3 cp3 = mad(sc3.xyz, cascPos, of3.xyz);

                        float d0 = max(abs(cp0.x), abs(cp0.y));
                        float d1 = max(abs(cp1.x), abs(cp1.y));
                        float d2 = max(abs(cp2.x), abs(cp2.y));
                        float d3 = max(abs(cp3.x), abs(cp3.y));

                        if (hasZBounds)
                        {
                            d0 = max(5.00000048f * max_zero(abs(cp0.z - 0.5f) - 0.4f), d0);
                            d1 = max(5.00000048f * max_zero(abs(cp1.z - 0.5f) - 0.4f), d1);
                            d2 = max(5.00000048f * max_zero(abs(cp2.z - 0.5f) - 0.4f), d2);
                            d3 = max(5.00000048f * max_zero(abs(cp3.z - 0.5f) - 0.4f), d3);
                        }

                        uint cascMask = 8u;
                        if (d0 < cThresh.x)
                        {
                            bool allowC0 = true;
                            uint c0Flag = load1(raw_const(e_0_140, sh_0_140, 1324u));
                            if (c0Flag != 0x3f800000u)
                            {
                                uint e_0_220 = list_word(0u, 0x220u);
                                uint bitIdx = uint(screenDims.x) * py + px;
                                uint maskWord = load1(raw_at(e_0_220, view_shift(e_0_220), (bitIdx >> 5u) * STRIDE_0_220));
                                allowC0 = ((maskWord & (1u << (bitIdx & 31u))) != 0u);
                            }
                            if (allowC0) cascMask = 9u;
                        }
                        if (d1 < cThresh.y) cascMask |= 2u;
                        if (d2 < cThresh.z) cascMask |= 4u;

                        uint cascIdx = firstbitlow(cascMask);
                        float cascIdxF = float(int(cascIdx));
                        float distFade = saturate(-0.05f * (shadowLinZ - 35.0f));
                        float rcpC336x = 1.0f / c_e1_336.x;

                        float3 cp = (cascIdx == 1u) ? cp1 : ((cascIdx == 2u) ? cp2 : ((cascIdx == 3u) ? cp3 : cp0));
                        float biasZScale = asfloat(load1(cbv_at_index(e_1_e0, (9u + cascIdx) * STRIDE_1_e0 + 8u)));

                        uint2 w_b272 = cbv_at(e_1_e0, 272u);
                        float4 bMin = asfloat(load4(w_b272, 0u));
                        float4 bSlope = asfloat(load4(w_b272, 16u));
                        float4 bMax = asfloat(load4(cbv_at(e_1_e0, 304u)));
                        uint useMinMaxTex = load1(cbv_at(e_1_120, 292u));

                        float biasMin   = (cascIdx == 1u) ? bMin.y   : ((cascIdx == 2u) ? bMin.z   : ((cascIdx == 3u) ? bMin.w   : bMin.x));
                        float biasSlope = (cascIdx == 1u) ? bSlope.y : ((cascIdx == 2u) ? bSlope.z : ((cascIdx == 3u) ? bSlope.w : bSlope.x));
                        float biasMax   = (cascIdx == 1u) ? bMax.y   : ((cascIdx == 2u) ? bMax.z   : ((cascIdx == 3u) ? bMax.w   : bMax.x));

                        float2 smUV = float2(cp.x + 0.5f, 0.25f * ((cascIdxF + 0.5f) + cp.y));
                        float nDotSun = dot(N, sunDir);
                        bool  nDotSunPos = (nDotSun > 0.0f);

                        float slopeBias = min(mad(saturate(nDotSun + 1.0f) * rcpC336x, biasSlope, biasMin), biasMax);
                        float biasScale = totalBias / mad(cascIdxF + cascIdxF, distFade, 1.0f);

                        float smZ = mad(-biasScale, biasZScale, cp.z);
                        float jitterMul = noise;
                        float extraMinBias = biasMin;
                        if (cascIdx == 0u && objBit21Only != 0u && nDotSunPos)
                        {
                            float kBias = mad(7.0f, 1.0f - abs(nDotSun), 2.0f);
                            jitterMul = kBias + noise;
                            extraMinBias = kBias * biasMin;
                        }
                        smZ = mad(-slopeBias, jitterMul, smZ - extraMinBias);

                        #if TILED_SHADOW_ALPHA_CB
                        Texture2D<float4> colShadowTex = tex(list_word(0u, 0x3e0u));
                        float3 colCenter = colShadowTex.SampleLevel(samp_1, smUV, 0.0f).xyz;
                        bool hasAlpha = !(colCenter.x == 1.0f && colCenter.y == 1.0f && colCenter.z == 1.0f);
                        bool hasAlphaWave = isSpecialMat
                            ? WaveActiveAnyTrue(isSpecialMat && hasAlpha)
                            : WaveActiveAnyTrue((!isSpecialMat) && hasAlpha);
                        #endif

                        // Volumetric cloud / canopy optical depth shadow.
                        float cloudMix = saturate(1.33333337f * (1.0f - canopyShadow));
                        uint   e_0_860   = list_word(0u, 0x860u);
                        float4 volOrigin = asfloat(load4(cbv_at(list_word(1u, 0x100u), 192u)));
                        uint   volFlags  = load1(cbv_at(e_0_860, 1852u));
                        float4 volHi     = asfloat(load4(cbv_at(e_0_860, 1856u)));
                        float  relAlt    = worldPos.z - volOrigin.z;

                        if ((volFlags & 3u) != 0u && volHi.w > relAlt)
                        {
                            float4 volLo = asfloat(load4(cbv_at(e_0_860, 1840u)));
                            float3 extA = volLo.xyz;
                            float3 extB = volHi.xyz;

                            if ((volFlags & 8u) != 0u)
                            {
                                uint2 w_8a0 = cbv_at(list_word(0u, 0x8a0u), 0u);
                                float4 box0 = asfloat(load4(w_8a0, 0u));
                                float4 box1 = asfloat(load4(w_8a0, 16u));

                                float2 relXY = worldPos.xy - volOrigin.xy;
                                float2 c0 = mad(-0.5f, box1.zw, relXY) - box1.xy;
                                float2 edge = saturate(abs(c0) / (0.5f * box1.zw));
                                float blendT = saturate(5.00000048f * (max(edge.x, edge.y) - 0.8f));
                                blendT = blendT * blendT * mad(-2.0f, blendT, 3.0f);

                                float2 uvNear = float2((relXY.x - box1.x) / box1.z, mad(-(relXY.y - box1.y), 1.0f / box1.w, 1.0f));
                                float2 uvFar  = float2((relXY.x - box0.x) / box0.z, mad(-(relXY.y - box0.y), 1.0f / box0.w, 1.0f));

                                float4 s4c0 = tex(list_word(0u, 0x4c0u)).SampleLevel(samp_1, uvNear, 0.0f);
                                float4 s380 = tex(list_word(0u, 0x380u)).SampleLevel(samp_1, uvFar,  0.0f);
                                float4 mA   = mad(blendT, s380 - s4c0, s4c0);

                                float4 s720 = tex(list_word(0u, 0x720u)).SampleLevel(samp_1, uvNear, 0.0f);
                                float4 s340 = tex(list_word(0u, 0x340u)).SampleLevel(samp_1, uvFar,  0.0f);
                                float4 mB   = mad(blendT, s340 - s720, s720);

                                extA = mA.xyz * mA.w;
                                extB = mB.xyz * mB.w;
                            }

                            if ((volFlags & 0x28u) == 0x28u)
                            {
                                extA *= volLo.xyz;
                                extB *= volHi.xyz;
                            }

                            if ((volFlags & 0x10u) != 0u)
                            {
                                uint2 w_1792 = cbv_at(e_0_860, 1792u);
                                float4 ov0 = asfloat(load4(w_1792, 0u));
                                float4 ov1 = asfloat(load4(w_1792, 16u));
                                extA = mad(ov0.w, ov0.xyz - extA, extA);
                                extB = mad(ov0.w, ov1.xyz - extB, extB);
                            }

                            float3 extMax = max(extB, extA);
                            float  extSum = extMax.x + extMax.y + extMax.z;
                            float  rayLen = max_zero((volHi.w - relAlt) / max(0.0001f, -cascMat2.z));
                            float  volScale = asfloat(load1(cbv_at(e_1_e0, 76u)));
                            float  volShadow = 1.0f - exp2(volScale * ((-1.442695f * extSum) * rayLen));
                            cloudMix = max(cloudMix, volShadow);
                        }

                        // Penumbra sizing, 3-tap PCF pre-pass, and PCSS.
                        cloudMix = saturate(cloudMix);
                        float4 blockerScales = asfloat(load4(cbv_at(e_1_e0, 112u)));

                        float maxRadius    = (cascIdx == 1u) ? c_e1_e0_96.y    : ((cascIdx == 2u) ? c_e1_e0_96.z    : ((cascIdx == 3u) ? c_e1_e0_96.w    : c_e1_e0_96.x));
                        float blockerScale = (cascIdx == 1u) ? blockerScales.y : ((cascIdx == 2u) ? blockerScales.z : ((cascIdx == 3u) ? blockerScales.w : blockerScales.x));
                        float penBlocker   = mad(c_e1_e0_80.y, cloudMix, c_e1_e0_80.x) * blockerScale;

                        float penTex = 1.0f;
                        if ((g320_y & 8u) == 0u)
                        {
                            penTex = tex(list_word(0u, 0x760u)).Load(int3(px, py, 0)).x;
                        }
                        float penumbraCtrl = 0.0f;
                        if (penTex > 0.0f)
                        {
                            maxRadius *= mad(c_e1_e0_80.z - 1.0f, penTex, 1.0f);
                            penumbraCtrl = penTex;
                        }

                        Texture2D<float4> shadowTex = tex(list_word(0u, 0x360u));
                        Texture2D<float4> minMaxTex = tex(list_word(0u, 0x520u));

                        bool skipPcss = (cascIdx == 3u) || (maxRadius < 2.0f);
                        bool minMaxComputed = false;

                        float2 pcfUV0 = float2(mad(c_e1_336.z, rotSin + rotSin, smUV.x), mad(c_e1_336.w, 0.5f * rotCos, smUV.y));
                        float2 pcfUV1 = float2(mad(c_e1_336.z, -rotCos,         smUV.x), mad(c_e1_336.w, 0.25f * rotSin, smUV.y));
                        float2 pcfUV2 = float2(mad(c_e1_336.z, 0.5f * rotSin,   smUV.x), mad(c_e1_336.w, -0.125f * rotCos, smUV.y));

                        float smVis1 = 0.0f;
                        float3 colShadow = float3(1.0f, 1.0f, 1.0f);

                        #if TILED_SHADOW_ALPHA_CB
                        if (hasAlphaWave)
                        {
                            passMark = true;
                            float t0 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV0, smZ);
                            float t1 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV1, smZ);
                            float t2 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV2, smZ);
                            float prePassAvg = 0.333333343f * ((t0 + t1) + t2);

                            if (!nDotSunPos || !(prePassAvg < 0.0001f))
                            {
                                if (pass == 0u)
                                {
                                    Texture2D<float4> transDepthTex = tex(list_word(0u, 0x420u));
                                    eval_pcss12_alpha(
                                        shadowTex, transDepthTex, colShadowTex,
                                        smUV, smZ, pcfUV0, pcfUV1, pcfUV2,
                                        rotSin, rotCos, texelScale,
                                        maxRadius, biasMin, penBlocker,
                                        penumbraCtrl, prePassAvg, nDotSunPos,
                                        smVis1, colShadow
                                    );
                                }
                                else
                                {
                                    smVis1 = eval_pcss12(
                                        shadowTex, smUV, smZ,
                                        rotSin, rotCos, texelScale,
                                        maxRadius, biasMin, penBlocker,
                                        penumbraCtrl, prePassAvg, nDotSunPos
                                    );
                                }
                            }
                            else
                            {
                                smVis1 = 0.0f;
                            }
                        }
                        else
                        {
                            if (useMinMaxTex != 0u && !skipPcss)
                            {
                                minMaxComputed = true;
                                float2 mm = minMaxTex.SampleLevel(samp_2, smUV, 0.0f).xy;
                                float dz = (smZ - mm.x) * penBlocker;
                                float hiZ = mad(0.5f, biasZScale, mm.y);
                                if (smZ > hiZ || !(dz > 2.0f)) skipPcss = true;
                            }
                            float t0 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV0, smZ);
                            float t1 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV1, smZ);
                            float t2 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV2, smZ);
                            float prePassAvg = 0.333333343f * ((t0 + t1) + t2);

                            smVis1 = prePassAvg;
                            if (!skipPcss)
                            {
                                passMark = true;
                                if (!nDotSunPos || !(prePassAvg < 0.0001f))
                                {
                                    if (pass == 0u)
                                    {
                                        smVis1 = eval_pcss12(
                                            shadowTex, smUV, smZ,
                                            rotSin, rotCos, texelScale,
                                            maxRadius, biasMin, penBlocker,
                                            penumbraCtrl, prePassAvg, nDotSunPos
                                        );
                                    }
                                    else
                                    {
                                        smVis1 = eval_pcss8(
                                            shadowTex, smUV, smZ,
                                            rotSin, rotCos, texelScale,
                                            maxRadius, biasMin, penBlocker,
                                            penumbraCtrl, prePassAvg, nDotSunPos
                                        );
                                    }
                                }
                                else
                                {
                                    smVis1 = 0.0f;
                                }
                            }
                        }
                        #else
                        // Standard CB (be6ce5d8): 8-tap opaque PCSS + single translucent depth check in Pass 0.
                        float transDepth = 1.0f;
                        if (pass == 0u)
                        {
                            transDepth = tex(list_word(0u, 0x420u)).SampleLevel(samp_2, smUV, 0.0f).x;
                        }
                        if (useMinMaxTex != 0u && !skipPcss)
                        {
                            minMaxComputed = true;
                            float2 mm = minMaxTex.SampleLevel(samp_2, smUV, 0.0f).xy;
                            float dz = (smZ - mm.x) * penBlocker;
                            float hiZ = mad(0.5f, biasZScale, mm.y);
                            if (smZ > hiZ || !(dz > 2.0f)) skipPcss = true;
                        }
                        {
                            float t0 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV0, smZ);
                            float t1 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV1, smZ);
                            float t2 = shadowTex.SampleCmpLevelZero(samp_3, pcfUV2, smZ);
                            float prePassAvg = 0.333333343f * ((t0 + t1) + t2);

                            smVis1 = prePassAvg;
                            if (!skipPcss)
                            {
                                passMark = true;
                                if (!nDotSunPos || !(prePassAvg < 0.0001f))
                                {
                                    smVis1 = eval_pcss8(
                                        shadowTex, smUV, smZ,
                                        rotSin, rotCos, texelScale,
                                        maxRadius, biasMin, penBlocker,
                                        penumbraCtrl, prePassAvg, nDotSunPos
                                    );
                                }
                                else
                                {
                                    smVis1 = 0.0f;
                                }
                            }
                        }
                        #endif

                        // Checkerboard neighbor blue-noise sample (smVis2) when smVis1 varies across the path's wave.
                        float vA_min = WaveActiveMin(isSpecialMat ?  1e30f : smVis1);
                        float vA_max = WaveActiveMax(isSpecialMat ? -1e30f : smVis1);
                        float vB_min = WaveActiveMin(isSpecialMat ? smVis1 :  1e30f);
                        float vB_max = WaveActiveMax(isSpecialMat ? smVis1 : -1e30f);
                        bool needSample2 = isSpecialMat ? (vB_min != vB_max) : (vA_min != vA_max);

                        float smVis2 = smVis1;
                        if (needSample2)
                        {
                            float bn2 = blueNoiseTex.Load(int4((px & 63u) ^ 1u, py & 63u, 0u, 0)).x;
                            float noise2 = fract_(frameGold + bn2);
                            float angle2 = noise2 - trunc(noise2);
                            float rotSin2 = sin_turns(angle2);
                            float rotCos2 = cos_turns(angle2);

                            if (useMinMaxTex != 0u && !skipPcss && !minMaxComputed)
                            {
                                float2 mm = minMaxTex.SampleLevel(samp_2, smUV, 0.0f).xy;
                                float dz = (smZ - mm.x) * penBlocker;
                                float hiZ = mad(0.5f, biasZScale, mm.y);
                                if (smZ > hiZ || !(dz > 2.0f)) skipPcss = true;
                            }

                            float2 p2UV0 = float2(mad(c_e1_336.z, rotSin2 + rotSin2, smUV.x), mad(c_e1_336.w, 0.5f * rotCos2, smUV.y));
                            float2 p2UV1 = float2(mad(c_e1_336.z, -rotCos2,          smUV.x), mad(c_e1_336.w, 0.25f * rotSin2, smUV.y));
                            float2 p2UV2 = float2(mad(c_e1_336.z, 0.5f * rotSin2,    smUV.x), mad(c_e1_336.w, -0.125f * rotCos2, smUV.y));

                            float s0 = shadowTex.SampleCmpLevelZero(samp_3, p2UV0, smZ);
                            float s1 = shadowTex.SampleCmpLevelZero(samp_3, p2UV1, smZ);
                            float s2 = shadowTex.SampleCmpLevelZero(samp_3, p2UV2, smZ);
                            float prePassAvg2 = 0.333333343f * ((s0 + s1) + s2);

                            smVis2 = prePassAvg2;
                            if (!skipPcss)
                            {
                                passMark = true;
                                if (!nDotSunPos || !(prePassAvg2 < 0.0001f))
                                {
                                    smVis2 = eval_pcss8(
                                        shadowTex, smUV, smZ,
                                        rotSin2, rotCos2, texelScale,
                                        maxRadius, biasMin, penBlocker,
                                        penumbraCtrl, prePassAvg2, nDotSunPos
                                    );
                                }
                                else
                                {
                                    smVis2 = 0.0f;
                                }
                            }
                            else
                            {
                                passMark = false;
                            }
                        }

                        #if !TILED_SHADOW_ALPHA_CB
                        // Colored translucent shadow map (single sample in Pass 0 for standard CB).
                        if (pass == 0u && transDepth < smZ)
                        {
                            colShadow = tex(list_word(0u, 0x3e0u)).SampleLevel(samp_1, smUV, 0.0f).xyz;
                        }
                        #endif

                        // Cascade distance fade.
                        float fadeSq = 0.0f;
                        cascadeFade = 1.0f;
                        if (hasCascadeFade)
                        {
                            float minD = min(min(min(d0, d1), d2), 1.0f);
                            uint fadeMode = uint(int(e1_136.y));
                            float dSel = (fadeMode == 3u) ? minD : min(minD, d3);
                            float kFade = asfloat(0x41855556u);
                            float f0 = saturate(mad(dSel, kFade, -7.0f));
                            cascadeFade = saturate(mad(dSel, kFade, -6.0f));
                            fadeSq = f0 * f0;
                        }

                        float fadeScale = saturate(fadeSq + 1.0f);
                        cascadeVis1 = fadeScale * saturate(fadeSq + smVis1);
                        cascadeVis2 = fadeScale * saturate(fadeSq + smVis2);
                        passColor   = saturate(fadeSq + colShadow);
                    }

                    // Foliage / thin-surface sun backface fade.
                    if (hasFolFade)
                    {
                        float nd = saturate(5.0f * dot(N, sunDir));
                        float sFade = saturate(mad(-(nd * nd), mad(-2.0f, nd, 3.0f), 1.0f));
                        cascadeVis1 *= sFade;
                        cascadeVis2 *= sFade;
                    }

                    // Combine canopy and cascade shadows.
                    bool anyVis = (cascadeVis1 > 0.0001f) || (cascadeVis2 > 0.0001f);
                    float combined1 = anyVis ? (cascadeVis1 * canopyShadow) : cascadeVis1;
                    float combined2 = anyVis ? (cascadeVis2 * canopyShadow) : cascadeVis2;
                    passShadowA = combined1;
                    passShadowB = combined2;

                    if (combined1 > 0.0001f || combined2 > 0.0001f)
                    {
                        float invFade = 1.0f - cascadeFade;

                        // Half-res bilateral contact/AO shadow blend.
                        if (hasHalfResFlag)
                        {
                            uint e_0_6e0 = list_word(0u, 0x6e0u);
                            float halfBlend = c120_bit1 ? 0.0f : invFade;
                            if (!s89_nz)
                            {
                                uint e_0_6a0 = list_word(0u, 0x6a0u);
                                uint2 jOff = load2(raw_const(e_0_140, sh_0_140, 1532u));
                                float jx = float(jOff.x + px) * 0.333333343f;
                                float jy = float(jOff.y + py) * 0.333333343f;
                                float fx = fract_(jx);
                                float fy = fract_(jy);
                                if (jx < -jx) fx = -fx;
                                if (jy < -jy) fy = -fy;
                                uint patIdx = frameIdx + uint(int(mad(9.0f, fy, 3.0f * fx)));
                                uint q = mul_hi_u32(0x38e38e39u, patIdx) >> 1u;
                                uint rem = patIdx - ((q << 3u) + q);
                                float ang = 0.9f;
                                if (rem != 0u)
                                {
                                    uint nib = bfe_u32(0x18476352u, ((rem << 2u) + 0x1cu) & 0x1cu, 4u);
                                    ang = 0.1f * float(nib & 0xffu);
                                }
                                float halfAng = 0.5f * ang;
                                float rotA = mad(ang, 0.5f, -trunc(halfAng));
                                float sA = sin_turns(rotA);
                                float cA = cos_turns(rotA);

                                float pxF = float(px);
                                float pyF = float(py);
                                uint hx0 = uint(mad(-1.05f, cA, pxF)) >> 1u;
                                uint hx1 = uint(mad( 1.05f, sA, pxF)) >> 1u;
                                uint hx2 = uint(mad( 1.05f, cA, pxF)) >> 1u;
                                uint hy0 = uint(mad( 1.05f, sA, pyF)) >> 1u;
                                uint hy1 = uint(mad( 1.05f, cA, pyF)) >> 1u;
                                uint hy2 = uint(mad(-1.05f, sA, pyF)) >> 1u;

                                float hd0 = tex(e_0_6a0).Load(int3(hx0, hy0, 0)).x;
                                float hd1 = tex(e_0_6a0).Load(int3(hx1, hy1, 0)).x;
                                float hd2 = tex(e_0_6a0).Load(int3(hx2, hy2, 0)).x;
                                float hd3 = tex(e_0_6a0).Load(int3(hx0, hy2, 0)).x;

                                Texture2D<uint4> u6e0 = utex(e_0_6e0);
                                uint hs1 = u6e0.Load(int3(hx1, hy1, 0)).x;
                                uint hs0 = u6e0.Load(int3(hx0, hy0, 0)).x;
                                uint hs2 = u6e0.Load(int3(hx2, hy2, 0)).x;
                                uint hs3 = u6e0.Load(int3(hx0, hy2, 0)).x;
                                uint hsC = u6e0.Load(int3(px >> 1u, py >> 1u, 0)).x;

                                float absSLZ = abs(shadowLinZ);
                                float w0 = (abs(mad(-absSLZ, 1.0f / abs(hd0), 1.0f)) < 0.075f) ? 1.0f : 0.0f;
                                float w1 = (abs(mad(-absSLZ, 1.0f / abs(hd1), 1.0f)) < 0.075f) ? 1.0f : 0.0f;
                                float w2 = (abs(mad(-absSLZ, 1.0f / abs(hd2), 1.0f)) < 0.075f) ? 1.0f : 0.0f;
                                float w3 = (abs(mad(-absSLZ, 1.0f / abs(hd3), 1.0f)) < 0.075f) ? 1.0f : 0.0f;

                                float v0_s = 0.00392156886f * float(hs0 & 0xffu);
                                float v1_s = 0.00392156886f * float(hs1 & 0xffu);
                                float v2_s = 0.00392156886f * float(hs2 & 0xffu);
                                float v3_s = 0.00392156886f * float(hs3 & 0xffu);
                                float vC_s = 0.00392156886f * float(hsC & 0xffu);

                                float bSum = float(bfe_u32(hs0, 13u, 1u)) + float(bfe_u32(hs1, 13u, 1u))
                                           + float(bfe_u32(hs2, 13u, 1u)) + float(bfe_u32(hs3, 13u, 1u));
                                bool anyBit13 = (((hsC >> 13u) & 1u) == 1u) || (bSum > 0.0f);

                                float wSum = ((w0 + w1) + w2) + w3;
                                float sSum = mad(v3_s * v3_s, w3,
                                             mad(v2_s * v2_s, w2,
                                             mad(v0_s * v0_s, w0, (v1_s * v1_s) * w1)));
                                float fallbackV = anyBit13 ? 0.0f : (vC_s * vC_s);
                                float bilatV = (wSum == 0.0f) ? fallbackV : (sSum / wSum);
                                halfBlend = anyBit13 ? bilatV : saturate(bilatV + halfBlend);
                            }
                            else
                            {
                                uint hs = utex(e_0_6e0).Load(int3(px, py, 0)).x;
                                float vs = 0.00392156886f * float(hs & 0xffu);
                                halfBlend = saturate(mad(vs, vs, halfBlend));
                            }
                            passShadowA = halfBlend * combined1;
                            passShadowB = halfBlend * combined2;
                        }

                        // Screen-space contact shadow raymarch.
                        if (passShadowA > 0.0001f || passShadowB > 0.0001f)
                        {
                            float fadeCtrl = saturate(mad(invFade, -2.0f, 1.0f));
                            bool  fadeZero = (fadeCtrl == 0.0f);
                            bool  isBit3   = ((g320_y >> 3u) & 1u) == 1u;
                            bool  isLow1   = (g320_y & 3u) == 1u;
                            bool  useClose = (isLow1 || isBit3) && fadeZero;

                            float4 cs96 = asfloat(load4(cbv_at(e_1_120, 96u)));
                            uint   cs296 = load1(cbv_at(e_1_120, 296u));
                            bool   doubleStepBias = (cs296 != 0u);

                            float3 rayStart = mad(cs96.w, N * linZ, camPos);

                            float scalePos;
                            float occBase;
                            float scaleNeg;
                            float lenScale;
                            float4 cs240 = asfloat(load4(cbv_at(e_1_120, 240u)));

                            if (useClose)
                            {
                                scalePos = asfloat(load1(cbv_at(e_1_120, 184u)));
                                occBase  = asfloat(load1(cbv_at(e_1_120, 152u)));
                                scaleNeg = cs240.z;
                                lenScale = asfloat(load1(cbv_at(e_1_120, 180u)));
                            }
                            else
                            {
                                float s116 = asfloat(load1(cbv_at(e_1_120, 116u)));
                                float s120 = asfloat(load1(cbv_at(e_1_120, 120u)));
                                float s112 = asfloat(load1(cbv_at(e_1_120, 112u)));
                                scalePos = mad(s116, fadeCtrl, cs96.y);
                                occBase  = mad(s120, fadeCtrl, cs96.z);
                                scaleNeg = mad(cs240.y, fadeCtrl, cs240.x);
                                lenScale = mad(s112, fadeCtrl, cs96.x);
                            }

                            if (!fadeZero)
                            {
                                float4 cs256 = asfloat(load4(cbv_at(e_1_120, 256u)));
                                float  cs272 = asfloat(load1(cbv_at(e_1_120, 272u)));
                                float  dT = saturate((linZ - cs256.x) / (cs256.y - cs256.x));
                                float  dS = (dT * dT) * mad(-2.0f, dT, 3.0f);
                                occBase  = mad(cs272 - occBase,  dS, occBase);
                                lenScale = mad(cs256.w - lenScale, dS, lenScale);
                                scaleNeg = mad(dS, cs256.z - scaleNeg, scaleNeg);
                            }

                            float occFar = isBit3 ? 0.9f : asfloat(load1(cbv_at(e_1_120, 276u)));

                            // Geometric normal bias offset.
                            bool geoBiasCond1 = (((g320_y >> 6u) & 1u) == 1u) || useClose;
                            bool geoBiasCond2 = (!geoBiasCond1) && hasSubsurf && ((matFlags & 0xc20u) == 0u) && (g320_low3 != 5u);
                            if (geoBiasCond1 || geoBiasCond2)
                            {
                                float gn = dot(geoN, N);
                                float gn2 = gn * gn;
                                float biasAmt = saturate(mad(-gn2, gn2, 1.0f)) * mad(0.005f, noise, asfloat(0x3ba3d70au));
                                rayStart = mad(biasAmt, geoN, rayStart);
                            }

                            float minLinZ = useClose ? asfloat(0x3ecccccdu) : 2.5f;
                            float rayLen = max(linZ, minLinZ) * lenScale;
                            float occSqrt = sqrt(occBase);

                            uint csFlags = load1(cbv_at(e_1_120, 252u));
                            if (fadeZero)
                            {
                                float maxRay = useClose ? asfloat(0x3e4ccccdu) : 8.0f;
                                rayLen = min(maxRay, rayLen);
                            }
                            else
                            {
                                float scaleF = mad(0.65f, fadeCtrl, 1.0f);
                                if (fadeCtrl > noise) csFlags &= 0xffffffefu;
                                rayLen = mad(mad(rayLen, scaleF, -8.0f), fadeCtrl, 8.0f);
                            }

                            float3 rayEnd = rayStart - sunDir * rayLen;
                            float  nDotSunCS = dot(N, sunDir);
                            csBackfaceFlag = (nDotSunCS < -0.0f) ? 1.0f : 0.0f;

                            csFadeMul = asfloat(0x3c4ccccdu);
                            if (!useClose && (g320_low3 + 0xfffffffdu > 1u))
                            {
                                csFadeMul = asfloat(load1(cbv_at(e_1_120, 156u)));
                            }
                            csFadeLinZ = linZ;
                            csApplyFinal = true;

                            float stepBiasMul = doubleStepBias ? 2.0f : 1.0f;
                            csStepScale = useClose ? asfloat(0x3f933333u) : 1.25f;
                            float rcpSteps = 1.0f / (useClose ? 6.0f : 32.0f);

                            // Project ray start Z and ray end UVZ into clip/screen space.
                            uint2 w_p496 = cbv_at(e_1_120, 496u);
                            float4 pm0 = asfloat(load4(w_p496, 0u));
                            float4 pm1 = asfloat(load4(w_p496, 16u));
                            float4 pm2 = asfloat(load4(w_p496, 32u));
                            float4 pm3 = asfloat(load4(w_p496, 48u));

                            uint e_1_100 = list_word(1u, 0x100u);
                            float2 zRow0 = asfloat(load2(cbv_at(e_1_100, 360u)));
                            float2 zRow1 = asfloat(load2(cbv_at(e_1_100, 376u)));
                            float2 zRow2 = asfloat(load2(cbv_at(e_1_100, 392u)));
                            float2 zRow3 = asfloat(load2(cbv_at(e_1_100, 408u)));

                            float4 clipEnd = mad(pm2, rayEnd.z, mad(pm1, rayEnd.y, pm0 * rayEnd.x)) + pm3;
                            float  rcpW = 1.0f / clipEnd.w;
                            float2 endUV = float2(
                                ((clipEnd.x + clipEnd.w) * 0.5f) * rcpW,
                                ((-clipEnd.y + clipEnd.w) * 0.5f) * rcpW
                            );
                            float  endZ = clipEnd.z * rcpW;

                            float2 startZW = mad(zRow2, rayStart.z, mad(zRow1, rayStart.y, zRow0 * rayStart.x)) + zRow3;
                            float  startZ = startZW.x / startZW.y;

                            float3 stepVec = float3(
                                (endUV.x - uv.x) * rcpSteps,
                                (endUV.y - uv.y) * rcpSteps,
                                (endZ - startZ) * rcpSteps
                            );

                            bool useBit2 = ((csFlags >> 2u) & 1u) == 1u;
                            csScaleNeg = useBit2 ? scaleNeg : scalePos;
                            csScalePos = scalePos;
                            csOccNeg   = occSqrt;
                            csOccPos   = useBit2 ? occFar : occSqrt;

                            float2 pixStep = stepVec.xy * screenDims.xy;
                            float  invPixLen = rsqrt(dot(pixStep, pixStep));
                            float3 pos = mad(stepVec * stepBiasMul, invPixLen, float3(uv, startZ));

                            csLinearMode = true;
                            csThicknessMul = 1.0f;
                            if (((csFlags >> 9u) & 1u) == 1u)
                            {
                                float dzEnd = endZ - pos.z;
                                csThicknessMul = max(abs(dzEnd), pos.z - dzEnd);
                                csLinearMode = false;
                            }

                            csZBiasBase = camOrigin.w;
                            csJitter = noise;
                            csHeapSlot = load1(cbv_at(list_word(0u, 0x880u), 536u)) << 5u;
                            Texture2D<float4> csDepthTex = heap_tex(csHeapSlot);

                            bool branch2 = (csFlags & 0x20u) != 0u;
                            bool allowPosFar = (csFlags & 0x10u) == 0u;

                            float vis = 1.0f;
                            float thick = rcpSteps;

                            if (!branch2)
                            {
                                // Branch 1: 12 exponential steps (steps 0..3 allowPos=true, steps 4..11 allowPos=allowPosFar).
                                [loop]
                                for (uint stepIdx = 0u; stepIdx < 12u; ++stepIdx)
                                {
                                    // Once fully occluded, subsequent finite factors cannot restore visibility.
                                    if (vis == 0.0f) break;
                                    float3 sampleP = mad(stepVec, csJitter, pos);
                                    float rawD = csDepthTex.SampleLevel(samp_4, sampleP.xy, 0.0f).x;
                                    bool allowPos = (stepIdx < 4u) ? true : allowPosFar;
                                    vis *= eval_contact_step(
                                        rawD, sampleP.z, thick,
                                        allowPos, csLinearMode,
                                        csZBiasBase, csOccNeg, csOccPos,
                                        csScaleNeg, csScalePos, csThicknessMul
                                    );
                                    pos += stepVec;
                                    stepVec *= csStepScale;
                                    thick *= csStepScale;
                                }
                                csVis = vis;
                            }
                            else
                            {
                                // Branch 2: first 4 steps (allowPos=true), then full-res depth probe + 64-lane wave exchange.
                                [loop]
                                for (uint stepIdx = 0u; stepIdx < 4u; ++stepIdx)
                                {
                                    float3 sampleP = mad(stepVec, csJitter, pos);
                                    float rawD = csDepthTex.SampleLevel(samp_4, sampleP.xy, 0.0f).x;
                                    vis *= eval_contact_step(
                                        rawD, sampleP.z, thick,
                                        true, csLinearMode,
                                        csZBiasBase, csOccNeg, csOccPos,
                                        csScaleNeg, csScalePos, csThicknessMul
                                    );
                                    pos += stepVec;
                                    if (stepIdx < 3u)
                                    {
                                        stepVec *= csStepScale;
                                        thick *= csStepScale;
                                    }
                                }

                                // Full-res depth probe at lerp(pos.xy, endUV, jitter).
                                float2 probeUV = mad(endUV - pos.xy, csJitter, pos.xy);
                                float  probeD  = tex(e_0_540).SampleLevel(samp_4, probeUV, 0.0f).x;
                                probeHit = (probeD < 0.0f);

                                // Save state for post-barrier steps 4..11.
                                needWaveBranch2 = true;
                                csVis   = vis;
                                csPos   = pos;
                                csStep  = stepVec * csStepScale;
                                csThick = thick * csStepScale;
                            }
                        }
                    }
                }
            }
        }

        // Single top-level 64-lane wave exchange per pass (double-buffered by pass).
        if (probeHit) InterlockedOr(wave_flags[waveSlot], 1u);
        GroupMemoryBarrierWithGroupSync();
        bool waveAny = (wave_flags[waveSlot] != 0u);

        if (needWaveBranch2 && waveAny)
        {
            Texture2D<float4> csDepthTex = heap_tex(csHeapSlot);
            float  vis     = csVis;
            float3 pos     = csPos;
            float3 stepVec = csStep;
            float  thick   = csThick;

            // Branch 2 steps 4..11: only negative depths (allowPos = false) cast contact shadow.
            [loop]
            for (uint stepIdx = 0u; stepIdx < 8u; ++stepIdx)
            {
                // Once fully occluded, subsequent finite factors cannot restore visibility.
                if (vis == 0.0f) break;
                float3 sampleP = mad(stepVec, csJitter, pos);
                float rawD = csDepthTex.SampleLevel(samp_4, sampleP.xy, 0.0f).x;
                vis *= eval_contact_step(
                    rawD, sampleP.z, thick,
                    false, csLinearMode,
                    csZBiasBase, csOccNeg, csOccPos,
                    csScaleNeg, csScalePos, csThicknessMul
                );
                pos += stepVec;
                stepVec *= csStepScale;
                thick *= csStepScale;
            }
            csVis = vis;
        }

        if (active)
        {
            if (csApplyFinal)
            {
                float fadeA = mad(csVis - 1.0f, csBackfaceFlag, 1.0f);
                float distK = saturate(csFadeMul * csFadeLinZ);
                float csFactor = saturate(mad(csVis - fadeA, distK, fadeA));
                passShadowA *= csFactor;
                passShadowB *= csFactor;
            }

            if (doAmbientMix)
            {
                float amb = asfloat(load1(cbv_at(e_1_120, 88u)));
                passShadowA = mad(amb, 1.0f - passShadowA, passShadowA);
                passShadowB = mad(amb, 1.0f - passShadowB, passShadowB);
                passColor   = mad(amb, 1.0f - passColor,   passColor);
            }
        }

        if (pass == 0u)
        {
            outShadow1     = passShadowA;
            outShadow1_alt = passShadowB;
            outColor1      = passColor;
            tileMark1      = passMark;
            outShadow2     = passShadowB;

            // Checkerboard depth-coherence check on 0x4a0 at (px1, py) & (px2, py).
            if (inBounds)
            {
                Texture2D<float4> depthTex4a0 = tex(e_0_4a0);
                float d1 = depthTex4a0.Load(int3(px1, py, 0)).x;
                float d2 = depthTex4a0.Load(int3(px2, py, 0)).x;
                float z1 = proj0.x / (depthOff - d1);
                float z2 = proj0.x / (depthOff - d2);

                float wMin = WaveActiveMin(min(z2, z1));
                float wMax = WaveActiveMax(max(z2, z1));

                bool coherent;
                if (0.01f > abs(mad(-abs(wMax), 1.0f / abs(wMin), 1.0f)))
                {
                    coherent = true;
                }
                else
                {
                    // fcmp uge 0.01, diff (true when diff <= 0.01 or NaN).
                    coherent = !(abs(mad(-abs(z2), 1.0f / abs(z1), 1.0f)) > 0.01f);
                }

                if (!coherent)
                {
                    uint cbMode = load1(cbv_at(e_1_e0, 396u));
                    if (cbMode == 0u)
                    {
                        doPass2 = true;
                    }
                    else
                    {
                        uint tMask = utex(list_word(1u, 0xa0u)).Load(int3(tileX >> 4u, tileY >> 4u, 0)).x;
                        doPass2 = (bfe_u32(tMask, 6u, 1u) != 0u);
                    }
                }
            }

            if (doPass2) InterlockedOr(wave_flags[8], 1u);
            GroupMemoryBarrierWithGroupSync();
            if (wave_flags[8] == 0u) break;
        }
        else
        {
            if (doPass2)
            {
                outShadow2 = passShadowA;
            }
        }
    }

    // Write Pixel 1 and Pixel 2 outputs.
    if (inBounds)
    {
        RWTexture2D<float4> outShadowTex = rwtex(list_word(0u, 0x7e0u));
        RWTexture2D<float4> outColorTex  = rwtex(list_word(0u, 0x7c0u));

        float s1 = sqrt(outShadow1);
        outShadowTex[uint2(px1, py)] = float4(s1, s1, s1, s1);
        outColorTex[uint2(px1, py)]  = float4(outColor1.x, outColor1.y, outColor1.z, outColor1.x);

        float s2 = sqrt(outShadow2);
        outShadowTex[uint2(px2, py)] = float4(s2, s2, s2, s2);
        outColorTex[uint2(px2, py)]  = float4(outColor1.x, outColor1.y, outColor1.z, outColor1.x);
    }

    // Mark tile flag bit 14 if any active Pixel 1 triggered full PCSS.
    bool mark = inBounds && tileMark1;
    if (WaveActiveAnyTrue(mark) && WaveIsFirstLane())
    {
        uint2 wh = load2(raw_const(e_1_80, sh_1_80, 0x44u));
        uint nx = (uint(asfloat(wh.x)) + 15u) >> 4u;
        uint ny = (uint(asfloat(wh.y)) + 15u) >> 4u;
        uint idx = (nx * (tileY >> 4u) + (tileX >> 4u)) + ((ny * nx) << 1u);
        mark_tile(e_0_780, idx);
    }
}

#endif
