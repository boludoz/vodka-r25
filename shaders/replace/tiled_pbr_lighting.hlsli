// Taken from SIXTY (github.com/sixty3dmax/SIXTY, commit 5d0d9f824c4e, GPL-3.0-or-later) for Vodka 0.5.5 R25.12.
// Vodka change: main() takes z = 0 instead of ud[0].x (see there).
// Shared SM 6.6 replacement for the Fullscreen Tiled Deferred PBR Lighting family (_42ad1e50).
// Variants controlled by preprocessor defines in the per-hash .pixel.hlsl entrypoints:
//   TL_HAS_DIR_LIGHT : 0 = NoDir (48e74d16cbfa45e3), 1 = Directional sun+cloud pass
//   TL_MAT_MODE      : 0 = STANDARD (48e74d16cbfa45e3, 1cd9bc634417a981)
//                      1 = TRANSLUCENCY (a9a0b814cd938ec0)
//                      2 = TERRAIN_GLINTS (60aa3af524b8e3d4)
//
// Universal #2811 USER_ZERO layout: works identically on LARP_HOST_NVIDIA=0 (48 B UserData)
// and LARP_HOST_NVIDIA=1 (64 B UserData).

#ifndef TL_HAS_DIR_LIGHT
#define TL_HAS_DIR_LIGHT 0
#endif

#ifndef TL_MAT_MODE
#define TL_MAT_MODE 0
#endif

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);
SamplerState s3 : register(s3, space0);
SamplerState s4 : register(s4, space0);

#include "view_heap_layout.hlsli"

// Selective FP16 typedefs: native float16_t when built with
// -enable-16bit-types -DLARP_NATIVE_FP16=1, portable min16float otherwise.
#ifdef LARP_NATIVE_FP16
typedef float16_t  f16;
typedef float16_t2 f16_2;
typedef float16_t3 f16_3;
typedef float16_t4 f16_4;
#else
typedef min16float  f16;
typedef min16float2 f16_2;
typedef min16float3 f16_3;
typedef min16float4 f16_4;
#endif

static const uint  SHIFT_MAX_SLOT = 2097151u;
static const uint  RAW_MAX_OFFSET = 2147483584u;
static const float INV_PI         = 0.31830987334251404f;
static const f16   INV_PI_H       = (f16)0.31830987334251404;
static const float PI_F           = 3.1415927410125732f;
static const float TWO_PI_F       = 6.2831854820251465f;
static const float INV_255        = 0.003921568859368563f;
static const float INV_15         = 0.06666667014360428f;
static const float LOG2_E         = 1.4426950216293335f;
static const float3 LUMA_W        = float3(0.21250000596046448f, 0.715399980545044f, 0.07209999859333038f);

struct PSInput
{
    noperspective float4 svPos : SV_Position;
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    uint   rt1 : SV_Target1;
};

// -----------------------------------------------------------------------------
// Descriptor table helpers (with pre-coalesced word overloads)
// -----------------------------------------------------------------------------

uint table_word(uint tabBase, uint slotIdx)
{
    return t_tables.Load(tabBase + (slotIdx << 2u));
}

uint view_slot(uint tabBase, uint slotIdx)
{
    return min(table_word(tabBase, slotIdx), NULL_SLOT);
}

ByteAddressBuffer open_cbv_w(uint w, out uint baseOff)
{
    bool hi = (w >> 31u) != 0u;
    baseOff = hi ? (w << 4u) : 0u;
    return ResourceDescriptorHeap[min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
}

ByteAddressBuffer open_raw_w(uint w, out uint baseOff)
{
    bool hi = (w >> 31u) != 0u;
    baseOff = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    return ResourceDescriptorHeap[min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
}

ByteAddressBuffer open_cbv(uint tabBase, uint slotIdx, out uint baseOff)
{
    return open_cbv_w(table_word(tabBase, slotIdx), baseOff);
}

ByteAddressBuffer open_raw(uint tabBase, uint slotIdx, out uint baseOff)
{
    return open_raw_w(table_word(tabBase, slotIdx), baseOff);
}

uint raw_off(uint baseOff, uint byteOff)
{
    uint s = baseOff + byteOff;
    uint m = (s < byteOff) ? byteOff : s;
    return min(m, RAW_MAX_OFFSET);
}

// -----------------------------------------------------------------------------
// Small math helpers
// -----------------------------------------------------------------------------

float pow5(float x)
{
    float x2 = x * x;
    return x2 * x2 * x;
}

f16 pow5_h(f16 x)
{
    f16 x2 = x * x;
    return x2 * x2 * x;
}

float3 safe_normalize(float3 v)
{
    float lenSq = dot(v, v);
    return (lenSq > 0.0f) ? (v * rsqrt(lenSq)) : float3(0.0f, 0.0f, 0.0f);
}

float fast_acos_poly(float x)
{
    float ax = abs(x);
    float p  = ((((-0.00436013238504529f * ax + 0.019467467442154884f) * ax
                  - 0.04513026773929596f) * ax + 0.08797308802604675f) * ax
                - 0.21453292667865753f) * ax + 1.5707963705062866f;
    float s = p * sqrt(saturate(1.0f - ax));
    return (x < 0.0f) ? (PI_F - s) : s;
}

float2 unpack_f16x2(uint packed)
{
    return float2(f16tof32(packed & 0xFFFFu), f16tof32(packed >> 16u));
}

float3 unpack_f16x3(uint w0, uint w1)
{
    return float3(f16tof32(w0 & 0xFFFFu), f16tof32(w0 >> 16u), f16tof32(w1 & 0xFFFFu));
}

float smoothstep01(float t)
{
    return t * t * (3.0f - 2.0f * t);
}

// -----------------------------------------------------------------------------
// Shared PBR BRDF core (GGX + Smith-correlated + Frostbite/Burley diffuse +
// multiscat energy compensation + area-light specular normalization)
// -----------------------------------------------------------------------------

float eval_ggx_D(float NdotH, float alpha)
{
    float aN = alpha * NdotH;
    float denom = aN * aN + (1.0f - NdotH * NdotH);
    float q = (denom != 0.0f) ? (alpha / denom) : 0.0f;
    return INV_PI * (q * q);
}

float eval_smith_vis(float NdotL, float NdotV, float alpha, float visV)
{
    float a2 = alpha * alpha;
    float visL = sqrt(NdotL * NdotL * (1.0f - a2) + a2);
    return 0.5f / (visL * NdotV + visV * NdotL);
}

float eval_area_norm(float LdotH, float alpha, float areaRad)
{
    float a2 = alpha * alpha;
    float num = (LdotH + 0.0010000000474974513f) * a2;
    float den = num + 0.25f * areaRad * (3.0f * alpha + areaRad);
    return (num != 0.0f && den != 0.0f) ? (num / den) : 0.0f;
}

// Bounded [0.95, 1.85] energy compensation — 100% safe in FP16 (zero overflow/underflow)
f16_3 eval_multiscat_h(f16_3 F0, f16 alpha, f16 NdotL)
{
    f16 polyA = (((f16)0.73343003 * alpha - (f16)2.61748004) * alpha
                 + (f16)2.77203012) * alpha - (f16)0.20276;
    f16 polyL = ((((f16)4.51785994 * NdotL - (f16)13.70343018) * NdotL
                  + (f16)15.88844013) * NdotL - (f16)9.11367989) * NdotL
                + (f16)3.09506989;
    f16 E = (f16)1.0 + ((f16)-1.45940006 * alpha * polyA) * NdotL * polyL;
    return (f16)1.0 + F0 * (rcp(E) - (f16)1.0);
}

// Bounded [0, 1.5] Disney/Frostbite diffuse — 100% safe in FP16
f16 eval_disney_diffuse_base_h(f16 NdotL, f16 NdotV_f5, f16 LdotH, f16 alpha, bool useTranslucKf, out f16 fProd)
{
    f16 nl5   = pow5_h((f16)1.0 - NdotL);
    f16 fD    = (f16)2.0 * alpha * (LdotH * LdotH);
    f16 kf    = useTranslucKf ? (f16)-0.5 : ((f16)0.5 * alpha - (f16)1.0);
    f16 fl    = (f16)1.0 + kf * nl5;
    f16 fv    = (f16)1.0 + kf * NdotV_f5;
    fProd     = fl * fv;
    f16 sum5  = nl5 + NdotV_f5;
    f16 retro = (sum5 + (fD - (f16)1.0) * (nl5 * NdotV_f5)) * fD;
    return INV_PI_H * ((f16)1.0 - (f16)0.33774835 * alpha) * (fProd + retro);
}

// -----------------------------------------------------------------------------
// Terrain Glints (TL_MAT_MODE == 2): Deliot & Belcour anisotropic hex grid
// -----------------------------------------------------------------------------

#if TL_MAT_MODE == 2

struct GlintGridData
{
    bool   valid;
    uint   quadLayer;
    float  areaScale;
    float2 off0;
    float2 off1;
    float2 off2;
    float  count0;
    float  count1;
    float  count2;
    float  w0;
    float  w1;
    float  w2;
};

float quad_sum_f(float v)
{
    float s = v + QuadReadAcrossX(v);
    return s + QuadReadAcrossY(s);
}

uint quad_min_u(uint v)
{
    uint m = min(v, QuadReadAcrossX(v));
    return min(m, QuadReadAcrossY(m));
}

uint quad_max_u(uint v)
{
    uint m = max(v, QuadReadAcrossX(v));
    return max(m, QuadReadAcrossY(m));
}

uint quad_or_u(uint v)
{
    uint m = v | QuadReadAcrossX(v);
    return m | QuadReadAcrossY(m);
}

bool quad_any_b(bool cond)
{
    uint c = cond ? 1u : 0u;
    uint s = c + QuadReadAcrossX(c);
    return (s + QuadReadAcrossY(s)) != 0u;
}

float glint_atan2_approx(float y, float x)
{
    float negY = -y;
    if (x == 0.0f)
    {
        if (y > 0.0f) return -1.5707963705062866f;
        return 1.5707963705062866f;
    }
    float ratio = negY / x;
    float ar    = abs(ratio);
    bool  gt1   = (ar > 1.0f);
    float t     = gt1 ? (1.0f / ar) : ar;
    float t2    = t * t;
    float poly  = (((0.02083509974181652f * t2 - 0.08513300120830536f) * t2
                    + 0.18014100193977356f) * t2 - 0.3302994966506958f) * t2
                  + 0.9998660087585449f;
    float ang = gt1 ? (1.5707963705062866f - t * poly) : (t * poly);
    if (ratio < 0.0f) ang = -ang;
    if (x < 0.0f)
    {
        ang = (y > 0.0f) ? (ang - PI_F) : (ang + PI_F);
    }
    return ang;
}

float glint_norm_inv_cdf(float uSigned)
{
    float au = abs(uSigned);
    float d  = max(0.0f, au - 0.24783599376678467f);
    float lg = log2(1.0f - 1.7666200399398804f * d * d);
    float t  = 1.2533141374588013f * au - 0.25609099864959717f * lg;
    float sgn = (uSigned != 0.0f) ? ((uSigned < 0.0f) ? -1.0f : 1.0f) : 0.0f;
    return t * sgn;
}

GlintGridData setup_glint_grid(
    uint2  pix,
    float3 relPosG,
    float3 worldPosG,
    uint   layer,
    float  logDensity,
    float  spread,
    float  areaScale,
    float  gb125_invY,
    float  glintCellScale)
{
    GlintGridData gd;
    gd.valid     = false;
    gd.quadLayer = 1u;
    gd.areaScale = areaScale;
    gd.off0 = 0.0f; gd.off1 = 0.0f; gd.off2 = 0.0f;
    gd.count0 = 0.0f; gd.count1 = 0.0f; gd.count2 = 0.0f;
    gd.w0 = 0.0f; gd.w1 = 0.0f; gd.w2 = 0.0f;

    float3 dxW = QuadReadLaneAt(ddx_fine(worldPosG), 0);
    float3 dyW = QuadReadLaneAt(ddy_fine(worldPosG), 0);
    float3 cW  = cross(dxW, dyW);
    float  invLen = rsqrt(dot(cW, cW));
    float3 triN = abs(cW) * invLen;
    float  maxC = max(max(triN.x, triN.y), triN.z);

    bool useYZ = (maxC == triN.x);
    bool useXZ = (!useYZ && (maxC == triN.y));

    float3 dxR = QuadReadLaneAt(ddx_fine(relPosG), 0);
    float3 dyR = QuadReadLaneAt(ddy_fine(relPosG), 0);

    float uCoord = useYZ ? worldPosG.y : worldPosG.x;
    float vCoord = (useYZ || useXZ) ? worldPosG.z : worldPosG.y;
    float duDx   = useYZ ? dxR.y : dxR.x;
    float duDy   = useYZ ? dyR.y : dyR.x;
    float dvDx   = (useYZ || useXZ) ? dxR.z : dxR.y;
    float dvDy   = (useYZ || useXZ) ? dyR.z : dyR.y;

    float j00 = 0.25f * quad_sum_f(duDx);
    float j01 = 0.25f * quad_sum_f(duDy);
    float j10 = 0.25f * quad_sum_f(dvDx);
    float j11 = 0.25f * quad_sum_f(dvDy);
    float uvX = 0.25f * quad_sum_f(uCoord);
    float uvY = 0.25f * quad_sum_f(vCoord);

    float avgLogDens = 0.25f * quad_sum_f(logDensity);
    float sumSpread  = quad_sum_f(spread);
    gd.quadLayer     = quad_min_u(layer);

    float densMean = 32.0f * mad(avgLogDens - 1.0f, gb125_invY, 1.0f);
    float densStd  = (12.5f * gb125_invY) * sumSpread;

    float detJ = j00 * j11 - j01 * j10;
    if (detJ == 0.0f)
        return gd;

    gd.valid = true;
    float invDet = 1.0f / detJ;
    float i00 =  j11 * invDet;
    float i01 = -j01 * invDet;
    float i10 = -j10 * invDet;
    float i11 =  j00 * invDet;

    float m00 = i00 * i00 + i10 * i10;
    float m11 = i01 * i01 + i11 * i11;
    float m01 = i00 * i01 + i10 * i11;

    float trHalf = 0.5000005960464478f * (m00 + m11);
    float disc   = sqrt(trHalf * trHalf + (m01 * m01 - m00 * m11));
    float lMin   = trHalf - disc;
    float lMax   = trHalf + disc;

    float aniso    = min(1024.0f, sqrt(lMax) * rsqrt(lMin));
    float majorLen = max(1e-4f, glintCellScale * (0.5f * rsqrt(lMax)));

    float eigX   = m01;
    float eigY   = lMin - m11;
    float eigInv = rsqrt(eigX * eigX + eigY * eigY);
    float theta  = glint_atan2_approx(eigY * eigInv, eigX * eigInv);

    float anisoExp = float(int(log2(aniso)));
    float anisoP2  = max(1.0f, exp2(anisoExp));
    float anisoNxt = max(2.0f, exp2(anisoExp));
    float aniso2x  = anisoP2 + anisoP2;

    float invAnisoP2 = 1.0f / anisoP2;
    float v          = saturate((aniso - anisoP2) * invAnisoP2);
    float oneMinusV  = saturate(1.0f - (aniso - anisoP2) * invAnisoP2);

    float logMaj = log2(majorLen);
    int   mipI0  = int(logMaj);
    float mipF0  = float(mipI0);
    float mipF1  = float(mipI0 + 1);
    float s0     = exp2(mipF0);
    float s1     = exp2(mipF1);
    float w      = min(0.9999999403953552f, frac(logMaj));

    float angStep = 1.5707963705062866f / anisoNxt;
    float angIdx  = float(int(theta / angStep));
    float ang0    = angIdx * angStep;
    float angMid  = (angIdx + 0.5f) * angStep;
    float angBase = (theta < angMid) ? ang0 : angMid;
    float angSnap = (angBase <= 0.0f) ? (angBase + PI_F) : angBase;
    float angBin1 = angBase + 0.39269909262657166f / anisoNxt;
    float angBin2 = angBase + 0.7853981852531433f / anisoNxt;
    float u       = saturate((theta - angBase) * (1.2732394933700562f * anisoNxt));

    float3 P0, P1, P2, P3;
    float uEff;
    bool isoBase = (anisoP2 == 1.0f);
    if (isoBase)
    {
        uEff = u * v;
        if (w > oneMinusV)
        {
            float t  = saturate((w + v - 1.0f) / v);
            bool  c  = (t <= u);
            float f0 = c ? 0.0f : 1.0f;
            float f1 = c ? 1.0f : 0.0f;
            P3 = float3(f0, 1.0f, f0);
            P0 = float3(f1, 1.0f, f1);
            P1 = float3(0.0f, 0.0f, 1.0f);
            P2 = float3(f1, 1.0f, f0);
        }
        else
        {
            P3 = float3(0.0f, 0.0f, 1.0f);
            P0 = float3(0.0f, 0.0f, 0.0f);
            P1 = float3(0.0f, 1.0f, 0.0f);
            P2 = float3(1.0f, 1.0f, 0.0f);
        }
    }
    else
    {
        uEff = u;
        if (u < 0.5f && (u + u) < v)
        {
            if (w > oneMinusV)
            {
                float invV = 1.0f / v;
                float t1 = saturate((w + v - 1.0f) * invV);
                float t2 = saturate((u + u) * invV);
                bool  c  = (t1 <= t2);
                P3 = float3(0.0f, 0.0f, 1.0f);
                P0 = float3(c ? 0.5f : 0.0f, 1.0f, 0.0f);
                P1 = float3(0.0f, 1.0f, c ? 0.0f : 1.0f);
                P2 = float3(0.5f, 1.0f, 1.0f);
            }
            else
            {
                P3 = float3(0.0f, 0.0f, 1.0f);
                P0 = float3(0.0f, 0.0f, 0.0f);
                P1 = float3(0.0f, 1.0f, 0.0f);
                P2 = float3(0.5f, 1.0f, 0.0f);
            }
        }
        else if ((1.0f - 2.0f * (u - 0.5f)) > v)
        {
            if (w < oneMinusV)
            {
                float lo = 0.5f - 0.5f * oneMinusV;
                float hi = 0.5f + 0.5f * oneMinusV;
                float t1 = saturate(w / oneMinusV);
                float t2 = saturate((u - lo) / (hi - lo));
                bool  c  = (t1 <= t2);
                P3 = float3(c ? 1.0f : 0.5f, c ? 0.0f : 1.0f, c ? 1.0f : 0.0f);
                P0 = float3(c ? 1.0f : 0.0f, 0.0f, 0.0f);
                P1 = float3(0.0f, 0.0f, c ? 0.0f : 1.0f);
                P2 = float3(c ? 0.5f : 1.0f, c ? 1.0f : 0.0f, c ? 0.0f : 1.0f);
            }
            else
            {
                P3 = float3(1.0f, 0.0f, 1.0f);
                P0 = float3(0.5f, 1.0f, 0.0f);
                P1 = float3(0.0f, 0.0f, 1.0f);
                P2 = float3(0.5f, 1.0f, 1.0f);
            }
        }
        else
        {
            if (w > oneMinusV)
            {
                float invV = 1.0f / v;
                float t1 = saturate((w + v - 1.0f) * invV);
                float t2 = saturate(((2.0f * u - 1.0f) + v - 1.0f) * invV);
                bool  c  = (t1 <= t2);
                P3 = float3(1.0f, c ? 1.0f : 0.0f, 1.0f);
                P0 = float3(c ? 1.0f : 0.5f, 1.0f, 0.0f);
                P1 = float3(1.0f, c ? 0.0f : 1.0f, 1.0f);
                P2 = float3(0.5f, 1.0f, c ? 0.0f : 1.0f);
            }
            else
            {
                P3 = float3(1.0f, 0.0f, 1.0f);
                P0 = float3(1.0f, 0.0f, 0.0f);
                P1 = float3(1.0f, 1.0f, 0.0f);
                P2 = float3(0.5f, 1.0f, 0.0f);
            }
        }
    }

    float3 d0 = P0 - P3;
    float3 d1 = P1 - P3;
    float3 d2 = P2 - P3;
    float  rx = P3.x - uEff;
    float  ry = P3.y - v;
    float  rz = w - P3.z;

    float invD2x = 1.0f / d2.x;
    float kY = d2.y * invD2x;
    float kZ = d2.z * invD2x;

    float a11 = d1.y - kY * d1.x;
    float a10 = d0.y - kY * d0.x;
    float r1  = ry   - kY * rx;

    float a21 = d1.z - kZ * d1.x;
    float a20 = d0.z - kZ * d0.x;
    float r2  = rz   + kZ * rx;

    float invA11 = 1.0f / a11;
    float m21    = a21 * invA11;
    float a20p   = a20 - m21 * a10;
    float r2p    = r2  + m21 * r1;

    float b0 = r2p / a20p;
    float b1 = -(b0 * a10 + r1) * invA11;
    float b2 = -(b0 * d0.x + b1 * d1.x + rx) * invD2x;
    float b3 = 1.0f - b0 - b1 - b2;

    uint qIdx = ((pix.x & 1u) << 1u) | (pix.y & 1u);
    float3 pv = (qIdx == 3u) ? P3 : (qIdx == 2u) ? P2 : (qIdx == 1u) ? P1 : P0;
    float  bw = (qIdx == 3u) ? b3 : (qIdx == 2u) ? b2 : (qIdx == 1u) ? b1 : b0;

    uint vx = uint(pv.x + pv.x);
    uint vy = uint(pv.y);
    uint vz = uint(pv.z);

    float selAng = (vx == 3u) ? 0.0f
                 : (isoBase && vy == 0u) ? 0.0f
                 : (vx == 2u) ? angBin2
                 : (vx == 1u) ? angBin1
                 : angSnap;
    float selAniso = (vy == 1u) ? aniso2x : anisoP2;
    float selS     = (vz == 1u) ? s1 : s0;
    float selMipF  = (vz == 1u) ? mipF1 : mipF0;
    float cellArea = (selS * selS) * selAniso;

    float sinA, cosA;
    sincos(selAng, sinA, cosA);
    float ru = (cosA * uvX + sinA * uvY) / selS;
    float rv = (cosA * uvY - sinA * uvX) / (selS * selAniso);

    float hx = ru - 0.5773502588272095f * rv;
    float hy = 1.154700517654419f * rv;

    float fx = min(0.9999999403953552f, frac(hx));
    float fy = min(0.9999999403953552f, frac(hy));
    int   ix = int(floor(hx));
    int   iy = int(floor(hy));

    float rem   = (1.0f - fx) - fy;
    bool  upper = (rem <= 0.0f);
    int   dTri  = upper ? 1 : 0;
    int   dOpp  = 1 - dTri;

    float triW0 = upper ? (-rem) : rem;
    float triW1 = upper ? (1.0f - fy) : fy;
    float triW2 = upper ? (1.0f - fx) : fx;

    float angWrap = selAng - TWO_PI_F * trunc(selAng * 0.15915493667125702f);
    float p0 = min(0.9999999403953552f, frac(0.1031000018119812f * selAniso));
    float p1 = min(0.9999999403953552f, frac(0.1031000018119812f * angWrap));
    float p2 = min(0.9999999403953552f, frac(0.1031000018119812f * selMipF));
    float pd = p1 * (p1 + 33.33000183105469f) + p2 * (p0 + 33.33000183105469f) + p0 * (p2 + 33.33000183105469f);
    float pf = min(0.9999999403953552f, frac(((p1 + p2) + 2.0f * pd) * (p0 + pd)));
    uint  seed   = (uint(4294967296.0f * pf) & 16777215u) * 12616645u + 1013904223u;
    uint  seed24 = seed & 16777215u;

    uint hX0 = (uint(ix + dTri) & 16777215u) * 12616645u + 1013904223u;
    uint hY0 = (uint(iy + dTri) & 16777215u) * 12616645u + 1013904223u;
    uint hY1 = (uint(iy + dOpp) & 16777215u) * 12616645u + 1013904223u;
    uint hX2 = (uint(ix + dOpp) & 16777215u) * 12616645u + 1013904223u;

    uint y0_24 = hY0 & 16777215u;
    uint y1_24 = hY1 & 16777215u;

    uint g0a = y0_24 * seed24 + hX0;
    uint g0b = (g0a & 16777215u) * seed24 + hY0;
    uint g0c = (g0a & 16777215u) * (g0b & 16777215u) + seed;
    uint x0a = g0a ^ (g0a >> 12u);
    uint x0b = g0b ^ (g0b >> 12u);
    uint x0c = g0c ^ (g0c >> 12u);
    uint u0  = ((x0b & 16777215u) * (x0c & 16777215u) + x0a) & 16777215u;
    uint u0x = (u0 * (x0c & 16777215u) + x0b) & 16777215u;
    uint u0y = (u0 * u0x + x0c) & 16777215u;

    uint g1a = y1_24 * seed24 + hX0;
    uint g1b = (g1a & 16777215u) * seed24 + hY1;
    uint g1c = (g1a & 16777215u) * (g1b & 16777215u) + seed;
    uint x1a = g1a ^ (g1a >> 12u);
    uint x1b = g1b ^ (g1b >> 12u);
    uint x1c = g1c ^ (g1c >> 12u);
    uint u1  = ((x1b & 16777215u) * (x1c & 16777215u) + x1a) & 16777215u;
    uint u1x = (u1 * (x1c & 16777215u) + x1b) & 16777215u;
    uint u1y = (u1 * u1x + x1c) & 16777215u;

    uint g2a = y0_24 * seed24 + hX2;
    uint g2b = (g2a & 16777215u) * seed24 + hY0;
    uint g2c = (g2a & 16777215u) * (g2b & 16777215u) + seed;
    uint x2a = g2a ^ (g2a >> 12u);
    uint x2b = g2b ^ (g2b >> 12u);
    uint x2c = g2c ^ (g2c >> 12u);
    uint u2  = ((x2b & 16777215u) * (x2c & 16777215u) + x2a) & 16777215u;
    uint u2x = (u2 * (x2c & 16777215u) + x2b) & 16777215u;
    uint u2y = (u2 * u2x + x2c) & 16777215u;

    float d0N = clamp(glint_norm_inv_cdf(float(u0) * 1.1920928955078125e-07f - 1.0f) * densStd + densMean, 0.0f, 50.0f);
    float d1N = clamp(glint_norm_inv_cdf(float(u1) * 1.1920928955078125e-07f - 1.0f) * densStd + densMean, 0.0f, 50.0f);
    float d2N = clamp(glint_norm_inv_cdf(float(u2) * 1.1920928955078125e-07f - 1.0f) * densStd + densMean, 0.0f, 50.0f);

    float n0 = max(1e-4f, exp2(LOG2_E * d0N) * cellArea);
    float n1 = max(1e-4f, exp2(LOG2_E * d1N) * cellArea);
    float n2 = max(1e-4f, exp2(LOG2_E * d2N) * cellArea);

    gd.off0   = float2(float(u0x), float(u0y)) * 3.0517578125e-05f;
    gd.off1   = float2(float(u1x), float(u1y)) * 3.0517578125e-05f;
    gd.off2   = float2(float(u2x), float(u2y)) * 3.0517578125e-05f;
    gd.count0 = n0 * bw;
    gd.count1 = n1 * bw;
    gd.count2 = n2 * bw;
    gd.w0     = triW0 / n0;
    gd.w1     = triW1 / n1;
    gd.w2     = triW2 / n2;

    return gd;
}

float eval_glint_vertex(
    float2 coord,
    float  countN,
    float  pHit,
    float  qMiss,
    float  log2QMiss)
{
    float2 fl = floor(coord);
    float2 fr = min(0.9999999403953552f, frac(coord));
    uint   ix = uint(fl.x) & 16777215u;
    uint   iy = uint(fl.y) & 16777215u;

    uint h0  = ix * 12616645u + 1013904223u;
    uint h1  = iy * 12616645u + 1013904223u;
    uint s0  = (ix * 12616645u + 1640531513u) & 16777215u;
    uint h2  = s0 * 12616645u + 1013904223u;
    uint g   = (h1 & 16777215u) * (h2 & 16777215u) + h0;
    uint g0  = g ^ (g >> 12u);
    uint g24 = g & 16777215u;

    uint a0  = g24 * 15614726u + h1;
    uint a1  = g24 * (a0 & 16777215u) + asuint(-1729215738);
    uint a2  = (a0 & 16777215u) * (a1 & 16777215u) + h2;
    uint a0x = a0 ^ (a0 >> 12u);
    uint a1x = a1 ^ (a1 >> 12u);
    uint a2x = a2 ^ (a2 >> 12u);
    uint r0  = ((a0x & 16777215u) * (a2x & 16777215u) + g0) & 16777215u;
    uint r1  = (r0 * (a1x & 16777215u) + a0x) & 16777215u;
    uint r2  = (r0 * r1 + a1x) & 16777215u;
    uint r3  = (r1 * r2 + a2x) & 16777215u;
    float4 uProb = float4(r0, r1, r2, r3) * 5.960464477539063e-08f;

    uint b0  = g24 * 5876295u + h1;
    uint b1  = g24 * (b0 & 16777215u) + asuint(-1822840249);
    uint b2  = (b0 & 16777215u) * (b1 & 16777215u) + h2;
    uint b0x = b0 ^ (b0 >> 12u);
    uint b1x = b1 ^ (b1 >> 12u);
    uint b2x = b2 ^ (b2 >> 12u);
    uint q0  = ((b0x & 16777215u) * (b2x & 16777215u) + g0) & 16777215u;
    uint q1  = (q0 * (b1x & 16777215u) + b0x) & 16777215u;
    uint q2  = (q0 * q1 + b1x) & 16777215u;
    uint q3  = (q1 * q2 + b2x) & 16777215u;
    float4 zRand = float4(q0, q1, q2, q3) * 1.1920928955078125e-07f - 1.0f;

    float pMiss = exp2(log2QMiss * countN);
    float pAny  = 1.0f - pMiss;
    float softW = 0.1f * saturate(10.0f * pAny) * saturate(10.0f * pMiss);

    float4 hitW;
    if (softW > 1.0000000116860974e-07f)
    {
        hitW = saturate((-0.5f / softW) * (uProb - (pAny + softW)));
    }
    else
    {
        hitW = float4(
            (uProb.x < pAny) ? 1.0f : 0.0f,
            (uProb.y < pAny) ? 1.0f : 0.0f,
            (uProb.z < pAny) ? 1.0f : 0.0f,
            (uProb.w < pAny) ? 1.0f : 0.0f);
    }

    float meanC = pHit * (countN - 1.0f);
    float stdC  = sqrt(meanC * qMiss);
    float4 cnt  = clamp(floor(zRand * stdC + meanC), 0.0f, countN) + 1.0f;

    float v00 = cnt.x * hitW.x;
    float v10 = cnt.z * hitW.z;
    float v01 = cnt.y * hitW.y;
    float v11 = cnt.w * hitW.w;
    return lerp(lerp(v00, v10, fr.x), lerp(v01, v11, fr.x), fr.y);
}

float eval_glint_D(
    GlintGridData gd,
    bool   isGlintMat,
    float  alpha,
    float  ggxD,
    float3 H_vec,
    float  fade)
{
    if (gd.quadLayer != 1u || !quad_any_b(fade < 1.0f))
        return ggxD;

    bool  active     = gd.valid && isGlintMat;
    float aClamped   = min(0.9998999834060669f, alpha);
    float invA_loc   = 1.0f / alpha;
    float slopeScale = (invA_loc * invA_loc) * gd.areaScale;

    float cnt = quad_sum_f(active ? 1.0f : 0.0f);
    if (cnt == 0.0f)
        return ggxD;

    float invCnt     = 1.0f / cnt;
    float avgAlpha   = quad_sum_f(active ? aClamped   : 0.0f) * invCnt;
    float avgGGXD    = quad_sum_f(active ? ggxD       : 0.0f) * invCnt;
    float avgSlopeSc = quad_sum_f(active ? slopeScale : 0.0f) * invCnt;

    float invAvgA    = 1.0f / avgAlpha;
    float slopeRatio = avgGGXD / avgSlopeSc;
    float pHit       = avgAlpha * slopeRatio;
    float qMiss      = 1.0f - pHit;
    float log2QMiss  = log2(qMiss);

    float2 hAbs = abs(H_vec.xy) * invAvgA;
    float s0 = eval_glint_vertex(hAbs + gd.off0, gd.count0, pHit, qMiss, log2QMiss);
    float s1 = eval_glint_vertex(hAbs + gd.off1, gd.count1, pHit, qMiss, log2QMiss);
    float s2 = eval_glint_vertex(hAbs + gd.off2, gd.count2, pHit, qMiss, log2QMiss);
    float sum = s0 * gd.w0 + s1 * gd.w1 + s2 * gd.w2;

    uint actU = active ? 1u : 0u;
    bool actX = (QuadReadAcrossX(actU) != 0u);
    bool actY = (QuadReadAcrossY(actU) != 0u);
    bool actD = (QuadReadAcrossDiagonal(actU) != 0u);
    // Zero inactive inputs before the quad reads (never read neighbours
    // conditionally on the receiving lane's material/light membership).
    float activeSum = active ? sum : 0.0f;
    float acc = sum + QuadReadAcrossX(activeSum) + QuadReadAcrossY(activeSum)
                    + QuadReadAcrossDiagonal(activeSum);
    float nAvg = 1.0f + (actX ? 1.0f : 0.0f) + (actY ? 1.0f : 0.0f) + (actD ? 1.0f : 0.0f);

    float glintD = (4.0f * avgSlopeSc * invAvgA) * (acc / nAvg);
    return lerp(glintD, ggxD, fade);
}

float eval_glint_dist_fade(float viewMetric, float2 nearP, float2 farP)
{
    float nearLim = nearP.x + nearP.y;
    if (viewMetric < nearLim)
    {
        return saturate((viewMetric - nearLim) / (-nearP.y));
    }
    float farLim = farP.x - farP.y;
    if (viewMetric > farLim)
    {
        return saturate((viewMetric - farLim) / farP.y);
    }
    return 0.0f;
}

#endif // TL_MAT_MODE == 2

// -----------------------------------------------------------------------------
// Main Pixel Shader Entry
// -----------------------------------------------------------------------------

PSOutput main(PSInput inp)
{
    // Universal #2811 USER_ZERO
    // Vodka: on NVIDIA (LARP_HOST_NVIDIA) these programs' interface is 16 dwords with the tables at
    // dwords 8/9 (ud[2].xy) and the host's zero at dword 15 (USER_ZERO, Other(266)); dword 0 is not
    // filled, so SIXTY's ud[0].x selector is replaced by the NVIDIA layout's 0.
    const uint  z    = 0u;
    const uint4 u2   = ud[2u + z];
    const uint  tabA = (u2.x >> 5u) << 2u;
    const uint  tabB = (u2.y >> 5u) << 2u;

    const uint2  pix  = uint2(inp.svPos.xy);
    const float2 fpix = float2(pix);
    const float2 pixC = fpix + 0.5f;

    // Coalesced descriptor-table word fetches (replaces ~20 separate scalar t252 loads)
    const uint2 wB_3_4     = t_tables.Load2(tabB + (3u << 2u));   // [3]=shOff, [4]=viewBuf
    const uint4 wB_9_12    = t_tables.Load4(tabB + (9u << 2u));   // [9]=caust, [10]=grid, [11]=cloudCB, [12]=camCB
    const uint2 wA_21_22   = t_tables.Load2(tabA + (21u << 2u));  // [21]=iblExp, [22]=cloud/bn/glint
    const uint2 wA_145_146 = t_tables.Load2(tabA + (145u << 2u)); // [145]=shPages, [146]=gbNorm
    const uint3 wA_124_126 = t_tables.Load3(tabA + (124u << 2u)); // [124]=depth, [125]=objId, [126]=diffIBL
    const uint2 wA_177_178 = t_tables.Load2(tabA + (177u << 2u)); // [177]=waterCB, [178]=lightCB
#if TL_HAS_DIR_LIGHT == 1
    const uint3 wA_93_95   = t_tables.Load3(tabA + (93u << 2u));  // [93]=sssLUT, [94]=F0, [95]=sunShadow
    const uint2 wA_72_73   = t_tables.Load2(tabA + (72u << 2u));  // [72]=cloudSH, [73]=albedo
    const uint2 wA_100_101 = t_tables.Load2(tabA + (100u << 2u)); // [100]=horizon, [101]=volTint
#else
    const uint2 wA_93_94   = t_tables.Load2(tabA + (93u << 2u));  // [93]=sssLUT, [94]=F0
#endif

    // Hoist core CBVs/raw buffers used throughout the pass
    uint viewBase, cfgBase, cbB12Base, cb177Base, cb178Base, cb21Base, cb22Base, objBase, matBase;
    ByteAddressBuffer viewBuf = open_raw_w(wB_3_4.y,      viewBase);
    ByteAddressBuffer cfgBuf  = open_raw(tabA, 24u,       cfgBase);
    ByteAddressBuffer cbB12   = open_cbv_w(wB_9_12.w,     cbB12Base);
    ByteAddressBuffer cb177   = open_cbv_w(wA_177_178.x,  cb177Base);
    ByteAddressBuffer cb178   = open_cbv_w(wA_177_178.y,  cb178Base);
    ByteAddressBuffer cb21    = open_raw_w(wA_21_22.x,    cb21Base);
    ByteAddressBuffer cb22    = open_raw_w(wA_21_22.y,    cb22Base);
    ByteAddressBuffer objBuf  = open_raw(tabA, 42u,       objBase);
    ByteAddressBuffer matBuf  = open_raw(tabA, 7u,        matBase);

    // View dimensions & ray reconstruction matrix
    const float4 screenDims = asfloat(viewBuf.Load4(viewBase + 68u)); // (W, H, invW, invH)
    const float4 matM0      = asfloat(viewBuf.Load4(viewBase + 16u));
    const float4 matM1      = asfloat(viewBuf.Load4(viewBase + 32u));
    const float3 matM2      = asfloat(viewBuf.Load3(viewBase + 48u));
    const float  nearP      = matM2.y;
    const float  farP       = matM2.z;
    const float  nearFar    = farP * nearP;
    const float  depthSpan  = farP - nearP;

    float2 ndc;
    ndc.x = mad(2.0f * pixC.x, screenDims.z, -1.0f);
    ndc.y = mad(-2.0f * pixC.y, screenDims.w, 1.0f);
#if TL_MAT_MODE == 2
    const float2 camJitter = asfloat(cbB12.Load2(cbB12Base + 96u));
    ndc.x -= camJitter.x;
    ndc.y -= camJitter.y;
    const float2 jitterUV = float2(ndc.x * 0.5f + 0.5f, mad(-ndc.y, 0.5f, 0.5f));
#endif

    const float3 ray = float3(
        matM0.x * ndc.x + matM0.y * ndc.y + matM0.z,
        matM0.w * ndc.x + matM1.x * ndc.y + matM1.y,
        matM1.z * ndc.x + matM1.w * ndc.y + matM2.x);

    // G-buffer loads
    Texture2D<float4> tex146 = ResourceDescriptorHeap[min(wA_145_146.y, NULL_SLOT)];
    Texture2D<float4> tex124 = ResourceDescriptorHeap[min(wA_124_126.x, NULL_SLOT)];
    Texture2D<float4> tex125 = ResourceDescriptorHeap[min(wA_124_126.y, NULL_SLOT)];
    Texture2D<float4> tex54  = ResourceDescriptorHeap[view_slot(tabA, 54u)];
    Texture2D<uint4>  tex61  = ResourceDescriptorHeap[view_slot(tabA, 61u)];
#if TL_HAS_DIR_LIGHT == 1
    Texture2D<float4> tex94  = ResourceDescriptorHeap[min(wA_93_95.y, NULL_SLOT)];
    Texture2D<float4> tex73  = ResourceDescriptorHeap[min(wA_72_73.y, NULL_SLOT)];
#else
    Texture2D<float4> tex94  = ResourceDescriptorHeap[min(wA_93_94.y, NULL_SLOT)];
    Texture2D<float4> tex73  = ResourceDescriptorHeap[view_slot(tabA, 73u)];
#endif

    const float4 gb146    = tex146.Load(int3(pix, 0));
    const float4 gb125    = tex125.Load(int3(pix, 0));
    const uint   gb54y    = asuint(tex54.Load(int3(pix, 0)).y);
    const float4 gb94     = tex94.Load(int3(pix, 0));
    const float  rawDepth = asfloat(asuint(tex124.Load(int3(pix, 0)).x) & 0x7FFFFFFFu);
    const float4 gb73     = tex73.Load(int3(pix, 0));

    const uint2 wMaskDim     = cfgBuf.Load2(cfgBase + 900u);
    const uint  cfgFlags     = cfgBuf.Load(cfgBase + 1804u);
    const uint  wMaskVal     = tex61.Load(int3(min(wMaskDim.x - 1u, pix.x), min(wMaskDim.y - 1u, pix.y >> 4u), 0)).x;
    const bool  isUnderwater = (wMaskVal & (1u << (pix.y & 15u))) != 0u;

    // Decode octahedral normal (24-bit 12+12)
    const uint3  nb   = uint3(gb146.yzw * 255.0f);
    const uint   p24  = nb.x | (nb.y << 8u) | (nb.z << 16u);
    const float2 oct  = float2(p24 & 4095u, (p24 >> 12u) & 4095u) * 0.0004884005174972117f - 1.0f;
    const float  oz   = 1.0f - abs(oct.x) - abs(oct.y);
    const float  fold = saturate(-oz);
    const float3 N    = safe_normalize(float3(
        oct.x + ((oct.x >= 0.0f) ? -fold : fold),
        oct.y + ((oct.y >= 0.0f) ? -fold : fold),
        oz));

    const float3 albedo       = gb73.xyz;
    const uint   matByte      = uint(gb73.w * 255.0f);
    const uint   matId        = matByte & 31u;
    const uint   chanBit7     = (matByte >> 7u) & 1u;
    const uint   objId        = uint(gb125.z * 255.0f) | (uint(gb125.w * 255.0f) << 8u);
    const uint   cls3         = gb54y & 7u;
    const uint   cls2         = gb54y & 3u;
    const bool   isIndoorBit  = ((gb54y >> 3u) & 1u) != 0u;
    const bool   hasLightChan = (cfgFlags & 2097152u) != 0u;

    // Specular F0 = gb94^2 * (2 - gb94^2) (strictly [0, 1] -> cohesive FP16!)
    const f16_3 s94     = (f16_3)gb94.xyz * (f16_3)gb94.xyz;
    const f16_3 F0_base = s94 * ((f16)2.0 - s94);
    const f16   F90     = saturate((f16)16.5 * (F0_base.r + F0_base.g + F0_base.b));

    // Cache material index & flags once per pixel (reused for chanWeight, desat, rim, highlight!)
    const bool hasObj = (objId != 65535u);
    uint matIdx   = 0u;
    uint matFlags = 0u;
    if (hasObj)
    {
        matIdx   = objBuf.Load(raw_off(objBase, objId * 48u + 12u)) >> 16u;
        matFlags = matBuf.Load(min(matBase + (matIdx << 5u) + 4u, RAW_MAX_OFFSET));
    }

    float chanWeight = 0.0f;
    if (hasLightChan)
    {
        if (cls3 == 2u)
        {
            chanWeight = float(chanBit7);
        }
        else if (cls3 == 0u || cls2 == 1u)
        {
            uint mIdx = hasObj ? matIdx : (objBuf.Load(raw_off(objBase, objId * 48u + 12u)) >> 16u);
            uint m24  = matBuf.Load(min(matBase + (mIdx << 5u) + 24u, RAW_MAX_OFFSET));
            chanWeight = float(m24 & 255u) * INV_255;
        }
    }

    // Linear depth, camera-relative position, world position
    const float  depthDenom  = mad(depthSpan, rawDepth, nearP);
    const float  linDepth    = (nearFar != 0.0f && depthDenom != 0.0f) ? (nearFar / depthDenom) : 0.0f;
    const float3 relPos      = linDepth * ray;
    const float3 camWorldPos = asfloat(cbB12.Load3(cbB12Base + 192u));
    const float3 worldPos    = relPos - camWorldPos;

    // Underwater depth
    float waterDepth = 0.0f;
    if (isUnderwater)
    {
        float waterLevel = asfloat(cb177.Load(cb177Base + 2352u));
        if (waterLevel == -1.0f)
            waterLevel = asfloat(cb177.Load(cb177Base + 1868u));

        Texture2D<float4> tex164 = ResourceDescriptorHeap[view_slot(tabA, 164u)];
        Texture2D<float4> tex83  = ResourceDescriptorHeap[view_slot(tabA, 83u)];
        float w164 = tex164.Load(int3(pix, 0)).x;
        float w83  = tex83.Load(int3(pix, 0)).x;

        float surfH = -1000.0f;
        if (w164 > 0.0f || w83 > 0.0f)
        {
            if (w83 > w164)
            {
                surfH = asfloat(cfgBuf.Load(cfgBase + 880u));
            }
            else
            {
                float wd = mad(depthSpan, w164, nearP);
                float ld = (nearFar != 0.0f && wd != 0.0f) ? (nearFar / wd) : 0.0f;
                surfH = ld * ray.z - camWorldPos.z;
            }
        }
        float finalSurfH = (surfH != -1000.0f) ? surfH : waterLevel;
        waterDepth = max(1e-4f, (finalSurfH + camWorldPos.z) - relPos.z);
    }

    // Water extinction / absorption (used by local lights with bit 18)
    const uint4  wExt4  = cb177.Load4(cb177Base + 1840u);
    const float3 extDef = asfloat(wExt4.xyz);
    const uint   wFlags = wExt4.w;
    const float3 absDef = asfloat(cb177.Load3(cb177Base + 1856u));
    float3 extCol = extDef;
    float3 absCol = absDef;

    if ((wFlags & 8u) != 0u)
    {
        uint wBndBase;
        ByteAddressBuffer wBnd = open_cbv(tabA, 180u, wBndBase);
        float4 outerB = asfloat(wBnd.Load4(wBndBase + 0u));
        float4 innerB = asfloat(wBnd.Load4(wBndBase + 16u));

        float2 uvIn  = float2((worldPos.x - innerB.x) / innerB.z, 1.0f - (worldPos.y - innerB.y) / innerB.w);
        float2 uvOut = float2((worldPos.x - outerB.x) / outerB.z, 1.0f - (worldPos.y - outerB.y) / outerB.w);

        Texture2D<float4> tex116 = ResourceDescriptorHeap[view_slot(tabA, 116u)];
        Texture2D<float4> tex67  = ResourceDescriptorHeap[view_slot(tabA, 67u)];
        Texture2D<float4> tex156 = ResourceDescriptorHeap[view_slot(tabA, 156u)];
        Texture2D<float4> tex55  = ResourceDescriptorHeap[view_slot(tabA, 55u)];

        float4 eIn  = tex116.SampleLevel(s0, uvIn,  0.0f);
        float4 eOut = tex67.SampleLevel(s0,  uvOut, 0.0f);
        float4 aIn  = tex156.SampleLevel(s0, uvIn,  0.0f);
        float4 aOut = tex55.SampleLevel(s0,  uvOut, 0.0f);

        float2 halfIn = 0.5f * innerB.zw;
        float2 distIn = abs((worldPos.xy - halfIn) - innerB.xy) / halfIn;
        float  edge   = max(saturate(distIn.x), saturate(distIn.y));
        float  tBlend = smoothstep01(saturate((edge - 0.800000011920929f) * 5.000000476837158f));

        float4 eMix = lerp(eIn, eOut, tBlend);
        float4 aMix = lerp(aIn, aOut, tBlend);
        extCol = eMix.rgb * eMix.a;
        absCol = aMix.rgb * aMix.a;
    }
    if ((wFlags & 40u) == 40u)
    {
        extCol *= extDef;
        absCol *= absDef;
    }
    if ((wFlags & 16u) != 0u)
    {
        float4 ovExt = asfloat(cb177.Load4(cb177Base + 1792u));
        float3 ovAbs = asfloat(cb177.Load3(cb177Base + 1808u));
        extCol = lerp(extCol, ovExt.rgb, ovExt.w);
        absCol = lerp(absCol, ovAbs, ovExt.w);
    }
    const float3 waterExtNegLog2 = -LOG2_E * max(extCol, absCol);

    // 3D LUT SSS lookup (16x16x16 packed into 256x16 2D texture at tabA[93])
#if TL_HAS_DIR_LIGHT == 1
    Texture2D<float4> tex93 = ResourceDescriptorHeap[min(wA_93_95.x, NULL_SLOT)];
#else
    Texture2D<float4> tex93 = ResourceDescriptorHeap[min(wA_93_94.x, NULL_SLOT)];
#endif
    const float  z15   = max(0.0f, 15.0f * albedo.b);
    const float  zFl   = floor(z15);
    const float  zFr   = min(0.9999999403953552f, frac(z15));
    const float  uBase = mad(albedo.r, 0.05859375f, 0.001953125f);
    const float  vLut  = mad(albedo.g, 0.9375f, 0.03125f);
    const float3 sss0  = tex93.SampleLevel(s1, float2(mad(0.0625f, zFl, uBase), vLut), 0.0f).rgb;
    const float3 sss1  = tex93.SampleLevel(s1, float2(mad(0.0625f, zFl + 1.0f, uBase), vLut), 0.0f).rgb;
    const float3 sssColor = lerp(sss0, sss1, zFr) * INV_PI;

    // View vector, NdotV, reflection vector, roughness remap
    const float3 V_from_cam = safe_normalize(ray);
    const float  NdotV      = max(1e-4f, abs(dot(N, -V_from_cam)));
    const float3 R          = V_from_cam - (2.0f * dot(N, V_from_cam)) * N;

    const float3 roughRemap = asfloat(cfgBuf.Load3(cfgBase + 1588u));
    const float  rough      = lerp(saturate((1.0f - gb146.x) + roughRemap.x), roughRemap.y, roughRemap.z);
    const float  alpha      = max(0.0010000000474974513f, rough * rough);
    const float  visV       = sqrt(NdotV * NdotV * (1.0f - alpha * alpha) + alpha * alpha);
    const float  roughMip   = saturate((rough - 0.07999999821186066f) * 1.08695650100708f);
    const f16    NdotV_f5_h = pow5_h((f16)1.0 - (f16)NdotV);

    // Underwater F0 adjustment
    f16_3 F0 = F0_base;
    if (waterDepth > 0.0f)
    {
        f16_3 sF0 = sqrt(F0_base);
        f16_3 r   = saturate(((f16)2.33 * sF0 - (f16)0.33)
                             / ((f16)2.33 - (f16)0.33 * sF0));
        F0 = r * r;
    }

    // Per-material desaturation
    float desat = 0.0f;
    if (hasObj && ((matFlags >> 2u) & 1u) != 0u)
    {
        desat = asfloat(cb178.Load(cb178Base + 492u));
    }

    // Single depth handle shared across GLINTS, sun shadow PCF, and caustics
    Texture2D<float4> tex110 = ResourceDescriptorHeap[view_slot(tabA, 110u)];

    // -------------------------------------------------------------------------
    // Variant-specific material setup: TRANSLUCENCY (1) or TERRAIN_GLINTS (2)
    // -------------------------------------------------------------------------

#if TL_MAT_MODE == 1
    const float gb125_invY = 1.0f - gb125.y;
    const float rawTr = (matId == 27u)
        ? (float((uint(gb94.w * 255.0f) >> 4u) & 15u) * INV_15)
        : gb94.w;
    const float transluc    = saturate(rawTr * gb125_invY);
    const float tr2         = saturate(2.0f * transluc);
    const float trDiffScale = 1.0f - 0.6000000238418579f * tr2;
    const float trS         = 0.2f * transluc;
    float trWeight = 0.0f;
    if (trS > 0.0f)
    {
        float e = exp2((0.09137068688869476f * tr2 * tr2 - 0.09617967158555984f) / max(1e-4f, trS));
        trWeight = 0.25f * e * (e * e + 3.0f);
    }
    const bool  hasTransluc  = (trWeight > 0.0f);
    const float trPhaseG     = saturate((transluc - 0.5f) * 2.0f);
    const float trG          = 0.8999999761581421f * trPhaseG;
    const float hgA          = trG * trG + 1.0f;
    const float hgB          = 1.7999999523162842f * trPhaseG;
    const float hgOneMinusG2 = 1.0f - trG * trG;
    const float hgScale      = (INV_PI * trWeight) * (1.0f - 0.828380286693573f * trPhaseG);
    const float3 sssColorLocal = hasTransluc ? (sssColor * trDiffScale) : sssColor;
#endif

#if TL_MAT_MODE == 2
    const float gb125_invY = 1.0f - gb125.y;
    const bool  isGlintMat = (matId == 26u);
    uint gIdxOwn = isGlintMat ? uint(gb94.w * 255.0f) : 0u;
    uint gmU     = isGlintMat ? 1u : 0u;
    bool okX     = (QuadReadAcrossX(gmU) != 0u);
    bool okY     = (QuadReadAcrossY(gmU) != 0u);
    bool okD     = (QuadReadAcrossDiagonal(gmU) != 0u);
    uint gIdxX   = QuadReadAcrossX(gIdxOwn);
    uint gIdxY   = QuadReadAcrossY(gIdxOwn);
    uint gIdxD   = QuadReadAcrossDiagonal(gIdxOwn);
    uint gIdx    = isGlintMat ? gIdxOwn : (okX ? gIdxX : okY ? gIdxY : okD ? gIdxD : 0u);

    const float  d110_g    = tex110.SampleLevel(s1, jitterUV, 0.0f).x;
    const float  gdDen     = mad(depthSpan, d110_g, nearP);
    const float  linD_g    = (nearFar != 0.0f && gdDen != 0.0f) ? (nearFar / gdDen) : 0.0f;
    const float3 relPosG   = linD_g * ray;
    const float3 worldPosG = relPosG - camWorldPos;

    uint  gLayer     = 1u;
    float gLogDens   = 1.0f;
    float gSpread    = 0.0f;
    float gAreaScale = INV_PI;
    if (gIdx != 0u && gIdx < 16u)
    {
        uint gMatBase;
        ByteAddressBuffer gMatBuf = open_cbv(tabA, 181u, gMatBase);
        uint   gOff  = gMatBase + gIdx * 48u;
        float4 row0  = asfloat(gMatBuf.Load4(gOff + 0u));
        float4 row1  = asfloat(gMatBuf.Load4(gOff + 16u));
        uint2  row2u = gMatBuf.Load2(gOff + 32u);
        float  lumaA = dot(albedo, LUMA_W);

        float rParam = rough;
        if (row2u.y == 2u)
        {
            if (0.0f > asfloat(cfgBuf.Load(cfgBase + 1620u)))
            {
                gLayer = 0u;
                rParam = rough;
            }
            else if (0.0f <= asfloat(cfgBuf.Load(cfgBase + 1616u)))
            {
                gLayer = 1u;
                rParam = rough;
            }
            else
            {
                gLayer = 2u;
                rParam = 0.0f;
            }
        }
        gLogDens   = lerp(lerp(row0.x, row0.y, lumaA), lerp(row0.z, row0.w, lumaA), rParam);
        gSpread    = lerp(lerp(row1.x, row1.y, lumaA), lerp(row1.z, row1.w, lumaA), rParam);
        gAreaScale = INV_PI * max(1.0f, asfloat(row2u.x));
    }

    const float glintCellScale = asfloat(cb22.Load(cb22Base + 288u));
    const GlintGridData glintGrid = setup_glint_grid(
        pix, relPosG, worldPosG, gLayer, gLogDens, gSpread, gAreaScale, gb125_invY, glintCellScale);

    const float  glintViewMetric = linDepth / (asfloat(cbB12.Load(cbB12Base + 84u)) * screenDims.y);
    const float2 glintNearFadeP  = asfloat(cfgBuf.Load2(cfgBase + 1640u));
    const float2 glintFarFadeP   = asfloat(cfgBuf.Load2(cfgBase + 1648u));
    const float  glintDistFade   = eval_glint_dist_fade(glintViewMetric, glintNearFadeP, glintFarFadeP);
#endif

    // -------------------------------------------------------------------------
    // Sun Shadow & Cloud Shadow (TL_HAS_DIR_LIGHT == 1)
    // -------------------------------------------------------------------------

#if TL_HAS_DIR_LIGHT == 1
    float sunShadow = 0.0f;
    if (cb178.Load(cb178Base + 48u) != 0u)
    {
        const uint tileW   = (uint(screenDims.x) + 15u) >> 4u;
        const uint tileH   = (uint(screenDims.y) + 15u) >> 4u;
        const uint flagIdx = tileW * (pix.y >> 4u) + (pix.x >> 4u) + ((tileW * tileH) << 1u);

        Buffer<float4>    buf4  = ResourceDescriptorHeap[view_slot(tabA, 4u)];
        Texture2D<float4> tex95 = ResourceDescriptorHeap[min(wA_93_95.z, NULL_SLOT)];

        const uint  tileFlags = asuint(buf4.Load(min(flagIdx, 134217727u)).x);
        const float sh0       = tex95.Load(int3(pix, 0)).x;
        sunShadow             = sh0 * sh0;

        if (((tileFlags >> 14u) & 1u) != 0u)
        {
            static const int2 kOffsets[12] = {
                int2(-1, -1), int2( 1, -1), int2(-1,  1), int2( 1,  1),
                int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2),
                int2(-4,  0), int2( 4,  0), int2( 0, -4), int2( 0,  4)
            };
            const float tol = 0.002749999985098839f * rawDepth;
            float sumSh = sunShadow;
            float sumW  = 1.0f;
            [unroll]
            for (uint ti = 0u; ti < 12u; ++ti)
            {
                int2  tc = int2(pix) + kOffsets[ti];
                float d  = tex110.Load(int3(tc, 0)).x;
                float s  = tex95.Load(int3(tc, 0)).x;
                if (abs(d - rawDepth) < tol)
                {
                    sumSh += s * s;
                    sumW  += 1.0f;
                }
            }
            sunShadow = sumSh / sumW;
        }
    }

    // Cloud shadow
    uint cbB11Base;
    ByteAddressBuffer cbB11 = open_cbv_w(wB_9_12.z, cbB11Base);
    const float4 clR0       = asfloat(cbB11.Load4(cbB11Base + 528u));
    const float4 clR1       = asfloat(cbB11.Load4(cbB11Base + 544u));
    const float4 clR2       = asfloat(cbB11.Load4(cbB11Base + 560u));
    const float2 clDefFloor = asfloat(cb22.Load2(cb22Base + 580u));

    const float3 clUVW = float3(
        dot(clR0.xyz, relPos) + clR0.w,
        dot(clR1.xyz, relPos) + clR1.w,
        dot(clR2.xyz, relPos) + clR2.w);
    const float2 clNDC = clUVW.xy * 2.0f - 1.0f;

    float  clEdge = 1.0f;
    float3 clDat  = float3(0.0f, 0.0f, 0.0f);
    if (abs(clNDC.x) <= 1.0f && abs(clNDC.y) <= 1.0f)
    {
        Texture2D<float4> tex117 = ResourceDescriptorHeap[view_slot(tabA, 117u)];
        clDat  = tex117.SampleLevel(s0, clUVW.xy, 1.0f).xyz;
        clEdge = saturate((max(abs(clNDC.x), abs(clNDC.y)) - 0.8999999761581421f) * 10.0f);
    }
    const float clTau       = min(clDat.z, max(0.0f, mad(clDat.y, clUVW.z, -clDat.x)));
    const float clVis       = saturate(exp2(-LOG2_E * clTau) + clDefFloor.y);
    const float cloudShadow = lerp(clVis, clDefFloor.x, clEdge);
#endif

    // Indoor mask
    Texture2D<float4> tex160 = ResourceDescriptorHeap[view_slot(tabA, 160u)];
    const float indoorMask = max(isIndoorBit ? 1.0f : 0.0f, tex160.Load(int3(pix, 0)).x);

    // -------------------------------------------------------------------------
    // Water Caustics (single deduplicated bilateral upsample block!)
    // -------------------------------------------------------------------------

    float causticSun = 0.0f;
    float causticSky = 0.0f;
    const float2 cScales = asfloat(cb178.Load2(cb178Base + 472u));
    if (cScales.x > 0.0f || cScales.y > 0.0f)
    {
        Texture2D<float4> texB9 = ResourceDescriptorHeap[min(wB_9_12.x, NULL_SLOT)];
        const uint4 g9 = asuint(texB9.GatherRed(s0, (fpix + 1.0f) * screenDims.zw));

        const float4 sun4 = saturate(float4((g9 >> 6u) & 31u) * 0.032258063554763794f);
        const float4 sky4 = saturate(float4((g9 >> 11u) & 31u) * 0.032258063554763794f);

        if (any(sun4 > 0.0f) || any(sky4 > 0.0f))
        {
            const float4 dep4 = saturate(float4(g9 & 63u) * 0.01587301678955555f);
            const uint2  maxP = uint2(screenDims.xy - 1.0f);
            const uint2  p0   = min(pix & ~1u, maxP);
            const uint2  p2   = min((pix & ~1u) + 2u, maxP);

            const float dX = tex110.Load(int3(p0.x, p2.y, 0)).x;
            const float dY = tex110.Load(int3(p2.x, p2.y, 0)).x;
            const float dZ = tex110.Load(int3(p2.x, p0.y, 0)).x;
            const float dW = tex110.Load(int3(p0.x, p0.y, 0)).x;

            const float4 linD4 = nearFar / mad(depthSpan, float4(dX, dY, dZ, dW), nearP);
            const float  dTol  = 0.125f * max(1e-5f, linDepth);

            const float fx = min(0.9999999403953552f, frac(0.5f * fpix.x));
            const float fy = min(0.9999999403953552f, frac(0.5f * fpix.y));
            float4 bw = float4((1.0f - fx) * fy, fx * fy, fx * (1.0f - fy), (1.0f - fx) * (1.0f - fy));
            bw *= float4(
                abs(linD4.x - linDepth) < dTol ? 1.0f : 0.0f,
                abs(linD4.y - linDepth) < dTol ? 1.0f : 0.0f,
                abs(linD4.z - linDepth) < dTol ? 1.0f : 0.0f,
                abs(linD4.w - linDepth) < dTol ? 1.0f : 0.0f);

            const float wSum   = dot(bw, 1.0f);
            const float invW   = (wSum != 0.0f) ? (1.0f / wSum) : 0.0f;
            const float depW   = dot(dep4, bw) * invW;
            const float cDepth = saturate(depW);
            const float cInvD  = saturate(1.0f - depW);
            const float cSun   = saturate(dot(sun4, bw) * invW);
            const float cSky   = saturate(dot(sky4, bw) * invW);

            const float2 cPar = asfloat(cb178.Load2(cb178Base + 484u));
            const float  d02  = cDepth + 0.20000000298023224f;
            const float  fade = lerp(cInvD, 0.03999999910593033f / (d02 * d02) - 0.028599999845027924f, cPar.y);
            float sunC = cScales.x * cSun * fade;
            float skyC = cScales.y * cSky * cInvD;

            if (sunC > 0.0f || skyC > 0.0f)
            {
                const float  zScaled = exp2(-cPar.x * cDepth - 0.5f) * worldPos.z;
                const uint   frame63 = cfgBuf.Load(cfgBase + 1536u) & 63u;
                const float  animT   = asfloat(cfgBuf.Load(cfgBase + 1544u));
                const float  cMult   = asfloat(cb177.Load(cb177Base + 1884u));
                const float3 cFreq   = asfloat(cb177.Load3(cb177Base + 1892u));
                const float  cDistM  = asfloat(cb177.Load(cb177Base + 2764u));

                const float3 nW   = saturate((abs(N) - 0.5f) * 2.0f);
                const float  fOff = 5.588237762451172f * float(frame63);
                const float  ign0 = min(0.9999999403953552f, frac(0.0671105608344078f * (fpix.x + fOff)
                                                                  + 0.005837149918079376f * (fpix.y + fOff)));
                const float  ign  = min(0.9999999403953552f, frac(52.98291778564453f * ign0));
                const float  rSel = (nW.x + nW.y + nW.z) * ign;

                float2 projUV;
                if (rSel < nW.x)
                    projUV = float2(worldPos.y, zScaled);
                else if (rSel < (nW.x + nW.y))
                    projUV = float2(worldPos.x, zScaled);
                else
                    projUV = worldPos.xy;

                const float tScroll = 0.023873241618275642f * animT;
                Texture2D<float4> tex84  = ResourceDescriptorHeap[view_slot(tabA, 84u)];
                Texture2D<float4> tex155 = ResourceDescriptorHeap[view_slot(tabA, 155u)];

                const float2 flow = tex84.SampleLevel(s2, float2(
                    0.07500000298023224f * (cFreq.x * projUV.x),
                    0.07500000298023224f * mad(cFreq.x, projUV.y, tScroll)), 0.0f).yz;

                const float mipC = max(0.0f, log2(mad(cDistM * cDepth, cFreq.z, 1.0f)));
                const float sA   = tex155.SampleLevel(s2, float2(
                    mad(cFreq.x, projUV.x, 0.5f) - tScroll - flow.x,
                    mad(cFreq.x, projUV.y, 0.5f) - flow.y), mipC).z;
                const float sB   = tex155.SampleLevel(s2, float2(
                    mad(cFreq.x, projUV.x, tScroll) + flow.x,
                    mad(cFreq.x, projUV.y, flow.y)), mipC).z;

                const float pat = cMult * 0.5f * (sA + sB);
                sunC *= pat;
                skyC *= pat;
            }
            causticSun = sunC;
            causticSky = skyC;
        }
    }

    // -------------------------------------------------------------------------
    // Directional Light & Sun Caustics (single shared sun-parameter fetch!)
    // -------------------------------------------------------------------------

    float3 diffAccum = float3(0.0f, 0.0f, 0.0f);
    float3 specAccum = float3(0.0f, 0.0f, 0.0f);
    float3 sssAccum  = float3(0.0f, 0.0f, 0.0f);

#if TL_HAS_DIR_LIGHT == 1
    Texture2D<float4> tex100 = ResourceDescriptorHeap[min(wA_100_101.x, NULL_SLOT)];
#if TL_MAT_MODE == 2
    if (quad_any_b(sunShadow > 0.0f || causticSun > 0.0f))
#else
    if (sunShadow > 0.0f || causticSun > 0.0f)
#endif
    {
        uint cbB0Base, cb29Base;
        ByteAddressBuffer cbB0   = open_raw(tabB, 0u,  cbB0Base);
        ByteAddressBuffer cb29   = open_raw(tabA, 29u, cb29Base);
        Texture1D<float4> tex153 = ResourceDescriptorHeap[view_slot(tabA, 153u)];

        const float3 dirLightDir  = asfloat(cbB0.Load3(cbB0Base + 272u));
        const float3 dirColor     = asfloat(cbB0.Load3(cbB0Base + 300u));
        const float  dirInten     = asfloat(cb29.Load(cb29Base + 84u));
        const float  transU       = sqrt(sqrt(max(0.0f, 0.0001250000059371814f * worldPos.z)));
        const float3 sunBaseColor = (dirInten * dirColor) * tex153.SampleLevel(s0, transU, 0.0f).rgb;

#if TL_MAT_MODE == 2
        if (quad_any_b(sunShadow > 0.0f))
#else
        if (sunShadow > 0.0f)
#endif
        {
            const float3 dirShTint = asfloat(cbB0.Load3(cbB0Base + 328u));
            const float  clSHScale = asfloat(cb21.Load(cb21Base + 8u));
            const float2 sunAng    = asfloat(cb22.Load2(cb22Base + 280u));
            const float4 sunClPar  = asfloat(cb22.Load4(cb22Base + 264u));
            const float3 shMapPar  = asfloat(cb22.Load3(cb22Base + 1996u));
            const float3 shDir     = asfloat(cb22.Load3(cb22Base + 236u));

            Texture2D<float4>      tex101 = ResourceDescriptorHeap[min(wA_100_101.y, NULL_SLOT)];
            Texture2DArray<float4> tex72  = ResourceDescriptorHeap[min(wA_72_73.x, NULL_SLOT)];

            const float3 volTint = tex101.SampleLevel(s1, pixC * screenDims.zw, 0.0f).rgb;

            const float2 shUV = relPos.xy * shMapPar.z + shMapPar.xy;
            const float4 sh0  = tex72.SampleLevel(s0, float3(shUV, 0.0f), 0.0f);
            const float4 sh1  = tex72.SampleLevel(s0, float3(shUV, 1.0f), 0.0f);
            const float4 sh2  = tex72.SampleLevel(s0, float3(shUV, 2.0f), 0.0f);
            const float4 sh3  = tex72.SampleLevel(s0, float3(shUV, 3.0f), 0.0f);
            const float4 sh4  = tex72.SampleLevel(s0, float3(shUV, 4.0f), 0.0f);
            const float4 sh5  = tex72.SampleLevel(s0, float3(shUV, 5.0f), 0.0f);
            const float4 sh6  = tex72.SampleLevel(s0, float3(shUV, 6.0f), 0.0f);

            const float cY    = 1.0233277082443237f * shDir.y;
            const float cZ    = 1.0233277082443237f * shDir.z;
            const float cX    = 1.0233277082443237f * shDir.x;
            const float cYZ   = 0.8580852150917053f * shDir.y * shDir.z;
            const float cXZ   = 0.8580852150917053f * shDir.x * shDir.z;
            const float cXY   = 0.8580852150917053f * shDir.x * shDir.y;
            const float cZ2   = mad(0.7431249022483826f, shDir.z * shDir.z, -0.2477082908153534f);
            const float cX2Y2 = 0.42904260754585266f * (shDir.x * shDir.x - shDir.y * shDir.y);

            float3 shRGB = 0.886227548122406f * sh0.rgb
                         + cZ * sh2.rgb
                         + cY * sh1.rgb
                         + cX * float3(sh0.w, sh1.w, sh2.w)
                         + cYZ * sh4.rgb
                         + cXZ * sh3.rgb
                         + cXY * sh5.rgb
                         + cZ2 * sh6.rgb
                         + cX2Y2 * float3(sh3.w, sh4.w, sh5.w);
            shRGB = max(0.0f, shRGB * clSHScale) * (sunClPar.z / max(0.0010000000474974513f, cloudShadow));

            const float3 sunMixed   = lerp(sunBaseColor, shRGB, sunClPar.w * (1.0f - cloudShadow));
            const float3 sunColDiff = sunMixed * sunShadow * volTint * mad(dirShTint - 1.0f, indoorMask, 1.0f);
            const float3 sunColSpec = lerp(sunColDiff, dot(sunColDiff, LUMA_W), desat);

            const float3 L_sun     = -dirLightDir;
            const float  NdotL_raw = dot(N, L_sun);
            const float  hU        = (NdotL_raw < 0.0f ? -sqrt(abs(NdotL_raw)) : sqrt(abs(NdotL_raw))) * 0.5f + 0.5f;
            const float2 sunHor    = tex100.SampleLevel(s0, float2(hU, 1.0f), 0.0f).xy;

            const float RdotL = saturate(dot(R, L_sun));
            float3 L_spec = R;
            if (RdotL < sunAng.y)
            {
                float3 perp = R - RdotL * L_sun;
                L_spec = safe_normalize(L_sun + sunAng.x * (perp * rsqrt(dot(perp, perp))));
            }

            const float3 H_spec = safe_normalize(L_spec - V_from_cam);
            const float3 H_diff = safe_normalize(L_sun  - V_from_cam);

            const float NdotL_diff = saturate(NdotL_raw);
            const float NdotL_spec = saturate(dot(N, L_spec));
            const float LdotH_diff = saturate(dot(L_sun,  H_diff));
            const float LdotH_spec = saturate(dot(L_spec, H_spec));
            const float NdotH_spec = saturate(dot(N,      H_spec));

            float sunAlpha = alpha;
            float sunVisV  = visV;
            const float sunRBoost = lerp(sunClPar.y, sunClPar.x, cloudShadow);
            if (sunRBoost > 0.0f)
            {
                float rS = lerp(rough, 1.0f, sunRBoost);
                sunAlpha = max(0.0010000000474974513f, rS * rS);
                sunVisV  = sqrt(NdotV * NdotV * (1.0f - sunAlpha * sunAlpha) + sunAlpha * sunAlpha);
            }

            const f16 sunAlpha_h = (f16)sunAlpha;
            f16 fProd_h;
#if TL_MAT_MODE == 1
            f16   diffBRDF_h = eval_disney_diffuse_base_h((f16)NdotL_diff, NdotV_f5_h, (f16)LdotH_diff, sunAlpha_h, hasTransluc, fProd_h);
            float transTerm  = 0.0f;
            if (hasTransluc)
            {
                diffBRDF_h *= (f16)trDiffScale;
                float cosT    = dot(-V_from_cam, L_sun);
                float hgArg   = max(1e-6f, mad(hgB, cosT, hgA));
                float invHgD  = rsqrt(hgArg) * rcp(hgArg);
                transTerm = (hgScale * (float)fProd_h) * (hgOneMinusG2 * invHgD + 2.0f);
            }
#else
            f16 diffBRDF_h = eval_disney_diffuse_base_h((f16)NdotL_diff, NdotV_f5_h, (f16)LdotH_diff, sunAlpha_h, false, fProd_h);
#endif

            float D_spec = eval_ggx_D(NdotH_spec, sunAlpha);
#if TL_MAT_MODE == 2
            const float dirGlintFade = max(asfloat(cfgBuf.Load(cfgBase + 1624u)), glintDistFade);
            D_spec = eval_glint_D(glintGrid, isGlintMat && sunShadow > 0.0f, sunAlpha, D_spec, H_spec,
                                  sunShadow > 0.0f ? dirGlintFade : 1.0f);
#endif
            const float Vis_spec   = eval_smith_vis(NdotL_spec, NdotV, sunAlpha, sunVisV);
            const float areaN_spec = eval_area_norm(LdotH_spec, sunAlpha, sunAng.x);
            const f16_3 F_spec     = lerp(F0, F90, pow5_h((f16)1.0 - (f16)LdotH_spec));
            const f16_3 ms_spec    = eval_multiscat_h(F0, sunAlpha_h, (f16)NdotL_spec);
            const f16_3 specTint   = F_spec * ms_spec;
            const f16_3 diffTerm_h = ((f16)1.0 - F_spec) * (diffBRDF_h * (f16)sunHor.x);

#if TL_MAT_MODE == 2
            if (sunShadow > 0.0f) {
#endif
            specAccum = sunColSpec * ((D_spec * NdotL_spec * Vis_spec * areaN_spec) * (float3)specTint);
#if TL_MAT_MODE == 1
            diffAccum = sunColDiff * ((float3)diffTerm_h + transTerm * sunHor.y);
#else
            diffAccum = sunColDiff * (float3)diffTerm_h;
#endif
#if TL_MAT_MODE == 2
            }
#endif
        }

        if (causticSun > 0.0f)
        {
            const float3 sunRefl = float3(-dirLightDir.x, -dirLightDir.y, dirLightDir.z);
            const float  fresC   = 0.019999999552965164f + 0.9800000190734863f * pow5(1.0f - abs(dirLightDir.z));
            diffAccum += sunBaseColor * ((INV_PI * causticSun) * saturate(dot(N, sunRefl)) * fresC);
        }
    }
#else
    Texture2D<float4> tex100 = ResourceDescriptorHeap[view_slot(tabA, 100u)];
    if (causticSun > 0.0f)
    {
        uint cbB0Base, cb29Base;
        ByteAddressBuffer cbB0   = open_raw(tabB, 0u,  cbB0Base);
        ByteAddressBuffer cb29   = open_raw(tabA, 29u, cb29Base);
        Texture1D<float4> tex153 = ResourceDescriptorHeap[view_slot(tabA, 153u)];

        const float3 dirLightDir  = asfloat(cbB0.Load3(cbB0Base + 272u));
        const float3 dirColor     = asfloat(cbB0.Load3(cbB0Base + 300u));
        const float  dirInten     = asfloat(cb29.Load(cb29Base + 84u));
        const float  transU       = sqrt(sqrt(max(0.0f, 0.0001250000059371814f * worldPos.z)));
        const float3 sunBaseColor = (dirInten * dirColor) * tex153.SampleLevel(s0, transU, 0.0f).rgb;
        const float3 sunRefl      = float3(-dirLightDir.x, -dirLightDir.y, dirLightDir.z);
        const float  fresC        = 0.019999999552965164f + 0.9800000190734863f * pow5(1.0f - abs(dirLightDir.z));
        diffAccum += sunBaseColor * ((INV_PI * causticSun) * saturate(dot(N, sunRefl)) * fresC);
    }
#endif

    // -------------------------------------------------------------------------
    // Tiled Local Light Loop (all loop-invariant descriptors & CBVs hoisted,
    // early culling skips geometry/axes/roughness/cookie/IBL on shadowed lights)
    // -------------------------------------------------------------------------

    const uint2 tile = uint2(0.125f * pixC);
    Texture3D<uint4> texB10 = ResourceDescriptorHeap[min(wB_9_12.y, NULL_SLOT)];
    const uint tileHdr = texB10.Load(int4(tile, 0, 0)).x;

#if TL_MAT_MODE == 2
    if (quad_any_b(tileHdr != 0xFFFFFFFFu))
#else
    if (!WaveActiveAllTrue(tileHdr == 0xFFFFFFFFu))
#endif
    {
    // Keep glint helpers in the same loop even across a tile edge. Empty
    // headers do not extend the slice range and have no local light bits.
#if TL_MAT_MODE != 2
    if (tileHdr != 0xFFFFFFFFu)
#endif
    {
#if TL_MAT_MODE == 2
        const uint sMin = quad_min_u(tileHdr & 0xFFFFu);
        const uint sMax = quad_max_u(tileHdr == 0xFFFFFFFFu ? 0u : (tileHdr >> 16u));
#else
        const uint sMin = WaveActiveMin(tileHdr & 0xFFFFu);
        const uint sMax = WaveActiveMax(tileHdr >> 16u);
#endif

        if (sMin <= sMax)
        {
            uint lightsBase, shOffBase, spotClipBase, lColBase;
            ByteAddressBuffer lightsBuf   = open_raw(tabA, 27u, lightsBase);
            ByteAddressBuffer shOffBuf    = open_raw_w(wB_3_4.x, shOffBase);
            ByteAddressBuffer spotClipBuf = open_raw(tabA, 10u, spotClipBase);
            ByteAddressBuffer lColBuf     = open_raw(tabA, 30u, lColBase);

            Texture2D<uint4> tex121 = ResourceDescriptorHeap[view_slot(tabA, 121u)];
            Texture2D<uint4> tex145 = ResourceDescriptorHeap[min(wA_145_146.x, NULL_SLOT)];

            const uint   shadowFlags     = cb178.Load(cb178Base + 136u);
            const uint   shadowAtlasCols = cb178.Load(cb178Base + 80u);
            const bool   shadowIs4Bit    = (shadowFlags & 1u) != 0u;
            const float2 spotMipPar      = unpack_f16x2(cfgBuf.Load(cfgBase + 2044u));
            const bool   isCls1          = (cls2 == 1u);

#if TL_MAT_MODE == 2
            uint gExtraBase;
            ByteAddressBuffer gExtraBuf = open_raw(tabA, 0u, gExtraBase);
            const float glintThresh0 = asfloat(cfgBuf.Load(cfgBase + 1628u));
            const float glintThresh1 = asfloat(cfgBuf.Load(cfgBase + 1632u));
            const float glintSpan    = max(1e-4f, asfloat(cfgBuf.Load(cfgBase + 1636u)));
#endif

            for (uint slice = sMin; slice <= sMax; ++slice)
            {
                const uint tileMask = texB10.Load(int4(tile, slice + 1u, 0)).x;
#if TL_MAT_MODE == 2
                const uint myMask = tileHdr != 0xFFFFFFFFu ? tileMask : 0u;
#else
                const uint myMask = tileMask;
#endif
#if TL_MAT_MODE == 2
                uint waveMask = quad_or_u(myMask);  // quad-uniform, including helper lanes
#else
                uint waveMask = WaveActiveBitOr(myMask);
#endif

                while (waveMask != 0u)
                {
                    const uint bit = firstbitlow(waveMask);
                    waveMask ^= (1u << bit);
                    const bool hasLightBit = (myMask & (1u << bit)) != 0u;
#if TL_MAT_MODE != 2
                    if (!hasLightBit)
                        continue;
#endif

                    const uint lightIdx = (slice << 5u) | bit;
                    const uint lOff     = lightIdx << 9u;

                    // Minimal header load first: position + flags for fast channel/indoor/clip/shadow rejection
                    const uint4  w0_12    = lightsBuf.Load4(raw_off(lightsBase, lOff + 0u));
                    const uint4  w16_28   = lightsBuf.Load4(raw_off(lightsBase, lOff + 16u));
                    const float3 lightPos = asfloat(w0_12.xyz);
                    const uint   w12      = w0_12.w;
                    const uint   w16      = w16_28.x;
                    const uint   w24      = w16_28.z;
                    const uint   w28      = w16_28.w;
                    const float3 toLight  = lightPos - relPos;

                    // Channel / indoor / clip-plane mask
                    const bool bit17 = (w24 & (1u << 17u)) != 0u;
                    const bool bit26 = (w24 & (1u << 26u)) != 0u;
                    float lmask = 0.0f;
                    if (hasLightBit && !(bit17 && !isCls1) && !(bit26 && (bit17 || isCls1)))
                    {
                        lmask = 1.0f;
                        if (hasLightChan)
                        {
                            if ((w24 & (1u << 22u)) != 0u) lmask = chanWeight;
                            if ((w24 & (1u << 23u)) != 0u) lmask = 1.0f - chanWeight;
                        }
                        if ((w24 & (1u << 20u)) != 0u) lmask *= indoorMask;
                        if ((w24 & (1u << 21u)) != 0u) lmask *= (1.0f - indoorMask);
                        if ((w24 & (1u << 24u)) != 0u)
                        {
                            const uint nClips = lightsBuf.Load(raw_off(lightsBase, lOff + 60u)) >> 24u;
                            float clipVis = 1.0f;
                            for (uint ci = 0u; ci < min(nClips, 128u); ++ci)
                            {
                                float4 cp = asfloat(lightsBuf.Load4(raw_off(lightsBase, lOff + 160u + (ci << 5u))));
                                float s = saturate(dot(-toLight, cp.xyz) + cp.w);
                                clipVis *= s * s;
                            }
                            if ((w24 & (1u << 27u)) != 0u)
                                clipVis = 1.0f - clipVis;
                            lmask *= clipVis;
                        }
                    }

                    // Helpers with zero light stay in a mixed glint quad until its last read.
#if TL_MAT_MODE == 2
                    if (!quad_any_b(lmask != 0.0f))
                        continue;
#else
                    if (WaveActiveAllTrue(lmask == 0.0f))
                        continue;
                    if (lmask == 0.0f)
                        continue;
#endif

                    // Shadow tile lookup (native integer div, replaces ~130 insts of software div)
                    uint4 w80_92  = 0u;
                    uint2 w96_100 = 0u;
                    if (lmask != 0.0f)
                    {
                        w80_92  = lightsBuf.Load4(raw_off(lightsBase, lOff + 80u));
                        w96_100 = lightsBuf.Load2(raw_off(lightsBase, lOff + 96u));

                        const uint shadowIdx = w80_92.y & 511u;
                        float shVal = 1.0f;
                        if (shadowIdx != 511u)
                        {
                            const int2 tileOff = asint(shOffBuf.Load2(shOffBase + (shadowIdx << 3u)));
                            const int2 sc = (int2(pix) + tileOff) / 8;
                            const uint tv = tex121.Load(int3(sc, 0)).x;
                            if (tv <= 255u)
                            {
                                shVal = float(tv) * (shadowIs4Bit ? INV_15 : INV_255);
                            }
                            else
                            {
                                const uint pg  = tv - 256u;
                                const uint row = pg / shadowAtlasCols;
                                const uint col = pg - row * shadowAtlasCols;
                                const uint ay  = (row << 3u) | (pix.y & 7u);
                                const uint ax  = shadowIs4Bit
                                    ? ((col << 2u) + ((pix.x >> 1u) & 3u))
                                    : ((col << 3u) + (pix.x & 7u));
                                const uint pv  = tex145.Load(int3(ax, ay, 0)).x;
                                shVal = shadowIs4Bit
                                    ? (float(((pix.x & 1u) != 0u) ? ((pv >> 4u) & 15u) : (pv & 15u)) * INV_15)
                                    : (float(pv) * INV_255);
                            }
                        }
                        const float shStr = float(w96_100.x >> 24u) * INV_255;
                        lmask *= mad(shVal - 1.0f, shStr, 1.0f);
                    }

                    // Helpers with zero light stay in a mixed glint quad until its last read.
#if TL_MAT_MODE == 2
                    if (!quad_any_b(lmask != 0.0f))
                        continue;
#else
                    if (WaveActiveAllTrue(lmask == 0.0f))
                        continue;
                    if (lmask == 0.0f)
                        continue;
#endif

                    // Per-light roughness override (for GLINTS keep wave-uniform before lmask branch)
                    float lRough    = rough;
                    float lAlpha    = alpha;
                    float lVisV     = visV;
                    float lRoughMip = roughMip;
#if TL_MAT_MODE == 2
                    const uint4 w64_76 = lightsBuf.Load4(raw_off(lightsBase, lOff + 64u));
                    const uint  w64    = w64_76.x;
                    const uint  w68    = w64_76.y;
                    const uint  w72    = w64_76.z;
                    const uint  w76    = w64_76.w;
                    {
                        const float lRoughMin = float(w76 >> 24u) * INV_255;
                        if (lRoughMin > 0.0f)
                        {
                            lRough    = lerp(rough, 1.0f, lRoughMin);
                            lAlpha    = max(0.0010000000474974513f, lRough * lRough);
                            lVisV     = sqrt(NdotV * NdotV * (1.0f - lAlpha * lAlpha) + lAlpha * lAlpha);
                            lRoughMip = saturate((lRough - 0.07999999821186066f) * 1.08695650100708f);
                        }
                    }
#endif

                    float  diffAtt    = 0.0f;
                    float  specAtt    = 0.0f;
                    float  brdfGuard  = 0.0f;
                    float  sssTerm    = 0.0f;
                    float  areaRad    = 0.0f;
                    float3 diffCol    = float3(0.0f, 0.0f, 0.0f);
                    float3 specCol    = float3(0.0f, 0.0f, 0.0f);
                    float  NdotL_diff = 0.0f;
                    float  LdotH_diff = 0.0f;
                    float  NdotL_spec = 0.0f;
                    float  LdotH_spec = 0.0f;
                    float  NdotH_spec = 0.0f;
#if TL_MAT_MODE == 1
                    float  trAttScaled = 0.0f;
                    float  trCosTheta  = 0.0f;
#endif
#if TL_MAT_MODE == 2
                    float3 H_spec_g   = float3(0.0f, 0.0f, 0.0f);
                    float  glintFadeL = 1.0f;
#endif

                    if (lmask != 0.0f)
                    {
#if TL_MAT_MODE != 2
                        const uint4 w64_76 = lightsBuf.Load4(raw_off(lightsBase, lOff + 64u));
                        const uint  w64    = w64_76.x;
                        const uint  w68    = w64_76.y;
                        const uint  w72    = w64_76.z;
                        const uint  w76    = w64_76.w;
                        const float lRoughMin = float(w76 >> 24u) * INV_255;
                        if (lRoughMin > 0.0f)
                        {
                            lRough    = lerp(rough, 1.0f, lRoughMin);
                            lAlpha    = max(0.0010000000474974513f, lRough * lRough);
                            lVisV     = sqrt(NdotV * NdotV * (1.0f - lAlpha * lAlpha) + lAlpha * lAlpha);
                            lRoughMip = saturate((lRough - 0.07999999821186066f) * 1.08695650100708f);
                        }
#endif
                        const uint4 w32_44   = lightsBuf.Load4(raw_off(lightsBase, lOff + 32u));
                        const uint4 w48_60   = lightsBuf.Load4(raw_off(lightsBase, lOff + 48u));
                        const uint3 w112_120 = lightsBuf.Load3(raw_off(lightsBase, lOff + 112u));

                        const uint   w40           = w32_44.z;
                        const uint   w44           = w32_44.w;
                        const uint   lightType     = w24 >> 30u;
                        const uint   cookieSlot    = w48_60.x & 16777215u;
                        const bool   hasCookie     = (cookieSlot != 0u);
                        const uint   iblSlot       = w76 & 16777215u;
                        const bool   hasIBL        = (iblSlot != 0u);
                        const float  distFadeBias  = asfloat(w48_60.z);
                        const float  distFadeSlope = f16tof32(w48_60.w & 0xFFFFu);
                        const float  invRangeSq    = f16tof32(w12 & 0xFFFFu);
                        const float  diffBaseScale = asfloat(w80_92.z);
                        const float2 cookieScaleYX = unpack_f16x2(w80_92.x);
                        const float2 cookieUVScale = unpack_f16x2(w112_120.x);
                        const float2 iblUVScale    = unpack_f16x2(w112_120.y);
                        const float2 iblUVBias     = unpack_f16x2(w112_120.z);
                        const float  iblMipCount   = float((w16 >> 18u) & 15u);

                        const float  distSq   = dot(toLight, toLight);
                        const float  invDist  = rsqrt(distSq);
                        const float  dist     = sqrt(distSq);
                        const float3 L_center = toLight * invDist;

                        const float3 axZ = safe_normalize(unpack_f16x3(w16_28.y, w24));
                        const float3 axY = safe_normalize(unpack_f16x3(w32_44.x, w32_44.y));
                        const float3 axX = cross(axZ, axY);

                        const float2 radLen  = unpack_f16x2(w44);
                        const float  radius  = radLen.x;
                        const float  halfLen = radLen.y;
                        const float  radSq   = radius * radius;
                        const float  zDotToL = dot(axZ, toLight);
                        const float  NdotLc  = dot(N, L_center);

                        float specMipRough = lRoughMip;
                        if (lightType == 1u)
                        {
                            float sqR = sqrt(lRoughMip);
                            specMipRough = lerp(sqR, lRoughMip, saturate(mad(radius, spotMipPar.y, spotMipPar.x)));
                        }
                        const float specIblMip = iblMipCount * specMipRough;

                        float  lDistSq    = distSq;
                        float3 L_diff     = L_center;
                        float3 L_spec     = L_center;
                        float  invLenSpec = 1.0f;

                        // Shared cookie/IBL coordinates filled by the 4 light-type geometry blocks
                        bool   isCubeLight   = false;
                        float3 cubeCookieDir = float3(0.0f, 0.0f, 1.0f);
                        float3 cubeSpecDir   = float3(0.0f, 0.0f, 1.0f);
                        float2 uvCookie2D    = float2(0.5f, 0.5f);
                        float2 uvIblDiff2D   = float2(0.5f, 0.5f);
                        float2 uvIblSpec2D   = float2(0.5f, 0.5f);
                        float  iblDiffMip2D  = 0.0f;
#if TL_MAT_MODE == 1
                        float3 L_tr  = L_center;
                        float  trAtt = 0.0f;
#endif

                        if (lightType == 0u)
                        {
                            // ---- Type 0: Sphere Light ----
                            isCubeLight = true;
                            const float  r2d2 = radSq / distSq;
                            const float  hU   = (NdotLc < 0.0f ? -sqrt(abs(NdotLc)) : sqrt(abs(NdotLc))) * 0.5f + 0.5f;
                            const float  hV   = sqrt(saturate(mad(rsqrt(r2d2), 0.010101010091602802f, -0.010101010091602802f)));
                            const float2 hor  = tex100.SampleLevel(s0, float2(hU, hV), 0.0f).xy;

                            const float3 cToRay = dot(toLight, R) * R - toLight;
                            const float3 toSpec = toLight + saturate(radius * rsqrt(dot(cToRay, cToRay))) * cToRay;
                            invLenSpec = rsqrt(dot(toSpec, toSpec));
                            L_spec     = toSpec * invLenSpec;

                            const float fall0 = saturate(1.0f - (invRangeSq * distSq) * (invRangeSq * distSq));
                            const float att   = (fall0 * fall0 * lmask) * saturate(mad(distFadeSlope, distSq, distFadeBias));
                            brdfGuard = att * (diffBaseScale * r2d2);
                            diffAtt   = brdfGuard * hor.x;
                            specAtt   = att * (invLenSpec * invLenSpec);

#if TL_MAT_MODE == 1
                            const float3 cToV = dot(toLight, -V_from_cam) * (-V_from_cam) - toLight;
                            L_tr  = safe_normalize(toLight + saturate(radius * rsqrt(dot(cToV, cToV))) * cToV);
                            trAtt = brdfGuard * hor.y;
#endif

                            if (hasCookie || hasIBL)
                            {
                                cubeCookieDir = float3(dot(axX, L_center), -dot(axY, L_center), dot(axZ, L_center));
                                if (hasIBL)
                                {
                                    const float3 sDir = lerp(L_spec, L_center, lRough);
                                    const float  b    = dot(sDir, toLight);
                                    const float  tHit = b - sqrt(b * b + (radSq - distSq));
                                    const float3 hitR = tHit * sDir - toLight;
                                    cubeSpecDir = float3(-dot(axX, hitR), dot(axY, hitR), -dot(axZ, hitR));
                                }
                            }
                        }
                        else if (lightType == 1u)
                        {
                            // ---- Type 1: Spot Light ----
                            const float  spotNearOff = float(w64 >> 24u) * INV_255;
                            const float3 spotPos     = lightPos + axZ * spotNearOff;
                            const float3 toSpot      = spotPos - relPos;
                            const float  distSpotSq  = dot(toSpot, toSpot);
                            L_diff                   = toSpot * rsqrt(distSpotSq);

                            const float dProj    = -zDotToL;
                            const float clipDist = asfloat(spotClipBuf.Load(raw_off(spotClipBase, lightIdx << 3u)));
                            const float spotClip = (dProj <= clipDist) ? 1.0f : 0.0f;

                            const float3 perpV   = axZ * zDotToL - toLight;
                            const float  perpD   = sqrt(dot(perpV, perpV));
                            const float2 softP   = unpack_f16x2(w68);
                            const float2 clipP   = unpack_f16x2(w80_92.w);
                            const float  softT   = smoothstep01(saturate(max(0.0f, dProj - clipP.y) * clipP.x));
                            const float  radFade = 1.0f - smoothstep01(saturate(lerp(softP.y, softP.x, softT) * perpD));

                            const float2 coneP   = unpack_f16x2(w28);
                            const float  coneT   = saturate(mad(saturate(-dot(axZ, L_center)), coneP.x, coneP.y));
                            const float  cT2     = coneT * coneT;
                            const float  coneF   = coneT * (cT2 * cT2 * (3.0f - 2.0f * cT2) + coneT - cT2);

                            const float  r2d2 = radSq / (radSq + distSpotSq);
                            const float  hU   = (NdotLc < 0.0f ? -sqrt(abs(NdotLc)) : sqrt(abs(NdotLc))) * 0.5f + 0.5f;
                            const float  hV   = sqrt(saturate(mad(rsqrt(r2d2), 0.010101010091602802f, -0.010101010091602802f)));
                            const float2 hor  = tex100.SampleLevel(s0, float2(hU, hV), 0.0f).xy;

                            const float3 rDir   = R - (saturate(dot(axZ, R)) + 0.0010000000474974513f) * axZ;
                            const float  tPlane = dot(axZ, toSpot) / dot(axZ, rDir);
                            const float3 pPlane = tPlane * rDir - toSpot;
                            const float3 toSpec = toSpot + saturate(radius * rsqrt(dot(pPlane, pPlane))) * pPlane;
                            invLenSpec = rsqrt(dot(toSpec, toSpec) + 9.999999974752427e-07f);
                            L_spec     = toSpec * invLenSpec;

                            const float fall0 = saturate(1.0f - (invRangeSq * distSq) * (invRangeSq * distSq));
                            const float att   = (spotClip * lmask * fall0 * fall0)
                                              * saturate(mad(distFadeSlope, distSq, distFadeBias))
                                              * coneF * radFade;
                            brdfGuard = att * (diffBaseScale * r2d2);
                            diffAtt   = brdfGuard * hor.x;
                            specAtt   = att * (invLenSpec * invLenSpec);

#if TL_MAT_MODE == 1
                            const float3 vDir = V_from_cam - (saturate(mad(dot(axZ, V_from_cam), 1.100000023841858f, 0.20000000298023224f)) + 0.0010000000474974513f) * axZ;
                            const float  tV   = (dProj - spotNearOff) / dot(axZ, vDir);
                            const float3 pV   = tV * vDir - toSpot;
                            const float3 toTr = toSpot + saturate(radius * rsqrt(dot(pV, pV))) * pV;
                            const float  trSq = dot(toTr, toTr);
                            L_tr  = (trSq > 1e-4f) ? (toTr * rsqrt(trSq)) : L_center;
                            trAtt = brdfGuard * hor.y;
#endif

                            if (hasCookie)
                            {
                                const float2 cotYX = unpack_f16x2(w40);
                                const float  invD  = 1.0f / (cotYX.y * dot(axZ, L_center));
                                uvCookie2D = float2(
                                    mad( 0.5f * cookieUVScale.x, (cotYX.x * dot(axX, L_center)) * invD, 0.5f),
                                    mad(-0.5f * cookieUVScale.y, (cotYX.x * dot(axY, L_center)) * invD, 0.5f));
                            }
                            if (hasIBL)
                            {
                                const float dOff = dProj - spotNearOff;
                                const float invD = 1.0f / (1.0f + dOff);
                                uvIblDiff2D = float2(
                                    mad( iblUVScale.x * dot(axX, -toSpot), invD, iblUVBias.x),
                                    mad(-iblUVScale.y * dot(axY, -toSpot), invD, iblUVBias.y));
                                uvIblSpec2D = float2(
                                    mad( dot(axX, pPlane), iblUVScale.x, iblUVBias.x),
                                    mad(-dot(axY, pPlane), iblUVScale.y, iblUVBias.y));
                                iblDiffMip2D = iblMipCount * saturate(dOff * cookieScaleYX.x);
                            }
                        }
                        else if (lightType == 2u)
                        {
                            // ---- Type 2: Tube Light ----
                            isCubeLight = true;
                            const float3 segVec   = halfLen * axZ;
                            const float3 segP0    = lightPos - 0.5f * segVec;
                            const float  segLenSq = halfLen * halfLen;
                            const float  t0       = saturate(dot(relPos - segP0, segVec) / dot(segVec, segVec));
                            const float3 closeP   = segP0 + t0 * segVec;
                            const float3 toCl     = closeP - relPos;
                            lDistSq               = dot(toCl, toCl);
                            L_diff                = toCl * rsqrt(lDistSq);

                            const float  NdotL_cl = dot(N, L_diff);
                            const float  r2d2     = radSq / lDistSq;
                            const float  hU       = (NdotL_cl < 0.0f ? -sqrt(abs(NdotL_cl)) : sqrt(abs(NdotL_cl))) * 0.5f + 0.5f;
                            const float  hV       = sqrt(saturate(mad(rsqrt(r2d2), 0.010101010091602802f, -0.010101010091602802f)));
                            const float2 hor      = tex100.SampleLevel(s0, float2(hU, hV), 0.0f).xy;

                            const float3 rMod   = lerp(R, L_diff, lAlpha * lAlpha);
                            const float3 p0Rel  = segP0 - relPos;
                            const float  rDotS  = dot(segVec, rMod);
                            const float  tSpec  = saturate((rDotS * dot(rMod, p0Rel) - dot(segVec, p0Rel)) / (segLenSq - rDotS * rDotS));
                            const float3 toSp0  = p0Rel + tSpec * segVec;
                            const float3 perpS  = dot(toSp0, rMod) * rMod - toSp0;
                            const float  radCl  = saturate(radius * rsqrt(dot(perpS, perpS) + 1e-4f));
                            const float3 toSpec = toSp0 + radCl * perpS;
                            invLenSpec = rsqrt(dot(toSpec, toSpec) + 1e-4f);
                            L_spec     = toSpec * invLenSpec;

                            const float fall0 = saturate(1.0f - (invRangeSq * lDistSq) * (invRangeSq * lDistSq));
                            const float att   = (fall0 * fall0 * lmask) * saturate(mad(distFadeSlope, lDistSq, distFadeBias));
                            brdfGuard = att * (diffBaseScale * r2d2);
                            diffAtt   = brdfGuard * hor.x;
                            specAtt   = att * (invLenSpec * invLenSpec);

#if TL_MAT_MODE == 1
                            const float  vDotS = dot(segVec, -V_from_cam);
                            const float  tTr   = saturate((vDotS * dot(-V_from_cam, p0Rel) - dot(segVec, p0Rel)) / (segLenSq - vDotS * vDotS));
                            const float3 toTr0 = p0Rel + tTr * segVec;
                            const float3 perpT = dot(toTr0, -V_from_cam) * (-V_from_cam) - toTr0;
                            L_tr  = safe_normalize(toTr0 + saturate(radius * rsqrt(dot(perpT, perpT))) * perpT);
                            trAtt = brdfGuard * hor.y;
#endif

                            if (hasCookie || hasIBL)
                            {
                                const float  tubeMix = float(w48_60.x >> 24u) * INV_255;
                                const float3 cVec    = lerp(toCl, toLight, tubeMix);
                                cubeCookieDir = float3(dot(axX, cVec), -dot(axY, cVec), dot(axZ, cVec));
                                if (hasIBL)
                                {
                                    const float3 sDir = (toSpec - (lRough * radCl) * perpS) * invLenSpec;
                                    const float  b    = dot(sDir, toSp0);
                                    const float  tHit = b - sqrt(b * b + (radSq - dot(toSp0, toSp0)));
                                    const float3 hitR = tHit * sDir - toLight;
                                    cubeSpecDir = float3(-dot(axX, hitR), dot(axY, hitR), -dot(axZ, hitR));
                                }
                            }
                        }
                        else if (zDotToL < 0.0f)
                        {
                            // ---- Type 3: Rect Area Light ----
                            const float px  = dot(axX, -toLight);
                            const float py  = dot(axY, -toLight);
                            const float clY = (py >= 0.0f) ? radius  : -radius;
                            const float clX = (px >= 0.0f) ? halfLen : -halfLen;
                            const float3 vY = safe_normalize((-toLight - px * axX) - clY * axY);
                            const float3 vX = safe_normalize((-toLight - py * axY) - clX * axX);
                            const float  cY = (py >= 0.0f) ? -dot(axY, vY) : dot(axY, vY);
                            const float  cX = (px >= 0.0f) ? -dot(axX, vX) : dot(axX, vX);

                            const float2 coneYP = unpack_f16x2(w28);
                            const float2 coneXP = unpack_f16x2(w40);
                            const float  tY = saturate(mad(cY, coneYP.x, coneYP.y));
                            const float  tX = saturate(mad(cX, coneXP.x, coneXP.y));

                            const float fall0 = saturate(1.0f - (invRangeSq * distSq) * (invRangeSq * distSq));
                            const float att   = (lmask * saturate(mad(distFadeSlope, distSq, distFadeBias)))
                                              * (fall0 * fall0) * smoothstep01(tY) * smoothstep01(tX);

                            const float3 eY = axY * radius;
                            const float3 eX = axX * halfLen;
                            const float3 c0 = safe_normalize(toLight + eY + eX);
                            const float3 c1 = safe_normalize(toLight + eY - eX);
                            const float3 c2 = safe_normalize(toLight - eY - eX);
                            const float3 c3 = safe_normalize(toLight - eY + eX);

                            const float3 n0 = safe_normalize(cross(c0, c1));
                            const float3 n1 = safe_normalize(cross(c1, c2));
                            const float3 n2 = safe_normalize(cross(c2, c3));
                            const float3 n3 = safe_normalize(cross(c3, c0));

                            const float solidAng = max(0.0f,
                                fast_acos_poly(-dot(n0, n1)) + fast_acos_poly(-dot(n1, n2))
                              + fast_acos_poly(-dot(n2, n3)) + fast_acos_poly(-dot(n3, n0))
                              - TWO_PI_F);

                            const float ndSum = saturate(dot(N, c0)) + saturate(dot(N, c1))
                                              + saturate(dot(N, c2)) + saturate(dot(N, c3));

                            const float3 rDir   = R - (saturate(dot(axZ, R)) + 0.0010000000474974513f) * axZ;
                            const float  tPlane = zDotToL / dot(axZ, rDir);
                            const float3 pPlane = tPlane * rDir - toLight;
                            const float  hitY   = clamp(dot(axY, pPlane), -radius,  radius);
                            const float  hitX   = clamp(dot(axX, pPlane), -halfLen, halfLen);
                            const float3 toSpec = toLight + axY * hitY + axX * hitX;
                            invLenSpec = rsqrt(dot(toSpec, toSpec) + 9.999999974752427e-07f);
                            L_spec     = toSpec * invLenSpec;

                            brdfGuard = (diffBaseScale * att) * solidAng;
                            diffAtt   = (0.039788734167814255f * brdfGuard) * mad(4.0f, saturate(NdotLc), ndSum);
                            specAtt   = (att * (invLenSpec * invLenSpec)) * saturate(-dot(axZ, L_spec));

#if TL_MAT_MODE == 1
                            const float3 vDir = V_from_cam - (saturate(mad(dot(axZ, V_from_cam), 1.100000023841858f, 0.20000000298023224f)) + 0.0010000000474974513f) * axZ;
                            const float  tV   = zDotToL / dot(axZ, vDir);
                            const float3 pV   = tV * vDir - toLight;
                            const float  hYv  = clamp(dot(axY, pV), -radius,  radius);
                            const float  hXv  = clamp(dot(axX, pV), -halfLen, halfLen);
                            L_tr = safe_normalize(toLight + axY * hYv + axX * hXv);
                            const float negSum = saturate(-dot(N, c0)) + saturate(-dot(N, c1))
                                               + saturate(-dot(N, c2)) + saturate(-dot(N, c3));
                            trAtt = (0.07957746833562851f * brdfGuard) * negSum;
#endif

                            if (hasCookie)
                            {
                                const float invZ = 0.5f / (1.0f - zDotToL);
                                uvCookie2D = float2(
                                    mad( (cookieScaleYX.y * px) * cookieUVScale.x, invZ, 0.5f),
                                    mad(-(cookieScaleYX.x * py) * cookieUVScale.y, invZ, 0.5f));
                            }
                            if (hasIBL)
                            {
                                const float invZ = 1.0f / (1.0f - zDotToL);
                                uvIblDiff2D  = float2(
                                    mad( iblUVScale.x * px, invZ, iblUVBias.x),
                                    mad(-iblUVScale.y * py, invZ, iblUVBias.y));
                                uvIblSpec2D  = float2(
                                    mad( hitX, iblUVScale.x, iblUVBias.x),
                                    mad(-hitY, iblUVScale.y, iblUVBias.y));
                                iblDiffMip2D = iblMipCount * saturate((-0.5f * zDotToL) * (cookieScaleYX.x + cookieScaleYX.y));
                            }
                        }

                        // A point/specular-only light can have no diffuse solid angle.
                        // Glint lanes must reconverge after lmask, not continue from here.
#if TL_MAT_MODE != 2
                        if (brdfGuard <= 0.0f && specAtt <= 0.0f)
                            continue;
#endif

                        float3 cookieCol  = float3(1.0f, 1.0f, 1.0f);
                        float3 iblDiffCol = float3(1.0f, 1.0f, 1.0f);
                        float3 iblSpecCol = float3(1.0f, 1.0f, 1.0f);

                        if (brdfGuard > 0.0f || specAtt > 0.0f)
                        {
                            if (hasCookie)
                            {
                                if (isCubeLight)
                                {
                                    TextureCube<float4> tc = ResourceDescriptorHeap[min(cookieSlot, NULL_SLOT)];
                                    cookieCol = tc.SampleLevel(s0, cubeCookieDir, 0.0f).rgb;
                                }
                                else
                                {
                                    Texture2D<float4> tc = ResourceDescriptorHeap[min(cookieSlot, NULL_SLOT)];
                                    cookieCol = (lightType == 1u)
                                        ? tc.SampleLevel(s3, uvCookie2D, 0.0f).rgb
                                        : tc.SampleLevel(s0, uvCookie2D, 0.0f).rgb;
                                }
                            }
                            if (hasIBL)
                            {
                                if (isCubeLight)
                                {
                                    TextureCube<float4> ti = ResourceDescriptorHeap[min(iblSlot, NULL_SLOT)];
                                    iblDiffCol = ti.SampleLevel(s2, cubeCookieDir, 40.0f * radius).rgb;
                                    iblSpecCol = ti.SampleLevel(s2, cubeSpecDir,   specIblMip).rgb;
                                }
                                else
                                {
                                    Texture2D<float4> ti = ResourceDescriptorHeap[min(iblSlot, NULL_SLOT)];
                                    iblDiffCol = ti.SampleLevel(s1, uvIblDiff2D, iblDiffMip2D).rgb;
                                    iblSpecCol = ti.SampleLevel(s1, uvIblSpec2D, specIblMip).rgb;
                                }
                            }
                        }

                        // Light color, cookie tint/distance fade, underwater attenuation, IBL tinting
                        const float4 rawLCol = asfloat(lColBuf.Load4(lColBase + ((w16 & 511u) << 4u)));
                        float3 lRGB     = rawLCol.rgb * rawLCol.a;
                        float  sssScale = f16tof32((w72 << 5u) & 32736u);

                        if (hasCookie)
                        {
                            const uint tint24 = w64 & 16777215u;
                            if (tint24 != 0u)
                            {
                                float3 tint = float3(tint24 & 255u, (tint24 >> 8u) & 255u, tint24 >> 16u) * INV_255;
                                cookieCol = saturate(tint + (1.0f - cookieCol.g)) * cookieCol.r;
                            }
                            const float cFade = saturate(mad(f16tof32(w48_60.y & 0xFFFFu), lDistSq, asfloat(w96_100.y)));
                            cookieCol = lerp(cookieCol, 1.0f, cFade);
                            lRGB     *= cookieCol;
                            sssScale *= 0.3333333432674408f * (cookieCol.r + cookieCol.g + cookieCol.b);
                        }

                        if ((w24 & (1u << 18u)) != 0u)
                        {
                            float3 ext = exp2(waterExtNegLog2 * dist);
                            float  dn  = max(0.0f, -L_center.z);
                            lRGB *= ext * (dn * dn * dn);
                        }

                        diffCol = lRGB;
                        specCol = lRGB;
                        if (hasIBL)
                        {
                            const float iblDiffMix = float((w80_92.y >> 9u) & 255u) * INV_255;
                            diffCol *= lerp(1.0f, iblDiffCol, iblDiffMix);
                            specCol *= iblSpecCol;
                        }
                        specCol = lerp(specCol, dot(specCol, LUMA_W), desat);

                        const float3 H_diff = safe_normalize(L_diff - V_from_cam);
                        const float3 H_spec = safe_normalize(L_spec - V_from_cam);
                        NdotL_diff = saturate(dot(N, L_diff));
                        LdotH_diff = saturate(dot(L_diff, H_diff));
                        NdotL_spec = saturate(dot(N, L_spec));
                        LdotH_spec = saturate(dot(L_spec, H_spec));
                        NdotH_spec = saturate(dot(N, H_spec));
                        areaRad    = f16tof32(w72 >> 16u) * invLenSpec;
                        sssTerm    = (rawLCol.a * diffAtt) * sssScale;

#if TL_MAT_MODE == 1
                        trAttScaled = trAtt * (float((w48_60.w >> 16u) & 255u) * INV_255);
                        trCosTheta  = dot(-V_from_cam, L_tr);
#endif

#if TL_MAT_MODE == 2
                        H_spec_g = H_spec;
                        const uint extraIdx = (w16 >> 9u) & 511u;
                        bool useAltThresh = (extraIdx == 511u);
                        if (!useAltThresh)
                        {
                            uint eFlags = gExtraBuf.Load(min(gExtraBase + extraIdx * 136u, RAW_MAX_OFFSET));
                            useAltThresh = ((eFlags >> 5u) & 1u) != 0u;
                        }
                        const float thresh = useAltThresh ? glintThresh1 : glintThresh0;
                        float lFade = 0.0f;
                        if (thresh < 1.0f)
                        {
                            float start = saturate(thresh - glintSpan);
                            lFade = saturate((lDistSq * invRangeSq - start) / (thresh - start));
                        }
                        glintFadeL = max(lFade, (lFade < 1.0f) ? glintDistFade : 0.0f);
#endif
                    }

                    // Evaluate local light BRDF (selective FP16 on inner Disney/Fresnel/multiscat,
                    // strictly FP32 on GGX D/Smith Vis/areaNorm and HDR accumulators!)
#if TL_MAT_MODE == 2
                    const bool laneContributes = brdfGuard > 0.0f || specAtt > 0.0f;
                    // Boolean inputs cannot cancel. All quad lanes vote, including
                    // those masked out above (their initial attenuation is zero).
                    if (quad_sum_f(laneContributes ? 1.0f : 0.0f) > 0.0f)
#endif
                    {
                        const f16 lAlpha_h = (f16)lAlpha;
                        f16 fProd_h;
#if TL_MAT_MODE == 1
                        f16   diffBRDF_h = eval_disney_diffuse_base_h((f16)NdotL_diff, NdotV_f5_h, (f16)LdotH_diff, lAlpha_h, hasTransluc, fProd_h);
                        float transTerm  = 0.0f;
                        if (hasTransluc)
                        {
                            diffBRDF_h *= (f16)trDiffScale;
                            float hgArg  = max(1e-6f, mad(hgB, trCosTheta, hgA));
                            float invHgD = rsqrt(hgArg) * rcp(hgArg);
                            transTerm = (hgScale * (float)fProd_h) * (hgOneMinusG2 * invHgD + 2.0f);
                        }
#else
                        f16 diffBRDF_h = eval_disney_diffuse_base_h((f16)NdotL_diff, NdotV_f5_h, (f16)LdotH_diff, lAlpha_h, false, fProd_h);
#endif

                        float D_spec = eval_ggx_D(NdotH_spec, lAlpha);
#if TL_MAT_MODE == 2
                        D_spec = eval_glint_D(glintGrid, isGlintMat && laneContributes, lAlpha, D_spec, H_spec_g, glintFadeL);
#endif
                        const float Vis_spec   = eval_smith_vis(NdotL_spec, NdotV, lAlpha, lVisV);
                        const float areaN_spec = eval_area_norm(LdotH_spec, lAlpha, areaRad);
                        const f16_3 F_spec     = lerp(F0, F90, pow5_h((f16)1.0 - (f16)LdotH_spec));
                        const f16_3 ms_spec    = eval_multiscat_h(F0, lAlpha_h, (f16)NdotL_spec);
                        const f16_3 oneMinusF  = (f16)1.0 - F_spec;
                        const f16_3 specTint   = F_spec * ms_spec;
                        const f16_3 diffFactor = oneMinusF * diffBRDF_h;

#if TL_MAT_MODE == 2
                        // Finish all neighbour reads before the per-lane store guard.
                        if (laneContributes) {
#endif
#if TL_MAT_MODE == 1
                        diffAccum += diffCol * ((float3)diffFactor * diffAtt + transTerm * trAttScaled);
                        sssAccum  += (sssColorLocal * (float3)oneMinusF) * sssTerm;
#else
                        diffAccum += (diffCol * diffAtt) * (float3)diffFactor;
                        sssAccum  += (sssColor * (float3)oneMinusF) * sssTerm;
#endif
                        specAccum += (specCol * specAtt) * ((D_spec * NdotL_spec * Vis_spec * areaN_spec) * (float3)specTint);
#if TL_MAT_MODE == 2
                        }
#endif
                    }
                }
            }
        }
    }
    }

    // -------------------------------------------------------------------------
    // Ambient IBL, Rim Boost, Bent-Normal Specular Occlusion, Highlight, Output
    // -------------------------------------------------------------------------

    const float2 iblExp   = asfloat(cb21.Load2(cb21Base + 0u)); // (.x = iblScale, .y = outExposure)
    const float2 screenUV = pixC * screenDims.zw;

    Texture2D<float4> tex132 = ResourceDescriptorHeap[view_slot(tabA, 132u)];
    Texture2D<float4> tex57  = ResourceDescriptorHeap[view_slot(tabA, 57u)];
    Texture2D<float4> tex126 = ResourceDescriptorHeap[min(wA_124_126.z, NULL_SLOT)];

    const float3 brdfLUT = tex132.SampleLevel(s1, float2(NdotV, rough), 0.0f).xyz;
    const float3 specIBL = tex57.SampleLevel(s4, screenUV, 0.0f).rgb * iblExp.x;
    const float3 diffIBL = tex126.SampleLevel(s0, screenUV, 0.0f).rgb * iblExp.x;

    const float3 specIBL_d = lerp(specIBL, dot(specIBL, LUMA_W), desat);
    const float3 F0_ibl    = (float3)F0;
    const float3 F_ibl     = F0_ibl * brdfLUT.y + ((float)F90 - F0_ibl) * brdfLUT.x;
    // FP16 reciprocal overflows on near-black LUT rows, producing 0*Inf in HDR.
    const float3 ms_ibl    = 1.0f + F0_ibl * (rcp(max(1e-4f, brdfLUT.y)) - 1.0f);
    const float3 specIblW  = F_ibl * ms_ibl;
    const float3 diffIblW  = (1.0f - F_ibl) * brdfLUT.z;

    float3 specAmb = specIBL_d * (float3)specIblW;
    float3 diffAmb = (float3)diffIblW * diffIBL;

    // Rim / Fresnel boost (uses cached matFlags!)
    if (cls2 == 1u || (hasObj && ((matFlags >> 1u) & 1u) != 0u))
    {
        uint rimBase;
        ByteAddressBuffer rimBuf = open_raw(tabA, 44u, rimBase);
        const float3 rimCol = asfloat(rimBuf.Load3(rimBase + 0u));
        const float  rimMul = asfloat(rimBuf.Load(rimBase + 24u));
        const float4 rimD   = asfloat(rimBuf.Load4(rimBase + 144u));
        const float3 rimF   = asfloat(rimBuf.Load3(rimBase + 164u));

        const float  distW    = lerp(rimD.y, rimD.z, saturate(linDepth / rimD.x));
        const float  fresW    = lerp(rimF.x, rimF.y, exp2(rimD.w * log2(saturate(1.0f - NdotV))));
        const float  rimW     = rimMul * saturate(N.z + rimF.z) * distW * fresW;
        const float3 rimBoost = 1.0f + rimCol * rimW;
        diffAmb *= rimBoost;
        specAmb *= rimBoost;
    }

    float3 diffTotal = diffAccum + diffAmb + diffAmb * causticSky;
    float3 specTotal = specAccum + specAmb;

    // Bent-normal specular occlusion
    const float bnStrength = asfloat(cb22.Load(cb22Base + 552u));
    if (cls3 != 6u && bnStrength > 0.0f)
    {
        const uint2 bnDim   = cb178.Load2(cb178Base + 528u);
        const uint2 bnCoord = uint2(float2(bnDim) * screenUV);
        Texture2D<float4> tex134 = ResourceDescriptorHeap[view_slot(tabA, 134u)];
        const float3 bent = tex134.Load(int3(bnCoord, 0)).xyz * 2.0f - 1.0f;
        const float  bSq  = dot(bent, bent);
        const float  bLen = saturate(sqrt(bSq));
        if (bLen < 1.0f)
        {
            const float3 bNorm  = bent * rsqrt(bSq);
            const float3 mixDir = safe_normalize(lerp(bNorm, N, bLen));
            const float  rC     = max(0.10000000149011612f, rough);
            const float  x      = dot(mixDir, R) / max(1e-4f, bLen);
            const float  acosA  = (-0.6981310248374939f * x * x - 0.8726639747619629f) * x + 1.5707963705062866f;
            const float  absD   = abs(rC - bLen);
            const float  occRaw = saturate(1.0f - (acosA - PI_F * absD) / (PI_F * (rC + bLen - absD)));
            const float3 bnPar  = asfloat(cb178.Load3(cb178Base + 68u));
            const float  occRem = saturate((occRaw - bnPar.y) / (bnPar.z - bnPar.y));
            const float  str    = max(0.0f, bnStrength - bnPar.x * rough);
            specTotal *= lerp(1.0f, occRem, str);
        }
    }

    // Add SSS after specular occlusion
    specTotal += sssAccum;

    // Highlight pulse overlay (uses cached matIdx & matFlags!)
    if (hasObj)
    {
        const float hlW = (1.0f - asfloat(cb178.Load(cb178Base + 492u))) * (float(matFlags >> 24u) * INV_255);
        if (asuint(hlW) != 0u)
        {
            const float  hlPhase = asfloat(matBuf.Load(min(matBase + (matIdx << 5u) + 20u, RAW_MAX_OFFSET)));
            const uint   hlIdx   = 14u + ((matFlags >> 2u) & 14u);
            const float3 hlCol   = asfloat(cb178.Load3(cb178Base + (hlIdx << 4u)));
            const float  hlTime  = asfloat(cfgBuf.Load(cfgBase + 1544u));
            const float4 hlPar0  = asfloat(cb178.Load4(cb178Base + 176u));
            const float3 hlPar1  = asfloat(cb178.Load3(cb178Base + 208u));

            const float tDist = mad(hlPar1.x, linDepth, hlPar1.y);
            const float dFade = saturate(tDist * tDist * (3.0f - 2.0f * tDist));
            const float sWave = abs(sin(mad(hlPar0.x, hlTime, hlPhase + worldPos.x)));
            const float wTerm = sWave / max(0.009999999776482582f, lerp(hlPar1.z, 1.0f, sWave));
            const float lumaD = max(0.20000000298023224f, dot(diffTotal, LUMA_W));
            specTotal += hlCol * (hlW * wTerm * dFade * hlPar0.w * lumaD);
        }
    }

    // Final desaturation, exposure, and RT0 / RT1 output packing
    const float3 diffOut    = lerp(diffTotal, dot(diffTotal, LUMA_W), desat) * iblExp.y;
    const float3 specOut    = specTotal * iblExp.y;
    const float  alphaScale = asfloat(cb178.Load(cb178Base + 64u));

    PSOutput o;
    o.rt0.rgb = specOut + diffOut * albedo;
    o.rt0.a   = dot(specOut + diffOut * alphaScale, LUMA_W);

    const uint3 h16 = f32tof16(min(65504.0f, diffOut));
    o.rt1 = ((h16.x << 17u) & 0xFFC00000u)
          | ((h16.y << 7u)  & 0x003FF000u)
          | ((h16.z >> 3u)  & 0x00000FFCu);
    return o;
}
