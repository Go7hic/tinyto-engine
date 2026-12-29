#include <metal_stdlib>
using namespace metal;

// Exact SSIMULACRA2 constants matching score.rs (compiled with fastMathEnabled = NO).
constant float SRGB_ALPHA         = 1.0550107f;
constant float SRGB_BETA          = 0.0030412825f;
constant float SRGB_THRESH        = 12.92f * 0.0030412825f;
constant float SRGB_ALPHA_MINUS_1 = 1.0550107f - 1.0f;

constant float K_M02 = 0.078f;
constant float K_M00 = 0.30f;
constant float K_M01 = 1.0f - 0.078f - 0.30f;

constant float K_M12 = 0.078f;
constant float K_M10 = 0.23f;
constant float K_M11 = 1.0f - 0.078f - 0.23f;

constant float K_M20 = 0.24342269f;
constant float K_M21 = 0.20476745f;
constant float K_M22 = 1.0f - 0.24342269f - 0.20476745f;
constant float K_B0  = 0.0037930734f;

constant float YUV_INV_219 = 1.0f / 219.0f;
constant float YUV_CR_R    = 1.5748f / (16.0f * 224.0f);
constant float YUV_CB_G    = -0.187324f / (16.0f * 224.0f);
constant float YUV_CR_G    = -0.468124f / (16.0f * 224.0f);
constant float YUV_CB_B    = 1.8556f / (16.0f * 224.0f);

constant float SSIM_C2     = 0.0009f;

struct Ssim2YuvParams {
    uint  w;
    uint  h;
    uint  need_next;
    float absorb;
    uint  y_off;
    uint  cb_off;
    uint  cr_off;
    uint  _pad;
};

struct Ssim2LinParams {
    uint  w;
    uint  h;
    uint  need_next;
    float absorb;
};

struct Ssim2BlurParams {
    uint  w;
    uint  h;
    uint  num_planes;
    uint  plane_stride;
    float mi1;
    float mi3;
    float mi5;
    float mp1;
    float mp3;
    float mp5;
    uint  _pad0;
    uint  _pad1;
};

struct Ssim2ReduceParams {
    uint len;
    uint need_edge;
    uint need_ssim;
    uint out_offset; // float index into partials buffer
};

inline float poly5_no_fma(float x, float c0, float c1, float c2, float c3, float c4, float c5) {
    float p = x * c5 + c4;
    p = x * p + c3;
    p = x * p + c2;
    p = x * p + c1;
    return x * p + c0;
}

inline float yuvxyb_powf_fast(float x, float y) {
    int x_bits = as_type<int>(x);
    float exp_v = (float)(((x_bits & 0x7F800000) >> 23) - 127);
    float mant = as_type<float>((uint)((x_bits & 0x007FFFFF) | 0x3F800000));
    float log2_poly = poly5_no_fma(
        mant,
        3.11579f,
        -3.324199f,
        2.5988452f,
        -1.2315303f,
        3.1821337e-1f,
        -3.4436006e-2f
    );
    float z = (log2_poly * (mant - 1.0f) + exp_v) * y;
    z = clamp(z, -126.99999f, 129.0f);
    int ipart = (int)(z - 0.5f);
    float fpart = z - (float)ipart;
    float expi = as_type<float>((uint)((ipart + 127) << 23));
    float expf = poly5_no_fma(
        fpart,
        9.9999994e-1f,
        6.931531e-1f,
        2.4015361e-1f,
        5.5826318e-2f,
        8.98934e-3f,
        1.8775767e-3f
    );
    return expi * expf;
}

inline float srgb_eotf(float x) {
    x = max(x, 0.0f);
    if (x < SRGB_THRESH) {
        return x / 12.92f;
    }
    return yuvxyb_powf_fast((x + SRGB_ALPHA_MINUS_1) / SRGB_ALPHA, 2.4f);
}

inline float cbrtf_fast(float x) {
    if (x == 0.0f) return 0.0f;
    uint ui = as_type<uint>(x);
    uint hx = (ui & 0x7FFFFFFFu) / 3u + 709958130u;
    float t = as_type<float>((ui & 0x80000000u) | hx);
    // 2 Halley iterations (converges to full 24-bit f32 precision for x in [K_B0, 1.01]).
    float r = t * t * t;
    t = t * (x + x + r) / (x + r + r);
    r = t * t * t;
    t = t * (x + x + r) / (x + r + r);
    return t;
}

inline float3 linear_to_positive_xyb(float3 rgb, float absorb) {
    float m0 = fma(K_M00, rgb.x, fma(K_M01, rgb.y, fma(K_M02, rgb.z, K_B0)));
    float m1 = fma(K_M10, rgb.x, fma(K_M11, rgb.y, fma(K_M12, rgb.z, K_B0)));
    float m2 = fma(K_M20, rgb.x, fma(K_M21, rgb.y, fma(K_M22, rgb.z, K_B0)));
    if (m0 < 0.0f) m0 = 0.0f;
    if (m1 < 0.0f) m1 = 0.0f;
    if (m2 < 0.0f) m2 = 0.0f;
    m0 = cbrtf_fast(m0) + absorb;
    m1 = cbrtf_fast(m1) + absorb;
    m2 = cbrtf_fast(m2) + absorb;
    float x = 0.5f * (m0 - m1);
    float y = 0.5f * (m0 + m1);
    return float3(fma(x, 14.0f, 0.42f), y + 0.01f, (m2 - y) + 0.55f);
}

inline float3 sample_yuv420_to_linear(
    device const uchar *yuv,
    uint y_off, uint cb_off, uint cr_off,
    uint w, uint h, uint x, uint y)
{
    uint cw = w >> 1;
    uint ch = h >> 1;
    if ((w & 1u) != 0u && x == w - 1u) {
        return float3(0.0f);
    }
    float yf = clamp(((float)yuv[y_off + y * w + x] - 16.0f) * YUV_INV_219, 0.0f, 1.0f);
    uint cx = x >> 1;
    uint cy0 = min(y >> 1, ch - 1u);
    uint cy1 = ((y & 1u) == 0u) ? (cy0 > 0u ? cy0 - 1u : 0u) : min(cy0 + 1u, ch - 1u);
    uint cx_nb = ((x & 1u) == 0u) ? (cx > 0u ? cx - 1u : 0u) : min(cx + 1u, cw - 1u);

    uint row0 = cy0 * cw;
    uint row1 = cy1 * cw;
    int cb_m  = 3 * (int)yuv[cb_off + row0 + cx]    + (int)yuv[cb_off + row1 + cx];
    int cb_nb = 3 * (int)yuv[cb_off + row0 + cx_nb] + (int)yuv[cb_off + row1 + cx_nb];
    int cr_m  = 3 * (int)yuv[cr_off + row0 + cx]    + (int)yuv[cr_off + row1 + cx];
    int cr_nb = 3 * (int)yuv[cr_off + row0 + cx_nb] + (int)yuv[cr_off + row1 + cx_nb];

    float cb = (float)(3 * cb_m + cb_nb - 2048);
    float cr = (float)(3 * cr_m + cr_nb - 2048);

    float sr = clamp(yf + YUV_CR_R * cr, 0.0f, 1.0f);
    float sg = clamp((yf + YUV_CB_G * cb) + YUV_CR_G * cr, 0.0f, 1.0f);
    float sb = clamp(yf + YUV_CB_B * cb, 0.0f, 1.0f);
    return float3(srgb_eotf(sr), srgb_eotf(sg), srgb_eotf(sb));
}

// Kernel 0: Fused YUV420 -> Scale-0 planar XYB (3 planes) + optional Scale-1 downscaled LinearRGB.
// 1 thread per 2x2 output block (ox, oy).
kernel void ssim2_yuv420_to_scale0(
    device const uchar     *yuv      [[buffer(0)]],
    device float           *xyb0     [[buffer(1)]],
    device float           *xyb1     [[buffer(2)]],
    device float           *xyb2     [[buffer(3)]],
    device float4          *lin_next [[buffer(4)]],
    constant Ssim2YuvParams &p       [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint out_w = (p.w + 1u) >> 1;
    uint out_h = (p.h + 1u) >> 1;
    if (gid.x >= out_w || gid.y >= out_h) return;

    uint x0 = gid.x * 2u;
    uint y0 = gid.y * 2u;
    bool has_x1 = (x0 + 1u < p.w);
    bool has_y1 = (y0 + 1u < p.h);

    float3 l00 = sample_yuv420_to_linear(yuv, p.y_off, p.cb_off, p.cr_off, p.w, p.h, x0, y0);
    float3 xyb_00 = linear_to_positive_xyb(l00, p.absorb);
    uint idx00 = y0 * p.w + x0;
    xyb0[idx00] = xyb_00.x;
    xyb1[idx00] = xyb_00.y;
    xyb2[idx00] = xyb_00.z;

    float3 l01 = l00;
    if (has_x1) {
        l01 = sample_yuv420_to_linear(yuv, p.y_off, p.cb_off, p.cr_off, p.w, p.h, x0 + 1u, y0);
        float3 xyb_01 = linear_to_positive_xyb(l01, p.absorb);
        xyb0[idx00 + 1u] = xyb_01.x;
        xyb1[idx00 + 1u] = xyb_01.y;
        xyb2[idx00 + 1u] = xyb_01.z;
    }

    float3 l10 = l00;
    float3 l11 = l01;
    if (has_y1) {
        uint idx10 = (y0 + 1u) * p.w + x0;
        l10 = sample_yuv420_to_linear(yuv, p.y_off, p.cb_off, p.cr_off, p.w, p.h, x0, y0 + 1u);
        float3 xyb_10 = linear_to_positive_xyb(l10, p.absorb);
        xyb0[idx10] = xyb_10.x;
        xyb1[idx10] = xyb_10.y;
        xyb2[idx10] = xyb_10.z;
        if (has_x1) {
            l11 = sample_yuv420_to_linear(yuv, p.y_off, p.cb_off, p.cr_off, p.w, p.h, x0 + 1u, y0 + 1u);
            float3 xyb_11 = linear_to_positive_xyb(l11, p.absorb);
            xyb0[idx10 + 1u] = xyb_11.x;
            xyb1[idx10 + 1u] = xyb_11.y;
            xyb2[idx10 + 1u] = xyb_11.z;
        } else {
            l11 = l10;
        }
    }

    if (p.need_next != 0u) {
        float3 avg = (((l00 + l01) + l10) + l11) * 0.25f;
        if (!has_x1) {
            // Odd width last column matches score.rs yuv420_to_scale0_xyb_and_next_fast
            avg = float3(0.0f);
        }
        lin_next[gid.y * out_w + gid.x] = float4(avg, 0.0f);
    }
}

// Kernel 1: LinearRGB -> planar XYB (3 planes) + optional 2x2 downscale to next LinearRGB.
kernel void ssim2_linear_to_xyb_and_down2(
    device const float4     *lin_in   [[buffer(0)]],
    device float            *xyb0     [[buffer(1)]],
    device float            *xyb1     [[buffer(2)]],
    device float            *xyb2     [[buffer(3)]],
    device float4           *lin_next [[buffer(4)]],
    constant Ssim2LinParams &p        [[buffer(5)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    uint out_w = (p.w + 1u) >> 1;
    uint out_h = (p.h + 1u) >> 1;
    if (gid.x >= out_w || gid.y >= out_h) return;

    uint x0 = gid.x * 2u;
    uint y0 = gid.y * 2u;
    bool has_x1 = (x0 + 1u < p.w);
    bool has_y1 = (y0 + 1u < p.h);

    uint idx00 = y0 * p.w + x0;
    float3 l00 = lin_in[idx00].xyz;
    float3 xyb_00 = linear_to_positive_xyb(l00, p.absorb);
    xyb0[idx00] = xyb_00.x;
    xyb1[idx00] = xyb_00.y;
    xyb2[idx00] = xyb_00.z;

    float3 l01 = l00;
    if (has_x1) {
        l01 = lin_in[idx00 + 1u].xyz;
        float3 xyb_01 = linear_to_positive_xyb(l01, p.absorb);
        xyb0[idx00 + 1u] = xyb_01.x;
        xyb1[idx00 + 1u] = xyb_01.y;
        xyb2[idx00 + 1u] = xyb_01.z;
    }

    float3 l10 = l00;
    float3 l11 = l01;
    if (has_y1) {
        uint idx10 = (y0 + 1u) * p.w + x0;
        l10 = lin_in[idx10].xyz;
        float3 xyb_10 = linear_to_positive_xyb(l10, p.absorb);
        xyb0[idx10] = xyb_10.x;
        xyb1[idx10] = xyb_10.y;
        xyb2[idx10] = xyb_10.z;
        if (has_x1) {
            l11 = lin_in[idx10 + 1u].xyz;
            float3 xyb_11 = linear_to_positive_xyb(l11, p.absorb);
            xyb0[idx10 + 1u] = xyb_11.x;
            xyb1[idx10 + 1u] = xyb_11.y;
            xyb2[idx10 + 1u] = xyb_11.z;
        } else {
            l11 = l10;
        }
    }

    if (p.need_next != 0u) {
        float3 avg = (((l00 + l01) + l10) + l11) * 0.25f;
        lin_next[gid.y * out_w + gid.x] = float4(avg, 0.0f);
    }
}

// Kernel 2: Coalesced 16x16 tiled transpose for up to 3 planes simultaneously.
// Transposes (w x h) -> (h x w) so horizontal blur runs as a 100% coalesced column pass.
kernel void ssim2_transpose(
    device const float      *in0  [[buffer(0)]],
    device const float      *in1  [[buffer(1)]],
    device const float      *in2  [[buffer(2)]],
    device float            *out0 [[buffer(3)]],
    device float            *out1 [[buffer(4)]],
    device float            *out2 [[buffer(5)]],
    constant Ssim2BlurParams &p   [[buffer(6)]],
    uint3 tid                     [[thread_position_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]])
{
    uint pl = tgid.z;
    if (pl >= p.num_planes) return;

    device const float *inp = (pl == 0u) ? in0 : ((pl == 1u) ? in1 : in2);
    device float *outp      = (pl == 0u) ? out0 : ((pl == 1u) ? out1 : out2);

    threadgroup float tile[16][17]; // +1 padding avoids shared-memory bank conflicts
    uint x = tgid.x * 16u + tid.x;
    uint y = tgid.y * 16u + tid.y;
    if (x < p.w && y < p.h) {
        tile[tid.y][tid.x] = inp[y * p.w + x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = tgid.y * 16u + tid.x; // column in transposed (h x w), i.e., original y
    uint oy = tgid.x * 16u + tid.y; // row in transposed (h x w), i.e., original x
    if (ox < p.h && oy < p.w) {
        outp[oy * p.h + ox] = tile[tid.x][tid.y];
    }
}

// Kernel 3: Vertical RecursiveGaussian blur (GAUSS_RADIUS = 5), 1 thread per column x plane.
// Adjacent threads read/write adjacent columns -> 100% coalesced memory access.
// Grid: (w, num_planes). Note: p.mp1/mp3/mp5 hold vert_mul_prev (= -mul_prev).
kernel void ssim2_blur_vert(
    device const float      *in0  [[buffer(0)]],
    device const float      *in1  [[buffer(1)]],
    device const float      *in2  [[buffer(2)]],
    device float            *out0 [[buffer(3)]],
    device float            *out1 [[buffer(4)]],
    device float            *out2 [[buffer(5)]],
    constant Ssim2BlurParams &p   [[buffer(6)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint pl  = gid.y;
    if (col >= p.w || pl >= p.num_planes) return;

    device const float *inp = (pl == 0u) ? in0 : ((pl == 1u) ? in1 : in2);
    device float *outp      = (pl == 0u) ? out0 : ((pl == 1u) ? out1 : out2);

    int h = (int)p.h;
    uint w = p.w;

    float prev_1 = 0.0f, prev_3 = 0.0f, prev_5 = 0.0f;
    float prev2_1 = 0.0f, prev2_3 = 0.0f, prev2_5 = 0.0f;

    // Fast unbranched interior when h >= 10, exact fallback for tiny scales (h < 10).
    if (h < 10) {
        for (int n = -4; n < h; ++n) {
            int top = n - 6;
            int bot = n + 4;
            float tv = (top >= 0) ? inp[(uint)top * w + col] : 0.0f;
            float bv = (bot < h)  ? inp[(uint)bot * w + col] : 0.0f;
            float sum = tv + bv;

            float o1 = fma(sum, p.mi1, -fma(prev_1, p.mp1, prev2_1));
            float o3 = fma(sum, p.mi3, -fma(prev_3, p.mp3, prev2_3));
            float o5 = fma(sum, p.mi5, -fma(prev_5, p.mp5, prev2_5));
            prev2_1 = prev_1; prev2_3 = prev_3; prev2_5 = prev_5;
            prev_1 = o1; prev_3 = o3; prev_5 = o5;
            if (n >= 0) outp[(uint)n * w + col] = o1 + o3 + o5;
        }
        return;
    }

    // Warmup: n = -4..0 -> bot = 0..4
    for (int r = 0; r < 4; ++r) {
        float sum = inp[(uint)r * w + col];
        float o1 = fma(sum, p.mi1, -fma(prev_1, p.mp1, prev2_1));
        float o3 = fma(sum, p.mi3, -fma(prev_3, p.mp3, prev2_3));
        float o5 = fma(sum, p.mi5, -fma(prev_5, p.mp5, prev2_5));
        prev2_1 = prev_1; prev2_3 = prev_3; prev2_5 = prev_5;
        prev_1 = o1; prev_3 = o3; prev_5 = o5;
    }
    // Top edge: n = 0..6 -> bot = 4..10
    for (int n = 0; n < 6; ++n) {
        float sum = inp[(uint)(n + 4) * w + col];
        float o1 = fma(sum, p.mi1, -fma(prev_1, p.mp1, prev2_1));
        float o3 = fma(sum, p.mi3, -fma(prev_3, p.mp3, prev2_3));
        float o5 = fma(sum, p.mi5, -fma(prev_5, p.mp5, prev2_5));
        prev2_1 = prev_1; prev2_3 = prev_3; prev2_5 = prev_5;
        prev_1 = o1; prev_3 = o3; prev_5 = o5;
        outp[(uint)n * w + col] = o1 + o3 + o5;
    }
    // Interior: n = 6..h-4 (branchless)
    for (int n = 6; n < h - 4; ++n) {
        float sum = inp[(uint)(n - 6) * w + col] + inp[(uint)(n + 4) * w + col];
        float o1 = fma(sum, p.mi1, -fma(prev_1, p.mp1, prev2_1));
        float o3 = fma(sum, p.mi3, -fma(prev_3, p.mp3, prev2_3));
        float o5 = fma(sum, p.mi5, -fma(prev_5, p.mp5, prev2_5));
        prev2_1 = prev_1; prev2_3 = prev_3; prev2_5 = prev_5;
        prev_1 = o1; prev_3 = o3; prev_5 = o5;
        outp[(uint)n * w + col] = o1 + o3 + o5;
    }
    // Bottom edge: n = h-4..h -> top = h-10..h-6
    for (int n = h - 4; n < h; ++n) {
        float sum = inp[(uint)(n - 6) * w + col];
        float o1 = fma(sum, p.mi1, -fma(prev_1, p.mp1, prev2_1));
        float o3 = fma(sum, p.mi3, -fma(prev_3, p.mp3, prev2_3));
        float o5 = fma(sum, p.mi5, -fma(prev_5, p.mp5, prev2_5));
        prev2_1 = prev_1; prev2_3 = prev_3; prev2_5 = prev_5;
        prev_1 = o1; prev_3 = o3; prev_5 = o5;
        outp[(uint)n * w + col] = o1 + o3 + o5;
    }
}

// Kahan compensated add for high-precision float accumulation.
inline void kahan_add(thread float &sum, thread float &comp, float val) {
    float y = val - comp;
    float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

// Kernel 4: Fused edge_diff_map reduction + in-place moment products (x*x, y*y, x*y).
// Dispatch: 64 threadgroups x 256 threads. Writes 4 floats per threadgroup to partials[out_offset + tg*4].
kernel void ssim2_edge_and_moments(
    device float               *x        [[buffer(0)]],
    device float               *y        [[buffer(1)]],
    device const float         *mx       [[buffer(2)]],
    device const float         *my       [[buffer(3)]],
    device float               *xy       [[buffer(4)]],
    device float               *partials [[buffer(5)]],
    constant Ssim2ReduceParams &p        [[buffer(6)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint ntg                             [[threadgroups_per_grid]])
{
    uint stride = ntg * 256u;
    uint idx = tgid * 256u + tid;

    float s0 = 0.0f, c0 = 0.0f;
    float s1 = 0.0f, c1 = 0.0f;
    float s2 = 0.0f, c2 = 0.0f;
    float s3 = 0.0f, c3 = 0.0f;

    bool do_edge = (p.need_edge != 0u);
    bool do_ssim = (p.need_ssim != 0u);

    for (uint i = idx; i < p.len; i += stride) {
        float u = x[i];
        float v = y[i];
        if (do_edge) {
            float a1 = fabs(u - mx[i]);
            float a2 = fabs(v - my[i]);
            // Exact identity: (1 + a2) / (1 + a1) - 1 == (a2 - a1) / (1 + a1)
            float d1 = (a2 - a1) / (1.0f + a1);
            float art = max(d1, 0.0f);
            float art2 = art * art;
            kahan_add(s0, c0, art);
            kahan_add(s1, c1, art2 * art2);
            float det = max(-d1, 0.0f);
            float det2 = det * det;
            kahan_add(s2, c2, det);
            kahan_add(s3, c3, det2 * det2);
        }
        if (do_ssim) {
            xy[i] = u * v;
            x[i]  = u * u;
            y[i]  = v * v;
        }
    }

    if (!do_edge) return;

    threadgroup float4 sh[256];
    sh[tid] = float4(s0, s1, s2, s3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 128u; offset > 0u; offset >>= 1u) {
        if (tid < offset) {
            sh[tid] += sh[tid + offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint out = p.out_offset + tgid * 4u;
        float4 res = sh[0];
        partials[out + 0u] = res.x;
        partials[out + 1u] = res.y;
        partials[out + 2u] = res.z;
        partials[out + 3u] = res.w;
    }
}

// Kernel 5: SSIM error map reduction.
// Dispatch: 64 threadgroups x 256 threads. Writes 2 floats per threadgroup to partials[out_offset + tg*2].
kernel void ssim2_ssim_reduce(
    device const float         *m1       [[buffer(0)]],
    device const float         *m2       [[buffer(1)]],
    device const float         *s11      [[buffer(2)]],
    device const float         *s22      [[buffer(3)]],
    device const float         *s12      [[buffer(4)]],
    device float               *partials [[buffer(5)]],
    constant Ssim2ReduceParams &p        [[buffer(6)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint ntg                             [[threadgroups_per_grid]])
{
    uint stride = ntg * 256u;
    uint idx = tgid * 256u + tid;

    float s0 = 0.0f, c0 = 0.0f;
    float s1 = 0.0f, c1 = 0.0f;

    for (uint i = idx; i < p.len; i += stride) {
        float mu1 = m1[i];
        float mu2 = m2[i];
        float mu11 = mu1 * mu1;
        float mu22 = mu2 * mu2;
        float mu12 = mu1 * mu2;
        float mu_diff = mu1 - mu2;

        float num_m = fma(mu_diff, -mu_diff, 1.0f);
        float num_s = fma(2.0f, s12[i] - mu12, SSIM_C2);
        float denom_s = (s11[i] - mu11) + (s22[i] - mu22) + SSIM_C2;
        float r = (num_m * num_s) / denom_s;
        float d = max(1.0f - r, 0.0f);
        float d2 = d * d;
        kahan_add(s0, c0, d);
        kahan_add(s1, c1, d2 * d2);
    }

    threadgroup float2 sh[256];
    sh[tid] = float2(s0, s1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 128u; offset > 0u; offset >>= 1u) {
        if (tid < offset) {
            sh[tid] += sh[tid + offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint out = p.out_offset + tgid * 2u;
        float2 res = sh[0];
        partials[out + 0u] = res.x;
        partials[out + 1u] = res.y;
    }
}
