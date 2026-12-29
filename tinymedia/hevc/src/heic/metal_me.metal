#include <metal_stdlib>
using namespace metal;

struct MeParams {
    uint src_w;
    uint src_h;
    uint padded_w;
    uint padded_h;
    uint coarse_w;
    uint coarse_h;
    uint cols32;
    uint rows32;
    uint cols16;
    uint rows16;
    uint cols8;
    uint rows8;
    int  b_weight;
    int  num_refs;
    int  radius_px;
    int  _pad;
};

// Output layout per block: 8 x int16 = 16 bytes
// [mv0_x, mv0_y, mv1_x, mv1_y, comp0_x, comp0_y, comp1_x, comp1_y]
struct GpuMvBlock {
    short2 uni0;
    short2 uni1;
    short2 comp0;
    short2 comp1;
};

// Quarter-pel bilinear sample in [0..255], coordinates in quarter-pel units (x4, y4).
inline int sample_qpel(device const uchar *img, int x4, int y4, uint w, uint h, uint stride) {
    int ix = x4 >> 2;
    int iy = y4 >> 2;
    int fx = x4 & 3;
    int fy = y4 & 3;
    int cx0 = clamp(ix, 0, (int)w - 1);
    int cy0 = clamp(iy, 0, (int)h - 1);
    if (fx == 0 && fy == 0) {
        return (int)img[(uint)cy0 * stride + (uint)cx0];
    }
    int cx1 = clamp(ix + 1, 0, (int)w - 1);
    int cy1 = clamp(iy + 1, 0, (int)h - 1);
    int p00 = (int)img[(uint)cy0 * stride + (uint)cx0];
    int p10 = (int)img[(uint)cy0 * stride + (uint)cx1];
    int p01 = (int)img[(uint)cy1 * stride + (uint)cx0];
    int p11 = (int)img[(uint)cy1 * stride + (uint)cx1];
    int top = p00 * (4 - fx) + p10 * fx;
    int bot = p01 * (4 - fx) + p11 * fx;
    return (top * (4 - fy) + bot * fy + 8) >> 4;
}

inline uint mvd_penalty(int mx4, int my4) {
    return (uint)((abs(mx4) + abs(my4)) >> 1);
}

// Kernel 0: 4x4 box-filter downsample from full-res luma to coarse 1/4-scale proxy.
kernel void me_downsample_4x(
    device const uchar *src  [[buffer(0)]],
    device uchar       *dst  [[buffer(1)]],
    constant uint4     &dims [[buffer(2)]], // (src_w, src_h, src_stride, coarse_w)
    uint2 gid                [[thread_position_in_grid]])
{
    uint cw = dims.w;
    uint ch = dims.y / 4;
    if (gid.x >= cw || gid.y >= ch) return;
    uint sx = gid.x * 4;
    uint sy = gid.y * 4;
    uint stride = dims.z;
    uint sum = 0;
    for (uint dy = 0; dy < 4; ++dy) {
        uint row = (sy + dy) * stride + sx;
        sum += (uint)src[row] + (uint)src[row + 1] + (uint)src[row + 2] + (uint)src[row + 3];
    }
    dst[gid.y * cw + gid.x] = (uchar)((sum + 8) >> 4);
}

// Fast unweighted integer SAD for uni-prediction (HEVC uni-pred is always unweighted).
inline uint block_sad_int(
    device const uchar *src, uint src_w, uint src_h, uint src_stride,
    device const uchar *ref, uint ref_w, uint ref_h, uint ref_stride,
    int bx, int by, int dx, int dy, int side, int step_y)
{
    uint sad = 0;
    bool in_bounds = (bx + side <= (int)src_w) && (by + side <= (int)src_h)
                  && (bx + dx >= 0) && (by + dy >= 0)
                  && (bx + dx + side <= (int)ref_w) && (by + dy + side <= (int)ref_h);
    if (in_bounds) {
        for (int r = 0; r < side; r += step_y) {
            uint s_off = (uint)(by + r) * src_stride + (uint)bx;
            uint r_off = (uint)(by + dy + r) * ref_stride + (uint)(bx + dx);
            for (int c = 0; c < side; c += 4) {
                sad += (uint)abs((int)src[s_off + c + 0] - (int)ref[r_off + c + 0])
                     + (uint)abs((int)src[s_off + c + 1] - (int)ref[r_off + c + 1])
                     + (uint)abs((int)src[s_off + c + 2] - (int)ref[r_off + c + 2])
                     + (uint)abs((int)src[s_off + c + 3] - (int)ref[r_off + c + 3]);
            }
        }
    } else {
        for (int r = 0; r < side; r += step_y) {
            int sy = min(by + r, (int)src_h - 1);
            int ry = clamp(by + dy + r, 0, (int)ref_h - 1);
            uint s_row = (uint)sy * src_stride;
            uint r_row = (uint)ry * ref_stride;
            for (int c = 0; c < side; ++c) {
                int sx = min(bx + c, (int)src_w - 1);
                int rx = clamp(bx + dx + c, 0, (int)ref_w - 1);
                sad += (uint)abs((int)src[s_row + (uint)sx] - (int)ref[r_row + (uint)rx]);
            }
        }
    }
    return sad;
}

// Fast unweighted quarter-pel SAD for uni-prediction.
inline uint block_sad_qpel(
    device const uchar *src, uint src_w, uint src_h, uint src_stride,
    device const uchar *ref, uint ref_w, uint ref_h, uint ref_stride,
    int bx, int by, int mx4, int my4, int side, int step_y)
{
    if ((mx4 & 3) == 0 && (my4 & 3) == 0) {
        return block_sad_int(src, src_w, src_h, src_stride, ref, ref_w, ref_h, ref_stride,
                             bx, by, mx4 >> 2, my4 >> 2, side, step_y);
    }
    uint sad = 0;
    for (int r = 0; r < side; r += step_y) {
        int sy = min(by + r, (int)src_h - 1);
        uint s_row = (uint)sy * src_stride;
        int y4 = (by + r) * 4 + my4;
        for (int c = 0; c < side; ++c) {
            int sx = min(bx + c, (int)src_w - 1);
            int sv = (int)src[s_row + (uint)sx];
            int rv = sample_qpel(ref, (bx + c) * 4 + mx4, y4, ref_w, ref_h, ref_stride);
            sad += (uint)abs(sv - rv);
        }
    }
    return sad;
}

// Weighted bi-prediction quarter-pel SAD (w0 = b_weight, w1 = 16 - b_weight).
inline uint block_sad_bi_qpel(
    device const uchar *src, uint src_w, uint src_h, uint src_stride,
    device const uchar *ref0, device const uchar *ref1, uint ref_w, uint ref_h, uint ref_stride,
    int bx, int by, int2 mv0, int2 mv1, int side, int step_y, int w0)
{
    int w1 = 16 - w0;
    uint sad = 0;
    for (int r = 0; r < side; r += step_y) {
        int sy = min(by + r, (int)src_h - 1);
        uint s_row = (uint)sy * src_stride;
        int y4_0 = (by + r) * 4 + mv0.y;
        int y4_1 = (by + r) * 4 + mv1.y;
        for (int c = 0; c < side; ++c) {
            int sx = min(bx + c, (int)src_w - 1);
            int sv = (int)src[s_row + (uint)sx];
            int p0 = sample_qpel(ref0, (bx + c) * 4 + mv0.x, y4_0, ref_w, ref_h, ref_stride);
            int p1 = sample_qpel(ref1, (bx + c) * 4 + mv1.x, y4_1, ref_w, ref_h, ref_stride);
            int pred = (w0 * p0 + w1 * p1 + 8) >> 4;
            sad += (uint)abs(sv - pred);
        }
    }
    return sad;
}

// Kernel 1: Ultra-fast sub-millisecond 16x16 hierarchical ME (coarse +-radius + int/half/qpel + bi).
kernel void me_16x16_full(
    device const uchar *src       [[buffer(0)]],
    device const uchar *ref0      [[buffer(1)]],
    device const uchar *ref1      [[buffer(2)]],
    device const uchar *c_src     [[buffer(3)]],
    device const uchar *c_ref0    [[buffer(4)]],
    device const uchar *c_ref1    [[buffer(5)]],
    device GpuMvBlock  *out16     [[buffer(6)]],
    constant MeParams  &p         [[buffer(7)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    if (gid.x >= p.cols16 || gid.y >= p.rows16) return;
    int bx = (int)(gid.x * 16);
    int by = (int)(gid.y * 16);
    int cbx = (int)(gid.x * 4);
    int cby = (int)(gid.y * 4);
    int cw = (int)p.coarse_w;
    int ch = (int)p.coarse_h;
    int cr = min(max(p.radius_px / 4, 4), 16);
    int max_mv4 = p.radius_px * 4;

    short2 best_uni[2] = { short2(0, 0), short2(0, 0) };

    for (int list = 0; list < p.num_refs; ++list) {
        device const uchar *ref = (list == 0) ? ref0 : ref1;
        device const uchar *cref = (list == 0) ? c_ref0 : c_ref1;

        // Stage A: 2-level 4x-coarse search on 4x4 patch (stride-2 global scan + 3x3 polish = 3.7x faster).
        int2 cbest = int2(0, 0);
        uint cbest_cost = 0xffffffffu;
        if (cbx + 4 <= cw && cby + 4 <= ch) {
            uchar patch[16];
            for (int r = 0; r < 4; ++r) {
                uint off = (uint)(cby + r) * (uint)cw + (uint)cbx;
                patch[r * 4 + 0] = c_src[off + 0];
                patch[r * 4 + 1] = c_src[off + 1];
                patch[r * 4 + 2] = c_src[off + 2];
                patch[r * 4 + 3] = c_src[off + 3];
            }
            int min_dx = max(-cr, -cbx);
            int max_dx = min(cr, cw - 4 - cbx);
            int min_dy = max(-cr, -cby);
            int max_dy = min(cr, ch - 4 - cby);
            // Pass 1: Stride-1 exact scan inside +-4 coarse (+-16px full-res).
            int in_min_dx = max(min_dx, -4);
            int in_max_dx = min(max_dx, 4);
            int in_min_dy = max(min_dy, -4);
            int in_max_dy = min(max_dy, 4);
            for (int dy = in_min_dy; dy <= in_max_dy; ++dy) {
                for (int dx = in_min_dx; dx <= in_max_dx; ++dx) {
                    uint sad = (uint)(abs(dx) + abs(dy)) * 2u;
                    for (int r = 0; r < 4; ++r) {
                        uint roff = (uint)(cby + dy + r) * (uint)cw + (uint)(cbx + dx);
                        sad += (uint)abs((int)patch[r * 4 + 0] - (int)cref[roff + 0])
                             + (uint)abs((int)patch[r * 4 + 1] - (int)cref[roff + 1])
                             + (uint)abs((int)patch[r * 4 + 2] - (int)cref[roff + 2])
                             + (uint)abs((int)patch[r * 4 + 3] - (int)cref[roff + 3]);
                    }
                    if (sad < cbest_cost) {
                        cbest_cost = sad;
                        cbest = int2(dx, dy);
                    }
                }
            }
            // Pass 2: Stride-2 outer scan for large motion beyond +-16px.
            for (int dy = min_dy; dy <= max_dy; dy += 2) {
                for (int dx = min_dx; dx <= max_dx; dx += 2) {
                    if (dx >= -4 && dx <= 4 && dy >= -4 && dy <= 4) continue;
                    uint sad = (uint)(abs(dx) + abs(dy)) * 2u;
                    for (int r = 0; r < 4; ++r) {
                        uint roff = (uint)(cby + dy + r) * (uint)cw + (uint)(cbx + dx);
                        sad += (uint)abs((int)patch[r * 4 + 0] - (int)cref[roff + 0])
                             + (uint)abs((int)patch[r * 4 + 1] - (int)cref[roff + 1])
                             + (uint)abs((int)patch[r * 4 + 2] - (int)cref[roff + 2])
                             + (uint)abs((int)patch[r * 4 + 3] - (int)cref[roff + 3]);
                    }
                    if (sad < cbest_cost) {
                        cbest_cost = sad;
                        cbest = int2(dx, dy);
                    }
                }
            }
            // Pass 3: 3x3 1-step polish if outer stride-2 won.
            if (abs(cbest.x) > 4 || abs(cbest.y) > 4) {
                int2 cbase = cbest;
                for (int dy = -1; dy <= 1; ++dy) {
                    int cy = cbase.y + dy;
                    if (cy < min_dy || cy > max_dy) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        int cx = cbase.x + dx;
                        if (cx < min_dx || cx > max_dx) continue;
                        uint sad = (uint)(abs(cx) + abs(cy)) * 2u;
                        for (int r = 0; r < 4; ++r) {
                            uint roff = (uint)(cby + cy + r) * (uint)cw + (uint)(cbx + cx);
                            sad += (uint)abs((int)patch[r * 4 + 0] - (int)cref[roff + 0])
                                 + (uint)abs((int)patch[r * 4 + 1] - (int)cref[roff + 1])
                                 + (uint)abs((int)patch[r * 4 + 2] - (int)cref[roff + 2])
                                 + (uint)abs((int)patch[r * 4 + 3] - (int)cref[roff + 3]);
                        }
                        if (sad < cbest_cost) {
                            cbest_cost = sad;
                            cbest = int2(cx, cy);
                        }
                    }
                }
            }
        }

        // Stage B: Full-res unweighted integer SAD (step_y=2) around (0,0) & coarse winner (+-2 step 2 + 3x3).
        int2 best_i = int2(0, 0);
        uint best_cost = block_sad_int(src, p.src_w, p.src_h, p.src_w,
                                       ref, p.padded_w, p.padded_h, p.padded_w,
                                       bx, by, 0, 0, 16, 2);
        int2 seeds[2] = { int2(0, 0), cbest * 4 };
        int nseeds = (cbest.x == 0 && cbest.y == 0) ? 1 : 2;
        for (int s = 0; s < nseeds; ++s) {
            int2 ctr = seeds[s];
            for (int dy = -2; dy <= 2; dy += 2) {
                for (int dx = -2; dx <= 2; dx += 2) {
                    int rx = clamp(ctr.x + dx, -p.radius_px, p.radius_px);
                    int ry = clamp(ctr.y + dy, -p.radius_px, p.radius_px);
                    uint cost = block_sad_int(src, p.src_w, p.src_h, p.src_w,
                                              ref, p.padded_w, p.padded_h, p.padded_w,
                                              bx, by, rx, ry, 16, 2)
                              + mvd_penalty(rx * 4, ry * 4);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_i = int2(rx, ry);
                    }
                }
            }
        }
        // 1px integer polish around best_i (3x3).
        int2 ctr1 = best_i;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int rx = clamp(ctr1.x + dx, -p.radius_px, p.radius_px);
                int ry = clamp(ctr1.y + dy, -p.radius_px, p.radius_px);
                uint cost = block_sad_int(src, p.src_w, p.src_h, p.src_w,
                                          ref, p.padded_w, p.padded_h, p.padded_w,
                                          bx, by, rx, ry, 16, 2)
                          + mvd_penalty(rx * 4, ry * 4);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_i = int2(rx, ry);
                }
            }
        }

        // Stage C: Fast half-pel (step 2) + quarter-pel (step 1) 4-dir diamond polish.
        int2 best4 = best_i * 4;
        const int2 dia[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
        for (int step = 2; step >= 1; --step) {
            int2 base = best4;
            for (int d = 0; d < 4; ++d) {
                int2 cand = clamp(base + dia[d] * step, int2(-max_mv4), int2(max_mv4));
                uint cost = block_sad_qpel(src, p.src_w, p.src_h, p.src_w,
                                           ref, p.padded_w, p.padded_h, p.padded_w,
                                           bx, by, cand.x, cand.y, 16, 2)
                          + mvd_penalty(cand.x, cand.y);
                if (cost < best_cost) {
                    best_cost = cost;
                    best4 = cand;
                }
            }
        }
        best_uni[list] = short2(best4);
    }

    // Stage D: Fast bi-prediction joint half-pel polish (CPU completes exact 8-tap qpel).
    short2 comp0 = best_uni[0];
    short2 comp1 = best_uni[1];
    if (p.num_refs == 2) {
        int2 c0 = int2(comp0);
        int2 c1 = int2(comp1);
        uint best_bi = block_sad_bi_qpel(src, p.src_w, p.src_h, p.src_w,
                                         ref0, ref1, p.padded_w, p.padded_h, p.padded_w,
                                         bx, by, c0, c1, 16, 2, p.b_weight)
                     + mvd_penalty(c0.x, c0.y) + mvd_penalty(c1.x, c1.y);
        int2 pairs0[3] = { c0, int2(0, 0), int2(0, 0) };
        int2 pairs1[3] = { int2(0, 0), c1, int2(0, 0) };
        for (int k = 0; k < 3; ++k) {
            uint cost = block_sad_bi_qpel(src, p.src_w, p.src_h, p.src_w,
                                          ref0, ref1, p.padded_w, p.padded_h, p.padded_w,
                                          bx, by, pairs0[k], pairs1[k], 16, 2, p.b_weight)
                      + mvd_penalty(pairs0[k].x, pairs0[k].y) + mvd_penalty(pairs1[k].x, pairs1[k].y);
            if (cost < best_bi) {
                best_bi = cost;
                c0 = pairs0[k];
                c1 = pairs1[k];
            }
        }
        const int2 dia[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
        int2 b0 = c0;
        int2 b1 = c1;
        for (int d = 0; d < 4; ++d) {
            int2 v = dia[d] * 2;
            int2 t0 = clamp(b0 + v, int2(-max_mv4), int2(max_mv4));
            uint cost0 = block_sad_bi_qpel(src, p.src_w, p.src_h, p.src_w,
                                           ref0, ref1, p.padded_w, p.padded_h, p.padded_w,
                                           bx, by, t0, b1, 16, 2, p.b_weight)
                       + mvd_penalty(t0.x, t0.y) + mvd_penalty(b1.x, b1.y);
            if (cost0 < best_bi) { best_bi = cost0; c0 = t0; c1 = b1; }
            int2 t1 = clamp(b1 + v, int2(-max_mv4), int2(max_mv4));
            uint cost1 = block_sad_bi_qpel(src, p.src_w, p.src_h, p.src_w,
                                           ref0, ref1, p.padded_w, p.padded_h, p.padded_w,
                                           bx, by, b0, t1, 16, 2, p.b_weight)
                       + mvd_penalty(b0.x, b0.y) + mvd_penalty(t1.x, t1.y);
            if (cost1 < best_bi) { best_bi = cost1; c0 = b0; c1 = t1; }
        }
        comp0 = short2(c0);
        comp1 = short2(c1);
    }

    out16[gid.y * p.cols16 + gid.x] = GpuMvBlock { best_uni[0], best_uni[1], comp0, comp1 };
}

// Kernel 2: 32x32 refinement seeded from its 4 child 16x16 blocks + zero (step_y=4).
kernel void me_32x32_refine(
    device const uchar      *src   [[buffer(0)]],
    device const uchar      *ref0  [[buffer(1)]],
    device const uchar      *ref1  [[buffer(2)]],
    device const GpuMvBlock *in16  [[buffer(3)]],
    device GpuMvBlock       *out32 [[buffer(4)]],
    constant MeParams       &p     [[buffer(5)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    if (gid.x >= p.cols32 || gid.y >= p.rows32) return;
    int bx = (int)(gid.x * 32);
    int by = (int)(gid.y * 32);
    uint cx = gid.x * 2;
    uint cy = gid.y * 2;
    uint cx1 = min(cx + 1, p.cols16 - 1);
    uint cy1 = min(cy + 1, p.rows16 - 1);
    GpuMvBlock ch[4] = {
        in16[cy * p.cols16 + cx],
        in16[cy * p.cols16 + cx1],
        in16[cy1 * p.cols16 + cx],
        in16[cy1 * p.cols16 + cx1],
    };
    int max_mv4 = p.radius_px * 4;
    const int2 dia[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };

    short2 best_uni[2] = { short2(0, 0), short2(0, 0) };
    for (int list = 0; list < p.num_refs; ++list) {
        device const uchar *ref = (list == 0) ? ref0 : ref1;

        int2 best4 = int2(0, 0);
        uint best_cost = block_sad_int(src, p.src_w, p.src_h, p.src_w,
                                       ref, p.padded_w, p.padded_h, p.padded_w,
                                       bx, by, 0, 0, 32, 4);
        for (int k = 0; k < 4; ++k) {
            int2 cand = int2(list == 0 ? ch[k].uni0 : ch[k].uni1);
            if (cand.x == 0 && cand.y == 0) continue;
            uint cost = block_sad_qpel(src, p.src_w, p.src_h, p.src_w,
                                       ref, p.padded_w, p.padded_h, p.padded_w,
                                       bx, by, cand.x, cand.y, 32, 4)
                      + mvd_penalty(cand.x, cand.y);
            if (cost < best_cost) { best_cost = cost; best4 = cand; }
        }
        int2 base = best4;
        for (int d = 0; d < 4; ++d) {
            int2 cand = clamp(base + dia[d] * 2, int2(-max_mv4), int2(max_mv4));
            uint cost = block_sad_qpel(src, p.src_w, p.src_h, p.src_w,
                                       ref, p.padded_w, p.padded_h, p.padded_w,
                                       bx, by, cand.x, cand.y, 32, 4)
                      + mvd_penalty(cand.x, cand.y);
            if (cost < best_cost) { best_cost = cost; best4 = cand; }
        }
        best_uni[list] = short2(best4);
    }

    short2 comp0 = best_uni[0];
    short2 comp1 = best_uni[1];
    if (p.num_refs == 2) {
        int2 c0 = int2(comp0);
        int2 c1 = int2(comp1);
        uint best_bi = block_sad_bi_qpel(src, p.src_w, p.src_h, p.src_w,
                                         ref0, ref1, p.padded_w, p.padded_h, p.padded_w,
                                         bx, by, c0, c1, 32, 4, p.b_weight)
                     + mvd_penalty(c0.x, c0.y) + mvd_penalty(c1.x, c1.y);
        for (int k = 0; k < 4; ++k) {
            int2 t0 = int2(ch[k].comp0);
            int2 t1 = int2(ch[k].comp1);
            uint cost = block_sad_bi_qpel(src, p.src_w, p.src_h, p.src_w,
                                          ref0, ref1, p.padded_w, p.padded_h, p.padded_w,
                                          bx, by, t0, t1, 32, 4, p.b_weight)
                      + mvd_penalty(t0.x, t0.y) + mvd_penalty(t1.x, t1.y);
            if (cost < best_bi) { best_bi = cost; c0 = t0; c1 = t1; }
        }
        comp0 = short2(c0);
        comp1 = short2(c1);
    }
    out32[gid.y * p.cols32 + gid.x] = GpuMvBlock { best_uni[0], best_uni[1], comp0, comp1 };
}

// Kernel 3: Fast 8x8 refinement seeded from parent 16x16 + neighbor 16x16 blocks + zero (step_y=2).
kernel void me_8x8_refine(
    device const uchar      *src   [[buffer(0)]],
    device const uchar      *ref0  [[buffer(1)]],
    device const uchar      *ref1  [[buffer(2)]],
    device const GpuMvBlock *in16  [[buffer(3)]],
    device GpuMvBlock       *out8  [[buffer(4)]],
    constant MeParams       &p     [[buffer(5)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    if (gid.x >= p.cols8 || gid.y >= p.rows8) return;
    int bx = (int)(gid.x * 8);
    int by = (int)(gid.y * 8);
    uint px = min(gid.x >> 1, p.cols16 - 1);
    uint py = min(gid.y >> 1, p.rows16 - 1);
    uint nx = (gid.x & 1) ? min(px + 1, p.cols16 - 1) : (px > 0 ? px - 1 : 0);
    uint ny = (gid.y & 1) ? min(py + 1, p.rows16 - 1) : (py > 0 ? py - 1 : 0);
    GpuMvBlock seeds[3] = {
        in16[py * p.cols16 + px],
        in16[py * p.cols16 + nx],
        in16[ny * p.cols16 + px],
    };
    int max_mv4 = p.radius_px * 4;
    const int2 dia[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };

    short2 best_uni[2] = { short2(0, 0), short2(0, 0) };
    for (int list = 0; list < p.num_refs; ++list) {
        device const uchar *ref = (list == 0) ? ref0 : ref1;

        int2 best4 = int2(0, 0);
        uint best_cost = block_sad_int(src, p.src_w, p.src_h, p.src_w,
                                       ref, p.padded_w, p.padded_h, p.padded_w,
                                       bx, by, 0, 0, 8, 2);
        for (int k = 0; k < 3; ++k) {
            int2 cand = int2(list == 0 ? seeds[k].uni0 : seeds[k].uni1);
            if (cand.x == 0 && cand.y == 0) continue;
            uint cost = block_sad_qpel(src, p.src_w, p.src_h, p.src_w,
                                       ref, p.padded_w, p.padded_h, p.padded_w,
                                       bx, by, cand.x, cand.y, 8, 2)
                      + mvd_penalty(cand.x, cand.y);
            if (cost < best_cost) { best_cost = cost; best4 = cand; }
        }
        best_uni[list] = short2(best4);
    }

    short2 comp0 = best_uni[0];
    short2 comp1 = best_uni[1];
    if (p.num_refs == 2) {
        int2 c0 = int2(comp0);
        int2 c1 = int2(comp1);
        uint best_bi = block_sad_bi_qpel(src, p.src_w, p.src_h, p.src_w,
                                         ref0, ref1, p.padded_w, p.padded_h, p.padded_w,
                                         bx, by, c0, c1, 8, 2, p.b_weight)
                     + mvd_penalty(c0.x, c0.y) + mvd_penalty(c1.x, c1.y);
        int2 t0 = int2(seeds[0].comp0);
        int2 t1 = int2(seeds[0].comp1);
        uint cost = block_sad_bi_qpel(src, p.src_w, p.src_h, p.src_w,
                                      ref0, ref1, p.padded_w, p.padded_h, p.padded_w,
                                      bx, by, t0, t1, 8, 2, p.b_weight)
                  + mvd_penalty(t0.x, t0.y) + mvd_penalty(t1.x, t1.y);
        if (cost < best_bi) { c0 = t0; c1 = t1; }
        comp0 = short2(c0);
        comp1 = short2(c1);
    }
    out8[gid.y * p.cols8 + gid.x] = GpuMvBlock { best_uni[0], best_uni[1], comp0, comp1 };
}
