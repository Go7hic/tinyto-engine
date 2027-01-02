use super::{GAUSS_BIG_N, GAUSS_RADIUS, GaussianConsts};
use std::arch::aarch64::*;

#[derive(Clone, Copy)]
struct IirState4 {
    p1: float32x4_t,
    p3: float32x4_t,
    p5: float32x4_t,
    p2_1: float32x4_t,
    p2_3: float32x4_t,
    p2_5: float32x4_t,
}

impl IirState4 {
    #[inline(always)]
    #[allow(unused_unsafe)]
    unsafe fn zero() -> Self {
        unsafe {
            let z = vdupq_n_f32(0.0);
            Self {
                p1: z,
                p3: z,
                p5: z,
                p2_1: z,
                p2_3: z,
                p2_5: z,
            }
        }
    }

    #[inline(always)]
    #[allow(unused_unsafe)]
    unsafe fn step(
        &mut self,
        sum: float32x4_t,
        mi1: float32x4_t,
        mi3: float32x4_t,
        mi5: float32x4_t,
        mp1: float32x4_t,
        mp3: float32x4_t,
        mp5: float32x4_t,
    ) -> float32x4_t {
        unsafe {
            let mut o1 = vmulq_f32(sum, mi1);
            let mut o3 = vmulq_f32(sum, mi3);
            let mut o5 = vmulq_f32(sum, mi5);

            // MUL_PREV2_* is exactly -1.0_f32; (-1.0).mul_add(p2, o) == o - p2 bit-exact.
            o1 = vsubq_f32(o1, self.p2_1);
            o3 = vsubq_f32(o3, self.p2_3);
            o5 = vsubq_f32(o5, self.p2_5);
            self.p2_1 = self.p1;
            self.p2_3 = self.p3;
            self.p2_5 = self.p5;

            o1 = vfmaq_f32(o1, mp1, self.p1);
            o3 = vfmaq_f32(o3, mp3, self.p3);
            o5 = vfmaq_f32(o5, mp5, self.p5);
            self.p1 = o1;
            self.p3 = o3;
            self.p5 = o5;

            vaddq_f32(vaddq_f32(o1, o3), o5)
        }
    }
}

#[inline(always)]
#[allow(unused_unsafe)]
unsafe fn transpose4x4(
    r0: float32x4_t,
    r1: float32x4_t,
    r2: float32x4_t,
    r3: float32x4_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    unsafe {
        let t0 = vtrn1q_f32(r0, r1);
        let t1 = vtrn2q_f32(r0, r1);
        let t2 = vtrn1q_f32(r2, r3);
        let t3 = vtrn2q_f32(r2, r3);
        let c0 = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        ));
        let c1 = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        ));
        let c2 = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        ));
        let c3 = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        ));
        (c0, c1, c2, c3)
    }
}

#[inline(always)]
unsafe fn load_col4(
    p0: *const f32,
    p1: *const f32,
    p2: *const f32,
    p3: *const f32,
    x: usize,
) -> float32x4_t {
    unsafe {
        let arr = [*p0.add(x), *p1.add(x), *p2.add(x), *p3.add(x)];
        vld1q_f32(arr.as_ptr())
    }
}

#[inline(always)]
unsafe fn store_col4(
    p0: *mut f32,
    p1: *mut f32,
    p2: *mut f32,
    p3: *mut f32,
    x: usize,
    v: float32x4_t,
) {
    unsafe {
        let mut arr = [0.0f32; 4];
        vst1q_f32(arr.as_mut_ptr(), v);
        *p0.add(x) = arr[0];
        *p1.add(x) = arr[1];
        *p2.add(x) = arr[2];
        *p3.add(x) = arr[3];
    }
}

/// Process 8 rows simultaneously (2 interleaved 4-row IIR groups to hide FMA latency).
/// Preconditions: `width >= 2 * GAUSS_RADIUS`, `in_base` and `out_base` each point to
/// at least `8 * width` contiguous `f32` elements.
pub(super) unsafe fn horizontal_rows_8(
    in_base: *const f32,
    out_base: *mut f32,
    width: usize,
    c: &GaussianConsts,
) {
    debug_assert!(width >= 2 * GAUSS_RADIUS);
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mi1 = vdupq_n_f32(c.mul_in[0]);
        let mi3 = vdupq_n_f32(c.mul_in[1]);
        let mi5 = vdupq_n_f32(c.mul_in[2]);
        let mp1 = vdupq_n_f32(c.mul_prev[0]);
        let mp3 = vdupq_n_f32(c.mul_prev[1]);
        let mp5 = vdupq_n_f32(c.mul_prev[2]);

        let r0 = in_base;
        let r1 = in_base.add(width);
        let r2 = in_base.add(2 * width);
        let r3 = in_base.add(3 * width);
        let r4 = in_base.add(4 * width);
        let r5 = in_base.add(5 * width);
        let r6 = in_base.add(6 * width);
        let r7 = in_base.add(7 * width);

        let q0 = out_base;
        let q1 = out_base.add(width);
        let q2 = out_base.add(2 * width);
        let q3 = out_base.add(3 * width);
        let q4 = out_base.add(4 * width);
        let q5 = out_base.add(5 * width);
        let q6 = out_base.add(6 * width);
        let q7 = out_base.add(7 * width);

        let mut sa = IirState4::zero();
        let mut sb = IirState4::zero();

        // Warmup: n = -4..0 -> right = 0..4
        let (wa0, wa1, wa2, wa3) = transpose4x4(
            vaddq_f32(zero, vld1q_f32(r0)),
            vaddq_f32(zero, vld1q_f32(r1)),
            vaddq_f32(zero, vld1q_f32(r2)),
            vaddq_f32(zero, vld1q_f32(r3)),
        );
        let (wb0, wb1, wb2, wb3) = transpose4x4(
            vaddq_f32(zero, vld1q_f32(r4)),
            vaddq_f32(zero, vld1q_f32(r5)),
            vaddq_f32(zero, vld1q_f32(r6)),
            vaddq_f32(zero, vld1q_f32(r7)),
        );
        let _ = sa.step(wa0, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sb.step(wb0, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sa.step(wa1, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sb.step(wb1, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sa.step(wa2, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sb.step(wb2, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sa.step(wa3, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sb.step(wb3, mi1, mi3, mi5, mp1, mp3, mp5);

        // Left edge: n = 0..4 -> right = 4..8
        let (la0, la1, la2, la3) = transpose4x4(
            vaddq_f32(zero, vld1q_f32(r0.add(4))),
            vaddq_f32(zero, vld1q_f32(r1.add(4))),
            vaddq_f32(zero, vld1q_f32(r2.add(4))),
            vaddq_f32(zero, vld1q_f32(r3.add(4))),
        );
        let (lb0, lb1, lb2, lb3) = transpose4x4(
            vaddq_f32(zero, vld1q_f32(r4.add(4))),
            vaddq_f32(zero, vld1q_f32(r5.add(4))),
            vaddq_f32(zero, vld1q_f32(r6.add(4))),
            vaddq_f32(zero, vld1q_f32(r7.add(4))),
        );
        let oa0 = sa.step(la0, mi1, mi3, mi5, mp1, mp3, mp5);
        let ob0 = sb.step(lb0, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa1 = sa.step(la1, mi1, mi3, mi5, mp1, mp3, mp5);
        let ob1 = sb.step(lb1, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa2 = sa.step(la2, mi1, mi3, mi5, mp1, mp3, mp5);
        let ob2 = sb.step(lb2, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa3 = sa.step(la3, mi1, mi3, mi5, mp1, mp3, mp5);
        let ob3 = sb.step(lb3, mi1, mi3, mi5, mp1, mp3, mp5);
        let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
        let (or4, or5, or6, or7) = transpose4x4(ob0, ob1, ob2, ob3);
        vst1q_f32(q0, or0);
        vst1q_f32(q1, or1);
        vst1q_f32(q2, or2);
        vst1q_f32(q3, or3);
        vst1q_f32(q4, or4);
        vst1q_f32(q5, or5);
        vst1q_f32(q6, or6);
        vst1q_f32(q7, or7);

        // Left edge: n = 4, 5 -> right = 8, 9
        for n in 4..6usize {
            let s_a = vaddq_f32(zero, load_col4(r0, r1, r2, r3, n + 4));
            let s_b = vaddq_f32(zero, load_col4(r4, r5, r6, r7, n + 4));
            let o_a = sa.step(s_a, mi1, mi3, mi5, mp1, mp3, mp5);
            let o_b = sb.step(s_b, mi1, mi3, mi5, mp1, mp3, mp5);
            store_col4(q0, q1, q2, q3, n, o_a);
            store_col4(q4, q5, q6, q7, n, o_b);
        }

        // Interior: n = 6..width - 4 (4 columns per iteration, 0 branches)
        let mut n = 6usize;
        let interior_end = width - 4;
        while n + 4 <= interior_end {
            let (sa0, sa1, sa2, sa3) = transpose4x4(
                vaddq_f32(vld1q_f32(r0.add(n - 6)), vld1q_f32(r0.add(n + 4))),
                vaddq_f32(vld1q_f32(r1.add(n - 6)), vld1q_f32(r1.add(n + 4))),
                vaddq_f32(vld1q_f32(r2.add(n - 6)), vld1q_f32(r2.add(n + 4))),
                vaddq_f32(vld1q_f32(r3.add(n - 6)), vld1q_f32(r3.add(n + 4))),
            );
            let (sb0, sb1, sb2, sb3) = transpose4x4(
                vaddq_f32(vld1q_f32(r4.add(n - 6)), vld1q_f32(r4.add(n + 4))),
                vaddq_f32(vld1q_f32(r5.add(n - 6)), vld1q_f32(r5.add(n + 4))),
                vaddq_f32(vld1q_f32(r6.add(n - 6)), vld1q_f32(r6.add(n + 4))),
                vaddq_f32(vld1q_f32(r7.add(n - 6)), vld1q_f32(r7.add(n + 4))),
            );
            let oa0 = sa.step(sa0, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob0 = sb.step(sb0, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa1 = sa.step(sa1, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob1 = sb.step(sb1, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa2 = sa.step(sa2, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob2 = sb.step(sb2, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa3 = sa.step(sa3, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob3 = sb.step(sb3, mi1, mi3, mi5, mp1, mp3, mp5);
            let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
            let (or4, or5, or6, or7) = transpose4x4(ob0, ob1, ob2, ob3);
            vst1q_f32(q0.add(n), or0);
            vst1q_f32(q1.add(n), or1);
            vst1q_f32(q2.add(n), or2);
            vst1q_f32(q3.add(n), or3);
            vst1q_f32(q4.add(n), or4);
            vst1q_f32(q5.add(n), or5);
            vst1q_f32(q6.add(n), or6);
            vst1q_f32(q7.add(n), or7);
            n += 4;
        }
        while n < interior_end {
            let s_a = vaddq_f32(
                load_col4(r0, r1, r2, r3, n - 6),
                load_col4(r0, r1, r2, r3, n + 4),
            );
            let s_b = vaddq_f32(
                load_col4(r4, r5, r6, r7, n - 6),
                load_col4(r4, r5, r6, r7, n + 4),
            );
            let o_a = sa.step(s_a, mi1, mi3, mi5, mp1, mp3, mp5);
            let o_b = sb.step(s_b, mi1, mi3, mi5, mp1, mp3, mp5);
            store_col4(q0, q1, q2, q3, n, o_a);
            store_col4(q4, q5, q6, q7, n, o_b);
            n += 1;
        }

        // Right edge: n = width - 4..width -> left = width - 10..width - 6
        let tail_in = width - 10;
        let tail_out = width - 4;
        let (ta0, ta1, ta2, ta3) = transpose4x4(
            vaddq_f32(vld1q_f32(r0.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r1.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r2.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r3.add(tail_in)), zero),
        );
        let (tb0, tb1, tb2, tb3) = transpose4x4(
            vaddq_f32(vld1q_f32(r4.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r5.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r6.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r7.add(tail_in)), zero),
        );
        let oa0 = sa.step(ta0, mi1, mi3, mi5, mp1, mp3, mp5);
        let ob0 = sb.step(tb0, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa1 = sa.step(ta1, mi1, mi3, mi5, mp1, mp3, mp5);
        let ob1 = sb.step(tb1, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa2 = sa.step(ta2, mi1, mi3, mi5, mp1, mp3, mp5);
        let ob2 = sb.step(tb2, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa3 = sa.step(ta3, mi1, mi3, mi5, mp1, mp3, mp5);
        let ob3 = sb.step(tb3, mi1, mi3, mi5, mp1, mp3, mp5);
        let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
        let (or4, or5, or6, or7) = transpose4x4(ob0, ob1, ob2, ob3);
        vst1q_f32(q0.add(tail_out), or0);
        vst1q_f32(q1.add(tail_out), or1);
        vst1q_f32(q2.add(tail_out), or2);
        vst1q_f32(q3.add(tail_out), or3);
        vst1q_f32(q4.add(tail_out), or4);
        vst1q_f32(q5.add(tail_out), or5);
        vst1q_f32(q6.add(tail_out), or6);
        vst1q_f32(q7.add(tail_out), or7);
    }
}

/// Process 4 rows simultaneously.
/// Preconditions: `width >= 2 * GAUSS_RADIUS`, `in_base` and `out_base` each point to
/// at least `4 * width` contiguous `f32` elements.
pub(super) unsafe fn horizontal_rows_4(
    in_base: *const f32,
    out_base: *mut f32,
    width: usize,
    c: &GaussianConsts,
) {
    debug_assert!(width >= 2 * GAUSS_RADIUS);
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mi1 = vdupq_n_f32(c.mul_in[0]);
        let mi3 = vdupq_n_f32(c.mul_in[1]);
        let mi5 = vdupq_n_f32(c.mul_in[2]);
        let mp1 = vdupq_n_f32(c.mul_prev[0]);
        let mp3 = vdupq_n_f32(c.mul_prev[1]);
        let mp5 = vdupq_n_f32(c.mul_prev[2]);

        let r0 = in_base;
        let r1 = in_base.add(width);
        let r2 = in_base.add(2 * width);
        let r3 = in_base.add(3 * width);

        let q0 = out_base;
        let q1 = out_base.add(width);
        let q2 = out_base.add(2 * width);
        let q3 = out_base.add(3 * width);

        let mut sa = IirState4::zero();

        let (wa0, wa1, wa2, wa3) = transpose4x4(
            vaddq_f32(zero, vld1q_f32(r0)),
            vaddq_f32(zero, vld1q_f32(r1)),
            vaddq_f32(zero, vld1q_f32(r2)),
            vaddq_f32(zero, vld1q_f32(r3)),
        );
        let _ = sa.step(wa0, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sa.step(wa1, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sa.step(wa2, mi1, mi3, mi5, mp1, mp3, mp5);
        let _ = sa.step(wa3, mi1, mi3, mi5, mp1, mp3, mp5);

        let (la0, la1, la2, la3) = transpose4x4(
            vaddq_f32(zero, vld1q_f32(r0.add(4))),
            vaddq_f32(zero, vld1q_f32(r1.add(4))),
            vaddq_f32(zero, vld1q_f32(r2.add(4))),
            vaddq_f32(zero, vld1q_f32(r3.add(4))),
        );
        let oa0 = sa.step(la0, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa1 = sa.step(la1, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa2 = sa.step(la2, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa3 = sa.step(la3, mi1, mi3, mi5, mp1, mp3, mp5);
        let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
        vst1q_f32(q0, or0);
        vst1q_f32(q1, or1);
        vst1q_f32(q2, or2);
        vst1q_f32(q3, or3);

        for n in 4..6usize {
            let s_a = vaddq_f32(zero, load_col4(r0, r1, r2, r3, n + 4));
            let o_a = sa.step(s_a, mi1, mi3, mi5, mp1, mp3, mp5);
            store_col4(q0, q1, q2, q3, n, o_a);
        }

        let mut n = 6usize;
        let interior_end = width - 4;
        while n + 4 <= interior_end {
            let (sa0, sa1, sa2, sa3) = transpose4x4(
                vaddq_f32(vld1q_f32(r0.add(n - 6)), vld1q_f32(r0.add(n + 4))),
                vaddq_f32(vld1q_f32(r1.add(n - 6)), vld1q_f32(r1.add(n + 4))),
                vaddq_f32(vld1q_f32(r2.add(n - 6)), vld1q_f32(r2.add(n + 4))),
                vaddq_f32(vld1q_f32(r3.add(n - 6)), vld1q_f32(r3.add(n + 4))),
            );
            let oa0 = sa.step(sa0, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa1 = sa.step(sa1, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa2 = sa.step(sa2, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa3 = sa.step(sa3, mi1, mi3, mi5, mp1, mp3, mp5);
            let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
            vst1q_f32(q0.add(n), or0);
            vst1q_f32(q1.add(n), or1);
            vst1q_f32(q2.add(n), or2);
            vst1q_f32(q3.add(n), or3);
            n += 4;
        }
        while n < interior_end {
            let s_a = vaddq_f32(
                load_col4(r0, r1, r2, r3, n - 6),
                load_col4(r0, r1, r2, r3, n + 4),
            );
            let o_a = sa.step(s_a, mi1, mi3, mi5, mp1, mp3, mp5);
            store_col4(q0, q1, q2, q3, n, o_a);
            n += 1;
        }

        let tail_in = width - 10;
        let tail_out = width - 4;
        let (ta0, ta1, ta2, ta3) = transpose4x4(
            vaddq_f32(vld1q_f32(r0.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r1.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r2.add(tail_in)), zero),
            vaddq_f32(vld1q_f32(r3.add(tail_in)), zero),
        );
        let oa0 = sa.step(ta0, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa1 = sa.step(ta1, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa2 = sa.step(ta2, mi1, mi3, mi5, mp1, mp3, mp5);
        let oa3 = sa.step(ta3, mi1, mi3, mi5, mp1, mp3, mp5);
        let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
        vst1q_f32(q0.add(tail_out), or0);
        vst1q_f32(q1.add(tail_out), or1);
        vst1q_f32(q2.add(tail_out), or2);
        vst1q_f32(q3.add(tail_out), or3);
    }
}

/// Process `VECS * 4` contiguous columns vertically with zero heap allocations.
/// With `VECS <= 4` (16 columns), all 24 IIR state vectors + 2 packed coefficient
/// vectors + 4 temporaries fit inside AArch64's 32 NEON registers without stack spills.
/// Preconditions: `x + VECS * 4 <= width`, `input.len() == width * height`,
/// `output.len() == width * height`.
pub(super) unsafe fn vertical_strip<const VECS: usize>(
    input: &[f32],
    output: &mut [f32],
    x: usize,
    width: usize,
    height: usize,
    c: &GaussianConsts,
) {
    use std::arch::aarch64::{vdupq_laneq_f32, vfmaq_laneq_f32};

    debug_assert!(x + VECS * 4 <= width);
    debug_assert_eq!(input.len(), width * height);
    debug_assert_eq!(output.len(), width * height);
    unsafe {
        let c_in_arr = [c.mul_in[0], c.mul_in[1], c.mul_in[2], 0.0f32];
        let c_prev_arr = [c.vert_mul_prev[0], c.vert_mul_prev[1], c.vert_mul_prev[2], 0.0f32];
        let c_in = vld1q_f32(c_in_arr.as_ptr());
        let c_prev = vld1q_f32(c_prev_arr.as_ptr());
        let init_zero = vdupq_laneq_f32::<3>(c_in);

        let mut prev1 = [init_zero; VECS];
        let mut prev3 = [init_zero; VECS];
        let mut prev5 = [init_zero; VECS];
        let mut prev2_1 = [init_zero; VECS];
        let mut prev2_3 = [init_zero; VECS];
        let mut prev2_5 = [init_zero; VECS];

        let in_col = input.as_ptr().add(x);
        let out_col = output.as_mut_ptr().add(x);

        macro_rules! vstep {
            ($k:expr, $sum:expr) => {{
                let k = $k;
                let sum = $sum;
                let p1 = prev1[k];
                let p3 = prev3[k];
                let p5 = prev5[k];
                // Matches upstream vertical_pass exact FMA order:
                // out = sum.mul_add(VERT_MUL_IN, -(prev.mul_add(VERT_MUL_PREV, prev2)))
                let o1 = vfmaq_laneq_f32::<0>(
                    vnegq_f32(vfmaq_laneq_f32::<0>(prev2_1[k], p1, c_prev)),
                    sum,
                    c_in,
                );
                let o3 = vfmaq_laneq_f32::<1>(
                    vnegq_f32(vfmaq_laneq_f32::<1>(prev2_3[k], p3, c_prev)),
                    sum,
                    c_in,
                );
                let o5 = vfmaq_laneq_f32::<2>(
                    vnegq_f32(vfmaq_laneq_f32::<2>(prev2_5[k], p5, c_prev)),
                    sum,
                    c_in,
                );
                prev2_1[k] = p1;
                prev2_3[k] = p3;
                prev2_5[k] = p5;
                prev1[k] = o1;
                prev3[k] = o3;
                prev5[k] = o5;
                vaddq_f32(vaddq_f32(o1, o3), o5)
            }};
        }

        if height < 2 * GAUSS_RADIUS {
            let zero = vdupq_laneq_f32::<3>(c_in);
            let mut n = -GAUSS_BIG_N + 1;
            while n < height as isize {
                let top = n - GAUSS_BIG_N - 1;
                let bottom = n + GAUSS_BIG_N - 1;
                let has_top = top >= 0;
                let has_bot = bottom < height as isize;
                let top_ptr = if has_top {
                    in_col.add(top as usize * width)
                } else {
                    std::ptr::null()
                };
                let bot_ptr = if has_bot {
                    in_col.add(bottom as usize * width)
                } else {
                    std::ptr::null()
                };
                let out_ptr = if n >= 0 {
                    out_col.add(n as usize * width)
                } else {
                    std::ptr::null_mut()
                };
                for k in 0..VECS {
                    let tv = if has_top {
                        vld1q_f32(top_ptr.add(k * 4))
                    } else {
                        zero
                    };
                    let bv = if has_bot {
                        vld1q_f32(bot_ptr.add(k * 4))
                    } else {
                        zero
                    };
                    let out = vstep!(k, vaddq_f32(tv, bv));
                    if n >= 0 {
                        vst1q_f32(out_ptr.add(k * 4), out);
                    }
                }
                n += 1;
            }
            return;
        }

        // Warmup: n = -4..0 -> bottom = 0..4
        for r in 0..4usize {
            let zero = vdupq_laneq_f32::<3>(c_in);
            let bot_ptr = in_col.add(r * width);
            for k in 0..VECS {
                let _ = vstep!(k, vaddq_f32(zero, vld1q_f32(bot_ptr.add(k * 4))));
            }
        }
        // Top edge: n = 0..6 -> bottom = 4..10
        for n in 0..6usize {
            let zero = vdupq_laneq_f32::<3>(c_in);
            let bot_ptr = in_col.add((n + 4) * width);
            let out_ptr = out_col.add(n * width);
            for k in 0..VECS {
                let out = vstep!(k, vaddq_f32(zero, vld1q_f32(bot_ptr.add(k * 4))));
                vst1q_f32(out_ptr.add(k * 4), out);
            }
        }
        // Interior: n = 6..height - 4 (0 branches, <= 30 live NEON registers for VECS = 4)
        for n in 6..height - 4 {
            let top_ptr = in_col.add((n - 6) * width);
            let bot_ptr = in_col.add((n + 4) * width);
            let out_ptr = out_col.add(n * width);
            for k in 0..VECS {
                let sum = vaddq_f32(
                    vld1q_f32(top_ptr.add(k * 4)),
                    vld1q_f32(bot_ptr.add(k * 4)),
                );
                let out = vstep!(k, sum);
                vst1q_f32(out_ptr.add(k * 4), out);
            }
        }
        // Bottom edge: n = height - 4..height -> top = height - 10..height - 6
        for n in height - 4..height {
            let zero = vdupq_laneq_f32::<3>(c_in);
            let top_ptr = in_col.add((n - 6) * width);
            let out_ptr = out_col.add(n * width);
            for k in 0..VECS {
                let out = vstep!(k, vaddq_f32(vld1q_f32(top_ptr.add(k * 4)), zero));
                vst1q_f32(out_ptr.add(k * 4), out);
            }
        }
    }
}
