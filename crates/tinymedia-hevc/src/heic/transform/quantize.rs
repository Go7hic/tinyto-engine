use super::*;


pub(super) struct CoeffPools {
    pub(super) n4: Vec<*mut std::mem::MaybeUninit<[[i32; 4]; 4]>>,
    pub(super) n8: Vec<*mut std::mem::MaybeUninit<[[i32; 8]; 8]>>,
    pub(super) n16: Vec<*mut std::mem::MaybeUninit<[[i32; 16]; 16]>>,
    pub(super) n32: Vec<*mut std::mem::MaybeUninit<[[i32; 32]; 32]>>,
}

impl CoeffPools {
    pub(super) const CAP_N4: usize = 128;
    pub(super) const CAP_N8: usize = 96;
    pub(super) const CAP_N16: usize = 48;
    pub(super) const CAP_N32: usize = 24;

    pub(super) const fn new() -> Self {
        Self {
            n4: Vec::new(),
            n8: Vec::new(),
            n16: Vec::new(),
            n32: Vec::new(),
        }
    }
}

impl Drop for CoeffPools {
    fn drop(&mut self) {
        for ptr in self.n4.drain(..) {
            // SAFETY: every cached pointer came from `Box::<MaybeUninit<[[i32; 4]; 4]>>::into_raw`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
        for ptr in self.n8.drain(..) {
            // SAFETY: every cached pointer came from `Box::<MaybeUninit<[[i32; 8]; 8]>>::into_raw`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
        for ptr in self.n16.drain(..) {
            // SAFETY: every cached pointer came from `Box::<MaybeUninit<[[i32; 16]; 16]>>::into_raw`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
        for ptr in self.n32.drain(..) {
            // SAFETY: every cached pointer came from `Box::<MaybeUninit<[[i32; 32]; 32]>>::into_raw`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

std::thread_local! {
    static COEFF_POOLS: std::cell::RefCell<CoeffPools> = const {
        std::cell::RefCell::new(CoeffPools::new())
    };
}

pub(in crate::heic) struct CoeffBuf<const N: usize>(pub(super) std::ptr::NonNull<[[i32; N]; N]>);

// SAFETY: `CoeffBuf<N>` uniquely owns an initialized `[[i32; N]; N]` buffer;
// moving or sharing across threads never touches the originating thread's TLS pool.
unsafe impl<const N: usize> Send for CoeffBuf<N> {}
unsafe impl<const N: usize> Sync for CoeffBuf<N> {}

impl<const N: usize> CoeffBuf<N> {
    #[inline]
    pub(super) fn alloc_raw() -> *mut [[i32; N]; N] {
        let pooled = COEFF_POOLS
            .try_with(|cell| {
                let mut pools = cell.try_borrow_mut().ok()?;
                match N {
                    4 => pools.n4.pop().map(|p| p.cast::<[[i32; N]; N]>()),
                    8 => pools.n8.pop().map(|p| p.cast::<[[i32; N]; N]>()),
                    16 => pools.n16.pop().map(|p| p.cast::<[[i32; N]; N]>()),
                    32 => pools.n32.pop().map(|p| p.cast::<[[i32; N]; N]>()),
                    _ => None,
                }
            })
            .ok()
            .flatten();
        pooled.unwrap_or_else(|| {
            Box::into_raw(Box::<[[i32; N]; N]>::new_uninit()).cast::<[[i32; N]; N]>()
        })
    }

    #[inline]
    pub(in crate::heic) fn new(value: [[i32; N]; N]) -> Self {
        let ptr = Self::alloc_raw();
        // SAFETY: `alloc_raw` returns a valid uniquely-owned `[[i32; N]; N]` allocation.
        unsafe {
            ptr.write(value);
            Self(std::ptr::NonNull::new_unchecked(ptr))
        }
    }

    #[inline]
    pub(in crate::heic) fn from_ref(src: &[[i32; N]; N]) -> Self {
        let ptr = Self::alloc_raw();
        // SAFETY: `src` and `ptr` are non-overlapping valid `[[i32; N]; N]` buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().cast::<i32>(), ptr.cast::<i32>(), N * N);
            Self(std::ptr::NonNull::new_unchecked(ptr))
        }
    }

    #[inline]
    pub(in crate::heic) unsafe fn from_slice_ptr(src: *const i32) -> Self {
        let ptr = Self::alloc_raw();
        // SAFETY: caller guarantees `src` points to `N * N` initialized `i32`s disjoint from `ptr`.
        unsafe {
            std::ptr::copy_nonoverlapping(src, ptr.cast::<i32>(), N * N);
            Self(std::ptr::NonNull::new_unchecked(ptr))
        }
    }

    #[inline]
    pub(in crate::heic) fn dc(value: i32) -> Self {
        let ptr = Self::alloc_raw();
        // SAFETY: all-zero bytes initialize `[[i32; N]; N]`, and `N >= 1` in all HEVC TUs.
        unsafe {
            std::ptr::write_bytes(ptr, 0, 1);
            if N > 0 {
                (*ptr)[0][0] = value;
            }
            Self(std::ptr::NonNull::new_unchecked(ptr))
        }
    }
}

impl<const N: usize> std::ops::Deref for CoeffBuf<N> {
    type Target = [[i32; N]; N];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        // SAFETY: `self.0` is always non-null, aligned, and initialized for the lifetime of `Self`.
        unsafe { self.0.as_ref() }
    }
}

impl<const N: usize> std::ops::DerefMut for CoeffBuf<N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `&mut self` guarantees exclusive access to the owned allocation.
        unsafe { self.0.as_mut() }
    }
}

impl<const N: usize> AsRef<[[i32; N]; N]> for CoeffBuf<N> {
    #[inline(always)]
    fn as_ref(&self) -> &[[i32; N]; N] {
        self
    }
}

impl<const N: usize> AsMut<[[i32; N]; N]> for CoeffBuf<N> {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [[i32; N]; N] {
        self
    }
}

impl<const N: usize> Clone for CoeffBuf<N> {
    #[inline]
    fn clone(&self) -> Self {
        Self::from_ref(self)
    }
}

impl<const N: usize> Drop for CoeffBuf<N> {
    #[inline]
    fn drop(&mut self) {
        let ptr = self.0.as_ptr();
        let recycled = COEFF_POOLS
            .try_with(|cell| {
                let Ok(mut pools) = cell.try_borrow_mut() else {
                    return false;
                };
                match N {
                    4 if pools.n4.len() < CoeffPools::CAP_N4 => {
                        pools.n4.push(ptr.cast());
                        true
                    }
                    8 if pools.n8.len() < CoeffPools::CAP_N8 => {
                        pools.n8.push(ptr.cast());
                        true
                    }
                    16 if pools.n16.len() < CoeffPools::CAP_N16 => {
                        pools.n16.push(ptr.cast());
                        true
                    }
                    32 if pools.n32.len() < CoeffPools::CAP_N32 => {
                        pools.n32.push(ptr.cast());
                        true
                    }
                    _ => false,
                }
            })
            .unwrap_or(false);
        if !recycled {
            // SAFETY: `ptr` came from `Box::<[[i32; N]; N]>::new_uninit`.
            unsafe {
                drop(Box::from_raw(
                    ptr.cast::<std::mem::MaybeUninit<[[i32; N]; N]>>(),
                ));
            }
        }
    }
}

#[cfg(test)]
#[test]
fn coeff_buf_pool_reuses_allocations_and_clones_cleanly() {
    assert_eq!(
        std::mem::size_of::<Option<CoeffBuf<16>>>(),
        std::mem::size_of::<usize>()
    );
    pub(super) fn check<const N: usize>(cap: usize) {
        let first = CoeffBuf::<N>::dc(42);
        assert_eq!(first[0][0], 42);
        assert_eq!(first[N - 1][N - 1], 0);
        let addr = first.as_ptr() as usize;
        let mut cloned = first.clone();
        assert_ne!(cloned.as_ptr() as usize, addr);
        assert_eq!(cloned[0][0], 42);
        cloned[0][0] = -7;
        assert_eq!(first[0][0], 42);
        drop(first);
        let reused = CoeffBuf::<N>::new([[9; N]; N]);
        assert_eq!(reused.as_ptr() as usize, addr);
        assert_eq!(reused[N - 1][N - 1], 9);
        drop(cloned);
        drop(reused);
        let batch: Vec<_> = (0..cap + 8)
            .map(|i| CoeffBuf::<N>::dc(i as i32))
            .collect();
        for (i, buf) in batch.iter().enumerate() {
            assert_eq!(buf[0][0], i as i32);
        }
        drop(batch);
    }
    check::<4>(CoeffPools::CAP_N4);
    check::<8>(CoeffPools::CAP_N8);
    check::<16>(CoeffPools::CAP_N16);
    check::<32>(CoeffPools::CAP_N32);
}

pub(in crate::heic) struct VariantSlot<const N: usize> {
    pub(super) present: bool,
    pub(super) buf: std::mem::MaybeUninit<[[i32; N]; N]>,
}

impl<const N: usize> VariantSlot<N> {
    #[inline(always)]
    pub(in crate::heic) const fn empty() -> Self {
        Self {
            present: false,
            buf: std::mem::MaybeUninit::uninit(),
        }
    }

    #[inline(always)]
    pub(in crate::heic) fn is_some(&self) -> bool {
        self.present
    }

    #[inline(always)]
    pub(in crate::heic) fn as_ref(&self) -> Option<&[[i32; N]; N]> {
        if self.present {
            // SAFETY: `self.present` is only set after `self.buf` is fully initialized.
            Some(unsafe { self.buf.assume_init_ref() })
        } else {
            None
        }
    }

    #[inline(always)]
    pub(in crate::heic) fn as_mut(&mut self) -> Option<&mut [[i32; N]; N]> {
        if self.present {
            // SAFETY: `self.present` is only set after `self.buf` is fully initialized.
            Some(unsafe { self.buf.assume_init_mut() })
        } else {
            None
        }
    }

    #[inline(always)]
    pub(in crate::heic) fn get_or_init_from(&mut self, src: &[[i32; N]; N]) -> &mut [[i32; N]; N] {
        if !self.present {
            // SAFETY: `src` is an initialized `[[i32; N]; N]` disjoint from `self.buf`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.buf.as_mut_ptr().cast::<[i32; N]>(),
                    N,
                );
            }
            self.present = true;
        }
        // SAFETY: initialized above or on a prior call.
        unsafe { self.buf.assume_init_mut() }
    }

    #[inline(always)]
    pub(in crate::heic) fn init_zero(&mut self) -> &mut [[i32; N]; N] {
        // SAFETY: all-zero bytes represent a valid `[[i32; N]; N]`.
        unsafe {
            std::ptr::write_bytes(self.buf.as_mut_ptr(), 0, 1);
            self.present = true;
            self.buf.assume_init_mut()
        }
    }

    #[inline(always)]
    pub(in crate::heic) fn set(&mut self, value: [[i32; N]; N]) {
        self.buf.write(value);
        self.present = true;
    }

    #[inline(always)]
    pub(in crate::heic) fn clear(&mut self) {
        self.present = false;
    }

    #[inline(always)]
    pub(in crate::heic) fn to_coeff_buf(&self) -> Option<CoeffBuf<N>> {
        self.as_ref().map(CoeffBuf::from_ref)
    }

    #[inline(always)]
    pub(in crate::heic) fn to_box(&self) -> Option<Box<[[i32; N]; N]>> {
        if !self.present {
            return None;
        }
        let mut boxed = Box::<[[i32; N]; N]>::new_uninit();
        // SAFETY: `self.present` guarantees `self.buf` is initialized.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.buf.as_ptr().cast::<[i32; N]>(),
                boxed.as_mut_ptr().cast::<[i32; N]>(),
                N,
            );
            Some(boxed.assume_init())
        }
    }
}

pub(in crate::heic) fn quantize_variants<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: crate::heic::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&crate::heic::residual::ResidualGroupSearch>,
    baseline: &mut [[i32; N]; N],
    prepared: Option<&[[i64; N]; N]>,
    temporal_ac_bias: Option<u16>,
) -> [Option<Box<[[i32; N]; N]>>; 8] {
    let mut slots = [const { VariantSlot::empty() }; 8];
    quantize_variants_into(
        residual, scale, options, kind, depth, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, group_search, None, baseline, prepared, temporal_ac_bias,
        &mut slots,
    );
    std::array::from_fn(|i| slots[i].to_box())
}

pub(in crate::heic) fn quantize_variants_into<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: crate::heic::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&crate::heic::residual::ResidualGroupSearch>,
    still_trellis: Option<(crate::heic::residual::LiveTrellis, bool)>,
    baseline: &mut [[i32; N]; N],
    prepared: Option<&[[i64; N]; N]>,
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    for slot in out.iter_mut() {
        slot.clear();
    }
    let step = 64 * N as i64 * i64::from(scale);
    let first = residual[0][0];
    if kind == Kind::Dct && residual.iter().flatten().all(|&sample| sample == first) {
        // AC basis rows sum to zero. A lone DC level also cannot hide a sign.
        baseline.fill([0; N]);
        let dc = i64::from(first) * 4096 * (N * N) as i64;
        baseline[0][0] = (((dc.abs() + step / 2) / step) * dc.signum()) as i32;
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
    if prepared.is_none() && depth == 8 && group_search.is_none() {
        let use_i32_dct = kind == Kind::Dct && matches!(N, 8 | 16 | 32) && fast_dct() == 2;
        #[cfg(r300_forward_four)]
        let use_i32_four = N == 4 && kind != Kind::Skip;
        #[cfg(not(r300_forward_four))]
        let use_i32_four = false;
        if use_i32_dct || use_i32_four {
            quantize_variants_i32_into(
                residual, scale, options, kind, rdoq, scan, ac, group,
                staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
                group_refinement, low_frequency, baseline, temporal_ac_bias, out,
            );
            return;
        }
    }
    if let Some(coefficients) = prepared {
        quantize_variants_i64_prepared_into(
            coefficients, scale, options, kind, depth, rdoq, scan, ac, group,
            staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
            group_refinement, low_frequency, group_search, still_trellis, baseline, temporal_ac_bias, out,
        );
    } else {
        quantize_variants_i64_unprepared_into(
            residual, scale, options, kind, depth, rdoq, scan, ac, group,
            staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
            group_refinement, low_frequency, group_search, still_trellis, baseline, temporal_ac_bias, out,
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
#[inline(never)]
pub(super) fn quantize_variants_i32_into<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    rdoq: bool,
    scan: crate::heic::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    let kind = if N == 4 { kind } else { Kind::Dct };
    let mut generated = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let transformed: &[[i32; N]; N] = if N == 4 {
        #[cfg(r300_forward_four)]
        {
            // SAFETY: N == 4, so [[i32; N]; N] and [[i32; 4]; 4] have identical layout.
            let block = unsafe { &*(residual as *const [[i32; N]; N] as *const [[i32; 4]; 4]) };
            let small = forward_neon::forward_four_i32(block, kind);
            // SAFETY: N == 4, writing [[i32; 4]; 4] initializes all N*N elements of generated.
            unsafe {
                generated.as_mut_ptr().cast::<[[i32; 4]; 4]>().write(small);
                generated.assume_init_ref()
            }
        }
        #[cfg(not(r300_forward_four))]
        {
            unreachable!("four-point i32 transform requires r300_forward_four")
        }
    } else {
        // SAFETY: caller guarantees N in {8, 16, 32}; forward_into_i32_ptr initializes all N*N elements.
        unsafe {
            forward_neon::forward_into_i32_ptr(residual, generated.as_mut_ptr().cast::<[i32; N]>());
            generated.assume_init_ref()
        }
    };
    quantize_variants_with_into::<i32, N>(
        transformed, scale, options, kind, 8, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, None, None, baseline, temporal_ac_bias, out,
    );
}

#[inline(never)]
pub(super) fn quantize_variants_i64_prepared_into<const N: usize>(
    transformed: &[[i64; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: crate::heic::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&crate::heic::residual::ResidualGroupSearch>,
    still_trellis: Option<(crate::heic::residual::LiveTrellis, bool)>,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    quantize_variants_with_into::<i64, N>(
        transformed, scale, options, kind, depth, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, group_search, still_trellis, baseline, temporal_ac_bias, out,
    );
}

#[inline(never)]
pub(super) fn quantize_variants_i64_unprepared_into<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: crate::heic::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&crate::heic::residual::ResidualGroupSearch>,
    still_trellis: Option<(crate::heic::residual::LiveTrellis, bool)>,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    let mut generated = std::mem::MaybeUninit::<[[i64; N]; N]>::uninit();
    let transformed: &[[i64; N]; N] = {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
        if kind == Kind::Dct && depth == 8 && matches!(N, 8 | 16 | 32) && fast_dct() == 2 {
            // SAFETY: forward_into_ptr initializes all N*N elements of generated.
            unsafe {
                forward_neon::forward_into_ptr(residual, generated.as_mut_ptr().cast::<[i64; N]>());
                generated.assume_init_ref()
            }
        } else {
            let buf = generated.write([[0; N]; N]);
            variant_transform(residual, buf, kind, depth);
            buf
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon)))]
        {
            let buf = generated.write([[0; N]; N]);
            variant_transform(residual, buf, kind, depth);
            buf
        }
    };
    quantize_variants_i64_prepared_into(
        transformed, scale, options, kind, depth, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, group_search, still_trellis, baseline, temporal_ac_bias, out,
    );
}

#[cfg(test)]
pub(super) fn quantize_variants_with<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: crate::heic::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&crate::heic::residual::ResidualGroupSearch>,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
) -> [Option<Box<[[i32; N]; N]>>; 8] {
    let mut slots = [const { VariantSlot::empty() }; 8];
    quantize_variants_with_into::<T, N>(
        transformed, scale, options, kind, depth, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, group_search, None, baseline, temporal_ac_bias, &mut slots,
    );
    std::array::from_fn(|i| slots[i].to_box())
}

#[inline(always)]
pub(super) fn quantize_variants_with_into<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: crate::heic::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&crate::heic::residual::ResidualGroupSearch>,
    still_trellis: Option<(crate::heic::residual::LiveTrellis, bool)>,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    let step = 64 * N as i64 * i64::from(scale);
    let exact_rounding = rdoq && fast_rdoq();
    let reciprocals = if cfg!(r149_reciprocal) { quant_reciprocals::<N>(scale) } else { None };
    let sparse_eight_projection = || {
        #[cfg(r356_residual_shapes)]
        {
            crate::preset::hot_tuning().sparse_eight_projection()
        }
        #[cfg(not(r356_residual_shapes))]
        {
            false
        }
    };
    let mut active_rows = [0u32; N];
    let sparse_projection = cfg!(r187_sparse_projection)
        && (N >= 16 || N == 8 && sparse_eight_projection())
        && kind == Kind::Dct && (ac != 0 || group != 0);
    let track_active = sparse_projection || (N >= 8 && kind == Kind::Dct);
    let step_unit = 4 * N as i64 * i64::from(scale);
    let factors = if N <= 4 { None } else { scaling.factors() };
    let scale_div = (N / 8).max(1);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands))]
    let bands = (depth == 8 && kind != Kind::Skip
        && (temporal_ac_bias.is_none() || temporal_ac_bias == Some(171))
        && matches!(N, 4 | 8 | 16 | 32) && quantization_bands::enabled())
        .then(|| quantization_bands::for_step(step, options.dead_zone || temporal_ac_bias.is_some(), rdoq))
        .flatten();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows))]
    // Four-point scaling is always flat, so all four AC thresholds
    // can use a single vector broadcast even on a non-flat picture.
    let vector_rows = bands.is_some() && (N == 4 || quantization_bands::vector_rows::enabled(N));
    let quantize_at = |v: usize, u: usize| -> i32 {
        let value = transformed[v][u].to_i64();
        let factor = match factors {
            Some(table) => table[v / scale_div][u / scale_div],
            None => 16,
        };
        let step = step_unit * i64::from(factor);
        let round = if u == 0 && v == 0 {
            step / 2
        } else if let Some(bias) = temporal_ac_bias {
            // This scope only increases the AC dead zone. Existing
            // quantizer masks remain conservative for this rounding.
            step / 512 * i64::from(bias)
        } else if options.dead_zone {
            step / 512 * 171
        } else {
            step / 2
        };
        let biased = value.abs() + round;
        if biased < step {
            return 0;
        }
        let magnitude = if cfg!(r300_level_one) && biased - step < step {
            1
        } else {
            reciprocals.filter(|_| factor >= 16)
                .map_or_else(|| biased / step, |(row, shift)| {
                    reciprocal_level(biased, step, row[usize::from(factor)], shift)
                })
        };
        let magnitude = if rdoq && magnitude > 0 && (u != 0 || v != 0) {
            if exact_rounding {
                choose_level_fast(value.abs(), magnitude, step)
            } else {
                choose_level(value.abs(), magnitude, step)
            }
        } else {
            magnitude
        };
        (magnitude * value.signum()) as i32
    };
    let quantized_block = {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows))]
        {
            if let Some(bands) = bands {
                if vector_rows {
                    T::classify_block(
                        transformed,
                        baseline,
                        bands,
                        scaling,
                        |v, row, single, mut retry| {
                            let mut active = single;
                            while retry != 0 {
                                let u = retry.trailing_zeros() as usize;
                                retry &= retry - 1;
                                let level = quantize_at(v, u);
                                row[u] = level;
                                if track_active && level != 0 {
                                    active |= 1 << u;
                                }
                            }
                            if track_active {
                                active_rows[v] = active;
                            }
                        },
                    );
                    true
                } else {
                    false
                }
            } else {
                false
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows)))]
        {
            false
        }
    };
    if !quantized_block {
        for (v, row) in baseline.iter_mut().enumerate() {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands))]
            if let Some(bands) = bands {
                // Each scaling row increases from left to right. DC has its own rounding.
                let first = if v == 0 { ((step + 1) / 2) as u64 }
                    else { u64::from(bands[usize::from(scaling.factor::<N>(0, v))].one) };
                let mut possible = T::possibly_nonzero(&transformed[v], first);
                let mut active = 0u32;
                row.fill(0);
                while possible != 0 {
                    let u = possible.trailing_zeros() as usize;
                    possible &= possible - 1;
                    if u == 0 && v == 0 {
                        let level = quantize_at(v, u);
                        row[u] = level;
                        if track_active && level != 0 {
                            active |= 1;
                        }
                        continue;
                    }
                    let factor = match factors {
                        Some(table) => table[v / scale_div][u / scale_div],
                        None => 16,
                    };
                    let bounds = bands[usize::from(factor)];
                    let value = transformed[v][u].to_i64();
                    let magnitude = value.unsigned_abs();
                    if magnitude >= u64::from(bounds.check_adjacent) {
                        let level = quantize_at(v, u);
                        row[u] = level;
                        if track_active && level != 0 {
                            active |= 1 << u;
                        }
                    } else if magnitude >= u64::from(bounds.one) {
                        row[u] = value.signum() as i32;
                        active |= 1 << u;
                    }
                }
                if track_active {
                    active_rows[v] = active;
                }
                continue;
            }
            let use_mask = matches!(N, 4 | 8 | 16 | 32) && kind != Kind::Skip;
            if use_mask && step > 0 {
                // Scaling factors are at least 16 and non-decreasing along each row.
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
                {
                    let threshold = quant_row_threshold::<N>(
                        step, scaling, v, options.dead_zone, rdoq, temporal_ac_bias,
                    );
                    let mut possible = T::possibly_nonzero(&transformed[v], threshold);
                    let mut active = 0u32;
                    row.fill(0);
                    while possible != 0 {
                        let u = possible.trailing_zeros() as usize;
                        possible &= possible - 1;
                        let level = quantize_at(v, u);
                        row[u] = level;
                        if track_active && level != 0 {
                            active |= 1 << u;
                        }
                    }
                    if track_active {
                        active_rows[v] = active;
                    }
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", r198_zero_rows, not(r222_sparse_quant)))]
                if matches!(N, 16 | 32) && kind == Kind::Dct
                    && T::row_is_below(&transformed[v], ((step + 1) / 2) as u64)
                {
                    row.fill(0);
                    continue;
                }
            }
            let mut active = 0u32;
            for (u, dst) in row.iter_mut().enumerate() {
                let level = quantize_at(v, u);
                *dst = level;
                if track_active && level != 0 {
                    active |= 1 << u;
                }
            }
            if track_active {
                active_rows[v] = active;
            }
        }
    }
    // With no AC coefficient, neither projection nor sign hiding can
    // change a 4x4 block. Keep optional group searches on the full path.
    let simple_four = N == 4 && group_search.is_none() && group_refinement.is_none();
    if (simple_four || N >= 8 && !(targeted && N == 8))
        && (if track_active {
            active_rows[0] & !1 == 0 && active_rows[1..].iter().all(|&row| row == 0)
        } else {
            baseline[0][1..].iter().chain(baseline[1..].iter().flatten()).all(|&level| level == 0)
        })
    {
        // Pruning leaves position zero alone, and this scan has no sign to hide.
        return;
    }
    let (occupied_groups, sign_groups) = if track_active {
        let mut occupied = 0u64;
        let mut eligible = 0u64;
        for (gy, rows) in active_rows.chunks_exact(4).enumerate() {
            let [r0, r1, r2, r3] = [rows[0], rows[1], rows[2], rows[3]];
            let active = r0 | r1 | r2 | r3;
            if active == 0 {
                continue;
            }
            for gx in 0..N / 4 {
                let s = 4 * gx;
                if (active >> s) & 15 != 0 {
                    let bit = 1u64 << (gy * (N / 4) + gx);
                    occupied |= bit;
                    if options.hide_signs {
                        let gmask = ((r0 >> s) & 15)
                            | (((r1 >> s) & 15) << 4)
                            | (((r2 >> s) & 15) << 8)
                            | (((r3 >> s) & 15) << 12);
                        // Sign hiding requires last - first >= 4, which is impossible with < 2 coefficients.
                        if gmask & (gmask - 1) != 0 {
                            eligible |= bit;
                        }
                    }
                }
            }
        }
        (Some(occupied), options.hide_signs.then_some(eligible))
    } else {
        (None, None)
    };
    let sign_mask = sign_groups.unwrap_or_else(|| u64::MAX >> (64 - (N / 4).pow(2)));
    let repair_signs = |levels: &mut [[i32; N]; N]| -> u64 {
        if sign_mask == 0 {
            0
        } else {
            T::hide_signs_in(transformed, levels, step, scan, scaling, sign_mask)
        }
    };
    let project_into = |ac, group, slot: &mut VariantSlot<N>| {
        slot.clear();
        if kind == Kind::Skip || ac == 0 && (group == 0 || N < 8) {
            return;
        }
        if ac != 0 {
            let mut try_coefficient = |v: usize, u: usize| {
                let level = baseline[v][u];
                if level == 0 || u + v == 0 {
                    return;
                }
                let magnitude = i64::from(level.unsigned_abs());
                let value = transformed[v][u].to_i64().abs();
                let step = step * i64::from(scaling.factor::<N>(u, v)) / 16;
                let corrected = value - magnitude * step;
                let saving = value.pow(2) - corrected.pow(2);
                // Preserve low-frequency structure. Higher coordinates can pay
                // a larger rate penalty for keeping weak detail.
                let weight = match u + v {
                    0..=2 => 1,
                    3..=5 => 2,
                    _ => 3,
                };
                let bits = 2 + i64::from(magnitude.ilog2());
                if saving <= step.pow(2) / 512 * ac * bits * weight {
                    slot.get_or_init_from(baseline)[v][u] = 0;
                }
            };
            for v in 0..N {
                if sparse_projection {
                    let mut active = active_rows[v];
                    while active != 0 {
                        let u = active.trailing_zeros() as usize;
                        try_coefficient(v, u);
                        active &= active - 1;
                    }
                } else {
                    for u in 0..N {
                        try_coefficient(v, u);
                    }
                }
            }
        }
        if group != 0 && N >= 8 {
            for &(gx, gy) in scan.groups(N / 4).iter().rev() {
                if gx + gy == 0 {
                    continue;
                }
                let [start_x, start_y] = [4 * gx, 4 * gy];
                // The AC pass only clears levels. An empty baseline group
                // stays empty until the sign repair after projection.
                if sparse_projection && active_rows[start_y..start_y + 4].iter()
                    .all(|&row| row >> start_x & 15 == 0)
                {
                    continue;
                }
                let levels = slot.as_ref().unwrap_or(baseline);
                let mut saving = 0i64;
                let mut bits = 0i64;
                for y in start_y..start_y + 4 {
                    for x in start_x..start_x + 4 {
                        let level = i64::from(levels[y][x]);
                        if level != 0 {
                            let value = transformed[y][x].to_i64();
                            let step = step * i64::from(scaling.factor::<N>(x, y)) / 16;
                            saving += value.pow(2) - (value - level * step).pow(2);
                            bits += 2 + i64::from(level.unsigned_abs().ilog2());
                        }
                    }
                }
                if bits != 0 && saving <= step.pow(2) / 256 * group * (bits + 3) {
                    let levels = slot.get_or_init_from(baseline);
                    for row in &mut levels[start_y..start_y + 4] {
                        row[start_x..start_x + 4].fill(0);
                    }
                }
            }
        }
        if let Some(levels) = slot.as_mut() {
            if options.hide_signs {
                repair_signs(levels);
            }
        }
    };
    let [trial, weaker, a, b, c, flat, empty, combined] = out;
    #[cfg(r350_joint_projection)]
    let proj_dirty = if depth == 8 && kind == Kind::Dct && matches!(N, 8 | 16 | 32)
        && ac >= 2 && group >= 2 && projection_variants::enabled(staged)
    {
        let active = sparse_projection.then_some(&active_rows);
        #[cfg(r355_reference_motion)]
        let dedup = staged && crate::preset::hot_tuning().project_dedup();
        #[cfg(not(r355_reference_motion))]
        let dedup = false;
        Some(if staged {
            T::project_with_dirty_dedup_into::<N, true>(
                baseline, transformed, step, scaling, active, ac, group, dedup, trial, weaker,
            )
        } else {
            T::project_with_dirty_dedup_into::<N, false>(
                baseline, transformed, step, scaling, active, ac, group, false, trial, weaker,
            )
        })
    } else {
        None
    };
    #[cfg(not(r350_joint_projection))]
    let proj_dirty: Option<[u64; 2]> = None;
    if proj_dirty.is_none() {
        project_into(ac, group, trial);
        if staged {
            project_into(ac / 2, group / 2, weaker);
        }
    }
    let targeted_groups = targeted && N == 8 && kind != Kind::Skip;
    let sign_hidden = (cfg!(r182_reuse_targeted_sign) && targeted_groups && options.hide_signs)
        .then(|| {
            let mut levels = *baseline;
            let changed = repair_signs(&mut levels);
            (levels, changed)
        });
    if targeted_groups {
        let base_src = sign_hidden.as_ref().map_or(&*baseline, |(l, _)| l);
        for (slot, (gx, gy)) in [(&mut *a, (1, 0)), (&mut *b, (0, 1)), (&mut *c, (1, 1))] {
            let group_rows = &baseline[gy * 4..gy * 4 + 4];
            if !group_rows.iter().any(|r| r[gx * 4..gx * 4 + 4].iter().any(|&l| l != 0)) {
                continue;
            }
            let candidate = slot.get_or_init_from(base_src);
            for row in &mut candidate[gy * 4..gy * 4 + 4] {
                row[gx * 4..gx * 4 + 4].fill(0);
            }
            if options.hide_signs && sign_hidden.is_none() {
                T::hide_signs_in(
                    transformed,
                    candidate,
                    step,
                    scan,
                    scaling,
                    u64::MAX >> (64 - (N / 4).pow(2)),
                );
            }
        }
    }
    if low_frequency != 0 && kind == Kind::Dct {
        compact_frequency_trials_into(
            baseline, transformed, step, scan, scaling, low_frequency,
            options.hide_signs, track_active.then_some(&active_rows), sign_mask,
            flat, empty,
        );
    } else if targeted && N == 8 && kind == Kind::Dct {
        let nz = baseline.iter().flatten().filter(|&&x| x != 0).count();
        if nz > 1 && baseline[0][0] != 0 {
            flat.init_zero()[0][0] = baseline[0][0];
        }
        if (1..=4).contains(&nz) {
            let _ = empty.init_zero();
        }
    }
    let mut a_delta = None;
    if suffix_rate > 0 && kind == Kind::Dct {
        a.clear();
        a_delta = trim_rate_suffix_into(
            transformed, baseline, scan, step, scaling, suffix_rate, occupied_groups, a,
        );
    }
    if N >= 16 && suffix_strength > 0 && kind == Kind::Dct {
        c.clear();
        if let Some(mut trimmed) = trim_scan_suffix(transformed, *baseline, scan, step, scaling, suffix_strength) {
            if options.hide_signs {
                repair_signs(&mut trimmed);
            }
            c.set(trimmed);
        }
    }
    let mut b_dirty = None;
    if shrink_rate > 0 && N >= 16 && kind == Kind::Dct {
        b.clear();
        let active = track_active.then_some(&active_rows);
        b_dirty = shrink_weak_levels_into(transformed, baseline, step, scaling, shrink_rate, active, b);
    }
    #[cfg(r364_joint_pruning)]
    if N >= 16 && suffix_rate > 0 && shrink_rate > 0 && joint_pruning_enabled(N) {
        if let (Some(tail), Some(weak)) = (a.as_ref(), b.as_ref()) {
            combine_pruning_into(tail, weak, track_active.then_some(&active_rows), combined);
        }
    }
    let baseline_changed = if let Some((levels, changed)) = sign_hidden {
        *baseline = levels;
        changed
    } else if options.hide_signs {
        repair_signs(baseline)
    } else {
        0
    };
    if options.hide_signs {
        let repair_delta = |levels: &mut [[i32; N]; N], dirty: u64, repair_mask: u64| {
            let mut inherit = baseline_changed & !dirty;
            let groups_per_row = N / 4;
            while inherit != 0 {
                let g = inherit.trailing_zeros() as usize;
                inherit &= inherit - 1;
                let gx = 4 * (g % groups_per_row);
                let gy = 4 * (g / groups_per_row);
                for dy in 0..4 {
                    levels[gy + dy][gx..gx + 4].copy_from_slice(&baseline[gy + dy][gx..gx + 4]);
                }
            }
            let repair_active = repair_mask & sign_mask;
            if repair_active != 0 {
                T::hide_signs_in(transformed, levels, step, scan, scaling, repair_active);
            }
        };
        if let Some(dirty) = proj_dirty {
            if let Some(levels) = trial.as_mut() {
                repair_delta(levels, dirty[0], dirty[0]);
            }
            if let Some(levels) = weaker.as_mut() {
                repair_delta(levels, dirty[1], dirty[1]);
            }
        }
        if let (Some(levels), Some((dirty, repair))) = (a.as_mut(), a_delta) {
            repair_delta(levels, dirty, repair);
        }
        if let (Some(levels), Some(dirty)) = (b.as_mut(), b_dirty) {
            repair_delta(levels, dirty, dirty);
        }
        if let Some(levels) = combined.as_mut() {
            repair_signs(levels);
        }
    }
    if let Some(refined) = group_refinement
        .filter(|(setting, _)| kind == Kind::Dct && N >= usize::from(setting.min_side))
        .and_then(|(setting, lambda)| {
            refine_residual_groups(transformed, baseline, step, scaling, scan,
                                   setting, lambda, options.hide_signs)
        })
    {
        b.set(refined);
        b_dirty = None;
    }
    let allow_group_search = match still_trellis {
        Some((_, true)) => kind != Kind::Skip,
        _ => kind == Kind::Dct && scan == Scan::Diagonal,
    };
    if let Some(refined) = group_search.filter(|_| allow_group_search)
        .and_then(|search| {
            T::run_group_search(
                transformed, search, baseline, step, scaling, scan, depth,
                still_trellis.map(|(policy, _)| policy),
            )
        })
    {
        b.set(refined);
        b_dirty = None;
    }
    let dirty: [Option<u64>; 8] = [
        proj_dirty.map(|d| d[0]),
        proj_dirty.map(|d| d[1]),
        a_delta.map(|(d, _)| d),
        b_dirty,
        None,
        None,
        None,
        None,
    ];
    let occ_valid = track_active && group_refinement.is_none() && group_search.is_none() && !targeted_groups;
    let occ = occupied_groups.unwrap_or(0);
    let compare_rows = if occ_valid {
        (0..N).rev().find(|&r| active_rows[r] != 0).map_or(0, |r| r + 1)
    } else {
        N
    };
    let matrices_equal = |x: &[[i32; N]; N], y: &[[i32; N]; N], dx: Option<u64>, dy: Option<u64>| -> bool {
        match (dx, dy) {
            (Some(mx), Some(my)) => {
                groups_equal_rev(x, y, mx ^ my) && groups_equal_rev(x, y, mx & my)
            }
            _ if occ_valid => groups_equal_rev(x, y, occ),
            _ => x[..compare_rows] == y[..compare_rows],
        }
    };
    if combined.as_ref().is_some_and(|levels| {
        a.as_ref().is_some_and(|al| matrices_equal(al, levels, dirty[2], None))
            || b.as_ref().is_some_and(|bl| matrices_equal(bl, levels, dirty[3], None))
    }) {
        combined.clear();
    }
    for (slot, &d) in out.iter_mut().zip(&dirty) {
        if slot.as_ref().is_some_and(|levels| matrices_equal(levels, baseline, d, Some(0))) {
            slot.clear();
        }
    }
    // Earlier unrestricted slots (0, 1, 2, 4) share the loosest guard. Any later
    // slot with identical levels cannot strictly beat their best_cost.
    for j in 1..out.len() {
        let Some(cand) = out[j].as_ref() else { continue; };
        let dj = dirty[j];
        let dup = (0..j).any(|i| {
            (matches!(i, 0 | 1 | 2 | 4) || (i == 5 && j == 6))
                && out[i].as_ref().is_some_and(|prev| matrices_equal(prev, cand, dirty[i], dj))
        });
        if dup {
            out[j].clear();
        }
    }
}

#[inline(always)]
pub(super) fn group_equal<const N: usize>(a: &[[i32; N]; N], b: &[[i32; N]; N], g: usize) -> bool {
    let groups_per_row = N / 4;
    let gx = 4 * (g % groups_per_row);
    let gy = 4 * (g / groups_per_row);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if gx + 4 <= N && gy + 4 <= N {
        use std::arch::aarch64::*;
        // SAFETY: `gx + 4 <= N` and `gy + 4 <= N`, so all four 4-lane loads stay in bounds.
        unsafe {
            let d0 = veorq_s32(
                vld1q_s32(a.get_unchecked(gy).as_ptr().add(gx)),
                vld1q_s32(b.get_unchecked(gy).as_ptr().add(gx)),
            );
            let d1 = veorq_s32(
                vld1q_s32(a.get_unchecked(gy + 1).as_ptr().add(gx)),
                vld1q_s32(b.get_unchecked(gy + 1).as_ptr().add(gx)),
            );
            let d2 = veorq_s32(
                vld1q_s32(a.get_unchecked(gy + 2).as_ptr().add(gx)),
                vld1q_s32(b.get_unchecked(gy + 2).as_ptr().add(gx)),
            );
            let d3 = veorq_s32(
                vld1q_s32(a.get_unchecked(gy + 3).as_ptr().add(gx)),
                vld1q_s32(b.get_unchecked(gy + 3).as_ptr().add(gx)),
            );
            let any = vreinterpretq_u64_s32(vorrq_s32(vorrq_s32(d0, d1), vorrq_s32(d2, d3)));
            return (vgetq_lane_u64::<0>(any) | vgetq_lane_u64::<1>(any)) == 0;
        }
    }
    a[gy][gx..gx + 4] == b[gy][gx..gx + 4]
        && a[gy + 1][gx..gx + 4] == b[gy + 1][gx..gx + 4]
        && a[gy + 2][gx..gx + 4] == b[gy + 2][gx..gx + 4]
        && a[gy + 3][gx..gx + 4] == b[gy + 3][gx..gx + 4]
}

#[inline(always)]
pub(super) fn groups_equal_rev<const N: usize>(a: &[[i32; N]; N], b: &[[i32; N]; N], mut mask: u64) -> bool {
    while mask != 0 {
        let g = (63 - mask.leading_zeros()) as usize;
        mask &= !(1u64 << g);
        if !group_equal(a, b, g) {
            return false;
        }
    }
    true
}

#[cfg(r364_joint_pruning)]
#[inline(always)]
pub(super) fn joint_pruning_enabled(side: usize) -> bool {
    crate::preset::hot_tuning().combine_levels_enabled(side)
}

#[cfg(r364_joint_pruning)]
pub(super) fn combine_pruning_into<const N: usize>(
    tail: &[[i32; N]; N],
    weak: &[[i32; N]; N],
    active_rows: Option<&[u32; N]>,
    out: &mut VariantSlot<N>,
) {
    out.clear();
    let mut differs_from_tail = false;
    if let Some(rows) = active_rows {
        for (y, &mask) in rows.iter().enumerate() {
            let mut m = mask;
            while m != 0 {
                let x = m.trailing_zeros() as usize;
                m &= m - 1;
                let tail_level = tail[y][x];
                let weak_level = weak[y][x];
                if tail_level == 0 {
                    if weak_level != 0 {
                        out.get_or_init_from(weak)[y][x] = 0;
                    }
                } else {
                    differs_from_tail |= weak_level != tail_level;
                }
            }
        }
    } else {
        for (y, (tail_row, weak_row)) in tail.iter().zip(weak).enumerate() {
            for (x, (&tail_level, &weak_level)) in tail_row.iter().zip(weak_row).enumerate() {
                if tail_level == 0 {
                    if weak_level != 0 {
                        out.get_or_init_from(weak)[y][x] = 0;
                    }
                } else {
                    differs_from_tail |= weak_level != tail_level;
                }
            }
        }
    }
    if !differs_from_tail {
        out.clear();
    }
}

#[cfg(all(test, r364_joint_pruning))]
pub(super) fn combine_pruning<const N: usize>(
    tail: &[[i32; N]; N], weak: &[[i32; N]; N],
) -> Option<Box<[[i32; N]; N]>> {
    let mut slot = VariantSlot::empty();
    combine_pruning_into(tail, weak, None, &mut slot);
    slot.to_box()
}

#[cfg(all(test, r364_joint_pruning))]
#[test]
fn combined_pruning_keeps_the_shorter_scan_and_reduces_earlier_levels() {
    let tail = [[7, 3], [0, 0]];
    let weak = [[7, 2], [0, -1]];
    assert_eq!(*combine_pruning(&tail, &weak).unwrap(), [[7, 2], [0, 0]]);
    assert!(combine_pruning(&tail, &tail).is_none());
    assert!(combine_pruning(&tail, &[[7, 3], [0, -1]]).is_none());
}

#[cfg(test)]
#[test]
fn reciprocal_quantizer_matches_boundary_divisions() {
    pub(super) fn check<const SIDE: usize>() {
        for qp in 0..=75 {
            let scale = [40, 45, 51, 57, 64, 72][qp % 6] << (qp / 6);
            let (row, shift) = quant_reciprocals::<SIDE>(scale).unwrap();
            for factor in 16..=255 {
                let step = 4 * SIDE as i64 * i64::from(scale) * factor as i64;
                for level in [1, 2, 3, 7, 16, 31, 100, 32767] {
                    for error in [-1, 0, 1, step / 2] {
                        let value = level * step + error;
                        assert_eq!(reciprocal_level(value, step, row[factor], shift), value / step);
                    }
                }
            }
        }
        assert!(quant_reciprocals::<SIDE>(31).is_none());
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}


#[inline(never)]
pub(super) fn compact_frequency_trials_into<T: TransformedCoeff, const N: usize>(
    baseline: &[[i32; N]; N],
    transformed: &[[T; N]; N],
    step: i64,
    scan: Scan,
    scaling: ScalingList,
    low_frequency: usize,
    sign_hiding: bool,
    active_rows: Option<&[u32; N]>,
    sign_mask: u64,
    out_flat: &mut VariantSlot<N>,
    out_dc: &mut VariantSlot<N>,
) {
    // The low-order trial preserves the block mean and the selected
    // low-frequency detail. Rate and reconstruction still decide.
    out_flat.clear();
    out_dc.clear();
    let removed = if let Some(rows) = active_rows {
        if low_frequency >= N {
            false
        } else {
            let hi_mask = u32::MAX << low_frequency;
            rows[..low_frequency].iter().any(|&m| m & hi_mask != 0)
                || rows[low_frequency..].iter().any(|&m| m != 0)
        }
    } else {
        baseline[..low_frequency].iter().flat_map(|row| &row[low_frequency..])
            .chain(baseline[low_frequency..].iter().flatten()).any(|&level| level != 0)
    };
    if removed {
        let flat = out_flat.init_zero();
        for (row, source) in flat[..low_frequency].iter_mut().zip(baseline) {
            row[..low_frequency].copy_from_slice(&source[..low_frequency]);
        }
        if sign_hiding {
            let low_groups = low_frequency.div_ceil(4);
            let groups_per_row = N / 4;
            let limit = low_groups.min(groups_per_row);
            let mut low_mask = 0u64;
            for gy in 0..limit {
                for gx in 0..limit {
                    low_mask |= 1u64 << (gy * groups_per_row + gx);
                }
            }
            let mask = low_mask & sign_mask;
            if mask != 0 {
                T::hide_signs_in(transformed, flat, step, scan, scaling, mask);
            }
        }
    }
    let compact = out_flat.as_ref().unwrap_or(baseline);
    if low_frequency > 1 && baseline[0][0] != 0 && compact[0][1..low_frequency].iter()
        .chain(compact[1..low_frequency].iter().flat_map(|row| &row[..low_frequency])).any(|&level| level != 0)
    {
        out_dc.init_zero()[0][0] = baseline[0][0];
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::heic) struct GroupRefinement {
    pub qp: u8,
    pub strength: u16,
    pub min_side: u8,
    pub alternatives: u8,
    pub modes: u8,
}

#[derive(Clone, Copy)]
pub(super) struct GroupChange {
    pub(super) origin: [usize; 2],
    pub(super) minus_one: u16,
    pub(super) clear: bool,
    pub(super) estimate: i64,
}

pub(super) fn refine_residual_groups<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N], baseline: &[[i32; N]; N], step: i64,
    scaling: ScalingList, scan: Scan, setting: GroupRefinement, lambda: i64, sign_hiding: bool,
) -> Option<[[i32; N]; N]> {
    let weight = (lambda * i64::from(setting.strength) / 100)
        .saturating_mul((4096 * N as i64).pow(2));
    let step_at = |x, y| step * i64::from(scaling.factor::<N>(x, y)) / 16;
    let points = scan.points();
    let mut shortlist: [Option<GroupChange>; 4] = [None; 4];
    let slots = usize::from(setting.alternatives).min(shortlist.len());
    let mut offer = |change: GroupChange| {
        if change.estimate <= 0 { return; }
        if let Some(slot) = shortlist[..slots].iter()
            .position(|entry| entry.is_none_or(|other| change.estimate > other.estimate)) {
            shortlist.copy_within(slot..slots - 1, slot + 1);
            shortlist[slot] = Some(change);
        }
    };
    for &(gx, gy) in scan.groups(N / 4) {
        let origin = [4 * gx, 4 * gy];
        if baseline[origin[1]..origin[1] + 4].iter()
            .all(|row| row[origin[0]..origin[0] + 4] == [0; 4])
        {
            continue;
        }
        let mut drop_distortion = 0;
        let mut drop_bits = 0;
        let mut mask = 0;
        let mut shrink_gain = 0;
        for (index, (dx, dy)) in points.into_iter().enumerate() {
            let (x, y) = (origin[0] + dx, origin[1] + dy);
            let magnitude = i64::from(baseline[y][x].unsigned_abs());
            if magnitude == 0 || x + y == 0 {
                continue;
            }
            let value = transformed[y][x].to_i64().abs();
            let step = step_at(x, y);
            let error = value - magnitude * step;
            drop_distortion += value.pow(2) - error.pow(2);
            drop_bits += 2 + i64::from(magnitude.ilog2());
            if setting.modes & 1 != 0 {
                let saved = if magnitude <= 2 { 2 } else { 1 };
                let difference = step * (2 * error + step);
                let gain = weight.saturating_mul(saved).saturating_sub(difference);
                if gain > 0 {
                    mask |= 1 << index;
                    shrink_gain += gain;
                }
            }
        }
        if mask != 0 {
            offer(GroupChange { origin, minus_one: mask, clear: false, estimate: shrink_gain });
        }
        if setting.modes & 2 != 0 && drop_bits != 0 && gx + gy != 0 {
            let estimate = weight.saturating_mul(drop_bits + 1).saturating_sub(drop_distortion);
            offer(GroupChange { origin, minus_one: 0, clear: true, estimate });
        }
    }
    shortlist[0]?;
    let start = ResidualContexts::new(setting.qp, sign_hiding, true);
    let bits = |levels: &[[i32; N]; N]| {
        let mut ctx = start;
        let mut counter = Cabac::counter(384);
        ctx.write_block(&mut counter, levels, true, scan, None, false);
        counter.rounded_bits(384)
    };
    let original_bits = bits(baseline);
    let mut best = None;
    let mut best_gain = 0;
    let mut evaluate = |changes: &[GroupChange]| {
        let mut levels = *baseline;
        for change in changes {
            let [left, top] = change.origin;
            for (index, (x, y)) in points.into_iter().enumerate() {
                let level = &mut levels[top + y][left + x];
                if change.clear { *level = 0; }
                else if change.minus_one & (1 << index) != 0 { *level -= level.signum(); }
            }
        }
        if sign_hiding {
            T::hide_signs_in(
                transformed,
                &mut levels,
                step,
                scan,
                scaling,
                u64::MAX >> (64 - (N / 4).pow(2)),
            );
        }
        let saved = original_bits - bits(&levels);
        if saved <= 0 { return; }
        let difference = changes.iter().flat_map(|change| {
            points.into_iter().map(|(dx, dy)| {
                let [left, top] = change.origin;
                let (x, y) = (left + dx, top + dy);
                let step = step_at(x, y);
                let wanted = transformed[y][x].to_i64();
                let before = wanted - i64::from(baseline[y][x]) * step;
                let after = wanted - i64::from(levels[y][x]) * step;
                after.pow(2) - before.pow(2)
            })
        }).sum::<i64>();
        let gain = weight.saturating_mul(saved).saturating_sub(difference);
        if gain > best_gain {
            best_gain = gain;
            best = Some(levels);
        }
    };
    let mut combined = [shortlist[0]?; 4];
    let mut count = 0;
    for change in shortlist.into_iter().flatten() {
        evaluate(std::slice::from_ref(&change));
        if !combined[..count].iter().any(|selected| selected.origin == change.origin) {
            combined[count] = change;
            count += 1;
        }
    }
    if count > 1 && setting.modes & 4 != 0 {
        evaluate(&combined[..count]);
    }
    best
}

pub(super) fn trim_scan_suffix<T: TransformedCoeff, const N: usize>(
transformed: &[[T; N]; N],
baseline: [[i32; N]; N],
scan: crate::heic::residual::Scan,
base_step: i64,
scaling: ScalingList,
strength: i64,
) -> Option<[[i32; N]; N]> {
let order = scan.groups(N / 4);
let mut distortion = 0i64;
let mut rate = 0i64;
let mut best = None;
let bit_weight = base_step.pow(2) / 512 * strength;
// A retained low-frequency group keeps DC available. Charge the
// distortion across the complete suffix for each candidate end.
for (index, &(gx, gy)) in order.iter().enumerate().skip(1).rev() {
    let mut nz = 0;
    let mut coordinate_cost = 0;
    for y in gy * 4..gy * 4 + 4 {
        for x in gx * 4..gx * 4 + 4 {
            let level = i64::from(baseline[y][x]);
            if level == 0 {
                continue;
            }
            let step = base_step * i64::from(scaling.factor::<N>(x, y)) / 16;
            let actual = transformed[y][x].to_i64();
            distortion += actual.pow(2) - (actual - level * step).pow(2);
            nz += 1;
            coordinate_cost += 2 + i64::from(level.unsigned_abs().ilog2());
        }
    }
    if nz == 0 {
        continue;
    }
    // The group flag and the last-position information put a fixed
    // cost on otherwise sparse groups. Candidate distortion is
    // evaluated again after inverse scaling and reconstruction.
    rate += coordinate_cost + 2;
    let gain = bit_weight * rate - distortion;
    if gain > best.map_or(0, |(gain, _)| gain) {
        best = Some((gain, index));
    }
}
let (_, last_removed_group) = best?;
let mut result = baseline;
for &(gx, gy) in &order[last_removed_group..] {
    for row in &mut result[gy * 4..gy * 4 + 4] {
        row[gx * 4..gx * 4 + 4].fill(0);
    }
}
Some(result)
}
