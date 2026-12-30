//! Single-slice, intra-only HEVC Main picture encoding.

use super::{
    bits::Bits,
    cabac::{Cabac, Context},
    residual::ResidualContexts,
    transform, write_still, Color, Still, WriteError,
};

const BLOCK: usize = 16;
pub(super) const LEVEL: u8 = 123; // Main tier, level 4.1.
const PROFILE: [u8; 11] = [1, 0x40, 0, 0, 0, 0xb0, 0, 0, 0, 0, 0];
pub(super) const DEFAULT_COLOR: Color = Color {
    primaries: 1,
    transfer: 13,
    matrix: 1,
    full_range: false,
};

/// An opaque 8-bit 4:2:0 raster. Each plane is tightly packed in row order.
/// Width and height must be even. Chroma planes contain half as many rows
/// and columns as the luma plane.
pub struct Yuv420<'a> {
    pub width: u32,
    pub height: u32,
    pub y: &'a [u8],
    pub cb: &'a [u8],
    pub cr: &'a [u8],
    pub color: Option<Color>,
}

/// Picture-level HEVC tools for the fixed-block still encoder.
#[derive(Clone, Copy, Debug, Default)]
pub struct EncodeOptions {
    /// Filter block edges after intra reconstruction.
    pub deblock: bool,
    /// Use a wider zero bin when quantizing AC coefficients.
    pub dead_zone: bool,
    /// Infer the first coefficient's sign from level parity where possible.
    pub hide_signs: bool,
    /// Cb and Cr offsets from the luma QP, each in -12..=12.
    pub chroma_qp_offsets: [i8; 2],
}

/// Encode a HEIC still with 16 × 16 DC-predicted blocks and integer transform coefficients.
/// This is a lossy encoder for initial bitstream validation. QP ranges from 0 to 51.
pub fn encode_yuv420(image: Yuv420<'_>, qp: u8) -> Result<Vec<u8>, WriteError> {
    encode_yuv420_with_options(image, qp, EncodeOptions::default())
}

/// Encode a HEIC still with explicit picture-level tools and a QP from 0 to 51.
pub fn encode_yuv420_with_options(
    image: Yuv420<'_>,
    qp: u8,
    options: EncodeOptions,
) -> Result<Vec<u8>, WriteError> {
    let Yuv420 {
        width,
        height,
        y,
        cb,
        cr,
        color,
    } = image;
    let (padded_w, padded_h, color) = validate(
        width,
        height,
        [y.len(), cb.len(), cr.len()],
        qp,
        options,
        color,
        BLOCK,
    )?;
    let (w, h) = (width as usize, height as usize);
    let config = configuration(
        [w, h],
        [padded_w, padded_h],
        color,
        options,
        Syntax::default(),
    );
    let mut slice = slice_header(qp, false, false, false, 0, [0; 2], None);

    let mut cx = Contexts::new(qp, options.hide_signs);
    let mut coder = Cabac::new(&mut slice);
    let [cb_qp, cr_qp] = options
        .chroma_qp_offsets
        .map(|offset| chroma_qp((i16::from(qp) + i16::from(offset)).clamp(0, 57) as u8));
    let mut luma = Plane::<16>::new(y, w, h, qp, options);
    let mut blue = Plane::<8>::new(cb, w / 2, h / 2, cb_qp, options);
    let mut red = Plane::<8>::new(cr, w / 2, h / 2, cr_qp, options);

    for row in 0..padded_h / BLOCK {
        for col in 0..padded_w / BLOCK {
            let y = luma.block(col * 16, row * 16);
            let cb = blue.block(col * 8, row * 8);
            let cr = red.block(col * 8, row * 8);
            cx.block(&mut coder, y, cb, cr);
            coder.terminate((row + 1) * BLOCK == padded_h && (col + 1) * BLOCK == padded_w);
        }
    }
    coder.finish();
    finish_picture(slice, width, height, color, &config)
}

pub(super) fn validate(
    width: u32,
    height: u32,
    lengths: [usize; 3],
    qp: u8,
    options: EncodeOptions,
    color: Option<Color>,
    padding: usize,
) -> Result<(usize, usize, Color), WriteError> {
    if width == 0
        || height == 0
        || width & 1 != 0
        || height & 1 != 0
        || width > 4222
        || height > 4222
    {
        return Err(WriteError::Dimensions);
    }
    let (w, h) = (width as usize, height as usize);
    let (padded_w, padded_h) = (w.next_multiple_of(padding), h.next_multiple_of(padding));
    if padded_w * padded_h > 2_228_224 || padded_w.max(padded_h) > 4222 {
        return Err(WriteError::Dimensions);
    }
    if lengths != [w * h, w * h / 4, w * h / 4] {
        return Err(WriteError::Raster);
    }
    if qp > 51 {
        return Err(WriteError::Quantization);
    }
    if options
        .chroma_qp_offsets
        .iter()
        .any(|offset| !(-12..=12).contains(offset))
    {
        return Err(WriteError::ChromaOffset);
    }
    let color = color.unwrap_or(DEFAULT_COLOR);
    if [color.primaries, color.transfer, color.matrix]
        .into_iter()
        .any(|id| id > 255)
    {
        return Err(WriteError::Configuration);
    }
    Ok((padded_w, padded_h, color))
}

pub(super) const KEY_PPS: u32 = 4;

pub(super) fn key_chroma_offsets() -> Option<[i8; 2]> {
    crate::scoped_once!(Option<[i8; 2]>, || {
        let raw = crate::preset::tuning_var("R219_KEY_CHROMA").ok()?;
        let (cb, cr) = raw.split_once(',').expect("keyframe chroma offsets");
        Some([cb, cr].map(|value| {
            let offset = value.parse::<i8>().expect("keyframe chroma QP offset");
            assert!((-12..=12).contains(&offset));
            offset
        }))
    })
}

pub(super) fn slice_header_prefix(
    qp: u8,
    sao: bool,
    video: bool,
    chroma_sao: bool,
    pps: u32,
    deblock: [i8; 2],
    segment: Option<(usize, u32)>,
) -> Bits {
    let mut slice = Bits::default();
    slice.bit(segment.is_none_or(|(address, _)| address == 0)); // first_slice_segment_in_pic_flag
    slice.bit(false); // No other pictures to suppress from output.
    slice.unsigned(pps);
    if let Some((address, bits)) = segment.filter(|&(address, _)| address != 0) {
        slice.fixed(bits, address as u64);
    }
    slice.unsigned(2); // I slice.
    if sao {
        slice.bit(true); // Apply luma SAO.
        slice.bit(chroma_sao);
    }
    slice.signed(i32::from(qp) - 26);
    if video {
        slice.bit(deblock != [0; 2]);
        if deblock != [0; 2] {
            slice.bit(false); // Deblocking is enabled for this slice.
            slice.signed(i32::from(deblock[0]));
            slice.signed(i32::from(deblock[1]));
        }
    }
    slice
}

pub(super) fn finish_slice_header(slice: &mut Bits, video: bool, entry_points: Option<&[u32]>) {
    if video && super::adaptive::wpp_enabled() {
        if let Some(offsets) = entry_points.filter(|offsets| !offsets.is_empty()) {
            slice.unsigned(offsets.len() as u32);
            let max_offset = offsets.iter().copied().max().unwrap_or(0);
            let len = (u32::BITS - max_offset.leading_zeros()).max(1);
            slice.unsigned(len - 1);
            for &offset in offsets {
                slice.fixed(len, u64::from(offset));
            }
        } else {
            slice.unsigned(0);
        }
    }
    slice.align();
}

pub(super) fn slice_header(
    qp: u8,
    sao: bool,
    video: bool,
    chroma_sao: bool,
    pps: u32,
    deblock: [i8; 2],
    segment: Option<(usize, u32)>,
) -> Bits {
    let mut slice = slice_header_prefix(qp, sao, video, chroma_sao, pps, deblock, segment);
    finish_slice_header(&mut slice, video, None);
    slice
}

pub(super) fn finish_picture(
    slice: Bits,
    width: u32,
    height: u32,
    color: Color,
    config: &[u8],
) -> Result<Vec<u8>, WriteError> {
    let sample = idr_sample(slice)?;
    write_still(Still {
        width,
        height,
        color: Some(color),
        configuration: config,
        sample: &sample,
    })
}

pub(super) fn idr_sample(slice: Bits) -> Result<Vec<u8>, WriteError> {
    picture_sample(slice, 20) // IDR, no leading pictures.
}

pub(super) fn ebsp_bytes(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 64 + 4);
    let mut zeros = 0u8;
    for &byte in rbsp {
        if zeros == 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
    out
}

pub(super) fn picture_sample(slice: Bits, kind: u8) -> Result<Vec<u8>, WriteError> {
    let nal = slice.nal(kind);
    let length = u32::try_from(nal.len()).map_err(|_| WriteError::FileTooLarge)?;
    let mut sample = Vec::with_capacity(nal.len() + 4);
    sample.extend_from_slice(&length.to_be_bytes());
    sample.extend_from_slice(&nal);
    Ok(sample)
}

pub(super) fn picture_sample_wpp(
    mut header_prefix: Bits,
    substreams: &[Vec<u8>],
    kind: u8,
) -> Result<Vec<u8>, WriteError> {
    debug_assert!(!substreams.is_empty());
    let ebsp_rows: Vec<Vec<u8>> = substreams.iter().map(|rbsp| ebsp_bytes(rbsp)).collect();
    let offsets: Vec<u32> = ebsp_rows[..ebsp_rows.len() - 1]
        .iter()
        .map(|row| {
            debug_assert!(!row.is_empty());
            u32::try_from(row.len() - 1).map_err(|_| WriteError::FileTooLarge)
        })
        .collect::<Result<_, _>>()?;
    finish_slice_header(&mut header_prefix, true, Some(&offsets));
    let ebsp_header = ebsp_bytes(&header_prefix.bytes);
    let nal_len = 2 + ebsp_header.len() + ebsp_rows.iter().map(Vec::len).sum::<usize>();
    let length = u32::try_from(nal_len).map_err(|_| WriteError::FileTooLarge)?;
    let mut sample = Vec::with_capacity(nal_len + 4);
    sample.extend_from_slice(&length.to_be_bytes());
    sample.extend_from_slice(&[kind << 1, 1]);
    sample.extend_from_slice(&ebsp_header);
    for row in &ebsp_rows {
        sample.extend_from_slice(row);
    }
    Ok(sample)
}

fn profile_tier_level(bits: &mut Bits, profile: [u8; 11]) {
    for byte in profile {
        bits.fixed(8, u64::from(byte));
    }
    bits.fixed(8, u64::from(LEVEL));
}

pub(super) struct Syntax {
    pub depth: u8,
    pub ctu_log: u8,
    pub min_cu_log: u8,
    pub max_tu_log: u8,
    pub intra_transform_depth: u8,
    pub inter_transform_depth: u8,
    pub transform_skip: bool,
    pub adaptive_qp: bool,
    pub sao: bool,
    pub video: bool,
    pub unconstrained_pps: bool,
    pub reorder: u8,
    /// Whether B pictures also refer to the anchor before the past one, which stays decoded.
    pub older_reference: bool,
    pub p_chroma: [i8; 2],
    pub b_chroma: [i8; 2],
    pub p_slice_chroma: bool,
    pub b_slice_chroma: bool,
    pub scaling: transform::ScalingSet,
    pub strong_smooth: bool,
    pub deblock_offsets: [i8; 2],
    pub still_qp_group_depth: u32,
}

impl Default for Syntax {
    fn default() -> Self {
        Self {
            depth: 8,
            ctu_log: 4,
            min_cu_log: 4,
            max_tu_log: 4,
            intra_transform_depth: 0,
            inter_transform_depth: 0,
            transform_skip: false,
            adaptive_qp: false,
            sao: false,
            video: false,
            unconstrained_pps: false,
            reorder: 0,
            older_reference: false,
            p_chroma: [0; 2],
            b_chroma: [0; 2],
            p_slice_chroma: false,
            b_slice_chroma: false,
            scaling: Default::default(),
            strong_smooth: false,
            deblock_offsets: [0; 2],
            still_qp_group_depth: 0,
        }
    }
}

pub(super) const VIDEO_POC_BITS: u32 = 8;

/// The decoded pictures HEVC level 4.1 lets a decoder hold for pictures of `luma_samples`
/// (MaxDpbSize, with MaxLumaPs 2,228,224).
pub(crate) fn level_picture_slots(luma_samples: usize) -> u32 {
    const MAX_LUMA: usize = 2_228_224;
    if luma_samples <= MAX_LUMA >> 2 {
        16
    } else if luma_samples <= MAX_LUMA >> 1 {
        12
    } else if luma_samples <= MAX_LUMA * 3 >> 2 {
        8
    } else {
        6
    }
}

/// The decoded pictures a decoder holds at once: the current one, the two anchors around a B
/// group and one ancestor per reordering level, and the older anchor when B pictures refer to it.
pub(super) fn decoded_picture_slots(syntax: &Syntax) -> u32 {
    if syntax.reorder > 0 {
        3 + u32::from(syntax.reorder) + u32::from(syntax.older_reference)
    } else {
        1 + u32::from(syntax.video)
    }
}

pub(super) fn configuration(
    [w, h]: [usize; 2],
    [padded_w, padded_h]: [usize; 2],
    color: Color,
    options: EncodeOptions,
    syntax: Syntax,
) -> Vec<u8> {
    let mut profile = PROFILE;
    if syntax.depth == 10 {
        profile[0] = 2;
        profile[1] = 0x20;
    }
    let depth = syntax.depth - 8;
    let mut vps = Bits::default();
    vps.fixed(4, 0); // VPS id.
    vps.fixed(2, 3); // Base layer is internal and available.
    vps.fixed(9, 0); // A single layer and sublayer.
    vps.bit(true); // Temporal IDs are nested.
    vps.fixed(16, 0xffff);
    profile_tier_level(&mut vps, profile);
    vps.bit(false);
    vps.unsigned(decoded_picture_slots(&syntax) - 1);
    vps.unsigned(u32::from(syntax.reorder));
    vps.unsigned(0); // No additional latency.
    vps.fixed(6, 0); // Maximum layer identifier.
    vps.unsigned(0); // Only the base layer set.
    vps.fixed(2, 0); // No timing or extension.

    let mut sps = Bits::default();
    sps.fixed(7, 0); // VPS 0, one sublayer.
    sps.bit(true); // Temporal IDs are nested.
    profile_tier_level(&mut sps, profile);
    sps.unsigned(0); // SPS id.
    sps.unsigned(1); // 4:2:0.
    sps.unsigned(padded_w as u32);
    sps.unsigned(padded_h as u32);
    sps.bit(w != padded_w || h != padded_h);
    if w != padded_w || h != padded_h {
        sps.unsigned(0); // Left crop.
        sps.unsigned(((padded_w - w) / 2) as u32);
        sps.unsigned(0); // Top crop.
        sps.unsigned(((padded_h - h) / 2) as u32);
    }
    sps.unsigned(u32::from(depth)); // Luma bit depth minus 8.
    sps.unsigned(u32::from(depth)); // Chroma bit depth minus 8.
    sps.unsigned(if syntax.video { VIDEO_POC_BITS - 4 } else { 0 });
    sps.bit(false);
    sps.unsigned(decoded_picture_slots(&syntax) - 1);
    sps.unsigned(u32::from(syntax.reorder));
    sps.unsigned(0); // No additional latency.
    sps.unsigned(u32::from(syntax.min_cu_log - 3));
    sps.unsigned(u32::from(syntax.ctu_log - syntax.min_cu_log));
    sps.unsigned(0); // Minimum transform size is 4.
    sps.unsigned(u32::from(syntax.max_tu_log - 2));
    sps.unsigned(u32::from(syntax.inter_transform_depth));
    sps.unsigned(u32::from(syntax.intra_transform_depth));
    let key_scaling = syntax.video.then(|| syntax.scaling.key_luma_override()).flatten();
    let scaling_enabled = syntax.scaling.enabled() || key_scaling.is_some();
    sps.bit(scaling_enabled);
    if scaling_enabled {
        let explicit = !syntax.scaling.implicit_defaults();
        sps.bit(explicit);
        if explicit {
            write_scaling_lists(&mut sps, syntax.scaling);
        }
    }
    sps.bit(syntax.video && super::motion::asymmetric_partitions());
    sps.bit(syntax.sao);
    sps.bit(false); // No PCM.
    sps.unsigned(u32::from(syntax.video));
    if syntax.video {
        sps.unsigned(1); // One picture before this one.
        sps.unsigned(0); // No pictures after it.
        sps.unsigned(0); // The reference is one picture order count earlier.
        sps.bit(true);
    }
    sps.bit(false); // No long-term references.
    sps.bit(syntax.video && super::temporal_motion::TemporalMotionPolicy::get().is_some());
    sps.bit(syntax.strong_smooth || super::intra::strong_intra_smoothing());
    sps.bit(true); // VUI.
    sps.fixed(2, 0); // No aspect ratio or overscan fields.
    sps.bit(true); // Video signal information.
    sps.fixed(3, 5); // Unspecified video format.
    sps.bit(color.full_range);
    sps.bit(true); // Colour description.
    for id in [color.primaries, color.transfer, color.matrix] {
        sps.fixed(8, u64::from(id));
    }
    sps.bit(true);
    let chroma_location = u32::from(!syntax.video); // Left-sited video, centred stills.
    sps.unsigned(chroma_location);
    sps.unsigned(chroma_location);
    sps.fixed(7, 0); // Remaining VUI options and SPS extension.

    let pps = picture_parameters(options, &syntax, 0, syntax.video, None);
    let key_chroma = syntax.video.then(key_chroma_offsets).flatten();

    let mut out = vec![1];
    out.extend_from_slice(&profile);
    out.extend_from_slice(&[
        LEVEL,
        0xf0,
        0,
        0xfc,
        0xfd,
        0xf8 | depth,
        0xf8 | depth,
        0,
        0,
        0x0f,
        3,
    ]);
    for (kind, parameter_set) in [(32, vps), (33, sps), (34, pps)] {
        let nal = parameter_set.nal(kind);
        let second_pps = kind == 34 && syntax.unconstrained_pps;
        let b_pps = kind == 34 && syntax.reorder != 0;
        let leaf_pps = b_pps && super::adaptive::quantization_groups()
            .is_some_and(super::adaptive::QuantizationGroups::uses_leaf_parameter_set);
        let idr_pps = kind == 34 && (key_chroma.is_some() || key_scaling.is_some());
        let count = 1 + u8::from(second_pps) + u8::from(b_pps) + u8::from(leaf_pps) + u8::from(idr_pps);
        out.extend_from_slice(&[0x80 | kind, 0, count]);
        out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        out.extend_from_slice(&nal);
        if second_pps {
            let mut p_options = options;
            p_options.add_chroma_offsets(syntax.p_chroma);
            let nal = picture_parameters(p_options, &syntax, 1, false, None).nal(34);
            out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
            out.extend_from_slice(&nal);
        }
        if b_pps {
            let mut b_options = options;
            b_options.add_chroma_offsets(syntax.b_chroma);
            for id in 2..=2+u32::from(leaf_pps) {
                let nal = picture_parameters(b_options, &syntax, id, false, None).nal(34);
                out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
                out.extend_from_slice(&nal);
            }
        }
        if idr_pps {
            let mut key_options = options;
            if let Some(offsets) = key_chroma {
                key_options.chroma_qp_offsets = offsets;
            }
            let nal = picture_parameters(key_options, &syntax, KEY_PPS, true, key_scaling).nal(34);
            out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
            out.extend_from_slice(&nal);
        }
    }
    out
}

fn write_scaling_lists(bits: &mut Bits, scaling: transform::ScalingSet) {
    for size in 0..4 {
        let increment = if size == 3 { 3 } else { 1 };
        for matrix in (0..6).step_by(increment) {
            let list = scaling.matrix(matrix);
            if size == 0 || list.mix == 100 {
                bits.bit(false);
                bits.unsigned(0); // HEVC infers this list from its default.
                continue;
            }
            if let Some(previous) = (0..matrix).step_by(increment)
                .find(|&earlier| scaling.matrix(earlier) == list)
            {
                bits.bit(false);
                bits.unsigned(((matrix-previous)/increment) as u32);
                continue;
            }
            bits.bit(true);
            let mut last = if size >= 2 {
                bits.signed(8); // scaling_list_dc_coef_minus8 for factor 16.
                16
            } else { 8 };
            for diagonal in 0usize..15 {
                for x in diagonal.saturating_sub(7)..=diagonal.min(7) {
                    let factor = i32::from(list.factor::<8>(x, diagonal-x));
                    bits.signed(factor-last);
                    last = factor;
                }
            }
        }
    }
}

fn picture_parameters(
    options: EncodeOptions,
    syntax: &Syntax,
    id: u32,
    constrained_intra: bool,
    scaling: Option<transform::ScalingSet>,
) -> Bits {
    let b = matches!(id,2|3);
    let mut pps = Bits::default();
    pps.unsigned(id); // PPS id.
    pps.unsigned(0); // SPS id.
    pps.fixed(5, 0); // Independent slices without output flags or extra bits.
    pps.bit(options.hide_signs);
    pps.bit(b); // B slices use P CABAC context initializers.
    pps.unsigned(0); // Default L0 refs.
    pps.unsigned(0); // Default L1 refs.
    pps.signed(0); // Base QP is 26.
    pps.bit(constrained_intra);
    pps.bit(syntax.transform_skip);
    pps.bit(syntax.adaptive_qp);
    if syntax.adaptive_qp {
        let group_id = if id == KEY_PPS { 0 } else { id };
        let group_depth = if syntax.video {
            super::adaptive::quantization_groups()
                .filter(|policy| policy.applies(group_id))
                .map_or(0, super::adaptive::QuantizationGroups::depth)
        } else {
            syntax.still_qp_group_depth
        };
        pps.unsigned(group_depth + u32::from(syntax.ctu_log > 5));
    }
    pps.signed(i32::from(options.chroma_qp_offsets[0]));
    pps.signed(i32::from(options.chroma_qp_offsets[1]));
    pps.bit((id == 1 && syntax.p_slice_chroma) || (b && syntax.b_slice_chroma));
    pps.bit(false); // No weighted P prediction.
    pps.bit(b); // Weighted luma prediction is available in B slices.
    let wpp_bit = if syntax.video && super::adaptive::wpp_enabled() { 0b0010 } else { 0 };
    pps.fixed(4, wpp_bit); // No bypass, tiles, or cross-slice filter; optional WPP.
    pps.bit(true); // Deblocking controls present.
    pps.bit(syntax.video); // Repeat pictures can turn off deblocking.
    pps.bit(!options.deblock);
    if options.deblock {
        pps.signed(i32::from(syntax.deblock_offsets[0])); // Beta offset.
        pps.signed(i32::from(syntax.deblock_offsets[1])); // Tc offset.
    }
    pps.bit(scaling.is_some());
    if let Some(scaling) = scaling {
        write_scaling_lists(&mut pps, scaling);
    }
    pps.bit(b && super::video::low_delay_anchor_settings().is_some());
    pps.unsigned(0); // Parallel merge size 4.
    pps.fixed(2, 0); // No extensions.
    pps
}

pub(super) fn chroma_qp(qp: u8) -> u8 {
    match qp {
        0..=29 => qp,
        30..=43 => [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37][usize::from(qp - 30)],
        _ => qp - 6,
    }
}

struct Plane<'a, const N: usize> {
    source: &'a [u8],
    width: usize,
    height: usize,
    top: Vec<u8>,
    left: [u8; N],
    scale: i32,
    options: EncodeOptions,
}

impl<'a, const N: usize> Plane<'a, N> {
    fn new(source: &'a [u8], width: usize, height: usize, qp: u8, options: EncodeOptions) -> Self {
        let scale = [40, 45, 51, 57, 64, 72][usize::from(qp % 6)] << (qp / 6);
        Self {
            source,
            width,
            height,
            top: vec![128; width.next_multiple_of(N)],
            left: [128; N],
            scale,
            options,
        }
    }

    fn block(&mut self, x: usize, y: usize) -> [[i32; N]; N] {
        let top = &mut self.top[x..x + N];
        if x == 0 {
            self.left.fill(top[0]);
        }
        if y == 0 {
            top.fill(self.left[0]);
        }
        let sum: i32 = top.iter().chain(&self.left).map(|&v| i32::from(v)).sum();
        let dc = (sum + N as i32) / (2 * N as i32);
        let predicted = |dx: usize, dy: usize| {
            if N != 16 {
                return dc;
            }
            match (dx, dy) {
                (0, 0) => (i32::from(top[0]) + 2 * dc + i32::from(self.left[0]) + 2) >> 2,
                (_, 0) => (i32::from(top[dx]) + 3 * dc + 2) >> 2,
                (0, _) => (i32::from(self.left[dy]) + 3 * dc + 2) >> 2,
                _ => dc,
            }
        };
        let residual: [[i32; N]; N] = std::array::from_fn(|dy| {
            let row = (y + dy).min(self.height - 1) * self.width;
            std::array::from_fn(|dx| {
                let actual = i32::from(self.source[row + (x + dx).min(self.width - 1)]);
                actual - predicted(dx, dy)
            })
        });
        let coefficients = transform::quantize(residual, self.scale, self.options);
        let rows = transform::reconstruct::<N>(coefficients, self.scale);
        let sample = |dx, dy| {
            (predicted(dx, dy) + transform::sample::<N>(&rows[dy], dx)).clamp(0, 255) as u8
        };
        let bottom: [u8; N] = std::array::from_fn(|dx| sample(dx, N - 1));
        self.left = std::array::from_fn(|dy| sample(N - 1, dy));
        top.copy_from_slice(&bottom);
        coefficients
    }
}

struct Contexts {
    part: Context,
    luma_mode: Context,
    chroma_mode: Context,
    cbf_y: Context,
    cbf_c: Context,
    residuals: [ResidualContexts; 2],
}

impl Contexts {
    fn new(qp: u8, hide_signs: bool) -> Self {
        let init = |value| Context::new(value, qp);
        Self {
            part: init(184),
            luma_mode: init(184),
            chroma_mode: init(63),
            cbf_y: init(141),
            cbf_c: init(94),
            residuals: std::array::from_fn(|_| ResidualContexts::new(qp, hide_signs, false)),
        }
    }

    fn block(
        &mut self,
        cabac: &mut Cabac<'_>,
        y: [[i32; 16]; 16],
        cb: [[i32; 8]; 8],
        cr: [[i32; 8]; 8],
    ) {
        cabac.bin(&mut self.part, true); // 2Nx2N.
        cabac.bin(&mut self.luma_mode, true);
        cabac.bypass(true);
        cabac.bypass(false); // MPM index 1 selects DC when both neighbours are DC.
        cabac.bin(&mut self.chroma_mode, false); // Chroma uses the luma mode.
        cabac.bin(&mut self.cbf_c, cb.iter().flatten().any(|&v| v != 0));
        cabac.bin(&mut self.cbf_c, cr.iter().flatten().any(|&v| v != 0));
        cabac.bin(&mut self.cbf_y, y.iter().flatten().any(|&v| v != 0));
        self.residuals[0].write(cabac, y);
        self.residuals[1].write(cabac, cb);
        self.residuals[1].write(cabac, cr);
    }
}

impl EncodeOptions {
    pub(super) fn add_chroma_offsets(&mut self, offsets: [i8; 2]) {
        for (qp, offset) in self.chroma_qp_offsets.iter_mut().zip(offsets) {
            *qp = (*qp + offset).clamp(-12, 12);
        }
    }
}
