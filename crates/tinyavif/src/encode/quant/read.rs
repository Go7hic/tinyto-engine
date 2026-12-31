use super::{
    diagonal_scan, sign_context, CoefficientContext, Neighbor, Plane, QuantizedTile, TransformCdfs,
};
use crate::{
    encode::{
        angles, cfl, range::RangeReader, ChromaQuantizers, Coding, ColorFormat, PhotoMatrixLevel,
        Search, MIN_BLOCK,
    },
    DecodeError,
};

impl QuantizedTile {
    pub(in crate::encode) fn for_readback(
        width: usize,
        height: usize,
        vis_width: usize,
        vis_height: usize,
        index: u8,
        format: ColorFormat,
        chroma: ChromaQuantizers,
        matrix: [PhotoMatrixLevel; 2],
    ) -> Self {
        let mut tile = Self::new(width, height, index, format, Search::Baseline);
        let _ = (vis_width, vis_height);
        tile.mi_width = width;
        tile.mi_height = height;
        tile.chroma_quantizers = chroma;
        tile.matrix = matrix;
        tile.set_qindex_force(index);
        tile
    }

    pub(in crate::encode) fn read_alphas(&mut self, reader: &mut RangeReader<'_>) -> [i8; 2] {
        self.alpha_coder.read(reader)
    }

    pub(in crate::encode) fn read_transform(
        &mut self,
        reader: &mut RangeReader<'_>,
        position: [usize; 2],
        side: usize,
        coding: Coding,
        alphas: [i8; 2],
    ) -> Result<(), DecodeError> {
        match side {
            8 => self.read_square::<8, 64>(reader, position, coding, alphas),
            16 => self.read_square::<16, 256>(reader, position, coding, alphas),
            32 => self.read_square::<32, 1024>(reader, position, coding, alphas),
            _ => Err(DecodeError::Unsupported),
        }
    }

    fn read_square<const SIDE: usize, const COUNT: usize>(
        &mut self,
        reader: &mut RangeReader<'_>,
        [x, y]: [usize; 2],
        coding: Coding,
        alphas: [i8; 2],
    ) -> Result<(), DecodeError> {
        let luma = coding.luma as usize;
        let span = SIDE / MIN_BLOCK;
        let (at, contexts) = self.coefficient_contexts([x, y], span);
        let mut state = [Neighbor::default(); 3];
        let mut luma_ac = [0; COUNT];
        let count = if self.format.monochrome() { 1 } else { 3 };
        for (plane, context) in contexts[..count].iter().copied().enumerate() {
            let (mode, delta) = if plane == 0 {
                (coding.luma, coding.luma_angle_delta)
            } else {
                (coding.chroma, coding.chroma_angle_delta)
            };
            let (coefficients, tx_type) = if coding.skip {
                (
                    Plane {
                        coefficients: [0; COUNT],
                        end: 0,
                        cost: 0,
                    },
                    1u8,
                )
            } else {
                let (coefficients, neighbor, tx_type) = match SIDE {
                    8 => self.tx8.read::<SIDE, COUNT>(
                        reader,
                        plane,
                        context,
                        &mut self.dc_sign,
                        Some(&mut self.intra_transform8[luma]),
                    ),
                    16 => self.tx16.read::<SIDE, COUNT>(
                        reader,
                        plane,
                        context,
                        &mut self.dc_sign,
                        Some(&mut self.intra_transform16[luma]),
                    ),
                    32 => self.tx32.read::<SIDE, COUNT>(
                        reader,
                        plane,
                        context,
                        &mut self.dc_sign,
                        None,
                    ),
                    _ => unreachable!(),
                }?;
                state[plane] = neighbor;
                (coefficients, tx_type)
            };
            let refs = self.references_at::<SIDE>(plane, x, y, true);
            let angle_info = if delta == 0 {
                None
            } else {
                Some(angles::angle_params(mode, delta).ok_or(DecodeError::Unsupported)?)
            };
            let sample_max = self.sample_max;
            self.reconstruct_at::<SIDE, COUNT, true>(
                plane,
                [x, y],
                &coefficients,
                mode,
                tx_type,
                |i| {
                    if plane != 0 && alphas != [0; 2] {
                        cfl::predict(refs.dc, luma_ac[i], alphas[plane - 1], sample_max)
                    } else if let Some((angle, slope)) = angle_info {
                        refs.predict_angle(i, angle, slope)
                    } else {
                        refs.predict(mode, i)
                    }
                },
            );
            if plane == 0 && alphas != [0; 2] {
                luma_ac = self.luma_ac_at::<SIDE, COUNT>([x, y]);
            }
        }
        self.store_coefficient_contexts(at, span, state);
        Ok(())
    }

    pub(in crate::encode) fn into_pixels(self) -> Result<Vec<[u16; 3]>, DecodeError> {
        match self.pixels {
            super::Pixels::Ten(pixels) => Ok(pixels),
            super::Pixels::Eight(pixels) => {
                let mut expanded = Vec::new();
                expanded
                    .try_reserve_exact(pixels.len())
                    .map_err(|_| DecodeError::Allocation)?;
                expanded.extend(pixels.into_iter().map(|sample| sample.map(u16::from)));
                Ok(expanded)
            }
            super::Pixels::Local { .. } => unreachable!("readback uses full-frame pixels"),
        }
    }
}

impl<const EOB: usize, const EXTRA: usize> TransformCdfs<EOB, EXTRA> {
    fn read<const SIDE: usize, const COUNT: usize>(
        &mut self,
        reader: &mut RangeReader<'_>,
        plane: usize,
        context: CoefficientContext,
        dc_sign: &mut [[[u16; 3]; 3]; 2],
        intra_transform: Option<&mut [u16; 6]>,
    ) -> Result<(Plane<COUNT>, Neighbor, u8), DecodeError> {
        let ptype = usize::from(plane != 0);
        let skip_context = if ptype == 0 {
            0
        } else {
            1 + usize::from(context.nonzero_above) + usize::from(context.nonzero_left)
        };
        if reader.symbol(&mut self.skip[skip_context]) != 0 {
            return Ok((
                Plane {
                    coefficients: [0; COUNT],
                    end: 0,
                    cost: 0,
                },
                Neighbor::default(),
                1,
            ));
        }
        let tx_type = if plane == 0 {
            if let Some(cdf) = intra_transform {
                let sym = reader.symbol(cdf) as u8;
                if !(1..=4).contains(&sym) {
                    return Err(DecodeError::Unsupported);
                }
                sym
            } else {
                1
            }
        } else {
            1
        };
        let (coefficients, end, neighbor) = self
            .coefficients
            .read(
                reader,
                &const { diagonal_scan::<SIDE, COUNT>() },
                &mut dc_sign[ptype][sign_context(context.dc_sign)],
                ptype,
            )
            .ok_or(DecodeError::Bitstream)?;
        Ok((
            Plane {
                coefficients,
                end,
                cost: 0,
            },
            neighbor,
            tx_type,
        ))
    }
}
