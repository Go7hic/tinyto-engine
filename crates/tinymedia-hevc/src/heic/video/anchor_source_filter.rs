use super::*;

#[derive(Clone, Copy)]
pub(super) struct AnchorSourceFilter {
    pub(super) roles: u8,
    pub(super) luma_limit: u16,
    pub(super) chroma_limit: i16,
    pub(super) planes: u8,
}

impl AnchorSourceFilter {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<AnchorSourceFilter>, || {
            let raw = crate::preset::tuning_var("R180_ANCHOR_FILTER").ok()?;
            let mut fields = raw.split(',');
            Some(Self {
                roles: fields.next()?.parse::<u8>().ok()? & 6,
                luma_limit: fields.next()?.parse::<u16>().ok()?.clamp(1, 16),
                chroma_limit: fields.next()?.parse::<i16>().ok()?.clamp(1, 16),
                planes: fields.next()?.parse::<u8>().ok()? & 7,
            })
        })
    }

    pub(super) fn apply(
        self,
        [current, past, other]: [[&[u8]; 3]; 3],
        [width, height]: [usize; 2],
    ) -> [Option<Vec<u8>>; 3] {
        let mut output = std::array::from_fn(|plane| {
            (self.planes & (1 << plane) != 0).then(|| current[plane].to_vec())
        });
        let mut changed = [false; 3];
        let luma_limit = self.luma_limit * 4;
        let chroma_width = width / 2;
        for cy in 0..height / 2 {
            let luma_row = 2 * cy * width;
            for cx in 0..chroma_width {
                let start = luma_row + 2 * cx;
                let cells = [start, start + 1, start + width, start + width + 1];
                let mut luma_error = [0; 2];
                for at in cells {
                    luma_error[0] += u16::from(current[0][at].abs_diff(past[0][at]));
                    luma_error[1] += u16::from(current[0][at].abs_diff(other[0][at]));
                }
                if luma_error.into_iter().any(|error| error > luma_limit) {
                    continue;
                }
                if let Some(luma) = &mut output[0] {
                    for at in cells {
                        let old = current[0][at];
                        let new = stable_temporal_sample(
                            old,
                            past[0][at],
                            other[0][at],
                            self.luma_limit as i16,
                        );
                        luma[at] = new;
                        changed[0] |= old != new;
                    }
                }
                let chroma = cy * chroma_width + cx;
                for plane in 1..3 {
                    if let Some(samples) = &mut output[plane] {
                        let old = current[plane][chroma];
                        let new = stable_temporal_sample(
                            old,
                            past[plane][chroma],
                            other[plane][chroma],
                            self.chroma_limit,
                        );
                        samples[chroma] = new;
                        changed[plane] |= old != new;
                    }
                }
            }
        }
        for (samples, edited) in output.iter_mut().zip(changed) {
            if !edited {
                *samples = None;
            }
        }
        output
    }
}

pub(super) fn stable_temporal_sample(current: u8, past: u8, other: u8, limit: i16) -> u8 {
    let a = i16::from(past) - i16::from(current);
    let b = i16::from(other) - i16::from(current);
    if a.abs().max(b.abs()) > limit || (a - b).abs() > 1 || a * b <= 0 {
        return current;
    }
    let delta = a + b;
    let adjustment = delta.signum() * ((delta.abs() + 2) / 4);
    current.saturating_add_signed(adjustment as i8)
}

pub(super) fn anchor_source_planes(data: &[u8], lengths: [usize; 3]) -> [&[u8]; 3] {
    let (luma, chroma) = data.split_at(lengths[0]);
    let (cb, cr) = chroma.split_at(lengths[1]);
    [luma, cb, cr]
}
