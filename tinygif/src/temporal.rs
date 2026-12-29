//! An alternative exact input for animations dominated by low-amplitude frame-to-frame noise.
//! Each pixel's contiguous, perceptually stable run is represented by one colour already seen
//! in that run. Genuine changes and the binary transparency mask stay at their original times.
//! The original animation remains the judge's reference, so this candidate is kept only if the
//! independent quality gate accepts it.

use crate::analysis::{Analysis, MOTION_MATERIAL};
use crate::animation::{Animation, Px};
use crate::percept;
use crate::Error;

/// Returns None if no pixel changed. The run representative is the observed colour nearest to
/// the run's RGB mean; unlike a channel-by-channel median it never invents a new palette entry.
pub(crate) fn stable_runs(
    source: &Animation,
    analysis: &Analysis,
) -> Result<Option<Animation>, Error> {
    let (width, height) = source.canvas();
    let pixels = usize::from(width) * usize::from(height);
    let frames = source.frame_count();
    let mut mapped = (0..frames)
        .map(|t| source.frame(t).expect("in range").0.to_vec())
        .collect::<Vec<_>>();
    let mut stable = vec![vec![false; pixels]; frames];
    let mut changed = false;
    for p in 0..pixels {
        let mut start = 0;
        while start < frames {
            let anchor = analysis.ids[start][p] as usize;
            let mut end = start + 1;
            if anchor != 0 {
                while end < frames {
                    let id = analysis.ids[end][p] as usize;
                    if id == 0
                        || percept::distance2(analysis.lab[anchor], analysis.lab[id])
                            > MOTION_MATERIAL
                    {
                        break;
                    }
                    end += 1;
                }
            }
            if anchor != 0 && end - start >= 3 {
                let mut sum = [0u64; 3];
                for t in start..end {
                    let rgb = analysis.rgb[analysis.ids[t][p] as usize];
                    for c in 0..3 {
                        sum[c] += u64::from(rgb[c]);
                    }
                }
                let len = (end - start) as u64;
                let mut best = (u128::MAX, anchor);
                for t in start..end {
                    let id = analysis.ids[t][p] as usize;
                    let rgb = analysis.rgb[id];
                    let cost = (0..3)
                        .map(|c| {
                            let delta = (u64::from(rgb[c]) * len).abs_diff(sum[c]) as u128;
                            delta * delta
                        })
                        .sum();
                    if cost < best.0 {
                        best = (cost, id);
                    }
                }
                let representative = Px::rgb(analysis.rgb[best.1]);
                for (frame, flags) in mapped[start..end].iter_mut().zip(&mut stable[start..end]) {
                    changed |= frame[p] != representative;
                    frame[p] = representative;
                    flags[p] = true;
                }
            }
            start = end;
        }
    }
    if !changed {
        return Ok(None);
    }
    // The temporal representative may still retain an isolated shade at each position.
    // Only inside a 3x3 patch whose colours all differ by at most eight RGB levels per
    // channel do a spatial median. Sharp glyph edges and transparency are left untouched.
    let w = usize::from(width);
    let h = usize::from(height);
    if w >= 3 && h >= 3 {
        for t in 0..frames {
            let mut smoothed = mapped[t].clone();
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let p = y * w + x;
                    if !stable[t][p] {
                        continue;
                    }
                    let center = mapped[t][p].to_rgba();
                    let mut channels = [[0u8; 9]; 3];
                    let mut count = 0;
                    'patch: for ny in y - 1..=y + 1 {
                        for nx in x - 1..=x + 1 {
                            let pixel = mapped[t][ny * w + nx].to_rgba();
                            if pixel[3] == 0 || (0..3).any(|c| pixel[c].abs_diff(center[c]) > 8) {
                                count = 0;
                                break 'patch;
                            }
                            for c in 0..3 {
                                channels[c][count] = pixel[c];
                            }
                            count += 1;
                        }
                    }
                    if count == 9 {
                        for channel in &mut channels {
                            channel.sort_unstable();
                        }
                        smoothed[p] = Px::rgb([channels[0][4], channels[1][4], channels[2][4]]);
                    }
                }
            }
            mapped[t] = smoothed;
        }
    }
    let mut builder = Animation::builder(width, height).repeat(source.repeat());
    for (t, pixels) in mapped.into_iter().enumerate() {
        builder.push_pixels(pixels, source.frame(t).expect("in range").1)?;
    }
    builder.finish_with_cycle(Some(source)).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::PlayedDelay;

    #[test]
    fn stable_runs_preserve_real_changes_alpha_and_timing() {
        let mut builder = Animation::builder(2, 1);
        let delay = PlayedDelay::from_centiseconds(7);
        for (noise, foreground) in [
            (28, Px::TRANSPARENT),
            (31, Px::opaque(220, 80, 40)),
            (25, Px::opaque(220, 80, 40)),
            (28, Px::opaque(220, 80, 40)),
        ] {
            builder
                .push_pixels(vec![Px::opaque(noise, 30, 40), foreground], delay)
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let mapped = stable_runs(&source, &Analysis::new(&source))
            .unwrap()
            .unwrap();
        for t in 0..4 {
            let (before, played) = source.frame(t).unwrap();
            let (after, mapped_delay) = mapped.frame(t).unwrap();
            assert_eq!(played, mapped_delay);
            assert_eq!(before[1], after[1]);
            assert_eq!(after[0], Px::opaque(28, 30, 40));
        }
    }

    #[test]
    fn spatial_median_removes_only_a_small_isolated_shade() {
        let mut builder = Animation::builder(5, 5);
        for corner in [28, 31, 25] {
            let mut pixels = vec![Px::opaque(28, 30, 40); 25];
            pixels[0] = Px::opaque(corner, 30, 40);
            pixels[12] = Px::opaque(34, 30, 40);
            pixels[24] = Px::opaque(220, 80, 40);
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let mapped = stable_runs(&source, &Analysis::new(&source))
            .unwrap()
            .unwrap();
        for t in 0..3 {
            let pixels = mapped.frame(t).unwrap().0;
            assert_eq!(pixels[12], Px::opaque(28, 30, 40));
            assert_eq!(pixels[24], Px::opaque(220, 80, 40));
        }
    }
}
