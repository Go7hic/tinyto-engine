//! Local color reduction for AV1 screen-content palettes.

use std::collections::BTreeMap;

use super::{rgb_to_yuv, Picture, SUPERBLOCK};

type Color = [u8; 3];

pub(super) fn reduce_colors(picture: Picture<'_>, limit: usize) -> Vec<u8> {
    let mut reduced = vec![0; picture.rgba.len()];
    for y in (0..picture.height).step_by(SUPERBLOCK) {
        for x in (0..picture.width).step_by(SUPERBLOCK) {
            let width = SUPERBLOCK.min(picture.width - x);
            let height = SUPERBLOCK.min(picture.height - y);
            let mut histogram = BTreeMap::<Color, u32>::new();
            for j in y..y + height {
                for i in x..x + width {
                    *histogram.entry(picture.gbr(i, j)).or_default() += 1;
                }
            }
            let colors: Vec<_> = histogram.into_iter().collect();
            let palette = fit_palette(&colors, limit, (width * height) as u32);
            let mapped: BTreeMap<_, _> = colors
                .into_iter()
                .map(|(color, _)| {
                    let [luma, cb, cr] =
                        rgb_to_yuv(palette[nearest(color, &palette)]).map(|v| v as u8);
                    (color, [cr, luma, cb, 255])
                })
                .collect();
            for j in y..y + height {
                for i in x..x + width {
                    let index = (j * picture.width + i) * 4;
                    reduced[index..index + 4].copy_from_slice(&mapped[&picture.gbr(i, j)]);
                }
            }
        }
    }
    reduced
}

fn fit_palette<const N: usize>(colors: &[([u8; N], u32)], limit: usize, area: u32) -> Vec<[u8; N]> {
    if colors.len() <= limit {
        return colors.iter().map(|&(color, _)| color).collect();
    }

    let mut common = colors.to_vec();
    common.sort_unstable_by_key(|&(color, count)| (std::cmp::Reverse(count), color));
    // Preserve the dominant flat colors while fitting the remaining centers.
    let mut palette: Vec<_> = common
        .iter()
        .take(limit.min(3))
        .take_while(|(_, count)| count * 100 >= area)
        .map(|&(color, _)| color)
        .collect();
    if palette.is_empty() {
        palette.push(common[0].0);
    }
    let pinned = palette.len();

    let mut errors: Vec<_> = colors
        .iter()
        .map(|&(color, _)| distance(color, palette[nearest(color, &palette)]))
        .collect();
    while palette.len() < limit {
        let (index, _) = colors
            .iter()
            .enumerate()
            .max_by_key(|&(i, (_, count))| (errors[i] * count.isqrt(), std::cmp::Reverse(i)))
            .unwrap();
        let center = colors[index].0;
        palette.push(center);
        for (&(color, _), error) in colors.iter().zip(&mut errors) {
            *error = (*error).min(distance(color, center));
        }
    }

    for _ in 0..5 {
        let mut sums = [[0; N]; 8];
        let mut counts = [0; 8];
        for &(color, count) in colors {
            let center = nearest(color, &palette);
            counts[center] += count;
            for (sum, channel) in sums[center].iter_mut().zip(color) {
                *sum += count * u32::from(channel);
            }
        }
        let mut changed = false;
        for (index, color) in palette.iter_mut().enumerate().skip(pinned) {
            let count = counts[index];
            if count != 0 {
                let next = sums[index].map(|sum| ((sum + count / 2) / count) as u8);
                changed |= next != *color;
                *color = next;
            }
        }
        if !changed {
            break;
        }
    }
    palette
}

fn nearest<const N: usize>(color: [u8; N], palette: &[[u8; N]]) -> usize {
    palette
        .iter()
        .enumerate()
        .min_by_key(|&(_, &center)| distance(color, center))
        .unwrap()
        .0
}

fn distance<const N: usize>(a: [u8; N], b: [u8; N]) -> u32 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| u32::from(x.abs_diff(y)).pow(2))
        .sum()
}

pub(super) fn reduce_planes(
    picture: Picture<'_>,
    luma_colors: usize,
    chroma_colors: usize,
) -> Vec<u8> {
    let mut reduced = vec![0; picture.rgba.len()];
    for y in (0..picture.height).step_by(SUPERBLOCK) {
        for x in (0..picture.width).step_by(SUPERBLOCK) {
            let width = SUPERBLOCK.min(picture.width - x);
            let height = SUPERBLOCK.min(picture.height - y);
            let mut luma_counts = [0u32; 256];
            let mut chroma_counts = BTreeMap::<[u8; 2], u32>::new();
            let samples: Vec<_> = (0..width * height)
                .map(|i| {
                    let [luma, cb, cr] = picture.yuv(x + i % width, y + i / width).map(|v| v as u8);
                    luma_counts[luma as usize] += 1;
                    *chroma_counts.entry([cb, cr]).or_default() += 1;
                    [luma, cb, cr]
                })
                .collect();
            let luma_entries: Vec<_> = luma_counts
                .into_iter()
                .enumerate()
                .filter_map(|(v, count)| (count > 0).then_some(([v as u8], count)))
                .collect();
            let chroma_entries: Vec<_> = chroma_counts.into_iter().collect();
            let area = (width * height) as u32;
            let luma = fit_palette(&luma_entries, luma_colors, area);
            let chroma = fit_palette(&chroma_entries, chroma_colors, area);
            let mut luma_map = [0u8; 256];
            for (entry, _) in luma_entries {
                luma_map[entry[0] as usize] = luma[nearest(entry, &luma)][0];
            }
            let chroma_map: BTreeMap<_, _> = chroma_entries
                .into_iter()
                .map(|(entry, _)| (entry, chroma[nearest(entry, &chroma)]))
                .collect();
            for (i, [luma, cb, cr]) in samples.into_iter().enumerate() {
                let index = ((y + i / width) * picture.width + x + i % width) * 4;
                let [cb, cr] = chroma_map[&[cb, cr]];
                let mut selected = luma_map[luma as usize];
                // Preserve exact matches. Between levels, allow a slightly
                // larger error for a palette index already in a nearby pixel.
                if selected != luma {
                    let left = (i % width != 0).then(|| reduced[index - 3]);
                    let above = (i >= width).then(|| reduced[index - picture.width * 4 + 1]);
                    if !(left == Some(selected) || above == Some(selected)) {
                        let mut cost = u32::from(luma.abs_diff(selected)).pow(2) + 64;
                        for neighbor in left.into_iter().chain(above) {
                            let preferred = u32::from(luma.abs_diff(neighbor)).pow(2);
                            if preferred < cost {
                                cost = preferred;
                                selected = neighbor;
                            }
                        }
                    }
                }
                reduced[index..index + 4].copy_from_slice(&[cr, selected, cb, 255]);
            }
        }
    }
    reduced
}
