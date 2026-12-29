//! Single-group coding for channels that vary along one axis.

use super::*;

pub(crate) fn encode(image: &Image<'_>) -> Option<Vec<u8>> {
    let side = image.width.max(image.height);
    if side > 4 * GROUP || image.width.min(image.height) < 2 {
        return None;
    }
    let stride = image.width * image.channels;
    let first_row = &image.samples[..stride];
    let mut along_columns = [false; 4];
    for (channel, varies) in along_columns[..image.channels].iter_mut().enumerate() {
        *varies = first_row[channel..]
            .iter()
            .step_by(image.channels)
            .any(|&value| value != first_row[channel]);
    }
    for row in image.samples.chunks_exact(stride).skip(1) {
        for (pixel, first) in row
            .chunks_exact(image.channels)
            .zip(first_row.chunks_exact(image.channels))
        {
            for (channel, &value) in pixel.iter().enumerate() {
                let expected = if along_columns[channel] {
                    first[channel]
                } else {
                    row[channel]
                };
                if value != expected {
                    return None;
                }
            }
        }
    }

    let mut histograms = vec![Histogram {
        uint: Uint(0, 0, 0),
        ans: ans::Model::new(&[1]),
    }];
    let mut trees = Vec::with_capacity(image.channels);
    let mut tokens = Vec::with_capacity(image.channels * side);
    let leaf = |context| Branch::Leaf {
        predictor: Predictor::Gradient,
        context,
    };
    for (channel, &columns) in along_columns[..image.channels].iter().enumerate() {
        let (count, step, property) = if columns {
            (image.width, image.channels, 1) // y = 0
        } else {
            (image.height, stride, 2) // x = 0
        };
        let start = tokens.len();
        let mut counts = [0; RESIDUAL_VALUES];
        let mut previous = 0;
        let context = histograms.len();
        for index in 0..count {
            let value = i16::from(image.samples[channel + index * step]);
            let delta = value - previous;
            let residual = ((delta << 1) ^ (delta >> 15)) as usize;
            counts[residual] += 1;
            tokens.push(residual as u32 | ((context as u32) << CONTEXT_SHIFT));
            previous = value;
        }
        if counts[0] == count as u32 {
            tokens.truncate(start);
            trees.push(vec![leaf(0)]);
            continue;
        }
        histograms.push(Histogram::from_residuals(&counts, &[0; SYMBOLS - COPY], 0));
        trees.push(vec![
            Branch::Split {
                property,
                threshold: 0,
                high: 1,
                low: 2,
            },
            leaf(0),
            leaf(context),
        ]);
    }
    let mut stream = BitWriter::default();
    stream.put(1, 1); // Default LF dequantization.
    stream.put(1, 1); // Global tree.
    let map = write_contexts(&trees, &mut stream);
    config(&mut stream, &map, &histograms, false);
    write_header(&mut stream, Transform::Rgb);
    // The zero histogram leaves the ANS state unchanged for every interior pixel.
    encode_group(
        tokens.into_iter().rev(),
        &histograms,
        &[],
        &mut stream,
        &mut ans::Encoder::new(),
    );
    let group_size = side.next_power_of_two().max(GROUP);
    Some(image.assemble(group_size, BitWriter::default(), vec![stream.output]))
}
