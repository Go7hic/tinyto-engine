use super::*;

fn fixture(little: bool, bits: u16, channels: u16) -> (Vec<u8>, Vec<u8>) {
    let endian = Endian { little };
    let (width, height, rows) = (503u32, 121u32, 61u32);
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for channel in 0..u32::from(channels) {
                let sample = (x * 463 + y * 821 + channel * 437) as u16;
                if bits == 8 {
                    pixels.push(sample as u8);
                } else {
                    pixels.extend(endian.short(sample));
                }
            }
        }
    }

    let mut source = if little {
        b"II".to_vec()
    } else {
        b"MM".to_vec()
    };
    source.extend(endian.short(42));
    source.extend([0; 4]);
    append_aligned(&mut source, &pixels);
    let mut fields = Vec::new();
    let mut entry = |id, kind, count, data: &[u8]| {
        fields.extend(endian.short(id));
        fields.extend(endian.short(kind));
        fields.extend(endian.long(count));
        if data.len() <= 4 {
            fields.extend(data);
            fields.extend(std::iter::repeat_n(0, 4 - data.len()));
        } else {
            fields.extend(endian.long(source.len() as u32));
            append_aligned(&mut source, data);
        }
    };
    let strip_len = width * rows * u32::from(channels) * u32::from(bits / 8);
    entry(WIDTH, LONG, 1, &endian.long(width));
    entry(HEIGHT, LONG, 1, &endian.long(height));
    entry(
        BITS,
        SHORT,
        u32::from(channels),
        &endian.short(bits).repeat(channels as usize),
    );
    entry(
        PHOTOMETRIC,
        SHORT,
        1,
        &endian.short(if channels == 1 { 1 } else { 2 }),
    );
    entry(270, ASCII, 10, b"Test scan\0");
    entry(
        STRIP_OFFSETS,
        LONG,
        2,
        &[endian.long(8), endian.long(8 + strip_len)].concat(),
    );
    entry(274, SHORT, 1, &endian.short(6));
    entry(SAMPLES, SHORT, 1, &endian.short(channels));
    entry(ROWS_PER_STRIP, LONG, 1, &endian.long(rows));
    entry(
        STRIP_COUNTS,
        LONG,
        2,
        &[
            endian.long(strip_len),
            endian.long(pixels.len() as u32 - strip_len),
        ]
        .concat(),
    );
    if channels == 4 {
        entry(EXTRA_SAMPLES, SHORT, 1, &endian.short(2));
    }
    let ifd_offset = endian.long(source.len() as u32);
    source[4..8].copy_from_slice(&ifd_offset);
    source.extend(endian.short((fields.len() / 12) as u16));
    source.extend(fields);
    source.extend([0; 4]);
    (source, pixels)
}

#[test]
fn keeps_samples_directory_payloads_and_byte_order() {
    for little in [true, false] {
        for (bits, channels) in [(8, 1), (8, 3), (8, 4), (16, 1), (16, 3), (16, 4)] {
            let (source, pixels) = fixture(little, bits, channels);
            let written = recompress(&source).unwrap().unwrap();
            let original = Tiff::read(&source).unwrap();
            let candidate = Tiff::read(&written).unwrap();
            assert!(written.len() < source.len() / 10);
            assert_eq!(candidate.endian.little, little);
            let page = &candidate.pages[0];
            assert!(page.encoding.predicted, "{little} {bits} {channels}");
            assert_eq!(page.decode_in_layout(page.encoding.layout.tiled).unwrap(), pixels);
            assert!(original.pages[0].retained_tags(true).eq(page.retained_tags(true)));
            assert_eq!(recompress(&written).unwrap(), None);
        }
    }
}

#[test]
fn keeps_a_big_endian_tiled_page_and_its_edge_padding_after_a_stripped_page() {
    let (mut source, first_samples) = fixture(false, 16, 3);
    let endian = Endian { little: false };
    let first_link = source.len() - 4;
    let mut tile_samples = Vec::new();
    let mut offsets = Vec::new();
    let mut counts = Vec::new();
    for tile in 0..6u16 {
        offsets.extend(endian.long(source.len() as u32));
        counts.extend(endian.long(16 * 16 * 2));
        for sample in 0..256u16 {
            let bytes = endian.short(1000 * tile + 19 * sample + 1);
            source.extend(bytes);
            tile_samples.extend(bytes);
        }
    }
    let (width, height, bits, photometric, page, tile_size) = (
        endian.short(23),
        endian.short(35),
        endian.short(16),
        endian.short(1),
        [endian.short(1), endian.short(2)].concat(),
        endian.short(16),
    );
    let tags = [
        (WIDTH, SHORT, 1, width.as_slice()),
        (HEIGHT, SHORT, 1, &height),
        (BITS, SHORT, 1, &bits),
        (PHOTOMETRIC, SHORT, 1, &photometric),
        (297, SHORT, 2, &page),
        (TILE_WIDTH, SHORT, 1, &tile_size),
        (TILE_HEIGHT, SHORT, 1, &tile_size),
        (TILE_OFFSETS, LONG, 6, &offsets),
        (TILE_COUNTS, LONG, 6, &counts),
    ]
    .map(|(id, kind, count, data)| Tag {
        id,
        kind,
        count,
        data,
    });
    let second = write_directory(&mut source, &tags, endian, 0, usize::MAX).unwrap();
    source[first_link..first_link + 4].copy_from_slice(&endian.long(second));

    assert_eq!(recompress_lzw(&source), Ok(None));
    let original = Tiff::read(&source).unwrap();
    let smaller = recompress(&source).unwrap().unwrap();
    assert!(smaller.len() < source.len());
    let written = Tiff::read(&smaller).unwrap();
    assert_eq!(written.pages.len(), 2);
    for (index, samples) in [first_samples, tile_samples].iter().enumerate() {
        let page = &written.pages[index];
        assert_eq!(page.encoding.layout.tiled, index == 1);
        assert_eq!(page.decode_in_layout(page.encoding.layout.tiled).unwrap(), *samples);
        assert!(original.pages[index]
            .retained_tags(true)
            .eq(page.retained_tags(true)));
    }
}

#[test]
fn declines_cyclic_directories_private_data_and_bad_offsets() {
    let (source, _) = fixture(true, 8, 1);
    let endian = Endian { little: true };
    let mut more_pages = source.clone();
    let next = more_pages.len() - 4;
    more_pages[next..].copy_from_slice(&source[4..8]);
    assert_eq!(
        recompress(&more_pages),
        Err(Error::Invalid("cyclic image directory chain"))
    );

    let mut private_data = source.clone();
    private_data.push(1);
    assert!(matches!(
        recompress(&private_data),
        Err(Error::Unsupported(_))
    ));

    let mut private_tag = source.clone();
    let last_tag = next - 12;
    private_tag[last_tag..last_tag + 2].copy_from_slice(&endian.short(65000));
    assert!(matches!(
        recompress(&private_tag),
        Err(Error::Unsupported(_))
    ));

    let mut broken = source;
    broken[4..8].copy_from_slice(&endian.long(u32::MAX));
    assert!(matches!(recompress(&broken), Err(Error::Invalid(_))));
}

#[test]
fn keeps_flat_exif_payloads_and_declines_maker_notes() {
    let (mut source, pixels) = fixture(false, 8, 3);
    let endian = Endian { little: false };
    let root_offset = endian.u32(&source[4..]) as usize;
    let root = source.split_off(root_offset);
    let timestamp = b"2026:11:16 12:00:00\0";
    let timestamp_offset = source.len() as u32;
    source.extend(timestamp);
    let exif_offset = source.len() as u32;
    source.extend(endian.short(1));
    source.extend(endian.short(0x9003));
    source.extend(endian.short(ASCII));
    source.extend(endian.long(timestamp.len() as u32));
    source.extend(endian.long(timestamp_offset));
    source.extend([0; 4]);

    let root_offset = endian.long(source.len() as u32);
    source[4..8].copy_from_slice(&root_offset);
    source.extend(endian.short(endian.u16(&root) + 1));
    source.extend_from_slice(&root[2..root.len() - 4]);
    source.extend(endian.short(EXIF_IFD));
    source.extend(endian.short(LONG));
    source.extend(endian.long(1));
    source.extend(endian.long(exif_offset));
    source.extend([0; 4]);

    let written = recompress(&source).unwrap().unwrap();
    let candidate = Tiff::read(&written).unwrap();
    let page = &candidate.pages[0];
    let exif = page.exif.as_ref().unwrap();
    assert_eq!(exif[0].id, 0x9003);
    assert_eq!(exif[0].data, timestamp);
    assert_eq!(page.decode_in_layout(page.encoding.layout.tiled).unwrap(), pixels);
    let tag = exif_offset as usize + 2;
    source[tag..tag + 2].copy_from_slice(&endian.short(0x927c));
    assert_eq!(
        recompress(&source),
        Err(Error::Unsupported("EXIF tag outside the supported subset"))
    );
}

#[test]
fn strip_decoders_enforce_output_length() {
    let packbits = [1, 10, 20, 128, 254, 30, 0, 40];
    assert_eq!(
        decode_packbits(&packbits, 6).unwrap(),
        [10, 20, 30, 30, 30, 40]
    );
    assert!(decode_packbits(&packbits, 5).is_err());
    assert!(decode_packbits(&packbits, 7).is_err());
    // Codes: clear, literal 'A', next dictionary entry ('AA'), end.
    let lzw = [0x80, 0x10, 0x60, 0x50, 0x10];
    assert_eq!(super::lzw::decode(&lzw, 3).unwrap(), b"AAA");
    assert!(super::lzw::decode(&lzw, 2).is_err());
    assert!(super::lzw::decode(&lzw[..4], 3).is_err());
}
