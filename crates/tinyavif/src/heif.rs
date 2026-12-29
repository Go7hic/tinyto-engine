//! Shared container boxes for a single coded still image.

/// Colour properties of the coded pixels, using CICP identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub full_range: bool,
}

/// Optional EXIF (TIFF payload) and XMP (UTF-8 XML payload) metadata attached to the primary item.
#[derive(Clone, Copy, Debug, Default)]
pub struct StillMetadata<'a> {
    pub exif: Option<&'a [u8]>,
    pub xmp: Option<&'a [u8]>,
}

const XMP_MIME_TYPE: &[u8] = b"application/rdf+xml\0";

pub(crate) struct AlphaItem<'a> {
    pub item: &'a [u8; 4],
    pub config_box: &'a [u8; 4],
    pub configuration: &'a [u8],
    pub depth: u8,
    pub sample: &'a [u8],
}

pub(crate) struct ImageItem<'a> {
    pub brand: &'a [u8; 4],
    pub item: &'a [u8; 4],
    pub config_box: &'a [u8; 4],
    pub configuration: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub depth: u8,
    pub color: Option<Color>,
    pub sample: &'a [u8],
}

#[allow(dead_code)]
pub(crate) fn write_with_alpha(item: ImageItem<'_>, alpha: Option<AlphaItem<'_>>) -> Option<Vec<u8>> {
    write_with_alpha_and_metadata(item, alpha, StillMetadata::default())
}

fn prepare_exif_payload(raw: &[u8]) -> Option<Vec<u8>> {
    let tiff = raw.strip_prefix(b"Exif\0\0").unwrap_or(raw);
    if tiff.len() < 8 {
        return None;
    }
    let mut payload = Vec::with_capacity(4 + tiff.len());
    payload.extend_from_slice(&0u32.to_be_bytes()); // exif_tiff_header_offset = 0
    payload.extend_from_slice(tiff);
    Some(payload)
}

pub(crate) fn write_with_alpha_and_metadata(
    item: ImageItem<'_>,
    alpha: Option<AlphaItem<'_>>,
    metadata: StillMetadata<'_>,
) -> Option<Vec<u8>> {
    let ImageItem {
        brand,
        item,
        config_box,
        configuration,
        width,
        height,
        depth,
        color,
        sample,
    } = item;
    let exif_payload = metadata.exif.and_then(prepare_exif_payload);
    let xmp_payload = metadata.xmp.filter(|x| !x.is_empty());

    let mut next_id = 2u16;
    let alpha_id = alpha.as_ref().map(|_| {
        let id = next_id;
        next_id += 1;
        id
    });
    let exif_id = exif_payload.as_ref().map(|_| {
        let id = next_id;
        next_id += 1;
        id
    });
    let xmp_id = xmp_payload.map(|_| {
        let id = next_id;
        next_id += 1;
        id
    });
    let total_items = next_id - 1;

    let mut mdat_chunks: Vec<(u16, &[u8])> = Vec::with_capacity(usize::from(total_items));
    mdat_chunks.push((1, sample));
    if let (Some(id), Some(a)) = (alpha_id, &alpha) {
        mdat_chunks.push((id, a.sample));
    }
    if let (Some(id), Some(exif)) = (exif_id, &exif_payload) {
        mdat_chunks.push((id, exif.as_slice()));
    }
    if let (Some(id), Some(xmp)) = (xmp_id, xmp_payload) {
        mdat_chunks.push((id, xmp));
    }

    let mut total_mdat_len = 0usize;
    for &(_, chunk) in &mdat_chunks {
        total_mdat_len = total_mdat_len.checked_add(chunk.len())?;
    }
    let total_mdat_u32 = u32::try_from(total_mdat_len).ok()?;
    let alpha_cfg_len = alpha.as_ref().map_or(0, |a| a.configuration.len());
    let max_len = total_mdat_len
        .checked_add(configuration.len())?
        .checked_add(alpha_cfg_len)?
        .checked_add(1024)?;
    u32::try_from(max_len).ok()?;

    let mut out = Vec::new();
    out.extend_from_slice(&24u32.to_be_bytes());
    out.extend_from_slice(b"ftyp");
    out.extend_from_slice(brand);
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(brand);
    out.extend_from_slice(b"mif1");
    let mut extent_offsets: Vec<usize> = Vec::with_capacity(mdat_chunks.len());
    let has_alpha = alpha_id.is_some();
    let has_iref = alpha_id.is_some() || exif_id.is_some() || xmp_id.is_some();
    box_with(&mut out, b"meta", |meta| {
        meta.extend_from_slice(&[0; 4]); // FullBox version and flags.
        box_with(meta, b"hdlr", |handler| {
            handler.extend_from_slice(&[0; 8]);
            handler.extend_from_slice(b"pict");
            handler.extend_from_slice(&[0; 13]);
        });
        box_with(meta, b"pitm", |primary| {
            primary.extend_from_slice(&[0; 4]);
            primary.extend_from_slice(&1u16.to_be_bytes());
        });
        box_with(meta, b"iloc", |location| {
            location.extend_from_slice(&[0; 4]);
            location.extend_from_slice(&[0x44, 0]); // 32-bit offset and length.
            location.extend_from_slice(&total_items.to_be_bytes());
            for &(item_id, chunk) in &mdat_chunks {
                for field in [item_id, 0, 1] {
                    location.extend_from_slice(&field.to_be_bytes());
                }
                extent_offsets.push(location.len());
                location.extend_from_slice(&[0; 4]);
                location.extend_from_slice(&(chunk.len() as u32).to_be_bytes());
            }
        });
        box_with(meta, b"iinf", |info| {
            info.extend_from_slice(&[0; 4]);
            info.extend_from_slice(&total_items.to_be_bytes());
            box_with(info, b"infe", |entry| {
                entry.extend_from_slice(&[2, 0, 0, 0, 0, 1, 0, 0]);
                entry.extend_from_slice(item);
                entry.push(0);
            });
            if let (Some(id), Some(a)) = (alpha_id, &alpha) {
                box_with(info, b"infe", |entry| {
                    // Version 2, flags = 1 (hidden auxiliary item).
                    entry.extend_from_slice(&[2, 0, 0, 1]);
                    entry.extend_from_slice(&id.to_be_bytes());
                    entry.extend_from_slice(&0u16.to_be_bytes());
                    entry.extend_from_slice(a.item);
                    entry.push(0);
                });
            }
            if let Some(id) = exif_id {
                box_with(info, b"infe", |entry| {
                    entry.extend_from_slice(&[2, 0, 0, 0]);
                    entry.extend_from_slice(&id.to_be_bytes());
                    entry.extend_from_slice(&0u16.to_be_bytes());
                    entry.extend_from_slice(b"Exif");
                    entry.push(0);
                });
            }
            if let Some(id) = xmp_id {
                box_with(info, b"infe", |entry| {
                    entry.extend_from_slice(&[2, 0, 0, 0]);
                    entry.extend_from_slice(&id.to_be_bytes());
                    entry.extend_from_slice(&0u16.to_be_bytes());
                    entry.extend_from_slice(b"mime");
                    entry.push(0); // item_name = ""
                    entry.extend_from_slice(XMP_MIME_TYPE);
                });
            }
        });
        if has_iref {
            box_with(meta, b"iref", |iref| {
                iref.extend_from_slice(&[0; 4]); // FullBox version 0 (16-bit item IDs).
                if let Some(id) = alpha_id {
                    box_with(iref, b"auxl", |auxl| {
                        auxl.extend_from_slice(&id.to_be_bytes());
                        auxl.extend_from_slice(&1u16.to_be_bytes());
                        auxl.extend_from_slice(&1u16.to_be_bytes());
                    });
                }
                if let Some(id) = exif_id {
                    box_with(iref, b"cdsc", |cdsc| {
                        cdsc.extend_from_slice(&id.to_be_bytes());
                        cdsc.extend_from_slice(&1u16.to_be_bytes());
                        cdsc.extend_from_slice(&1u16.to_be_bytes());
                    });
                }
                if let Some(id) = xmp_id {
                    box_with(iref, b"cdsc", |cdsc| {
                        cdsc.extend_from_slice(&id.to_be_bytes());
                        cdsc.extend_from_slice(&1u16.to_be_bytes());
                        cdsc.extend_from_slice(&1u16.to_be_bytes());
                    });
                }
            });
        }
        box_with(meta, b"iprp", |properties| {
            let mut next_prop = 1u8;
            let mut color_prop = None;
            let mut alpha_pixi_prop = 0u8;
            let mut alpha_cfg_prop = 0u8;
            let mut alpha_auxc_prop = 0u8;
            let mut alpha_colr_prop = 0u8;
            box_with(properties, b"ipco", |container| {
                // 1: ispe (shared by primary and alpha)
                box_with(container, b"ispe", |size| {
                    size.extend_from_slice(&[0; 4]);
                    size.extend_from_slice(&width.to_be_bytes());
                    size.extend_from_slice(&height.to_be_bytes());
                });
                next_prop += 1;
                // 2: pixi (primary 3-plane)
                box_with(container, b"pixi", |pixels| {
                    pixels.extend_from_slice(&[0, 0, 0, 0, 3, depth, depth, depth]);
                });
                next_prop += 1;
                // 3: codec config (primary)
                box_with(container, config_box, |codec| {
                    codec.extend_from_slice(configuration);
                });
                next_prop += 1;
                // Optional 4: colr (primary)
                if let Some(color) = color {
                    box_with(container, b"colr", |description| {
                        description.extend_from_slice(b"nclx");
                        for id in [color.primaries, color.transfer, color.matrix] {
                            description.extend_from_slice(&id.to_be_bytes());
                        }
                        description.push(u8::from(color.full_range) << 7);
                    });
                    color_prop = Some(next_prop);
                    next_prop += 1;
                }
                if let Some(ref a) = alpha {
                    alpha_pixi_prop = next_prop;
                    box_with(container, b"pixi", |pixels| {
                        pixels.extend_from_slice(&[0, 0, 0, 0, 1, a.depth]);
                    });
                    next_prop += 1;
                    alpha_cfg_prop = next_prop;
                    box_with(container, a.config_box, |codec| {
                        codec.extend_from_slice(a.configuration);
                    });
                    next_prop += 1;
                    alpha_auxc_prop = next_prop;
                    box_with(container, b"auxC", |auxc| {
                        auxc.extend_from_slice(&[0; 4]);
                        auxc.extend_from_slice(b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0");
                    });
                    next_prop += 1;
                    alpha_colr_prop = next_prop;
                    box_with(container, b"colr", |description| {
                        description.extend_from_slice(b"nclx");
                        for id in [2u16, 2, 2] {
                            description.extend_from_slice(&id.to_be_bytes());
                        }
                        description.push(0x80); // full range required for alpha
                    });
                }
            });
            box_with(properties, b"ipma", |map| {
                let entry_count = if has_alpha { 2u32 } else { 1u32 };
                map.extend_from_slice(&[0; 4]);
                map.extend_from_slice(&entry_count.to_be_bytes());
                // Item 1 associations
                map.extend_from_slice(&1u16.to_be_bytes());
                map.extend_from_slice(&[3 + u8::from(color_prop.is_some()), 1, 2, 0x83]);
                if let Some(cp) = color_prop {
                    map.push(cp);
                }
                // Auxiliary alpha item associations: ispe(1), pixi, essential av1C, essential auxC, colr
                if let Some(id) = alpha_id {
                    map.extend_from_slice(&id.to_be_bytes());
                    map.extend_from_slice(&[
                        5,
                        1,
                        alpha_pixi_prop,
                        0x80 | alpha_cfg_prop,
                        0x80 | alpha_auxc_prop,
                        alpha_colr_prop,
                    ]);
                }
            });
        });
    });
    let mut cursor = u32::try_from(out.len() + 8).ok()?;
    cursor.checked_add(total_mdat_u32)?;
    for (&loc_pos, &(_, chunk)) in extent_offsets.iter().zip(mdat_chunks.iter()) {
        out[loc_pos..loc_pos + 4].copy_from_slice(&cursor.to_be_bytes());
        cursor = cursor.checked_add(chunk.len() as u32)?;
    }
    out.extend_from_slice(&(total_mdat_u32 + 8).to_be_bytes());
    out.extend_from_slice(b"mdat");
    for &(_, chunk) in &mdat_chunks {
        out.extend_from_slice(chunk);
    }
    Some(out)
}

// Write boxes into the same buffer so the sizes can be patched in place.
fn box_with(out: &mut Vec<u8>, kind: &[u8; 4], contents: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(kind);
    contents(out);
    let len = (out.len() - start) as u32;
    out[start..start + 4].copy_from_slice(&len.to_be_bytes());
}
