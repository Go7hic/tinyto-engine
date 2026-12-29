//! Shared container boxes for coded still images (single item, auxiliary alpha, image grids,
//! and ISO/IEC 23008-12 EXIF / XMP metadata items).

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

const ALPHA_AUX_URN: &[u8] = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";
const XMP_MIME_TYPE: &[u8] = b"application/rdf+xml\0";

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

pub(crate) struct AlphaItem<'a> {
    pub item: &'a [u8; 4],
    pub config_box: &'a [u8; 4],
    pub configuration: &'a [u8],
    pub depth: u8,
    pub sample: &'a [u8],
}

pub(crate) struct TileSample<'a> {
    pub configuration: &'a [u8],
    pub sample: &'a [u8],
}

pub(crate) struct GridImage<'a> {
    pub brand: &'a [u8; 4],
    pub item: &'a [u8; 4],
    pub config_box: &'a [u8; 4],
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub rows: u8,
    pub cols: u8,
    pub depth: u8,
    pub color: Option<Color>,
    pub tiles: &'a [TileSample<'a>],
    pub alpha_tiles: Option<&'a [TileSample<'a>]>,
}

pub(crate) fn write(item: ImageItem<'_>) -> Option<Vec<u8>> {
    write_with_alpha_and_metadata(item, None, StillMetadata::default())
}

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
    write_ftyp(&mut out, brand);
    let mut extent_offsets: Vec<usize> = Vec::with_capacity(mdat_chunks.len());
    let has_iref = alpha_id.is_some() || exif_id.is_some() || xmp_id.is_some();

    box_with(&mut out, b"meta", |meta| {
        meta.extend_from_slice(&[0; 4]);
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
            location.extend_from_slice(&[0x44, 0]);
            location.extend_from_slice(&total_items.to_be_bytes());
            for &(item_id, chunk) in &mdat_chunks {
                location.extend_from_slice(&item_id.to_be_bytes());
                location.extend_from_slice(&0u16.to_be_bytes());
                location.extend_from_slice(&1u16.to_be_bytes());
                extent_offsets.push(location.len());
                location.extend_from_slice(&[0; 4]);
                location.extend_from_slice(&(chunk.len() as u32).to_be_bytes());
            }
        });
        box_with(meta, b"iinf", |info| {
            info.extend_from_slice(&[0; 4]);
            info.extend_from_slice(&total_items.to_be_bytes());
            write_infe(info, 1, 0, item);
            if let (Some(id), Some(a)) = (alpha_id, &alpha) {
                write_infe(info, id, 1, a.item);
            }
            if let Some(id) = exif_id {
                write_infe(info, id, 0, b"Exif");
            }
            if let Some(id) = xmp_id {
                write_infe_mime(info, id, XMP_MIME_TYPE);
            }
        });
        if has_iref {
            box_with(meta, b"iref", |iref| {
                iref.extend_from_slice(&[0; 4]);
                if let Some(id) = alpha_id {
                    box_with(iref, b"auxl", |auxl| {
                        auxl.extend_from_slice(&id.to_be_bytes());
                        auxl.extend_from_slice(&1u16.to_be_bytes());
                        auxl.extend_from_slice(&1u16.to_be_bytes());
                    });
                }
                if let Some(id) = exif_id {
                    write_cdsc(iref, id, 1);
                }
                if let Some(id) = xmp_id {
                    write_cdsc(iref, id, 1);
                }
            });
        }
        box_with(meta, b"iprp", |properties| {
            let mut next_prop = 1u16;
            let mut ispe_idx = 0u16;
            let mut pixi_idx = 0u16;
            let mut cfg_idx = 0u16;
            let mut colr_idx = 0u16;
            let mut auxc_idx = 0u16;
            let mut alpha_cfg_idx = 0u16;
            let mut alpha_colr_idx = 0u16;
            box_with(properties, b"ipco", |container| {
                ispe_idx = next_prop;
                next_prop += 1;
                write_ispe(container, width, height);

                pixi_idx = next_prop;
                next_prop += 1;
                write_pixi(container, 3, depth);

                cfg_idx = next_prop;
                next_prop += 1;
                box_with(container, config_box, |codec| {
                    codec.extend_from_slice(configuration);
                });

                if let Some(color) = color {
                    colr_idx = next_prop;
                    next_prop += 1;
                    write_colr(container, color);
                }

                if let Some(ref a) = alpha {
                    auxc_idx = next_prop;
                    next_prop += 1;
                    write_auxc_alpha(container);

                    alpha_cfg_idx = next_prop;
                    next_prop += 1;
                    box_with(container, a.config_box, |codec| {
                        codec.extend_from_slice(a.configuration);
                    });

                    alpha_colr_idx = next_prop;
                    next_prop += 1;
                    write_colr(
                        container,
                        Color {
                            primaries: 1,
                            transfer: 13,
                            matrix: 1,
                            full_range: true,
                        },
                    );
                }
            });
            let mut primary_assocs = vec![
                (ispe_idx, false),
                (pixi_idx, false),
                (cfg_idx, true),
            ];
            if colr_idx != 0 {
                primary_assocs.push((colr_idx, false));
            }
            let mut items: Vec<(u16, Vec<(u16, bool)>)> = vec![(1, primary_assocs)];
            if let Some(id) = alpha_id {
                items.push((
                    id,
                    vec![
                        (ispe_idx, false),
                        (pixi_idx, false),
                        (alpha_cfg_idx, true),
                        (auxc_idx, true),
                        (alpha_colr_idx, false),
                    ],
                ));
            }
            write_ipma(properties, next_prop - 1, &items);
        });
    });

    let mut cur_offset = u32::try_from(out.len().checked_add(8)?).ok()?;
    cur_offset.checked_add(total_mdat_u32)?;
    for (patch_at, &(_, chunk)) in extent_offsets.iter().zip(mdat_chunks.iter()) {
        out[*patch_at..*patch_at + 4].copy_from_slice(&cur_offset.to_be_bytes());
        cur_offset = cur_offset.checked_add(u32::try_from(chunk.len()).ok()?)?;
    }

    let mdat_size = total_mdat_u32.checked_add(8)?;
    out.extend_from_slice(&mdat_size.to_be_bytes());
    out.extend_from_slice(b"mdat");
    for &(_, chunk) in &mdat_chunks {
        out.extend_from_slice(chunk);
    }
    Some(out)
}

pub(crate) fn write_grid<'a>(grid: GridImage<'a>) -> Option<Vec<u8>> {
    write_grid_with_metadata(grid, StillMetadata::default())
}

pub(crate) fn write_grid_with_metadata<'a>(
    grid: GridImage<'a>,
    metadata: StillMetadata<'a>,
) -> Option<Vec<u8>> {
    let GridImage {
        brand,
        item,
        config_box,
        width,
        height,
        tile_width,
        tile_height,
        rows,
        cols,
        depth,
        color,
        tiles,
        alpha_tiles,
    } = grid;

    let tile_count = usize::from(rows).checked_mul(usize::from(cols))?;
    if tile_count == 0 || tiles.len() != tile_count {
        return None;
    }
    if let Some(alpha) = alpha_tiles {
        if alpha.len() != tile_count {
            return None;
        }
    }

    let exif_payload = metadata.exif.and_then(prepare_exif_payload);
    let xmp_payload = metadata.xmp.filter(|x| !x.is_empty());

    let has_alpha = alpha_tiles.is_some();
    let base_items = if has_alpha {
        2usize.checked_add(tile_count.checked_mul(2)?)?
    } else {
        1usize.checked_add(tile_count)?
    };
    let mut next_meta_id = u16::try_from(base_items + 1).ok()?;
    let exif_id = exif_payload.as_ref().map(|_| {
        let id = next_meta_id;
        next_meta_id = next_meta_id.checked_add(1).unwrap_or(u16::MAX);
        id
    });
    let xmp_id = xmp_payload.map(|_| {
        let id = next_meta_id;
        next_meta_id = next_meta_id.checked_add(1).unwrap_or(u16::MAX);
        id
    });
    let total_items = base_items + usize::from(exif_id.is_some()) + usize::from(xmp_id.is_some());
    let total_items_u16 = u16::try_from(total_items).ok()?;
    let tile_count_u16 = u16::try_from(tile_count).ok()?;

    // Build ImageGrid payload (ISO/IEC 23008-12 §6.6.2.3.2).
    let mut grid_payload = Vec::with_capacity(12);
    grid_payload.push(0);
    if width <= u32::from(u16::MAX) && height <= u32::from(u16::MAX) {
        grid_payload.push(0);
        grid_payload.push(rows - 1);
        grid_payload.push(cols - 1);
        grid_payload.extend_from_slice(&(width as u16).to_be_bytes());
        grid_payload.extend_from_slice(&(height as u16).to_be_bytes());
    } else {
        grid_payload.push(1);
        grid_payload.push(rows - 1);
        grid_payload.push(cols - 1);
        grid_payload.extend_from_slice(&width.to_be_bytes());
        grid_payload.extend_from_slice(&height.to_be_bytes());
    }

    let mut mdat_chunks: Vec<(u16, &[u8])> = Vec::with_capacity(total_items);
    let mut total_mdat_len = 0usize;
    mdat_chunks.push((1, &grid_payload));
    total_mdat_len = total_mdat_len.checked_add(grid_payload.len())?;
    for (i, tile) in tiles.iter().enumerate() {
        mdat_chunks.push(((2 + i) as u16, tile.sample));
        total_mdat_len = total_mdat_len.checked_add(tile.sample.len())?;
    }
    let alpha_grid_id = (2 + tile_count) as u16;
    if let Some(alpha) = alpha_tiles {
        mdat_chunks.push((alpha_grid_id, &grid_payload));
        total_mdat_len = total_mdat_len.checked_add(grid_payload.len())?;
        for (i, tile) in alpha.iter().enumerate() {
            mdat_chunks.push((alpha_grid_id + 1 + i as u16, tile.sample));
            total_mdat_len = total_mdat_len.checked_add(tile.sample.len())?;
        }
    }
    if let (Some(id), Some(exif)) = (exif_id, &exif_payload) {
        mdat_chunks.push((id, exif.as_slice()));
        total_mdat_len = total_mdat_len.checked_add(exif.len())?;
    }
    if let (Some(id), Some(xmp)) = (xmp_id, xmp_payload) {
        mdat_chunks.push((id, xmp));
        total_mdat_len = total_mdat_len.checked_add(xmp.len())?;
    }
    let total_mdat_u32 = u32::try_from(total_mdat_len).ok()?;

    let mut unique_configs: Vec<&'a [u8]> = Vec::new();
    let mut find_or_insert_cfg = |cfg: &'a [u8]| -> usize {
        if let Some(pos) = unique_configs.iter().position(|existing| *existing == cfg) {
            pos
        } else {
            let pos = unique_configs.len();
            unique_configs.push(cfg);
            pos
        }
    };
    let color_cfg_slots: Vec<usize> = tiles
        .iter()
        .map(|t| find_or_insert_cfg(t.configuration))
        .collect();
    let alpha_cfg_slots: Vec<usize> = alpha_tiles
        .map(|alpha| {
            alpha
                .iter()
                .map(|t| find_or_insert_cfg(t.configuration))
                .collect()
        })
        .unwrap_or_default();

    let mut out = Vec::new();
    write_ftyp(&mut out, brand);
    let mut extent_offsets: Vec<usize> = Vec::with_capacity(total_items);

    box_with(&mut out, b"meta", |meta| {
        meta.extend_from_slice(&[0; 4]);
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
            location.extend_from_slice(&[0x44, 0]);
            location.extend_from_slice(&total_items_u16.to_be_bytes());
            for &(item_id, chunk) in &mdat_chunks {
                location.extend_from_slice(&item_id.to_be_bytes());
                location.extend_from_slice(&0u16.to_be_bytes());
                location.extend_from_slice(&1u16.to_be_bytes());
                extent_offsets.push(location.len());
                location.extend_from_slice(&[0; 4]);
                location.extend_from_slice(&(chunk.len() as u32).to_be_bytes());
            }
        });
        box_with(meta, b"iinf", |info| {
            info.extend_from_slice(&[0; 4]);
            info.extend_from_slice(&total_items_u16.to_be_bytes());
            write_infe(info, 1, 0, b"grid");
            for i in 0..tile_count {
                write_infe(info, (2 + i) as u16, 1, item);
            }
            if has_alpha {
                write_infe(info, alpha_grid_id, 1, b"grid");
                for i in 0..tile_count {
                    write_infe(info, alpha_grid_id + 1 + i as u16, 1, item);
                }
            }
            if let Some(id) = exif_id {
                write_infe(info, id, 0, b"Exif");
            }
            if let Some(id) = xmp_id {
                write_infe_mime(info, id, XMP_MIME_TYPE);
            }
        });
        box_with(meta, b"iref", |iref| {
            iref.extend_from_slice(&[0; 4]);
            box_with(iref, b"dimg", |dimg| {
                dimg.extend_from_slice(&1u16.to_be_bytes());
                dimg.extend_from_slice(&tile_count_u16.to_be_bytes());
                for i in 0..tile_count {
                    dimg.extend_from_slice(&((2 + i) as u16).to_be_bytes());
                }
            });
            if has_alpha {
                box_with(iref, b"dimg", |dimg| {
                    dimg.extend_from_slice(&alpha_grid_id.to_be_bytes());
                    dimg.extend_from_slice(&tile_count_u16.to_be_bytes());
                    for i in 0..tile_count {
                        dimg.extend_from_slice(&(alpha_grid_id + 1 + i as u16).to_be_bytes());
                    }
                });
                box_with(iref, b"auxl", |auxl| {
                    auxl.extend_from_slice(&alpha_grid_id.to_be_bytes());
                    auxl.extend_from_slice(&1u16.to_be_bytes());
                    auxl.extend_from_slice(&1u16.to_be_bytes());
                });
            }
            if let Some(id) = exif_id {
                write_cdsc(iref, id, 1);
            }
            if let Some(id) = xmp_id {
                write_cdsc(iref, id, 1);
            }
        });
        box_with(meta, b"iprp", |properties| {
            let mut next_prop = 1u16;
            let mut grid_ispe_idx = 0u16;
            let mut tile_ispe_idx = 0u16;
            let mut pixi_idx = 0u16;
            let mut colr_idx = 0u16;
            let mut auxc_idx = 0u16;
            let mut alpha_colr_idx = 0u16;
            let mut cfg_indices: Vec<u16> = Vec::with_capacity(unique_configs.len());

            box_with(properties, b"ipco", |container| {
                grid_ispe_idx = next_prop;
                next_prop += 1;
                write_ispe(container, width, height);

                if tile_width == width && tile_height == height {
                    tile_ispe_idx = grid_ispe_idx;
                } else {
                    tile_ispe_idx = next_prop;
                    next_prop += 1;
                    write_ispe(container, tile_width, tile_height);
                }

                pixi_idx = next_prop;
                next_prop += 1;
                write_pixi(container, 3, depth);

                if let Some(color) = color {
                    colr_idx = next_prop;
                    next_prop += 1;
                    write_colr(container, color);
                }

                for cfg in &unique_configs {
                    cfg_indices.push(next_prop);
                    next_prop += 1;
                    box_with(container, config_box, |codec| {
                        codec.extend_from_slice(cfg);
                    });
                }

                if has_alpha {
                    auxc_idx = next_prop;
                    next_prop += 1;
                    write_auxc_alpha(container);

                    alpha_colr_idx = next_prop;
                    next_prop += 1;
                    write_colr(
                        container,
                        Color {
                            primaries: 1,
                            transfer: 13,
                            matrix: 1,
                            full_range: true,
                        },
                    );
                }
            });

            let mut ipma_items: Vec<(u16, Vec<(u16, bool)>)> = Vec::with_capacity(base_items);
            let mut primary_props = vec![(grid_ispe_idx, false), (pixi_idx, false)];
            if colr_idx != 0 {
                primary_props.push((colr_idx, false));
            }
            ipma_items.push((1, primary_props));
            for (i, &slot) in color_cfg_slots.iter().enumerate() {
                let mut props = vec![
                    (tile_ispe_idx, false),
                    (pixi_idx, false),
                    (cfg_indices[slot], true),
                ];
                if colr_idx != 0 {
                    props.push((colr_idx, false));
                }
                ipma_items.push(((2 + i) as u16, props));
            }
            if has_alpha {
                ipma_items.push((
                    alpha_grid_id,
                    vec![
                        (grid_ispe_idx, false),
                        (pixi_idx, false),
                        (auxc_idx, true),
                        (alpha_colr_idx, false),
                    ],
                ));
                for (i, &slot) in alpha_cfg_slots.iter().enumerate() {
                    ipma_items.push((
                        alpha_grid_id + 1 + i as u16,
                        vec![
                            (tile_ispe_idx, false),
                            (pixi_idx, false),
                            (cfg_indices[slot], true),
                            (alpha_colr_idx, false),
                        ],
                    ));
                }
            }
            write_ipma(properties, next_prop - 1, &ipma_items);
        });
    });

    let mut cur_offset = u32::try_from(out.len().checked_add(8)?).ok()?;
    cur_offset.checked_add(total_mdat_u32)?;
    for (patch_at, &(_, chunk)) in extent_offsets.iter().zip(mdat_chunks.iter()) {
        out[*patch_at..*patch_at + 4].copy_from_slice(&cur_offset.to_be_bytes());
        cur_offset = cur_offset.checked_add(u32::try_from(chunk.len()).ok()?)?;
    }

    let mdat_size = total_mdat_u32.checked_add(8)?;
    out.extend_from_slice(&mdat_size.to_be_bytes());
    out.extend_from_slice(b"mdat");
    for &(_, chunk) in &mdat_chunks {
        out.extend_from_slice(chunk);
    }
    Some(out)
}

fn write_ftyp(out: &mut Vec<u8>, brand: &[u8; 4]) {
    out.extend_from_slice(&24u32.to_be_bytes());
    out.extend_from_slice(b"ftyp");
    out.extend_from_slice(brand);
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(brand);
    out.extend_from_slice(b"mif1");
}

fn write_infe(out: &mut Vec<u8>, item_id: u16, flags: u8, kind: &[u8; 4]) {
    box_with(out, b"infe", |entry| {
        entry.extend_from_slice(&[2, 0, 0, flags]);
        entry.extend_from_slice(&item_id.to_be_bytes());
        entry.extend_from_slice(&0u16.to_be_bytes());
        entry.extend_from_slice(kind);
        entry.push(0);
    });
}

fn write_infe_mime(out: &mut Vec<u8>, item_id: u16, content_type: &[u8]) {
    box_with(out, b"infe", |entry| {
        entry.extend_from_slice(&[2, 0, 0, 0]);
        entry.extend_from_slice(&item_id.to_be_bytes());
        entry.extend_from_slice(&0u16.to_be_bytes());
        entry.extend_from_slice(b"mime");
        entry.push(0); // item_name NUL
        entry.extend_from_slice(content_type);
    });
}

fn write_cdsc(out: &mut Vec<u8>, from_id: u16, to_id: u16) {
    box_with(out, b"cdsc", |cdsc| {
        cdsc.extend_from_slice(&from_id.to_be_bytes());
        cdsc.extend_from_slice(&1u16.to_be_bytes());
        cdsc.extend_from_slice(&to_id.to_be_bytes());
    });
}

fn write_ispe(out: &mut Vec<u8>, width: u32, height: u32) {
    box_with(out, b"ispe", |size| {
        size.extend_from_slice(&[0; 4]);
        size.extend_from_slice(&width.to_be_bytes());
        size.extend_from_slice(&height.to_be_bytes());
    });
}

fn write_pixi(out: &mut Vec<u8>, channels: u8, depth: u8) {
    box_with(out, b"pixi", |pixels| {
        pixels.extend_from_slice(&[0, 0, 0, 0, channels]);
        for _ in 0..channels {
            pixels.push(depth);
        }
    });
}

fn write_colr(out: &mut Vec<u8>, color: Color) {
    box_with(out, b"colr", |description| {
        description.extend_from_slice(b"nclx");
        for id in [color.primaries, color.transfer, color.matrix] {
            description.extend_from_slice(&id.to_be_bytes());
        }
        description.push(u8::from(color.full_range) << 7);
    });
}

fn write_auxc_alpha(out: &mut Vec<u8>) {
    box_with(out, b"auxC", |auxc| {
        auxc.extend_from_slice(&[0; 4]);
        auxc.extend_from_slice(ALPHA_AUX_URN);
    });
}

fn write_ipma(out: &mut Vec<u8>, max_prop_index: u16, items: &[(u16, Vec<(u16, bool)>)]) {
    let wide_indices = max_prop_index > 127;
    box_with(out, b"ipma", |map| {
        map.extend_from_slice(&[0, 0, 0, u8::from(wide_indices)]);
        map.extend_from_slice(&(items.len() as u32).to_be_bytes());
        for (item_id, assocs) in items {
            map.extend_from_slice(&item_id.to_be_bytes());
            map.push(assocs.len() as u8);
            for &(prop_idx, essential) in assocs {
                if wide_indices {
                    let encoded = prop_idx | if essential { 0x8000 } else { 0 };
                    map.extend_from_slice(&encoded.to_be_bytes());
                } else {
                    let encoded = (prop_idx as u8) | if essential { 0x80 } else { 0 };
                    map.push(encoded);
                }
            }
        }
    });
}

fn box_with(out: &mut Vec<u8>, kind: &[u8; 4], contents: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(kind);
    contents(out);
    let len = (out.len() - start) as u32;
    out[start..start + 4].copy_from_slice(&len.to_be_bytes());
}
