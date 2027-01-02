use super::*;

/// Inputs shared by independent quick local-table parses of one frame. Only the cost is used to
/// select the full-quality parse; the screen is advanced by that parse, never by a trial.
pub(super) struct TrialInput<'a> {
    pub(super) analysis: &'a Analysis,
    pub(super) prepared: &'a Prepared,
    pub(super) global: &'a View<'a>,
    pub(super) ladder: &'a [(usize, Vec<[u8; 3]>)],
    pub(super) counted: &'a [(u32, u64)],
    pub(super) ids: &'a [u32],
    pub(super) base: &'a [u8],
    pub(super) classes: &'a [u8],
    pub(super) screen_error: &'a [f32],
    pub(super) error_raw: &'a [f32],
    pub(super) ruin_rgb: &'a [bool],
    pub(super) weight: &'a [f32],
    pub(super) area: Option<Rect>,
    pub(super) clears: Option<Rect>,
    pub(super) width: usize,
    pub(super) lambda: f32,
    pub(super) k: usize,
    pub(super) compat: Compat,
    pub(super) stop: Option<&'a dyn Stop>,
    pub(super) retain: bool,
}

pub(super) struct TrialResult {
    pub(super) cost: f32,
    pub(super) encoded: Option<Box<TrialEncoding>>,
}

pub(super) struct TrialEncoding {
    pub(super) coded: Coded,
    pub(super) table: Option<LocalColours>,
}

#[derive(Default)]
pub(super) struct TrialBuffers {
    pub(super) classes: Vec<u8>,
    pub(super) ids: Vec<u32>,
    pub(super) class: Vec<u8>,
    pub(super) weight: Vec<f32>,
    pub(super) error: Vec<f32>,
    pub(super) indices: Vec<u8>,
}

pub(super) fn reuse<T>(values: &mut Vec<T>, length: usize) {
    values.clear();
    values.reserve_exact(length);
}

pub(super) fn trial_cost(
    input: &TrialInput<'_>,
    choice: usize,
    scratch: &mut Scratch,
    work: &mut LocalWork,
    buffers: &mut TrialBuffers,
) -> Result<TrialResult, Failure> {
    let local = choice.checked_sub(1);
    let fitted = local.map(|i| {
        work.fit(
            input.analysis,
            input.ladder[i].1.clone(),
            input.counted,
            input.k,
        )
    });
    let view = match &fitted {
        None => View {
            colours: input.global.colours,
            palette_f: input.global.palette_f,
            shortlist: input.global.shortlist,
            nearest_d2: input.global.nearest_d2,
            k: input.global.k,
        },
        Some(table) => View {
            colours: &table.palette.colours,
            palette_f: &table.palette_f,
            shortlist: &work.shortlist,
            nearest_d2: &work.nearest_d2,
            k: table.k,
        },
    };
    let params = Params {
        selected_error: false,
        lambda: input.lambda,
        gain: DITHER_GAIN,
        min_code_size: view.min_code_size(),
        t: view.t_symbol(),
        free_bits: FREE_BITS,
        eager_clear: input.compat == Compat::Conservative,
        search: Search::new(view.k, 16, 1),
    };
    let tables = Tables {
        lab: &input.prepared.lab_f,
        shortlist: view.shortlist,
        palette: view.palette_f,
    };
    let mut ephemeral = TrialBuffers::default();
    let buffers = if input.ids.len() <= FOUR_TRIAL_CANVAS {
        buffers
    } else {
        &mut ephemeral
    };
    let TrialBuffers {
        classes,
        ids: local_ids,
        class: local_class,
        weight: local_weight,
        error: local_error,
        indices,
    } = buffers;
    reuse(classes, input.classes.len());
    classes.extend_from_slice(input.classes);
    let mut draw = Bounds::default();
    if let Some(a) = input.area {
        for y in a.rows() {
            for x in a.left()..a.right() {
                let p = y * input.width + x;
                match input.base[p] {
                    NO_SCREEN => draw.add(x, y),
                    SHOWN => {
                        let id = input.ids[p] as usize;
                        let near = view.nearest_d2[id];
                        let ruined = input.ruin_rgb[p]
                            && (local.is_none()
                                || input.error_raw[p] > RUIN_RATIO * near + RUIN_FLOOR);
                        if ruined
                            || input.lambda * input.weight[p] * (input.error_raw[p] - near)
                                > DRAW_BITS
                        {
                            classes[p] = NO_T;
                            draw.add(x, y);
                        } else if input.lambda * input.screen_error[p] <= KEEP_BITS {
                            classes[p] = MUST_T;
                        } else {
                            classes[p] = FREE;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let rect = match (draw.rect(), input.clears) {
        (Some(a), Some(b)) => a.union(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => Rect {
            x: 0,
            y: 0,
            w: 1,
            h: 1,
        },
    };
    let rw = usize::from(rect.w);
    reuse(local_ids, rect.area());
    reuse(local_class, rect.area());
    reuse(local_weight, rect.area());
    reuse(local_error, rect.area());
    for y in rect.rows() {
        let row = y * input.width;
        let span = row + rect.left()..row + rect.right();
        local_ids.extend_from_slice(&input.ids[span.clone()]);
        local_class.extend_from_slice(&classes[span.clone()]);
        local_error.extend_from_slice(&input.screen_error[span.clone()]);
        local_weight.extend_from_slice(&input.weight[span]);
    }
    reuse(indices, rw * usize::from(rect.h));
    indices.resize(rw * usize::from(rect.h), 0);
    let field = Field {
        width: rw,
        ids: local_ids,
        class: local_class,
        weight: local_weight,
        screen_error: local_error,
    };
    let codes = rd_parse::parse_frame(scratch, &field, &tables, &params, input.stop, indices)
        .map_err(|_| Failure::Stopped)?;
    let data_len = lzw::packed_len(&codes, params.min_code_size);
    let mut distortion = 0f32;
    for (line, y) in rect.rows().enumerate() {
        for x in 0..rw {
            let symbol = indices[line * rw + x];
            if symbol == view.t_symbol() {
                continue;
            }
            let p = y * input.width + rect.left() + x;
            let i = line * rw + x;
            let target = input.prepared.lab_f[local_ids[i] as usize];
            let shown = view.palette_f[usize::from(symbol)];
            let e = [
                target[0] - shown[0],
                target[1] - shown[1],
                target[2] - shown[2],
            ];
            distortion += local_weight[i] * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            if input.base[p] != NO_SCREEN {
                distortion -= input.screen_error[p];
            }
        }
    }
    let mut bits = data_len as f32 * 8.0;
    if local.is_some() {
        bits += write::table_bytes(view.colours.len() + 1) as f32 * 8.0;
    }
    let rate_weight = if input.analysis.quiet && local.is_some() {
        QUIET_LOCAL_RATE_WEIGHT
    } else {
        1.0
    };
    let cost = rate_weight * bits + input.lambda * distortion;
    let encoded = input.retain.then(|| {
        let data = lzw::pack(&codes, params.min_code_size);
        debug_assert_eq!(data.len(), data_len);
        Box::new(TrialEncoding {
            coded: Coded {
                rect,
                data,
                indices: std::mem::take(indices),
                cost,
                local,
            },
            table: fitted.map(|table| (table.palette.colours, table.palette_f)),
        })
    });
    Ok(TrialResult { cost, encoded })
}

#[cfg(feature = "parallel")]
pub(super) type TrialWorker<'a> = (&'a mut Scratch, &'a mut LocalWork, &'a mut TrialBuffers);

#[cfg(feature = "parallel")]
pub(super) fn trial_costs(
    input: &TrialInput<'_>,
    count: usize,
    first: TrialWorker<'_>,
    second: TrialWorker<'_>,
    extra: Option<(TrialWorker<'_>, TrialWorker<'_>)>,
) -> Vec<Result<TrialResult, Failure>> {
    if let Some((third, fourth)) = extra {
        let choice = |at| if at == 0 { 0 } else { count - at };
        let mut costs = Vec::with_capacity(count);
        for at in (0..count).step_by(4) {
            let ((a, b), (c, d)) = rayon::join(
                || {
                    rayon::join(
                        || {
                            Some((
                                choice(at),
                                trial_cost(input, choice(at), first.0, first.1, first.2),
                            ))
                        },
                        || {
                            (at + 1 < count).then(|| {
                                (
                                    choice(at + 1),
                                    trial_cost(input, choice(at + 1), second.0, second.1, second.2),
                                )
                            })
                        },
                    )
                },
                || {
                    rayon::join(
                        || {
                            (at + 2 < count).then(|| {
                                (
                                    choice(at + 2),
                                    trial_cost(input, choice(at + 2), third.0, third.1, third.2),
                                )
                            })
                        },
                        || {
                            (at + 3 < count).then(|| {
                                (
                                    choice(at + 3),
                                    trial_cost(input, choice(at + 3), fourth.0, fourth.1, fourth.2),
                                )
                            })
                        },
                    )
                },
            );
            costs.extend([a, b, c, d].into_iter().flatten());
        }
        costs.sort_unstable_by_key(|(choice, _)| *choice);
        return costs.into_iter().map(|(_, cost)| cost).collect();
    }
    let mut costs = Vec::with_capacity(count);
    for choice in (0..count).step_by(2) {
        if choice + 1 < count {
            let (a, b) = rayon::join(
                || trial_cost(input, choice, first.0, first.1, first.2),
                || trial_cost(input, choice + 1, second.0, second.1, second.2),
            );
            costs.push(a);
            costs.push(b);
        } else {
            costs.push(trial_cost(input, choice, first.0, first.1, first.2));
        }
    }
    costs
}

