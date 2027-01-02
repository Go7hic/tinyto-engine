use super::*;
use crate::lzw::pack;
use crate::testutil::{decode_indices, Rng};

#[test]
fn selected_symbol_carry_agrees_between_expansion_and_evaluation() {
    let field = Field {
        width: 3,
        ids: &[0, 0, 0],
        class: &[FREE, MUST_T, NO_T],
        weight: &[1.0; 3],
        screen_error: &[0.0; 3],
    };
    let tables = Tables {
        lab: &[[50.0, 0.0, 0.0]],
        shortlist: &[0, 1],
        palette: &[[50.0, 0.0, 0.0], [70.0, -40.0, 3.0]],
    };
    let distances = Distances::default();
    let cx = Ctx {
        n: 3,
        w: 3,
        k: 2,
        field: &field,
        tables: &tables,
        lambda: 1.0,
        gain: 0.6,
        carry_share: 0.6 * 7.0 / 16.0,
        selected_error: true,
        t: 2,
        free: &[],
        distances: &distances,
    };
    let mut dict = Dict::new();
    dict.reset(4, 2);
    let mut level = Level::new();
    let diff = [[0.0; 3]; 3];
    expand::<true>(&cx, &dict, &diff, &mut level, 0, true);
    for kid in &level.kids[..level.count] {
        let (_, carry, _) = evaluate::<false, true>(
            &cx,
            &diff,
            &[kid.symbol],
            0,
            0,
            [0.0; 3],
            3.0,
            f32::INFINITY,
        )
        .unwrap();
        assert_eq!(carry, kid.carry);
    }
    let changed = level.kids[..level.count]
        .iter()
        .find(|kid| kid.symbol == 1)
        .unwrap();
    for (actual, expected) in changed.carry.iter().zip([-3.9375, 3.9375, -0.7875]) {
        assert!((actual - expected).abs() < 0.000001);
    }
    assert_eq!(
        level.kids[..level.count]
            .iter()
            .find(|kid| kid.symbol == 0)
            .unwrap()
            .carry,
        [0.0; 3]
    );
    let (_, carry, _) =
        evaluate::<false, true>(&cx, &diff, &[1, 2], 0, 0, [0.0; 3], 3.0, f32::INFINITY)
            .unwrap();
    assert_eq!(carry, [0.0; 3]);
    assert!(
        evaluate::<false, true>(&cx, &diff, &[1], 1, 1, [0.0; 3], 3.0, f32::INFINITY).is_none()
    );
    assert!(
        evaluate::<false, true>(&cx, &diff, &[2], 2, 2, [0.0; 3], 3.0, f32::INFINITY).is_none()
    );
    let params = Params {
        lambda: 1.0,
        gain: 0.6,
        selected_error: true,
        min_code_size: 2,
        t: 2,
        eager_clear: false,
        search: Search::new(2, 16, 1),
        free_bits: 0.5,
    };
    assert!(!zero_diffusion(&field, &tables, &params));
}

#[test]
fn direct_dictionary_keeps_first_entry_and_clears_by_generation() {
    let mut dict = Dict::new();
    dict.reset(4, 3);
    assert_eq!(dict.table.len(), usize::from(TABLE_SIZE) * 4);
    assert_eq!(dict.get(1, 2), NONE);
    assert!(!dict.has_children(1));
    dict.add(1, 2);
    assert_eq!(dict.get(1, 2), 6);
    assert!(dict.has_children(1));
    dict.add(1, 2);
    assert_eq!(dict.get(1, 2), 6);
    dict.add(6, 3);
    assert_eq!(dict.get(6, 3), 8);
    dict.reset(4, 3);
    assert_eq!(dict.get(1, 2), NONE);
    assert_eq!(dict.get(6, 3), NONE);
    assert!(!dict.has_children(1));
    assert!(!dict.has_children(6));
    dict.add(1, 2);
    assert_eq!(dict.get(1, 2), 6);
    assert!(dict.has_children(1));

    dict.reset(16, 15);
    assert_eq!(dict.table.len(), usize::from(TABLE_SIZE) * 16);
    assert_eq!(dict.get(1, 2), NONE);
    dict.add(1, 2);
    assert_eq!(dict.get(1, 2), 18);
    dict.reset(4, 3);
    assert_eq!(dict.get(1, 2), NONE);
    assert!(!dict.has_children(1));
    dict.add(1, 2);
    assert_eq!(dict.get(1, 2), 6);

    dict.generation = MAX_GENERATION;
    dict.reset(4, 3);
    assert_eq!(dict.generation, 1);
    assert_eq!(dict.get(1, 2), NONE);
    assert!(!dict.has_children(1));
}

#[test]
fn dictionary_rows_match_first_entry_maps_across_width_changes_and_wraps() {
    use std::collections::{HashMap, HashSet};
    let mut dict = Dict::new();
    let mut rng = Rng(0xD1C7);
    for round in 0..48 {
        let clear = 1 << (2 + (round * 5) % 7);
        if round % 9 == 0 {
            dict.generation = MAX_GENERATION;
        }
        dict.reset(clear, (clear - 1) as u8);
        let mut expected = HashMap::new();
        let mut parents = HashSet::new();
        while dict.next < u32::from(TABLE_SIZE) {
            let mut prefix = rng.next() as u32 % dict.next;
            if prefix == clear || prefix == clear + 1 {
                prefix = 0;
            }
            let symbol = (rng.next() as u32 % clear) as u8;
            expected.entry((prefix, symbol)).or_insert(dict.next);
            parents.insert(prefix);
            dict.add(prefix, symbol);
            for (code, suffix) in [
                (prefix, symbol),
                (0, symbol),
                (4095, symbol),
                (prefix, ((u32::from(symbol) + 1) % clear) as u8),
            ] {
                assert_eq!(
                    dict.get(code, suffix),
                    expected.get(&(code, suffix)).copied().unwrap_or(NONE)
                );
                assert_eq!(dict.has_children(code), parents.contains(&code));
            }
        }
    }
    assert!(dict.table.capacity() * std::mem::size_of::<u16>() <= 2 * 1024 * 1024);
}

#[test]
fn dictionary_transparency_matches_the_defined_strings() {
    let mut rng = Rng(257);
    let mut dict = Dict::new();
    let mut string = Vec::new();
    for (clear, t) in [(4, 3), (16, 7), (256, 255), (256, 0), (4, 1)] {
        dict.reset(clear, t);
        for _ in 0..10000 {
            if dict.next == u32::from(TABLE_SIZE) {
                dict.reset(clear, t);
            }
            let entry = rng.below(u64::from(dict.next - 2)) as u32;
            let prev = if entry < clear { entry } else { entry + 2 };
            let suffix = rng.below(u64::from(clear)) as u8;
            dict.add(prev, suffix);
            let code = dict.next - 1;
            dict.string(code, &mut string);
            let expected = u8::from(string.iter().all(|&symbol| symbol == t));
            assert_eq!(dict.all_t[code as usize], expected);
        }
    }
}

/// A palette of `colours` grey-ish entries, T after them, and a field of random pixels.
struct Setup {
    lab: Vec<V3>,
    shortlist: Vec<u8>,
    palette: Vec<V3>,
    ids: Vec<u32>,
    class: Vec<u8>,
    weight: Vec<f32>,
    screen_error: Vec<f32>,
    t: u8,
    mcs: u8,
}

#[test]
fn row_bands_decode_and_match_serial_execution() {
    let (width, height) = (129usize, 65usize);
    let mut rng = Rng(0xBAAD_C001);
    let s = setup(&mut rng, width * height, width, 31, 3, 5);
    let field = Field {
        width,
        ids: &s.ids,
        class: &s.class,
        weight: &s.weight,
        screen_error: &s.screen_error,
    };
    let tables = Tables {
        lab: &s.lab,
        shortlist: &s.shortlist,
        palette: &s.palette,
    };
    for eager_clear in [false, true] {
        for lambda in [0.0, 0.03, 1.2] {
            let params = Params {
                selected_error: false,
                lambda,
                gain: 0.75,
                min_code_size: s.mcs,
                t: s.t,
                eager_clear,
                search: Search::new(3, 48, 4),
                free_bits: 0.8,
            };
            let run = |paired: bool| {
                let mut first = Scratch::new();
                let mut second = Scratch::new();
                let mut indices = vec![255; s.ids.len()];
                let codes = parse_two_bands(
                    &mut first,
                    paired.then_some(&mut second),
                    &field,
                    &tables,
                    &params,
                    None,
                    &mut indices,
                )
                .unwrap();
                assert_eq!(
                    decode_indices(&codes, s.mcs, width as u16, height as u16).unwrap(),
                    indices
                );
                for (&class, &index) in s.class.iter().zip(&indices) {
                    assert!(index <= s.t);
                    if class == MUST_T {
                        assert_eq!(index, s.t);
                    } else if class == NO_T {
                        assert_ne!(index, s.t);
                    }
                }
                (codes, indices)
            };
            let serial = run(false);
            #[cfg(feature = "parallel")]
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                assert_eq!(serial, pool.install(|| run(true)));
            }
            #[cfg(not(feature = "parallel"))]
            assert_eq!(serial, run(true));
        }
    }
}

#[test]
fn row_bands_share_a_latched_stop_request() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Pulse(AtomicUsize);
    impl Stop for Pulse {
        fn should_stop(&self) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed) == 2
        }
    }
    let mut rng = Rng(0x570F_BAAD);
    let s = setup(&mut rng, 129 * 65, 129, 15, 3, 5);
    let field = Field {
        width: 129,
        ids: &s.ids,
        class: &s.class,
        weight: &s.weight,
        screen_error: &s.screen_error,
    };
    let tables = Tables {
        lab: &s.lab,
        shortlist: &s.shortlist,
        palette: &s.palette,
    };
    let params = Params {
        selected_error: false,
        lambda: 0.3,
        gain: 0.75,
        min_code_size: s.mcs,
        t: s.t,
        eager_clear: false,
        search: Search::new(3, 48, 4),
        free_bits: 0.8,
    };
    let pulse = Pulse(AtomicUsize::new(0));
    let result = parse_two_bands(
        &mut Scratch::new(),
        Some(&mut Scratch::new()),
        &field,
        &tables,
        &params,
        Some(&pulse),
        &mut vec![0; s.ids.len()],
    );
    assert!(result.is_err());
    assert!(pulse.0.load(Ordering::Relaxed) >= 3);
}

fn setup(rng: &mut Rng, n: usize, _width: usize, colours: usize, k: usize, runs: u64) -> Setup {
    let palette_len = colours + 1;
    let mut palette: Vec<V3> = (0..colours)
        .map(|i| {
            [
                (i * 100 / colours) as f32,
                (i % 7) as f32 - 3.0,
                (i % 5) as f32 - 2.0,
            ]
        })
        .collect();
    palette.push([0.0; 3]);
    // Source colours: palette entries plus noise, as ids into a table of 64 colours.
    let source: Vec<V3> = (0..64)
        .map(|_| {
            let base = palette[rng.below(colours as u64) as usize];
            [
                base[0] + rng.below(5) as f32 * 0.3,
                base[1] + 0.5,
                base[2] - 0.5,
            ]
        })
        .collect();
    let mut lab = vec![[0.0; 3]];
    lab.extend(source.iter().copied());
    let mut shortlist = vec![0u8; lab.len() * k];
    for id in 1..lab.len() {
        let mut order: Vec<usize> = (0..colours).collect();
        order.sort_by(|&a, &b| {
            d2(sub(lab[id], palette[a]))
                .partial_cmp(&d2(sub(lab[id], palette[b])))
                .unwrap()
        });
        for q in 0..k {
            shortlist[id * k + q] = order[q] as u8;
        }
    }
    let mut ids = Vec::with_capacity(n);
    let mut class = Vec::with_capacity(n);
    let mut id = 1u32;
    for _ in 0..n {
        if rng.below(runs) == 0 {
            id = 1 + rng.below(64) as u32;
        }
        ids.push(id);
        class.push(match rng.below(10) {
            0 => NO_T,
            1..=4 => FREE,
            _ => FREE,
        });
    }
    // Some transparent pixels.
    for p in 0..n {
        if rng.below(40) == 0 {
            ids[p] = 0;
            class[p] = MUST_T;
        }
    }
    Setup {
        lab,
        shortlist,
        palette,
        ids,
        class,
        weight: (0..n).map(|_| 1.0).collect(),
        screen_error: (0..n).map(|_| 3.0 + rng.below(20) as f32).collect(),
        t: colours as u8,
        mcs: crate::lzw::min_code_size(palette_len),
    }
}

fn run(
    setup: &Setup,
    width: usize,
    lambda: f32,
    search: Search,
    eager: bool,
) -> (Vec<u16>, Vec<u8>) {
    let field = Field {
        width,
        ids: &setup.ids,
        class: &setup.class,
        weight: &setup.weight,
        screen_error: &setup.screen_error,
    };
    let tables = Tables {
        lab: &setup.lab,
        shortlist: &setup.shortlist,
        palette: &setup.palette,
    };
    let params = Params {
        selected_error: false,
        lambda,
        gain: 0.6,
        min_code_size: setup.mcs,
        t: setup.t,
        eager_clear: eager,
        search,
        free_bits: 0.5,
    };
    let mut scratch = Scratch::new();
    let mut indices = vec![0u8; setup.ids.len()];
    let codes =
        parse_frame(&mut scratch, &field, &tables, &params, None, &mut indices).unwrap();
    (codes, indices)
}

fn assert_decodes_to(codes: &[u16], mcs: u8, width: usize, indices: &[u8]) {
    let height = indices.len() / width;
    let decoded = decode_indices(codes, mcs, width as u16, height as u16).expect("decodes");
    assert_eq!(
        decoded, indices,
        "the decoder reads the symbols the parse chose"
    );
}

#[test]
fn greedy_candidates_keep_the_first_tie_and_the_initial_unordered_candidate() {
    let cases: &[(&[f32], u32)] = &[
        (&[1.0, 1.0, 0.5, 0.5], 2),
        (&[f32::NAN, f32::MAX, f32::INFINITY], 0),
        (&[f32::NAN, 2.0, 2.0, f32::NAN], 1),
        (&[f32::INFINITY, f32::MAX, f32::MAX], 0),
        (&[f32::MAX, f32::INFINITY, 1.0], 2),
        (&[0.0, -0.0], 0),
        (&[-0.0, 0.0], 0),
        (
            &[
                f32::INFINITY,
                f32::NAN,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ],
            2,
        ),
    ];
    for &(scores, expected) in cases {
        let mut out = Vec::new();
        let mut best = f32::MAX;
        for (code, &per_pixel) in scores.iter().enumerate() {
            keep_candidate::<true>(
                &mut out,
                &mut best,
                Cand {
                    code: code as u32,
                    per_pixel,
                    ..Default::default()
                },
            );
        }
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].code, expected);
        assert_eq!(
            out[0].per_pixel.to_bits(),
            scores[expected as usize].to_bits()
        );
    }
}

#[test]
fn transparent_walk_and_commit_match_the_reference() {
    for (seed, width, colours) in [(81, 31, 3), (82, 128, 31), (83, 257, 255)] {
        let mut rng = Rng(seed);
        let n = width * 700;
        let mut s = setup(&mut rng, n, width, colours, 3, 1);
        for at in 0..n {
            // Fill and clear dictionaries, then cross rows with long mandatory runs.
            // Positive-error T and optional T delimit other runs.
            let p = at % 32768;
            s.class[at] = match p {
                0..10000 => NO_T,
                18250..19001 => MUST_T,
                19001..23000 => FREE,
                _ => MUST_T,
            };
            s.screen_error[at] = if (18250..19001).contains(&p) {
                (1 + p % 7) as f32 * 0.037
            } else {
                0.0
            };
        }
        let field = Field {
            width,
            ids: &s.ids,
            class: &s.class,
            weight: &s.weight,
            screen_error: &s.screen_error,
        };
        let tables = Tables {
            lab: &s.lab,
            shortlist: &s.shortlist,
            palette: &s.palette,
        };
        for eager_clear in [false, true] {
            for topk in [1, 4] {
                for free_bits in [-0.1, 0.5] {
                    for lambda in [0.02, 2.0] {
                        let params = Params {
                            selected_error: false,
                            lambda,
                            gain: 0.6,
                            min_code_size: s.mcs,
                            t: s.t,
                            eager_clear,
                            search: Search::new(3, 16, topk),
                            free_bits,
                        };
                        let mut reference = vec![0; n];
                        let mut optimized = vec![0; n];
                        let before = parse_frame_inner::<false, false>(
                            &mut Scratch::new(),
                            &field,
                            &tables,
                            &params,
                            None,
                            &mut reference,
                        )
                        .unwrap();
                        let after = parse_frame_inner::<true, true>(
                            &mut Scratch::new(),
                            &field,
                            &tables,
                            &params,
                            None,
                            &mut optimized,
                        )
                        .unwrap();
                        assert_eq!(
                        before, after,
                        "seed {seed}, eager {eager_clear}, topk {topk}, free {free_bits}, lambda {lambda}"
                    );
                        assert_eq!(reference, optimized);
                        assert_decodes_to(&after, s.mcs, width, &optimized);
                    }
                }
            }
        }
    }
}

#[test]
fn parse_streams_match_the_reference_fingerprints() {
    // Codes, chosen pixels and packing are deterministic, including carry, tie-breaking,
    // dictionary clears and the per-pixel shortlist rule for KwKwK.
    let hash = |bytes: Vec<u8>| {
        bytes.into_iter().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
    };
    let mut actual = Vec::new();
    for (seed, colours, k, lambda) in [(1, 3, 2, 0.5), (3, 40, 8, 1.0), (5, 255, 16, 0.05)] {
        let mut rng = Rng(seed);
        let s = setup(&mut rng, 37 * 540, 37, colours, k, 5);
        for (budget, top, eager) in [(16, 1, false), (48, 4, true), (128, 8, false)] {
            let (codes, indices) = run(&s, 37, lambda, Search::new(k, budget, top), eager);
            actual.push((
                hash(codes.iter().flat_map(|c| c.to_le_bytes()).collect()),
                hash(indices),
                hash(pack(&codes, s.mcs)),
            ));
        }
    }
    assert_eq!(
        actual,
        vec![
            (
                2693054804693132842,
                18296693258146014300,
                2522494144700131681
            ),
            (
                9184388554123923128,
                6700404364791353910,
                10298315202447662332
            ),
            (996328560035253758, 5533536030534769043, 6247551267012592212),
            (11219077561305664743, 265152812095728451, 368353634065397810),
            (
                15963802266141179970,
                4528258749610142384,
                18068798841097783763
            ),
            (
                13082378458305661351,
                16243353008350259779,
                13515565008819924219
            ),
            (
                8765184913028117802,
                14857482379360521147,
                15464904820853478770
            ),
            (
                5053090514810923594,
                3956752622688862759,
                10729680436187894702
            ),
            (
                2717628418433493609,
                1660538777745355992,
                10735030243499559243
            )
        ]
    );
}

#[test]
fn what_the_parse_chose_is_what_a_decoder_reads() {
    for (seed, colours, k, lambda) in [
        (1u64, 3usize, 2usize, 0.5f32),
        (2, 14, 4, 0.3),
        (3, 40, 8, 1.0),
        (4, 100, 8, 3.0),
        (5, 255, 16, 0.05),
    ] {
        let mut rng = Rng(seed);
        let width = 37;
        let s = setup(&mut rng, 37 * 540, width, colours, k.min(colours), 5);
        for (search, eager) in [
            (Search::new(k.min(colours), 16, 1), false),
            (Search::new(k.min(colours), 48, 4), true),
            (Search::new(k.min(colours), 128, 8), false),
        ] {
            let (codes, indices) = run(&s, width, lambda, search, eager);
            assert_decodes_to(&codes, s.mcs, width, &indices);
            // The classes and the per-pixel shortlist are respected, even by KwKwK.
            for (p, &symbol) in indices.iter().enumerate() {
                match s.class[p] {
                    MUST_T => assert_eq!(symbol, s.t),
                    NO_T => assert_ne!(symbol, s.t),
                    _ => {}
                }
                if symbol != s.t {
                    let id = s.ids[p] as usize;
                    assert!(
                        s.shortlist[id * search.k..id * search.k + search.k].contains(&symbol),
                        "colour {symbol} at {p} is outside the source colour's shortlist"
                    );
                }
            }
        }
    }
}

#[test]
fn full_tables_clears_and_runs_survive() {
    // Long frames with few colours fill the dictionary many times over.
    let mut rng = Rng(77);
    let width = 64;
    let s = setup(&mut rng, 64 * 4700, width, 3, 3, 30);
    for eager in [true, false] {
        let (codes, indices) = run(&s, width, 0.4, Search::new(3, 48, 4), eager);
        assert_decodes_to(&codes, s.mcs, width, &indices);
        let clears = codes.iter().filter(|&&c| c == 1u16 << s.mcs).count();
        if eager {
            assert!(clears > 1, "eager clears after the table fills");
        }
    }
}

#[test]
fn a_higher_lambda_spends_more_bits_for_less_error() {
    let mut rng = Rng(9);
    let width = 50;
    let s = setup(&mut rng, 50 * 600, width, 60, 8, 3);
    let search = Search::new(8, 48, 4);
    let error = |indices: &[u8]| -> f64 {
        indices
            .iter()
            .enumerate()
            .map(|(p, &symbol)| {
                if symbol == s.t {
                    f64::from(s.screen_error[p])
                } else {
                    f64::from(d2(sub(
                        s.lab[s.ids[p] as usize],
                        s.palette[usize::from(symbol)],
                    )))
                }
            })
            .sum()
    };
    let (low_codes, low) = run(&s, width, 0.02, search, false);
    let (high_codes, high) = run(&s, width, 20.0, search, false);
    assert!(pack(&high_codes, s.mcs).len() >= pack(&low_codes, s.mcs).len());
    assert!(error(&high) <= error(&low));
}

#[test]
fn cached_free_choices_match_uncached_costs_at_float_edges() {
    let mut palette: Vec<V3> = (0..16)
        .map(|i| [i as f32 * 0.25, i as f32 - 7.0, i as f32 * -0.125])
        .collect();
    palette[0] = [-0.0, 0.0, -0.0];
    palette[1] = palette[0];
    let lab = [
        [-0.0, -0.0, 0.0],
        [f32::from_bits(1), 0.0, 0.0],
        [0.5, -0.25, 2.0],
        [f32::MAX, 0.0, 0.0],
        palette[5],
        [f32::NAN, 0.0, 0.0],
    ];
    let ids = [0, 1, 2, 3, 4, 5];
    let classes = [FREE, NO_T, MUST_T, FREE, NO_T, FREE];
    let screen = [0.0, 0.5, 1.0, 3.0, f32::INFINITY, f32::NAN];
    for k in [4, 7, 8, 15, 16] {
        let shortlist: Vec<u8> = (0..lab.len() * k).map(|n| (n % 16) as u8).collect();
        let tables = Tables {
            lab: &lab,
            shortlist: &shortlist,
            palette: &palette,
        };
        let mut cache = Distances::default();
        cache.prepare_fixed(&shortlist, &palette, &lab, k, true);
        for weight in [0.0, f32::MIN_POSITIVE, 0.125, 1.0, 7.5] {
            let weights = [weight; 6];
            let field = Field {
                width: 3,
                ids: &ids,
                class: &classes,
                weight: &weights,
                screen_error: &screen,
            };
            for lambda in [0.0, 0.02, 2.0, 64.0, f32::INFINITY] {
                let params = Params {
                    selected_error: false,
                    lambda,
                    gain: 0.6,
                    min_code_size: 5,
                    t: 16,
                    eager_clear: false,
                    search: Search::new(k, 48, 4),
                    free_bits: 0.5,
                };
                for at in 0..ids.len() {
                    let reference = free_symbols::<true>(&field, &tables, &params, &cache, at);
                    let actual = free_symbols::<false>(&field, &tables, &params, &cache, at);
                    assert_eq!(reference.symbols, actual.symbols);
                    assert_eq!(reference.count, actual.count);
                }
            }
        }
    }
}

#[test]
fn exact_shortlists_preserve_the_full_diffusion_parse() {
    let mut rng = Rng(0x0D1F_F051);
    let mut before = Scratch::new();
    let mut after = Scratch::new();
    for (width, height) in [(3, 7), (37, 140)] {
        let n = width * height;
        for k in [4, 8, 16] {
            let mut s = setup(&mut rng, n, width, 63, k, 3);
            s.ids[0] = 1;
            s.class[0] = NO_T;
            s.palette[0] = [-0.0, 0.0, -0.0];
            s.palette[1] = s.palette[0];
            for (at, weight) in s.weight.iter_mut().enumerate() {
                *weight = [0.0, 0.125, 0.5, 1.0, 1.25, 2.0, 7.5][at % 7];
            }
            for id in 1..s.lab.len() {
                s.lab[id] = s.palette[usize::from(s.shortlist[id * k])];
            }
            s.lab[0] = [f32::NAN; 3]; // Only MustT pixels use this id.
            for (lambda, topk, eager_clear) in
                [(0.02, 1, false), (2.0, 4, false), (64.0, 1, true)]
            {
                let params = Params {
                    selected_error: false,
                    lambda,
                    gain: 0.6,
                    min_code_size: s.mcs,
                    t: s.t,
                    eager_clear,
                    search: Search::new(k, 48, topk),
                    free_bits: 0.5,
                };
                let field = Field {
                    width,
                    ids: &s.ids,
                    class: &s.class,
                    weight: &s.weight,
                    screen_error: &s.screen_error,
                };
                let tables = Tables {
                    lab: &s.lab,
                    shortlist: &s.shortlist,
                    palette: &s.palette,
                };
                assert!(zero_diffusion(&field, &tables, &params));
                let mut reference = vec![0; n];
                let mut optimized = vec![0; n];
                let reference_codes = parse_frame_diffusion::<true, true, true>(
                    &mut before,
                    &field,
                    &tables,
                    &params,
                    None,
                    &mut reference,
                )
                .unwrap();
                let actual_codes = parse_frame_inner::<true, true>(
                    &mut after,
                    &field,
                    &tables,
                    &params,
                    None,
                    &mut optimized,
                )
                .unwrap();
                assert_eq!(reference_codes, actual_codes);
                assert_eq!(reference, optimized);
                assert_decodes_to(&actual_codes, s.mcs, width, &optimized);
                assert!(after.diff.is_empty());
                for gain in [0.0, -0.0, -0.5, f32::MAX, f32::INFINITY, f32::NAN] {
                    let other = Params { gain, ..params };
                    assert!(!zero_diffusion(&field, &tables, &other));
                }
            }
            // A nonzero component cannot be discarded even if its square underflows.
            let first = usize::from(s.shortlist[k]);
            s.palette[first] = [0.0; 3];
            s.lab[1] = [f32::from_bits(1), 0.0, 0.0];
            let field = Field {
                width,
                ids: &s.ids,
                class: &s.class,
                weight: &s.weight,
                screen_error: &s.screen_error,
            };
            let tables = Tables {
                lab: &s.lab,
                shortlist: &s.shortlist,
                palette: &s.palette,
            };
            let params = Params {
                selected_error: false,
                lambda: 2.0,
                gain: 0.6,
                min_code_size: s.mcs,
                t: s.t,
                eager_clear: false,
                search: Search::new(k, 48, 4),
                free_bits: 0.5,
            };
            assert!(!zero_diffusion(&field, &tables, &params));
            // Reusing zero-path scratch must restore a fresh plane on the full path.
            let mut reference = vec![0; n];
            let mut optimized = vec![0; n];
            let reference_codes = parse_frame_diffusion::<true, true, true>(
                &mut before,
                &field,
                &tables,
                &params,
                None,
                &mut reference,
            )
            .unwrap();
            let actual_codes = parse_frame_inner::<true, true>(
                &mut after,
                &field,
                &tables,
                &params,
                None,
                &mut optimized,
            )
            .unwrap();
            assert_eq!(reference_codes, actual_codes);
            assert_eq!(reference, optimized);
            assert_eq!(after.diff.len(), n);
        }
    }
}

#[test]
fn nearest_errors_match_full_scan_at_zero_and_float_edges() {
    let reference = |tables: &Tables<'_>, id: usize, k: usize, v: V3| {
        let mut best = f32::MAX;
        let mut chosen = [0.0; 3];
        for &symbol in &tables.shortlist[id * k..id * k + k] {
            let p = tables.palette[usize::from(symbol)];
            let e = [v[0] - p[0], v[1] - p[1], v[2] - p[2]];
            let distance = (e[0] * e[0] + e[1] * e[1]) + e[2] * e[2];
            if distance < best {
                best = distance;
                chosen = e;
            }
        }
        chosen.map(f32::to_bits)
    };
    let mut rng = Rng(0x0E_A2357);
    for round in 0..64 {
        let mut palette: Vec<V3> = (0..16)
            .map(|_| std::array::from_fn(|_| rng.below(2049) as f32 * 0.125 - 64.0))
            .collect();
        if round % 2 == 0 {
            palette[0] = [-0.0, 0.0, -0.0];
            palette[1] = palette[0];
            palette[2] = [f32::from_bits(1), -f32::from_bits(1), 0.0];
            palette[3] = [f32::MAX, 0.0, 0.0];
            palette[4] = [f32::NAN, 0.0, 0.0];
        }
        for k in [0, 1, 3, 4, 7, 8, 15, 16] {
            let shortlist: Vec<u8> = (0..4)
                .flat_map(|id| (0..k).map(move |n| ((n + id * 3) % 16) as u8))
                .collect();
            let tables = Tables {
                lab: &[[0.0; 3]; 4],
                shortlist: &shortlist,
                palette: &palette,
            };
            let scalar = Distances::default();
            let mut packed = Distances::default();
            packed.prepare(&shortlist, &palette, k, true);
            for id in 0..4 {
                let first = palette[(id * 3) % 16];
                for v in [
                    first,
                    first.map(|x| x + 0.03125),
                    [-0.0, -0.0, 0.0],
                    [f32::from_bits(1), 0.0, 0.0],
                    [f32::MIN_POSITIVE, 0.0, 0.0],
                    [f32::MAX, f32::MAX, 0.0],
                    [f32::INFINITY, 0.0, 0.0],
                    [f32::NAN, 0.0, 0.0],
                ] {
                    let expected = reference(&tables, id, k, v);
                    for cache in [&scalar, &packed] {
                        assert_eq!(
                            nearest_error(&tables, cache, id, k, v).map(f32::to_bits),
                            expected,
                            "round={round} k={k} id={id} v={v:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn equal_distances_keep_the_first_shortlisted_error() {
    let palette = [
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    for shortlist in [[0, 1, 2, 3], [1, 0, 3, 2], [3, 2, 0, 1]] {
        let tables = Tables {
            lab: &[[0.0; 3]],
            shortlist: &shortlist,
            palette: &palette,
        };
        let scalar = Distances::default();
        let mut packed = Distances::default();
        packed.prepare(&shortlist, &palette, 4, true);
        let reference = nearest_error(&tables, &scalar, 0, 4, [0.0; 3]);
        assert_eq!(reference, sub([0.0; 3], palette[usize::from(shortlist[0])]));
        assert_eq!(reference, nearest_error(&tables, &packed, 0, 4, [0.0; 3]));
    }
}

#[test]
fn bounded_evaluation_keeps_winners_and_rejects_ties_at_float_boundaries() {
    let ids = [0; 8];
    let classes = [FREE; 8];
    let screen_error = [0.0, 0.5, 0.25, 2.0, 0.0, 1.0, 0.0, 0.125];
    let lab = [[0.25, 0.5, -0.25]];
    let palette = [[0.0; 3], [1.0, -0.25, 0.5]];
    let tables = Tables {
        lab: &lab,
        shortlist: &[0, 1],
        palette: &palette,
    };
    let distances = Distances::default();
    let symbols = [0, 1, 2, 0, 2, 1, 0, 1];
    let diff = [[0.125, -0.25, 0.5]; 8];
    for weight in [0.0, 1.0 / 255.0, 1.0] {
        let weights = [weight; 8];
        for width in [1, 3, 7] {
            let field = Field {
                width,
                ids: &ids,
                class: &classes,
                weight: &weights,
                screen_error: &screen_error,
            };
            for lambda in [0.0, 0.0625, 1.0, 64.0] {
                let cx = Ctx {
                    selected_error: false,
                    gain: 0.6,
                    n: ids.len(),
                    w: width as u32,
                    k: 2,
                    field: &field,
                    tables: &tables,
                    lambda,
                    carry_share: 0.2625,
                    t: 2,
                    free: &[],
                    distances: &distances,
                };
                let reference = evaluate::<false, true>(
                    &cx,
                    &diff,
                    &symbols,
                    0,
                    0,
                    [0.25; 3],
                    9.0,
                    f32::INFINITY,
                )
                .unwrap();
                let cost = (9.0 + lambda * reference.0) / symbols.len() as f32;
                for ceiling in [
                    0.0,
                    f32::from_bits(cost.to_bits() - 1),
                    cost,
                    f32::from_bits(cost.to_bits() + 1),
                    f32::INFINITY,
                ] {
                    let result = evaluate::<true, true>(
                        &cx, &diff, &symbols, 0, 0, [0.25; 3], 9.0, ceiling,
                    );
                    assert_eq!(result, (cost < ceiling).then_some(reference));
                }
            }
        }
    }
}

#[test]
fn packed_and_scalar_colour_searches_emit_identical_codes() {
    let mut rng = Rng(85327);
    let mut scalar_scratch = Scratch::new();
    let mut packed_scratch = Scratch::new();
    for k in [4, 7, 8, 15, 16] {
        for exact in [false, true] {
            let width = 79;
            let n = width * 130;
            let mut s = setup(&mut rng, n, width, 63, k, 3);
            if exact {
                for id in 1..s.lab.len() {
                    s.lab[id] = s.palette[usize::from(s.shortlist[id * k])];
                }
            }
            let field = Field {
                width,
                ids: &s.ids,
                class: &s.class,
                weight: &s.weight,
                screen_error: &s.screen_error,
            };
            let tables = Tables {
                lab: &s.lab,
                shortlist: &s.shortlist,
                palette: &s.palette,
            };
            for eager_clear in [false, true] {
                for (lambda, topk) in [
                    (0.0, 1),
                    (0.02, 1),
                    (0.02, 4),
                    (2.0, 1),
                    (2.0, 4),
                    (64.0, 1),
                ] {
                    for budget in [0, k + 1, 16, 48, 64] {
                        let params = Params {
                            selected_error: false,
                            lambda,
                            gain: 0.6,
                            min_code_size: s.mcs,
                            t: s.t,
                            eager_clear,
                            search: Search::new(k, budget, topk),
                            free_bits: 0.5,
                        };
                        let mut reference = vec![0; n];
                        let mut optimized = vec![0; n];
                        let before = parse_frame_inner::<false, false>(
                            &mut scalar_scratch,
                            &field,
                            &tables,
                            &params,
                            None,
                            &mut reference,
                        )
                        .unwrap();
                        let after = parse_frame_inner::<true, true>(
                            &mut packed_scratch,
                            &field,
                            &tables,
                            &params,
                            None,
                            &mut optimized,
                        )
                        .unwrap();
                        assert_eq!(
                            before, after,
                            "k={k}, eager={eager_clear}, lambda={lambda}, budget={budget}"
                        );
                        assert_eq!(reference, optimized);
                        assert_decodes_to(&after, s.mcs, width, &optimized);
                    }
                }
            }
        }
    }
}

#[test]
fn the_same_input_gives_the_same_codes() {
    let mut rng = Rng(5);
    let width = 41;
    let s = setup(&mut rng, 41 * 240, width, 30, 8, 4);
    let a = run(&s, width, 0.7, Search::new(8, 48, 4), false);
    let b = run(&s, width, 0.7, Search::new(8, 48, 4), false);
    assert_eq!(a, b);
}

#[test]
fn stop_is_polled_per_row() {
    struct After(std::sync::atomic::AtomicU32);
    impl Stop for After {
        fn should_stop(&self) -> bool {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 3
        }
    }
    let mut rng = Rng(1);
    let s = setup(&mut rng, 5000, 25, 10, 4, 3);
    let field = Field {
        width: 25,
        ids: &s.ids,
        class: &s.class,
        weight: &s.weight,
        screen_error: &s.screen_error,
    };
    let tables = Tables {
        lab: &s.lab,
        shortlist: &s.shortlist,
        palette: &s.palette,
    };
    let params = Params {
        selected_error: false,
        lambda: 1.0,
        gain: 0.6,
        min_code_size: s.mcs,
        t: s.t,
        eager_clear: false,
        search: Search::new(4, 16, 1),
        free_bits: 0.5,
    };
    let stop = After(Default::default());
    let mut indices = vec![0u8; 5000];
    let result = parse_frame(
        &mut Scratch::new(),
        &field,
        &tables,
        &params,
        Some(&stop),
        &mut indices,
    );
    assert!(result.is_err());
}
