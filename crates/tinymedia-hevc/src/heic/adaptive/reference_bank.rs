use super::*;

pub(super) struct ReferenceBank {
    pub(super) samples: Vec<u8>,
    pub(super) dimensions: [usize; 2],
    pub(super) frames: usize,
    pub(super) roles: u8,
}

#[cfg(r358_live_references)]
pub(super) fn replay_keeps_live(reference: i32) -> bool {
    let live = (&crate::scoped_once!([bool; 256], || {
        let mut live = [false; 256];
        if let Ok(field) = crate::preset::tuning_var("R358_LIVE_REFERENCES") {
            if field == "all" {
                live.fill(true);
            } else {
                for position in field.split(',') {
                    let picture = position.parse::<u8>().expect("live reference position");
                    live[usize::from(picture)] = true;
                }
            }
        }
        live
    }));
    u8::try_from(reference).is_ok_and(|poc| live[usize::from(poc)])
}

pub(super) fn replay_reference_bank() -> Option<&'static ReferenceBank> {
    static BANK: std::sync::OnceLock<Option<ReferenceBank>> = std::sync::OnceLock::new();
    BANK.get_or_init(|| ReferenceBank::read("R143_REFERENCE_BANK", "R143_BANK_ROLES")).as_ref()
}

pub(in crate::heic) fn replay_filter_planes(
    poc: u8, reference: u8, dimensions: [usize;2], role: u8,
) -> Option<[&'static [u8];3]> {
    let bank = replay_reference_bank().filter(|bank| bank.roles & role != 0)?;
    #[cfg(r358_live_references)]
    if replay_keeps_live(i32::from(reference)) {
        return None;
    }
    let display = replay_reference_position(role, i32::from(poc), i32::from(reference));
    assert!(dimensions == bank.dimensions && (0..bank.frames as i32).contains(&display));
    let [w,h] = dimensions;
    let area = w*h;
    let offset = 16 + display as usize * (area*3/2);
    let [y, cb, cr] = [offset,offset+area,offset+area+area/4];
    Some([&bank.samples[y..y+area],&bank.samples[cb..cb+area/4],&bank.samples[cr..cr+area/4]])
}

pub(super) fn read_reference_map(key: &str) -> Vec<[i32; 3]> {
    let Ok(raw) = crate::preset::tuning_var(key) else { return Vec::new(); };
    raw.split(',').map(|entry| {
        let (picture, replacement) = entry.split_once(':').expect("picture mapping");
        let (from, to) = replacement.split_once('=').expect("reference mapping");
        [picture, from, to].map(|value| value.parse::<i32>().expect("display index"))
    }).collect()
}

pub(super) fn replay_reference_position(role: u8, poc: i32, original: i32) -> i32 {
    static PAST: std::sync::OnceLock<Vec<[i32; 3]>> = std::sync::OnceLock::new();
    static RETAINED: std::sync::OnceLock<Vec<[i32; 3]>> = std::sync::OnceLock::new();
    let map = match role {
        2 => PAST.get_or_init(|| read_reference_map("R153_PAST_MAP")),
        4 => RETAINED.get_or_init(|| read_reference_map("R155_REFERENCE_MAP")),
        _ => return original,
    };
    map.iter().find_map(|&[picture, from, to]| {
        (picture == poc && from == original).then_some(to)
    }).unwrap_or(original)
}

pub(super) fn replay_primary_lists(poc: i32) -> Option<[i32; 2]> {
    (&crate::scoped_once!(Vec<[i32; 3]>, || {
        let Ok(raw) = crate::preset::tuning_var("R234_REPLAY_PRIMARY") else { return Vec::new() };
        raw.split(',').map(|entry| {
            let fields: Vec<_> = entry.split(':').map(|field| field.parse().expect("picture number")).collect();
            fields.try_into().expect("picture and two list rasters")
        }).collect()
    })).iter().find_map(|&[picture, past, future]| (poc == picture).then_some([past, future]))
}

pub(in crate::heic) fn reference_luma_target(poc: u8, dimensions: [usize; 2], role: u8) -> Option<&'static [u8]> {
    static TARGET: std::sync::OnceLock<Option<ReferenceBank>> = std::sync::OnceLock::new();
    let bank = TARGET.get_or_init(|| ReferenceBank::read("R146_TARGET_BANK", "R146_TARGET_ROLES"))
        .as_ref().filter(|bank| bank.roles & role != 0)?;
    assert_eq!(bank.dimensions, dimensions);
    assert!((poc as usize)<bank.frames);
    let area = dimensions[0]*dimensions[1];
    let start = 16 + usize::from(poc)*area*3/2;
    Some(&bank.samples[start..start+area])
}

impl ReferenceBank {
    pub(super) fn read(path: &str, selector: &str) -> Option<Self> {
        let file = crate::preset::tuning_var_os(path)?;
        let roles = crate::preset::tuning_var(selector).expect("reference bank picture roles")
            .parse::<u8>().expect("reference bank roles mask") & 14;
        assert_ne!(roles, 0);
        let samples = std::fs::read(file).expect("read replay reference bank");
        assert_eq!(&samples[..8], b"R143BANK");
        let word = |offset| u16::from_le_bytes([samples[offset], samples[offset + 1]]) as usize;
        let dimensions = [word(8), word(10)];
        let frames = u32::from_le_bytes(samples[12..16].try_into().unwrap()) as usize;
        assert!(dimensions.iter().all(|&n| n > 0 && n % 2 == 0));
        assert!((1..=256).contains(&frames));
        assert_eq!(samples.len(), 16 + dimensions[0] * dimensions[1] * 3 / 2 * frames);
        Some(Self { samples, dimensions, frames, roles })
    }

    pub(super) fn copy_pixels(&self, old: &Reference, poc: i32, [stride, rows]: [usize; 2]) -> Reference {
        assert!((0..self.frames as i32).contains(&poc) && old.is_complete());
        let [width, height] = self.dimensions;
        assert!(stride >= width && rows >= height);
        let area = width * height;
        let start = 16 + poc as usize * (area * 3 / 2);
        let planes = std::array::from_fn(|component| {
            let q = usize::from(component != 0);
            let offset = if q == 0 { 0 } else { area + (component - 1) * area / 4 };
            let [width, height, stride] = [width, height, stride].map(|n| n >> q);
            // Retain the original raster padding, including the right edge
            // of a partial CTU, while replacing its visible samples.
            let mut plane = old.planes[component].clone();
            let source = &self.samples[start + offset..start + offset + width * height];
            for (target, source) in plane.chunks_exact_mut(stride).zip(source.chunks_exact(width)) {
                target[..width].copy_from_slice(source);
            }
            plane
        });
        Reference {
            planes,
            known: old.known.clone(),
            #[cfg(r325_reference_coverage)]
            full_coverage: old.full_coverage,
            #[cfg(r326_luma_cache)]
            horizontal_luma: old.horizontal_luma.as_ref().map(|cache| cache.fresh()),
            neutral_chroma: old.neutral_chroma,
            p_motion: old.p_motion.clone(),
            p_motion_distances: old.p_motion_distances,
            b_motion_history: old.b_motion_history.clone(),
            b_motion_distances: old.b_motion_distances,
            colocated_field: old.colocated_field.clone(),
            coarse_luma: std::sync::OnceLock::new(),
            source_luma_proxy: old.source_luma_proxy.clone(),
        }
    }
}

#[derive(Default)]
pub(super) struct BankReferences {
    pub(super) reference: Option<Reference>,
    pub(super) older: Option<Reference>,
    pub(super) primary: [Option<Reference>; 2],
    pub(super) extra: [Option<Reference>; 2],
}

pub(super) fn override_reference_rasters(
    mode: &SliceMode<'_>, visible: [usize; 2], padded: [usize; 2],
    role: u8, depth: u8, neutral_chroma: bool,
) -> BankReferences {
    let mut trial = BankReferences::default();
    let Some(bank) = replay_reference_bank().filter(|bank| bank.roles & role != 0) else {
        return trial;
    };
    let SliceMode::Predicted { poc, references, tracking: Some(tracking), .. } = mode else {
        return trial;
    };
    assert_eq!(depth, 8);
    assert!(!neutral_chroma && bank.dimensions == visible);
    let poc = i32::from(poc.get());
    let swap = |original: Option<&Reference>, distance: i32| {
        original.and_then(|original| {
            let slot = poc - distance;
            #[cfg(r358_live_references)]
            if replay_keeps_live(slot) {
                eprintln!("R358_LIVE_REFERENCE\t{poc}\t{slot}");
                return None;
            }
            let mapped = replay_reference_position(role, poc, slot);
            if mapped != slot {
                let label = if role == 2 { "R153_REFERENCE_MAP" } else { "R155_REFERENCE_MAP" };
                eprintln!("{label}\t{poc}\t{slot}\t{mapped}");
            }
            Some(bank.copy_pixels(original, mapped, padded))
        })
    };
    match *references {
        ReferenceSet::Past(distance) => {
            trial.reference = swap(tracking.previous, i32::from(distance));
            eprintln!("REFERENCE_BANK\t{poc}\t{role}\t{}", poc - i32::from(distance));
        }
        ReferenceSet::TwoPast { recent, older } => {
            trial.reference = swap(tracking.previous, i32::from(recent));
            trial.older = swap(tracking.older, i32::from(older));
            eprintln!("REFERENCE_BANK\t{poc}\t{role}\t{},{}", poc - i32::from(recent), poc - i32::from(older));
        }
        ReferenceSet::Pivot { refs } => {
            let [first, second] = refs.pivot_distances();
            trial.reference = swap(tracking.previous, first);
            trial.older = swap(tracking.older, second);
        }
        ReferenceSet::Between { refs, weight, .. } => {
            let distances = refs.active_distances();
            let primary = tracking.bi.expect("bracketing references");
            let override_lists = (role == 2).then(|| replay_primary_lists(poc)).flatten();
            trial.primary = std::array::from_fn(|i| {
                if let Some(rasters) = override_lists {
                    #[cfg(r358_live_references)]
                    if replay_keeps_live(poc - distances[i][0]) {
                        eprintln!("R358_LIVE_REFERENCE\t{poc}\t{}",poc - distances[i][0]);
                        return None;
                    }
                    eprintln!("R234_REFERENCE_LIST\t{poc}\t{i}\t{}\t{}", poc - distances[i][0], rasters[i]);
                    Some(bank.copy_pixels(primary[i], rasters[i], padded))
                } else {
                    swap(Some(primary[i]), distances[i][0])
                }
            });
            trial.extra = std::array::from_fn(|i| swap(tracking.extra_b[i], distances[i][1]));
            if trial.primary.iter().any(Option::is_some) {
                trial.reference = Some(Reference::blend(
                    trial.primary[0].as_ref().unwrap_or(primary[0]),
                    trial.primary[1].as_ref().unwrap_or(primary[1]),
                    weight,
                ));
            }
            eprintln!("REFERENCE_BANK\t{poc}\t{role}\t{},{}", poc - distances[0][0], poc - distances[1][0]);
        }
        ReferenceSet::Previous => panic!("reference replay requires a tracked temporal group"),
    }
    trial
}
