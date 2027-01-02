use super::*;

pub(super) const SHORTLIST_RULES: [(&str, u64, bool); 6] = [
    ("gap25", 125, false),
    ("gap10", 110, false),
    ("gap4", 104, false),
    ("lead-gap10", 110, true),
    ("lead-any", 100, true),
    ("first-only", 100, false),
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FinalistScreen {
    Off,
    Audit,
    Rule(u8),
}

impl FinalistScreen {
    pub(super) fn rejects(self, rules: u8) -> bool {
        matches!(self, Self::Rule(rule) if rules & (1 << rule) != 0)
    }
}

pub(super) fn finalist_screen() -> FinalistScreen {
    crate::scoped_once!(FinalistScreen, || match crate::preset::tuning_var("R302_SHORTLIST").as_deref() {
        Ok("audit") => FinalistScreen::Audit,
        Ok(rule) => SHORTLIST_RULES.iter().position(|(name, _, _)| *name == rule)
            .map_or(FinalistScreen::Off, |index| FinalistScreen::Rule(index as u8)),
        Err(_) => FinalistScreen::Off,
    })
}

pub(super) fn shortlist_skip_mask(score: u32, leading_score: u32, trusted_lead: bool) -> u8 {
    let scaled = u64::from(score) * 100;
    let leading = u64::from(leading_score);
    SHORTLIST_RULES.iter().enumerate().fold(0, |rules, (index, &(_, ratio, needs_lead))| {
        if (!needs_lead || trusted_lead) && scaled >= leading * ratio {
            rules | (1 << index)
        } else {
            rules
        }
    })
}

pub(super) static SHORTLIST_RANKS: [[AtomicU64; 3]; 3] =
    [const { [const { AtomicU64::new(0) }; 3] }; 3];
pub(super) static SHORTLIST_DROPS: [[AtomicU64; 3]; SHORTLIST_RULES.len()] =
    [const { [const { AtomicU64::new(0) }; 3] }; SHORTLIST_RULES.len()];
pub(super) static SHORTLIST_GROUPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn count_shortlist_offer(rank: usize, rules: u8, wins_now: bool) {
    SHORTLIST_RANKS[rank][0].fetch_add(1, Ordering::Relaxed);
    if wins_now {
        SHORTLIST_RANKS[rank][1].fetch_add(1, Ordering::Relaxed);
    }
    for (i, row) in SHORTLIST_DROPS.iter().enumerate() {
        if rules & (1 << i) != 0 {
            row[0].fetch_add(1, Ordering::Relaxed);
            if wins_now {
                row[1].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

pub(super) fn count_shortlist_winner(winner: Option<(usize, u8)>, any_winner: bool) {
    SHORTLIST_GROUPS[0].fetch_add(1, Ordering::Relaxed);
    if any_winner {
        SHORTLIST_GROUPS[1].fetch_add(1, Ordering::Relaxed);
    }
    if let Some((rank, rules)) = winner {
        SHORTLIST_RANKS[rank][2].fetch_add(1, Ordering::Relaxed);
        for (i, row) in SHORTLIST_DROPS.iter().enumerate() {
            if rules & (1 << i) != 0 {
                row[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

pub(super) fn print_shortlist_stats() {
    let read = |n: &AtomicU64| n.load(Ordering::Relaxed);
    eprintln!("R302_GROUPS {:?}", SHORTLIST_GROUPS.each_ref().map(read));
    for (rank, row) in SHORTLIST_RANKS.iter().enumerate() {
        eprintln!("R302_RANK {} {:?}", rank + 1, row.each_ref().map(read));
    }
    for ((name, _, _), row) in SHORTLIST_RULES.into_iter().zip(&SHORTLIST_DROPS) {
        eprintln!("R302_RULE {name} {:?}", row.each_ref().map(read));
    }
}
