use super::*;

pub(super) struct OmissionReuseMap {
    pub(super) visible: [usize; 2],
    pub(super) tiles_per_row: usize,
    pub(super) tiles_per_picture: usize,
    pub(super) allowed: Vec<bool>,
    pub(super) restrict_early: bool,
    pub(super) restrict_transform: bool,
}

pub(super) fn omission_reuse_map(visible: [usize; 2]) -> Option<&'static OmissionReuseMap> {
    static MAP: OnceLock<Option<OmissionReuseMap>> = OnceLock::new();
    let map = MAP.get_or_init(|| OmissionReuseMap::read(
        "R314_OMISSION_MAP", visible,
        crate::preset::tuning_var("R314_RESTRICT_EARLY_OMISSION").as_deref() == Ok("1"),
        crate::preset::tuning_var("R321_RESTRICT_TU_OMISSION").as_deref() == Ok("1"),
    )).as_ref()?;
    assert_eq!(map.visible, visible, "residual omission map dimensions");
    Some(map)
}

impl OmissionReuseMap {
    pub(super) fn read(key: &str, visible: [usize; 2], restrict_early: bool, restrict_transform: bool) -> Option<Self> {
        let path = crate::preset::tuning_var_os(key)?;
        let text = std::fs::read_to_string(path).expect("read residual omission map");
        let mut lines = text.lines();
        let [width, height] = lines.next().and_then(|line| {
            let (width, height) = line.split_once(' ')?;
            Some([width.parse::<usize>().ok()?, height.parse::<usize>().ok()?])
        }).expect("omission map dimensions");
        assert_eq!(visible, [width, height], "residual omission map dimensions");
        let tiles_per_row = width.div_ceil(CTU);
        let tiles_per_picture = tiles_per_row * height.div_ceil(CTU);
        let mut allowed = vec![false; tiles_per_picture * 256];
        for line in lines {
            let mut fields = line.split_ascii_whitespace();
            let poc = fields.next().and_then(|p| p.parse::<u8>().ok()).expect("picture");
            let x = fields.next().and_then(|p| p.parse::<usize>().ok()).expect("column");
            let y = fields.next().and_then(|p| p.parse::<usize>().ok()).expect("row");
            assert!(fields.next().is_none() && x < width && y < height);
            assert_eq!([x % CTU, y % CTU], [0, 0], "omission map tile alignment");
            allowed[usize::from(poc) * tiles_per_picture + y / CTU * tiles_per_row + x / CTU] = true;
        }
        Some(Self {
            visible, tiles_per_row, tiles_per_picture, allowed,
            restrict_early, restrict_transform,
        })
    }
    pub(super) fn permits(&self, poc: u8, [x, y]: [usize; 2]) -> bool {
        x < self.visible[0] && y < self.visible[1] && self.allowed[
            usize::from(poc) * self.tiles_per_picture + y / CTU * self.tiles_per_row + x / CTU
        ]
    }
}

pub(super) fn mapped_omission_policy(role: u8) -> Option<ResidualOmissionPolicy> {
    (&crate::scoped_once!(Option<(u8, ResidualOmissionPolicy)>, || {
        let raw = crate::preset::tuning_var("R314_MAPPED_OMISSION").ok()?;
        let (roles, policy) = raw.split_once(',').expect("mapped residual omission roles");
        Some((roles.parse().expect("mapped residual omission role mask"),
             read_omission_policy(policy).expect("mapped residual omission policy")))
    })).as_ref().filter(|(roles, _)| roles & role != 0).map(|(_, policy)| *policy)
}
