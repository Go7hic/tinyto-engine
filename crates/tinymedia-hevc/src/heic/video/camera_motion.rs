use super::*;

#[derive(Clone, Copy)]
pub(super) struct CameraSearch {
    pub(super) tolerance: f64,
    pub(super) coverage: usize,
    pub(super) radius: i32,
    pub(super) local: bool,
}

impl CameraSearch {
    pub(super) fn parse(variable: &str) -> Option<Self> {
        let raw = crate::preset::tuning_var(variable).ok()?;
        let mut fields = raw.split(',');
        Some(Self {
            tolerance: f64::from(fields.next()?.parse::<u8>().ok()?.clamp(3, 20)),
            coverage: fields.next()?.parse::<usize>().ok()?.clamp(30, 95),
            radius: fields.next()?.parse::<i32>().ok()?.clamp(3, 12),
            local: fields.next() == Some("local"),
        })
    }

    pub(super) fn read() -> Option<Self> {
        static POLICY: OnceLock<Option<CameraSearch>> = OnceLock::new();
        *POLICY.get_or_init(|| Self::parse("R156_CAMERA"))
    }

    #[cfg(r332_b_camera)]
    pub(super) fn bidirectional() -> Option<Self> {
        static POLICY: OnceLock<Option<CameraSearch>> = OnceLock::new();
        *POLICY.get_or_init(|| Self::parse("R332_B_CAMERA"))
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::heic) struct CameraMotion {
    pub(super) center: [f64; 2],
    pub(super) shift: [f64; 2],
    pub(super) scale: f64,
    pub(super) rotation: f64,
    pub(in crate::heic) local: bool,
}

impl CameraMotion {
    pub(super) fn predict(self, [x, y]: [f64; 2]) -> [f64; 2] {
        let x = x - self.center[0];
        let y = y - self.center[1];
        [
            self.shift[0] + self.scale * x - self.rotation * y,
            self.shift[1] + self.rotation * x + self.scale * y,
        ]
    }

    pub(in crate::heic) fn at(self, position: [usize; 2]) -> Vector {
        let [x, y] = self
            .predict(position.map(|x| x as f64))
            .map(|x| x.round().clamp(-512.0, 512.0) as i16);
        Vector { x, y }
    }

    pub(super) fn fit(points: impl Iterator<Item = CameraMatch> + Clone, local: bool) -> Option<Self> {
        let (mut count, mut center, mut shift) = (0u32, [0.0; 2], [0.0; 2]);
        for point in points.clone() {
            count += 1;
            for i in 0..2 {
                center[i] += point.position[i];
                shift[i] += point.displacement[i];
            }
        }
        if count < 2 {
            return None;
        }
        let mean = |pair: [f64; 2]| pair.map(|value| value / f64::from(count));
        let [center, shift] = [mean(center), mean(shift)];
        let (mut energy, mut scale, mut rotation) = (0.0, 0.0, 0.0);
        for point in points {
            let [x, y] = std::array::from_fn(|i| point.position[i] - center[i]);
            let [dx, dy] = std::array::from_fn(|i| point.displacement[i] - shift[i]);
            energy += x * x + y * y;
            scale += x * dx + y * dy;
            rotation += x * dy - y * dx;
        }
        (energy > 1.0).then(|| Self {
            center,
            shift,
            scale: scale / energy,
            rotation: rotation / energy,
            local,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct CameraMatch {
    pub(super) position: [f64; 2],
    pub(super) displacement: [f64; 2],
}

impl CameraMatch {
    pub(super) fn error(self, model: CameraMotion) -> f64 {
        let proposed = model.predict(self.position);
        (0..2)
            .map(|i| (proposed[i] - self.displacement[i]).powi(2))
            .sum()
    }
}

pub(super) fn fit_camera(
    points: &[CameraMatch],
    spacing: usize,
    settings: CameraSearch,
) -> Option<(CameraMotion, usize)> {
    let limit = settings.tolerance.powi(2);
    let mut best: Option<(CameraMotion, usize, f64)> = None;
    for (i, a) in points.iter().enumerate() {
        for b in &points[i + 1..] {
            let separated = (0..2)
                .map(|i| (a.position[i] - b.position[i]).powi(2))
                .sum::<f64>()
                >= (2 * spacing).pow(2) as f64;
            if !separated {
                continue;
            }
            let Some(trial) = CameraMotion::fit([*a, *b].into_iter(), settings.local) else {
                continue;
            };
            if trial.scale.abs().max(trial.rotation.abs()) > 0.5 {
                continue;
            }
            let (mut support, mut error) = (0, 0.0);
            for p in points {
                let cost = p.error(trial);
                if cost <= limit {
                    support += 1;
                    error += cost;
                }
            }
            if best
                .is_none_or(|(_, count, cost)| support > count || support == count && error < cost)
            {
                best = Some((trial, support, error));
            }
        }
    }
    let (model, _, _) = best?;
    let inliers = |model| {
        points
            .iter()
            .copied()
            .filter(move |point| point.error(model) <= limit)
    };
    let model = CameraMotion::fit(inliers(model), settings.local)?;
    let support = inliers(model).count();
    (support >= 12 && support * 100 >= points.len() * settings.coverage).then_some((model, support))
}

pub(in crate::heic) fn anchor_camera_motion<T: Copy + Into<i32>>(
    y: &[T],
    size: [usize; 2],
    stride: usize,
    refs: [Option<&Reference>; 2],
    coarse: Option<&[u8]>,
    poc: u8,
) -> [Option<CameraMotion>; 2] {
    frame_camera_motion(y, size, stride, refs, coarse, poc, CameraSearch::read(),
        "R156_P_TRACE", "R156_CAMERA")
}

#[cfg(r332_b_camera)]
pub(in crate::heic) fn bidirectional_camera_motion<T: Copy + Into<i32>>(
    y: &[T], size: [usize; 2], stride: usize, refs: [&Reference; 2], coarse: Option<&[u8]>, poc: u8,
) -> [Option<CameraMotion>; 2] {
    frame_camera_motion(y, size, stride, refs.map(Some), coarse, poc, CameraSearch::bidirectional(),
        "R332_CAMERA_TRACE", "R332_CAMERA")
}

#[cfg(r349_anchor_camera)]
pub(in crate::heic) fn low_delay_camera_motion<T: Copy + Into<i32>>(
    y: &[T], size: [usize; 2], stride: usize, refs: [&Reference; 2], coarse: Option<&[u8]>, poc: u8,
) -> [Option<CameraMotion>; 2] {
    let settings = (&crate::scoped_once!(Option<(CameraSearch, [bool; 256])>, || {
        let camera = CameraSearch::parse("R349_ANCHOR_CAMERA")?;
        let mut positions = [true; 256];
        if let Ok(value) = crate::preset::tuning_var("R349_CAMERA_PICTURES") {
            positions.fill(false);
            for piece in value.split(',') {
                let position = piece.parse::<u8>().expect("camera picture position");
                assert_ne!(position, 0);
                positions[usize::from(position)] = true;
            }
        }
        Some((camera, positions))
    })).as_ref().and_then(|(camera, positions)| positions[usize::from(poc)].then_some(*camera));
    frame_camera_motion(y, size, stride, refs.map(Some), coarse, poc, settings,
        "R349_CAMERA_TRACE", "R349_CAMERA")
}

pub(super) fn frame_camera_motion<T: Copy + Into<i32>>(
    y: &[T], size: [usize; 2], stride: usize, refs: [Option<&Reference>; 2], coarse: Option<&[u8]>,
    poc: u8, settings: Option<CameraSearch>, trace_key: &str, trace_label: &str,
) -> [Option<CameraMotion>; 2] {
    let Some(settings) = settings else { return [None; 2] };
    let [width, height] = size;
    let spacing = width.max(height).div_ceil(15).max(48);
    let margin = (settings.radius as usize + PROXY_SIDE) * PROXY_SCALE;
    if width < 2 * margin + 2 * spacing || height < 2 * margin + 2 * spacing {
        return [None; 2];
    }
    let [w, h] = size.map(|s| s.div_ceil(PROXY_SCALE));
    let source = if let Some(coarse) = coarse.filter(|c| c.len() == w * h) {
        ProxyPicture {
            samples: coarse.to_vec(),
            width: w,
            height: h,
        }
    } else {
        let bytes: Vec<_> = y.iter().map(|&v| v.into().clamp(0, 255) as u8).collect();
        ProxyPicture::new(&bytes, width, size)
    };
    let trace = crate::preset::tuning_var_os(trace_key).is_some();
    refs.map(|reference| {
        let reference = reference.filter(|r| r.is_complete())?;
        let reference = ProxyPicture::new(reference.luma(), stride, size);
        let mut points = Vec::new();
        for y in (margin..height - margin).step_by(spacing) {
            for x in (margin..width - margin).step_by(spacing) {
                let vector = proxy_flow(&source, &reference, [x, y], [0; 2], settings.radius, true);
                points.push(CameraMatch {
                    position: [x as f64, y as f64],
                    displacement: [f64::from(vector.x), f64::from(vector.y)],
                });
            }
        }
        let proposed = fit_camera(&points, spacing, settings);
        if trace {
            eprintln!("{trace_label}\t{poc}\t{}\t{proposed:?}", points.len());
        }
        proposed.map(|(model, _)| model)
    })
}

#[cfg(test)]
#[test]
fn camera_seed_recovers_similarity_with_outliers() {
    let base = CameraMotion {
        center: [320.0, 160.0],
        shift: [9.0, -11.0],
        scale: 0.01,
        rotation: -0.12,
        local: false,
    };
    let points = (0..8)
        .flat_map(|y| {
            (0..9).map(move |x| {
                let position = [(64 * x) as f64, (64 * y) as f64];
                let mut displacement = base.predict(position).map(f64::round);
                if (x + 2 * y) % 7 == 0 {
                    displacement = [100.0, -80.0];
                }
                CameraMatch {
                    position,
                    displacement,
                }
            })
        })
        .collect::<Vec<_>>();
    let (found, support) = fit_camera(
        &points,
        64,
        CameraSearch {
            tolerance: 3.0,
            coverage: 70,
            radius: 8,
            local: false,
        },
    )
    .unwrap();
    assert!(support > 60);
    for point in [[0, 0], [520, 480], [320, 150]] {
        let (a, b) = (found.at(point), base.at(point));
        assert!(a.x.abs_diff(b.x) <= 1 && a.y.abs_diff(b.y) <= 1);
    }
}
