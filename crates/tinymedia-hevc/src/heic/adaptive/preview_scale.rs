use super::*;

#[derive(Clone, Copy)]
pub(super) struct PreviewScale {
    pub(super) scale: usize,
    pub(super) apply: bool,
    pub(super) trace: bool,
}

impl PreviewScale {
    pub(super) fn read(width: usize, height: usize, role: u8) -> Option<Self> {
        let eligible = role == 4 || role == 8 && crate::scoped_once!(bool, || {
            crate::preset::tuning_var("R373_LEAF_FILTER").as_deref() == Ok("1")
        });
        if !eligible {
            return None;
        }
        let (apply, trace) = (crate::scoped_once!(Option<(bool, bool)>, || {
            match crate::preset::tuning_var("R373_PREVIEW_SCALE").as_deref() {
                Ok("shadow") => Some((false, true)),
                Ok("apply") => Some((true, false)),
                Ok("trace") => Some((true, true)),
                _ => None,
            }
        }))?;
        let scale = ((width.min(height) + 128) / 256).min(8);
        (scale > 1).then_some(Self { scale, apply, trace })
    }
}

pub(super) fn filtered_structure(
    [left, top, right, bottom]: [usize; 4],
    scale: usize,
    mut sample: impl FnMut(usize, usize) -> (i32, i32),
) -> Option<(f64, usize)> {
    let width = (right - left) / scale;
    let height = (bottom - top) / scale;
    let cells = width * height;
    if cells < 4 {
        return None;
    }
    let mut moments = [0i64; 5];
    for y in (top..top + height * scale).step_by(scale) {
        for x in (left..left + width * scale).step_by(scale) {
            let mut source = 0i64;
            let mut decoded = 0i64;
            for row in y..y + scale {
                for col in x..x + scale {
                    let (a, b) = sample(col, row);
                    source += i64::from(a);
                    decoded += i64::from(b);
                }
            }
            moments[0] += source;
            moments[1] += decoded;
            moments[2] += source * source;
            moments[3] += decoded * decoded;
            moments[4] += source * decoded;
        }
    }
    let [p, q, pp, qq, pq] = moments;
    let n = cells as i64;
    let norm = (cells * scale * scale) as f64;
    let c1 = 6.5025 * norm * norm;
    let c2 = 58.5225 * norm * norm;
    let ss = (2 * p * q) as f64 + c1;
    let sd = (p * p + q * q) as f64 + c1;
    let vv = (2 * (n * pq - p * q)) as f64 + c2;
    let vd = (n * (pp + qq) - p * p - q * q) as f64 + c2;
    Some(((ss / sd) * (vv / vd), cells))
}
