//! Loop state on coordinates exposed by a transparent displayed picture.
use crate::animation::{Animation, PlayedDelay, Px, Repeat};
use crate::screen::Screen;
use crate::source::{Disposal, Rect, SourceStructure};

#[derive(Clone)]
pub(crate) struct Info {
    exposed: Box<[u64]>,
    pub closed: bool,
    pub clear: Option<Rect>,
    picture: Option<usize>,
    background: Option<Rect>,
}

fn inside(rect: Rect, p: usize, width: usize) -> bool {
    let (x, y) = (p % width, p / width);
    (rect.left()..rect.right()).contains(&x) && (rect.top()..rect.bottom()).contains(&y)
}

impl Info {
    pub(crate) fn new(
        width: u16,
        repeat: Repeat,
        frames: &[(Box<[Px]>, PlayedDelay)],
        structure: Option<&SourceStructure>,
    ) -> Option<Self> {
        if matches!(repeat, Repeat::Once | Repeat::Times(0)) {
            return None;
        }
        let pixels = frames.first()?.0.len();
        let mut exposed = vec![0u64; pixels.div_ceil(64)];
        let mut any = false;
        for (frame, _) in frames {
            for (p, pixel) in frame.iter().enumerate() {
                if pixel.is_transparent() {
                    exposed[p / 64] |= 1 << (p % 64);
                    any = true;
                }
            }
        }
        if !any {
            return None;
        }
        let picture = structure.and_then(|s| {
            s.frames
                .iter()
                .rposition(|f| f.disposal != Disposal::Previous)
        });
        let background = picture.and_then(|i| {
            structure.and_then(|s| {
                (s.frames[i].disposal == Disposal::Background).then_some(s.frames[i].rect)
            })
        });
        let mut info = Self {
            exposed: exposed.into_boxed_slice(),
            closed: true,
            clear: None,
            picture,
            background,
        };
        let last = &frames.last()?.0;
        for p in 0..pixels {
            if !info.exposes(p) {
                continue;
            }
            let end = if background.is_some_and(|r| inside(r, p, usize::from(width))) {
                Px::TRANSPARENT
            } else {
                picture.map_or(Px::TRANSPARENT, |i| frames[i].0[p])
            };
            info.closed &= end.is_transparent();
            if end.is_transparent() && !last[p].is_transparent() {
                let point = Rect {
                    x: (p % usize::from(width)) as u16,
                    y: (p / usize::from(width)) as u16,
                    w: 1,
                    h: 1,
                };
                info.clear = Some(info.clear.map_or(point, |r| r.union(point)));
            }
        }
        Some(info)
    }

    fn exposes(&self, p: usize) -> bool {
        self.exposed[p / 64] & (1 << (p % 64)) != 0
    }

    pub(crate) fn transparent_end(&self, pixels: &[Px]) -> bool {
        pixels
            .iter()
            .enumerate()
            .all(|(p, pixel)| !self.exposes(p) || pixel.is_transparent())
    }

    pub(crate) fn original_end(&self, source: &Animation, p: usize) -> Px {
        if self
            .background
            .is_some_and(|r| inside(r, p, usize::from(source.canvas().0)))
        {
            Px::TRANSPARENT
        } else {
            self.picture.map_or(Px::TRANSPARENT, |i| {
                source.frame(i).expect("terminal owner").0[p]
            })
        }
    }
}

struct Known {
    pixels: Vec<bool>,
    saved: Vec<bool>,
    width: usize,
}
impl Known {
    fn draw(
        &mut self,
        rect: Rect,
        indices: &[u8],
        transparent: Option<u8>,
        entries: usize,
        ending: Disposal,
    ) {
        self.saved.clear();
        if ending == Disposal::Previous {
            for y in rect.rows() {
                self.saved.extend_from_slice(
                    &self.pixels[y * self.width + rect.left()..y * self.width + rect.right()],
                );
            }
        }
        for (line, y) in rect.rows().enumerate() {
            for x in 0..usize::from(rect.w) {
                let index = indices[line * usize::from(rect.w) + x];
                if Some(index) != transparent && usize::from(index) < entries {
                    self.pixels[y * self.width + rect.left() + x] = true;
                }
            }
        }
    }
    fn dispose(&mut self, rect: Rect, ending: Disposal) {
        for (line, y) in rect.rows().enumerate() {
            let row = &mut self.pixels[y * self.width + rect.left()..y * self.width + rect.right()];
            match ending {
                Disposal::Keep => {}
                Disposal::Background => row.fill(true),
                Disposal::Previous => row.copy_from_slice(
                    &self.saved[line * usize::from(rect.w)..(line + 1) * usize::from(rect.w)],
                ),
            }
        }
    }
}

/// First-loop validation has already checked pictures/times. Here flags prove
/// the same constants and initial-state dependencies in every later cycle.
pub(crate) fn valid_output(bytes: &[u8], source: &Animation) -> Result<bool, &'static str> {
    let Some(info) = source.cycle() else {
        return Ok(true);
    };
    let structure = source.structure();
    let (width, height) = source.canvas();
    let initial: Vec<_> = (0..usize::from(width) * usize::from(height))
        .map(|p| info.original_end(source, p).is_transparent())
        .collect();
    let mut expected = Known {
        pixels: initial.clone(),
        saved: Vec::new(),
        width: usize::from(width),
    };
    let mut actual = Known {
        pixels: initial,
        saved: Vec::new(),
        width: usize::from(width),
    };
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    options.set_memory_limit(gif::MemoryLimit::Bytes(
        std::num::NonZeroU64::new(u64::from(width) * u64::from(height) + 4096)
            .expect("canvas allowance is nonzero"),
    ));
    let mut reader = options
        .read_info(bytes)
        .map_err(|_| "cycle output does not decode")?;
    if (reader.width(), reader.height()) != (width, height) {
        return Err("cycle canvas differs");
    }
    let global: Option<Vec<[u8; 3]>> = reader
        .global_palette()
        .map(|t| t.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
    let mut screen = Screen::new(width, height);
    let mut source_index = 0;
    let mut terminal = None;
    while let Some(frame) = reader
        .read_next_frame()
        .map_err(|_| "cycle frame does not decode")?
    {
        let rect = Rect {
            x: frame.left,
            y: frame.top,
            w: frame.width,
            h: frame.height,
        };
        if rect.area() == 0 || rect.clipped(width, height) != Some(rect) {
            return Err("cycle frame exceeds canvas");
        }
        let local: Option<Vec<[u8; 3]>> = frame
            .palette
            .as_ref()
            .map(|t| t.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
        let table = local
            .as_deref()
            .or(global.as_deref())
            .ok_or("cycle frame lacks palette")?;
        let ending = crate::decode::disposal_of(frame.dispose);
        screen.draw(rect, &frame.buffer, table, frame.transparent, ending);
        actual.draw(rect, &frame.buffer, frame.transparent, table.len(), ending);
        let mut remaining = u32::from(PlayedDelay::from_centiseconds(frame.delay).centiseconds());
        while remaining > 0 {
            let (_, delay) = source
                .frame(source_index)
                .ok_or("cycle output plays longer")?;
            if u32::from(delay.centiseconds()) > remaining {
                return Err("cycle delay differs");
            }
            if let Some(structure) = structure {
                let stored = &structure.frames[source_index];
                expected.draw(
                    stored.rect,
                    &stored.indices,
                    stored.transparent,
                    structure.table_of(stored).len(),
                    stored.disposal,
                );
                if expected.pixels != actual.pixels {
                    return Ok(false);
                }
                expected.dispose(stored.rect, stored.disposal);
            }
            if info.picture == Some(source_index) {
                terminal = Some(screen.canvas().to_vec());
            }
            source_index += 1;
            remaining -= u32::from(delay.centiseconds());
        }
        actual.dispose(rect, ending);
        screen.dispose(rect, ending);
    }
    if source_index != source.frame_count() {
        return Err("cycle output plays shorter");
    }
    Ok(screen.canvas().iter().enumerate().all(|(p, actual)| {
        if !info.exposes(p) {
            return true;
        }
        let wanted = if info.picture.is_none()
            || info
                .background
                .is_some_and(|r| inside(r, p, usize::from(width)))
        {
            Px::TRANSPARENT
        } else {
            terminal.as_ref().expect("terminal owner was visited")[p]
        };
        *actual == wanted
    }))
}

pub(crate) struct Judge<'a> {
    pub source: &'a Animation,
    pub inner: &'a dyn crate::Judge,
}
impl crate::Judge for Judge<'_> {
    fn extra_memory_bytes(&self) -> u64 {
        self.inner.extra_memory_bytes()
    }

    fn assess(&self, bytes: &[u8]) -> Result<crate::Verdict, crate::JudgeError> {
        if !valid_output(bytes, self.source).map_err(|e| crate::JudgeError(e.into()))? {
            return Ok(crate::Verdict::Fail(crate::FloorFailure::Structure));
        }
        self.inner.assess(bytes)
    }
    fn supports_frame_feedback(&self) -> bool {
        self.inner.supports_frame_feedback()
    }
    fn frames_below(
        &self,
        bytes: &[u8],
        minimum: f64,
        only: Option<&[usize]>,
    ) -> Result<Option<Vec<usize>>, crate::JudgeError> {
        self.inner.frames_below(bytes, minimum, only)
    }
    fn rejects_exact_preview(&self, animation: &Animation) -> bool {
        self.inner.rejects_exact_preview(animation)
    }
    fn rejects_exact_first_frame(&self, canvas: (u16, u16), pixels: &[Px]) -> bool {
        self.inner.rejects_exact_first_frame(canvas, pixels)
    }
    fn target_hint(&self) -> Option<f64> {
        self.inner.target_hint()
    }
}

/// A final Previous can restore the required cyclic state without changing any
/// displayed first-cycle picture. Keep a valid incumbent; otherwise try it and
/// verify the whole symbolic history before committing the control-byte change.
pub(crate) fn repair_last(
    bytes: &mut [u8],
    source: &Animation,
    compat: crate::Compat,
) -> Result<bool, &'static str> {
    if valid_output(bytes, source)? {
        return Ok(true);
    }
    if compat == crate::Compat::Conservative {
        return Ok(false);
    }
    fn blocks(bytes: &[u8], mut at: usize) -> Option<usize> {
        loop {
            let len = usize::from(*bytes.get(at)?);
            at += 1;
            if len == 0 {
                return Some(at);
            }
            at = at.checked_add(len)?;
            if at > bytes.len() {
                return None;
            }
        }
    }
    let mut at = 13;
    if bytes.get(10).is_some_and(|p| p & 0x80 != 0) {
        at += 3 << ((bytes[10] & 7) + 1);
    }
    let (mut control, mut last, mut frames) = (None, None, 0);
    loop {
        match bytes.get(at) {
            Some(0x21) => {
                if bytes.get(at + 1) == Some(&0xf9) && bytes.get(at + 2) == Some(&4) {
                    control = Some(at + 3);
                }
                at = blocks(bytes, at + 2).ok_or("cycle extension truncated")?;
            }
            Some(0x2c) => {
                let packed = *bytes.get(at + 9).ok_or("cycle descriptor truncated")?;
                at += 10;
                if packed & 0x80 != 0 {
                    at += 3 << ((packed & 7) + 1);
                }
                at = blocks(bytes, at + 1).ok_or("cycle image truncated")?;
                last = control.take();
                frames += 1;
            }
            Some(0x3b) => break,
            _ => return Err("cycle block malformed"),
        }
    }
    let Some(last) = last.filter(|_| frames > 1) else {
        return Ok(false);
    };
    let saved = bytes[last];
    bytes[last] = (saved & !0x1c) | 12;
    let result = valid_output(bytes, source);
    if matches!(result, Ok(true)) {
        return result;
    }
    bytes[last] = saved;
    result
}

/// Preserve the source packet graph when a composed-picture RD point cannot
/// express its cyclic dependencies. Colours still map through tinygif's own
/// prepared palette; literal writes and disposals retain their source roles.
pub(crate) fn finish_probe(
    job: &crate::plan::Job<'_>,
    encoded: &mut crate::plan::Encoded,
) -> Result<bool, crate::plan::Failure> {
    use crate::plan::Failure;
    if repair_last(&mut encoded.bytes, job.source, job.compat).map_err(Failure::Internal)? {
        return Ok(true);
    }
    let Some(structure) = job.source.structure() else {
        return Ok(false);
    };
    if job.compat == crate::Compat::Conservative
        && structure
            .frames
            .iter()
            .any(|f| f.disposal == Disposal::Previous)
    {
        return Ok(false);
    }
    // This rejected file will not be retained. Release it before coding another
    // stream, so fallback does not keep a third complete output in memory.
    encoded.bytes = Vec::new();
    encoded.moments.clear();
    let mut frames = Vec::with_capacity(structure.frames.len());
    let mut moments = Vec::with_capacity(structure.frames.len());
    let mut indices = Vec::new();
    let mut reparse = crate::lzw::FixedReparse::new();
    let width = usize::from(job.source.canvas().0);
    for (t, original) in structure.frames.iter().enumerate() {
        if job.stop.is_some_and(|s| s.should_stop()) {
            return Err(Failure::Stopped);
        }
        let mut symbols = [u8::MAX; 256];
        let mut colours = Vec::new();
        indices.clear();
        for (line, y) in original.rect.rows().enumerate() {
            for x in 0..usize::from(original.rect.w) {
                let original_index = original.indices[line * usize::from(original.rect.w) + x];
                if Some(original_index) == original.transparent {
                    indices.push(u8::MAX);
                    continue;
                }
                let p = y * width + original.rect.left() + x;
                let id = job.analysis.ids[t][p] as usize;
                let symbol = job.prepared.shortlist[id * job.prepared.k];
                let local = &mut symbols[usize::from(symbol)];
                if *local == u8::MAX {
                    *local = colours.len() as u8;
                    colours.push(job.prepared.palette.colours[usize::from(symbol)]);
                }
                indices.push(*local);
            }
        }
        let transparent = colours.len() as u8;
        for index in &mut indices {
            if *index == u8::MAX {
                *index = transparent;
            }
        }
        colours.push([0, 0, 0]);
        let min_code_size = crate::lzw::min_code_size(colours.len());
        let mut data = reparse.pack(
            &indices,
            transparent,
            min_code_size,
            crate::lzw::ClearPolicy::Eager,
        );
        let policies: &[crate::lzw::ClearPolicy] = if job.compat == crate::Compat::Conservative {
            &[
                crate::lzw::ClearPolicy::Forward,
                crate::lzw::ClearPolicy::Retroactive,
            ]
        } else {
            &[
                crate::lzw::ClearPolicy::Forward,
                crate::lzw::ClearPolicy::Retroactive,
                crate::lzw::ClearPolicy::Never,
            ]
        };
        for &policy in policies {
            let trial = reparse.pack(&indices, transparent, min_code_size, policy);
            if trial.len() < data.len() {
                data = trial;
            }
        }
        frames.push(crate::write::OutFrame {
            rect: original.rect,
            delay: job.source.frame(t).expect("stored frame").1,
            disposal: original.disposal,
            transparent: Some(transparent),
            local: Some(colours),
            min_code_size,
            data,
        });
        moments.push(crate::plan::Moment {
            first: t,
            last: t,
            hash_region: None,
            hash: crate::plan::hash_pixels(job.analysis.ids[t].iter().map(|&id| {
                if id == 0 {
                    0
                } else {
                    Px::rgb(
                        job.prepared.palette.colours
                            [usize::from(job.prepared.shortlist[id as usize * job.prepared.k])],
                    )
                    .bits()
                }
            })),
        });
    }
    let bytes = crate::write::write(
        &crate::write::Layout {
            canvas: job.source.canvas(),
            repeat: job.source.repeat(),
            blocks: job.blocks,
            global: None,
        },
        &frames,
    );
    crate::verify::check_lossy(&bytes, job.source, job.blocks, &moments)
        .map_err(Failure::Internal)?;
    if !valid_output(&bytes, job.source).map_err(Failure::Internal)? {
        return Err(Failure::Internal("mapped packets changed cyclic state"));
    }
    *encoded = crate::plan::Encoded { bytes, moments };
    Ok(true)
}
