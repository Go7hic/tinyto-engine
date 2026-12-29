//! Shared test support: an independent compositor (`oracle`) and a tiny byte-level GIF writer
//! (`RawGif`) that gives tests full control over every field, including ones real encoders
//! never produce (indices past the table, frames outside the screen, a deliberately
//! uncompressed LZW stream).
#![allow(dead_code)]

pub mod oracle;

pub type Rgb = [u8; 3];

/// One image in a [`RawGif`]. `pixels` are palette indices in top-to-bottom row order;
/// the writer reorders the rows itself when `interlaced` is set.
#[derive(Clone, Debug)]
pub struct RawFrame {
    pub left: u16,
    pub top: u16,
    pub width: u16,
    pub height: u16,
    pub pixels: Vec<u8>,
    pub local: Option<Vec<Rgb>>,
    pub transparent: Option<u8>,
    /// Raw 3-bit disposal field: 0 unspecified, 1 keep, 2 background, 3 previous, 4..=7 reserved.
    pub dispose: u8,
    pub delay: u16,
    pub interlaced: bool,
    /// Write a graphic control extension (needed for delay, disposal and transparency).
    pub gce: bool,
}

impl RawFrame {
    pub fn new(left: u16, top: u16, width: u16, height: u16, pixels: Vec<u8>) -> Self {
        assert_eq!(pixels.len(), usize::from(width) * usize::from(height));
        RawFrame {
            left,
            top,
            width,
            height,
            pixels,
            local: None,
            transparent: None,
            dispose: 1,
            delay: 5,
            interlaced: false,
            gce: true,
        }
    }
    pub fn solid(left: u16, top: u16, width: u16, height: u16, index: u8) -> Self {
        Self::new(
            left,
            top,
            width,
            height,
            vec![index; usize::from(width) * usize::from(height)],
        )
    }
    pub fn dispose(mut self, d: u8) -> Self {
        self.dispose = d;
        self
    }
    pub fn delay(mut self, cs: u16) -> Self {
        self.delay = cs;
        self
    }
    pub fn transparent(mut self, index: u8) -> Self {
        self.transparent = Some(index);
        self
    }
    pub fn local(mut self, table: Vec<Rgb>) -> Self {
        self.local = Some(table);
        self
    }
    pub fn interlaced(mut self) -> Self {
        self.interlaced = true;
        self
    }
    pub fn no_gce(mut self) -> Self {
        self.gce = false;
        self
    }
}

/// A GIF89a file described field by field.
#[derive(Clone, Debug)]
pub struct RawGif {
    pub width: u16,
    pub height: u16,
    pub global: Option<Vec<Rgb>>,
    /// Logical screen background colour index (browsers ignore it; we set it to something loud).
    pub background_index: u8,
    /// NETSCAPE2.0 loop count; `None` = no extension.
    pub loop_count: Option<u16>,
    pub frames: Vec<RawFrame>,
}

impl RawGif {
    pub fn new(width: u16, height: u16, global: Option<Vec<Rgb>>) -> Self {
        RawGif {
            width,
            height,
            global,
            background_index: 1,
            loop_count: Some(0),
            frames: Vec::new(),
        }
    }
    pub fn frame(mut self, f: RawFrame) -> Self {
        self.frames.push(f);
        self
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"GIF89a".to_vec();
        out.extend(self.width.to_le_bytes());
        out.extend(self.height.to_le_bytes());
        let gct = self.global.as_ref().map(|t| table_size_field(t.len()));
        out.push(gct.map_or(0, |n| 0x80 | 0x70 | n));
        out.push(self.background_index);
        out.push(0); // pixel aspect ratio
        if let Some(t) = &self.global {
            write_table(&mut out, t);
        }
        if let Some(n) = self.loop_count {
            out.extend([0x21, 0xFF, 0x0B]);
            out.extend(b"NETSCAPE2.0");
            out.extend([0x03, 0x01]);
            out.extend(n.to_le_bytes());
            out.push(0);
        }
        for f in &self.frames {
            if f.gce {
                out.extend([0x21, 0xF9, 0x04]);
                out.push(((f.dispose & 7) << 2) | u8::from(f.transparent.is_some()));
                out.extend(f.delay.to_le_bytes());
                out.push(f.transparent.unwrap_or(0));
                out.push(0);
            }
            out.push(0x2C);
            for v in [f.left, f.top, f.width, f.height] {
                out.extend(v.to_le_bytes());
            }
            let lct = f.local.as_ref().map(|t| table_size_field(t.len()));
            out.push(lct.map_or(0, |n| 0x80 | n) | if f.interlaced { 0x40 } else { 0 });
            if let Some(t) = &f.local {
                write_table(&mut out, t);
            }
            let table_len = f
                .local
                .as_ref()
                .or(self.global.as_ref())
                .map_or(0, |t| padded_len(t.len()));
            let max_index = f.pixels.iter().copied().max().map_or(0, usize::from);
            let min_code = bits_for(table_len.max(max_index + 1)).clamp(2, 8);
            let stored = if f.interlaced {
                interlace_rows(&f.pixels, usize::from(f.width), usize::from(f.height))
            } else {
                f.pixels.clone()
            };
            out.push(min_code as u8);
            for chunk in lzw_uncompressed(&stored, min_code).chunks(255) {
                out.push(chunk.len() as u8);
                out.extend(chunk);
            }
            out.push(0);
        }
        out.push(0x3B);
        out
    }
}

/// Entries a colour table of `len` colours occupies on disk (a power of two, at least 2).
fn padded_len(len: usize) -> usize {
    len.max(2).next_power_of_two()
}

fn table_size_field(len: usize) -> u8 {
    assert!(len <= 256);
    (padded_len(len).trailing_zeros() - 1) as u8
}

fn write_table(out: &mut Vec<u8>, table: &[Rgb]) {
    for c in table {
        out.extend(c);
    }
    for _ in table.len()..padded_len(table.len()) {
        out.extend([0, 0, 0]);
    }
}

fn bits_for(n: usize) -> usize {
    n.next_power_of_two().trailing_zeros() as usize
}

/// Rows in the order GIF stores an interlaced image: every 8th from 0, every 8th from 4,
/// every 4th from 2, every 2nd from 1.
fn interlace_rows(pixels: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len());
    for (start, step) in [(0, 8), (4, 8), (2, 4), (1, 2)] {
        for y in (start..h).step_by(step) {
            out.extend(&pixels[y * w..(y + 1) * w]);
        }
    }
    out
}

/// A valid LZW stream that never compresses: every pixel is a literal code and the table is
/// reset often enough that the code width never has to grow.
fn lzw_uncompressed(pixels: &[u8], min_code: usize) -> Vec<u8> {
    let clear = 1usize << min_code;
    let width = min_code + 1;
    // After a clear, each further code adds one table entry; stay below 2^width.
    let per_clear = ((1usize << min_code) - 3).max(1);
    let mut bits = BitWriter::default();
    for group in pixels.chunks(per_clear) {
        bits.put(clear, width);
        for &p in group {
            bits.put(usize::from(p), width);
        }
    }
    bits.put(clear + 1, width);
    bits.finish()
}

#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    n: usize,
}

impl BitWriter {
    fn put(&mut self, code: usize, width: usize) {
        self.acc |= (code as u32) << self.n;
        self.n += width;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// Append decoded packets into one stream; the canvas is not reset at cycle boundaries.
pub fn repeated_stream(bytes: &[u8], cycles: usize) -> Vec<u8> {
    let mut reader = gif::DecodeOptions::new().read_info(bytes).unwrap();
    let table = reader.global_palette().unwrap_or_default().to_vec();
    let mut frames = Vec::new();
    while let Some(frame) = reader.read_next_frame().unwrap() {
        let mut frame = frame.clone();
        // read_next_frame has already reordered interlaced pixels into rows.
        frame.interlaced = false;
        frames.push(frame);
    }
    let mut stream = Vec::new();
    {
        let mut writer =
            gif::Encoder::new(&mut stream, reader.width(), reader.height(), &table).unwrap();
        for _ in 0..cycles {
            for frame in &frames {
                writer.write_frame(frame).unwrap();
            }
        }
    }
    stream
}

pub fn continuous_timeline(bytes: &[u8], cycles: usize) -> Vec<(Vec<[u8; 4]>, u64)> {
    let mut timeline: Vec<(Vec<[u8; 4]>, u64)> = Vec::new();
    for frame in oracle::compose(&repeated_stream(bytes, cycles))
        .unwrap()
        .frames
    {
        if let Some((pixels, duration)) = timeline.last_mut().filter(|(p, _)| p == &frame.rgba) {
            let _ = pixels;
            *duration += u64::from(frame.played_cs);
        } else {
            timeline.push((frame.rgba, u64::from(frame.played_cs)));
        }
    }
    timeline
}
