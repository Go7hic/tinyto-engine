//! Seekable output for a rate-control trial. A retry may coexist with the
//! previous best pass, so avoid keeping two long movies resident.

use std::{
    fs::File,
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
};

use crate::{
    EncodeError,
    media::{mp4, y4m::TempMediaSpool},
};

const MEMORY_LIMIT: u64 = 16 << 20;

enum Storage {
    Memory(Cursor<Vec<u8>>),
    // Close the handle before the guard removes the file (also on Windows).
    Disk(File, TempMediaSpool),
}

pub(super) struct PassBuffer {
    storage: Storage,
    length: u64,
    limit: u64,
}

impl PassBuffer {
    pub(super) fn new() -> Self {
        Self {
            storage: Storage::Memory(Cursor::default()),
            length: 0,
            limit: MEMORY_LIMIT,
        }
    }

    pub(super) fn len(&self) -> u64 {
        self.length
    }

    fn spill(&mut self) -> Result<(), EncodeError> {
        let Storage::Memory(buf) = &self.storage else {
            return Ok(());
        };
        let (guard, mut file) = TempMediaSpool::create_mp4()?;
        file.write_all(buf.get_ref())?;
        file.seek(SeekFrom::Start(buf.position()))?;
        self.storage = Storage::Disk(file, guard);
        Ok(())
    }

    // Temporary storage is optional. If a volume fills up during a pass,
    // preserve every previously accepted byte, including partial writes.
    fn restore(&mut self) -> io::Result<()> {
        let Storage::Disk(file, _) = &mut self.storage else {
            return Ok(());
        };
        let pos = file.stream_position()?;
        file.rewind()?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        if bytes.len() as u64 != self.length {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let mut cursor = Cursor::new(bytes);
        cursor.set_position(pos);
        self.storage = Storage::Memory(cursor);
        self.limit = u64::MAX;
        Ok(())
    }

    pub(super) fn write_faststart(self, output: impl Write) -> Result<(), EncodeError> {
        match self.storage {
            Storage::Memory(buf) => mp4::write_faststart(buf, output),
            Storage::Disk(file, _guard) => mp4::write_faststart(file, output),
        }
    }
}

impl Seek for PassBuffer {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match &mut self.storage {
            Storage::Memory(buf) => buf.seek(pos),
            Storage::Disk(file, _) => file.seek(pos),
        }
    }
}

impl Write for PassBuffer {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if let Storage::Memory(buf) = &self.storage
            && buf.position().saturating_add(data.len() as u64) > self.limit
            && self.spill().is_err()
        {
            // Keep the original cursor intact if opening or seeding a spool failed.
            self.limit = u64::MAX;
        }
        if let Storage::Disk(file, _) = &mut self.storage {
            let at = file.stream_position()?;
            match file.write(data) {
                Ok(n) => {
                    self.length = self.length.max(at + n as u64);
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => return Err(e),
                Err(_) => self.restore()?,
            }
        }
        let Storage::Memory(buf) = &mut self.storage else {
            unreachable!()
        };
        let n = buf.write(data)?;
        self.length = buf.get_ref().len() as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        match &mut self.storage {
            Storage::Memory(buf) => buf.flush(),
            Storage::Disk(file, _) => file.flush(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_and_faststart_preserve_media_and_offsets() {
        let mut pass = PassBuffer::new();
        pass.limit = 48;
        pass.write_all(mp4::FILE_TYPE).unwrap();
        let start = pass.len();
        pass.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0").unwrap();
        pass.write_all(&[0x5a; 100]).unwrap();
        assert!(matches!(pass.storage, Storage::Disk(..)));
        pass.seek(SeekFrom::Start(start + 8)).unwrap();
        pass.write_all(&116u64.to_be_bytes()).unwrap();
        assert_eq!(pass.len(), start + 116);
        pass.seek(SeekFrom::End(0)).unwrap();
        let mut index = b"\0\0\0\x34moov\0\0\0\x14stco\0\0\0\0\0\0\0\x01\0\0\0\x2c\0\0\0\x18co64\0\0\0\0\0\0\0\x01\0\0\0\0\0\0\0\x30".to_vec();
        pass.write_all(&index).unwrap();
        let mut on_disk = Vec::new();
        pass.write_faststart(&mut on_disk).unwrap();
        index[24..28].copy_from_slice(&96u32.to_be_bytes());
        index[44..52].copy_from_slice(&100u64.to_be_bytes());
        let mut expected = mp4::FILE_TYPE.to_vec();
        expected.extend_from_slice(&index);
        expected.extend_from_slice(b"\0\0\0\x01mdat");
        expected.extend_from_slice(&116u64.to_be_bytes());
        expected.extend_from_slice(&[0x5a; 100]);
        assert_eq!(on_disk, expected);
    }

    #[test]
    fn disk_fallback_keeps_the_seek_position_and_does_not_spill_again() {
        let mut pass = PassBuffer::new();
        pass.limit = 5;
        pass.write_all(b"1234").unwrap();
        pass.write_all(b"5678").unwrap();
        pass.seek(SeekFrom::Start(2)).unwrap();
        pass.restore().unwrap();
        pass.write_all(b"here").unwrap();
        let Storage::Memory(buf) = pass.storage else {
            panic!("expected memory fallback")
        };
        assert_eq!(buf.into_inner(), b"12here78");
    }
}
