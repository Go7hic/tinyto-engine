//! Pure-Rust lossless bzip2 multi-member compression and recompression.

#![forbid(unsafe_code)]

mod bits;
mod blocks;
mod entropy;
mod suffix;
mod transform;

use std::io;

const MAX_MEMBERS: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Fast,
    Smart,
    Archive,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recompressed {
    pub bytes: Vec<u8>,
    pub members: usize,
    pub smaller: usize,
}

/// Losslessly recompresses a bzip2 stream at `effort`, returning `Ok(Some(..))` only when
/// at least one verified member shrank.
pub fn recompress(source: &[u8], effort: Effort) -> io::Result<Option<Recompressed>> {
    let (target, mut budget, rounds, refinement) = match effort {
        Effort::Fast if source.len() > 4 << 20 => {
            return Err(invalid("compressed bzip2 input exceeds the Fast limit"));
        }
        Effort::Fast => (5, 8 << 20, 4, None),
        Effort::Smart => (9, 32 << 20, 6, Some((1 << 20, 2))),
        Effort::Archive => (9, 64 << 20, 8, Some((2 << 20, 3))),
    };
    let first = blocks::level(source)?;
    let refinement = refinement.filter(|&(limit, _)| source.len() <= limit);
    if refinement.is_none()
        && first >= target
        && !source[4..]
            .windows(4)
            .any(|w| w.starts_with(b"BZh") && (b'1'..b'0' + target).contains(&w[3]))
    {
        return Ok(None);
    }
    let mut remaining = source;
    let mut bytes = Vec::new();
    let mut members = 0;
    let mut smaller = 0;
    while !remaining.is_empty() {
        if members == MAX_MEMBERS {
            return Err(invalid("too many bzip2 members"));
        }
        let level = blocks::level(remaining)?;
        let refinement = match refinement {
            None => blocks::Refinement::None,
            Some((_, passes)) if level >= target => blocks::Refinement::AllBlocks(passes),
            Some((_, passes)) => blocks::Refinement::SingleBlock(passes),
        };
        let decoded = blocks::read(remaining, budget, refinement)?;
        budget -= decoded.payload.len();
        let (member, next) = remaining.split_at(decoded.consumed);
        let mut candidate = decoded.candidate;
        if level < target
            && decoded.blocks > 1
            && member.len() >= 128
            && member.len() * 100 < decoded.payload.len() * 97
        {
            let repacked = blocks::encode(&decoded.payload, target, rounds)?;
            if repacked.len() < member.len() {
                candidate = Some(repacked);
            }
        }
        if let Some(candidate) = candidate {
            bytes.extend_from_slice(&candidate);
            smaller += 1;
        } else {
            bytes.extend_from_slice(member);
        }
        members += 1;
        remaining = next;
    }
    Ok((smaller > 0).then_some(Recompressed {
        bytes,
        members,
        smaller,
    }))
}

pub(crate) fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
