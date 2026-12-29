use super::{
    probability, range::RangeReader, split_probability, EncodedBlock, Partition, MIN_BLOCK,
};
use crate::DecodeError;

pub(super) struct PartitionReader {
    small: [[u16; 5]; 4],
    large: [[[u16; 11]; 4]; 3],
}

impl PartitionReader {
    pub(super) fn new() -> Self {
        Self {
            small: probability::PARTITION_8,
            large: [
                probability::PARTITION_16,
                probability::PARTITION_32,
                probability::PARTITION_64,
            ],
        }
    }

    pub(super) fn read(
        &mut self,
        reader: &mut RangeReader<'_>,
        [above, left]: [EncodedBlock; 2],
        side: usize,
        [has_rows, has_cols]: [bool; 2],
    ) -> Result<Partition, DecodeError> {
        let context = usize::from(above.width > 0 && above.width < side)
            + 2 * usize::from(left.height > 0 && left.height < side);
        let cdf: &mut [u16] = if side == MIN_BLOCK {
            &mut self.small[context]
        } else {
            &mut self.large[side.ilog2() as usize - 4][context]
        };
        if has_rows && has_cols {
            return match reader.symbol(cdf) {
                0 => Ok(Partition::Keep),
                1 => Ok(Partition::Horizontal),
                2 => Ok(Partition::Vertical),
                3 => Ok(Partition::Split),
                _ => Err(DecodeError::Unsupported),
            };
        }
        if has_rows || has_cols {
            let probability = split_probability(cdf, has_rows);
            if reader.symbol_static(&[32768 - probability, 32768, 0]) != 1 {
                return Err(DecodeError::Unsupported);
            }
        }
        Ok(Partition::Split)
    }
}
