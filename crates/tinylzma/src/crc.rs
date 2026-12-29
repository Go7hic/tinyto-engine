static CRC32: [[u32; 256]; 8] = {
    let reflected = crc_table(0xedb8_8320);
    let mut tables = [[0u32; 256]; 8];
    let mut byte = 0;
    while byte < 256 {
        tables[0][byte] = reflected[byte] as u32;
        byte += 1;
    }
    // Each successive table advances the contribution of a byte one position.
    let mut row = 1;
    while row < tables.len() {
        byte = 0;
        while byte < 256 {
            let prior = tables[row - 1][byte];
            tables[row][byte] = (prior >> 8) ^ tables[0][(prior & 255) as usize];
            byte += 1;
        }
        row += 1;
    }
    tables
};

const fn crc_table(polynomial: u64) -> [u64; 256] {
    let mut table = [0; 256];
    let mut index = 0;
    while index < 256 {
        let mut value = index as u64;
        let mut bit = 0;
        while bit < 8 {
            value = (value >> 1) ^ if value & 1 == 0 { 0 } else { polynomial };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

pub fn crc32(bytes: &[u8]) -> u32 {
    crc32_extend(0, bytes)
}

pub fn crc32_extend(checksum: u32, bytes: &[u8]) -> u32 {
    let mut value = !checksum;
    let words = bytes.chunks_exact(8);
    for word in words.clone() {
        let mixed = u64::from_le_bytes(word.try_into().unwrap()) ^ u64::from(value);
        let [a, b, c, d, e, f, g, h] = mixed.to_le_bytes().map(usize::from);
        value = CRC32[7][a] ^ CRC32[6][b] ^ CRC32[5][c] ^ CRC32[4][d]
            ^ CRC32[3][e] ^ CRC32[2][f] ^ CRC32[1][g] ^ CRC32[0][h];
    }
    for &byte in words.remainder() {
        value = (value >> 8) ^ CRC32[0][usize::from(value as u8 ^ byte)];
    }
    !value
}

pub fn crc64(bytes: &[u8]) -> u64 {
    static TABLES: [[u64; 256]; 4] = {
        let mut tables = [[0; 256]; 4];
        tables[0] = crc_table(0xc96c_5795_d787_0f42);
        let mut slice = 1;
        while slice < tables.len() {
            let mut byte = 0;
            while byte < 256 {
                let previous = tables[slice - 1][byte];
                tables[slice][byte] = (previous >> 8) ^ tables[0][(previous & 255) as usize];
                byte += 1;
            }
            slice += 1;
        }
        tables
    };
    let mut value = u64::MAX;
    let words = bytes.chunks_exact(4);
    for word in words.clone() {
        let mixed = value ^ u64::from(u32::from_le_bytes(word.try_into().unwrap()));
        let [a, b, c, d] = (mixed as u32).to_le_bytes().map(usize::from);
        value = (mixed >> 32) ^ TABLES[3][a] ^ TABLES[2][b] ^ TABLES[1][c] ^ TABLES[0][d];
    }
    for &byte in words.remainder() {
        value = (value >> 8) ^ TABLES[0][usize::from(value as u8 ^ byte)];
    }
    !value
}

#[cfg(test)]
mod tests {
    use super::{crc32, crc32_extend};

    #[test]
    fn the_crc32_of_a_word_and_a_tail_matches_incremental_checksums() {
        let bytes = b"123456789";
        let expected = 0xcbf4_3926;
        assert_eq!(crc32(bytes), expected);
        for first in 0..=bytes.len() {
            for second in first..=bytes.len() {
                let left = crc32(&bytes[..first]);
                let middle = crc32_extend(left, &bytes[first..second]);
                assert_eq!(crc32_extend(middle, &bytes[second..]), expected);
            }
        }
    }
}
