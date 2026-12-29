#!/usr/bin/env python3
"""Generate a variable-delay low-amplitude noise trial, not a proven byte win."""
import argparse
from pathlib import Path
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    width = height = 96
    out = bytearray(b'GIF89a' + struct.pack('<HHBBB', width, height, 0, 0, 0))
    out.extend(bytes.fromhex('21ff0b4e45545343415045322e300301000000'))
    for frame, (noise, delay) in enumerate(zip([3, 0, 6, 3, 0, 6], [2, 100, 2, 2, 100, 2])):
        out.extend(bytes.fromhex('21f90404') + struct.pack('<H', delay) + bytes(2))
        out.extend(b',' + struct.pack('<HHHHB', 0, 0, width, height, 0x87))
        out.extend(bytes(value for shade in range(256) for value in (shade, shade, shade)))
        out.append(8)
        indices = []
        for y in range(height):
            for x in range(width):
                shade = 96 + (x // 24) * 24
                if 16 < x < 80 and 16 < y < 80:
                    shade -= noise * (1 + (x // 8 + y // 8) % 2)
                if y < 4 and frame * 8 <= x < frame * 8 + 4:
                    shade = 240
                indices.append(shade)
        codes = [value for index in indices for value in (256, index)] + [257]
        data = bytearray()
        accumulator = bits = 0
        for code in codes:
            accumulator |= code << bits
            bits += 9
            while bits >= 8:
                data.append(accumulator & 255)
                accumulator >>= 8
                bits -= 8
        if bits:
            data.append(accumulator)
        for start in range(0, len(data), 255):
            chunk = data[start:start + 255]
            out.append(len(chunk))
            out.extend(chunk)
        out.append(0)
    out.append(0x3b)
    with args.output.open('xb') as output:
        output.write(out)
    print(f'{args.output}: {len(out)} bytes')


if __name__ == '__main__':
    main()
