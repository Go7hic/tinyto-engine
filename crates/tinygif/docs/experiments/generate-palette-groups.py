#!/usr/bin/env python3
"""Generate disjoint frame palettes whose equally popular colours interleave."""

import argparse
from pathlib import Path
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = bytearray(b'GIF89a' + struct.pack('<HHBBB', 20, 5, 0, 0, 0))
    out.extend(b'\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00')
    for frame in range(12):
        out.extend(b'\x21\xf9\x04\x04' + struct.pack('<H', 3 + frame) + b'\0\0')
        out.extend(b'\x2c' + struct.pack('<HHHHB', 0, 0, 20, 5, 0x86))
        for colour in range(100):
            value = 4 * colour + frame % 4
            out.extend([value & 255, value >> 8, 80])
        out.extend(bytes(3 * 28))
        # Clear before each literal: every code stays eight bits wide.
        data = bytes(value for colour in range(100) for value in (128, colour)) + b'\x81'
        out.extend(bytes([7, len(data)]) + data + b'\0')
    out.append(0x3b)
    with args.output.open('xb') as output:
        output.write(out)
    print(f'{args.output}: {len(out)} bytes')


if __name__ == '__main__':
    main()
