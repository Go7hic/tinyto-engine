#!/usr/bin/env python3
"""Generate a large local-palette research input, not a proven byte win."""

import argparse
from pathlib import Path
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = bytearray(b'GIF89a' + struct.pack('<HHBBB', 400, 400, 0, 0, 0))
    out.extend(b'\x21\xff\x0bNETSCAPE2.0\x03\x01\0\0\0')
    plane = [(x // 40) + (y // 40) * 10 for y in range(400) for x in range(400)]
    for frame in range(4):
        out.extend(b'\x21\xf9\x04\x04\x07\0\0\0')
        out.extend(b'\x2c' + struct.pack('<HHHHB', 0, 0, 400, 400, 0x86))
        for colour in range(100):
            out.extend([frame * 80, (colour % 10) * 28, (colour // 10) * 28])
        out.extend(bytes(3 * 28))
        out.append(7)
        data = bytes(value for pixel in plane for value in (128, pixel)) + b'\x81'
        for start in range(0, len(data), 255):
            chunk = data[start:start + 255]
            out.extend(bytes([len(chunk)]) + chunk)
        out.append(0)
    out.append(0x3b)
    with args.output.open('xb') as output:
        output.write(out)
    print(f'{args.output}: {len(out)} bytes')


if __name__ == '__main__':
    main()
