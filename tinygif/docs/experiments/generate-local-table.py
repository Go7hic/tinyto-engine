#!/usr/bin/env python3
"""Generate a synthetic wide-global-table GIF with a large four-color last frame."""
import argparse
from pathlib import Path
import struct


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--reuse-prefix', action='store_true', help='negative control: redraw only one prefix pixel')
    args = ap.parse_args()
    path = args.output
    side = 256
    colours = [(i, 252-i, 7) for i in range(252)] + [(10,200,30), (200,10,90), (40,40,220), (230,220,20)]
    out = bytearray(b'GIF89a' + struct.pack('<HHBBB', side, side, 0xf7, 0, 0))
    out.extend(bytes(c for colour in colours for c in colour))
    out.extend(b'\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00')
    state = 0x2545f491
    first = []
    last = []
    for _ in range(side*side):
        state = (state*1664525 + 1013904223) & 0xffffffff
        first.append((state >> 24) % 252)
        state = (state*1664525 + 1013904223) & 0xffffffff
        last.append(252 + (state >> 24) % 4)
    # Every prefix color must be redrawn twice. Reusing the first canvas
    # would let the planner rank the last four colors at the start of its GCT.
    if args.reuse_prefix:
        second = first.copy()
        second[0] = (second[0]+1) % 252
    else:
        second = [(symbol+1) % 252 for symbol in first]
    for plane in [first, second, last]:
        out.extend(b'\x21\xf9\x04\x04\x07\x00\x00\x00')
        out.extend(b'\x2c' + struct.pack('<HHHHB', 0, 0, side, side, 0) + b'\x08')
        # A clear per literal keeps every input code at nine bits. Source coding
        # is intentionally simple; compare decoded pixels and encoded outputs.
        acc = bits = 0
        data = bytearray()
        for code in (code for symbol in plane for code in [256, symbol]):
            acc |= code << bits
            bits += 9
            while bits >= 8:
                data.append(acc & 255)
                acc >>= 8
                bits -= 8
        acc |= 257 << bits
        bits += 9
        while bits > 0:
            data.append(acc & 255)
            acc >>= 8
            bits -= 8
        for start in range(0, len(data), 255):
            chunk = data[start:start+255]
            out.extend(bytes([len(chunk)]) + chunk)
        out.append(0)
    out.append(0x3b)
    with path.open('xb') as f:
        f.write(out)
    print(f'{path}: {len(out)} bytes')


if __name__ == '__main__':
    main()
