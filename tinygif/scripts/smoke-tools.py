#!/usr/bin/env python3
"""Exercise the real benchmark/validator commands on normal and tiny GIFs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def tiny_gif():
    out = bytearray(b'GIF89a\x02\x00\x02\x00\x80\x00\x00\xff\x00\x00\x00\x00\xff')
    for delay in (0, 5):
        out.extend(bytes([0x21, 0xf9, 4, 4, delay, 0, 0, 0]))
        out.extend(b'\x2c\x00\x00\x00\x00\x02\x00\x02\x00\x00\x02')
        acc = bits = 0; data = bytearray()
        for code in [4, 0, 4, 1, 4, 1, 4, 0, 5]:
            acc |= code << bits; bits += 3
            while bits >= 8:
                data.append(acc & 255); acc >>= 8; bits -= 8
        if bits:
            data.append(acc & 255)
        out.extend(bytes([len(data)]) + data + b'\x00')
    out.append(0x3b)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--binary', type=Path, required=True)
    a = ap.parse_args(); binary = a.binary.resolve(strict=True)
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix='tinygif-tool-smoke-') as temporary:
        tmp = Path(temporary); small = tmp/'small.gif'; small.write_bytes(tiny_gif())
        bad = tmp/'bad.gif'; data = bytearray(tiny_gif()); data[13:16] = b'\x00\xff\x00'; bad.write_bytes(data)
        q = subprocess.run([str(binary),'judge-all','75',str(small),str(bad)],capture_output=True,text=True)
        assert q.returncode == 2, 'small-image rejection must use the quality exit code'
        normal = root/'tests/fixtures/scene-block.gif'
        mismatch = tmp/'canvas-mismatch.gif'
        data = bytearray(normal.read_bytes())
        data[6:8] = (int.from_bytes(data[6:8], 'little') + 1).to_bytes(2, 'little')
        mismatch.write_bytes(data)
        q = subprocess.run([str(binary),'judge-all','75',str(normal),str(mismatch)],capture_output=True,text=True)
        assert q.returncode == 2 and 'Fail(Structure)' in q.stdout, q.stdout+q.stderr
        assert 'panicked' not in q.stderr
        output = tmp/'pairs'
        cmd = [sys.executable,str(root/'scripts/benchmark.py'),'--before',str(binary),'--after',str(binary),
               '--validator',str(binary),'--inputs',str(small),str(root/'tests/fixtures/scene-block.gif'),
               '--targets','68,75','--rounds','2','--output',str(output)]
        subprocess.run(cmd,cwd=root,check=True)
        summary = json.loads((output/'summary.json').read_text())
        assert summary['passed'] and summary['cells']==4 and summary['pairs']==8
        assert summary['complete_frame_validation']
        assert summary['validation_invocations'] > 0 and summary['validation_reuses'] >= 8
        assert not summary['errors'] and not summary['byte_losses']
        assert not any(c['before']['bytes'] != c['after']['bytes'] for c in json.loads((output/'cells.json').read_text()))
    print('benchmark smoke: 8 real pairs, full-frame validation and tiny-image rejection passed')


if __name__ == '__main__':
    main()
