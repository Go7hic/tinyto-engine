#!/usr/bin/env python3
"""Paired tinygif example runs with frozen inputs and retained failed results."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

try:
    import resource
except ImportError:
    resource = None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def child_cpu():
    if resource is None:
        return None
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--before', type=Path, required=True, help='frozen lossy_report executable')
    ap.add_argument('--after', type=Path, required=True, help='candidate lossy_report executable')
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest', type=Path)
    source.add_argument('--inputs', type=Path, nargs='+')
    ap.add_argument('--corpus-root', type=Path, default=Path('.'))
    ap.add_argument('--targets', default='68,72,75,82,88')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--effort', choices=['fast', 'normal', 'max'], default='normal')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--timeout', type=float, default=120)
    ap.add_argument('--max-byte-ratio', type=float, default=1.0)
    ap.add_argument('--max-wall-ratio', type=float)
    ap.add_argument('--validator', type=Path, help='lossy_report with judge-all; checks every output frame')
    a = ap.parse_args()
    targets = [float(t) for t in a.targets.split(',')]
    if a.rounds < 1 or a.workers < 1 or not targets or any(not 0 <= t <= 100 for t in targets):
        ap.error('positive rounds/workers and targets in 0..100 are required')
    if len(set(targets)) != len(targets) or a.timeout <= 0 or not math.isfinite(a.timeout):
        ap.error('targets must be unique and timeout positive and finite')
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in [a.max_byte_ratio, a.max_wall_ratio]):
        ap.error('ratio limits must be positive and finite')
    binaries = {s: p.resolve(strict=True) for s, p in [('before', a.before), ('after', a.after)]}
    if a.manifest:
        entries = json.loads(a.manifest.read_text())['files']
        inputs = [(e['file'], (a.corpus_root / e['file']).resolve(strict=True), e['sha256']) for e in entries]
    else:
        inputs = [(str(p), p.resolve(strict=True), sha(p)) for p in a.inputs]
    assert len({i for i, _, _ in inputs}) == len(inputs), 'duplicate input IDs'
    assert inputs, 'empty corpus'
    hashes = {s: sha(p) for s, p in binaries.items()}
    validator = a.validator.resolve(strict=True) if a.validator else None
    validator_hash = sha(validator) if validator else None
    harness_hash = sha(Path(__file__))
    validations = {}
    validation_invocations = validation_reuses = 0

    def freeze():
        assert all(sha(p) == digest for _, p, digest in inputs), 'input changed or manifest mismatch'
        assert all(sha(binaries[s]) == digest for s, digest in hashes.items()), 'binary changed'
        assert validator is None or sha(validator) == validator_hash, 'validator changed'
        assert sha(Path(__file__)) == harness_hash, 'harness changed'

    freeze()
    a.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(targets=targets, rounds=a.rounds, workers=a.workers, effort=a.effort,
                    max_byte_ratio=a.max_byte_ratio, max_wall_ratio=a.max_wall_ratio,
                    binaries=hashes, inputs={i: h for i, _, h in inputs}, validator=validator_hash,
                    harness=harness_hash, quality_reuse='same source, target and validator; SHA filter plus exact candidate-byte equality',
                    scope='lossy_report run; engine timing excludes its separate Exact baseline and file I/O; process timing includes both',
                    cpu_scope='process CPU on Unix; example engine CPU is macOS-only and otherwise null')
    (a.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('TINYGIF_', 'TINYTO_GIF_'))}
    env.update(RAYON_NUM_THREADS=str(a.workers), TINYGIF_EFFORT=a.effort)
    rows = []
    columns = ['file', 'target', 'round', 'side', 'bytes', 'sha256', 'mode', 'encodes', 'judged',
               'engine_wall_ms', 'engine_cpu_ms', 'process_wall_ms', 'process_cpu_ms', 'quality', 'error']
    with (a.output / 'paired.tsv').open('w', newline='') as f:
        writer = csv.DictWriter(f, columns, delimiter='\t'); writer.writeheader()
        for r in range(a.rounds):
            for i, (name, path, _) in enumerate(inputs):
                for j, target in enumerate(targets):
                    for side in (['before', 'after'] if (r+i+j) % 2 == 0 else ['after', 'before']):
                        dest = a.output / f'r{r+1}-input{i}-t{target:g}-{side}'; dest.mkdir()
                        row = dict(file=name, target=target, round=r+1, side=side)
                        start_cpu = child_cpu(); start = time.perf_counter()
                        try:
                            q = subprocess.run([str(binaries[side]), 'run', f'{target:g}', str(path)],
                                env=dict(env, TINYGIF_OUT_DIR=str(dest.resolve())),
                                capture_output=True, text=True, timeout=a.timeout)
                            row['process_wall_ms'] = (time.perf_counter()-start)*1000
                            row['process_cpu_ms'] = None if start_cpu is None else (child_cpu()-start_cpu)*1000
                            (dest / 'stdout.txt').write_text(q.stdout); (dest / 'stderr.txt').write_text(q.stderr)
                            assert q.returncode == 0, f'exit {q.returncode}'
                            report, = list(csv.DictReader(io.StringIO(q.stdout), delimiter='\t'))
                            assert report['mode'] in ('exact', 'rd'), report
                            assert float(report['T']) == target
                            output, = list(dest.glob('*.gif'))
                            row.update(bytes=output.stat().st_size, sha256=sha(output), mode=report['mode'],
                                encodes=int(report['encodes']), judged=int(report['judged']),
                                engine_wall_ms=float(report['wall_s'])*1000,
                                engine_cpu_ms=(float(report['cpu_s'])*1000 if sys.platform == 'darwin' else None),
                                quality='sampled-and-floors')
                            if validator:
                                key = (str(path), target, row['sha256'])
                                prior = validations.get(key)
                                if prior is not None and output.read_bytes() == prior[0].read_bytes():
                                    validation_reuses += 1
                                    detail = f'Reused exact-byte validation from {prior[0]}\n' + prior[1]
                                else:
                                    validation_invocations += 1
                                    v = subprocess.run([str(validator), 'judge-all', f'{target:g}', str(path), str(output)],
                                        env=env, capture_output=True, text=True, timeout=a.timeout)
                                    detail = v.stdout+v.stderr
                                    (dest / 'quality.txt').write_text(detail)
                                    assert v.returncode == 0, 'complete-frame quality/mask check failed'
                                    validations[key] = (output, detail)
                                (dest / 'quality.txt').write_text(detail)
                                row['quality'] = 'complete-frame'
                        except (AssertionError, ValueError, KeyError, OSError, subprocess.TimeoutExpired) as e:
                            row['error'] = str(e)
                        writer.writerow(row); f.flush(); rows.append(row)
            freeze()
            print(f'round {r+1}/{a.rounds} recorded', flush=True)
    freeze()
    failures = [r for r in rows if r.get('error')]
    cells = []
    for name, _, _ in inputs:
        for t in targets:
            sides = {}
            for s in binaries:
                group = [r for r in rows if r['file'] == name and r['target'] == t and r['side'] == s and not r.get('error')]
                if len(group) != a.rounds:
                    break
                assert len({r['sha256'] for r in group}) == 1, 'output changed across rounds'
                sides[s] = {m: statistics.median(r[m] for r in group) for m in ['bytes', 'engine_wall_ms', 'process_wall_ms']}
            if len(sides) == 2:
                cells.append(dict(file=name, target=t, **sides))
    def total_ratio(metric):
        denom = sum(c['before'][metric] for c in cells)
        return sum(c['after'][metric] for c in cells)/denom if denom else None
    byte_losses = [c for c in cells if c['after']['bytes'] > c['before']['bytes']*a.max_byte_ratio]
    wall = total_ratio('engine_wall_ms')
    passed = not failures and not byte_losses and len(cells) == len(inputs)*len(targets)
    if a.max_wall_ratio is not None:
        passed = passed and wall is not None and wall <= a.max_wall_ratio
    summary = dict(cells=len(cells), pairs=len(rows)//2, errors=failures, byte_losses=byte_losses,
                   wall_ratio=wall, process_wall_ratio=total_ratio('process_wall_ms'), passed=passed,
                   complete_frame_validation=validator is not None,
                   validation_invocations=validation_invocations, validation_reuses=validation_reuses)
    (a.output / 'cells.json').write_text(json.dumps(cells, indent=2)+'\n')
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
