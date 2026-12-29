#!/usr/bin/env python3
"""Fair, reproducible pure-codec benchmark suite for tinyto-engine.

Subcommands:
  streams   Compare tinybrotli/tinyzstd/tinybzip2/tinylzma against official C encoders
            (brotli, zstd, bzip2, xz) at default AND max compression levels with
            independent official-decoder SHA-256 verification.
  images    Compare tinywebp/tinyjxl/tinypng against cwebp/cjxl on Kodak PNGs
            (lossless exact-pixel match + lossy RD curve & PCHIP BD-Rate).
  hevc      Compare tinymedia-hevc (Speed 3/6/9) against libx265 (fast/medium) and
            hevc_videotoolbox on identical Y4M inputs across 4 matched quality points,
            reporting video-stream bytes, MP4 bytes, VMAF (mean/P05/min), PSNR-Y,
            Wall/CPU/RSS, host load, strict decode, and PCHIP BD-Rate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import platform
import resource
import shutil
import statistics
import subprocess as sp
import sys
import tempfile
import time
from collections import defaultdict

REPO = pathlib.Path(__file__).resolve().parent.parent
BENCH_CODEC = REPO / "target" / "release" / "examples" / "bench_codec"
TINYMEDIA = REPO / "target" / "release" / "tinymedia-native"


def which_tool(name: str) -> str | None:
    extra = os.environ.get("TINYTO_ENCODER_PATH")
    if extra:
        cand = pathlib.Path(extra) / name
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return shutil.which(name)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def host_load() -> float:
    return os.getloadavg()[0]


def run_timed(cmd: list[str], env: dict[str, str] | None = None) -> dict:
    """Run subprocess and measure wall time, child CPU (user+sys), and peak RSS."""
    load_before = host_load()
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    proc = sp.run(cmd, stdout=sp.PIPE, stderr=sp.PIPE, env=env)
    wall_s = time.perf_counter() - t0
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    load_after = host_load()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stderr: {proc.stderr.decode('utf-8', 'replace')[:800]}"
        )
    cpu_s = (ru_after.ru_utime - ru_before.ru_utime) + (ru_after.ru_stime - ru_before.ru_stime)
    return {
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "load_before": load_before,
        "load_after": load_after,
        "stdout": proc.stdout.decode("utf-8", "replace"),
        "stderr": proc.stderr.decode("utf-8", "replace"),
    }


def run_timed_rss(cmd: list[str], env: dict[str, str] | None = None) -> dict:
    """Use /usr/bin/time -l on macOS to capture exact per-process peak RSS + CPU + wall."""
    load_before = host_load()
    t0 = time.perf_counter()
    if platform.system() == "Darwin":
        wrapped = ["/usr/bin/time", "-l", *cmd]
    else:
        wrapped = cmd
    proc = sp.run(wrapped, stdout=sp.PIPE, stderr=sp.PIPE, env=env)
    wall_s = time.perf_counter() - t0
    load_after = host_load()
    stderr = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nstderr: {stderr[:800]}")
    rss_mib = 0.0
    cpu_s = 0.0
    if platform.system() == "Darwin":
        for line in stderr.splitlines():
            s = line.strip()
            if s.endswith("maximum resident set size"):
                rss_mib = int(s.split()[0]) / (1024 * 1024)
            elif " real " in f" {s} " and " user " in s and " sys" in s:
                parts = s.split()
                try:
                    u_idx = parts.index("user")
                    s_idx = parts.index("sys")
                    cpu_s = float(parts[u_idx - 1]) + float(parts[s_idx - 1])
                except (ValueError, IndexError):
                    pass
    return {
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "rss_mib": rss_mib,
        "load_before": load_before,
        "load_after": load_after,
        "stdout": proc.stdout.decode("utf-8", "replace"),
        "stderr": stderr,
    }


def pchip_bd_rate(rate_ref: list[float], qual_ref: list[float], rate_tst: list[float], qual_tst: list[float]) -> float | None:
    """Compute Bjontegaard Delta Rate (%) using monotone PCHIP cubic Hermite interpolation
    of log10(rate) as a function of quality over the overlapping quality interval.
    Negative values mean the test encoder uses fewer bits at the same quality.
    """
    pts_a = sorted(zip(qual_ref, [math.log10(r) for r in rate_ref]))
    pts_b = sorted(zip(qual_tst, [math.log10(r) for r in rate_tst]))
    # Deduplicate strictly increasing x
    def dedup(pts):
        out = []
        for x, y in pts:
            if not out or x > out[-1][0] + 1e-9:
                out.append((x, y))
        return out
    pts_a = dedup(pts_a)
    pts_b = dedup(pts_b)
    if len(pts_a) < 2 or len(pts_b) < 2:
        return None
    q_min = max(pts_a[0][0], pts_b[0][0])
    q_max = min(pts_a[-1][0], pts_b[-1][0])
    if q_max <= q_min + 1e-6:
        return None

    def pchip_slopes(xs, ys):
        n = len(xs)
        h = [xs[i + 1] - xs[i] for i in range(n - 1)]
        delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
        d = [0.0] * n
        if n == 2:
            d[0] = d[1] = delta[0]
            return d
        for k in range(1, n - 1):
            if delta[k - 1] * delta[k] > 0:
                w1 = 2 * h[k] + h[k - 1]
                w2 = h[k] + 2 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
            else:
                d[k] = 0.0
        # Endpoints (Fritsch-Carlson)
        def edge(h0, h1, m0, m1):
            val = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
            if val * m0 <= 0:
                return 0.0
            if m0 * m1 <= 0 and abs(val) > abs(3 * m0):
                return 3 * m0
            return val
        d[0] = edge(h[0], h[1], delta[0], delta[1])
        d[-1] = edge(h[-1], h[-2], delta[-1], delta[-2])
        return d

    def pchip_eval(xs, ys, ds, x):
        # Find interval
        n = len(xs)
        i = 0
        while i < n - 2 and x > xs[i + 1]:
            i += 1
        h = xs[i + 1] - xs[i]
        t = (x - xs[i]) / h
        h00 = (2 * t**3 - 3 * t**2 + 1)
        h10 = (t**3 - 2 * t**2 + t)
        h01 = (-2 * t**3 + 3 * t**2)
        h11 = (t**3 - t**2)
        return h00 * ys[i] + h10 * h * ds[i] + h01 * ys[i + 1] + h11 * h * ds[i + 1]

    xa, ya = [p[0] for p in pts_a], [p[1] for p in pts_a]
    xb, yb = [p[0] for p in pts_b], [p[1] for p in pts_b]
    da, db = pchip_slopes(xa, ya), pchip_slopes(xb, yb)

    # Composite Simpson integration over [q_min, q_max]
    steps = 1000
    dx = (q_max - q_min) / steps
    acc = 0.0
    for k in range(steps + 1):
        x = q_min + k * dx
        w = 1 if (k == 0 or k == steps) else (4 if k % 2 == 1 else 2)
        diff = pchip_eval(xb, yb, db, x) - pchip_eval(xa, ya, da, x)
        acc += w * diff
    avg_log_diff = (acc * dx / 3.0) / (q_max - q_min)
    return (10.0 ** avg_log_diff - 1.0) * 100.0


# ---------------------------------------------------------------------------
# Subcommand 1: Fair Lossless Stream Compression Benchmark
# ---------------------------------------------------------------------------
def build_stream_corpus(work_dir: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    corpus_dir = work_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, pathlib.Path]] = []

    # 1. Concatenated Rust source files (~2 MB deterministic slice)
    rust_out = corpus_dir / "rust_sources.rs"
    buf = bytearray()
    for p in sorted((REPO / "crates").rglob("*.rs")):
        if len(buf) >= 2_000_000:
            break
        buf.extend(p.read_bytes())
    rust_out.write_bytes(bytes(buf[:2_000_000]))
    files.append(("rust_sources_2mb", rust_out))

    # 2. Structured text/CSV/Markdown/TOML (~1 MB)
    docs_out = corpus_dir / "docs_and_manifests.txt"
    buf = bytearray()
    for pat in ["*.md", "*.csv", "*.toml", "*.lock"]:
        for p in sorted(REPO.rglob(pat)):
            if ".git" in p.parts or "target" in p.parts:
                continue
            buf.extend(p.read_bytes())
    docs_out.write_bytes(bytes(buf[:1_000_000]))
    files.append(("docs_manifests_1mb", docs_out))

    # 3. Real compiled Mach-O executable binary (2 MB slice of bench_codec)
    bin_out = corpus_dir / "macho_binary.bin"
    raw_bin = BENCH_CODEC.read_bytes()
    bin_out.write_bytes(raw_bin[: min(len(raw_bin), 2_000_000)])
    files.append(("macho_binary_2mb", bin_out))

    # 4. Mixed real PNG/Kodak raw RGB raster if available, else Cargo.lock repeated+mixed
    kodak_dir = pathlib.Path("/tmp/tinyto-fair-bench/kodak")
    if kodak_dir.exists() and list(kodak_dir.glob("*.png")):
        raw_out = corpus_dir / "kodak_raw_rgb.bin"
        ffmpeg = which_tool("ffmpeg")
        p0 = sorted(kodak_dir.glob("*.png"))[0]
        sp.run([ffmpeg, "-y", "-v", "error", "-i", str(p0), "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_out)], check=True)
        files.append(("kodak_raw_rgb_1mb", raw_out))

    return files


def cmd_streams(args: argparse.Namespace) -> None:
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(tempfile.mkdtemp(prefix="tinyto-streams-"))
    try:
        corpus = build_stream_corpus(work)
        specs = [
            ("brotli", "br", ["brotli", "-f", "-q", "6", "-o"], ["brotli", "-f", "-q", "11", "-o"], ["brotli", "-d", "-c"]),
            ("zstd", "zst", ["zstd", "-f", "-q", "-3", "-o"], ["zstd", "-f", "-q", "-19", "-o"], ["zstd", "-d", "-c"]),
            ("bzip2", "bz2", ["bzip2", "-6", "-c"], ["bzip2", "-9", "-c"], ["bzip2", "-d", "-c"]),
            ("xz", "xz", ["xz", "-6", "-c"], ["xz", "-9", "-c"], ["xz", "-d", "-c"]),
        ]

        rows = []
        trials = args.trials
        for fmt, ext, def_cmd, max_cmd, dec_cmd in specs:
            for name, raw_path in corpus:
                raw_bytes = raw_path.stat().st_size
                raw_sha = sha256_file(raw_path)

                def run_ref(cmd_prefix: list[str], out_file: pathlib.Path) -> tuple[int, float, float]:
                    walls, cpus = [], []
                    for _ in range(trials):
                        if "-c" in cmd_prefix:
                            t0 = time.perf_counter()
                            ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
                            with out_file.open("wb") as fout:
                                p = sp.run([*cmd_prefix, str(raw_path)], stdout=fout, stderr=sp.PIPE, check=True)
                            walls.append(time.perf_counter() - t0)
                            ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
                            cpus.append((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime))
                        else:
                            res = run_timed([*cmd_prefix, str(out_file), str(raw_path)])
                            walls.append(res["wall_s"])
                            cpus.append(res["cpu_s"])
                    return out_file.stat().st_size, statistics.median(walls), statistics.median(cpus)

                def verify_decode(comp_file: pathlib.Path) -> bool:
                    dec = sp.check_output([*dec_cmd, str(comp_file)])
                    return hashlib.sha256(dec).hexdigest() == raw_sha

                def_file = work / f"{name}.def.{ext}"
                max_file = work / f"{name}.max.{ext}"
                def_bytes, def_wall, def_cpu = run_ref(def_cmd, def_file)
                max_bytes, max_wall, max_cpu = run_ref(max_cmd, max_file)
                assert verify_decode(def_file) and verify_decode(max_file)

                for effort in ("smart", "archive"):
                    out_file = work / f"{name}.{effort}.{ext}"
                    walls, cpus = [], []
                    for _ in range(trials):
                        res = run_timed([str(BENCH_CODEC), "optimize", fmt, effort, str(def_file), str(out_file)])
                        walls.append(res["wall_s"])
                        cpus.append(res["cpu_s"])
                    ok = verify_decode(out_file)
                    assert ok, f"decode mismatch for {fmt} {effort} {name}"
                    tiny_bytes = out_file.stat().st_size
                    rows.append({
                        "format": fmt,
                        "sample": name,
                        "raw_bytes": raw_bytes,
                        "raw_sha256": raw_sha[:16],
                        "ref_default_bytes": def_bytes,
                        "ref_default_wall_s": round(def_wall, 4),
                        "ref_max_bytes": max_bytes,
                        "ref_max_wall_s": round(max_wall, 4),
                        "tiny_effort": effort,
                        "tiny_bytes": tiny_bytes,
                        "tiny_wall_s": round(statistics.median(walls), 4),
                        "tiny_cpu_s": round(statistics.median(cpus), 4),
                        "vs_ref_default_pct": round((tiny_bytes / def_bytes - 1) * 100, 3),
                        "vs_ref_max_pct": round((tiny_bytes / max_bytes - 1) * 100, 3),
                        "verified_sha256": ok,
                    })
                    print(
                        f"[streams] {fmt:6s} {effort:7s} {name:20s}: raw={raw_bytes:>9d} "
                        f"ref_def={def_bytes:>8d} ({def_wall:.3f}s) ref_max={max_bytes:>8d} ({max_wall:.3f}s) "
                        f"tiny={tiny_bytes:>8d} ({statistics.median(walls):.3f}s) "
                        f"vs_def={(tiny_bytes/def_bytes-1)*100:+.2f}% vs_max={(tiny_bytes/max_bytes-1)*100:+.2f}%",
                        flush=True,
                    )

        csv_path = out_dir / "runs.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {csv_path} ({len(rows)} rows)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Fair Image Benchmark (Lossless + Lossy RD / BD-Rate on Kodak)
# ---------------------------------------------------------------------------
def compute_psnr_ssim(ffmpeg: str, ref_png: pathlib.Path, dist_png: pathlib.Path) -> tuple[float, float]:
    cmd = [
        ffmpeg, "-v", "info", "-i", str(dist_png), "-i", str(ref_png),
        "-lavfi", "[0:v][1:v]ssim;[0:v][1:v]psnr", "-f", "null", "-",
    ]
    proc = sp.run(cmd, stdout=sp.PIPE, stderr=sp.PIPE, check=True)
    err = proc.stderr.decode("utf-8", "replace")
    psnr = float("nan")
    ssim = float("nan")
    for line in err.splitlines():
        if "Parsed_psnr" in line and "average:" in line:
            for tok in line.split():
                if tok.startswith("average:"):
                    v = tok.split(":")[1]
                    psnr = 100.0 if v == "inf" else float(v)
        if "Parsed_ssim" in line and "All:" in line:
            for tok in line.split():
                if tok.startswith("All:"):
                    ssim = float(tok.split(":")[1])
    return psnr, ssim


def decode_to_rgba_sha(ffmpeg: str, path: pathlib.Path, djxl: str | None, dwebp: str | None, work: pathlib.Path) -> tuple[str, pathlib.Path]:
    png_out = work / f"{path.name}.dec.png"
    ext = path.suffix.lower()
    if ext == ".jxl" and djxl:
        sp.run([djxl, str(path), str(png_out)], stdout=sp.PIPE, stderr=sp.PIPE, check=True)
    elif ext == ".webp" and dwebp:
        sp.run([dwebp, str(path), "-o", str(png_out)], stdout=sp.PIPE, stderr=sp.PIPE, check=True)
    elif ext == ".heic":
        sp.run(["sips", "-s", "format", "png", str(path), "--out", str(png_out)], stdout=sp.PIPE, stderr=sp.PIPE, check=True)
    elif ext == ".png":
        png_out = path
    else:
        sp.run([ffmpeg, "-y", "-v", "error", "-i", str(path), str(png_out)], check=True)
    raw = sp.check_output([ffmpeg, "-v", "error", "-i", str(png_out), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    return hashlib.sha256(raw).hexdigest(), png_out


def cmd_images(args: argparse.Namespace) -> None:
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kodak_dir = pathlib.Path(args.kodak_dir)
    pngs = sorted(kodak_dir.glob("kodim*.png"))
    if not pngs:
        raise RuntimeError(f"No kodim*.png found in {kodak_dir}")

    ffmpeg = which_tool("ffmpeg")
    cwebp = which_tool("cwebp")
    dwebp = which_tool("dwebp")
    cjxl = which_tool("cjxl")
    djxl = which_tool("djxl")
    assert ffmpeg and cwebp and dwebp and cjxl and djxl

    work = pathlib.Path(tempfile.mkdtemp(prefix="tinyto-images-"))
    try:
        lossless_rows = []
        lossy_rows = []

        # --- Part A: Lossless comparison (exact RGBA SHA-256 verified) ---
        for png in pngs:
            ref_sha, _ = decode_to_rgba_sha(ffmpeg, png, djxl, dwebp, work)
            png_bytes = png.stat().st_size

            # 1. WebP lossless: cwebp -lossless -z 6 vs -z 9 vs tinywebp lossless
            cw6 = work / f"{png.stem}.cw6.webp"
            cw9 = work / f"{png.stem}.cw9.webp"
            tw = work / f"{png.stem}.tiny.webp"
            r_cw6 = run_timed([cwebp, "-quiet", "-lossless", "-z", "6", str(png), "-o", str(cw6)])
            r_cw9 = run_timed([cwebp, "-quiet", "-lossless", "-z", "9", str(png), "-o", str(cw9)])
            r_tw = run_timed([str(BENCH_CODEC), "convert", "webp", str(png), str(tw)])
            for lbl, p, res in [("cwebp_z6", cw6, r_cw6), ("cwebp_z9", cw9, r_cw9), ("tinywebp", tw, r_tw)]:
                dec_sha, _ = decode_to_rgba_sha(ffmpeg, p, djxl, dwebp, work)
                assert dec_sha == ref_sha, f"lossless mismatch {lbl} {png.name}"
                lossless_rows.append({
                    "format": "webp_lossless", "image": png.name, "source_png_bytes": png_bytes,
                    "encoder": lbl, "bytes": p.stat().st_size, "wall_s": round(res["wall_s"], 4),
                    "exact_rgba": True,
                })

            # 2. JXL lossless: cjxl -d 0 -e 7 vs tinyjxl lossless
            cj7 = work / f"{png.stem}.cj7.jxl"
            tj = work / f"{png.stem}.tiny.jxl"
            r_cj7 = run_timed([cjxl, str(png), str(cj7), "-d", "0", "-e", "7", "--quiet"])
            r_tj = run_timed([str(BENCH_CODEC), "convert", "jxl", str(png), str(tj)])
            for lbl, p, res in [("cjxl_e7", cj7, r_cj7), ("tinyjxl", tj, r_tj)]:
                dec_sha, _ = decode_to_rgba_sha(ffmpeg, p, djxl, dwebp, work)
                assert dec_sha == ref_sha, f"lossless mismatch {lbl} {png.name}"
                lossless_rows.append({
                    "format": "jxl_lossless", "image": png.name, "source_png_bytes": png_bytes,
                    "encoder": lbl, "bytes": p.stat().st_size, "wall_s": round(res["wall_s"], 4),
                    "exact_rgba": True,
                })

            # 3. PNG lossless: tinypng optimize vs original Kodak PNG
            tp = work / f"{png.stem}.tiny.png"
            r_tp = run_timed([str(BENCH_CODEC), "optimize", "png", "archive", str(png), str(tp)])
            dec_sha, _ = decode_to_rgba_sha(ffmpeg, tp, djxl, dwebp, work)
            assert dec_sha == ref_sha
            lossless_rows.append({
                "format": "png_lossless", "image": png.name, "source_png_bytes": png_bytes,
                "encoder": "tinypng", "bytes": tp.stat().st_size, "wall_s": round(r_tp["wall_s"], 4),
                "exact_rgba": True,
            })
            print(
                f"[img-lossless] {png.name}: png={png_bytes}->{tp.stat().st_size} | "
                f"webp cwebp9={cw9.stat().st_size} tiny={tw.stat().st_size} | "
                f"jxl cjxl7={cj7.stat().st_size} tiny={tj.stat().st_size}",
                flush=True,
            )

        # --- Part B: Lossy RD curves (PSNR & SSIM) on 4 representative Kodak images ---
        rd_pngs = pngs[:4]
        for png in rd_pngs:
            # WebP lossy: cwebp -q 40,60,75,88 vs tinywebp quality 45,65,78,90
            for q in (40, 60, 75, 88):
                out = work / f"{png.stem}.cw_q{q}.webp"
                res = run_timed([cwebp, "-quiet", "-q", str(q), str(png), "-o", str(out)])
                _, dec = decode_to_rgba_sha(ffmpeg, out, djxl, dwebp, work)
                psnr, ssim = compute_psnr_ssim(ffmpeg, png, dec)
                lossy_rows.append({"format": "webp", "image": png.name, "encoder": "cwebp", "param": f"q{q}",
                                   "bytes": out.stat().st_size, "psnr": round(psnr, 3), "ssim": round(ssim, 5),
                                   "wall_s": round(res["wall_s"], 4)})
            for q in (45, 65, 78, 90):
                out = work / f"{png.stem}.tw_q{q}.webp"
                res = run_timed([str(BENCH_CODEC), "encode", "webp", str(q), str(png), str(out)])
                _, dec = decode_to_rgba_sha(ffmpeg, out, djxl, dwebp, work)
                psnr, ssim = compute_psnr_ssim(ffmpeg, png, dec)
                lossy_rows.append({"format": "webp", "image": png.name, "encoder": "tinywebp", "param": f"q{q}",
                                   "bytes": out.stat().st_size, "psnr": round(psnr, 3), "ssim": round(ssim, 5),
                                   "wall_s": round(res["wall_s"], 4)})

            # JXL lossy: matched high-to-mid quality range so RD curves overlap cleanly
            for d in (0.25, 0.5, 1.0, 2.0):
                out = work / f"{png.stem}.cj_d{d}.jxl"
                res = run_timed([cjxl, str(png), str(out), "-d", str(d), "-e", "7", "--quiet"])
                _, dec = decode_to_rgba_sha(ffmpeg, out, djxl, dwebp, work)
                psnr, ssim = compute_psnr_ssim(ffmpeg, png, dec)
                lossy_rows.append({"format": "jxl", "image": png.name, "encoder": "cjxl_e7", "param": f"d{d}",
                                   "bytes": out.stat().st_size, "psnr": round(psnr, 3), "ssim": round(ssim, 5),
                                   "wall_s": round(res["wall_s"], 4)})
            for q in (1, 5, 12, 25):
                out = work / f"{png.stem}.tj_q{q}.jxl"
                res = run_timed([str(BENCH_CODEC), "encode", "jxl", str(q), str(png), str(out)])
                _, dec = decode_to_rgba_sha(ffmpeg, out, djxl, dwebp, work)
                psnr, ssim = compute_psnr_ssim(ffmpeg, png, dec)
                lossy_rows.append({"format": "jxl", "image": png.name, "encoder": "tinyjxl", "param": f"q{q}",
                                   "bytes": out.stat().st_size, "psnr": round(psnr, 3), "ssim": round(ssim, 5),
                                   "wall_s": round(res["wall_s"], 4)})

            # HEIC lossy: Apple sips (ImageIO) vs tinyheic
            for q in (45, 60, 75, 88):
                out = work / f"{png.stem}.sips_q{q}.heic"
                res = run_timed(["sips", "-s", "format", "heic", "-s", "formatOptions", str(q), str(png), "--out", str(out)])
                _, dec = decode_to_rgba_sha(ffmpeg, out, djxl, dwebp, work)
                psnr, ssim = compute_psnr_ssim(ffmpeg, png, dec)
                lossy_rows.append({"format": "heic", "image": png.name, "encoder": "apple_imageio", "param": f"q{q}",
                                   "bytes": out.stat().st_size, "psnr": round(psnr, 3), "ssim": round(ssim, 5),
                                   "wall_s": round(res["wall_s"], 4)})
            for q in (35, 50, 65, 80):
                out = work / f"{png.stem}.th_q{q}.heic"
                res = run_timed([str(BENCH_CODEC), "encode", "heic", str(q), str(png), str(out)])
                _, dec = decode_to_rgba_sha(ffmpeg, out, djxl, dwebp, work)
                psnr, ssim = compute_psnr_ssim(ffmpeg, png, dec)
                lossy_rows.append({"format": "heic", "image": png.name, "encoder": "tinyheic", "param": f"q{q}",
                                   "bytes": out.stat().st_size, "psnr": round(psnr, 3), "ssim": round(ssim, 5),
                                   "wall_s": round(res["wall_s"], 4)})
            print(f"[img-rd] finished {png.name}", flush=True)

        with (out_dir / "lossless.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lossless_rows[0].keys()))
            w.writeheader()
            w.writerows(lossless_rows)
        with (out_dir / "lossy_rd.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lossy_rows[0].keys()))
            w.writeheader()
            w.writerows(lossy_rows)

        # Compute PCHIP BD-Rate for lossy image pairs (PSNR & SSIM)
        by_ie = defaultdict(list)
        for r in lossy_rows:
            by_ie[(r["format"], r["image"], r["encoder"])].append(r)
        pairs = [("webp", "cwebp", "tinywebp"), ("jxl", "cjxl_e7", "tinyjxl"), ("heic", "apple_imageio", "tinyheic")]
        bd_rows = []
        print("\n=== Image Lossy PCHIP BD-Rate (bytes vs PSNR / SSIM, negative = smaller at equal quality) ===")
        for fmt, ref_e, tst_e in pairs:
            psnr_bds, ssim_bds = [], []
            for png in rd_pngs:
                ra = by_ie[(fmt, png.name, ref_e)]
                rb = by_ie[(fmt, png.name, tst_e)]
                bp = pchip_bd_rate([r["bytes"] for r in ra], [r["psnr"] for r in ra],
                                   [r["bytes"] for r in rb], [r["psnr"] for r in rb])
                bs = pchip_bd_rate([r["bytes"] for r in ra], [r["ssim"] for r in ra],
                                   [r["bytes"] for r in rb], [r["ssim"] for r in rb])
                bd_rows.append({
                    "format": fmt, "image": png.name, "reference": ref_e, "test": tst_e,
                    "bd_rate_psnr_pct": "" if bp is None else round(bp, 2),
                    "bd_rate_ssim_pct": "" if bs is None else round(bs, 2),
                })
                if bp is not None:
                    psnr_bds.append(bp)
                if bs is not None:
                    ssim_bds.append(bs)
            mp = statistics.mean(psnr_bds) if psnr_bds else float("nan")
            ms = statistics.mean(ssim_bds) if ssim_bds else float("nan")
            print(f"  {fmt:5s}: {tst_e:10s} vs {ref_e:13s} -> BD-Rate(PSNR)={mp:+6.2f}%  BD-Rate(SSIM)={ms:+6.2f}%")
        with (out_dir / "bd_rate.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(bd_rows[0].keys()))
            w.writeheader()
            w.writerows(bd_rows)
        print(f"Wrote {out_dir}/lossless.csv, lossy_rd.csv, bd_rate.csv")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subcommand 3: Fair HEVC Hold-Out BD-Rate Benchmark
# ---------------------------------------------------------------------------
def probe_video_stream_bytes(ffprobe: str, mp4: pathlib.Path) -> tuple[int, int]:
    out = sp.check_output([
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=size", "-of", "csv=p=0", str(mp4),
    ]).decode("utf-8")
    sizes = [int(line.strip()) for line in out.splitlines() if line.strip()]
    return sum(sizes), len(sizes)


def eval_video_quality(ffmpeg: str, ref_y4m: pathlib.Path, dist_mp4: pathlib.Path, work: pathlib.Path) -> dict:
    # 1. Strict decode check
    sp.run([ffmpeg, "-v", "error", "-xerror", "-i", str(dist_mp4), "-f", "null", "-"], check=True)
    # 2. VMAF + PSNR-Y with explicit matching BT.709 limited-range metadata and 1/1 frame-index PTS
    # so FFmpeg never inserts hidden swscale color conversions or misaligns differing MP4/Y4M timebases.
    norm = "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709,settb=1/1,setpts=N"
    vmaf_json = work / f"{dist_mp4.stem}.vmaf.json"
    cmd = [
        ffmpeg, "-v", "info",
        "-i", str(dist_mp4),
        "-i", str(ref_y4m),
        "-lavfi",
        f"[0:v]{norm}[dist];[1:v]{norm}[ref];"
        f"[dist][ref]libvmaf=log_fmt=json:log_path={vmaf_json}:n_threads=4",
        "-f", "null", "-",
    ]
    v_proc = sp.run(cmd, stdout=sp.PIPE, stderr=sp.PIPE, check=True)
    v_err = v_proc.stderr.decode("utf-8", "replace")
    assert "SwScaler" not in v_err and "auto_scale" not in v_err, f"unexpected swscale in VMAF eval for {dist_mp4.name}"
    data = json.loads(vmaf_json.read_text())
    vmaf_json.unlink(missing_ok=True)
    scores = [fr["metrics"]["vmaf"] for fr in data["frames"]]
    scores_sorted = sorted(scores)
    p05_idx = max(0, math.ceil(0.05 * len(scores_sorted)) - 1)
    vmaf_mean = data["pooled_metrics"]["vmaf"]["mean"]

    # PSNR-Y
    p_cmd = [
        ffmpeg, "-v", "info",
        "-i", str(dist_mp4),
        "-i", str(ref_y4m),
        "-lavfi", f"[0:v]{norm}[d];[1:v]{norm}[r];[d][r]psnr",
        "-f", "null", "-",
    ]
    p_proc = sp.run(p_cmd, stdout=sp.PIPE, stderr=sp.PIPE, check=True)
    p_err = p_proc.stderr.decode("utf-8", "replace")
    assert "SwScaler" not in p_err and "auto_scale" not in p_err, f"unexpected swscale in PSNR eval for {dist_mp4.name}"
    psnr_y = float("nan")
    for line in p_err.splitlines():
        if "Parsed_psnr" in line and "y:" in line:
            for tok in line.split():
                if tok.startswith("y:"):
                    psnr_y = float(tok.split(":")[1])
    return {
        "vmaf_mean": round(vmaf_mean, 4),
        "vmaf_p05": round(scores_sorted[p05_idx], 4),
        "vmaf_min": round(scores_sorted[0], 4),
        "psnr_y": round(psnr_y, 3),
        "strict_decode": True,
    }


def cmd_hevc(args: argparse.Namespace) -> None:
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vdir = pathlib.Path(args.video_dir)
    y4m_clips = sorted(vdir.glob("*_90f.y4m"))
    mp4_clips = sorted(vdir.glob("*.mp4"))
    sources = y4m_clips if y4m_clips else mp4_clips
    if not sources:
        raise RuntimeError(f"No Y4M or MP4 clips found in {vdir}")

    ffmpeg = which_tool("ffmpeg")
    ffprobe = which_tool("ffprobe")
    assert ffmpeg and ffprobe

    work = pathlib.Path(tempfile.mkdtemp(prefix="tinyto-hevc-fair-"))
    rows = []
    try:
        # Encoders tested on IDENTICAL Y4M inputs, same 6-thread budget where applicable:
        # 1. tinymedia-hevc Speed 3 (high), Speed 6 (default balanced), Speed 9 (fast) at 4 QPs
        # 2. libx265 preset fast & medium (pools=6) at 4 CRFs
        # 3. hevc_videotoolbox (hardware) at 4 -q:v quality points
        configs = [
            ("tinymedia_s6", "tinymedia", {"speed": 6}, [22, 26, 30, 34]),
            ("tinymedia_s9", "tinymedia", {"speed": 9}, [22, 26, 30, 34]),
            ("tinymedia_s3", "tinymedia", {"speed": 3}, [22, 26, 30, 34]),
            ("x265_fast", "x265", {"preset": "fast"}, [20, 24, 28, 32]),
            ("x265_medium", "x265", {"preset": "medium"}, [20, 24, 28, 32]),
            ("videotoolbox", "vt", {}, [42, 54, 66, 78]),
        ]
        if args.only:
            allow = set(args.only.split(","))
            configs = [c for c in configs if c[0] in allow]

        for src in sources:
            clip_name = src.stem.replace("_90f", "")
            created_y4m = False
            if src.suffix.lower() == ".y4m":
                clip = src
            else:
                clip = work / f"{clip_name}_{args.frames}f.y4m"
                sp.run([
                    ffmpeg, "-y", "-v", "error", "-nostdin", "-i", str(src),
                    "-frames:v", str(args.frames),
                    "-pix_fmt", "yuv420p",
                    "-f", "yuv4mpegpipe", str(clip),
                ], check=True)
                created_y4m = True
            clip_sha = sha256_file(clip)[:16]
            for cfg_name, kind, opts, points in configs:
                for pt in points:
                    out_mp4 = work / f"{clip_name}.{cfg_name}.p{pt}.mp4"
                    if kind == "tinymedia":
                        cmd = [
                            str(TINYMEDIA), str(clip), str(out_mp4),
                            "--speed", str(opts["speed"]),
                            "--qp", str(pt),
                            "--workers", "6",
                        ]
                        param_str = f"qp={pt}"
                    elif kind == "x265":
                        cmd = [
                            ffmpeg, "-y", "-v", "error", "-nostdin",
                            "-i", str(clip),
                            "-c:v", "libx265",
                            "-preset", opts["preset"],
                            "-crf", str(pt),
                            "-x265-params", "pools=6:log-level=error",
                            "-pix_fmt", "yuv420p",
                            "-tag:v", "hvc1",
                            str(out_mp4),
                        ]
                        param_str = f"crf={pt}"
                    else:  # vt
                        cmd = [
                            ffmpeg, "-y", "-v", "error", "-nostdin",
                            "-i", str(clip),
                            "-c:v", "hevc_videotoolbox",
                            "-q:v", str(pt),
                            "-pix_fmt", "yuv420p",
                            "-tag:v", "hvc1",
                            str(out_mp4),
                        ]
                        param_str = f"qv={pt}"

                    t_res = run_timed_rss(cmd)
                    vid_bytes, frames = probe_video_stream_bytes(ffprobe, out_mp4)
                    mp4_bytes = out_mp4.stat().st_size
                    q_res = eval_video_quality(ffmpeg, clip, out_mp4, work)
                    out_sha = sha256_file(out_mp4)[:16]
                    out_mp4.unlink(missing_ok=True)
                    row = {
                        "clip": clip_name,
                        "clip_sha256": clip_sha,
                        "frames": frames,
                        "encoder": cfg_name,
                        "param": param_str,
                        "video_bytes": vid_bytes,
                        "mp4_bytes": mp4_bytes,
                        "vmaf_mean": q_res["vmaf_mean"],
                        "vmaf_p05": q_res["vmaf_p05"],
                        "vmaf_min": q_res["vmaf_min"],
                        "psnr_y": q_res["psnr_y"],
                        "wall_s": round(t_res["wall_s"], 3),
                        "cpu_s": round(t_res["cpu_s"], 3),
                        "rss_mib": round(t_res["rss_mib"], 1),
                        "load_before": round(t_res["load_before"], 2),
                        "load_after": round(t_res["load_after"], 2),
                        "strict_decode": q_res["strict_decode"],
                        "mp4_sha256": out_sha,
                    }
                    rows.append(row)
                    print(
                        f"[hevc] {clip_name:14s} {cfg_name:13s} {param_str:6s}: "
                        f"vid={vid_bytes:>9d}B vmaf={row['vmaf_mean']:6.2f} (p05={row['vmaf_p05']:6.2f}) "
                        f"psnr={row['psnr_y']:5.2f} wall={row['wall_s']:6.2f}s cpu={row['cpu_s']:6.2f}s "
                        f"rss={row['rss_mib']:5.1f}MiB load={row['load_before']:.1f}",
                        flush=True,
                    )
            if created_y4m:
                clip.unlink(missing_ok=True)

        csv_path = out_dir / "runs.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        # Compute PCHIP BD-Rate summary per clip & aggregate
        by_clip_enc = defaultdict(list)
        for r in rows:
            by_clip_enc[(r["clip"], r["encoder"])].append(r)

        print("\n=== PCHIP BD-Rate Summary (video_bytes vs VMAF, negative = smaller at equal VMAF) ===")
        clip_names = sorted({r["clip"] for r in rows})
        enc_names = sorted({r["encoder"] for r in rows})
        bd_rows = []
        for ref_enc in ("x265_medium", "x265_fast", "videotoolbox"):
            if ref_enc not in enc_names:
                continue
            for tst_enc in enc_names:
                if tst_enc == ref_enc:
                    continue
                vals = []
                for cn in clip_names:
                    ra = by_clip_enc[(cn, ref_enc)]
                    rb = by_clip_enc[(cn, tst_enc)]
                    bd = pchip_bd_rate(
                        [r["video_bytes"] for r in ra], [r["vmaf_mean"] for r in ra],
                        [r["video_bytes"] for r in rb], [r["vmaf_mean"] for r in rb],
                    )
                    bd_psnr = pchip_bd_rate(
                        [r["video_bytes"] for r in ra], [r["psnr_y"] for r in ra],
                        [r["video_bytes"] for r in rb], [r["psnr_y"] for r in rb],
                    )
                    bd_rows.append({
                        "clip": cn, "reference": ref_enc, "test": tst_enc,
                        "bd_rate_vmaf_pct": "" if bd is None else round(bd, 2),
                        "bd_rate_psnr_pct": "" if bd_psnr is None else round(bd_psnr, 2),
                    })
                    if bd is not None:
                        vals.append(bd)
                mean_bd = statistics.mean(vals) if vals else float("nan")
                print(f"  {tst_enc:13s} vs {ref_enc:12s}: mean BD-Rate(VMAF) = {mean_bd:+6.2f}% (clips={len(vals)}/{len(clip_names)})")

        bd_path = out_dir / "bd_rate.csv"
        if bd_rows:
            with bd_path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(bd_rows[0].keys()))
                w.writeheader()
                w.writerows(bd_rows)
        print(f"Wrote {csv_path} and {bd_path}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("streams")
    p_s.add_argument("--out-dir", default=str(REPO / "docs" / "benchmarks" / "lossless-streams"))
    p_s.add_argument("--trials", type=int, default=3)

    p_i = sub.add_parser("images")
    p_i.add_argument("--kodak-dir", default="/tmp/tinyto-fair-bench/kodak")
    p_i.add_argument("--out-dir", default=str(REPO / "docs" / "benchmarks" / "images-kodak"))

    p_h = sub.add_parser("hevc")
    p_h.add_argument("--video-dir", default="/tmp/tinyto-fair-bench/video")
    p_h.add_argument("--out-dir", default=str(REPO / "docs" / "benchmarks" / "hevc-holdout-bdrate"))
    p_h.add_argument("--frames", type=int, default=60)
    p_h.add_argument("--only", default="", help="Comma-separated subset of encoder configs")

    args = ap.parse_args()
    if args.cmd == "streams":
        cmd_streams(args)
    elif args.cmd == "images":
        cmd_images(args)
    elif args.cmd == "hevc":
        cmd_hevc(args)


if __name__ == "__main__":
    main()
