#!/usr/bin/env python3
"""1-GPU Gemma-4-26B-A4B LoRA SFT benchmark (base vs head, 12-point sweep via Halo's recording.py + judging.py)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT)); sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'benchmarks' / 'reference'))

import judging  # noqa: E402
from rows import Point  # noqa: E402

CONFIG_TEMPLATE = REPO_ROOT / 'competition' / 'configs' / 'gemma4-26b-a4b-sft-lora-1gpu.yaml'
DEFAULT_SEQS = (1024, 2048, 4096, 8192, 16384, 32768)
MAX_BATCH_TOKENS = 65536
DEFAULT_STEPS = 25
CHECKS = ('batch_digests', 'step1_loss', 'loss_band', 'loss_mean')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ensure_data(root: Path) -> Path:
    data_dir = root / 'data' / 'gemma4-26b-a4b-sft-ep2'
    if not (data_dir / 's1024' / 'halo').exists():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / 'scripts/benchmarks/reference/compare.py'),
             'data', 'gemma4-26b-a4b-sft-ep2', '--root', str(root)],
            check=True, cwd=str(REPO_ROOT),
        )
    return data_dir


def render_config(template: Path, out_cfg: Path, data_path: Path, seq: int, batch: int, steps: int, out_dir: Path) -> None:
    text = template.read_text()
    for k, v in (
        ('${REF_DATA}', str(data_path)),
        ('${REF_SEQ}', str(seq)),
        ('${REF_BATCH}', str(batch)),
        ('${REF_STEPS}', str(steps)),
        ('${REF_OUTPUT_DIR}', str(out_dir)),
    ):
        text = text.replace(k.replace('\\', ''), v)
    out_cfg.write_text(text)


def run_one_launch(tree: Path, cfg_template: Path, data_path: Path, seq: int, batch: int, steps: int, run_dir: Path) -> dict | None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / 'config.yaml'
    ref_out = run_dir / 'recording.json'
    log_path = run_dir / 'launch.log'
    render_config(cfg_template, cfg_path, data_path, seq, batch, steps, run_dir / 'output')

    env = os.environ.copy()
    env['REF_OUT'] = str(ref_out)
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    env['HF_DATASETS_CACHE'] = str(run_dir / 'datasets-cache')
    env['PYTHONPATH'] = str(tree)

    cmd = [
        sys.executable,
        str(REPO_ROOT / 'scripts/benchmarks/reference/recording.py'),
        str(tree / 'scripts/training/sft.py'),
        str(cfg_path),
    ]
    t0 = time.monotonic()
    with log_path.open('w') as logf:
        proc = subprocess.run(cmd, cwd=str(tree), env=env, stdout=logf, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or not ref_out.exists():
        tail = log_path.read_text()[-1500:] if log_path.exists() else ''
        is_oom = 'OutOfMemoryError' in tail or 'CUDA out of memory' in tail
        print(f'  [launch] FAILED (rc={proc.returncode}, oom={is_oom}, {elapsed:.1f}s) {run_dir.name}', flush=True)
        return None
    rec = json.loads(ref_out.read_text())
    rec['wall_seconds'] = round(elapsed, 2)
    return rec


def find_max_batch(tree: Path, cfg_template: Path, data_path: Path, seq: int, probe_dir: Path) -> int:
    hi = max(1, MAX_BATCH_TOKENS // seq)
    if hi <= 1:
        return 1
    # Check batch=1 first
    r1 = run_one_launch(tree, cfg_template, data_path, seq, 1, 7, probe_dir / f's{seq}_b1')
    if r1 is None:
        return 0
    best = 1
    lo, high = 2, hi
    while lo <= high:
        mid = (lo + high) // 2
        rm = run_one_launch(tree, cfg_template, data_path, seq, mid, 7, probe_dir / f's{seq}_b{mid}')
        if rm is not None:
            best = mid
            lo = mid + 1
        else:
            high = mid - 1
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['measure', 'run'])
    ap.add_argument('--base', default='71fadc48')
    ap.add_argument('--root', default=os.environ.get('REF_ROOT', '/mnt/halo/ref_gemma'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--points', default='')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = ensure_data(root)

    if args.mode == 'measure':
        pts = args.points.split(',') if args.points else ['1024x1']
        results = []
        for p in pts:
            seq, batch = map(int, p.split('x'))
            rec = run_one_launch(
                REPO_ROOT, CONFIG_TEMPLATE, data_dir / f's{seq}/halo',
                seq, batch, args.steps, out_dir / f'measure_{seq}x{batch}',
            )
            if rec is None:
                print(f'{seq}x{batch}: OOM/FAILED')
                results.append({'point': p, 'fits': False})
            else:
                tps = rec.get('tokens_per_second_per_gpu') or rec.get('measured_tokens_per_second_per_gpu')
                mem = rec.get('peak_mem_allocated_gib')
                resv = rec.get('peak_mem_reserved_gib')
                loss1 = rec['losses'][0] if rec.get('losses') else None
                print(f'{seq}x{batch}: {tps:.2f} tok/s | alloc {mem:.2f} GiB | resv {resv:.2f} GiB | step1_loss {loss1:.6f} | {rec["wall_seconds"]}s', flush=True)
                results.append({'point': p, 'fits': True, 'rate': tps, 'peak_mem_allocated_gib': mem, 'peak_mem_reserved_gib': resv, 'step1_loss': loss1, 'recording': rec})
        (out_dir / 'measure.json').write_text(json.dumps(results, indent=2))
        return

    # mode == 'run': base vs head interleaved
    base_tree = Path(tempfile.mkdtemp(prefix='gemma_base_', dir='/opt/dlami/nvme/tmp'))
    try:
        subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(REPO_ROOT), 'worktree', 'add', '--detach', str(base_tree), args.base], check=True)
        base_sha = subprocess.check_output(['git', '-c', 'safe.directory=*', '-C', str(base_tree), 'rev-parse', 'HEAD'], text=True).strip()
        head_sha = subprocess.check_output(['git', '-c', 'safe.directory=*', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'], text=True).strip()

        point_specs: list[tuple[int, int, str]] = []
        if args.points:
            for p in args.points.split(','):
                s, b = map(int, p.split('x'))
                point_specs.append((s, b, f'{s}x{b}'))
        else:
            probe_dir = out_dir / 'probes'
            for s in DEFAULT_SEQS:
                point_specs.append((s, 1, f'{s}x1'))
                mb = find_max_batch(base_tree, CONFIG_TEMPLATE, data_dir / f's{s}/halo', s, probe_dir)
                if mb > 1:
                    point_specs.append((s, mb, f'{s}x{mb}'))
                elif mb == 0:
                    # Also check if head fits batch=1!
                    pass

        all_points = []
        for seq, batch, label in point_specs:
            data_path = data_dir / f's{seq}/halo'
            pt = Point(seq=seq, batch=batch)
            base_runs, head_runs = [], []
            print(f'=== Point {label} ({args.repeats} interleaved repeats) ===', flush=True)
            for r in range(args.repeats):
                order = (('base', base_tree, base_runs), ('head', REPO_ROOT, head_runs)) if r % 2 == 0 else (('head', REPO_ROOT, head_runs), ('base', base_tree, base_runs))
                for side, tree, bucket in order:
                    rec = run_one_launch(tree, CONFIG_TEMPLATE, data_path, seq, batch, args.steps, out_dir / f'{label}_{side}_r{r}')
                    bucket.append(rec)
                    if rec is not None:
                        tps = rec.get('tokens_per_second_per_gpu') or rec.get('measured_tokens_per_second_per_gpu')
                        print(f'  {label} {side} r{r}: {tps:.2f} tok/s | {rec["peak_mem_allocated_gib"]:.2f} GiB | loss1={rec["losses"][0]:.6f}', flush=True)
            if args.repeats >= 2:
                v = judging.judge_point(pt, base_runs, head_runs, CHECKS, unit='tokens')
            else:
                br = base_runs[0]['tokens_per_second_per_gpu'] if base_runs[0] else None
                hr = head_runs[0]['tokens_per_second_per_gpu'] if head_runs[0] else None
                v = {'key': label, 'base_rate': br, 'head_rate': hr, 'gain': (hr / br if br and hr else None), 'pass': bool(hr)}
            all_points.append(v)
            print(f'  -> {label}: base={v.get("base_rate")} head={v.get("head_rate")} gain={v.get("gain")} pass={v.get("pass")}', flush=True)
            _ckpt = {
                'row': 'gemma4-26b-a4b-sft-lora-1gpu',
                'base_commit': base_sha,
                'head_commit': head_sha,
                'unit': 'tokens',
                'repeats': args.repeats,
                'steps': args.steps,
                'points': all_points,
            }
            _m = [p for p in all_points if p.get('base_rate') and p.get('head_rate')]
            if _m:
                _g = [p['head_rate'] / p['base_rate'] for p in _m]
                _ckpt['geomean_gain'] = math.exp(sum(math.log(x) for x in _g) / len(_g))
            (out_dir / 'result.json').write_text(json.dumps(_ckpt, indent=2))

        summary = {
            'row': 'gemma4-26b-a4b-sft-lora-1gpu',
            'base_commit': base_sha,
            'head_commit': head_sha,
            'unit': 'tokens',
            'repeats': args.repeats,
            'steps': args.steps,
            'points': all_points,
        }
        measured = [p for p in all_points if p.get('base_rate') and p.get('head_rate')]
        if measured:
            gains = [p['head_rate'] / p['base_rate'] for p in measured]
            geomean = math.exp(sum(math.log(g) for g in gains) / len(gains))
            summary['geomean_gain'] = geomean
            print(f'=== GEOMEAN GAIN ({len(measured)} pts): {geomean:.4f}x ===', flush=True)
        (out_dir / 'result.json').write_text(json.dumps(summary, indent=2))
    finally:
        subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(REPO_ROOT), 'worktree', 'remove', '--force', str(base_tree)], check=False)
        shutil.rmtree(base_tree, ignore_errors=True)


if __name__ == '__main__':
    main()
