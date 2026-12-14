#!/usr/bin/env python3
"""Optional curated radoxv/kernels mutation probe (manual review only, not a release gate)."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = {
    'dot_f64_unfused_in_strict': (
        'kernels.v',
        'acc = math.fma(a[i], b[i], acc)',
        'acc += a[i] * b[i]',
    ),
    'bits_crc32c_skip_finalize': (
        'bits/bits.v',
        'return crc ^ crc32c_init_value',
        'return crc',
    ),
    'decimal_half_even_uses_half_up': (
        'decimal/decimal.v',
        '.half_even { gt_half || (is_half && (q & 1) == 1) }',
        '.half_even { gt_half || is_half }',
    ),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', help='execute baseline and mutants with installed V')
    a = p.parse_args()
    if not a.run:
        print(json.dumps(MUTANTS, indent=2))
        return
    if not shutil.which('v'):
        raise SystemExit('V is required')
    for rel, old, _ in MUTANTS.values():
        code = (ROOT / rel).read_text(encoding='utf-8')
        if code.count(old) != 1:
            raise SystemExit(f'Mutant anchor not unique in {rel}: review curated mutations')
    vmodules = f'{ROOT.parent}{os.pathsep}{Path.home() / ".vmodules"}'
    env = dict(os.environ, V_C_ERROR_BUG_REPORT_DISABLED='1', VMODULES=vmodules)
    baseline = subprocess.run(['python3', 'tools/test.py'], cwd=ROOT, env=env)
    if baseline.returncode:
        raise SystemExit('Baseline failed; no mutation result')
    (ROOT / '.drift-work').mkdir(exist_ok=True)
    result_dir = Path(tempfile.mkdtemp(prefix='mutation.', dir=ROOT / '.drift-work'))
    results = []
    copy_items = [
        'v.mod',
        'kernels.v',
        'kernels_f64_simd.h',
        'kernels_test.v',
        'kernels_laws_test.v',
        'kernels_simd_test.v',
        'cpu',
        'bits',
        'bytes',
        'edit',
        'arith',
        'random',
        'units',
        'decimal',
        'numeric',
        'stats',
        'examples',
        'tools',
    ]
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'kernels'
        target.mkdir()
        for item in copy_items:
            src = ROOT / item
            if src.is_dir():
                shutil.copytree(src, target / item)
            elif src.is_file():
                shutil.copyfile(src, target / item)
        for name, (rel, old, new) in MUTANTS.items():
            path = target / rel
            orig = path.read_text(encoding='utf-8')
            path.write_text(orig.replace(old, new, 1), encoding='utf-8')
            try:
                proc = subprocess.run(
                    ['python3', 'tools/test.py'],
                    cwd=target,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=240,
                )
                (result_dir / (name + '.log')).write_bytes(proc.stdout)
                status = 'survived' if proc.returncode == 0 else 'nonzero_unclassified'
                results.append({'mutant': name, 'status': status, 'exit_code': proc.returncode})
            except subprocess.TimeoutExpired:
                results.append({'mutant': name, 'status': 'timeout_unclassified'})
            finally:
                path.write_text(orig, encoding='utf-8')
    (result_dir / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(result_dir)
    print('Review nonzero outcomes manually; do not infer a mutation score.')
    if any(x['status'] == 'survived' for x in results):
        raise SystemExit(1)
    raise SystemExit('Manual classification required; no release verdict')


if __name__ == '__main__':
    main()
