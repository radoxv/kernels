#!/usr/bin/env python3
"""Local V import DAG and strict allow-list audit for radoxv/kernels."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'vendor', 'drift_tests', 'dist', 'build', 'profiles', 'governance', 'verifier', 'bridges', 'tools', '__pycache__'}
IMPORT = re.compile(r'^\s*import\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?:\s|$|\{)', re.M)
MODULE = re.compile(r'^\s*module\s+([A-Za-z_]\w*)', re.M)
VMOD_NAME = re.compile(r"^\s*name:\s*'([^']+)'", re.M)
VMOD_DEPS_BLOCK = re.compile(r'^\s*dependencies:\s*\[([^\]]*)\]', re.M | re.S)
SINGLE_QUOTED = re.compile(r"'([^']*)'")

ALLOWED_VMOD_DEPENDENCIES = {
    'https://github.com/radoxv/base',
    'https://github.com/radoxv/memory',
}

# Strict per-module allowed runtime imports (Level-3 DAG):
# - Allowed external runtime dependencies: ONLY `base` (`base.errors`) and `memory`
# - Zero imports of `collections`, `data`, `flow`, `storage`, `ai`, `check`, `drift_v`
# - Strictly acyclic 5-layer internal DAG + audited vlib only
ALLOWED_RUNTIME_IMPORTS = {
    'kernels.cpu': {'base.errors', 'runtime'},
    'kernels.random': {'base.errors', 'math', 'math.bits'},
    'kernels.units': {'base.errors', 'math', 'time'},
    'kernels.decimal': {'base.errors', 'math.bits'},
    'kernels.edit': {'kernels.cpu', 'base.errors', 'math.bits'},
    'kernels.bits': {'kernels.cpu', 'memory', 'base.errors', 'math.bits'},
    'kernels.bytes': {'kernels.cpu', 'memory', 'base.errors'},
    'kernels': {'kernels.cpu', 'kernels.bits', 'kernels.bytes', 'memory', 'base.errors', 'math'},
    'kernels.numeric': {'kernels', 'base.errors', 'math'},
    'kernels.arith': {'kernels.cpu', 'kernels', 'kernels.numeric', 'memory', 'base.errors', 'math', 'math.bits'},
    'kernels.stats': {'kernels', 'kernels.numeric', 'kernels.random', 'base.errors', 'math'},
}

ALLOWED_ENTRYPOINT_IMPORTS = {
    'kernels',
    'kernels.cpu',
    'kernels.bits',
    'kernels.bytes',
    'kernels.edit',
    'kernels.arith',
    'kernels.random',
    'kernels.units',
    'kernels.decimal',
    'kernels.numeric',
    'kernels.stats',
    'base.errors',
    'memory',
    'math',
    'time',
}

FORBIDDEN_PREFIXES = ('drift_v', 'collections', 'data', 'flow', 'storage', 'ai', 'check')


def root_module_name(root: Path) -> str:
    vmod = root / 'v.mod'
    if vmod.is_file():
        m = VMOD_NAME.search(vmod.read_text(encoding='utf-8'))
        if m:
            return m[1]
    return root.name


def module_key_for_path(root: Path, root_mod: str, path: Path) -> str:
    rel_parts = path.parent.relative_to(root).parts
    if not rel_parts:
        return root_mod
    if rel_parts[0] == root_mod:
        return '.'.join(rel_parts)
    return '.'.join((root_mod, *rel_parts))


def scan(root: Path):
    root_mod = root_module_name(root)
    paths = [
        p for p in root.rglob('*.v')
        if not any(x.startswith('.') or x in EXCLUDED for x in p.relative_to(root).parts)
    ]
    modules = {}
    file_mod = {}
    for p in paths:
        m = MODULE.search(p.read_text(encoding='utf-8'))
        if m and m[1] != 'main' and not p.name.endswith('_test.v'):
            key = module_key_for_path(root, root_mod, p)
            modules.setdefault(key, set()).add(m[1])
            file_mod[p] = key

    edges, entrypoints, external, violations = set(), set(), set(), []
    vmod_path = root / 'v.mod'
    if not vmod_path.is_file():
        violations.append('v.mod: missing module manifest')
    else:
        vmod_txt = vmod_path.read_text(encoding='utf-8')
        dm = VMOD_DEPS_BLOCK.search(vmod_txt)
        if not dm:
            violations.append('v.mod: missing dependencies list')
        else:
            declared = set(SINGLE_QUOTED.findall(dm[1]))
            unexpected = sorted(declared - ALLOWED_VMOD_DEPENDENCIES)
            for dep in unexpected:
                violations.append(f'v.mod: disallowed external dependency {dep}')

    for p in paths:
        rel = str(p.relative_to(root))
        imports_in_file = IMPORT.findall(p.read_text(encoding='utf-8'))
        for dst in imports_in_file:
            if dst == 'bytes' or dst.startswith('bytes.'):
                violations.append(f'{rel}: bare import "{dst}" is shadowed inside repo by ./bytes/; use kernels.bytes')
        if p.name.endswith('_test.v'):
            continue
        src = file_mod.get(p, '')
        for dst in imports_in_file:
            if any(dst == pref or dst.startswith(pref + '.') for pref in FORBIDDEN_PREFIXES):
                violations.append(f'{rel} imports forbidden dependency {dst} in production')
            if src in modules:
                allowed = ALLOWED_RUNTIME_IMPORTS.get(src)
                if allowed is None:
                    violations.append(f'{rel}: undeclared production module {src}')
                elif dst not in allowed:
                    violations.append(f'{rel}: disallowed runtime import {dst} from {src}')
                if dst in modules:
                    edges.add((src, dst))
                else:
                    external.add((rel, dst))
            elif dst in modules:
                entrypoints.add((rel, dst))
            else:
                if dst not in ALLOWED_ENTRYPOINT_IMPORTS:
                    violations.append(f'{rel}: disallowed entrypoint import {dst}')
                external.add((rel, dst))

    adj = {n: [] for n in modules}
    for a, b in edges:
        adj[a].append(b)
    visiting, done = set(), set()

    def visit(n):
        if n in visiting:
            violations.append(f'local import cycle through {n}')
            return
        if n in done:
            return
        visiting.add(n)
        for x in adj[n]:
            visit(x)
        visiting.remove(n)
        done.add(n)

    for n in sorted(adj):
        visit(n)

    return {
        'scope': 'direct local source imports with strict 5-layer Level-3 DAG (base + memory only) and vlib allow-list enforcement',
        'modules': sorted(modules),
        'runtime_import_candidates': sorted(edges),
        'entrypoint_import_candidates': sorted(entrypoints),
        'allowed_external_and_vlib_imports': sorted(external),
        'violations': sorted(violations),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    a = p.parse_args()
    report = scan(a.root.resolve())
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if report['violations'] else 0)


if __name__ == '__main__':
    main()
