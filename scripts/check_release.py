"""Validate a source-only release against its delivery manifest (stdlib only)."""
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'.git', '__pycache__', '.pytest_cache'}
WEIGHT_SUFFIXES = {'.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.npz', '.npy', '.zip', '.gz', '.tar'}
SECRET = re.compile(rb'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}')


def main():
    manifest = ROOT / 'MANIFEST.sha256'
    errors = []
    expected = {}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        expected[name] = digest
    actual = {}
    for p in ROOT.rglob('*'):
        relative = p.relative_to(ROOT)
        if not p.is_file() or any(part in EXCLUDED for part in relative.parts) or p == manifest:
            continue
        name = relative.as_posix()
        data = p.read_bytes()
        actual[name] = hashlib.sha256(data).hexdigest()
        if p.suffix.lower() in WEIGHT_SUFFIXES or len(data) > 10_000_000:
            errors.append('Unexpected binary, weight or archive: ' + name)
        if SECRET.search(data):
            errors.append('Potential credential marker: ' + name)
    for name in sorted(set(expected) | set(actual)):
        if expected.get(name) != actual.get(name):
            errors.append('Missing, added or changed file: ' + name)
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'Validated {len(actual)} source/documentation files; no bundled weights, archives or credential markers.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
