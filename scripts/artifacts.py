"""Write or verify the SHA-256 manifest for scientific artifacts (stdlib only)."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
MANIFEST = RESULTS / 'ARTIFACT_SHA256.json'


def collect_hashes(results=RESULTS, manifest=MANIFEST):
    """Hash each artifact except the manifest itself and Python bytecode caches."""
    hashes = {}
    for path in sorted(results.rglob('*')):
        if not path.is_file() or path == manifest or '__pycache__' in path.parts:
            continue
        hashes[str(path.relative_to(results))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def verify_hashes(actual, expected):
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    changed = sorted(key for key in actual.keys() & expected.keys() if actual[key] != expected[key])
    if missing or extra or changed:
        raise ValueError(f'Artifact mismatch: missing={missing}, extra={extra}, changed={changed}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['write', 'verify'])
    args = parser.parse_args()
    actual = collect_hashes()
    if args.action == 'write':
        MANIFEST.write_text(json.dumps(actual, indent=2) + '\n', encoding='utf-8')
        print(f'Wrote {len(actual)} hashes')
    else:
        expected = json.loads(MANIFEST.read_text(encoding='utf-8'))
        try:
            verify_hashes(actual, expected)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        print(f'Verified {len(actual)} artifact files')


if __name__ == '__main__':
    main()
