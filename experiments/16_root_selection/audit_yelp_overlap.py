"""Compare binary DynaSent test sentences with the project's pinned Yelp test."""

import argparse
from collections import defaultdict
from hashlib import sha256
import html
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pyarrow.parquet as pq

YELP_SHA = '43f89639c05b9a91634c8c972979e074942f59df15f6369ccb81a7f402af1a25'


def normalized_words(text):
    text = re.sub(r'<br\s*/?>', ' ', html.unescape(text), flags=re.I)
    return tuple(re.findall(r'[a-z0-9]+', text.lower()))


def checked_sha(path, expected):
    hash_value = sha256(path.read_bytes()).hexdigest()
    if hash_value != expected:
        raise ValueError(f'Checksum mismatch: {path}')
    return hash_value


def load_rows(args):
    source = json.loads(Path(__file__).with_name('dynasent_source.json').read_text(encoding='utf-8'))
    archive_sha = checked_sha(args.dynasent, source['archive_sha256'])
    rows = {}
    with ZipFile(args.dynasent) as archive:
        for member, expected_sha in source['member_sha256'].items():
            round_name = 'round1' if 'round01' in member else 'round2'
            payload = archive.read(member)
            if sha256(payload).hexdigest() != expected_sha:
                raise ValueError(f'Checksum mismatch: {member}')
            for i, line in enumerate(payload.splitlines()):
                row = json.loads(line)
                if row['gold_label'] in {'negative', 'positive'}:
                    rows[(round_name, i)] = normalized_words(row['sentence'])
    return archive_sha, rows


def audit(yelp, rows):
    sentence_matches = defaultdict(set)
    window_matches = defaultdict(set)
    initial_windows = defaultdict(set)
    for key, words in rows.items():
        sentence_matches[words].add(key)
        if len(words) >= 8:
            initial_windows[words[:8]].add(key)
        for start in range(len(words) - 7):
            window_matches[words[start:start + 8]].add(key)

    paired = {kind: defaultdict(set) for kind in ('exact', 'shared_8gram', 'full_span_at_least_8_words')}
    i = 0
    for batch in yelp.iter_batches(batch_size=1024, columns=['text'], use_threads=False):
        for review in batch.column(0).to_pylist():
            words = normalized_words(review)
            for key in sentence_matches.get(words, ()):
                paired['exact'][key].add(i)
            matched = set()
            for start in range(len(words) - 7):
                window = words[start:start + 8]
                matched.update(window_matches.get(window, ()))
                for key in initial_windows.get(window, ()):
                    sentence = rows[key]
                    if words[start:start + len(sentence)] == sentence:
                        paired['full_span_at_least_8_words'][key].add(i)
            for key in matched:
                paired['shared_8gram'][key].add(i)
            i += 1
    if i != 38000:
        raise ValueError('Unexpected Yelp test size.')
    return paired


def summarize(round_name, paired, subset=None):
    summary = {}
    for kind, matches in paired.items():
        selected = [neighbors if subset is None else neighbors & subset
                    for (name, _), neighbors in matches.items() if name == round_name]
        summary[kind] = {
            'dynasent_rows': sum(bool(neighbors) for neighbors in selected),
            'yelp_rows': len(set().union(*selected)),
            'pairs': sum(map(len, selected)),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dynasent', type=Path, required=True)
    parser.add_argument('--yelp', type=Path, required=True)
    parser.add_argument('--subset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    archive_sha, rows = load_rows(args)
    yelp_sha = checked_sha(args.yelp, YELP_SHA)
    subset_info = json.loads(args.subset.read_text(encoding='utf-8'))
    indices = subset_info['indices']
    subset_sha = sha256(json.dumps(indices, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    subset = set(indices)
    if subset_sha != subset_info['sha256'] or len(subset) != 2000 or not all(0 <= i < 38000 for i in subset):
        raise ValueError('Pinned Yelp subset differs from its manifest.')
    yelp = pq.ParquetFile(args.yelp)
    pairs = audit(yelp, rows)
    report = {
        'dynasent_archive_sha256': archive_sha, 'yelp_test_sha256': yelp_sha, 'yelp_subset_sha256': subset_sha,
        'exact': 'Full normalized DynaSent text equals a full normalized Yelp review.',
        'shared_8gram': 'At least one identical contiguous run of eight normalized words.',
        'full_span_at_least_8_words': 'All normalized words of the DynaSent sentence appear verbatim and contiguously in a Yelp review; sentences shorter than eight words are excluded from this diagnostic.',
        'caveat': 'Matching text does not establish a shared source review identity; the Yelp polarity file has no review identifiers.',
        'rounds': {
            name: {
                'n_dynasent': sum(key[0] == name for key in rows),
                'all_yelp_38000': summarize(name, pairs),
                'fixed_yelp_2000': summarize(name, pairs, subset),
            }
            for name in ('round1', 'round2')
        },
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')


if __name__ == '__main__':
    main()
