"""Summarize lexical differences between the selected child phrases."""
import csv
import json
import re
from pathlib import Path

import numpy as np
import prepare


def has_negation(text):
    return bool(re.search(r"\b(?:not|no|never|neither|nor|cannot)\b|n['’]t", text.lower()))


def has_contrast(text):
    return bool(re.search(r'\b(?:but|although|though|however|yet|despite)\b', text.lower()))


def main():
    with (prepare.ROOT / 'pairs.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    result = {}
    for role in ('root', 'opposite', 'same'):
        texts = [row[f'{role}_text'] for row in rows]
        result[role] = {'n': len(rows), 'mean_words': float(np.mean([int(row[f'{role}_words']) for row in rows])),
                        'mean_tokens': float(np.mean([int(row[f'{role}_tokens']) for row in rows])),
                        'negation_marker_count': sum(has_negation(text) for text in texts),
                        'contrast_marker_count': sum(has_contrast(text) for text in texts)}
    out = {'groups': result, 'caveat': 'Marker counts are literal lexical heuristics, not semantic annotations.'}
    (prepare.ROOT / 'pair_characteristics.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
