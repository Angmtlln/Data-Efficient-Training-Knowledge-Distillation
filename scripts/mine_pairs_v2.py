"""Find review candidates in the SST-2 pool; no candidates are accepted automatically."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "02_hypotheses" / "code"))
from pairs import disjoint_pairs, mine_pairs

OPERATORS = set(
    "not never hardly without lacks lacking devoid fails failed cannot n't unable no barely neither nothing less".split()
)
POSITIVE_WORDS = set(
    "good great excellent wonderful engaging entertaining funny moving effective compelling enjoyable "
    "smart beautiful best better interesting memorable original".split()
)
NEGATIVE_WORDS = set(
    "bad terrible awful boring dull unfunny tedious pointless ineffective unconvincing forgettable "
    "stupid ugly worst worse uninteresting unoriginal predictable".split()
)
REVIEW_SEED = 17


def category(edge):
    removed = set(edge["removed"].split())
    added = set(edge["added"].split())
    if (not removed or not added) and (removed or added) & OPERATORS:
        return "operator_insertion_deletion"
    reverses_polarity = (removed & POSITIVE_WORDS and added & NEGATIVE_WORDS) or (
        removed & NEGATIVE_WORDS and added & POSITIVE_WORDS
    )
    if reverses_polarity:
        return "polarity_word_substitution"
    if (removed | added) & OPERATORS:
        return "operator_phrase_rewrite"
    return "other_opposite_label_edit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-span", type=int, default=2)
    args = parser.parse_args()
    pool = load_from_disk(str(args.dataset))["pool"]
    texts, labels = list(pool["sentence"]), list(pool["label"])
    edges, stats = mine_pairs(texts, labels, max_span=args.max_span, min_context=4)
    for edge in edges:
        edge["category"] = category(edge)
        edge["review_status"] = "unreviewed"
        edge["accepted"] = False
        edge["orig_idx_a"] = int(pool[edge["a"]]["orig_idx"])
        edge["orig_idx_b"] = int(pool[edge["b"]]["orig_idx"])

    args.output.mkdir(parents=True, exist_ok=True)
    candidates = pd.DataFrame(edges)
    candidates.to_csv(args.output / "candidates.csv", index=False)
    groups = list(candidates.groupby("category"))
    stats.update(
        disjoint_all=len(disjoint_pairs(edges, REVIEW_SEED)),
        by_category={
            name: {
                "candidates": len(group),
                "disjoint": len(disjoint_pairs(group.to_dict("records"), REVIEW_SEED)),
            }
            for name, group in groups
        },
        note="All unreviewed. Opposite gold labels do not certify causal/semantic validity. No new training subsets created.",
    )
    summary = json.dumps(stats, indent=2)
    (args.output / "stats.json").write_text(summary, encoding="utf-8")

    # Review samples contain the original labeled texts from each category.
    review = pd.concat([group.sample(min(30, len(group)), random_state=REVIEW_SEED) for _, group in groups])
    review.to_csv(args.output / "review_sample.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()
