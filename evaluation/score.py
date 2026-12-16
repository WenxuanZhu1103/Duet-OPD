import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from duet.data import evaluation_items

from .chair import load_syn, mean_std, score_one
from .grading import grade


def score(items, records, synonyms=None):
    if not items or len(records) != len(items):
        raise ValueError("Expected one prediction record per item")
    n = len(records[0]["texts"])
    for i, (item, record) in enumerate(zip(items, records)):
        if record["id"] != item["id"] or record.get("index", i) != i:
            raise ValueError(f"Item order mismatch at row {i}")
        if not n or not isinstance(record["texts"], list) or len(record["texts"]) != n:
            raise ValueError(f"Invalid sample count at row {i}")
    if items[0]["kind"] == "chair":
        if not synonyms:
            raise ValueError("CHAIR requires --synonyms")
        mapping = load_syn(synonyms)
        runs = []
        for j in range(n):
            gens = {r["id"]: r["texts"][j] for r in records}
            if len(gens) != len(items):
                raise ValueError("Duplicate image IDs in CHAIR")
            runs.append(score_one(items, gens, mapping))
        return dict(n=len(items), samples=n, **mean_std(runs))
    accuracies, extracted = [], []
    for item, record in zip(items, records):
        results = [grade(text, item) for text in record["texts"]]
        accuracies.append(100 * sum(correct for correct, _ in results) / n)
        extracted.append(100 * sum(value is not None for _, value in results) / n)
    error = stdev(accuracies) / sqrt(len(items)) if len(items) > 1 else None
    return {
        "n": len(items),
        "samples": n,
        "accuracy": mean(accuracies),
        "standard_error": error,
        "extracted": mean(extracted),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--synonyms", type=Path)
    args = parser.parse_args()
    items = evaluation_items(args.data)
    with args.predictions.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    print(json.dumps(score(items, records, args.synonyms), indent=2))


if __name__ == "__main__":
    main()
