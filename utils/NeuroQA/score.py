"""Score official NeuroQA prediction files for one public dataset."""

import argparse
import json
import statistics
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4] / "data" / "NeuroQA"
DATASETS = ROOT / "NeuroQA" / "per_dataset"

# The authors distribute a standalone script, not a Python package.
_spec = spec_from_file_location("neuroqa_scorer", ROOT / "part3_evaluation" / "evaluate.py")
official = module_from_spec(_spec)
_spec.loader.exec_module(official)


def read_questions(path):
    rows = json.loads(path.read_text())
    if not rows or len({q["neuroqa_id"] for q in rows}) != len(rows):
        raise ValueError(f"Empty file or duplicate NeuroQA IDs in {path}")
    return rows


def references(train, closed):
    train = [q for q in train if q["question_type"] != "Open"]
    random = statistics.mean(
        0.5 if q["question_type"] == "YN" else 1 / len(official.options(q)) for q in closed
    )
    return {
        "Random": round(100 * random, 1),
        "Text-only (held-out majority per template, option-constrained)": round(
            official.majority_floor(train, closed), 1
        ),
        "Text-only (majority answer per template, in-sample)": round(
            official.majority_floor(closed, closed), 1
        ),
    }


def score(gold, train, runs):
    """Match v1.1 tables, allowing undefined groups such as Open EM on IXI."""
    groups = {g: [q for q in gold if match(q)] for g, match in official.GROUPS.items()}
    closed = groups["Closed"]
    categories = {
        c: [q for q in closed if q["category"] == c] for c in sorted({q["category"] for q in closed})
    }
    models = []
    for (model, condition), seeds in runs.items():
        # Iterate over gold, so absent responses are incorrect even for incomplete runs.
        scores = [
            {q["neuroqa_id"]: official.correct(q, pred.get(q["neuroqa_id"])) for q in gold}
            for pred in seeds
        ]

        def percentages(rows):
            return [100 * statistics.mean(s[q["neuroqa_id"]] for q in rows) for s in scores]

        result = {"model": model, "condition": condition, "seeds": len(seeds)}
        for name, rows in groups.items():
            values = percentages(rows) if rows else []
            result[name] = round(statistics.mean(values), 1) if values else None
            result[name + " sd"] = round(statistics.stdev(values), 1) if len(values) > 1 else None
        result["by_category"] = {
            c: round(statistics.mean(percentages(rows)), 1) for c, rows in categories.items()
        }
        models.append(result)

    return {
        "n_items": {g: len(rows) for g, rows in groups.items()},
        "reference": references(train, closed),
        "models": models,
    }


def load_runs(pred_dir):
    runs = defaultdict(list)
    for path in sorted(pred_dir.glob("*.jsonl")):
        model, condition = path.stem.split("__")[:2]
        predictions = {}
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                key = row["neuroqa_id"]
                if key in predictions:
                    raise ValueError(f"Duplicate ID {key} in {path}")
                predictions[key] = row["response"]
        runs[model, condition].append(predictions)
    if not runs:
        raise FileNotFoundError(f"No <Model>__<condition>.jsonl files in {pred_dir}")
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Directory name under per_dataset")
    parser.add_argument("--datasets_path", type=Path, default=DATASETS)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--pred_dir", type=Path, help="Omit to compute the three reference baselines only")
    parser.add_argument("--out", type=Path, help="Optional results JSON file")
    args = parser.parse_args()
    folder = args.datasets_path / args.dataset
    report = score(
        read_questions(folder / f"{args.split}.json"),
        read_questions(folder / "train.json"),
        load_runs(args.pred_dir) if args.pred_dir else {},
    )
    output = json.dumps(report, indent=2)
    print(output)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n")
