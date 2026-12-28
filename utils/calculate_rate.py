import argparse
import json
import os
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Sequence, Tuple


DEFAULT_INPUT = (
    "/vol/biomedic/users/zs125/projects/BrainVLM/code/MedEvalKit/"
    "eval_results/ori_image/T1/gpt-4o/RadGenome_brain/task_2/results.json"
)


def str2bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def iter_samples(data: Any, samples_key: str | None = None) -> List[Dict[str, Any]]:
    if samples_key:
        data = data[samples_key]
    if isinstance(data, list):
        samples = data
    elif isinstance(data, dict):
        for key in ("results", "samples", "data"):
            if isinstance(data.get(key), list):
                samples = data[key]
                break
        else:
            raise ValueError(
                "Input JSON is a dict but no sample list was found. "
                "Pass --samples_key or use a list-valued key named results/samples/data."
            )
    else:
        raise ValueError("Input JSON must be a list of samples or a dict containing a sample list.")

    if not all(isinstance(sample, dict) for sample in samples):
        raise ValueError("Every sample must be a JSON object.")
    return samples


def collect_report_pairs(
    samples: Sequence[Dict[str, Any]],
    reference_key: str,
    prediction_key: str,
    skip_empty: bool,
) -> Tuple[List[str], List[str], List[int], List[str]]:
    references: List[str] = []
    predictions: List[str] = []
    sample_indices: List[int] = []
    skipped: List[str] = []

    for idx, sample in enumerate(samples):
        if reference_key not in sample or prediction_key not in sample:
            missing = [
                key for key in (reference_key, prediction_key) if key not in sample
            ]
            message = f"sample {idx}: missing {', '.join(missing)}"
            if skip_empty:
                skipped.append(message)
                continue
            raise KeyError(message)

        reference = sample.get(reference_key)
        prediction = sample.get(prediction_key)
        reference = "" if reference is None else str(reference).strip()
        prediction = "" if prediction is None else str(prediction).strip()

        if skip_empty and (not reference or not prediction):
            skipped.append(f"sample {idx}: empty reference or prediction")
            continue

        references.append(reference)
        predictions.append(prediction)
        sample_indices.append(idx)

    if not references:
        raise ValueError("No valid report pairs were found.")
    return references, predictions, sample_indices, skipped


def load_ratescore():
    try:
        from RaTEScore import RaTEScore
    except ImportError as exc:
        raise ImportError(
            "RaTEScore is not installed in this Python environment. Install it with:\n"
            "    pip install RaTEScore\n"
            "or install the upstream repository:\n"
            "    pip install git+https://github.com/MAGIC-AI4Med/RaTEScore.git"
        ) from exc
    return RaTEScore


def normalize_visualization_path(visualization_path: str | None) -> str | None:
    if not visualization_path:
        return None
    return str(Path(visualization_path).expanduser().resolve())


def compute_rate_scores(
    predictions: Sequence[str],
    references: Sequence[str],
    bert_model: str,
    eval_model: str,
    batch_size: int,
    use_gpu: bool,
    affinity_matrix: str,
    visualization_path: str | None,
) -> List[float]:
    RaTEScore = load_ratescore()
    scorer = RaTEScore(
        bert_model=bert_model,
        eval_model=eval_model,
        batch_size=batch_size,
        use_gpu=use_gpu,
        affinity_matrix=affinity_matrix,
        visualization_path=visualization_path,
    )
    scores = scorer.compute_score(list(predictions), list(references))
    return [float(score) for score in scores]


def summarize(scores: Sequence[float], total_samples: int, skipped: Sequence[str]) -> Dict[str, Any]:
    return {
        "rate": float(mean(scores)),
        "rate_std": float(pstdev(scores)) if len(scores) > 1 else 0.0,
        "num_scored": len(scores),
        "num_total": total_samples,
        "num_skipped": len(skipped),
    }


def add_scores_to_samples(
    samples: Sequence[Dict[str, Any]],
    sample_indices: Iterable[int],
    scores: Sequence[float],
    score_key: str,
) -> List[Dict[str, Any]]:
    annotated = [dict(sample) for sample in samples]
    for idx, score in zip(sample_indices, scores):
        annotated[idx][score_key] = float(score)
    return annotated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate RaTEScore between generated clinical reports and ground truth reports."
    )
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT), help="Path to results.json.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for aggregate metrics JSON. Defaults to <input_dir>/rate_metrics.json.",
    )
    parser.add_argument(
        "--annotated_output",
        type=Path,
        default=None,
        help="Optional path for a copy of the input samples with per-sample RaTEScore.",
    )
    parser.add_argument("--reference_key", default="answer", help="Ground-truth report key.")
    parser.add_argument("--prediction_key", default="response", help="Generated report key.")
    parser.add_argument(
        "--samples_key",
        default=None,
        help="List-valued key to use when the input JSON root is a dict.",
    )
    parser.add_argument("--score_key", default="rate_score", help="Per-sample score key.")
    parser.add_argument("--bert_model", default="Angelakeke/RaTE-NER-Deberta")
    parser.add_argument("--eval_model", default="FremyCompany/BioLORD-2023-C")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--use_gpu", type=str2bool, default=True)
    parser.add_argument(
        "--affinity_matrix",
        default="long",
        help="RaTEScore affinity matrix: long, short, or a JSON matrix path.",
    )
    parser.add_argument(
        "--visualization_path",
        default=None,
        help="Optional directory/path passed through to RaTEScore for visualization output.",
    )
    parser.add_argument(
        "--hf_endpoint",
        default=None,
        help="Optional Hugging Face endpoint mirror, e.g. https://hf-mirror.com.",
    )
    parser.add_argument(
        "--skip_empty",
        type=str2bool,
        default=True,
        help="Skip samples with missing/empty reference or prediction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    visualization_path = normalize_visualization_path(args.visualization_path)

    data = load_json(args.input)
    samples = iter_samples(data, args.samples_key)
    references, predictions, sample_indices, skipped = collect_report_pairs(
        samples=samples,
        reference_key=args.reference_key,
        prediction_key=args.prediction_key,
        skip_empty=args.skip_empty,
    )

    print(f"Loaded {len(samples)} samples from {args.input}")
    print(f"Computing RaTEScore for {len(predictions)} report pairs...")
    scores = compute_rate_scores(
        predictions=predictions,
        references=references,
        bert_model=args.bert_model,
        eval_model=args.eval_model,
        batch_size=args.batch_size,
        use_gpu=args.use_gpu,
        affinity_matrix=args.affinity_matrix,
        visualization_path=visualization_path,
    )

    metrics = summarize(scores, total_samples=len(samples), skipped=skipped)
    metrics["scores"] = scores
    if skipped:
        metrics["skipped"] = skipped

    output_path = args.output or args.input.with_name("rate_metrics.json")
    save_json(output_path, metrics)
    print(f"RaTEScore mean: {metrics['rate']:.6f}")
    print(f"Saved aggregate metrics to {output_path}")

    if args.annotated_output:
        annotated = add_scores_to_samples(samples, sample_indices, scores, args.score_key)
        save_json(args.annotated_output, annotated)
        print(f"Saved per-sample scores to {args.annotated_output}")


if __name__ == "__main__":
    main()
