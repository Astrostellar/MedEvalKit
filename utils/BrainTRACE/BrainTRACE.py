"""Single-turn BrainTRACE evaluation using the local reference implementation."""

import json
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm

from ..base_dataset import BaseDataset


ROOT = Path(__file__).resolve().parents[4] / "data" / "BrainTRACE"
REFERENCE = ROOT / "BrainTRACE"

# The upstream scripts use sibling imports and are not an installable package.
sys.path[:0] = [str(REFERENCE / "eval"), str(REFERENCE / "scoring")]
try:
    from benchmark_inputs import load_items, question_for_item
    from vlm_eval_api import SYSTEM_INSTR, build_user_text, load_canonical_images
    from score_closed_form import score_closed_form
finally:
    del sys.path[:2]


class BrainTRACE(BaseDataset):
    def __init__(self, model, dataset_path, output_path):
        super().__init__()
        self.model = model
        self.output_path = Path(output_path)
        self.dataset_path = ROOT if not dataset_path or dataset_path == "benchmarks" else Path(dataset_path)
        if (self.dataset_path / "BrainTRACE_hf").is_dir():
            self.dataset_path /= "BrainTRACE_hf"
        self.max_images = int(os.environ.get("max_image_num", 6))
        if self.max_images < 1:
            raise ValueError("BrainTRACE requires --max_image_num >= 1")

    def load_data(self):
        if not (self.dataset_path / "images").is_dir():
            raise FileNotFoundError(f"Missing rendered BrainTRACE images in {self.dataset_path}/images")
        rows = load_items(
            self.dataset_path / "data" / "test.parquet",
            REFERENCE / "reproduction" / "metadata_v1.0.3.jsonl",
        )
        self.items = {row["item_id"]: row for row in rows}
        self.samples = rows[self.chunk_idx :: self.num_chunks]
        return self.samples

    def construct_messages(self, row):
        question = question_for_item(row, REFERENCE)
        images, paths = load_canonical_images(question, self.dataset_path, self.max_images)
        message = {"system": SYSTEM_INSTR, "prompt": build_user_text(question)}
        if len(images) == 1:
            message["image"] = images[0]
        else:
            message["images"] = images
        return message, paths

    @torch.no_grad()
    def run(self, samples, model, batch_size=8):
        # Decode only the current batch of MRI slices.
        results = []
        for start in tqdm(range(0, len(samples), batch_size), desc="BrainTRACE"):
            messages, batch = [], []
            for row in samples[start:start + batch_size]:
                result = {
                    key: row[key] for key in ("item_id", "template", "level", "track", "answer_type")
                }
                results.append(result)
                try:
                    message, paths = self.construct_messages(row)
                except FileNotFoundError as exc:
                    result["skipped"] = str(exc)
                    continue
                result.update(image_paths=paths, n_images=len(paths))
                messages.append(message)
                batch.append(result)

            if messages:
                responses = model.generate_outputs(messages)
                if len(responses) != len(batch):
                    raise ValueError(f"Expected {len(batch)} BrainTRACE responses, got {len(responses)}")
                for result, response in zip(batch, responses):
                    result["response"] = response
        return results

    def cal_metrics(self, out_samples):
        result_ids = {s["item_id"] for s in out_samples}
        if len(out_samples) != len(self.items) or result_ids != self.items.keys():
            raise ValueError("BrainTRACE results do not match the dataset. Use a fresh output directory.")
        predictions = {s["item_id"]: s for s in out_samples if "response" in s}
        skipped = [s for s in out_samples if "skipped" in s]
        with (self.output_path / "skipped.jsonl").open("w") as f:
            for sample in skipped:
                f.write(json.dumps(sample) + "\n")
        if not predictions:
            raise ValueError("No BrainTRACE predictions. Check the rendered PNGs and skipped.jsonl.")

        # Export raw answers for both tracks, including unjudged open responses.
        with (self.output_path / "predictions.jsonl").open("w") as f:
            for item_id, sample in predictions.items():
                f.write(json.dumps({"item_id": item_id, "raw_output": sample["response"]}) + "\n")

        report = score_closed_form(self.items, predictions)
        closed = report.pop("per_item")
        for score in closed:
            predictions[score["item_id"]]["correct"] = score["correct"]
        coverage = {
            "single_turn": len(self.items),
            "evaluated": len(predictions),
            "skipped_missing_images": len(skipped),
            "closed_scored": len(closed),
            "open_saved": len(predictions) - len(closed),
        }
        return {"coverage": coverage, "closed_form": report}, out_samples
