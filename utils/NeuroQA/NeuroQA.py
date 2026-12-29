"""Per-dataset NeuroQA v1.1 evaluation on the public test split."""

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from tqdm import tqdm

from ..base_dataset import BaseDataset
from .score import ROOT, official, read_questions, score
from .volumes import as_images, as_video, read_volume
from string import ascii_uppercase

BRATS = ("BraTS-GLI", "BraTS-MEN")
SEQUENCES = {"T1w": "t1n", "T2w": "t2w"}
MODALITY_QUESTIONS = {
    "Is this a T1-weighted MRI scan?": "T1w",
    "Is this a T2-weighted MRI scan?": "T2w",
}


def modality_assignments(rows):
    """Recover the omitted display sequence only for BraTS modality identification."""
    pairs = defaultdict(dict)
    for q in rows:
        if q["category"] == "Modality":
            sequence = MODALITY_QUESTIONS[q["question"]]
            pairs[q["subject_id"]][sequence] = q["answer"]
    assigned = {}
    for subject, answers in pairs.items():
        if sorted(answers.values()) != ["No", "Yes"]:
            raise ValueError(f"Expected complementary T1/T2 modality labels for {subject}")
        assigned[subject] = next(m for m, answer in answers.items() if answer == "Yes")
    return assigned


def sequences(q, assigned):
    if q["category"] == "Modality":
        return [assigned[q["subject_id"]]]
    if q["category"] == "Signal":
        required = [m for m in SEQUENCES if m in q["answerable_modalities"]]
        if len(required) != 1:
            raise ValueError(f"Ambiguous signal sequence for {q['neuroqa_id']}")
        return required
    return ["T1w", "T2w"]

def question_prompt(q):
    question = q["question"]
    if q["question_type"] == "MCQ":
        choices = []
        for i, option in enumerate(official.options(q)):
            text = str(option).strip()
            if not text.endswith((".", "?", "!")):
                text += "."
            choices.append(f"({ascii_uppercase[i]}) {text}")
        return f"{question} Options: {' '.join(choices)}\nAnswer with one option letter."
    if q["question_type"] == "YN":
        return f"{question}\nAnswer with Yes or No only."
    return f"{question}\nGive a concise answer."

def generate_video(model, videos, prompt):
    native = getattr(model, "generate_video", None)
    if callable(native):
        return native(videos=videos, prompt=prompt)
    # MedEvalKit's Qwen2.5-VL wrapper otherwise treats a video-only message as text.
    content = [{"type": "video"} for _ in videos] + [{"type": "text", "text": prompt}]
    text = model.processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = model.processor(
        text=[text], videos=videos, fps=12.0, do_sample_frames=False, return_tensors="pt"
    ).to(model.llm.device)
    sampling = {"temperature": model.temperature, "top_p": model.top_p} if model.temperature else {}
    output = model.llm.generate(
        **inputs, max_new_tokens=model.max_new_tokens, repetition_penalty=model.repetition_penalty,
        do_sample=bool(sampling), **sampling,
    )
    generated = output[:, inputs.input_ids.shape[1]:]
    return model.processor.batch_decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


class NeuroQA(BaseDataset):
    def __init__(self, model, dataset_path, output_path, mode=None, dataset=""):
        super().__init__()
        self.model = model
        self.mode = mode or "video"
        config = getattr(getattr(model, "llm", None), "config", None)
        self.model_name = Path(getattr(config, "_name_or_path", "")).name or type(model).__name__
        root = ROOT if not dataset_path or dataset_path == "benchmarks" else Path(dataset_path)
        self.dataset_path = root if root.name == "per_dataset" else root / "NeuroQA" / "per_dataset"
        self.images = self.dataset_path.resolve().parents[1] / "images"
        self.datasets = (dataset,) if dataset else BRATS
        self.output_path = Path(output_path) / self.mode
        self.output_path.mkdir(parents=True, exist_ok=True)

    def load_data(self):
        self.gold = {}
        self.paths = {}
        for name in self.datasets:
            rows = read_questions(self.dataset_path / name / "test.json")
            self.gold[name] = rows
            if self.mode == "text":
                continue
            if name not in BRATS:
                raise ValueError(f"No image mapping for {name}. Use --modalities text or score.py.")
            if not (self.images / name).is_dir():
                raise FileNotFoundError(f"Missing BraTS scans in {self.images / name}")
            assigned = modality_assignments(rows)
            for q in rows:
                subject = q["subject_id"]
                self.paths[q["neuroqa_id"]] = [
                    self.images / name / subject / f"{subject}-{SEQUENCES[m]}.nii.gz"
                    for m in sequences(q, assigned)
                ]

        rows = [q for dataset in self.gold.values() for q in dataset]
        rows.sort(key=lambda q: (q["dataset"], q["subject_id"]))
        self.samples = rows[self.chunk_idx :: self.num_chunks]
        return self.samples

    def construct_messages(self, q, scans):
        prompt = question_prompt(q)
        if self.mode == "video":
            if len(scans) == 2:
                prompt = "The first video is T1-weighted and the second is T2-weighted.\n" + prompt
            return {"videos": scans, "prompt": prompt}
        if self.mode == "images":
            if len(scans) == 2:
                prompt = (
                    f"The first {len(scans[0])} slices are T1-weighted and the rest are T2-weighted.\n"
                    + prompt
                )
            return {"images": [image for scan in scans for image in scan], "prompt": prompt}
        return {"prompt": prompt}

    @torch.no_grad()
    def run(self, samples, model):
        # Questions are grouped by subject. Keep at most one T1/T2 pair in memory.
        @lru_cache(maxsize=2)
        def render(path):
            volume = read_volume(path)
            return as_video(volume) if self.mode == "video" else as_images(volume)

        results = []
        for q in tqdm(samples, desc=f"NeuroQA {self.mode}"):
            paths = self.paths.get(q["neuroqa_id"], [])
            result = {k: q[k] for k in ("dataset", "subject_id", "neuroqa_id", "question_type", "category")}
            result.update(model=self.model_name, image_paths=list(map(str, paths)))
            results.append(result)
            missing = [str(p) for p in paths if not p.is_file()]
            if missing:
                result["missing_images"] = missing
                continue

            message = self.construct_messages(q, [render(p) for p in paths])
            if self.mode == "video":
                response = generate_video(model, **message)
            else:
                [response] = model.generate_outputs([message])
            print('prompt: ', message["prompt"], 'response: ', response)
            result.update(prompt=message["prompt"], response=response)
        return results

    def cal_metrics(self, out_samples):
        items = {q["neuroqa_id"]: q for rows in self.gold.values() for q in rows}
        ids = {r["neuroqa_id"] for r in out_samples}
        if len(out_samples) != len(items) or ids != items.keys() or any(
            r["model"] != self.model_name for r in out_samples
        ):
            raise ValueError("NeuroQA results do not match this run. Use a fresh output directory.")

        predictions = defaultdict(dict)
        for result in out_samples:
            key = result["neuroqa_id"]
            q = items[key]
            result["correct"] = official.correct(q, result.get("response"))
            if result.get("response") is not None:
                predictions[q["dataset"]][key] = result["response"]

        reports = {}
        for name, rows in self.gold.items():
            folder = self.output_path / name
            folder.mkdir(exist_ok=True)
            pred = predictions[name]
            with (folder / f"{self.model_name}__{self.mode}.jsonl").open("w") as f:
                for key, response in pred.items():
                    print(json.dumps({"neuroqa_id": key, "response": response}), file=f)
            train = read_questions(self.dataset_path / name / "train.json")
            report = score(rows, train, {(self.model_name, self.mode): [pred]})
            report["coverage"] = {
                "questions": len(rows), "responses": len(pred), "missing": len(rows) - len(pred)
            }
            reports[name] = report
        return reports, out_samples
