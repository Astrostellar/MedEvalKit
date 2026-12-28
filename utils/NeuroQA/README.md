# NeuroQA v1.1 in MedEvalKit

Run these commands from MedEvalKit on a CUDA host with the existing
Qwen2.5-VL Hugging Face dependencies and SimpleITK. Each run evaluates
`test.json` (the public test split) separately for BraTS-GLI and BraTS-MEN.

```bash
for mode in video images text; do
    python eval.py \
        --eval_datasets NeuroQA \
        --datasets_path ../../data/NeuroQA \
        --modalities "$mode" \
        --model_name Qwen2.5-VL --model_path weights/Qwen2.5-VL-7B-Instruct \
        --use_vllm False --max_image_num 32 --max_new_tokens 128 \
        --temperature 0 --top_p 1 --seed 42 \
        --output_path "eval_results/neuroqa_qwen/$mode"
done
```

Use `--eval_datasets NeuroQA-BraTS-GLI` or `NeuroQA-BraTS-MEN` to run a
single dataset. Text mode also accepts `NeuroQA-CC359`, `NeuroQA-HCP-YA`,
`NeuroQA-IXI` and `NeuroQA-WMH`. The dataset path can point to the release
root shown above or its `NeuroQA/per_dataset` directory. The local scorer
comes from `../../data/NeuroQA/part3_evaluation/evaluate.py`.

## Inputs

The adapter looks up `images/<dataset>/<subject>/<subject>-{t1n,t2w}.nii.gz`
under the release root. The current links point to preprocessed BraTS 2023
training data. NeuroQA documents BraTS 2024 and additional MNI preprocessing.
These runs use the supplied scans directly, so comparisons with the paper
should account for that difference.

- **Video** (default) uses the UniBrain3D positive-voxel 0th–99.5th percentile
  window over the whole volume and Lance validation frame selection. Each
  155-slice volume gives 77 axial RGB frames at a nominal 12 fps. The adapter
  passes one video per sequence to the Qwen2.5-VL processor with resampling
  disabled. Qwen handles spatial resizing and temporal patch padding.
- **Images** uses BrainTRACE's 16 evenly spaced axial slices per scan,
  1st–99th positive percentiles per slice, rotation and 512-pixel thumbnail
  cap. The Hugging Face wrapper receives 16 or 32 PIL images in memory.
- **Text** gives the same question and answer instructions without scans or
  sequence descriptions. This is a model run separate from the majority
  references below.

Signal questions use the single sequence specified by `answerable_modalities`.
For modality identification the release omits the displayed sequence. The
adapter checks the subject's paired T1/T2 answers and uses the sequence with
the positive label for both questions. The model sees only that scan and the
question with answer instructions. No filename, sequence label or reference
answer enters the prompt. All other visual questions show T1 then T2.

## Results

Under `<output_path>/<eval_dataset>/task_1/<mode>/` the adapter writes

- `results.json` with item IDs, paths, prompts, responses and correctness.
  Missing files are recorded under `missing_images`.
- `<dataset>/<model>__<mode>.jsonl` with raw responses in NeuroQA format.
- `metrics.json` with separate reports per dataset, coverage and question
  counts. Scores are percentages for YN, MCQ, closed, closed image-grounded,
  closed image-informed, open normalized exact match and closed accuracy by
  category. Every gold item counts, including missing responses as errors.

The random baseline and both option-constrained majority baselines use closed
questions. The held-out reference uses the same dataset's `train.json`. The
in-sample reference uses the evaluated split and is descriptive only.
MedEvalKit reuses cached results. Use a fresh output path after changing the
checkpoint, decoding settings, images or split.

## Offline scoring

Score a directory of predictions for any of the six public datasets using
only Python and the local NeuroQA scorer. Omitting `--pred_dir` prints just
the counts and reference baselines.

```bash
python utils/NeuroQA/score.py --dataset BraTS-GLI \
    --pred_dir eval_results/neuroqa_qwen/video/NeuroQA/task_1/video/BraTS-GLI
```

Use `--split val` for validation or `--out FILE` to save JSON. For multiple
seeds, put `<model>__<condition>__seed<k>.jsonl` files together. Each line
must contain `neuroqa_id` and `response`. The table uses the authors' mean
and sample standard deviation across seeds. CC359 and IXI have no open test
questions. Their Open EM is `null` because the upstream scorer cannot take
a mean over an empty group.
