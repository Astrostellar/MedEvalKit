# BrainTRACE

From MedEvalKit, run the single-turn broadQA and 3D tracks with a local model.
For example, with `MODEL_PATH` pointing to a Qwen2.5-VL checkpoint, run

```bash
python eval.py \
    --eval_datasets BrainTRACE \
    --datasets_path ../../data/BrainTRACE/BrainTRACE_hf \
    --model_name Qwen2.5-VL --model_path "$MODEL_PATH" --use_vllm True \
    --max_image_num 6 --max_new_tokens 2048 --temperature 0 --top_p 1 --seed 42 \
    --output_path eval_results/braintrace_qwen
```

The dataset directory must contain `data/test.parquet` and `images/`. The adapter
uses the local checkout at `../../data/BrainTRACE/BrainTRACE` for the v1.0.3
metadata, prompt construction, PNG selection and closed-form scoring. It excludes
case-reasoning chains. Set `--max_image_num 6` for the reference image cap.
MedEvalKit defaults to one image. Model wrappers control the final chat template
and decoding. The Qwen wrappers add numbered labels for multiple images.

Outputs are under `<output_path>/BrainTRACE/task_1/` by default.

- `results.json` records image paths and responses, closed-answer correctness
  and any missing-image errors.
- `predictions.jsonl` includes raw closed and open responses for the official
  scorer. Open answers are saved without calling an LLM judge.
- `skipped.jsonl` lists items with missing rendered inputs. These items are
  excluded from scoring. Other input errors stop the run.
- `metrics.json` reports coverage and official closed-form results by track,
  subcategory and level. Check coverage before comparing scores.

MedEvalKit reuses existing results. Choose a fresh output directory after
rendering additional images or changing inputs, model or decoding settings.
