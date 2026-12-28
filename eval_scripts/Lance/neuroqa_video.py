"""Run MedEvalKit's NeuroQA video evaluation with the Lance adapter."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval import main
from LLMs import LLMRegistry, LanceWrapper


def generate_video(model, videos, prompt):
    return model.generate_output({"videos": videos, "prompt": prompt})


def load_lance(model_path, args):
    # Import after eval.py has configured MedEvalKit. Only this process needs
    # to replace NeuroQA's Qwen-specific video processor.
    from utils.NeuroQA import NeuroQA

    NeuroQA.generate_video = generate_video
    return LanceWrapper(model_path, args)


if __name__ == "__main__":
    LLMRegistry.register("Lance")(load_lance)
    main()
