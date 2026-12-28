import os
import sys
import torch
import gc
import random
import numpy as np
from PIL import Image
from typing import Any, Dict, List
from models.base_llm import BaseLLM

# TODO: Set the path to your UniMedVL installation directory
UNIMEDVL_ROOT = os.environ.get("UNIMEDVL_ROOT", "/vol/biomedic/users/zs125/projects/BrainVLM/code/UniMedVL/codes")
sys.path.append(UNIMEDVL_ROOT)

from models.UniMedVL.modeling.unimedvl import BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
from models.UniMedVL.modeling.qwen2 import Qwen2Tokenizer
from models.UniMedVL.modeling.autoencoder import load_ae
from models.UniMedVL.data.data_utils import add_special_tokens
from models.UniMedVL.evaluation.vlm.utils import process_conversation, build_transform
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights, dispatch_model

class UniMedVL(BaseLLM):
    def __init__(self, model_path: str, args: Any):
        super().__init__()
        self.model_path = model_path
        self.args = args
        self.temperature = getattr(args, 'temperature', 1.0)
        self.max_new_tokens = getattr(args, 'max_new_tokens', 512)
        self.do_sample = True if self.temperature > 0 else False
        self.seed = getattr(args, 'seed', 42)
        
        # Performance/Deployment Settings
        self.max_mem_per_gpu = getattr(args, 'max_mem_per_gpu', "40GiB")
        self.target_gpu = getattr(args, 'target_gpu_device', "0")
        
        self.set_seed(self.seed)
        self._load_model()

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    def _load_model(self):
        # Load configs
        llm_config = Qwen2Config.from_json_file(os.path.join(self.model_path, "llm_config.json"))
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"

        vit_config = SiglipVisionConfig.from_json_file(os.path.join(self.model_path, "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

        config = BagelConfig(
            visual_gen=False,
            visual_und=True,
            llm_config=llm_config,
            vit_config=vit_config,
            vit_max_num_patch_per_side=70,
            connector_act='gelu_pytorch_tanh',
        )

        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            model = Bagel(language_model, vit_model, config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

        tokenizer = Qwen2Tokenizer.from_pretrained(self.model_path)
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
        self.tokenizer = tokenizer
        self.new_token_ids = new_token_ids
        self.image_transform = build_transform()

        # Weight dispatching (simplified from VQAInferencer for brevity)
        checkpoint_path = os.path.join(self.model_path, "ema_bf16.safetensors")
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(self.model_path, "model.safetensors")
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(self.model_path, "ema.safetensors")
            
        cpu_device_map = {name: "cpu" for name, _ in model.named_parameters()}
        model = load_checkpoint_and_dispatch(
            model, checkpoint=checkpoint_path, device_map=cpu_device_map,
            dtype=torch.bfloat16
        )

        target_device = f"cuda:{self.target_gpu}" if torch.cuda.is_available() else "cpu"
        self.model = dispatch_model(model, device_map={"": target_device})
        self.model.eval()

    def _load_image(self, image: Any) -> Image.Image:
        if isinstance(image, (str, os.PathLike)):
            return Image.open(image).convert("RGB")
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        raise TypeError(f"Unsupported image type for UniMedVL: {type(image).__name__}")

    def process_messages(self, messages: Dict[str, Any]):
        """Formats MedEvalKit messages for UniMedVL."""
        prompt = messages.get("system", "") + "\n" + messages.get("prompt", "")

        if "image" in messages:
            images = [self._load_image(messages["image"])]
        elif "images" in messages:
            images = [self._load_image(image) for image in messages["images"]]
        else:
            images = []

        return images, prompt

    def generate_output(self, messages: Dict[str, Any]) -> str:
        images, prompt = self.process_messages(messages)

        images_list, conversation = process_conversation(images, prompt)
        
        response = self.model.chat(
            self.tokenizer,
            self.new_token_ids,
            self.image_transform,
            images=images_list,
            prompt=conversation,
            max_length=self.max_new_tokens,
            do_sample=self.do_sample,
            temperature=self.temperature,
        )
        return response

    def generate_outputs(self, messages_list: List[Dict[str, Any]]) -> List[str]:
        return [self.generate_output(m) for m in messages_list]
