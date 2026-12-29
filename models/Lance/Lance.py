"""MedEvalKit interface for Lance's x2t_image and x2t_video tasks."""

import os
import sys
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from PIL import Image
from safetensors.torch import load_file
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig

from models.base_llm import BaseLLM

# Lance uses top-level imports relative to its source tree.
LANCE_ROOT = Path(os.environ.get("LANCE_ROOT", Path(__file__).resolve().parents[3] / "Lance"))
sys.path.insert(0, str(LANCE_ROOT))
try:
    from config.config_factory import DataArguments, InferenceArguments, ModelArguments, get_model_path
    from data.data_utils import add_special_tokens
    from data.dataset_base import DataConfig, simple_custom_collate
    from data.datasets_custom import ValidationDataset
    from modeling.lance import Lance as LanceModel, LanceConfig, Qwen2Config, Qwen2ForCausalLM
    from modeling.qwen2 import Qwen2Tokenizer
    from modeling.vit.qwen2_5_vl_vit import Qwen2_5_VisionTransformerPretrainedModel
finally:
    sys.path.pop(0)


class _MessageDataset(ValidationDataset):
    """Use Lance's validation packing with a single in-memory request."""

    def _read_jsonl(self):
        return []

    def pack(self, visuals, modality, system, prompt):
        # x2t_sample expects string paths and uses their basenames as result IDs.
        self.visuals = {str(i): visual for i, visual in enumerate(visuals)}
        request = {
            "interleave_array": [*self.visuals, [system, prompt, ""]],
            "element_dtype_array": [modality] * len(visuals) + ["text"],
            "istarget_in_interleave": [0] * len(visuals) + [1],
        }
        self.data = [{"index": 0, "data": request}]
        return self[0]

    def get_video_tensor_online(self, media_url, vision_stream, worker_id=0, element_dtype="image"):
        return self.load_visual(self.visuals[media_url], vision_stream, element_dtype, worker_id)
    
    def load_visual(self, visual, vision_stream, element_dtype, worker_id=0):
        if isinstance(visual, (str, os.PathLike)):
            return super().get_video_tensor_online(os.fspath(visual), vision_stream, worker_id, element_dtype)

        # In-memory clips are already sampled. Only pad to the ViT's temporal pair.
        frames = [visual] if element_dtype == "image" else visual
        if len(frames) == 0:
            raise ValueError("Lance received an empty video")
        rgb = [_rgb_frame(frame) for frame in frames]
        if vision_stream == "vae_video":
            return self.transform(rgb)
        tensor = self.vit_transform(rgb)
        if tensor.shape[1] % 2:
            tensor = torch.cat([tensor, tensor[:, -1:]], dim=1)
        return tensor


def _rgb_frame(frame):
    if isinstance(frame, (str, os.PathLike)):
        with Image.open(frame) as image:
            return _rgb_frame(image)
    if isinstance(frame, np.ndarray):
        frame = Image.fromarray(frame)
    if not isinstance(frame, Image.Image):
        raise TypeError("Lance expects image paths, PIL images or NumPy frames")
    if frame.mode in ("P", "RGBA"):
        frame = frame.convert("RGBA")
        background = Image.new("RGB", frame.size, "white")
        background.paste(frame, mask=frame.getchannel("A"))
        return background
    return frame.convert("RGB")


class _LanceBase(BaseLLM):
    video_resolution = "video_480p"
    def __init__(self, model_path, args, *, use_vae):
        super().__init__()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.max_new_tokens = getattr(args, "max_new_tokens", 256)
        self.model_args = ModelArguments(
            model_path=model_path,
            vit_type="qwen_2_5_vl_original",
            vit_path=str(LANCE_ROOT / get_model_path("vit.qwen2_5_vl")),
        )
        self.inference_args = InferenceArguments(
            visual_gen=use_vae, visual_und=not use_vae, apply_qwen_2_5_vl_pos_emb=True,
            text_template=True, use_KVcache=True,
         )

    def _llm_config(self):
        args = self.model_args
        llm_config = Qwen2Config.from_json_file(LANCE_ROOT / "downloads" / "Lance_3B_Video" / "llm_config.json")
        llm_config.layer_module = args.layer_module
        llm_config.qk_norm = args.llm_qk_norm
        llm_config.qk_norm_und = args.llm_qk_norm_und
        llm_config.qk_norm_gen = args.llm_qk_norm_gen
        llm_config.tie_word_embeddings = args.tie_word_embeddings
        llm_config.freeze_und = self.inference_args.freeze_und
        llm_config.apply_qwen_2_5_vl_pos_emb = self.inference_args.apply_qwen_2_5_vl_pos_emb
        return llm_config

    def _prepare_request(self, messages):
        """Accept image(s) as paths/PIL and video(s) as paths or pre-sampled RGB frames."""
        keys = [key for key in ("image", "images", "video", "videos") if key in messages]
        key = keys[0]
        modality = key.removesuffix("s")
        visuals = messages[key] if key.endswith("s") else [messages[key]]

        config = DataConfig(
            vit_patch_size=self.model_args.vit_patch_size,
            vit_patch_size_temporal=self.model_args.vit_patch_size_temporal,
            vit_max_num_patch_per_side=self.model_args.vit_max_num_patch_per_side,
        )
        config.task = f"x2t_{modality}"
        config.text_template = self.inference_args.text_template
        if modality == "image":
            config.resolution = "image_768res"
            default_system = "Look at the image carefully and answer the question."
        else:
            config.resolution = self.video_resolution
            default_system = "Watch the video carefully and answer the question."

        dataset = _MessageDataset(
            jsonl_path=None,
            tokenizer=self.tokenizer,
            data_args=DataArguments(),
            model_args=self.model_args,
            training_args=self.inference_args,
            new_token_ids=self.new_token_ids,
            dataset_config=config,
        )
        return dataset, visuals, modality, messages.get("system") or default_system

    def generate_video(self, videos, prompt):
        return self.generate_output({"videos": videos, "prompt": prompt})

    def generate_outputs(self, messages_list):
        return [self.generate_output(message) for message in messages_list]

class Lance(_LanceBase):
    def __init__(self, model_path, args):
        super().__init__(model_path, args, use_vae=False)
        self.model_args.vit_path = str(LANCE_ROOT / get_model_path("vit.qwen2_5_vl"))
        self._load_model()

    def _load_model(self):
        args = self.model_args
        path = Path(args.model_path)
        checkpoint = path / "ema.safetensors"
        if not checkpoint.is_file():
            checkpoint = path / "model.safetensors"

        llm_config = self._llm_config()
        vit_config = Qwen2_5_VLVisionConfig.from_pretrained(args.vit_path)
        config = LanceConfig(visual_gen=False, visual_und=True, llm_config=llm_config, vit_config=vit_config)

        # Assign checkpoint tensors directly to avoid allocating a second FP32 model.
        with init_empty_weights(include_buffers=False):
            model = LanceModel(
                language_model=Qwen2ForCausalLM(llm_config),
                vit_model=Qwen2_5_VisionTransformerPretrainedModel(vit_config),
                vit_type=args.vit_type,
                config=config,
                training_args=self.inference_args,
            )
        weights = load_file(checkpoint, device="cpu")
        if any(f"vit_model.{key}" not in weights for key in model.vit_model.state_dict()):
            vit_weights = load_file(Path(args.vit_path) / "vit.safetensors", device="cpu")
            for key, value in vit_weights.items():
                weights.setdefault(f"vit_model.{key}", value)
        # Unified checkpoints also include visual generation layers, unused for X2T.
        missing, _ = model.load_state_dict(weights, strict=False, assign=True)
        if missing:
            raise RuntimeError(f"Missing Lance weights in {checkpoint}: {missing}")

        tokenizer = Qwen2Tokenizer.from_pretrained(LANCE_ROOT / "downloads" / "Lance_3B_Video")
        self.tokenizer, self.new_token_ids, added = add_special_tokens(tokenizer)
        if added:
            model.language_model.resize_token_embeddings(len(self.tokenizer))
            llm_config.vocab_size = len(self.tokenizer)
        # Lance renders <|video_pad|> for both images and videos.
        self.new_token_ids["image_token_id"] = llm_config.video_token_id
        model.update_tokenizer(self.tokenizer)
        self.model = model.to(device=self.device, dtype=torch.bfloat16).eval()
 
    def process_messages(self, messages):
        dataset, visuals, modality, system = self._prepare_request(messages)
        sample = dataset.pack(visuals, modality, system, messages["prompt"])
        sample.pop("vit_video_tensors")
        return simple_custom_collate([sample])

    @torch.no_grad()
    def generate_output(self, messages):
        data = self.process_messages(messages).cuda(self.device).to_dict()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sequences, _, _ = self.model.validation_und_KVcache(
                val_packed_text_ids=data["packed_text_ids"],
                val_packed_text_indexes=data["packed_text_indexes"],
                val_packed_position_ids=data["packed_position_ids"],
                val_sample_N_target=data["sample_N_target"],
                val_split_lens=data["split_lens"],
                val_attn_modes=data["attn_modes"],
                val_sample_lens=data["sample_lens"],
                val_sample_type=data["sample_type"],
                val_packed_vit_tokens=data["packed_vit_tokens"],
                val_vit_video_grid_thw=data["vit_video_grid_thw"],
                val_ce_loss_indexes=data["ce_loss_indexes"],
                max_length=self.max_new_tokens,
                device=self.device,
                dtype=torch.bfloat16,
                new_token_ids=self.new_token_ids,
                pad_token_id=self.tokenizer.pad_token_id,
                vocab_size=len(self.tokenizer),
                tokenizer=self.tokenizer,
                apply_qwen_2_5_vl_pos_emb=self.inference_args.apply_qwen_2_5_vl_pos_emb,
                do_sample=False,
                image_token_id=self.new_token_ids["image_token_id"],
                index=data["index"],
            )
        return self.tokenizer.decode(sequences[0][:, 0]).replace("<|im_end|>", "").strip()