"""Experimental clean Wan VAE conditioning for Lance text answers (upstream 4baeee0)."""

import os
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open

# Import the shared adapter first so Lance's top-level packages resolve via LANCE_ROOT.
from .Lance import LANCE_ROOT, _LanceBase
from config.config_factory import get_model_path
from data.data_utils import add_special_tokens, get_flattened_position_ids_extrapolate_video
from data.system_prompt_render import expand_and_index_by_token_ids_new, render_qwenvl_prompt
from modeling.lance import Lance as LanceModel, LanceConfig, Qwen2ForCausalLM
from modeling.qwen2 import Qwen2Tokenizer
from modeling.vae.wan.model import WanVideoVAE
from modeling.vae.wan.vae2_2 import Wan2_2_VAE


class _Wan(WanVideoVAE):
    def configure_vae_model(self):
        override = os.environ.get("LANCE_VAE_PATH")
        path = Path(override) if override else LANCE_ROOT / get_model_path("vae.wan")
        if not path.is_file():
            raise FileNotFoundError(f"Wan2.2 VAE weights missing at {path}. Set LANCE_VAE_PATH.")
        self.vae = Wan2_2_VAE(vae_pth=str(path), device=self.device, dtype=self.dtype)


def _load_model(path, llm, vae_config, device):
    # visual_und gates the ViT, not the language expert in the MoT layers.
    config = LanceConfig(
        visual_gen=True, visual_und=False, llm_config=llm, vae_config=vae_config,
        latent_patch_size=(1, 1, 1), max_num_frames=121, max_latent_size=64,
    )
    with init_empty_weights(include_buffers=False):
        model = LanceModel(language_model=Qwen2ForCausalLM(llm), vit_model=None, config=config)
    # The public video checkpoint includes the matching 31 x 64 x 64 position table.
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as f:
        names = model.state_dict().keys()
        missing = sorted(set(names) - set(f.keys()))
        if missing:
            raise RuntimeError(f"Missing LanceVAE weights in {path}: {missing}")
        weights = {name: f.get_tensor(name) for name in names}
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(device=device, dtype=torch.bfloat16).eval()


def _pack_prefix(model, tokenizer, latents, question, system, kind, budget):
    """One contiguous prefix. Each scan has its own full-attention span."""
    if not latents or budget < 1:
        raise ValueError("Expected at least one scan and a positive answer budget")
    lm = model.language_model
    device = lm.lm_head.weight.device
    spec = lm.config
    grids, lengths = [], []
    for z in latents:
        t, h, w, c = z.shape
        if (c != model.patch_latent_dim or min(t, h, w) < 1
                or t > model.max_num_latent_frames or max(h, w) > model.max_latent_size):
            raise ValueError(f"Unsupported latent shape {tuple(z.shape)}")
        # Qwen divides H and W by two for RoPE. No merge is applied to VAE patches.
        grids.append([t, 2 * h, 2 * w])
        lengths.append(t * h * w)
    content = [{"type": kind} for _ in latents] + [{"type": "text", "text": question}]
    messages = [{"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": ""}]}]
    text = render_qwenvl_prompt(messages, default_system=system, include_assistant_content=True)
    ids, spans, target, _ = expand_and_index_by_token_ids_new(
        rendered_text=text.strip(), tokens=lengths, tokenizer=tokenizer, target_text="assistant\n"
    )
    if target != [len(ids) - 1] or ids[-1] != tokenizer.convert_tokens_to_ids("<|im_end|>"):
        raise ValueError("Unexpected assistant boundary")
    ids = torch.tensor(ids[:-1], device=device, dtype=torch.long)
    if ids.numel() + budget > spec.max_position_embeddings:
        raise ValueError("Input and answer exceed context limit. Reduce frames or resolution.")
    if [len(s) for s in spans] != lengths or (ids == spec.video_token_id).sum().item() != sum(lengths):
        raise ValueError("Visual placeholders do not match VAE token counts")
    grid = torch.tensor(grids, device=device)
    padded = torch.cat([ids, ids.new_full((budget,), tokenizer.pad_token_id)])
    # Follow the clean editing source convention. No noisy target or reference ViT
    # is present, so Lance's ref_source position shift is a no-op.
    positions, _ = lm.get_rope_index(
        input_ids=padded[None], image_grid_thw=grid, video_grid_thw=grid,
        second_per_grid_ts=[1.0] * len(grids), attention_mask=torch.ones_like(padded[None]),
    )
    seq = lm.model.embed_tokens(ids)
    gen = torch.zeros_like(ids, dtype=torch.bool)
    blocks = []
    cursor = 0
    time = model.time_embedder(torch.zeros(1, device=device))
    for z, span in zip(latents, spans):
        start, stop = span[0], span[-1] + 1
        if cursor < start - 1:
            blocks.append((cursor, start - 1, True))
        # Delimiters stay with the language expert inside the visual block.
        blocks.append((start - 1, stop + 1, False))
        cursor = stop + 1
        gen[start:stop] = True
        t, h, w, c = z.shape
        pos = get_flattened_position_ids_extrapolate_video(t, h, w, model.max_latent_size).to(device)
        clean = z.reshape(-1, c).to(device=device, dtype=seq.dtype)
        seq[start:stop] = model.vae2llm(clean) + time + model.latent_pos_embed(pos)
    # Hold back the final prompt token for the first next-token prediction.
    if cursor < len(ids) - 1:
        blocks.append((cursor, len(ids) - 1, True))
    routes = {"packed_gen_token_indexes": torch.where(gen)[0],
              "packed_und_token_indexes": torch.where(~gen)[0]}
    return seq, positions, blocks, routes


@torch.no_grad()
def _decode(model, tokenizer, prefix, budget):
    seq, positions, blocks, routes = prefix
    device = seq.device
    context = model.init_gen_context(device, torch.int32)
    for start, stop, causal in blocks:
        context = model.update_gen_context(
            seq, positions, context, routes, start, stop, stop - start,
            device, seq.dtype, is_causal=causal,
        )
    lm = model.language_model
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    generated = []
    query = seq[-1:]
    for step in range(budget):
        index = len(seq) - 1 + step
        output = lm.forward_inference(
            packed_query_sequence=query,
            query_lens=torch.ones(1, dtype=torch.int32, device=device),
            packed_query_position_ids=positions[:, :, index:index + 1],
            packed_query_indexes=torch.tensor([index], device=device),
            past_key_values=context["past_key_values"],
            key_values_lens=context["kv_lens"],
            packed_key_value_indexes=torch.arange(index, device=device),
            update_past_key_values=True, is_causal=True, mode="und",
        )
        context["past_key_values"] = output.past_key_values
        context["kv_lens"] += 1
        logits = lm.lm_head(output.packed_query_sequence)[:, :len(tokenizer)]
        token = logits.argmax(-1)
        value = token.item()
        if value == eos:
            break
        generated.append(value)
        query = lm.model.embed_tokens(token)
    return tokenizer.decode(generated).strip()


class LanceVAE(_LanceBase):
    """Encode visuals with Wan, then let causal text attend to generation-expert keys and values."""

    def __init__(self, model_path, args):
        super().__init__(model_path, args, use_vae=True)
        self.video_resolution = os.environ.get("LANCE_VAE_RESOLUTION") or "video_480p"
        if self.video_resolution not in {"video_192p", "video_360p", "video_480p"}:
            raise ValueError("LANCE_VAE_RESOLUTION must be video_192p, video_360p or video_480p")
        path = Path(model_path)
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Expected the released Lance_3B_Video model.safetensors in {path}")
        llm = self._llm_config()
        self.tokenizer, self.new_token_ids, added = add_special_tokens(Qwen2Tokenizer.from_pretrained(path))
        if added or self.tokenizer.convert_tokens_to_ids("<|video_pad|>") != llm.video_token_id:
            raise ValueError("Use the released Lance_3B_Video tokenizer")
        self.new_token_ids["image_token_id"] = llm.video_token_id
        self.vae = _Wan(device=self.device, use_sample=False)
        self.model = _load_model(path, llm, self.vae.vae_config, self.device)
        self.model.update_tokenizer(self.tokenizer)

    @torch.no_grad()
    def process_messages(self, messages):
        dataset, visuals, modality, system = self._prepare_request(messages)
        latents = []
        for visual in visuals:
            frames = dataset.load_visual(visual, "vae_video", modality)
            if (frames.shape[1] - 1) % 4 or frames.shape[1] > 121:
                raise ValueError("Supply 4k+1 frames, at most 121 per clip, before ViT padding")
            latents.append(self.vae.vae_encode([frames])[0])
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return _pack_prefix(
                self.model, self.tokenizer, latents, messages["prompt"], system, modality, self.max_new_tokens,
            )

    @torch.no_grad()
    def generate_output(self, messages):
        prefix = self.process_messages(messages)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return _decode(self.model, self.tokenizer, prefix, self.max_new_tokens)
