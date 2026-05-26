from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from torchvision.transforms import ToTensor

from bbps.device import resolve_torch_device
from bbps.generators.base import GeneratorAdapter


@dataclass
class ParamShape:
    key: str
    shape: tuple[int, ...]
    start: int
    end: int


class Sd15DiffusersGenerator(GeneratorAdapter):
    """
    Diffusion patch generator with fast inference defaults:
    - SD1.5 + LCM-LoRA, or
    - SD-Turbo
    Hybrid parameterization:
    - latent tensor
    - single-token embedding delta (1 x hidden_size)
    """

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.device = resolve_torch_device(str(cfg["device"]))
        self.patch_size = int(cfg["patch_size"])
        self.num_steps = int(cfg["num_inference_steps"])
        self.guidance_scale = float(cfg["guidance_scale"])
        self.prompt_template = str(cfg["prompt_template"])
        self.optimized_token = str(cfg["optimized_token"])
        self.model_mode = str(cfg["model_mode"])
        self.torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.to_tensor = ToTensor()

        self.pipe = self._build_pipeline()
        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder
        self.hidden_size = int(self.text_encoder.config.hidden_size)

        self.latent_h = max(8, self.patch_size // 8)
        self.latent_w = max(8, self.patch_size // 8)

        self._token_position = self._resolve_token_position()
        self._param_shapes = self._build_param_shapes()

    def _build_pipeline(self):
        try:
            from diffusers import LCMScheduler, StableDiffusionPipeline
        except ImportError as exc:
            raise ImportError(
                "diffusers is required. Install with `pip install -r requirements.txt`."
            ) from exc

        if self.model_mode == "sd_turbo":
            model_id = self.cfg.get("sd_turbo_model_id", "stabilityai/sd-turbo")
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
                requires_safety_checker=False,
            )
            pipe.safety_checker = None
            pipe.requires_safety_checker = False
            pipe = pipe.to(self.device)
            return pipe

        # Default: SD1.5 + LCM-LoRA
        base_model_id = self.cfg.get("sd15_base_model_id", "runwayml/stable-diffusion-v1-5")
        lcm_lora_id = self.cfg.get("lcm_lora_id", "latent-consistency/lcm-lora-sdv1-5")
        pipe = StableDiffusionPipeline.from_pretrained(
            base_model_id,
            torch_dtype=self.torch_dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.safety_checker = None
        pipe.requires_safety_checker = False
        pipe.load_lora_weights(lcm_lora_id)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(self.device)
        return pipe

    def _resolve_token_position(self) -> int:
        prompt = self.prompt_template.format(token=self.optimized_token)
        tokenized = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        input_ids = tokenized.input_ids[0]
        token_id = self.tokenizer.convert_tokens_to_ids(self.optimized_token)
        matches = (input_ids == token_id).nonzero(as_tuple=True)[0]
        if len(matches) > 0:
            return int(matches[0].item())
        # fallback: pick middle non-special position
        return min(10, int(self.tokenizer.model_max_length // 2))

    def _build_param_shapes(self) -> list[ParamShape]:
        shapes: list[ParamShape] = []
        cursor = 0
        latent_shape = (1, 4, self.latent_h, self.latent_w)
        latent_size = int(torch.tensor(latent_shape).prod().item())
        shapes.append(ParamShape("latent", latent_shape, cursor, cursor + latent_size))
        cursor += latent_size

        token_shape = (self.hidden_size,)
        token_size = int(torch.tensor(token_shape).prod().item())
        shapes.append(ParamShape("token_delta", token_shape, cursor, cursor + token_size))
        return shapes

    def init_params(self) -> dict[str, torch.Tensor]:
        return {
            "latent": torch.randn((1, 4, self.latent_h, self.latent_w), device=self.device),
            "token_delta": torch.zeros((self.hidden_size,), device=self.device),
        }

    def flatten_params(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [params["latent"].reshape(-1), params["token_delta"].reshape(-1)]
        return torch.cat(parts, dim=0)

    def unflatten_params(self, vector: torch.Tensor) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for shape in self._param_shapes:
            flat = vector[shape.start : shape.end]
            out[shape.key] = flat.reshape(shape.shape)
        return out

    def _prompt_embeds(self, token_delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prompt = self.prompt_template.format(token=self.optimized_token)
        tokenized = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        input_ids = tokenized.input_ids.to(self.device)
        attention_mask = tokenized.attention_mask.to(self.device)

        embedding_layer = self.text_encoder.get_input_embeddings()
        token_id = int(input_ids[0, self._token_position].item())
        original_embedding = embedding_layer.weight[token_id].detach().clone()

        # CLIPTextModel forward signatures differ across transformers versions.
        # Apply the token delta directly to the embedding table for one pass, then restore.
        with torch.no_grad():
            embedding_layer.weight[token_id].add_(token_delta.to(embedding_layer.weight.dtype))
        try:
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        finally:
            with torch.no_grad():
                embedding_layer.weight[token_id].copy_(original_embedding)
        prompt_embeds = text_out.last_hidden_state

        # Standard empty negative prompt
        negative = self.tokenizer(
            "",
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        neg_ids = negative.input_ids.to(self.device)
        neg_mask = negative.attention_mask.to(self.device)
        neg_out = self.text_encoder(input_ids=neg_ids, attention_mask=neg_mask)
        negative_prompt_embeds = neg_out.last_hidden_state
        return prompt_embeds, negative_prompt_embeds

    def render_patch(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        latent = params["latent"].to(self.device).to(self.torch_dtype)
        token_delta = params["token_delta"].to(self.device).to(self.torch_dtype)
        prompt_embeds, negative_prompt_embeds = self._prompt_embeds(token_delta)

        with torch.no_grad():
            result = self.pipe(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                latents=latent,
                num_inference_steps=self.num_steps,
                guidance_scale=self.guidance_scale,
                output_type="pil",
            )
        image: Image.Image = result.images[0].resize((self.patch_size, self.patch_size))
        patch = self.to_tensor(image).to(self.device)
        return patch.clamp(0.0, 1.0)

    def render_patch_batch(self, params_batch: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        if not params_batch:
            return torch.empty((0, 3, self.patch_size, self.patch_size), device=self.device)

        latents = []
        prompt_embeds = []
        negative_prompt_embeds = []
        for params in params_batch:
            latent = params["latent"].to(self.device).to(self.torch_dtype)
            token_delta = params["token_delta"].to(self.device).to(self.torch_dtype)
            pe, ne = self._prompt_embeds(token_delta)
            latents.append(latent)
            prompt_embeds.append(pe)
            negative_prompt_embeds.append(ne)

        latents_batch = torch.cat(latents, dim=0)
        prompt_embeds_batch = torch.cat(prompt_embeds, dim=0)
        negative_prompt_embeds_batch = torch.cat(negative_prompt_embeds, dim=0)

        with torch.no_grad():
            result = self.pipe(
                prompt_embeds=prompt_embeds_batch,
                negative_prompt_embeds=negative_prompt_embeds_batch,
                latents=latents_batch,
                num_inference_steps=self.num_steps,
                guidance_scale=self.guidance_scale,
                output_type="pil",
            )

        patches = []
        for image in result.images:
            resized: Image.Image = image.resize((self.patch_size, self.patch_size))
            patches.append(self.to_tensor(resized).to(self.device))
        return torch.stack(patches, dim=0).clamp(0.0, 1.0)

    def regularization(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        token_delta = params["token_delta"]
        return torch.norm(token_delta, p=2)
