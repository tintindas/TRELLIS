from typing import *
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
from PIL import Image
import rembg
from .base import Pipeline
from . import samplers
from ..modules import sparse as sp
import os


class TrellisImageTo3DPipeline(Pipeline):
    """
    Pipeline for inferring Trellis image-to-3D models.

    Args:
        models (dict[str, nn.Module]): The models to use in the pipeline.
        sparse_structure_sampler (samplers.Sampler): The sampler for the sparse structure.
        slat_sampler (samplers.Sampler): The sampler for the structured latent.
        slat_normalization (dict): The normalization parameters for the structured latent.
        image_cond_model (str): The name of the image conditioning model.
    """

    def __init__(
        self,
        models: dict[str, nn.Module] = None,
        sparse_structure_sampler: samplers.Sampler = None,
        slat_sampler: samplers.Sampler = None,
        slat_normalization: dict = None,
        image_cond_model: str = None,
    ):
        if models is None:
            return
        super().__init__(models)
        self.sparse_structure_sampler = sparse_structure_sampler
        self.slat_sampler = slat_sampler
        self.sparse_structure_sampler_params = {}
        self.slat_sampler_params = {}
        self.slat_normalization = slat_normalization
        self.rembg_session = None
        self._init_image_cond_model(image_cond_model)

    @staticmethod
    def from_pretrained(path: str) -> "TrellisImageTo3DPipeline":
        """
        Load a pretrained model.

        Args:
            path (str): The path to the model. Can be either local path or a Hugging Face repository.
        """
        pipeline = super(
            TrellisImageTo3DPipeline, TrellisImageTo3DPipeline
        ).from_pretrained(path)
        new_pipeline = TrellisImageTo3DPipeline()
        new_pipeline.__dict__ = pipeline.__dict__
        args = pipeline._pretrained_args

        new_pipeline.sparse_structure_sampler = getattr(
            samplers, args["sparse_structure_sampler"]["name"]
        )(**args["sparse_structure_sampler"]["args"])
        new_pipeline.sparse_structure_sampler_params = args["sparse_structure_sampler"][
            "params"
        ]

        new_pipeline.slat_sampler = getattr(samplers, args["slat_sampler"]["name"])(
            **args["slat_sampler"]["args"]
        )
        new_pipeline.slat_sampler_params = args["slat_sampler"]["params"]

        new_pipeline.slat_normalization = args["slat_normalization"]

        new_pipeline._init_image_cond_model(args["image_cond_model"])

        return new_pipeline

    def _init_image_cond_model(self, name: str):
        """
        Initialize the image conditioning model.
        """
        dinov2_model = torch.hub.load("facebookresearch/dinov2", name, pretrained=True)
        dinov2_model.eval()
        self.models["image_cond_model"] = dinov2_model
        transform = transforms.Compose(
            [
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        self.image_cond_model_transform = transform

    def preprocess_image(self, input: Image.Image) -> Image.Image:
        """
        Preprocess the input image.
        """
        # if has alpha channel, use it directly; otherwise, remove background
        has_alpha = False
        if input.mode == "RGBA":
            alpha = np.array(input)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True
        if has_alpha:
            output = input
        else:
            input = input.convert("RGB")
            max_size = max(input.size)
            scale = min(1, 1024 / max_size)
            if scale < 1:
                input = input.resize(
                    (int(input.width * scale), int(input.height * scale)),
                    Image.Resampling.LANCZOS,
                )
            if getattr(self, "rembg_session", None) is None:
                self.rembg_session = rembg.new_session("u2net")
            output = rembg.remove(input, session=self.rembg_session)
        output_np = np.array(output)
        alpha = output_np[:, :, 3]
        bbox = np.argwhere(alpha > 0.8 * 255)
        bbox = (
            np.min(bbox[:, 1]),
            np.min(bbox[:, 0]),
            np.max(bbox[:, 1]),
            np.max(bbox[:, 0]),
        )
        center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        size = int(size * 1.2)
        bbox = (
            center[0] - size // 2,
            center[1] - size // 2,
            center[0] + size // 2,
            center[1] + size // 2,
        )
        output = output.crop(bbox)  # type: ignore
        output = output.resize((518, 518), Image.Resampling.LANCZOS)
        output = np.array(output).astype(np.float32) / 255
        output = output[:, :, :3] * output[:, :, 3:4]
        output = Image.fromarray((output * 255).astype(np.uint8))
        return output

    @torch.no_grad()
    def encode_image(
        self, image: Union[torch.Tensor, list[Image.Image]]
    ) -> torch.Tensor:
        """
        Encode the image.

        Args:
            image (Union[torch.Tensor, list[Image.Image]]): The image to encode

        Returns:
            torch.Tensor: The encoded features.
        """
        if isinstance(image, torch.Tensor):
            assert image.ndim == 4, "Image tensor should be batched (B, C, H, W)"
        elif isinstance(image, list):
            assert all(isinstance(i, Image.Image) for i in image), (
                "Image list should be list of PIL images"
            )
            image = [i.resize((518, 518), Image.LANCZOS) for i in image]
            image = [np.array(i.convert("RGB")).astype(np.float32) / 255 for i in image]
            image = [torch.from_numpy(i).permute(2, 0, 1).float() for i in image]
            image = torch.stack(image).to(self.device)
        else:
            raise ValueError(f"Unsupported type of image: {type(image)}")

        image = self.image_cond_model_transform(image).to(self.device)
        features = self.models["image_cond_model"](image, is_training=True)["x_prenorm"]
        patchtokens = F.layer_norm(features, features.shape[-1:])
        return patchtokens

    def get_cond(self, image: Union[torch.Tensor, list[Image.Image]]) -> dict:
        """
        Get the conditioning information for the model.

        Args:
            image (Union[torch.Tensor, list[Image.Image]]): The image prompts.

        Returns:
            dict: The conditioning information
        """
        cond = self.encode_image(image)
        neg_cond = torch.zeros_like(cond)
        return {
            "cond": cond,
            "neg_cond": neg_cond,
        }

    def sample_sparse_structure(
        self,
        cond: dict,
        num_samples: int = 1,
        sampler_params: dict = {},
    ) -> torch.Tensor:
        """
        Sample sparse structures with the given conditioning.

        Args:
            cond (dict): The conditioning information.
            num_samples (int): The number of samples to generate.
            sampler_params (dict): Additional parameters for the sampler.
        """
        # Sample occupancy latent
        flow_model = self.models["sparse_structure_flow_model"]
        reso = flow_model.resolution
        noise = torch.randn(num_samples, flow_model.in_channels, reso, reso, reso).to(
            self.device
        )
        sampler_params = {**self.sparse_structure_sampler_params, **sampler_params}
        z_s = self.sparse_structure_sampler.sample(
            flow_model, noise, **cond, **sampler_params, verbose=True
        ).samples

        # Decode occupancy latent
        decoder = self.models["sparse_structure_decoder"]
        coords = torch.argwhere(decoder(z_s) > 0)[:, [0, 2, 3, 4]].int()

        return coords

    def decode_slat(
        self,
        slat: sp.SparseTensor,
        formats: List[str] = ["mesh", "gaussian", "radiance_field"],
    ) -> dict:
        """
        Decode the structured latent.

        Args:
            slat (sp.SparseTensor): The structured latent.
            formats (List[str]): The formats to decode the structured latent to.

        Returns:
            dict: The decoded structured latent.
        """
        ret = {}
        if "mesh" in formats:
            ret["mesh"] = self.models["slat_decoder_mesh"](slat)
        if "gaussian" in formats:
            ret["gaussian"] = self.models["slat_decoder_gs"](slat)
        if "radiance_field" in formats:
            ret["radiance_field"] = self.models["slat_decoder_rf"](slat)
        return ret

    def sample_slat(
        self,
        cond: dict,
        coords: torch.Tensor,
        sampler_params: dict = {},
    ) -> sp.SparseTensor:
        """
        Sample structured latent with the given conditioning.

        Args:
            cond (dict): The conditioning information.
            coords (torch.Tensor): The coordinates of the sparse structure.
            sampler_params (dict): Additional parameters for the sampler.
        """
        # Sample structured latent
        flow_model = self.models["slat_flow_model"]
        noise = sp.SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model.in_channels).to(self.device),
            coords=coords,
        )
        sampler_params = {**self.slat_sampler_params, **sampler_params}
        slat = self.slat_sampler.sample(
            flow_model, noise, **cond, **sampler_params, verbose=True
        ).samples

        std = torch.tensor(self.slat_normalization["std"])[None].to(slat.device)
        mean = torch.tensor(self.slat_normalization["mean"])[None].to(slat.device)
        slat = slat * std + mean

        return slat

    @torch.no_grad()
    def run(
        self,
        image: Image.Image,
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: List[str] = ["mesh", "gaussian", "radiance_field"],
        preprocess_image: bool = True,
    ) -> dict:
        """
        Run the pipeline.

        Args:
            image (Image.Image): The image prompt.
            num_samples (int): The number of samples to generate.
            seed (int): The random seed.
            sparse_structure_sampler_params (dict): Additional parameters for the sparse structure sampler.
            slat_sampler_params (dict): Additional parameters for the structured latent sampler.
            formats (List[str]): The formats to decode the structured latent to.
            preprocess_image (bool): Whether to preprocess the image.
        """
        if preprocess_image:
            image = self.preprocess_image(image)
        cond = self.get_cond([image])
        torch.manual_seed(seed)
        coords = self.sample_sparse_structure(
            cond, num_samples, sparse_structure_sampler_params
        )
        slat = self.sample_slat(cond, coords, slat_sampler_params)
        return self.decode_slat(slat, formats)

    @contextmanager
    def inject_sampler_multi_image(
        self,
        sampler_name: str,
        num_images: int,
        num_steps: int,
        mode: Literal["stochastic", "multidiffusion"] = "stochastic",
    ):
        """
        Inject a sampler with multiple images as condition.

        Args:
            sampler_name (str): The name of the sampler to inject.
            num_images (int): The number of images to condition on.
            num_steps (int): The number of steps to run the sampler for.
        """
        sampler = getattr(self, sampler_name)
        setattr(sampler, f"_old_inference_model", sampler._inference_model)

        if mode == "stochastic":
            if num_images > num_steps:
                print(
                    f"\033[93mWarning: number of conditioning images is greater than number of steps for {sampler_name}. "
                    "This may lead to performance degradation.\033[0m"
                )

            cond_indices = (np.arange(num_steps) % num_images).tolist()

            def _new_inference_model(self, model, x_t, t, cond, **kwargs):
                cond_idx = cond_indices.pop(0)
                cond_i = cond[cond_idx : cond_idx + 1]
                return self._old_inference_model(model, x_t, t, cond=cond_i, **kwargs)

        elif mode == "multidiffusion":
            from .samplers import FlowEulerSampler

            def _new_inference_model(
                self,
                model,
                x_t,
                t,
                cond,
                neg_cond,
                cfg_strength,
                cfg_interval,
                **kwargs,
            ):
                if cfg_interval[0] <= t <= cfg_interval[1]:
                    preds = []
                    for i in range(len(cond)):
                        preds.append(
                            FlowEulerSampler._inference_model(
                                self, model, x_t, t, cond[i : i + 1], **kwargs
                            )
                        )
                    pred = sum(preds) / len(preds)
                    neg_pred = FlowEulerSampler._inference_model(
                        self, model, x_t, t, neg_cond, **kwargs
                    )
                    return (1 + cfg_strength) * pred - cfg_strength * neg_pred
                else:
                    preds = []
                    for i in range(len(cond)):
                        preds.append(
                            FlowEulerSampler._inference_model(
                                self, model, x_t, t, cond[i : i + 1], **kwargs
                            )
                        )
                    pred = sum(preds) / len(preds)
                    return pred

        else:
            raise ValueError(f"Unsupported mode: {mode}")

        sampler._inference_model = _new_inference_model.__get__(sampler, type(sampler))

        yield

        sampler._inference_model = sampler._old_inference_model
        delattr(sampler, f"_old_inference_model")

    @torch.no_grad()
    def run_multi_image(
        self,
        images: List[Image.Image],
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: List[str] = ["mesh", "gaussian", "radiance_field"],
        preprocess_image: bool = True,
        mode: Literal["stochastic", "multidiffusion"] = "stochastic",
    ) -> dict:
        """
        Run the pipeline with multiple images as condition

        Args:
            images (List[Image.Image]): The multi-view images of the assets
            num_samples (int): The number of samples to generate.
            sparse_structure_sampler_params (dict): Additional parameters for the sparse structure sampler.
            slat_sampler_params (dict): Additional parameters for the structured latent sampler.
            preprocess_image (bool): Whether to preprocess the image.
        """
        if preprocess_image:
            images = [self.preprocess_image(image) for image in images]
        cond = self.get_cond(images)
        cond["neg_cond"] = cond["neg_cond"][:1]
        torch.manual_seed(seed)
        ss_steps = {
            **self.sparse_structure_sampler_params,
            **sparse_structure_sampler_params,
        }.get("steps")
        with self.inject_sampler_multi_image(
            "sparse_structure_sampler", len(images), ss_steps, mode=mode
        ):
            coords = self.sample_sparse_structure(
                cond, num_samples, sparse_structure_sampler_params
            )
        slat_steps = {**self.slat_sampler_params, **slat_sampler_params}.get("steps")
        with self.inject_sampler_multi_image(
            "slat_sampler", len(images), slat_steps, mode=mode
        ):
            slat = self.sample_slat(cond, coords, slat_sampler_params)
        return self.decode_slat(slat, formats)

    @torch.no_grad()
    def run_image_with_renders(
        self,
        real_image: Image.Image,
        render_images: List[Image.Image],
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: List[str] = ["mesh", "gaussian", "radiance_field"],
        preprocess_image: bool = True,
        mode: Literal["stochastic", "multidiffusion"] = "stochastic",
    ) -> dict:
        """
        Run the pipeline using a real image and auxiliary render images.
        The sparse structure is conditioned on all images (real + renders),
        while the SLAT stage is conditioned only on the real image.

        Args:
            real_image (Image.Image): The real image.
            render_images (List[Image.Image]): Auxiliary renders / views.
            num_samples (int): Number of samples to generate.
            seed (int): Random seed.
            sparse_structure_sampler_params (dict): Extra params for sparse-structure sampler.
            slat_sampler_params (dict): Extra params for SLAT sampler.
            formats (List[str]): Decoding targets ('mesh', 'gaussian', 'radiance_field').
            preprocess_image (bool): Whether to preprocess inputs first.
            mode (Literal['stochastic','multidiffusion']): Multi-image fusion mode for the
                sparse-structure sampler only.

        Returns:
            dict: Decoded outputs keyed by each requested format.
        """
        # --- Preprocess ---
        if preprocess_image:
            real_proc = self.preprocess_image(real_image)
            renders_proc = [self.preprocess_image(img) for img in render_images]
        else:
            real_proc = real_image
            renders_proc = render_images

        # --- Build conditions ---
        # For sparse structure: use all images
        all_images = [real_proc] + list(renders_proc)
        cond_sparse = self.get_cond(all_images)
        cond_sparse["neg_cond"] = cond_sparse["neg_cond"][
            :1
        ]  # keep a single negative cond

        # For SLAT: use only the real image
        cond_real = self.get_cond([real_proc])
        cond_real["neg_cond"] = cond_real["neg_cond"][:1]

        # --- Sample ---
        torch.manual_seed(seed)

        # Sparse structure with multi-image injection
        ss_steps = {
            **self.sparse_structure_sampler_params,
            **sparse_structure_sampler_params,
        }.get("steps")
        with self.inject_sampler_multi_image(
            "sparse_structure_sampler", len(all_images), ss_steps, mode=mode
        ):
            coords = self.sample_sparse_structure(
                cond_sparse, num_samples, sparse_structure_sampler_params
            )

        # SLAT with only the real image (no multi-image injection needed)
        slat = self.sample_slat(cond_real, coords, slat_sampler_params)

        # --- Decode ---
        return self.decode_slat(slat, formats)

    def _global_mean_pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        tokens: [B, T, C]  -> returns [B, C]
        Mean-pools over token dimension T.
        """
        return tokens.mean(dim=1)

    def _ensure_gate(self, C: int, D: int = 128):
        if not hasattr(self, "_gate_align"):
            # import only once
            from alignment_modules.gate_align import (
                GateAlign,
            )
            self._gate_align = GateAlign(C=C, D=D).to(self.device)
            # load checkpoint
            ckpt_path = "alignment_modules/gatealign_tau0.15_lr0.001.pth"
            ckpt = torch.load(ckpt_path, map_location=self.device)
            state = ckpt.get("model_state_dict", ckpt)
            missing, unexpected = self._gate_align.load_state_dict(state, strict=False)

    @torch.no_grad()
    def run_image_with_renders_gated(
        self,
        real_image: Image.Image,
        render_images: list[Image.Image],
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: list[str] = ["mesh", "gaussian", "radiance_field"],
        preprocess_image: bool = True,
        mode: Literal["stochastic", "multidiffusion"] = "stochastic",
        gate_D: int = 128,  # dimension inside GateAlign
    ):
        """
        Gate the real photo and multiple renders to form the conditioning for the sparse-structure sampler.
        SLAT still conditions only on the real photo.
        """

        # --- Preprocess ---
        if preprocess_image:
            real_proc = self.preprocess_image(real_image)
            renders_proc = [self.preprocess_image(img) for img in render_images]
        else:
            real_proc = real_image
            renders_proc = render_images

        # --- Encode to patch tokens ---
        # real_tokens: [1, T, C]
        real_tokens = self.encode_image([real_proc])  # [B=1, T, C]
        # render_tokens: [V, T, C]
        render_tokens = self.encode_image(renders_proc)  # [B=V, T, C]

        # --- Global pooled features for GateAlign ---
        fx = self._global_mean_pool_tokens(real_tokens)  # [1, C]
        fr = self._global_mean_pool_tokens(render_tokens).unsqueeze(0)  # [1, V, C]

        # --- Gate ---
        C = fx.shape[-1]
        self._ensure_gate(C, D=gate_D)
        zx, zr, w = self._gate_align(fx, fr)  # zx:[1,D], zr:[1,D], w:[1,V]

        # --- Use w to fuse render token sequences (keep tokens, not just globals) ---
        # render_tokens: [V, T, C] ; w: [1, V] -> [V] to broadcast
        wv = w[0]  # [V]
        # Weighted sum across V to get a single render token sequence [T, C]
        render_tokens_weighted = (render_tokens * wv[:, None, None]).sum(
            dim=0
        )  # [T, C]

        # --- Build cond for sparse structure: two "views": real + gated-renders ---
        # Shape samplers expect is a batch of token sequences: [N_views, T, C]
        cond_sparse_tokens = torch.stack(
            [real_tokens[0], render_tokens_weighted], dim=0
        )  # [2, T, C]

        # Neg cond: keep one dummy (shape follows your existing code)
        neg_cond_sparse = torch.zeros_like(cond_sparse_tokens[:1])

        cond_sparse = {
            "cond": cond_sparse_tokens,
            "neg_cond": neg_cond_sparse,
        }

        # --- SLAT: only the real image, as before ---
        cond_real = {
            "cond": real_tokens,  # [1, T, C]
            "neg_cond": torch.zeros_like(real_tokens[:1]),
        }

        # --- Sample ---
        torch.manual_seed(seed)

        # Sparse structure: inject multi-image fusion over the 2 "views" we built
        ss_steps = {
            **self.sparse_structure_sampler_params,
            **sparse_structure_sampler_params,
        }.get("steps")
        with self.inject_sampler_multi_image(
            "sparse_structure_sampler", num_images=2, num_steps=ss_steps, mode=mode
        ):
            coords = self.sample_sparse_structure(
                cond_sparse, num_samples, sparse_structure_sampler_params
            )

        # SLAT (no multi-image injection; only real cond)
        slat = self.sample_slat(cond_real, coords, slat_sampler_params)

        # --- Decode ---
        return self.decode_slat(slat, formats)

    def _ensure_attn_align(
        self,
        C: int,
        D: int = 128,
        heads: int = 4,
        attn_tau: float = 1.0,
        attn_dropout: float = 0.0,
    ):
        """Load or initialize AttnAlignTokens with pretrained weights."""
        try:
            from alignment_modules.attn_align import AttnAlignTokens
        except ImportError:
            # fallback if defined inline
            from __main__ import AttnAlignTokens

        needs_init = (
            not hasattr(self, "_attn_align")
            or not isinstance(self._attn_align, AttnAlignTokens)
            or getattr(self._attn_align.hx[0], "normalized_shape", (C,)) != (C,)
        )

        if needs_init:
            print(f"[init] Building AttnAlignTokens (C={C}, D={D}, heads={heads})")
            self._attn_align = AttnAlignTokens(
                C=C, D=D, heads=heads, attn_tau=attn_tau, attn_dropout=attn_dropout
            ).to(self.device)

            # --- Load pretrained weights ---
            ckpt_path = "alignment_modules/attn_tokens_heads2_tau0.15.pth"
            if os.path.isfile(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=self.device)
                state = ckpt.get("model_state_dict", ckpt)
                missing, unexpected = self._attn_align.load_state_dict(state, strict=False)
                print(f"[ok] Loaded AttnAlignTokens weights from {ckpt_path}")
                if len(missing) > 0:
                    print(f"[warn] Missing keys: {missing}")
                if len(unexpected) > 0:
                    print(f"[warn] Unexpected keys: {unexpected}")
            else:
                print(f"[warn] No attn align checkpoint found at {ckpt_path}")

    @torch.no_grad()
    def run_image_with_renders_attn(
        self,
        real_image: Image.Image,
        render_images: list[Image.Image],
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: list[str] = ["mesh", "gaussian", "radiance_field"],
        preprocess_image: bool = True,
        mode: Literal["stochastic", "multidiffusion"] = "stochastic",
        # attention aligner hyperparams:
        attn_D: int = 128,
        attn_heads: int = 2,
        attn_tau: float = 1.0,
        attn_dropout: float = 0.0,
    ):
        """
        Same flow as run_image_with_renders_gated, but computes per-view weights
        via AttnAlignTokens over patch tokens.
        """
        # --- Preprocess ---
        if preprocess_image:
            real_proc = self.preprocess_image(real_image)
            renders_proc = [self.preprocess_image(img) for img in render_images]
        else:
            real_proc = real_image
            renders_proc = render_images

        if len(renders_proc) == 0:
            raise ValueError("run_image_with_renders_attn requires at least one render image.")

        # --- Encode to patch tokens ---
        # real_tokens: [1, T_x, C]
        real_tokens = self.encode_image([real_proc])                # [1, T_x, C]
        # render_tokens: [V, T_r, C]
        render_tokens = self.encode_image(renders_proc)             # [V, T_r, C]

        # Align token length (simple cropping to common T; swap to pad+mask if desired)
        T = min(real_tokens.shape[1], render_tokens.shape[1])
        real_tokens = real_tokens[:, :T, :]
        render_tokens = render_tokens[:, :T, :]

        # --- Attention-based alignment over views ---
        C = real_tokens.shape[-1]
        self._ensure_attn_align(C=C, D=attn_D, heads=attn_heads, attn_tau=attn_tau, attn_dropout=attn_dropout)

        # Shapes expected by AttnAlignTokens: tx:[B,T,C], tr:[B,V,T,C]
        tx = real_tokens                                           # [1, T, C]
        tr = render_tokens.unsqueeze(0)                            # [1, V, T, C]
        self._attn_align.eval()
        zx, zr, w, aux = self._attn_align(tx, tr)                  # w: [1, V]

        # --- Fuse render token sequences using attention weights ---
        wv = (w[0] / w[0].sum()).clamp_min(0)                      # [V]
        render_tokens_weighted = (render_tokens * wv[:, None, None]).sum(dim=0)  # [T, C]

        # --- Build cond for sparse structure: two views (real + fused renders) ---
        cond_sparse_tokens = torch.stack([real_tokens[0], render_tokens_weighted], dim=0)  # [2, T, C]
        neg_cond_sparse = torch.zeros_like(cond_sparse_tokens[:1])

        cond_sparse = {
            "cond": cond_sparse_tokens,
            "neg_cond": neg_cond_sparse,
        }

        # --- SLAT: only the real image (as in the gated version) ---
        cond_real = {
            "cond": real_tokens,                                   # [1, T, C]
            "neg_cond": torch.zeros_like(real_tokens[:1]),
        }

        # --- Sample ---
        torch.manual_seed(seed)

        # Sparse structure with multi-image injection over the 2 fused views
        ss_steps = {**self.sparse_structure_sampler_params, **sparse_structure_sampler_params}.get("steps")
        with self.inject_sampler_multi_image(
            "sparse_structure_sampler", num_images=2, num_steps=ss_steps, mode=mode
        ):
            coords = self.sample_sparse_structure(
                cond_sparse, num_samples, sparse_structure_sampler_params
            )

        # SLAT on real-only cond (no multi-image injection)
        slat = self.sample_slat(cond_real, coords, slat_sampler_params)

        # --- Decode ---
        outputs = self.decode_slat(slat, formats)

        # Diagnostics (optional but handy)
        outputs.setdefault("align_debug", {})
        outputs["align_debug"].update({
            "attn_entropy": float(aux["H"].item()) if isinstance(aux.get("H", None), torch.Tensor) else float(aux["H"]),
            "view_weights": wv.detach().cpu().tolist(),
        })
        return outputs

    @contextmanager
    def inject_sampler_multi_image_weighted(
        self,
        sampler_name: str,
        weights: torch.Tensor,         # [N_views] on self.device
        num_steps: int,
        mode: Literal["stochastic", "multidiffusion"] = "multidiffusion",
    ):
        sampler = getattr(self, sampler_name)
        setattr(sampler, "_old_inference_model", sampler._inference_model)

        w = (weights / (weights.sum() + 1e-8)).detach()

        if mode == "multidiffusion":
            from .samplers import FlowEulerSampler

            def _new_inference_model(self_s, model, x_t, t, cond, neg_cond, cfg_strength, cfg_interval, **kwargs):
                # --- enforce tensor semantics for cond ---
                assert torch.is_tensor(cond), "cond must be a tensor batch [N_views, ...], not a list"
                cond_len = cond.shape[0]
                assert cond_len == w.numel(), f"views ({cond_len}) != weights ({w.numel()})"

                preds = []
                for i in range(cond_len):
                    ci = cond[i:i+1]                   # [1, T, C] per view
                    pi = FlowEulerSampler._inference_model(self_s, model, x_t, t, ci, **kwargs)  # tensor
                    preds.append(pi)

                # preds: list of tensors with shape [B, C, ...]
                stacked = torch.stack(preds, dim=0)    # [N_views, B, C, ...]
                expand = (stacked.ndim - 1) * [1]      # -> [N_views, 1, 1, ...]
                w_view = w.to(stacked.device, stacked.dtype).view(-1, *expand)
                pred = (stacked * w_view).sum(dim=0)   # [B, C, ...]  matches x_t shape

                if cfg_interval[0] <= t <= cfg_interval[1]:
                    neg_pred = FlowEulerSampler._inference_model(self_s, model, x_t, t, neg_cond, **kwargs)
                    out = (1 + cfg_strength) * pred - cfg_strength * neg_pred
                else:
                    out = pred

                # one-time assertion to catch the exact mismatch your trace shows
                if getattr(self_s, "_shape_checked", False) is False:
                    # Log once
                    print(f"[weighted] x_t.shape={tuple(x_t.shape)}  out.shape={tuple(out.shape)}  N_views={cond_len}")
                    self_s._shape_checked = True
                assert out.shape == x_t.shape, f"blended pred shape {tuple(out.shape)} != x_t shape {tuple(x_t.shape)}"
                return out

        elif mode == "stochastic":
            def _new_inference_model(self_s, model, x_t, t, cond, **kwargs):
                assert torch.is_tensor(cond), "cond must be a tensor batch [N_views, ...], not a list"
                cond_len = cond.shape[0]
                assert cond_len == w.numel(), f"views ({cond_len}) != weights ({w.numel()})"
                idx = torch.multinomial(w, 1).item()
                ci = cond[idx:idx+1]
                out = self_s._old_inference_model(model, x_t, t, cond=ci, **kwargs)
                if getattr(self_s, "_shape_checked", False) is False:
                    print(f"[weighted-stoch] x_t.shape={tuple(x_t.shape)}  out.shape={tuple(out.shape)}  picked={idx}/{cond_len}")
                    self_s._shape_checked = True
                assert out.shape == x_t.shape, f"pred shape {tuple(out.shape)} != x_t shape {tuple(x_t.shape)}"
                return out
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        sampler._inference_model = _new_inference_model.__get__(sampler, type(sampler))
        try:
            yield
        finally:
            sampler._inference_model = sampler._old_inference_model
            delattr(sampler, "_old_inference_model")
            if hasattr(sampler, "_shape_checked"):
                delattr(sampler, "_shape_checked")

    @torch.no_grad()
    def run_image_with_renders_gated_weighted(
        self,
        real_image: Image.Image,
        render_images: list[Image.Image],
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: list[str] = ["mesh", "gaussian", "radiance_field"],
        preprocess_image: bool = True,
        mode: Literal["stochastic", "multidiffusion"] = "multidiffusion",
        gate_D: int = 128,
    ):
        # --- Preprocess ---
        if preprocess_image:
            real_proc = self.preprocess_image(real_image)
            renders_proc = [self.preprocess_image(img) for img in render_images]
        else:
            real_proc = real_image
            renders_proc = render_images

        # --- Encode tokens ---
        real_tokens   = self.encode_image([real_proc])     # [1, T, C]
        render_tokens = self.encode_image(renders_proc)    # [V, T, C]
        T = min(real_tokens.shape[1], render_tokens.shape[1])
        real_tokens   = real_tokens[:, :T, :]
        render_tokens = render_tokens[:, :T, :]

        # --- Compute gate weights w:[V] (same as your gated method) ---
        fx = self._global_mean_pool_tokens(real_tokens)           # [1, C]
        fr = self._global_mean_pool_tokens(render_tokens).unsqueeze(0)  # [1, V, C]
        C = fx.shape[-1]
        self._ensure_gate(C, D=gate_D)           
        _, _, w = self._gate_align(fx, fr)                        # [1, V]
        w = (w[0] / (w[0].sum() + 1e-8)).clamp_min(0)  

        # --- Build sparse cond: PER-VIEW tokens so views == weights ---
        # views: [ real , render_0 , ... , render_{V-1} ]  -> [V+1, T, C]
        views = [real_tokens[0]] + [render_tokens[i] for i in range(render_tokens.shape[0])]
        cond_sparse_tokens = torch.stack(views, dim=0)                                     # [V+1, T, C]
        cond_sparse = {"cond": cond_sparse_tokens, "neg_cond": cond_sparse_tokens[:1].zero_()}

        # --- Build weights for V+1 views (prepend real image slot) ---
        REAL_WEIGHT = torch.tensor([1.0], device=w.device, dtype=w.dtype)                  # tuneable
        w_all = torch.cat([REAL_WEIGHT, w], dim=0)                                         # [V+1]
        w_all = w_all / (w_all.sum() + 1e-8)

        # SLAT on real only
        cond_real = {"cond": real_tokens, "neg_cond": real_tokens[:1].zero_()}

        # --- Sample ---
        torch.manual_seed(seed)
        ss_steps = {**self.sparse_structure_sampler_params, **sparse_structure_sampler_params}.get("steps")
        with self.inject_sampler_multi_image_weighted("sparse_structure_sampler", w_all.to(self.device), ss_steps, mode=mode):
            coords = self.sample_sparse_structure(cond_sparse, num_samples, sparse_structure_sampler_params)

        slat = self.sample_slat(cond_real, coords, slat_sampler_params)
        return self.decode_slat(slat, formats)


    @torch.no_grad()
    def run_image_with_renders_attn_weighted(
        self,
        real_image: Image.Image,
        render_images: list[Image.Image],
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: list[str] = ["mesh", "gaussian", "radiance_field"],
        preprocess_image: bool = True,
        mode: Literal["stochastic", "multidiffusion"] = "multidiffusion",
        attn_D: int = 128,
        attn_heads: int = 4,
        attn_tau: float = 1.0,
        attn_dropout: float = 0.0,
    ):
        # --- Preprocess ---
        if preprocess_image:
            real_proc = self.preprocess_image(real_image)
            renders_proc = [self.preprocess_image(img) for img in render_images]
        else:
            real_proc = real_image
            renders_proc = render_images

        # --- Encode tokens ---
        real_tokens   = self.encode_image([real_proc])      # [1, T, C]
        render_tokens = self.encode_image(renders_proc)     # [V, T, C]
        T = min(real_tokens.shape[1], render_tokens.shape[1])
        real_tokens   = real_tokens[:, :T, :]
        render_tokens = render_tokens[:, :T, :]

        # --- Compute attention weights w:[V] ---
        C = real_tokens.shape[-1]
        self._ensure_attn_align(C=C, D=attn_D, heads=attn_heads, attn_tau=attn_tau, attn_dropout=attn_dropout)
        _, _, w, _ = self._attn_align(real_tokens, render_tokens.unsqueeze(0))     # w:[1,V]
        w = (w[0] / (w[0].sum() + 1e-8)).clamp_min(0)                              # [V]

        # --- Build sparse cond: PER-VIEW tokens so views == weights ---
        # views: [ real , render_0 , ... , render_{V-1} ]  -> [V+1, T, C]
        views = [real_tokens[0]] + [render_tokens[i] for i in range(render_tokens.shape[0])]
        cond_sparse_tokens = torch.stack(views, dim=0)                                     # [V+1, T, C]
        cond_sparse = {"cond": cond_sparse_tokens, "neg_cond": cond_sparse_tokens[:1].zero_()}

        # --- Build weights for V+1 views (prepend real image slot) ---
        REAL_WEIGHT = torch.tensor([1.0], device=w.device, dtype=w.dtype)                  # tuneable
        w_all = torch.cat([REAL_WEIGHT, w], dim=0)                                         # [V+1]
        w_all = w_all / (w_all.sum() + 1e-8)

        # SLAT on real only
        cond_real = {"cond": real_tokens, "neg_cond": real_tokens[:1].zero_()}

        # --- Sample ---
        torch.manual_seed(seed)
        ss_steps = {**self.sparse_structure_sampler_params, **sparse_structure_sampler_params}.get("steps")
        with self.inject_sampler_multi_image_weighted("sparse_structure_sampler", w_all.to(self.device), ss_steps, mode=mode):
            coords = self.sample_sparse_structure(cond_sparse, num_samples, sparse_structure_sampler_params)

        slat = self.sample_slat(cond_real, coords, slat_sampler_params)
        return self.decode_slat(slat, formats)
