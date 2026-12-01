"""
Stage 3b: Re-ID & Visual Embeddings.

Extracts rich visual feature embeddings for player crops using Hugging Face's
vision foundation model (facebook/dinov2-small).

DINOv2 produces 384-dimensional feature vectors that capture overall player
appearance, kit patterns, silhouette, and color distributions while remaining
invariant to lighting variations, player orientation, and background grass.

Used for:
1. Team Classification: Unsupervised clustering of player tracklet embeddings.
2. Tracklet Stitching: Merging fragmented tracklets across brief occlusions.
"""

import logging
import numpy as np

from ai_engine.config import TeamReidConfig

logger = logging.getLogger(__name__)

# Global singleton cache for processor & model to avoid reloading weights
_DINO_PROCESSOR = None
_DINO_MODEL = None
_DINO_OV_COMPILED = None
_DEVICE = None
_DINO_MODEL_NAME = None


def _get_dino_model(model_name: str = "facebook/dinov2-small"):
    global _DINO_PROCESSOR, _DINO_MODEL, _DINO_OV_COMPILED, _DEVICE, _DINO_MODEL_NAME
    if (_DINO_OV_COMPILED is not None or _DINO_MODEL is not None) and _DINO_MODEL_NAME == model_name:
        return _DINO_PROCESSOR, _DINO_MODEL, _DINO_OV_COMPILED, _DEVICE

    _DINO_PROCESSOR, _DINO_MODEL, _DINO_OV_COMPILED, _DEVICE = None, None, None, None
    _DINO_MODEL_NAME = model_name

    try:
        from pathlib import Path
        import torch
        from transformers import AutoImageProcessor, AutoModel

        _DINO_PROCESSOR = AutoImageProcessor.from_pretrained(model_name)

        # Prefer OpenVINO on Intel GPU (50x+ faster than CPU without NVIDIA GPU)
        if not torch.cuda.is_available():
            try:
                import openvino as ov
                from ai_engine.config import MODELS_DIR

                core = ov.Core()
                ov_devices = [d.upper() for d in core.available_devices]
                ov_dev = "GPU" if any(d.startswith("GPU") for d in ov_devices) else "CPU"
                safe_name = model_name.replace("/", "_")
                ov_dir = Path(MODELS_DIR) / f"{safe_name}_openvino"
                ov_xml = ov_dir / "model.xml"

                if not ov_xml.exists():
                    pt_model = AutoModel.from_pretrained(model_name).eval()

                    class _DinoClsWrapper(torch.nn.Module):
                        def __init__(self, m):
                            super().__init__()
                            self.m = m

                        def forward(self, pixel_values):
                            return self.m(pixel_values=pixel_values).last_hidden_state[:, 0, :]

                    dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
                    ov_model = ov.convert_model(
                        _DinoClsWrapper(pt_model),
                        example_input=dummy,
                        input=[ov.PartialShape([-1, 3, 224, 224])],
                    )
                    ov_dir.mkdir(parents=True, exist_ok=True)
                    ov.save_model(ov_model, str(ov_xml))
                    del pt_model

                _DINO_OV_COMPILED = core.compile_model(str(ov_xml), ov_dev)
                _DEVICE = f"openvino:{ov_dev.lower()}"
                logger.info(f"Loaded DINOv2 model '{model_name}' via OpenVINO on {ov_dev}")
                return _DINO_PROCESSOR, None, _DINO_OV_COMPILED, _DEVICE
            except Exception as ov_err:
                logger.warning(f"OpenVINO DINOv2 acceleration unavailable ({ov_err}); falling back to PyTorch.")

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _DINO_MODEL = AutoModel.from_pretrained(model_name).to(_DEVICE)
        _DINO_MODEL.eval()
        logger.info(f"Loaded DINOv2 model '{model_name}' on {_DEVICE}")
    except Exception as e:
        logger.warning(f"Could not load Hugging Face model '{model_name}': {e}. Falling back to color signatures.")
        _DINO_PROCESSOR, _DINO_MODEL, _DINO_OV_COMPILED = None, None, None

    return _DINO_PROCESSOR, _DINO_MODEL, _DINO_OV_COMPILED, _DEVICE


class ReidEmbedder:
    """
    Extracts L2-normalized 384-d appearance embeddings from player image crops.
    """
    def __init__(self, config: TeamReidConfig | None = None, model_name: str | None = None):
        self.config = config
        configured_name = "facebook/dinov2-small"
        if config is not None:
            configured_name = config.reid_model_name
            if (
                configured_name == "facebook/dinov2-small"
                and config.hf_model_name != "facebook/dinov2-small"
            ):
                configured_name = config.hf_model_name
        self.model_name = model_name or configured_name
        self.embedding_dim = config.reid_embedding_dim if config else 384

    def embed(self, crop: np.ndarray) -> np.ndarray | None:
        """
        Extracts embedding for a single BGR image crop (np.ndarray).
        Returns an L2-normalized float32 vector of shape (384,), or None if crop is invalid.
        """
        if crop is None or crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 5:
            return None
        batch_res = self.embed_batch([crop])
        return batch_res[0] if batch_res else None

    def embed_batch(self, crops: list[np.ndarray]) -> list[np.ndarray | None]:
        """
        Extracts embeddings for a list of BGR image crops in one batched forward pass.
        Returns a list of L2-normalized float32 vectors of shape (384,) or None for invalid crops.
        """
        if not crops:
            return []

        results: list[np.ndarray | None] = [None] * len(crops)
        valid_indices = []
        valid_pil_crops = []

        import cv2
        from PIL import Image
        import torch

        for idx, crop in enumerate(crops):
            if crop is None or crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 5:
                continue
            try:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                valid_pil_crops.append(Image.fromarray(rgb))
                valid_indices.append(idx)
            except Exception:
                continue

        if not valid_pil_crops:
            return results

        if self.config is not None and not self.config.use_hf_dinov2:
            processor, model, ov_compiled, device = None, None, None, None
        else:
            processor, model, ov_compiled, device = _get_dino_model(self.model_name)

        if processor is None or (model is None and ov_compiled is None):
            # Color-histogram fallback embedding (384-dim)
            for idx, pil_img in zip(valid_indices, valid_pil_crops):
                arr = np.array(pil_img)
                # Compute 3-channel 8x8x6 color histogram (384 bins)
                hist, _ = np.histogramdd(
                    arr.reshape(-1, 3),
                    bins=(8, 8, 6),
                    range=[(0, 256), (0, 256), (0, 256)]
                )
                feat = hist.flatten().astype(np.float32)
                norm = np.linalg.norm(feat)
                results[idx] = (feat / norm) if norm > 1e-6 else feat
            return results

        try:
            batch_size = max(1, self.config.reid_batch_size if self.config else 16)
            all_feats = []
            for b_start in range(0, len(valid_pil_crops), batch_size):
                chunk = valid_pil_crops[b_start : b_start + batch_size]
                if ov_compiled is not None:
                    pixel_vals = processor(images=chunk, return_tensors="np")["pixel_values"].astype(np.float32)
                    cls_np = np.asarray(ov_compiled([pixel_vals])[0], dtype=np.float32)
                    norms = np.linalg.norm(cls_np, axis=1, keepdims=True)
                    norms = np.where(norms > 1e-6, norms, 1.0)
                    all_feats.append(cls_np / norms)
                    del pixel_vals, cls_np
                else:
                    inputs = processor(images=chunk, return_tensors="pt").to(device)
                    with torch.no_grad():
                        outputs = model(**inputs)
                        cls_tokens = outputs.last_hidden_state[:, 0, :]
                        norm_tokens = torch.nn.functional.normalize(cls_tokens, p=2, dim=1)
                        all_feats.append(norm_tokens.cpu().numpy().astype(np.float32))
                    del inputs, outputs, cls_tokens, norm_tokens

            feats = np.concatenate(all_feats, axis=0) if all_feats else np.empty((0, self.embedding_dim), dtype=np.float32)

            for i, idx in enumerate(valid_indices):
                results[idx] = feats[i]
        except Exception as e:
            logger.warning(f"DINOv2 inference error: {e}")
            for idx, pil_img in zip(valid_indices, valid_pil_crops):
                arr = np.array(pil_img)
                hist, _ = np.histogramdd(arr.reshape(-1, 3), bins=(8, 8, 6), range=[(0, 256), (0, 256), (0, 256)])
                feat = hist.flatten().astype(np.float32)
                norm = np.linalg.norm(feat)
                results[idx] = (feat / norm) if norm > 1e-6 else feat

        return results

    def update_running_average(
        self, existing: np.ndarray | None, new_embedding: np.ndarray, alpha: float = 0.3
    ) -> np.ndarray:
        """
        Exponential moving average for a tracklet's embedding vector.
        """
        if existing is None:
            return new_embedding
        blended = alpha * new_embedding + (1.0 - alpha) * existing
        norm = np.linalg.norm(blended)
        return (blended / norm) if norm > 1e-6 else blended


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Computes cosine similarity between two 1D vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)
