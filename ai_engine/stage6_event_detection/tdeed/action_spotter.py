import os
import sys
from pathlib import Path
import torch
import numpy as np

# Ensure tdeed package directory is in sys.path for internal imports
TDEED_DIR = Path(__file__).resolve().parent
if str(TDEED_DIR) not in sys.path:
    sys.path.insert(0, str(TDEED_DIR))

from model.model import TDEEDModel
from util.io import load_json
from util.dataset import load_classes
from util.eval import inference
from dataset.frame import ActionSpotInferenceDataset
from torch.utils.data import DataLoader

# Default paths
BASE_DIR = TDEED_DIR.parent.parent.parent
FINETUNED_WEIGHTS = BASE_DIR / "ai_engine" / "models" / "finetuned" / "tdeed_ball_finetuned_epoch5.pt"
PRETRAINED_WEIGHTS = BASE_DIR / "ai_engine" / "models" / "tdeed_ball_action_spotter.pt"

env_weights = os.environ.get("TDEED_WEIGHTS_PATH")
if env_weights:
    DEFAULT_WEIGHTS = Path(env_weights)
elif FINETUNED_WEIGHTS.is_file():
    DEFAULT_WEIGHTS = FINETUNED_WEIGHTS
else:
    DEFAULT_WEIGHTS = PRETRAINED_WEIGHTS

DEFAULT_CONFIG = BASE_DIR / "ai_engine" / "models" / "tdeed_ball_action_spotter.json"


class TDEEDActionSpotter:
    """
    Production wrapper for T-DEED Ball Action Spotting model.
    Spots 12 football event classes (Pass, Drive, Header, High Pass, Out, Cross,
    Throw In, Shot, Ball-Player Block, Tackle, Free Kick, Goal).
    """

    def __init__(self, weights_path=DEFAULT_WEIGHTS, config_path=DEFAULT_CONFIG, device="cpu"):
        self.device = torch.device(device)
        self.config_path = Path(config_path)
        self.weights_path = Path(weights_path)

        cfg = load_json(str(self.config_path))
        class Args: pass
        self.args = Args()
        for k, v in cfg.items():
            setattr(self.args, k, v)
        if getattr(self.args, "crop_dim", 0) <= 0:
            self.args.crop_dim = None
        self.args.seed = 1
        self.args.acc_grad_iter = 1
        self.args.save_dir = "checkpoints"
        self.args.model = "SoccerNetBall_challenge1"

        # Load classes
        self.classes = load_classes(str(TDEED_DIR / "data" / self.args.dataset / "class.txt"))
        pretrain_classes = load_classes(str(TDEED_DIR / "data" / self.args.pretrain["dataset"] / "class.txt"))

        # Instantiate model — pass torch.device so seq.device comparison works correctly
        self.model = TDEEDModel(device=self.device, args=self.args)
        n_classes = [len(self.classes) + 1, len(pretrain_classes) + 1]
        self.model._model.update_pred_head(n_classes)
        self.model._num_classes = sum(n_classes)

        # Load trained weights
        ckpt = torch.load(str(self.weights_path), map_location=self.device)
        self.model.load(ckpt)
        self.model._model.to(self.device)
        self.model._model.eval()

        if self.device.type == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 4))
            self._try_enable_openvino_gpu()
        elif self.device.type == "xpu":
            # Disable CUDA AMP for XPU — patch predict to use use_amp=False
            import functools
            original_predict = self.model.predict
            self.model.predict = functools.partial(original_predict, use_amp=False)

    def _try_enable_openvino_gpu(self):
        """Compile & cache T-DEED for OpenVINO Intel GPU (lossless: cos_sim=1.000000, ~1.7x faster)."""
        try:
            import openvino as ov
            from model.model import process_double_head, process_prediction

            core = ov.Core()
            if not any(d.upper().startswith("GPU") for d in core.available_devices):
                return

            clip_len = int(self.args.clip_len)
            ov_dir = BASE_DIR / "ai_engine" / "models" / f"{self.weights_path.stem}_openvino"
            ov_xml = ov_dir / "model.xml"

            if not ov_xml.exists():
                class _TdeedOVWrapper(torch.nn.Module):
                    def __init__(self, net):
                        super().__init__()
                        self.net = net

                    def forward(self, seq):
                        pred, _ = self.net(seq, inference=True, augment_inference=False)
                        im_feat = pred["im_feat"][0] if isinstance(pred["im_feat"], list) else pred["im_feat"]
                        displ_feat = pred["displ_feat"][0] if isinstance(pred["displ_feat"], list) else pred["displ_feat"]
                        return im_feat, displ_feat

                dummy = torch.zeros((1, clip_len, 3, 224, 398), dtype=torch.float32)
                ov_model = ov.convert_model(
                    _TdeedOVWrapper(self.model._model).eval(),
                    example_input=dummy,
                    input=[ov.PartialShape([-1, clip_len, 3, 224, 398])],
                )
                ov_dir.mkdir(parents=True, exist_ok=True)
                ov.save_model(ov_model, str(ov_xml))

            compiled = core.compile_model(str(ov_xml), "GPU")
            original_predict = self.model.predict
            double_head = bool(self.model._model._double_head)
            num_classes_plus_1 = int(self.model._args.num_classes) + 1

            def _ov_predict(seq, use_amp=False, augment_inference=False):
                if augment_inference:
                    return original_predict(seq, use_amp=False, augment_inference=True)
                if isinstance(seq, torch.Tensor):
                    arr = seq.detach().cpu().numpy().astype(np.float32)
                else:
                    arr = np.asarray(seq, dtype=np.float32)
                if arr.ndim == 4:
                    arr = arr[None, ...]
                if arr.shape[1:] != (clip_len, 3, 224, 398):
                    return original_predict(seq, use_amp=False, augment_inference=False)
                ov_res = compiled([arr])
                pred_t = torch.from_numpy(np.asarray(ov_res[0]))
                pred_d = torch.from_numpy(np.asarray(ov_res[1]))
                if double_head:
                    pred_t = process_double_head(pred_t, pred_d, num_classes=num_classes_plus_1)
                else:
                    pred_t = process_prediction(pred_t, pred_d)
                pred_cls = torch.argmax(pred_t, axis=2)
                return pred_cls.cpu().numpy(), pred_t.cpu().numpy()

            self.model.predict = _ov_predict
        except Exception:
            pass

    def spot_events(self, video_path, threshold=0.25, frame_width=398, frame_height=224, stride=2):
        """
        Runs action spotting on a video file and returns a list of detected events:
        [{'frame': int, 'label': str, 'confidence': float}]
        """
        dataset = ActionSpotInferenceDataset(
            str(video_path),
            clip_len=self.args.clip_len,
            overlap_len=self.args.clip_len // 2,
            stride=stride,
            dataset=self.args.dataset,
            size=(frame_width, frame_height),
        )

        loader = DataLoader(
            dataset,
            batch_size=getattr(self.args, "batch_size", 1),
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
        )

        # Run inference – store results in a user-writable directory
        output_dir = Path("user_inference_output")
        output_dir.mkdir(parents=True, exist_ok=True)
        pred_dict = inference(self.model, loader, self.classes, threshold=threshold)

        if pred_dict and isinstance(pred_dict, dict) and "events" in pred_dict:
            predictions = []
            for event in pred_dict["events"]:
                predictions.append({
                    "frame": int(event["frame"]) * stride,
                    "label": event["label"],
                    "confidence": float(event["score"]),
                })
            return predictions

        results_path = output_dir / "results_inference.json"
        if results_path.exists():
            data = load_json(str(results_path))
            predictions = data.get("predictions", []) if isinstance(data, dict) else data
            return predictions
        return []
