"""
inference.py
Model loading, frame sampling, face cropping, preprocessing, prediction and
stress-test degradations for the VLAForge Streamlit demo.

This module does not import Streamlit, so it can also run from the command line
(from the repo root):
    python app/inference.py --parity data/Celeb-DF-v2/YouTube-real/frames/00170/000.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from torchvision import transforms as T

# ---------------------------------------------------------------------------
# Repo setup: the original code expects to run from the repo root
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# Repo modules use root-relative imports ("from loss import ...") and may use
# root-relative file paths, exactly like test_cpu.py run from the root.
os.chdir(REPO_ROOT)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Frames per forward pass. Must be >= 2: VLAForge.forward calls .squeeze() on
# the CLIP head output, so a batch of ONE collapses to shape [2] and the next
# softmax(dim=1) crashes. Odd remainders are padded with a copy (see predict).
BATCH_SIZE = 2

# Square face crop side = CROP_SCALE x detected Haar box side.
# Measured on 13 Celeb-DF v2 training-style frames: ratio 1.38 to 1.77, median 1.61.
CROP_SCALE = 1.6

# ---------------------------------------------------------------------------
# Model registry. Add the improved model here later; the UI lists every key.
# ---------------------------------------------------------------------------
MODELS: Dict[str, dict] = {
    "Baseline VLAForge": {
        "builder": "vlaforge",
        "config": "config/test.yaml",
        "weights": "VLAForge.pth",
        "description": "CVPR 2026 baseline. CLIP ViT-L/14 + ForgePerceiver, trained on FaceForensics++ (c23).",
    },
    "Improved VLAForge (re-weighted fusion + temporal smoothing)": {
        "builder": "vlaforge",
        "config": "config/test.yaml",
        "weights": "VLAForge.pth",  # same frozen weights: only how the outputs are combined changes
        "improved_head": "results/improved_head.json",  # written by analyze_results.py
        "description": "Same frozen VLAForge. Branch fusion weight re-tuned on clean data and each "
                       "frame's score smoothed with its neighbouring frames (see improve/).",
    },
    # Example for later (same architecture, new weights):
    # "Improved VLAForge": {
    #     "builder": "vlaforge",
    #     "config": "config/test.yaml",
    #     "weights": "weights/VLAForge_improved.pth",
    #     "description": "Fine-tuned with degradation augmentation.",
    # },
}
DEFAULT_MODEL = "Baseline VLAForge"

# Used only when a key is missing from the YAML config.
CONFIG_DEFAULTS = {
    "resolution": 256,
    "mean": [0.48145466, 0.4578275, 0.40821073],
    "std": [0.26862954, 0.26130258, 0.27577711],
    "clip_model_name": "ViT-L/14",
    "vit_name": "vit_tiny_patch16_224",
    "num_quires": 128,
    "fusion_map": {0: 0, 1: 1, 2: 8, 3: 15},
    "mlp_dim": 256,
    "mlp_out_dim": 128,
    "head_num": 16,
    "with_mask": False,
    "with_landmark": False,
    "with_xray": False,
    "with_patch_labels": False,
}


def load_config(rel_path: str) -> Tuple[dict, bool]:
    """Read the repo YAML config and fill any missing keys with defaults."""
    path = REPO_ROOT / rel_path
    cfg: dict = {}
    found = path.exists()
    if found:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    for key, value in CONFIG_DEFAULTS.items():
        cfg.setdefault(key, value)
    return cfg, found


def _build_vlaforge(cfg: dict, device: str) -> torch.nn.Module:
    from model.VLAForge import VLAForge  # repo import, needs REPO_ROOT on sys.path

    return VLAForge(
        clip_name=cfg["clip_model_name"],
        adapter_vit_name=cfg["vit_name"],
        num_quires=cfg["num_quires"],
        fusion_map=cfg["fusion_map"],
        mlp_dim=cfg["mlp_dim"],
        mlp_out_dim=cfg["mlp_out_dim"],
        head_num=cfg["head_num"],
        device=device,
    )


# Architecture name -> builder. A new architecture gets a new entry here.
BUILDERS: Dict[str, Callable[[dict, str], torch.nn.Module]] = {"vlaforge": _build_vlaforge}


@dataclass
class ModelBundle:
    name: str
    model: torch.nn.Module
    cfg: dict
    device: str
    resolution: int
    normalize: T.Normalize
    load_seconds: float
    config_found: bool
    head: Optional[dict] = None  # quality-aware fusion head (improved model only)


def load_model(name: str = DEFAULT_MODEL, device: str = DEVICE) -> ModelBundle:
    """Build the model and load weights the same way test_cpu.py does."""
    spec = MODELS[name]
    t0 = time.time()
    cfg, found = load_config(spec["config"])
    weights = REPO_ROOT / spec["weights"]
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    head = None
    if spec.get("improved_head"):
        head = {"alpha": 1.0, "window": 1, "tta_flip": False}  # values found by analyze_results.py
        head_path = REPO_ROOT / spec["improved_head"]
        if head_path.exists():
            with open(head_path, "r", encoding="utf-8") as f:
                head.update(json.load(f))
    # Baseline and improved share the SAME network: build/load it once (ViT-L/14 is ~1.7 GB of RAM).
    key = (spec["builder"], spec["config"], str(weights), device)
    model = _NET_CACHE.get(key)
    if model is None:
        model = BUILDERS[spec["builder"]](cfg, device)
        ckpt = torch.load(str(weights), map_location=device)
        model.load_state_dict(ckpt, strict=True)
        model.to(device)
        model.eval()
        _NET_CACHE[key] = model
    return ModelBundle(
        name=name,
        model=model,
        cfg=cfg,
        device=device,
        resolution=int(cfg["resolution"]),
        normalize=T.Normalize(mean=cfg["mean"], std=cfg["std"]),
        load_seconds=time.time() - t0,
        config_found=found,
        head=head,
    )


_NET_CACHE: Dict[tuple, torch.nn.Module] = {}


# ---------------------------------------------------------------------------
# Video sampling
# ---------------------------------------------------------------------------
@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int
    fps_estimated: bool = False

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def even_indices(total: int, n: int) -> List[int]:
    """n frame indices spread evenly, each at the centre of its segment."""
    if total <= n:
        return list(range(total))
    return [int((k + 0.5) * total / n) for k in range(n)]


def _sequential_sample(video_path: str, n: int) -> Tuple[List[Tuple[int, np.ndarray]], int]:
    """Fallback when seeking or the frame count is unreliable: count, then pick."""
    cap = cv2.VideoCapture(str(video_path))
    count = 0
    while cap.grab():
        count += 1
    cap.release()
    targets = set(even_indices(count, n))
    cap = cv2.VideoCapture(str(video_path))
    frames, i = [], 0
    while True:
        if not cap.grab():
            break
        if i in targets:
            ok, fr = cap.retrieve()
            if ok and fr is not None:
                frames.append((i, fr))
        i += 1
    cap.release()
    return frames, count


def sample_frames(video_path: str, n: int) -> Tuple[List[Tuple[int, np.ndarray]], VideoInfo]:
    """Return [(frame_index, frame_bgr), ...] for n evenly spaced frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not open this video. Try converting it to an H.264 .mp4.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_est = not (fps and math.isfinite(fps) and fps > 1e-3)
    if fps_est:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames: List[Tuple[int, np.ndarray]] = []
    if total > 0:
        for idx in even_indices(total, n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append((idx, fr))
    cap.release()

    if total <= 0 or len(frames) < min(n, total):
        frames, total = _sequential_sample(video_path, n)

    if frames and (width == 0 or height == 0):
        height, width = frames[0][1].shape[:2]
    return frames, VideoInfo(fps=float(fps), frame_count=total, width=width, height=height, fps_estimated=fps_est)


# ---------------------------------------------------------------------------
# Face detection and cropping (OpenCV Haar cascades: no extra installs)
# ---------------------------------------------------------------------------
def crop_square(img: np.ndarray, cx: float, cy: float, side: int) -> np.ndarray:
    """Square crop centred at (cx, cy); pads with black where it leaves the image."""
    h, w = img.shape[:2]
    side = max(1, int(side))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + side, y0 + side
    pl, pt, pr, pb = max(0, -x0), max(0, -y0), max(0, x1 - w), max(0, y1 - h)
    if pl or pt or pr or pb:
        img = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
        x0, y0 = x0 + pl, y0 + pt
    return img[y0:y0 + side, x0:x0 + side].copy()


def letterbox_square(img: np.ndarray) -> np.ndarray:
    """Whole frame padded to a square (keeps the aspect ratio)."""
    h, w = img.shape[:2]
    return crop_square(img, w / 2, h / 2, max(h, w))


class FaceCropper:
    def __init__(self, scale: float = CROP_SCALE, max_side: int = 640):
        base = cv2.data.haarcascades
        self.frontal = cv2.CascadeClassifier(os.path.join(base, "haarcascade_frontalface_default.xml"))
        self.profile = cv2.CascadeClassifier(os.path.join(base, "haarcascade_profileface.xml"))
        if self.frontal.empty():
            raise RuntimeError("OpenCV Haar cascade files not found (cv2.data.haarcascades).")
        self.scale = scale
        self.max_side = max_side

    @staticmethod
    def _run(det, gray, min_side, flip):
        img = cv2.flip(gray, 1) if flip else gray
        found = det.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
        boxes = []
        for (x, y, bw, bh) in (found if len(found) else []):
            if flip:
                x = img.shape[1] - x - bw
            boxes.append((float(x), float(y), float(bw), float(bh)))
        return boxes

    def detect(self, frame_bgr: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        """Largest face box (x, y, w, h) in original pixel coordinates, or None."""
        h, w = frame_bgr.shape[:2]
        s = min(1.0, self.max_side / float(max(h, w)))
        small = frame_bgr if s >= 1.0 else cv2.resize(
            frame_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        min_side = max(24, int(0.06 * min(gray.shape)))
        boxes = self._run(self.frontal, gray, min_side, flip=False)
        if not boxes and not self.profile.empty():  # profile cascade only sees one side, so try both
            boxes = self._run(self.profile, gray, min_side, False) + self._run(self.profile, gray, min_side, True)
        if not boxes:
            return None
        x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3])
        return x / s, y / s, bw / s, bh / s

    def crop(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
        """(RGB crop, face_found). Falls back to the letterboxed full frame."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        box = self.detect(frame_bgr)
        if box is None:
            return letterbox_square(rgb), False
        x, y, bw, bh = box
        side = int(round(max(bw, bh) * self.scale))
        return crop_square(rgb, x + bw / 2, y + bh / 2, side), True


# ---------------------------------------------------------------------------
# Stress-test degradations (applied at model resolution, before tensor conversion)
# ---------------------------------------------------------------------------
DEGRADATIONS: Dict[str, dict] = {
    "JPEG compression": dict(label="JPEG quality (lower is stronger)", min=5, max=95, default=30, step=5, fmt="JPEG q={:.0f}"),
    "Downscale": dict(label="Resolution scale (lower is stronger)", min=0.10, max=0.90, default=0.35, step=0.05, fmt="Downscale x{:.2f}"),
    "Gaussian blur": dict(label="Blur sigma (px)", min=0.5, max=6.0, default=2.0, step=0.5, fmt="Blur sigma {:.1f}"),
    "Gaussian noise": dict(label="Noise std (0 to 255 scale)", min=2, max=50, default=15, step=1, fmt="Noise std {:.0f}"),
    "Brightness": dict(label="Brightness shift", min=-100, max=100, default=60, step=5, fmt="Brightness {:+.0f}"),
    "Occlusion patch": dict(label="Patch size (fraction of crop side)", min=0.10, max=0.60, default=0.30, step=0.05, fmt="Occlusion {:.0%}"),
}


def degradation_label(deg: Optional[Tuple[str, float]]) -> str:
    return "Clean" if deg is None else DEGRADATIONS[deg[0]]["fmt"].format(deg[1])


def apply_degradation(img: np.ndarray, kind: str, value: float, seed: int = 0) -> np.ndarray:
    """Degrade an RGB uint8 image. Seeded so clean vs degraded runs are comparable."""
    if kind == "JPEG compression":
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(value)])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if kind == "Downscale":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(8, int(round(w * value))), max(8, int(round(h * value)))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "Gaussian blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(value))
    rng = np.random.default_rng(seed)
    if kind == "Gaussian noise":
        noisy = img.astype(np.float32) + rng.normal(0.0, float(value), img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "Brightness":
        return np.clip(img.astype(np.int16) + int(value), 0, 255).astype(np.uint8)
    if kind == "Occlusion patch":
        out = img.copy()
        h, w = out.shape[:2]
        side = max(4, int(round(value * min(h, w))))
        x = int(rng.integers(0, w - side + 1))
        y = int(rng.integers(0, h - side + 1))
        out[y:y + side, x:x + side] = 40
        return out
    raise ValueError(f"Unknown degradation: {kind}")


# ---------------------------------------------------------------------------
# Preprocessing: mirrors DeepfakeAbstractBaseDataset.load_rgb + to_tensor + normalize
# ---------------------------------------------------------------------------
_TO_TENSOR = T.ToTensor()


def to_model_size(img_rgb: np.ndarray, resolution: int) -> np.ndarray:
    """cv2.resize to (res, res) with INTER_CUBIC, as load_rgb does (always called)."""
    img = cv2.resize(img_rgb, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
    return np.array(img, dtype=np.uint8)


def tensorize(img_rgb: np.ndarray, bundle: ModelBundle) -> torch.Tensor:
    """ToTensor (HWC uint8 -> CHW float in [0, 1]) then Normalize with config mean/std."""
    return bundle.normalize(_TO_TENSOR(img_rgb))


def mimic_test_sample(img_t: torch.Tensor, cfg: dict, name: str) -> tuple:
    """
    Build the same 9-tuple that DeepfakeAbstractBaseDataset.__getitem__ returns in
    test mode for a REAL frame whose mask/landmark files do not exist.
    Dtypes follow the dataset code (np.zeros defaults to float64).
    """
    res = int(cfg["resolution"])
    landmark = torch.from_numpy(np.zeros((81, 2))) if cfg.get("with_landmark") else None
    mask = torch.from_numpy(np.zeros((res, res, 1))) if cfg.get("with_mask") else None
    xray = torch.zeros((1, res, res), dtype=torch.float64) if cfg.get("with_xray") else None
    if cfg.get("with_patch_labels"):
        n16, n14 = (res // 16) ** 2, (224 // 14) ** 2
        patch = torch.zeros(n16, dtype=torch.long)
        clip_patch = torch.zeros(n14, dtype=torch.long)
        if_boundary = torch.zeros(n16, dtype=torch.long)
    else:
        patch = clip_patch = if_boundary = None
    return (img_t, 0, landmark, mask, xray, patch, clip_patch, if_boundary, name)


def _move_like_test_script(data_dict: dict, device: str) -> dict:
    """Same device moves and label mapping as test_one_dataset in test_cpu.py."""
    data_dict["label"] = torch.where(data_dict["label"] != 0, 1, 0).to(device)
    data_dict["image"] = data_dict["image"].to(device)
    if data_dict.get("mask") is not None:
        data_dict["mask"] = data_dict["mask"].to(device)
    if data_dict.get("landmark") is not None:
        data_dict["landmark"] = data_dict["landmark"].to(device)
    return data_dict


def _reset_eval_buffers(model: torch.nn.Module) -> None:
    """forward(inference=True) appends to model.prob/label every call; clear them."""
    for attr, empty in (("prob", []), ("label", []), ("correct", 0), ("total", 0)):
        if hasattr(model, attr):
            setattr(model, attr, empty)


@torch.no_grad()
def run_batch(bundle: ModelBundle, samples: List[tuple]) -> List[float]:
    """Collate with the repo's own collate_fn, run the model, return fake probs."""
    from dataset.abstract_dataset import DeepfakeAbstractBaseDataset

    data_dict = DeepfakeAbstractBaseDataset.collate_fn(samples)
    data_dict = _move_like_test_script(data_dict, bundle.device)
    try:
        out = bundle.model(data_dict, inference=True)
    finally:
        _reset_eval_buffers(bundle.model)
    return out["prob"].detach().float().cpu().numpy().reshape(-1).tolist()


@torch.no_grad()
def run_batch_branches(bundle: ModelBundle, samples: List[tuple]) -> Tuple[np.ndarray, np.ndarray]:
    """Like run_batch, but returns the two branch probabilities (s_g, s_vla) separately."""
    from dataset.abstract_dataset import DeepfakeAbstractBaseDataset

    data_dict = DeepfakeAbstractBaseDataset.collate_fn(samples)
    data_dict = _move_like_test_script(data_dict, bundle.device)
    try:
        out = bundle.model(data_dict, inference=True)
    finally:
        _reset_eval_buffers(bundle.model)
    return (out["cls"][:, 1].detach().float().cpu().numpy(),
            out["text_output"][:, 1].detach().float().cpu().numpy())


def _branches(bundle: ModelBundle, images: List[np.ndarray], names: List[str],
              progress: Optional[Callable[[int, int], None]], offset: int, total: int):
    s_g, s_v = [], []
    for start in range(0, len(images), BATCH_SIZE):
        chunk_t = [tensorize(im, bundle) for im in images[start:start + BATCH_SIZE]]
        chunk_n = list(names[start:start + BATCH_SIZE])
        keep = len(chunk_t)
        while len(chunk_t) < BATCH_SIZE:
            chunk_t.append(chunk_t[-1])
            chunk_n.append(chunk_n[-1] + "_pad")
        samples = [mimic_test_sample(t, bundle.cfg, n) for t, n in zip(chunk_t, chunk_n)]
        g, v = run_batch_branches(bundle, samples)
        s_g.extend(g[:keep]); s_v.extend(v[:keep])
        if progress:
            progress(offset + min(start + BATCH_SIZE, len(images)), total)
    return np.array(s_g), np.array(s_v)


def predict_improved(bundle: ModelBundle, images: List[np.ndarray], names: List[str],
                     progress: Optional[Callable[[int, int], None]] = None) -> List[float]:
    """Per-frame score with the re-tuned branch weight (Eq. 14 with alpha from improved_head.json).
    Temporal smoothing across a video's frames is applied in analyze_video."""
    h = bundle.head
    n = len(images)
    tta = bool(h.get("tta_flip", False))
    total = 2 * n if tta else n
    g, v = _branches(bundle, images, names, progress, 0, total)
    if tta:
        flipped = [np.ascontiguousarray(im[:, ::-1]) for im in images]
        g2, v2 = _branches(bundle, flipped, [x + "_flip" for x in names], progress, n, total)
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
        g = sig(0.5 * (_logit(g) + _logit(g2)))
        v = sig(0.5 * (_logit(v) + _logit(v2)))
    a = float(h.get("alpha", 1.0))
    return (a * np.asarray(g) + (1 - a) * np.asarray(v)).tolist()


def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def predict(bundle: ModelBundle, images: List[np.ndarray], names: Optional[List[str]] = None,
            progress: Optional[Callable[[int, int], None]] = None) -> List[float]:
    """Fake probability per model-size RGB image."""
    if bundle.head is not None:
        return predict_improved(bundle, images, names or [f"img_{i}" for i in range(len(images))], progress)
    names = names or [f"img_{i}" for i in range(len(images))]
    tensors = [tensorize(img, bundle) for img in images]
    total, probs = len(tensors), []
    for start in range(0, total, BATCH_SIZE):
        chunk_t = tensors[start:start + BATCH_SIZE]
        chunk_n = list(names[start:start + BATCH_SIZE])
        keep = len(chunk_t)
        while len(chunk_t) < BATCH_SIZE:  # pad, see BATCH_SIZE note
            chunk_t.append(chunk_t[-1])
            chunk_n.append(chunk_n[-1] + "_pad")
        samples = [mimic_test_sample(t, bundle.cfg, n) for t, n in zip(chunk_t, chunk_n)]
        probs.extend(run_batch(bundle, samples)[:keep])
        if progress:
            progress(min(start + BATCH_SIZE, total), total)
    return probs


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
@dataclass
class FrameResult:
    index: int
    time_s: float
    image: np.ndarray  # model-size RGB crop that was scored (after any degradation)
    face_found: bool
    prob: float = float("nan")


@dataclass
class AnalysisResult:
    frames: List[FrameResult]
    info: VideoInfo
    model_name: str
    n_requested: int
    degradation: Optional[Tuple[str, float]]
    total_seconds: float
    sec_per_frame: float


def analyze_video(video_path: str, bundle: ModelBundle, cropper: FaceCropper, n_frames: int,
                  degradation: Optional[Tuple[str, float]] = None,
                  progress: Optional[Callable[[float, str], None]] = None) -> AnalysisResult:
    def report(frac: float, text: str) -> None:
        if progress:
            progress(frac, text)

    t0 = time.time()
    report(0.0, "Reading video")
    sampled, info = sample_frames(video_path, n_frames)
    if not sampled:
        raise ValueError("No frames could be read from this video.")

    report(0.05, f"Locating faces in {len(sampled)} frames")
    frames, images = [], []
    for idx, bgr in sampled:
        crop, found = cropper.crop(bgr)
        img = to_model_size(crop, bundle.resolution)
        if degradation is not None:
            img = apply_degradation(img, degradation[0], degradation[1], seed=idx)
        images.append(img)
        frames.append(FrameResult(index=idx, time_s=idx / info.fps, image=img, face_found=found))

    report(0.1, f"Scoring frames 0/{len(images)}")
    t_inf = time.time()
    probs = predict(
        bundle, images, names=[f"frame_{f.index}" for f in frames],
        progress=lambda done, total: report(0.1 + 0.9 * done / total, f"Scoring frames {done}/{total}"),
    )
    if bundle.head is not None and int(bundle.head.get("window", 0)) > 0:
        from improve.analysis import smooth_list
        probs = smooth_list(probs, int(bundle.head["window"]))  # frames are in time order
    infer_s = time.time() - t_inf
    for f, p in zip(frames, probs):
        f.prob = float(p)

    return AnalysisResult(
        frames=frames, info=info, model_name=bundle.name, n_requested=n_frames,
        degradation=degradation, total_seconds=time.time() - t0,
        sec_per_frame=infer_s / max(1, len(frames)),
    )


# ---------------------------------------------------------------------------
# Parity check against the repo's own data pipeline
# ---------------------------------------------------------------------------
def parity_check(image_paths: List[str], model_name: str = DEFAULT_MODEL, label: Optional[int] = None) -> None:
    """
    For each dataset frame (already a face crop), compare:
      ref       the repo's DeepfakeAbstractBaseDataset.__getitem__ + collate_fn
                (real mask/landmark files used if they exist), i.e. what test_cpu.py feeds
      app_raw   this app's preprocessing on the same frame, no face detection
      app_crop  full app path (Haar detection + re-crop of the already-cropped frame)
    Expect pixel diff 0 and |ref - app_raw| < 1e-3. app_crop drifts a bit (different framing).
    """
    from dataset.abstract_dataset import DeepfakeAbstractBaseDataset as DS

    print(f"Loading {model_name} on {DEVICE} ...")
    bundle = load_model(model_name)
    cropper = FaceCropper()
    data_root = (REPO_ROOT / "data").resolve()
    rows = []
    for raw in image_paths:
        p = Path(raw)
        p = (p if p.is_absolute() else REPO_ROOT / p).resolve()
        if not p.exists():
            print(f"[skip] not found: {p}")
            continue
        try:
            rel = p.relative_to(data_root).as_posix()
        except ValueError:
            print(f"[skip] must be inside {data_root}: {p}")
            continue
        lab = label if label is not None else (0 if "real" in rel.lower() else 1)

        # 1) Reference through the repo's dataset code (skip __init__, it needs the dataset JSON)
        ds = DS.__new__(DS)
        ds.config, ds.mode = bundle.cfg, "test"
        ds.data_dict = {"image": [rel], "label": [lab]}
        try:
            sample = ds[0]
        except RecursionError:
            print("[skip] dataset __getitem__ could not load the frame (its root_file path is hardcoded)")
            continue
        ref = run_batch(bundle, [sample, sample])[0]

        # 2) App preprocessing, no detection
        bgr = cv2.imread(str(p))
        img = to_model_size(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bundle.resolution)
        pix_diff = float((tensorize(img, bundle) - sample[0]).abs().max())
        app_raw = predict(bundle, [img])[0]

        # 3) Full app path
        crop, found = cropper.crop(bgr)
        app_crop = predict(bundle, [to_model_size(crop, bundle.resolution)])[0]
        rows.append((rel, lab, pix_diff, ref, app_raw, app_crop, found))

    print("\nframe | label | max pixel diff | ref | app_raw | app_crop | face found")
    for rel, lab, pd_, ref, a_raw, a_crop, found in rows:
        print(f"{rel} | {lab} | {pd_:.2e} | {ref:.4f} | {a_raw:.4f} | {a_crop:.4f} | {found}")
    print("\nPass: pixel diff ~0 and |ref - app_raw| < 1e-3.")
    print("If pixel diff is 0 but ref != app_raw, the model reads mask/landmark at inference (the app passes zeros).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="VLAForge app parity check")
    ap.add_argument("--parity", nargs="+", required=True, help="frame image(s) under data/")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODELS))
    ap.add_argument("--label", type=int, choices=[0, 1], default=None, help="default: 0 if 'real' in path else 1")
    args = ap.parse_args()
    parity_check(args.parity, args.model, args.label)