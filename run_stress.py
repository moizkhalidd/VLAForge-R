"""
run_stress.py - run VLAForge ONCE per stress condition and SAVE everything.

For every frame in the test subset and every condition (clean + degradations) it
stores, in results/scores/<condition>__<view>.npz:
    path, video, label            which frame / which video / 0 real, 1 fake
    s_g                           global-branch fake prob  (outputs['clip_cls_output'][:,1])
    s_vla                         ID-aware VLA-branch fake prob (outputs['text_output'][:,1])
    prob                          the paper's final score  (0.5*s_g + 0.5*s_vla)
    feat                          128-d pooled VLA feature (input of model.classifier), float16
    quality                       7 label-free image-quality features (improve/quality.py)
Views: 'orig' (as the paper) and 'flip' (horizontal flip, for test-time augmentation).

Everything downstream (baseline tables, stress-test plots, improvements, ablations)
is computed from these files by analyze_results.py / results.ipynb WITHOUT running
the model again.

The run is RESUMABLE: a condition whose .npz exists is skipped. If your laptop
sleeps or you press Ctrl+C, just run the same command again.

Usage (Anaconda Prompt, from the VLAForge-main folder):
    conda activate vlaforge
    python run_stress.py                      # quick preset, orig + flip views
    python run_stress.py --preset full        # 2 severities per degradation
    python run_stress.py --views orig         # no flip pass (half the time)
    python run_stress.py --list               # show the conditions and exit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

# Reuse the app's degradations + preprocessing so the saved numbers match the demo.
from app.inference import (  # noqa: E402
    apply_degradation, load_model, mimic_test_sample, tensorize, to_model_size,
)
from dataset.abstract_dataset import DeepfakeAbstractBaseDataset  # noqa: E402
from improve.quality import QUALITY_NAMES, quality_features  # noqa: E402

# ---------------------------------------------------------------------------
# Stress conditions: name -> (degradation kind from app/inference.py, value) or None
# ---------------------------------------------------------------------------
PRESETS = {
    "quick": {
        "clean": None,
        "jpeg_q30": ("JPEG compression", 30),
        "down_x0.35": ("Downscale", 0.35),
        "blur_s2": ("Gaussian blur", 2.0),
        "noise_s15": ("Gaussian noise", 15),
        "bright_+60": ("Brightness", 60),
        "occl_30": ("Occlusion patch", 0.30),
    },
    "full": {
        "clean": None,
        "jpeg_q50": ("JPEG compression", 50),
        "jpeg_q20": ("JPEG compression", 20),
        "down_x0.50": ("Downscale", 0.50),
        "down_x0.25": ("Downscale", 0.25),
        "blur_s1": ("Gaussian blur", 1.0),
        "blur_s3": ("Gaussian blur", 3.0),
        "noise_s8": ("Gaussian noise", 8),
        "noise_s25": ("Gaussian noise", 25),
        "bright_+60": ("Brightness", 60),
        "bright_-60": ("Brightness", -60),
        "occl_20": ("Occlusion patch", 0.20),
        "occl_40": ("Occlusion patch", 0.40),
    },
}

DATA_ROOT = REPO_ROOT / "data"


def load_frame_list(json_path: Path):
    """[(rel_path, video_id, label)] from a DeepfakeBench-style dataset JSON (test split)."""
    data = json.load(open(json_path))
    rows = []
    for ds_name, classes in data.items():
        for cls_name, splits in classes.items():
            label = 0 if "real" in cls_name.lower() else 1
            for vid, info in splits.get("test", {}).items():
                for fr in info["frames"]:
                    rows.append((fr, f"{cls_name}/{vid}", label))
    return rows


def frame_seed(rel_path: str) -> int:
    """Stable per-frame seed so noise/occlusion are identical across runs and views."""
    return int.from_bytes(rel_path.encode()[-8:].rjust(8, b"\0"), "little") % (2**31)


class Scorer:
    """Runs VLAForge and returns both branch scores + pooled feature per image."""

    def __init__(self, bundle, batch_size: int):
        self.b = bundle
        self.bs = max(2, batch_size)  # batch of 1 breaks .squeeze() in VLAForge.forward
        self._feat = None
        bundle.model.classifier.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._feat = inputs[0].detach().float().cpu().numpy()

    @torch.no_grad()
    def __call__(self, images, names, desc=""):
        out = {"s_g": [], "s_vla": [], "prob": [], "feat": []}
        for start in tqdm(range(0, len(images), self.bs), desc=desc, unit="batch", leave=True,
                          total=(len(images) + self.bs - 1) // self.bs):
            imgs = images[start:start + self.bs]
            nms = names[start:start + self.bs]
            keep = len(imgs)
            while len(imgs) < 2:
                imgs = imgs + [imgs[-1]]
                nms = nms + [nms[-1] + "_pad"]
            samples = [mimic_test_sample(tensorize(im, self.b), self.b.cfg, n) for im, n in zip(imgs, nms)]
            dd = DeepfakeAbstractBaseDataset.collate_fn(samples)
            dd["label"] = torch.where(dd["label"] != 0, 1, 0).to(self.b.device)
            dd["image"] = dd["image"].to(self.b.device)
            for k in ("mask", "landmark"):
                if dd.get(k) is not None:
                    dd[k] = dd[k].to(self.b.device)
            pred = self.b.model(dd, inference=True)
            m = self.b.model
            m.prob, m.label, m.correct, m.total = [], [], 0, 0  # forward appends every call
            out["s_g"].append(pred["cls"][:, 1].float().cpu().numpy()[:keep])
            out["s_vla"].append(pred["text_output"][:, 1].float().cpu().numpy()[:keep])
            out["prob"].append(pred["prob"].float().cpu().numpy().reshape(-1)[:keep])
            out["feat"].append(self._feat[:keep])
        return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="dataset/dataset_json_small/Celeb-DF-v2.json",
                    help="dataset JSON with the test frames (make_subset.py writes this one)")
    ap.add_argument("--model", default="Baseline VLAForge")
    ap.add_argument("--preset", default="quick", choices=list(PRESETS))
    ap.add_argument("--only", nargs="*", default=None, help="run only these condition names")
    ap.add_argument("--views", nargs="+", default=["orig", "flip"], choices=["orig", "flip"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="results")
    ap.add_argument("--examples", type=int, default=3,
                    help="save example crops for this many real and fake videos per condition")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    conds = PRESETS[args.preset]
    if args.only:
        conds = {k: v for k, v in conds.items() if k in args.only}
    if args.list:
        for k, v in conds.items():
            print(f"{k:12s} {v}")
        return

    out_dir = REPO_ROOT / args.out
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)
    (out_dir / "examples").mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "run_log.txt", "a", encoding="utf-8")

    def say(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    rows = load_frame_list(REPO_ROOT / args.json)
    paths = [r[0] for r in rows]
    videos = np.array([r[1] for r in rows])
    labels = np.array([r[2] for r in rows], dtype=np.int64)
    say(f"subset {args.json}: {len(rows)} frames, {len(set(videos))} videos "
        f"({(labels == 0).sum()} real / {(labels == 1).sum()} fake frames)")

    todo = [(c, v) for v in args.views for c in conds  # all 'orig' first, so partial runs are usable
            if not (out_dir / "scores" / f"{c}__{v}.npz").exists()]
    if not todo:
        say("nothing to do: every condition already has a results file. Delete one to re-run it.")
        return
    say(f"to run: {len(todo)} condition-views x {len(rows)} frames = {len(todo) * len(rows)} forward passes")

    say(f"loading model '{args.model}' (takes a minute or two on CPU) ...")
    bundle = load_model(args.model)
    scorer = Scorer(bundle, args.batch)
    say(f"model loaded in {bundle.load_seconds:.1f}s on {bundle.device}")

    # clean model-size crops, loaded once (same as DeepfakeAbstractBaseDataset.load_rgb)
    say("reading frames ...")
    base = []
    for p in tqdm(paths, desc="reading frames", unit="frame"):
        bgr = cv2.imread(str(DATA_ROOT / p))
        if bgr is None:
            raise FileNotFoundError(DATA_ROOT / p)
        base.append(to_model_size(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bundle.resolution))

    ex_videos = (list(dict.fromkeys(videos[labels == 0]))[:args.examples]
                 + list(dict.fromkeys(videos[labels == 1]))[:args.examples])

    meta_path = out_dir / "meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    meta.update({"json": args.json, "model": args.model, "n_frames": len(rows),
                 "n_videos": len(set(videos)), "quality_names": QUALITY_NAMES,
                 })
    meta.setdefault("conditions", {}).update({k: (list(v) if v else None) for k, v in conds.items()})

    for i, (cond, view) in enumerate(todo, 1):
        deg = conds[cond]
        t0 = time.time()
        imgs = []
        for p, im in zip(paths, base):
            x = im if deg is None else apply_degradation(im, deg[0], deg[1], seed=frame_seed(p))
            if view == "flip":
                x = np.ascontiguousarray(x[:, ::-1])
            imgs.append(x)
        q = np.stack([quality_features(x) for x in imgs])
        say(f"[{i}/{len(todo)}] starting {cond} ({view})")
        res = scorer(imgs, paths, desc=f"[{i}/{len(todo)}] {cond} {view}")
        np.savez_compressed(out_dir / "scores" / f"{cond}__{view}.npz",
                            path=np.array(paths), video=videos, label=labels,
                            s_g=res["s_g"], s_vla=res["s_vla"], prob=res["prob"],
                            feat=res["feat"].astype(np.float16), quality=q)
        if view == "orig":  # first frame of a few videos, for the qualitative figure
            ex_dir = out_dir / "examples" / cond
            ex_dir.mkdir(exist_ok=True)
            for v in ex_videos:
                j = int(np.where(videos == v)[0][0])
                fn = f"{'real' if labels[j] == 0 else 'fake'}_{v.split('/')[-1]}.jpg"
                cv2.imwrite(str(ex_dir / fn), cv2.cvtColor(imgs[j], cv2.COLOR_RGB2BGR),
                            [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        dt = time.time() - t0
        meta.setdefault("seconds", {})[f"{cond}__{view}"] = round(dt, 1)
        json.dump(meta, open(meta_path, "w"), indent=2)
        left = (len(todo) - i) * dt
        say(f"[{i}/{len(todo)}] {cond:12s} {view:4s} done in {dt / 60:.1f} min "
            f"({dt / len(rows):.2f} s/frame) | ~{left / 60:.0f} min left")

    say("all done. Next: python analyze_results.py")


if __name__ == "__main__":
    main()
