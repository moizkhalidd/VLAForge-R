"""
Make a SMALL copy of the Celeb-DF-v2 JSON for quick CPU tests.

Run from the VLAForge folder:
    python make_subset.py
    python make_subset.py 10 10 8      (10 real videos, 10 fake videos, 8 frames each)

Output: dataset/dataset_json_small/Celeb-DF-v2.json
Then in config/test.yaml set:
    dataset_json_folder: 'C:/Users/HP/Desktop/VLAForge-main/dataset/dataset_json_small'
"""
import json
import os
import random
import sys

n_real = int(sys.argv[1]) if len(sys.argv) > 1 else 10
n_fake = int(sys.argv[2]) if len(sys.argv) > 2 else 10
n_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 8

SRC = os.path.join("dataset", "dataset_json", "Celeb-DF-v2.json")
DST_DIR = os.path.join("dataset", "dataset_json_small")
DST = os.path.join(DST_DIR, "Celeb-DF-v2.json")

data = json.load(open(SRC))
root = data["Celeb-DF-v2"]
random.seed(0)


def pick_frames(frames, k):
    """k frames spread evenly over the video's listed frames."""
    if len(frames) <= k:
        return frames
    step = (len(frames) - 1) / (k - 1) if k > 1 else 0
    return [frames[round(i * step)] for i in range(k)]


out = {"Celeb-DF-v2": {}}
for cls, n in (("CelebDFv2_real", n_real), ("CelebDFv2_fake", n_fake)):
    vids = root[cls]["test"]
    keys = random.sample(sorted(vids), min(n, len(vids)))
    small = {
        k: {"label": vids[k]["label"], "frames": pick_frames(vids[k]["frames"], n_frames)}
        for k in keys
    }
    out["Celeb-DF-v2"][cls] = {"test": small, "val": small, "train": {}}
    print(cls, len(small), "videos,", sum(len(v["frames"]) for v in small.values()), "frames")

os.makedirs(DST_DIR, exist_ok=True)
json.dump(out, open(DST, "w"))
print("written:", DST)
