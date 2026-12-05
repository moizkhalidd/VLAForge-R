# VLAForge-R: Making a Deepfake Video Detector Hold Up on Real-World Video

**Computer Vision, Fall 2026 · FAST-NUCES Islamabad**
Muhammad Moiz Khalid (i232552) · Abdur Rehman Tariq (i232506)

---

## What this project is about

Deepfake detectors are usually tested on clean, high-quality benchmark frames. Real videos are rarely that clean. They get re-compressed when they are uploaded, they get blurry, they are filmed in bad light, and sometimes a hand covers part of the face.

We took **VLAForge** (CVPR 2026), a state-of-the-art detector built on CLIP, and asked a simple question: *what happens to it when the video is damaged?*

The answer: it loses up to **10.5 AUROC points**. When we looked inside the model, we found out why. VLAForge mixes two internal opinions 50/50:

- a **global score** that looks at the face as a whole, and
- a **vision–language (VLA) score** that compares small patches of the face with text prompts.

Under blur and compression, the VLA score breaks down much faster than the global score, but it still gets half the vote.

So we built **VLAForge-R**, a small add-on that fixes this **without retraining anything**:

1. **Branch-aware fusion:** the weight between the two opinions is re-chosen using clean videos only, so the decision leans on the branch that stays reliable.
2. **Temporal smoothing:** each frame's score is averaged with its neighbouring frames. A fake video is fake in every frame, while blur and noise cause one-off mistakes, so averaging cancels many of them.

The original network weights are never touched, and the whole thing runs on a laptop CPU.

## Results

Frame-level AUROC on our Celeb-DF-v2 test subset (higher is better):

| Condition | Baseline VLAForge | **VLAForge-R** |
|---|---|---|
| Clean | 0.895 | **0.921** |
| JPEG (quality 30) | 0.792 | **0.826** |
| Downscale (×0.35) | 0.831 | **0.872** |
| Gaussian blur (σ = 2) | 0.790 | **0.844** |
| Gaussian noise (σ = 15) | 0.804 | **0.832** |
| Brightness (+60) | 0.884 | **0.900** |
| Occlusion (30%) | 0.843 | **0.927** |
| **Average under stress** | 0.824 | **0.867** |

VLAForge-R improves AUROC and equal error rate in all seven conditions, and lifts video-level AUROC on clean data from 0.93 to 0.95. The full analysis, ablations and figures are in the report (`report/VLAForge_Report.pdf`).

---

## Getting started

### 1. Environment

```bash
conda env create -f environment.yml
conda activate vlaforge
```

> `environment.yml` names the environment `FA`. We renamed ours to `vlaforge`; use whichever name you created.
> To open the notebook you also need `pip install notebook ipykernel` (one time only).

### 2. Model weights and data

- **Weights:** download the released VLAForge checkpoint from [Google Drive](https://drive.google.com/file/d/1_PhtirGA_vMZWqnpZHGHHinT6QKF1d4L/view?usp=sharing) and place it in the project folder as `VLAForge.pth`.
- **Celeb-DF-v2:** download it from the [official repository](https://github.com/yuezunli/celeb-deepfakeforensics) and extract the face-cropped frames to `data/Celeb-DF-v2/`. The frame lists are already in `dataset/dataset_json/`.
- **SDFVD** (optional, for the demo): raw videos used to try the full pipeline on unseen data. We keep them in `data/self scrapped data/SDFVD/`.

### 3. Run it

Everything runs from the Anaconda Prompt inside the project folder:

```bash
cd C:\Users\HP\Desktop\VLAForge-main

python test_cpu.py                  # quick clean test on CPU (prints AUROC)
python run_stress.py --views orig   # stress tests (slow, about 1h40m on a laptop CPU)
python analyze_results.py           # builds all tables and figures in seconds
streamlit run app/app.py            # interactive demo
```

A few things worth knowing:

- **`run_stress.py` only needs to run once.** It saves every frame's scores to `results/scores/`, and everything afterwards (tables, figures, the improvement itself) is computed from those saved files.
- **It resumes where it left off.** If it stops (laptop sleeps, Ctrl+C), run the same command again and it skips the finished conditions.
- **Want a different test set?** `python make_subset.py 10 10 8` picks a new random subset (10 real, 10 fake, 8 frames each). Delete the `results` folder afterwards so old scores are not mixed in.

### 4. Look at the results

- `results.ipynb`: every figure and table from the report in one notebook. It never runs the model, so you can re-run it as often as you like.
- `results/report/summary.md`: all key tables in plain text.
- `report/VLAForge_Report.pdf`: the full write-up.

### 5. The demo app

`streamlit run app/app.py` opens a web page where you can:

1. upload a video;
2. choose **Baseline VLAForge** or **Improved VLAForge (re-weighted fusion + temporal smoothing)**;
3. optionally turn on a stress test (blur, JPEG, noise, brightness, occlusion, downscale) with a slider for strength.

The app samples frames, finds the face in each one, scores them and shows a verdict with a per-frame timeline. A nice way to see the problem and the fix is to run the same clip with noise or blur on both models.

---

## How the project is organised

```
VLAForge-main/
├── model/                VLAForge itself: CLIP backbone, ForgePerceiver, both scoring heads
├── open_clip/            OpenCLIP library (provides the text tokenizer), keep it
├── dataset/              data loader, augmentations and frame lists
├── trainer/              training/testing loop and metrics (AUROC, EER, accuracy)
├── config/               test.yaml and train.yaml settings
├── app/                  Streamlit demo: face detection, stress tests, baseline vs VLAForge-R
├── improve/              our improvement: fusion re-weighting, temporal smoothing, analysis
├── results/              saved scores, generated tables and figures
├── report/               the IEEE-format report (LaTeX source + PDF)
├── test_cpu.py           clean test on CPU
├── make_subset.py        builds a smaller test subset
├── run_stress.py         runs the stress tests and saves scores
├── analyze_results.py    turns saved scores into tables, figures and the VLAForge-R settings
├── results.ipynb         notebook with the report's figures and tables
├── train.py / test.py    original GPU training and testing scripts
└── VLAForge.pth          model weights (download separately)
```

## Our changes, compared with the original release

- Runs fully on a **CPU** (we had no GPU).
- The model now returns **both branch scores separately**, which is what made the failure analysis possible.
- A **stress-test layer** with six repeatable corruptions, and a resumable runner that caches every result.
- A **video front end** for raw clips: frame sampling, Haar-cascade face detection and square face crops.
- **VLAForge-R** (branch-aware fusion + temporal smoothing), available as a second model in the app.
- An **interactive demo app** to compare both models on any video.

What we did **not** change: the network weights. VLAForge-R only changes how the model's two outputs are combined.

## What we learned along the way

We first tried to *learn* a fusion model on top of VLAForge: a small classifier that looked at both scores plus measurements of image quality (blur, noise, compression). With only 20 test videos it memorised them and did clearly worse than the baseline. The simple version, with one calibrated weight and a fixed three-frame window, transferred much better. When data is scarce, fewer moving parts win.

## Limitations

- The quantitative results come from a 20-video subset of Celeb-DF-v2, chosen so the stress tests could run on a CPU.
- Each corruption is tested at one strength.

Both would be the first things to extend with more compute.

---

## Credits
Datasets: [Celeb-DF-v2](https://github.com/yuezunli/celeb-deepfakeforensics), [FaceForensics++](https://github.com/ondyari/FaceForensics) (used to train the released model), and SDFVD (Mendeley Data, doi: 10.17632/bcmkfgct2s.1). The text tokenizer comes from [OpenCLIP](https://github.com/mlfoundations/open_clip).
