# Stress tests + improvement

## Commands (Anaconda Prompt)

```
conda activate vlaforge
cd C:\Users\HP\Desktop\VLAForge-main

:: optional, more reliable numbers (default subset = 10 real + 10 fake videos x 8 frames)
:: python make_subset.py 25 25 8

python run_stress.py --list          :: shows the 7 conditions
python run_stress.py                 :: SLOW: runs the model once per condition, saves to results\scores
python analyze_results.py            :: seconds: tables, figures, results\report\summary.md, results\qaf_head.json
streamlit run app/app.py             :: pick "Improved VLAForge (...)" in the Model dropdown
```

To see everything in a notebook (one-time install): `pip install notebook ipykernel`, then
`jupyter notebook results.ipynb`. The notebook only reads saved files.

`run_stress.py` is resumable: if it stops, run the same command again and it continues.
It first runs every condition on the original frames, then repeats them on flipped frames
(for the TTA). After the first pass you can already run `analyze_results.py`
(use `--no-flip`). `results\run_log.txt` records what ran, when, and how long each step took.

If you change the subset (`make_subset.py`), delete the `results` folder first.

## What is saved

| Path | Content |
|---|---|
| `results/scores/<condition>__<orig|flip>.npz` | per frame: video, label, `s_g` (global branch), `s_vla` (ID-aware VLA branch), `prob` (paper score), 128-d pooled feature, 7 quality features |
| `results/report/tables/*.csv` | baseline stress table, branch analysis, alpha sweep, ablations, baseline vs improved with bootstrap CI, fusion coefficients |
| `results/report/figures/fig1..fig8.png` | figures for report/slides |
| `results/report/summary.md` | all key tables in one file |
| `results/qaf_head.json` | fitted fusion head used by the improved model in the app |

## Stress conditions (`--preset quick`, `--preset full` has 2 severities each)

clean, JPEG q=30, downscale x0.35, Gaussian blur sigma 2, Gaussian noise std 15, brightness +60,
30% occlusion patch. These are the same functions the Streamlit app uses (`app/inference.py`),
seeded per frame so every run is identical.