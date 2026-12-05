# VLAForge stress test and improvement - results

Subset: `dataset/dataset_json_small/Celeb-DF-v2.json` - 160 frames, 20 videos (80 real / 80 fake frames). Flip TTA: False.
Fusion weight tuned on clean data only: alpha* = 1.0. Video aggregation chosen on clean data only: `mean` (clean video AUC per rule: mean=0.950, median=0.920, logit_mean=0.940, top50=0.930).
Temporal smoothing window fixed in advance: 1 sampled frame(s) on each side. Learned fusion heads (A3, A4) are evaluated out-of-fold with GroupKFold by video.
Worst baseline condition: **blur_s2**.

## 1. Baseline under stress

| condition | frame_auc | video_auc | frame_acc | frame_eer | frame_auc_drop |
|---|---|---|---|---|---|
| clean | 0.895 | 0.930 | 0.825 | 0.138 | 0.000 |
| jpeg_q30 | 0.792 | 0.830 | 0.656 | 0.225 | -0.103 |
| down_x0.35 | 0.831 | 0.860 | 0.750 | 0.225 | -0.064 |
| blur_s2 | 0.790 | 0.840 | 0.694 | 0.300 | -0.105 |
| noise_s15 | 0.804 | 0.870 | 0.713 | 0.287 | -0.091 |
| bright_+60 | 0.884 | 0.910 | 0.769 | 0.163 | -0.011 |
| occl_30 | 0.843 | 0.930 | 0.762 | 0.237 | -0.052 |

## 2. Branch analysis (root cause)

| condition | AUC global s_g | AUC VLA s_vla | AUC fused (paper) | mean s (real) | mean s (fake) |
|---|---|---|---|---|---|
| clean | 0.900 | 0.860 | 0.895 | 0.160 | 0.774 |
| jpeg_q30 | 0.802 | 0.773 | 0.792 | 0.207 | 0.556 |
| down_x0.35 | 0.854 | 0.773 | 0.831 | 0.264 | 0.724 |
| blur_s2 | 0.832 | 0.708 | 0.790 | 0.325 | 0.704 |
| noise_s15 | 0.791 | 0.782 | 0.804 | 0.153 | 0.490 |
| bright_+60 | 0.879 | 0.855 | 0.884 | 0.122 | 0.651 |
| occl_30 | 0.875 | 0.823 | 0.843 | 0.404 | 0.788 |

## 3. Ablation - frame AUROC

| method | clean | jpeg_q30 | down_x0.35 | blur_s2 | noise_s15 | bright_+60 | occl_30 | stress mean | all mean |
|---|---|---|---|---|---|---|---|---|---|
| A0 Baseline (paper) | 0.895 | 0.792 | 0.831 | 0.790 | 0.804 | 0.884 | 0.843 | 0.824 | 0.834 |
| A2 + alpha*=1.0 (clean-tuned) | 0.900 | 0.802 | 0.854 | 0.832 | 0.791 | 0.879 | 0.875 | 0.839 | 0.848 |
| A3 learned fusion, no quality (negative result) | 0.864 | 0.795 | 0.807 | 0.787 | 0.776 | 0.858 | 0.829 | 0.809 | 0.817 |
| A4 quality-aware learned fusion (negative result) | 0.796 | 0.625 | 0.685 | 0.654 | 0.626 | 0.769 | 0.753 | 0.685 | 0.701 |
| A5 baseline + temporal smoothing only (w=1) | 0.912 | 0.819 | 0.855 | 0.809 | 0.859 | 0.900 | 0.885 | 0.854 | 0.863 |
| A6 OURS: A2 + temporal smoothing (w=1) | 0.921 | 0.826 | 0.872 | 0.844 | 0.832 | 0.900 | 0.927 | 0.867 | 0.874 |

## 4. Ablation - video AUROC

| method | clean | jpeg_q30 | down_x0.35 | blur_s2 | noise_s15 | bright_+60 | occl_30 | stress mean | all mean |
|---|---|---|---|---|---|---|---|---|---|
| A0 Baseline (paper) | 0.930 | 0.830 | 0.860 | 0.840 | 0.870 | 0.910 | 0.930 | 0.873 | 0.881 |
| A2 + alpha*=1.0 (clean-tuned) | 0.950 | 0.820 | 0.880 | 0.850 | 0.870 | 0.900 | 0.960 | 0.880 | 0.890 |
| A3 learned fusion, no quality (negative result) | 0.900 | 0.830 | 0.840 | 0.830 | 0.840 | 0.900 | 0.920 | 0.860 | 0.866 |
| A4 quality-aware learned fusion (negative result) | 0.880 | 0.670 | 0.730 | 0.680 | 0.600 | 0.870 | 0.850 | 0.733 | 0.754 |
| A5 baseline + temporal smoothing only (w=1) | 0.930 | 0.830 | 0.860 | 0.840 | 0.870 | 0.900 | 0.930 | 0.872 | 0.880 |
| A6 OURS: A2 + temporal smoothing (w=1) | 0.950 | 0.820 | 0.880 | 0.850 | 0.870 | 0.900 | 0.960 | 0.880 | 0.890 |

## 5. Ablation - frame accuracy @0.5

| method | clean | jpeg_q30 | down_x0.35 | blur_s2 | noise_s15 | bright_+60 | occl_30 | stress mean | all mean |
|---|---|---|---|---|---|---|---|---|---|
| A0 Baseline (paper) | 0.825 | 0.656 | 0.750 | 0.694 | 0.713 | 0.769 | 0.762 | 0.724 | 0.738 |
| A2 + alpha*=1.0 (clean-tuned) | 0.850 | 0.762 | 0.787 | 0.750 | 0.700 | 0.806 | 0.669 | 0.746 | 0.761 |
| A3 learned fusion, no quality (negative result) | 0.838 | 0.719 | 0.769 | 0.719 | 0.694 | 0.794 | 0.706 | 0.733 | 0.748 |
| A4 quality-aware learned fusion (negative result) | 0.756 | 0.600 | 0.688 | 0.650 | 0.588 | 0.725 | 0.725 | 0.662 | 0.676 |
| A5 baseline + temporal smoothing only (w=1) | 0.850 | 0.669 | 0.762 | 0.681 | 0.744 | 0.812 | 0.831 | 0.750 | 0.764 |
| A6 OURS: A2 + temporal smoothing (w=1) | 0.844 | 0.775 | 0.838 | 0.787 | 0.700 | 0.856 | 0.606 | 0.760 | 0.772 |

## 6. Baseline vs improved (full method)

| condition | base frame AUC | ours frame AUC | base video AUC | ours video AUC | base ACC | ours ACC | base EER | ours EER | dAUC frame | dAUC video | 95% CI dAUC frame |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.895 | 0.921 | 0.930 | 0.950 | 0.825 | 0.844 | 0.138 | 0.125 | 0.026 | 0.020 | [+0.003, +0.060] P(gain)=0.99 |
| jpeg_q30 | 0.792 | 0.826 | 0.830 | 0.820 | 0.656 | 0.775 | 0.225 | 0.200 | 0.034 | -0.010 | [-0.013, +0.085] P(gain)=0.91 |
| down_x0.35 | 0.831 | 0.872 | 0.860 | 0.880 | 0.750 | 0.838 | 0.225 | 0.200 | 0.041 | 0.020 | [-0.007, +0.085] P(gain)=0.96 |
| blur_s2 | 0.790 | 0.844 | 0.840 | 0.850 | 0.694 | 0.787 | 0.300 | 0.275 | 0.054 | 0.010 | [+0.001, +0.116] P(gain)=0.97 |
| noise_s15 | 0.804 | 0.832 | 0.870 | 0.870 | 0.713 | 0.700 | 0.287 | 0.263 | 0.028 | 0.000 | [-0.035, +0.087] P(gain)=0.85 |
| bright_+60 | 0.884 | 0.900 | 0.910 | 0.900 | 0.769 | 0.856 | 0.163 | 0.138 | 0.016 | -0.010 | [-0.008, +0.046] P(gain)=0.89 |
| occl_30 | 0.843 | 0.927 | 0.930 | 0.960 | 0.762 | 0.606 | 0.237 | 0.188 | 0.083 | 0.030 | [+0.008, +0.181] P(gain)=0.98 |

Figures: `figures/fig1..fig8*.png`. All numbers: `tables/*.csv`.