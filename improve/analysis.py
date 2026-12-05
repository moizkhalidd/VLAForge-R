"""
improve/analysis.py - everything computed from the cached scores in results/scores.

Baseline (the paper, Eq. 14):  s = 0.5 * s_g + 0.5 * s_vla on the original frame,
video score = mean of frame scores.

Improvements studied (none of them retrains CLIP or ForgePerceiver):
  I1  Flip test-time augmentation   average the original and horizontally flipped frame.
  I2  Re-weighted fusion (alpha*)   alpha in Eq. 14 picked on CLEAN data only.
  I3  Quality-Aware Fusion (QAF)    a tiny logistic-regression head that fuses the two
                                    branch logits with 7 label-free image-quality features
                                    (and their interactions), trained with degradation
                                    augmentation. Evaluated with GroupKFold BY VIDEO, so a
                                    video is never scored by a head that saw it in training.
  I4  Robust video aggregation      median / top-k / logit-mean instead of the plain mean,
                                    the rule picked on CLEAN data only.
  I5  Temporal score smoothing      each frame's score is averaged with its neighbouring
                                    sampled frames of the same video (3-frame window, fixed
                                    in advance, not tuned). Deepfake artifacts persist over
                                    time while corruption-induced errors are frame-specific.

Final method (ours) = I2 + I5 (+ I1 when flip views exist). I3 is kept as a negative result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

EPS = 1e-4
QNAMES_DEFAULT = ["q_sharp", "q_hf", "q_noise", "q_block", "q_bright", "q_contrast", "q_flat"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_scores(results_dir="results"):
    """Return (data, conditions, meta). data[(cond, view)] = dict of arrays."""
    rd = Path(results_dir)
    meta = json.load(open(rd / "meta.json")) if (rd / "meta.json").exists() else {}
    data = {}
    for f in sorted((rd / "scores").glob("*__*.npz")):
        cond, view = f.stem.rsplit("__", 1)
        z = np.load(f, allow_pickle=False)
        data[(cond, view)] = {k: z[k] for k in z.files}
    order = list(meta.get("conditions", {}).keys())
    conds = [c for c in order if (c, "orig") in data] + sorted(
        {c for c, v in data if v == "orig" and c not in order})
    if "clean" in conds:
        conds = ["clean"] + [c for c in conds if c != "clean"]
    ref = data[(conds[0], "orig")]
    for (c, v), d in data.items():  # every file must describe the same frames
        assert (d["path"] == ref["path"]).all(), f"{c}__{v} has a different frame list; delete and re-run it"
    return data, conds, meta


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def has_flip(data, conds):
    return all((c, "flip") in data for c in conds)


# ---------------------------------------------------------------------------
# Metrics (same definitions as trainer/metrics/utils.py)
# ---------------------------------------------------------------------------
def aggregate(scores, videos, how="mean"):
    """Frame scores -> one score per video. Returns (video_ids, video_scores)."""
    df = pd.DataFrame({"v": videos, "s": scores})
    if how == "mean":
        g = df.groupby("v")["s"].mean()
    elif how == "median":
        g = df.groupby("v")["s"].median()
    elif how == "logit_mean":
        df["z"] = logit(df["s"])
        g = sigmoid(df.groupby("v")["z"].mean())
    elif how.startswith("top"):  # e.g. top50 = mean of the 50% most-fake frames
        frac = int(how[3:]) / 100.0
        g = df.groupby("v")["s"].apply(lambda s: np.sort(s.values)[::-1][: max(1, int(round(frac * len(s))))].mean())
    else:
        raise ValueError(how)
    return g.index.values, g.values


def eer(y, s):
    fpr, tpr, _ = metrics.roc_curve(y, s)
    return float(fpr[np.nanargmin(np.abs((1 - tpr) - fpr))])


def evaluate(scores, labels, videos, agg="mean"):
    scores = np.asarray(scores, dtype=np.float64)
    vids, vs = aggregate(scores, videos, agg)
    vlab = pd.Series(labels, index=videos).groupby(level=0).first().loc[vids].values
    return {
        "frame_auc": metrics.roc_auc_score(labels, scores),
        "frame_eer": eer(labels, scores),
        "frame_acc": float(((scores > 0.5).astype(int) == labels).mean()),
        "frame_ap": metrics.average_precision_score(labels, scores),
        "video_auc": metrics.roc_auc_score(vlab, vs),
        "video_acc": float(((vs > 0.5).astype(int) == vlab).mean()),
    }


# ---------------------------------------------------------------------------
# Score builders
# ---------------------------------------------------------------------------
def branch(data, cond, key, tta=False):
    """Probability of one branch ('s_g', 's_vla' or 'prob'); TTA averages in logit space."""
    if not tta:
        return data[(cond, "orig")][key].astype(np.float64)
    return sigmoid(0.5 * (logit(data[(cond, "orig")][key]) + logit(data[(cond, "flip")][key])))


def fused(data, cond, alpha=0.5, tta=False):
    """Paper Eq. 14 with weight alpha on the global branch."""
    return alpha * branch(data, cond, "s_g", tta) + (1 - alpha) * branch(data, cond, "s_vla", tta)


def qaf_features(data, cond, tta, use_quality=True, qnames=None):
    zg = logit(branch(data, cond, "s_g", tta))
    zv = logit(branch(data, cond, "s_vla", tta))
    cols = [zg, zv]
    if use_quality:
        q = data[(cond, "orig")]["quality"].astype(np.float64)
        cols += [q[:, i] for i in range(q.shape[1])]
        cols += [zg * q[:, i] for i in range(q.shape[1])] + [zv * q[:, i] for i in range(q.shape[1])]
    return np.stack(cols, axis=1)


def feature_names(qnames, use_quality=True):
    names = ["z_g", "z_vla"]
    if use_quality:
        names += list(qnames) + [f"z_g*{q}" for q in qnames] + [f"z_vla*{q}" for q in qnames]
    return names


def _make_head(C):
    return StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)


def qaf_crossval(data, conds, tta=True, use_quality=True, n_splits=5, C=0.3, train_conds=None):
    """
    Out-of-fold fused scores for every condition. Folds are split BY VIDEO: the head
    that scores a video never saw any frame of that video (under any degradation).
    The head is trained on all `train_conds` (default: all conditions) = degradation
    augmentation for the head.
    """
    train_conds = train_conds or conds
    ref = data[(conds[0], "orig")]
    videos, labels = ref["video"], ref["label"]
    X = {c: qaf_features(data, c, tta, use_quality) for c in conds}
    uniq = np.unique(videos)
    n_splits = max(2, min(n_splits, len(uniq) // 2))
    out = {c: np.zeros(len(labels)) for c in conds}
    for tr_v, te_v in GroupKFold(n_splits).split(uniq, groups=uniq):
        tr = np.isin(videos, uniq[tr_v])
        te = np.isin(videos, uniq[te_v])
        Xtr = np.concatenate([X[c][tr] for c in train_conds])
        ytr = np.concatenate([labels[tr] for _ in train_conds])
        sc, lr = _make_head(C)
        lr.fit(sc.fit_transform(Xtr), ytr)
        for c in conds:
            out[c][te] = lr.predict_proba(sc.transform(X[c][te]))[:, 1]
    return out


def qaf_fit_final(data, conds, qnames, tta=True, C=0.3, path=None):
    """Fit the head on ALL subset videos (for the live demo) and save it as JSON."""
    labels = data[(conds[0], "orig")]["label"]
    Xtr = np.concatenate([qaf_features(data, c, tta, True) for c in conds])
    ytr = np.concatenate([labels for _ in conds])
    sc, lr = _make_head(C)
    lr.fit(sc.fit_transform(Xtr), ytr)
    model = {
        "type": "quality_aware_fusion", "tta_flip": tta, "C": C,
        "features": feature_names(qnames), "quality_names": list(qnames),
        "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
        "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
        "trained_on_conditions": list(conds),
    }
    if path:
        json.dump(model, open(path, "w"), indent=2)
    return model


# ---------------------------------------------------------------------------
# Bootstrap over videos (paired) for "is the gain real?"
# ---------------------------------------------------------------------------
def bootstrap_delta_auc(s_base, s_new, labels, videos, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(videos)
    idx_by_v = {v: np.where(videos == v)[0] for v in uniq}
    real_v = [v for v in uniq if labels[idx_by_v[v][0]] == 0]
    fake_v = [v for v in uniq if labels[idx_by_v[v][0]] == 1]
    deltas = []
    for _ in range(n):  # stratified so each resample has both classes
        pick = list(rng.choice(real_v, len(real_v))) + list(rng.choice(fake_v, len(fake_v)))
        ii = np.concatenate([idx_by_v[v] for v in pick])
        deltas.append(metrics.roc_auc_score(labels[ii], s_new[ii]) - metrics.roc_auc_score(labels[ii], s_base[ii]))
    d = np.array(deltas)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def temporal_smooth(scores, videos, paths, window=1):
    """Moving average of frame scores within each video, in frame order (window frames each side)."""
    scores = np.asarray(scores, dtype=np.float64)
    if window <= 0:
        return scores.copy()
    out = scores.copy()
    for u in np.unique(videos):
        ii = np.where(videos == u)[0]
        ii = ii[np.argsort(paths[ii])]  # frame files are zero-padded frame numbers
        for k, i in enumerate(ii):
            out[i] = scores[ii[max(0, k - window): k + window + 1]].mean()
    return out


def smooth_list(probs, window=1):
    """Same smoothing for one video's frame scores already in time order (used by the app)."""
    p = np.asarray(probs, dtype=np.float64)
    if window <= 0 or len(p) < 2:
        return p.tolist()
    return [float(p[max(0, k - window): k + window + 1].mean()) for k in range(len(p))]
