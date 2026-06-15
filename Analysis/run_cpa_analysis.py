from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import nibabel as nib
import numpy as np

from explainability_utils import (
    adapt_neurosynth_vec_to_map_kind,
    canonical_dataset_name,
    collect_mean_streams_and_fused,
    get_atlas_bundle,
    mkdir,
    neurosynth_roi_vec_mean,
    nimare_load_or_build_dataset,
    nimare_meta_z_map,
    resolve_stream_names,
)


# Fixed public analysis configuration matching the selected paper settings
DATASET_SUBDIRS = ["HCP_TASK", "PPMI"]
PPMI_EXCLUDE_CLASSES = {0}

HCP_TASK_CLASS_HEADERS = [
    "Emotion",
    "Gambling",
    "Language",
    "Motor",
    "Relational",
    "Social",
    "Memory",
]
PPMI_CLASS_HEADERS = ["Parkinson"]

HCP_TASK_NEUROSYNTH_TERMS = [
    "emotional",
    "gambling",
    "language",
    "motor",
    "relational",
    "social cognition",
    "working memory",
]
PPMI_NEUROSYNTH_TERM = "parkinson"

CATEGORY_NAMES = [
    "Rescaled 1",
    "Diff. 1",
    "Rescaled 2",
    "Diff. 2",
    "Rescaled 3",
    "Diff. 3",
]

STREAM_GRID_MAP_KIND_BY_WEIGHT_KIND = {
    "weights_pos_norm": "pos",
    "weights_signed": "signed",
    "weights_signed_norm": "signed",
    "weights_neg_norm": "neg",
    "weights_signed_abs": "signed_abs",
}

MAP_WEIGHT_KIND = "signed"
RANK_METRIC = "partial_corr"
OURS_TOPK_PCT = 25.0
NS_TOPK_PCT = 25.0
OURS_TOPK_MODE = "abs"
NS_TOPK_MODE = "abs"
METRIC_ROI_SET = "intersection"


@dataclass(frozen=True)
class AnalysisConfig:
    root: str
    out: str
    neurosynth_dir: str
    neurosynth_cache_dir: str
    neurosynth_stat: str
    neurosynth_freq_threshold: float
    neurosynth_min_studies: int


# Naming / dataset helpers
def _class_name_for(dataset_key, class_id):
    cid = int(class_id)
    if dataset_key == "HCP_TASK" and 0 <= cid < len(HCP_TASK_CLASS_HEADERS):
        return HCP_TASK_CLASS_HEADERS[cid]
    if dataset_key == "PPMI":
        return PPMI_CLASS_HEADERS[0]
    return f"Class_{cid}"


def _term_for_class(dataset_key, class_id):
    cid = int(class_id)
    if dataset_key == "HCP_TASK" and 0 <= cid < len(HCP_TASK_NEUROSYNTH_TERMS):
        return HCP_TASK_NEUROSYNTH_TERMS[cid]
    return PPMI_NEUROSYNTH_TERM


def _safe_name(text):
    return str(text).replace(" ", "_").replace("/", "_").replace("\\", "_")


def _category_indices_in_streams(stream_names):
    normalized = [str(x).strip().lower() for x in stream_names]
    idx: List[int] = []
    for name in CATEGORY_NAMES:
        key = name.lower()
        if key not in normalized:
            raise RuntimeError(f"Missing expected stream '{name}' in {stream_names}")
        idx.append(normalized.index(key))
    return idx


def _stream_family(name):
    s = str(name).strip().lower()
    if s.startswith("rescaled"):
        return "rescaled"
    if s.startswith("diff.") or s.startswith("diff"):
        return "diff"
    return None


# Correlation / partial-correlation contribution scoring
def _zscore(x, eps=1e-8):
    x = np.asarray(x, dtype=float).ravel()
    out = np.zeros_like(x, dtype=float)
    finite = np.isfinite(x)
    if int(np.sum(finite)) < 3:
        return out

    xx = x[finite]
    sd = float(np.std(xx))
    if not np.isfinite(sd) or sd < eps:
        return out

    out[finite] = (xx - float(np.mean(xx))) / sd
    return out


def _corr_and_contrib(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size != b.size or a.size == 0:
        return float("nan"), np.zeros_like(a, dtype=float)

    finite = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(finite)) < 3:
        return float("nan"), np.zeros_like(a, dtype=float)

    aa = a[finite] - float(np.mean(a[finite]))
    bb = b[finite] - float(np.mean(b[finite]))
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 1e-12:
        return float("nan"), np.zeros_like(a, dtype=float)

    corr = float(np.dot(aa, bb) / denom)
    contrib_local = _zscore(aa) * _zscore(bb)

    contrib = np.zeros_like(a, dtype=float)
    contrib[finite] = contrib_local
    return corr, contrib


def _partial_corr_and_contrib(a, b, controls):
    if controls is None:
        return _corr_and_contrib(a, b)

    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    Z = np.asarray(controls, dtype=float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)

    if a.size != b.size or Z.shape[0] != a.size or a.size == 0:
        return float("nan"), np.zeros_like(a, dtype=float)

    finite = np.isfinite(a) & np.isfinite(b) & np.all(np.isfinite(Z), axis=1)
    n = int(np.sum(finite))
    p = int(Z.shape[1])
    if n < p + 3:
        return float("nan"), np.zeros_like(a, dtype=float)

    aa = a[finite]
    bb = b[finite]
    ZZ = Z[finite, :]
    ZZ = np.stack([_zscore(ZZ[:, j]) for j in range(p)], axis=1)
    X = np.concatenate([np.ones((n, 1), dtype=float), ZZ], axis=1)

    beta_a, _, _, _ = np.linalg.lstsq(X, aa, rcond=None)
    beta_b, _, _, _ = np.linalg.lstsq(X, bb, rcond=None)
    residual_a = aa - X @ beta_a
    residual_b = bb - X @ beta_b

    corr, contrib_local = _corr_and_contrib(residual_a, residual_b)
    contrib = np.zeros_like(a, dtype=float)
    contrib[finite] = contrib_local
    return corr, contrib


def _topk_indices_mode(v, pct, mode):
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0:
        return np.array([], dtype=int), 0

    mm = str(mode).strip().lower()
    if mm not in {"abs", "signed"}:
        mm = "abs"

    score = v.copy()
    score[~np.isfinite(score)] = -np.inf
    if mm == "abs":
        score = np.abs(score)

    if int(np.isfinite(score).sum()) == 0:
        return np.array([], dtype=int), 0

    k = max(1, int(np.ceil((float(pct) / 100.0) * score.size)))
    k = min(k, int(score.size))
    idx = np.argpartition(score, -k)[-k:]
    idx = idx[np.argsort(score[idx])[::-1]]
    return idx.astype(int), int(k)


def _roi_index_set(map_vec, ns_vec, ours_pct, ns_pct, roi_set, ours_mode, ns_mode):
    ia, ka = _topk_indices_mode(map_vec, ours_pct, ours_mode)
    ib, kb = _topk_indices_mode(ns_vec, ns_pct, ns_mode)
    if ka == 0 or kb == 0:
        return np.array([], dtype=int)

    sa = set(ia.tolist())
    sb = set(ib.tolist())
    if str(roi_set).strip().lower() == "intersection":
        return np.array(sorted(sa.intersection(sb)), dtype=int)
    return np.array(sorted(sa.union(sb)), dtype=int)


def _metric_partial_corr_contrib_full(map_vec, ns_vec, ours_pct, ns_pct, roi_set, control, ours_mode, ns_mode):
    I = _roi_index_set(map_vec, ns_vec, ours_pct, ns_pct, roi_set, ours_mode, ns_mode)
    out = np.zeros_like(np.asarray(map_vec, dtype=float).ravel(), dtype=float)
    if I.size < 3:
        return float("nan"), out

    aa = np.asarray(map_vec, dtype=float).ravel()[I]
    bb = np.asarray(ns_vec, dtype=float).ravel()[I]

    if control is None:
        corr, contrib = _corr_and_contrib(aa, bb)
    else:
        Z = np.asarray(control, dtype=float)
        if Z.ndim == 1:
            cc = Z.ravel()[I].reshape(-1, 1)
        else:
            if Z.shape[0] != np.asarray(map_vec).size:
                return float("nan"), out
            cc = Z[I, :]
        corr, contrib = _partial_corr_and_contrib(aa, bb, cc)

    out[I] = np.asarray(contrib, dtype=float).ravel()
    return float(corr), out


def _within_family_control(ms6, stream_names_6, map_name, map_idx):
    family = _stream_family(map_name)
    if family is None:
        return None

    controls = []
    for j, name in enumerate(stream_names_6):
        if j != map_idx and _stream_family(name) == family:
            controls.append(ms6[j, :])
    if not controls:
        return None
    return np.stack(controls, axis=0).T


def _compute_cpa_stream_score_maps(ms6, ns_vec):
    if RANK_METRIC != "partial_corr":
        raise RuntimeError("The public CPA analysis is fixed to partial-correlation scoring.")

    scores6 = np.zeros_like(ms6, dtype=float)
    stream_values = np.zeros((6,), dtype=float)

    for j in range(6):
        map_name = str(CATEGORY_NAMES[j])
        map_vec = np.asarray(ms6[j, :], dtype=float).ravel()
        control = _within_family_control(ms6, CATEGORY_NAMES, map_name, j)
        value, score = _metric_partial_corr_contrib_full(
            map_vec,
            ns_vec,
            OURS_TOPK_PCT,
            NS_TOPK_PCT,
            METRIC_ROI_SET,
            control,
            OURS_TOPK_MODE,
            NS_TOPK_MODE,
        )
        scores6[j, :] = np.asarray(score, dtype=float).ravel()
        stream_values[j] = float(value)

    return np.where(np.isfinite(scores6), scores6, 0.0), stream_values


def _dominant_score_vec(scores6, topk_mode):
    scores6 = np.asarray(scores6, dtype=float)
    if str(topk_mode).strip().lower() == "signed":
        return np.max(scores6, axis=0)
    return np.max(np.abs(scores6), axis=0)


def _dominant_category_from_scores(scores6):
    scores = np.asarray(scores6, dtype=float)
    importance = _dominant_score_vec(scores, OURS_TOPK_MODE)
    keep_idx, keep_k = _topk_indices_mode(importance, OURS_TOPK_PCT, OURS_TOPK_MODE)

    dominant_scores = np.abs(scores) if OURS_TOPK_MODE != "signed" else scores
    dominant = np.argmax(dominant_scores, axis=0).astype(np.float32) + 1.0
    if keep_k > 0:
        mask = np.zeros_like(dominant, dtype=bool)
        mask[keep_idx] = True
        dominant[~mask] = 0.0
    else:
        dominant[:] = 0.0
    return dominant.astype(np.float32)


# Map saving
def _roi_vec_to_nifti(vec, atlas_img, roi_values):
    vec = np.asarray(vec, dtype=np.float32).ravel()
    if vec.size != int(roi_values.size):
        raise RuntimeError(f"ROI vector length {vec.size} does not match atlas ROI count {roi_values.size}")

    atlas_data = np.asarray(atlas_img.get_fdata(), dtype=np.int32)
    lut = np.zeros((int(atlas_data.max()) + 1,), dtype=np.float32)
    for i, label in enumerate(np.asarray(roi_values).ravel()):
        lab = int(label)
        if 0 <= lab < lut.size:
            lut[lab] = float(vec[i])
    return nib.Nifti1Image(lut[atlas_data], affine=atlas_img.affine, header=atlas_img.header)


def _save_roi_map(path, vec, atlas_img, roi_values):
    mkdir(os.path.dirname(path))
    nib.save(_roi_vec_to_nifti(vec, atlas_img, roi_values), path)


def _topk_mask(vec, pct, mode):
    mask = np.zeros_like(np.asarray(vec, dtype=float).ravel(), dtype=np.float32)
    idx, _ = _topk_indices_mode(vec, pct, mode)
    if idx.size > 0:
        mask[idx] = 1.0
    return mask


def _save_class_maps(out_root, dataset_key, class_name, atlas_img, roi_values, maps):
    out_dir = os.path.join(out_root, "maps", dataset_key, _safe_name(class_name))
    mkdir(out_dir)

    for name, vec in maps.items():
        fname = _safe_name(name.lower().replace("-", "_")).replace("__", "_")
        _save_roi_map(os.path.join(out_dir, f"{fname}.nii.gz"), vec, atlas_img, roi_values)


# Main analysis
def _analyze_dataset(cfg, ns_dataset, dataset_dir):
    dataset_path = os.path.join(cfg.root, dataset_dir)
    if not os.path.isdir(dataset_path):
        print(f"[SKIP] Missing explainability folder: {dataset_path}")
        return

    dataset_key = canonical_dataset_name(dataset_dir)

    class_ids, stream_names, mean_streams_by_class, mean_fused_by_class, stream_grid_map_kind = collect_mean_streams_and_fused(
        dataset_path,
        map_weight_kind=MAP_WEIGHT_KIND,
        stream_grid_map_kind_by_weight_kind=STREAM_GRID_MAP_KIND_BY_WEIGHT_KIND,
        resolve_stream_names_fn=resolve_stream_names,
        raw_prefix="Rescaled",
        diff_prefix="Diff.",
        suffixes=["1", "2", "3"],
    )

    if dataset_key == "PPMI":
        class_ids = [c for c in class_ids if c not in PPMI_EXCLUDE_CLASSES]
    if not class_ids:
        print(f"[SKIP] No classes to analyze under {dataset_path}")
        return

    n_rois = int(np.asarray(mean_fused_by_class[class_ids[0]]).size)
    atlas_img, roi_values = get_atlas_bundle(dataset_key, n_rois, with_labels=False)
    cat_idx = _category_indices_in_streams(stream_names)

    for class_id in class_ids:
        class_name = _class_name_for(dataset_key, int(class_id))
        term = _term_for_class(dataset_key, int(class_id))
        print(f"[INFO] {dataset_key} | {class_name}: loading/building Neurosynth term '{term}'")

        ns_img = nimare_meta_z_map(
            ns_dataset,
            term,
            stat=cfg.neurosynth_stat,
            cache_dir=cfg.neurosynth_cache_dir,
            freq_threshold=cfg.neurosynth_freq_threshold,
            min_studies=cfg.neurosynth_min_studies,
        )
        ns_roi = np.asarray(neurosynth_roi_vec_mean(ns_img, atlas_img, roi_values), dtype=np.float32).ravel()
        ns_vec = np.asarray(adapt_neurosynth_vec_to_map_kind(ns_roi, stream_grid_map_kind), dtype=np.float32).ravel()

        ms = np.asarray(mean_streams_by_class[int(class_id)], dtype=np.float32)
        ms6 = np.asarray(ms[cat_idx, :], dtype=float)

        scores6, _ = _compute_cpa_stream_score_maps(ms6, ns_vec)
        cpa_score = _dominant_score_vec(scores6, OURS_TOPK_MODE).astype(np.float32)
        cpa_dominant_pathway = _dominant_category_from_scores(scores6)

        maps: Dict[str, np.ndarray] = {
            "neurosynth_reference_score": ns_vec.astype(np.float32),
            "neurosynth_reference_top25_mask": _topk_mask(ns_vec, NS_TOPK_PCT, NS_TOPK_MODE),
            "cpa_score": cpa_score,
            "cpa_score_top25_mask": _topk_mask(cpa_score, OURS_TOPK_PCT, OURS_TOPK_MODE),
            "cpa_dominant_pathway": cpa_dominant_pathway,
        }

        _save_class_maps(cfg.out, dataset_key, class_name, atlas_img, roi_values, maps)
        print(f"[DONE] Saved CPA NIfTI maps for {dataset_key} | {class_name}")


def run_analysis(cfg):
    mkdir(cfg.out)
    print(f"[INFO] Loading/downloading Neurosynth data under: {cfg.neurosynth_dir}")
    ns_dataset = nimare_load_or_build_dataset(cfg.neurosynth_dir, cfg.neurosynth_cache_dir)

    for dataset_dir in DATASET_SUBDIRS:
        _analyze_dataset(cfg, ns_dataset, dataset_dir)

    print(f"[DONE] CPA NIfTI maps are under: {os.path.join(cfg.out, 'maps')}")


def main():
    parser = argparse.ArgumentParser(description="Run NeuroSSM CPA/Neurosynth analysis and save CPA NIfTI maps.")
    parser.add_argument("--root", type=str, default="./Analysis/Explainability", help="Root containing HCP_TASK/ and PPMI/ subject-level CPA NPZ files.")
    parser.add_argument("--out", type=str, default="./Analysis/Explainability_Results", help="Output directory for CPA NIfTI maps.")
    parser.add_argument("--neurosynth-dir", type=str, default="./Analysis/Neurosynth_Data", help="Folder for downloaded Neurosynth/NiMARE data.")
    parser.add_argument("--neurosynth-cache-dir", type=str, default="./Analysis/Neurosynth_Maps_Cache", help="Folder for cached class-specific Neurosynth maps.")
    parser.add_argument("--neurosynth-stat", type=str, default="association", choices=["association", "uniformity"], help="NiMARE MKDAChi2 statistic.")
    parser.add_argument("--neurosynth-freq-threshold", type=float, default=0.001, help="Minimum term frequency for selecting Neurosynth studies.")
    parser.add_argument("--neurosynth-min-studies", type=int, default=30, help="Minimum number of studies required for each term.")
    args = parser.parse_args()

    cfg = AnalysisConfig(
        root=args.root,
        out=args.out,
        neurosynth_dir=args.neurosynth_dir,
        neurosynth_cache_dir=args.neurosynth_cache_dir,
        neurosynth_stat=args.neurosynth_stat,
        neurosynth_freq_threshold=float(args.neurosynth_freq_threshold),
        neurosynth_min_studies=int(args.neurosynth_min_studies),
    )
    run_analysis(cfg)


if __name__ == "__main__":
    main()
