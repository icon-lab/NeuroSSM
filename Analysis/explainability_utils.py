import difflib
import glob
import inspect
import os
import re

import numpy as np
import nibabel as nib
from nilearn import datasets, image
from nilearn.maskers import NiftiLabelsMasker

from nimare.extract import fetch_neurosynth
from nimare.io import convert_neurosynth_to_dataset
from nimare.meta.cbma.mkda import MKDAChi2


_RAW_STREAM_TOKEN_RE = re.compile(r"^raw[_-]?s(\d+)$", re.IGNORECASE)
_DIFF_STREAM_TOKEN_RE = re.compile(r"^diff[_-]?s(\d+)$", re.IGNORECASE)


def mkdir(path):
    os.makedirs(path, exist_ok=True)


def canonical_dataset_name(name):
    return str(name).strip().upper().replace("-", "_")


def safe_np_load(path):
    return np.load(path, allow_pickle=True)


def discover_subject_npzs(root):
    return sorted(glob.glob(os.path.join(root, "**", "subj_*.npz"), recursive=True))


def resolve_stream_names(stream_names_raw, raw_prefix, diff_prefix, suffixes):
    def _stream_label(prefix, i):
        suf = suffixes[i] if i < len(suffixes) else str(i + 1)
        return f"{prefix} {suf}"

    out = []
    for s in stream_names_raw:
        ss = str(s)
        m = _RAW_STREAM_TOKEN_RE.match(ss)
        if m:
            out.append(_stream_label(raw_prefix, int(m.group(1))))
            continue
        m = _DIFF_STREAM_TOKEN_RE.match(ss)
        if m:
            out.append(_stream_label(diff_prefix, int(m.group(1))))
            continue
        out.append(ss)
    return out


def weight_kind_to_key(kind):
    k = str(kind).strip().lower()
    if k in ["pos", "pos_norm", "posnorm", "weights_pos_norm"]:
        return "weights_pos_norm"
    if k in ["signed", "weights_signed"]:
        return "weights_signed"
    if k in ["signed_norm", "signednorm", "weights_signed_norm"]:
        return "weights_signed_norm"
    if k in ["neg_norm", "negnorm", "weights_neg_norm"]:
        return "weights_neg_norm"
    if k in ["signed_abs", "signedabs", "abs", "weights_signed_abs"]:
        return "weights_signed_abs"
    raise ValueError(f"Unknown map_weight_kind: {kind}")


def stream_grid_map_kind_for_weight_kind(map_weight_kind, stream_grid_map_kind_by_weight_kind):
    wk = weight_kind_to_key(map_weight_kind)
    if wk not in stream_grid_map_kind_by_weight_kind:
        raise ValueError(f"Missing STREAM_GRID_MAP_KIND mapping for {wk}")
    return stream_grid_map_kind_by_weight_kind[wk]


def stream_maps_key_for_weight_kind(map_weight_kind):
    wk = weight_kind_to_key(map_weight_kind)
    if wk in ["weights_pos_norm"]:
        return "maps_pos"
    if wk == "weights_neg_norm":
        return "maps_neg"
    return "maps_signed"


def fused_key_for_map_kind(map_kind):
    mk = str(map_kind).strip().lower()
    if mk == "pos":
        return "map_total_pos"
    if mk == "neg":
        return "map_total_neg"
    return "map_total_signed"


def apply_map_kind_transform(ms, map_kind):
    mk = str(map_kind).strip().lower()
    if mk == "signed_abs":
        return np.abs(ms).astype(np.float32)
    return np.asarray(ms, dtype=np.float32)


def collect_mean_streams_and_fused(dataset_root, map_weight_kind, stream_grid_map_kind_by_weight_kind, resolve_stream_names_fn, raw_prefix, diff_prefix, suffixes):
    files = discover_subject_npzs(dataset_root)
    if not files:
        raise RuntimeError(f"No subj_*.npz under: {dataset_root}")

    stream_maps_key = stream_maps_key_for_weight_kind(map_weight_kind)
    stream_grid_map_kind = stream_grid_map_kind_for_weight_kind(map_weight_kind, stream_grid_map_kind_by_weight_kind)
    fused_key = fused_key_for_map_kind(stream_grid_map_kind)

    stream_names_ref = None
    per_class_streams = {}
    per_class_fused_subject = {}

    for fp in files:
        d = safe_np_load(fp)
        try:
            c = int(d["class_explained"])
            stream_names_raw = [str(x) for x in d["stream_names"].tolist()]
            stream_names = resolve_stream_names_fn(stream_names_raw, raw_prefix, diff_prefix, suffixes)

            if stream_names_ref is None:
                stream_names_ref = stream_names
            elif stream_names != stream_names_ref:
                raise RuntimeError(f"Inconsistent stream_names in {fp}")

            ms = np.asarray(d[stream_maps_key], dtype=np.float32)
            ms = apply_map_kind_transform(ms, stream_grid_map_kind)

            fused_subj = np.asarray(d[fused_key], dtype=np.float32).ravel()
            if stream_grid_map_kind == "signed_abs":
                fused_subj = np.abs(fused_subj).astype(np.float32)

            per_class_streams.setdefault(c, []).append(ms)
            per_class_fused_subject.setdefault(c, []).append(fused_subj)
        finally:
            try:
                d.close()
            except Exception:
                pass

    class_ids = sorted(per_class_streams.keys())
    mean_streams_by_class = {}
    mean_fused_by_class = {}

    for c in class_ids:
        mean_streams_by_class[c] = np.stack(per_class_streams[c], axis=0).mean(axis=0).astype(np.float32)
        mean_fused_by_class[c] = np.stack(per_class_fused_subject[c], axis=0).mean(axis=0).astype(np.float32)

    return class_ids, stream_names_ref, mean_streams_by_class, mean_fused_by_class, stream_grid_map_kind


def get_atlas_bundle(dataset_name, roi_len_hint, with_labels=False):
    k = canonical_dataset_name(dataset_name)

    if "PPMI" in k:
        atlas = datasets.fetch_atlas_aal(version="3v2")
        atlas_img = nib.load(atlas.maps)
        indices = np.array([int(x) for x in atlas.indices], dtype=int)
        roi_values = indices[indices > 0]

        if roi_values.size != int(roi_len_hint):
            data = np.asarray(atlas_img.get_fdata(), dtype=np.int32)
            uniq = np.unique(data)
            uniq = uniq[uniq > 0]
            if uniq.size == int(roi_len_hint):
                roi_values = uniq
            else:
                raise RuntimeError(
                    f"[PPMI/AAL] ROI length mismatch: roi_vec={roi_len_hint}, atlas.indices>0={indices[indices > 0].size}, unique>0={uniq.size}."
                )

        if not with_labels:
            return atlas_img, roi_values

        idx_to_label = {}
        try:
            for idx, lbl in zip(atlas.indices, atlas.labels):
                idx_to_label[int(idx)] = str(lbl)
        except Exception:
            idx_to_label = {}

        roi_labels = [idx_to_label.get(int(lab), f"AAL_{int(lab)}") for lab in roi_values]
        return atlas_img, roi_values, roi_labels

    n_rois = int(roi_len_hint)
    atlas = datasets.fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=7, resolution_mm=2)
    atlas_img = nib.load(atlas.maps)
    roi_values = np.arange(1, n_rois + 1, dtype=int)

    if not with_labels:
        return atlas_img, roi_values

    roi_labels = []
    try:
        labels = [str(x) for x in atlas.labels]
        if len(labels) == n_rois + 1:
            labels = labels[1:]
        if len(labels) != n_rois:
            raise RuntimeError("Schaefer labels length mismatch")
        roi_labels = labels
    except Exception:
        roi_labels = [f"ROI_{i + 1}" for i in range(n_rois)]

    return atlas_img, roi_values, roi_labels


def pick_terms_tfidf_feature_dict(features_obj):
    if features_obj is None:
        return []
    if isinstance(features_obj, dict):
        candidates = [features_obj]
    elif isinstance(features_obj, list):
        candidates = list(features_obj)
    else:
        return []

    out = []
    for d in candidates:
        if not isinstance(d, dict):
            continue
        dd = dict(d)
        if "vocabulary" not in dd and "vocab" in dd:
            dd["vocabulary"] = dd["vocab"]
        feats = str(dd.get("features", "")).lower()
        vocab = str(dd.get("vocabulary", "")).lower()
        if ("vocab-terms" in feats or "vocab-terms" in vocab or "vocab_terms" in feats or "vocab_terms" in vocab) and ("tfidf" in feats or "tfidf" in vocab):
            out.append(dd)

    if not out:
        for d in candidates:
            if not isinstance(d, dict):
                continue
            dd = dict(d)
            if "vocabulary" not in dd and "vocab" in dd:
                dd["vocabulary"] = dd["vocab"]
            if ("features" in dd) and ("vocabulary" in dd):
                out.append(dd)

    return out


def nimare_load_or_build_dataset(ns_dir, cache_dir):
    mkdir(ns_dir)
    mkdir(cache_dir)

    cache_path = os.path.join(ns_dir, "nimare_neurosynth_terms_tfidf_dataset.pkl.gz")

    NiMAREDataset = None
    try:
        from nimare.dataset import Dataset as _NiMAREDataset
        NiMAREDataset = _NiMAREDataset
        if os.path.exists(cache_path):
            return NiMAREDataset.load(cache_path)
    except Exception:
        pass

    fetch_kwargs = dict(
        data_dir=ns_dir,
        version="7",
        overwrite=False,
        source="abstract",
        vocab="terms",
        type="tfidf",
    )

    try:
        bundle = fetch_neurosynth(**fetch_kwargs, return_type="dataset", target="mni152_2mm")
    except TypeError:
        try:
            bundle = fetch_neurosynth(**fetch_kwargs, return_type="dataset")
        except TypeError:
            bundle = fetch_neurosynth(**fetch_kwargs)

    bundle0 = bundle[0] if isinstance(bundle, list) else bundle

    if NiMAREDataset is not None and isinstance(bundle0, NiMAREDataset):
        try:
            bundle0.save(cache_path)
        except Exception:
            pass
        return bundle0

    for method_name in ["to_dataset", "to_nimare_dataset"]:
        if hasattr(bundle0, method_name):
            try:
                dset = getattr(bundle0, method_name)()
                if NiMAREDataset is not None and isinstance(dset, NiMAREDataset):
                    try:
                        dset.save(cache_path)
                    except Exception:
                        pass
                return dset
            except Exception:
                pass

    if not isinstance(bundle0, dict):
        raise RuntimeError(
            "Unable to convert the downloaded Neurosynth object into a NiMARE Dataset. "
            f"fetch_neurosynth returned {type(bundle0)}. If you are using a recent NiMARE version, "
            "make sure fetch_neurosynth supports return_type='dataset'."
        )

    coordinates_file = bundle0.get("coordinates", None)
    metadata_file = bundle0.get("metadata", None)
    features_obj = bundle0.get("features", None)

    if not (isinstance(coordinates_file, str) and isinstance(metadata_file, str)):
        raise RuntimeError("Neurosynth bundle is missing required paths (coordinates, metadata).")

    annotations_files = pick_terms_tfidf_feature_dict(features_obj)
    if not annotations_files:
        raise RuntimeError("Neurosynth bundle missing/invalid annotations dicts for terms+tfidf.")

    sig = inspect.signature(convert_neurosynth_to_dataset)
    kwargs = dict(coordinates_file=coordinates_file, metadata_file=metadata_file)
    if "annotations_files" in sig.parameters:
        kwargs["annotations_files"] = annotations_files
    elif "annotations_file" in sig.parameters:
        kwargs["annotations_file"] = annotations_files
    else:
        raise RuntimeError("convert_neurosynth_to_dataset has neither annotations_files nor annotations_file.")

    dset = convert_neurosynth_to_dataset(**kwargs)

    try:
        if NiMAREDataset is not None and isinstance(dset, NiMAREDataset):
            dset.save(cache_path)
    except Exception:
        pass

    return dset


def nimare_all_labels(ds):
    ann = getattr(ds, "annotations", None)
    if ann is None:
        raise RuntimeError("NiMARE Dataset missing .annotations.")
    return [str(c) for c in ann.columns]


def nimare_resolve_label(ds, label):
    cols = nimare_all_labels(ds)
    cols_l = [c.lower() for c in cols]
    q = str(label).strip().lower()
    q_us = q.replace(" ", "_")

    if q in cols_l:
        return cols[cols_l.index(q)]
    if q_us in cols_l:
        return cols[cols_l.index(q_us)]

    preferred = [f"terms_abstract_tfidf__{q}", f"terms_abstract_tfidf__{q_us}"]
    for p in preferred:
        if p in cols_l:
            return cols[cols_l.index(p)]

    suffixes = [f"__{q}", f"__{q_us}"]
    suffix_hits = [cols[i] for i, cl in enumerate(cols_l) if any(cl.endswith(s) for s in suffixes)]
    if len(suffix_hits) == 1:
        return suffix_hits[0]
    if len(suffix_hits) > 1:
        suffix_hits_sorted = sorted(suffix_hits, key=lambda s: len(s))
        return suffix_hits_sorted[0]

    stripped = [c.split("__", 1)[1] if "__" in c else c for c in cols_l]
    close = difflib.get_close_matches(q, stripped, n=1, cutoff=0.75)
    if close:
        idx = stripped.index(close[0])
        return cols[idx]

    close5 = difflib.get_close_matches(q, stripped, n=5, cutoff=0.6)
    raise RuntimeError(f"Missing label(s): {label}. Closest matches: {close5}")


def nimare_ids(ds):
    ids = getattr(ds, "ids", None)
    if ids is not None:
        try:
            ids_list = list(ids)
            if len(ids_list) > 0:
                return ids_list
        except Exception:
            pass

    ids = getattr(ds, "study_ids", None)
    if ids is not None:
        try:
            ids_list = list(ids)
            if len(ids_list) > 0:
                return ids_list
        except Exception:
            pass

    ann = getattr(ds, "annotations", None)
    if ann is not None:
        try:
            idx_list = list(ann.index)
            if len(idx_list) > 0:
                return idx_list
        except Exception:
            pass

    return []


def nimare_annotation_row_ids(ds):
    ann = getattr(ds, "annotations", None)
    if ann is None:
        raise RuntimeError("NiMARE Dataset missing .annotations.")

    ds_ids = nimare_ids(ds)
    idx = list(ann.index)

    if ds_ids and len(ds_ids) == len(idx):
        try:
            idx0 = idx[:50]
            if idx0 and all(isinstance(x, (int, np.integer)) for x in idx0):
                mn = int(min(idx))
                mx = int(max(idx))
                if mn == 0 and mx == len(idx) - 1:
                    return ds_ids
        except Exception:
            pass

        try:
            k = min(50, len(idx))
            match = sum(1 for a, b in zip(idx[:k], ds_ids[:k]) if str(a) == str(b))
            if match >= int(0.8 * k):
                return ds_ids
        except Exception:
            pass

        ds_map = {str(x): x for x in ds_ids}
        mapped = [ds_map.get(str(a), None) for a in idx]
        if all(m is not None for m in mapped):
            return mapped

    return idx


def nimare_term_to_ids(ds, term, freq_threshold):
    ann = getattr(ds, "annotations", None)
    if ann is None:
        raise RuntimeError("NiMARE Dataset missing .annotations.")

    row_ids = nimare_annotation_row_ids(ds)
    if len(row_ids) != ann.shape[0]:
        raise RuntimeError("Internal error: row_ids length does not match annotations rows.")

    thr = float(freq_threshold)
    t = str(term).strip().lower()

    lbl = nimare_resolve_label(ds, t)
    vals = np.asarray(ann[lbl].values, dtype=float)
    keep = np.isfinite(vals) & (vals >= thr)
    return [row_ids[i] for i in np.where(keep)[0].tolist()]


def nimare_meta_z_map(ds, term, stat, cache_dir, freq_threshold, min_studies):
    mkdir(cache_dir)

    safe = re.sub(r"[^a-z0-9]+", "_", str(term).strip().lower()).strip("_")
    stat_key = str(stat).strip().lower()
    if stat_key not in ["uniformity", "association"]:
        raise ValueError(f"Unknown neurosynth_stat: {stat}")

    suffix = "uniformity" if stat_key == "uniformity" else "association"
    out_path = os.path.join(cache_dir, f"nimare_mkda_{suffix}_z_{safe}.nii.gz")
    if os.path.exists(out_path):
        return nib.load(out_path)

    ids_pos = nimare_term_to_ids(ds, term, freq_threshold=freq_threshold)
    if len(ids_pos) < int(min_studies):
        raise RuntimeError(f"Term '{term}' returned {len(ids_pos)} studies (<{int(min_studies)}).")

    all_ids = nimare_ids(ds)
    if not all_ids:
        ann = getattr(ds, "annotations", None)
        if ann is None:
            raise RuntimeError("Unable to determine study IDs from NiMARE Dataset.")
        all_ids = list(ann.index)

    pos_set = set(ids_pos)
    ids_neg = [i for i in all_ids if i not in pos_set]

    if not hasattr(ds, "slice"):
        raise RuntimeError("NiMARE Dataset lacks .slice; cannot subset studies for MKDAChi2.")

    ds_pos = ds.slice(ids=ids_pos)
    ds_neg = ds.slice(ids=ids_neg)

    coords_pos = getattr(ds_pos, "coordinates", None)
    try:
        if coords_pos is None or len(coords_pos) == 0:
            raise RuntimeError(
                f"After slicing, ds_pos has no coordinates for term='{term}'. This indicates an ID mismatch between annotations and coordinates."
            )
    except TypeError:
        pass

    meta = MKDAChi2()
    result = meta.fit(ds_pos, ds_neg)

    img = None
    if stat_key == "uniformity":
        keys = [
            "z_desc-uniformity",
            "z_desc-uniformity_level-voxel",
            "z_desc-uniformity_level-cluster",
            "z_desc-consistency",
            "z_desc-consistency_level-voxel",
            "z_desc-consistency_level-cluster",
        ]
    else:
        keys = [
            "z_desc-association",
            "z_desc-association_level-voxel",
            "z_desc-association_level-cluster",
            "z_desc-specificity",
            "z_desc-specificity_level-voxel",
            "z_desc-specificity_level-cluster",
        ]

    for key in keys:
        try:
            if hasattr(result, "get_map"):
                img = result.get_map(key)
            else:
                img = result.maps.get(key, None)
            if img is not None:
                break
        except Exception:
            continue

    if img is None:
        avail = []
        try:
            avail = list(getattr(result, "maps", {}).keys())
        except Exception:
            pass
        raise RuntimeError(
            f"Could not extract a '{stat_key}' z-map from MKDAChi2 result. Tried keys: {keys}. Available keys: {avail}"
        )

    nib.save(img, out_path)
    return img


def neurosynth_roi_vec_mean(ns_img, atlas_img, roi_values):
    ns_rs = image.resample_to_img(ns_img, atlas_img, interpolation="continuous")
    masker_kwargs = dict(labels_img=atlas_img, strategy="mean", background_label=0, resampling_target="labels", standardize=False, detrend=False)

    try:
        masker = NiftiLabelsMasker(**masker_kwargs, reports=False)
    except TypeError:
        masker = NiftiLabelsMasker(**masker_kwargs)

    vec = masker.fit_transform(ns_rs).ravel().astype(np.float32)

    feat_to_label = np.array([int(masker.region_ids_[i]) for i in range(vec.size)], dtype=int)
    label_to_feat = {lab: j for j, lab in enumerate(feat_to_label)}

    out = np.zeros((int(roi_values.size),), dtype=np.float32)
    for i, lab in enumerate(roi_values):
        if int(lab) in label_to_feat:
            out[i] = float(vec[label_to_feat[int(lab)]])
        else:
            out[i] = 0.0
    return out


def adapt_neurosynth_vec_to_map_kind(z_vec, map_kind):
    mk = str(map_kind).strip().lower()
    if mk == "signed":
        return np.asarray(z_vec, dtype=np.float32)
    if mk == "pos":
        return np.maximum(z_vec, 0.0).astype(np.float32)
    if mk == "neg":
        return np.maximum(-z_vec, 0.0).astype(np.float32)
    if mk == "signed_abs":
        return np.abs(z_vec).astype(np.float32)
    raise ValueError(f"Unknown map_kind: {map_kind}")
