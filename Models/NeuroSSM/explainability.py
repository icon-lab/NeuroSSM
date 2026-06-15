from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np
import torch


def _safe_name(x):
    return str(x).replace("/", "_").replace(" ", "_")


def _stream_order(num_scales, use_diff):
    names = [f"raw_s{k}" for k in range(num_scales)]
    if use_diff:
        names += [f"diff_s{k}" for k in range(num_scales)]
    return names


@torch.no_grad()
def _forward_logit(model, x, class_idx):
    logits = model(x)
    return float(logits[0, class_idx].item())


def _normalize_subj_id(subj):
    if torch.is_tensor(subj):
        subj = subj.item() if subj.numel() == 1 else subj.detach().cpu().tolist()
    if isinstance(subj, np.ndarray):
        subj = subj.item() if subj.size == 1 else subj.tolist()
    if isinstance(subj, (list, tuple)) and len(subj) == 1:
        subj = subj[0]
    return _safe_name(str(subj))


def _safe_norm(vec, eps = 1e-8):
    s = float(np.sum(vec))
    if s <= eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / (s + eps)).astype(np.float32)


def _safe_signed_norm(vec, eps = 1e-8):
    denom = float(np.sum(np.abs(vec)))
    if denom <= eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / (denom + eps)).astype(np.float32)


def _require_grad_tensor(x, name):
    if x.grad is None:
        raise RuntimeError(
            f"Missing gradient for cached pathway tensor '{name}'. "
            "Make sure the NeuroSSM block caches tensors with retain_grad()."
        )
    return x.grad


def run_holdout_analysis(model, dataloader, device, save_dir, only_correct=False, class_mode="true"):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device)

    for block in model.blocks:
        block.enable_analysis(False)
        block.set_ablation(None, None)

    last_block = model.blocks[-1]
    last_block.enable_analysis(True)

    use_diff = bool(getattr(last_block, "use_difference_signal", True))
    num_scales = int(len(last_block.dim_scale_list))
    names = _stream_order(num_scales, use_diff)

    P = int(len(names))
    N = int(model.classifier.in_features)
    n_kept = 0

    sum_w_signed = np.zeros((P,), dtype=np.float64)
    sum_w_posnorm = np.zeros((P,), dtype=np.float64)
    sum_w_negnorm = np.zeros((P,), dtype=np.float64)
    sum_w_signednorm = np.zeros((P,), dtype=np.float64)

    sum_maps_signed = np.zeros((P, N), dtype=np.float64)
    sum_maps_pos = np.zeros((P, N), dtype=np.float64)
    sum_maps_neg = np.zeros((P, N), dtype=np.float64)
    sum_maps_pathway_gradcam = np.zeros((P, N), dtype=np.float64)

    sum_total_pos = np.zeros((N,), dtype=np.float64)
    sum_total_neg = np.zeros((N,), dtype=np.float64)
    sum_total_signed = np.zeros((N,), dtype=np.float64)
    sum_pathway_gradcam = np.zeros((N,), dtype=np.float64)

    model.eval()

    for batch in dataloader:
        x = batch["timeseries"]
        y = batch["label"]
        subj = batch.get("subjId", "unknown")

        if not torch.is_tensor(x):
            x = torch.from_numpy(x)
        if not torch.is_tensor(y):
            y = torch.tensor(y, dtype=torch.long)

        x = x.to(device)
        y = y.to(device)

        last_block.clear_cache()
        last_block.set_ablation(None, None)

        logits = model(x)
        pred = int(logits.argmax(1).item())
        true = int(y.item())

        if bool(only_correct) and pred != true:
            continue

        target_class = pred if str(class_mode).strip().lower() == "pred" else true

        cache = last_block.get_cache()
        if cache is None:
            raise RuntimeError("Analysis cache is empty. Did you enable_analysis(True) on the last NeuroSSM block?")

        raw_list = cache["raw"]
        diff_list = cache["diff"] if use_diff else None

        model.zero_grad(set_to_none=True)
        target_logit = logits[0, target_class]
        target_logit.backward()

        maps_signed = []
        maps_pos = []
        maps_neg = []
        gradcam_terms = []

        def _append_pathway_maps(act_tensor, pathway_name):
            act = act_tensor.detach()[0]
            grad = _require_grad_tensor(act_tensor, pathway_name).detach()[0]

            # CPA pathway attribution: activation-gradient evidence per ROI.
            signed = act * grad
            maps_signed.append(signed.sum(dim=0))
            maps_pos.append(torch.relu(signed).sum(dim=0))
            maps_neg.append(torch.relu(-signed).sum(dim=0))

            # Pathway-adapted Grad-CAM: average gradient over time, then ReLU.
            alpha = grad.mean(dim=0)
            gradcam_terms.append(torch.relu((act * alpha.unsqueeze(0)).sum(dim=0)))

        for k in range(num_scales):
            _append_pathway_maps(raw_list[k], f"raw_s{k}")
        if use_diff:
            for k in range(num_scales):
                _append_pathway_maps(diff_list[k], f"diff_s{k}")

        maps_signed_t = torch.stack(maps_signed, dim=0)
        maps_pos_t = torch.stack(maps_pos, dim=0)
        maps_neg_t = torch.stack(maps_neg, dim=0)
        maps_gradcam_t = torch.stack(gradcam_terms, dim=0) if gradcam_terms else torch.zeros((P, N), device=device, dtype=x.dtype)
        pathway_gradcam_t = maps_gradcam_t.sum(dim=0)

        maps_signed_np = maps_signed_t.detach().cpu().numpy().astype(np.float32)
        maps_pos_np = maps_pos_t.detach().cpu().numpy().astype(np.float32)
        maps_neg_np = maps_neg_t.detach().cpu().numpy().astype(np.float32)
        maps_gradcam_np = maps_gradcam_t.detach().cpu().numpy().astype(np.float32)
        pathway_gradcam_np = pathway_gradcam_t.detach().cpu().numpy().astype(np.float32)

        base_logit = float(target_logit.detach().item())

        last_block.enable_analysis(False)
        drops = []
        for k in range(num_scales):
            last_block.set_ablation("raw", k)
            ablated_logit = _forward_logit(model, x, target_class)
            drops.append(base_logit - ablated_logit)
        if use_diff:
            for k in range(num_scales):
                last_block.set_ablation("diff", k)
                ablated_logit = _forward_logit(model, x, target_class)
                drops.append(base_logit - ablated_logit)
        last_block.set_ablation(None, None)
        last_block.enable_analysis(True)

        w_signed = np.asarray(drops, dtype=np.float32)
        w_pos_norm = _safe_norm(np.maximum(w_signed, 0.0))
        w_neg_norm = _safe_norm(np.maximum(-w_signed, 0.0))
        w_signed_norm = _safe_signed_norm(w_signed)

        total_pos = (w_pos_norm[:, None] * maps_pos_np).sum(axis=0).astype(np.float32)
        total_neg = (w_neg_norm[:, None] * maps_neg_np).sum(axis=0).astype(np.float32)
        total_signed = (w_signed_norm[:, None] * maps_signed_np).sum(axis=0).astype(np.float32)

        subj_name = _normalize_subj_id(subj)
        out_path = os.path.join(save_dir, f"subj_{subj_name}_y{true}.npz")
        np.savez_compressed(
            out_path,
            subjId=str(subj),
            y_true=true,
            y_pred=pred,
            class_explained=int(target_class),
            stream_names=np.array(names, dtype=object),
            weights_signed=w_signed,
            weights_pos_norm=w_pos_norm,
            weights_neg_norm=w_neg_norm,
            weights_signed_norm=w_signed_norm,
            maps_signed=maps_signed_np,
            maps_pos=maps_pos_np,
            maps_neg=maps_neg_np,
            map_total_pos=total_pos,
            map_total_neg=total_neg,
            map_total_signed=total_signed,
            maps_pathway_gradcam=maps_gradcam_np,
            map_pathway_gradcam=pathway_gradcam_np,
        )

        n_kept += 1
        sum_w_signed += w_signed.astype(np.float64)
        sum_w_posnorm += w_pos_norm.astype(np.float64)
        sum_w_negnorm += w_neg_norm.astype(np.float64)
        sum_w_signednorm += w_signed_norm.astype(np.float64)
        sum_maps_signed += maps_signed_np.astype(np.float64)
        sum_maps_pos += maps_pos_np.astype(np.float64)
        sum_maps_neg += maps_neg_np.astype(np.float64)
        sum_maps_pathway_gradcam += maps_gradcam_np.astype(np.float64)
        sum_total_pos += total_pos.astype(np.float64)
        sum_total_neg += total_neg.astype(np.float64)
        sum_total_signed += total_signed.astype(np.float64)
        sum_pathway_gradcam += pathway_gradcam_np.astype(np.float64)

    def _mean_or_zero(arr_sum):
        if n_kept > 0:
            return (arr_sum / float(n_kept)).astype(np.float32)
        return arr_sum.astype(np.float32)

    np.savez_compressed(
        os.path.join(save_dir, "group_summary.npz"),
        n_subjects=int(n_kept),
        stream_names=np.array(names, dtype=object),
        mean_weights_signed=_mean_or_zero(sum_w_signed),
        mean_weights_pos_norm=_mean_or_zero(sum_w_posnorm),
        mean_weights_neg_norm=_mean_or_zero(sum_w_negnorm),
        mean_weights_signed_norm=_mean_or_zero(sum_w_signednorm),
        mean_maps_signed=_mean_or_zero(sum_maps_signed),
        mean_maps_pos=_mean_or_zero(sum_maps_pos),
        mean_maps_neg=_mean_or_zero(sum_maps_neg),
        mean_maps_pathway_gradcam=_mean_or_zero(sum_maps_pathway_gradcam),
        mean_total_pos=_mean_or_zero(sum_total_pos),
        mean_total_neg=_mean_or_zero(sum_total_neg),
        mean_total_signed=_mean_or_zero(sum_total_signed),
        mean_pathway_gradcam=_mean_or_zero(sum_pathway_gradcam),
    )

    for block in model.blocks:
        block.enable_analysis(False)
        block.set_ablation(None, None)

    return {"n_subjects": int(n_kept), "save_dir": save_dir}
