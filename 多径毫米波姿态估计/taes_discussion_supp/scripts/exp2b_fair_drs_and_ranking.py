#!/usr/bin/env python3
"""Experiment 2B: Autonomous Top-K Query Ranking vs Oracle-3D vs Random on Fair-Retrain M0 & Full (18.13 cm),
plus DRS Attention Modulation Interventions (Learned, Support-Only, Bypass, Random-Permuted, Adversarial).
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Subset

PROJECT = Path("/home/jlh/raptr")
FAIR_ROOT = PROJECT / "logs/hiber_fair_retrain_m0_full_20261015_v1"
OUT_DIR = PROJECT / "logs/taes_discussion_supp_20261203/exp2_interventions"
IDX_HASH = "34bfca8f62ca28cc01031befac5aa89ed2dc0b81336600e2e5b4095a85257b1d"

MODELS = {
    "M0_fair": {
        "code": PROJECT / "code/hiber_decoder_layout_fix_20261015_v1/m0",
        "cfg": FAIR_ROOT / "M0/config.yaml",
        "ckpt": FAIR_ROOT / "M0/checkpoints/best.ckpt",
        "sha": "c8f733f312f6a6f2a7dc74ba25039f3b9bfc2a64b6abdf635e8de3dc1202d09c",
    },
    "Full_fair": {
        "code": PROJECT / "code/hiber_decoder_layout_fix_20261015_v1/extended",
        "cfg": FAIR_ROOT / "Full/config.yaml",
        "ckpt": FAIR_ROOT / "Full/checkpoints/best.ckpt",
        "sha": "a6fa2c9ad52b8e618bc4b2457bc5059d212eb74a25bbe3e03919a15cedcf87b5",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_native_layout(seq: torch.Tensor, view: str) -> torch.Tensor:
    chunks = []
    for i in range(seq.shape[0]):
        parts = []
        for t in range(0, seq.shape[1], 2):
            x = seq[i, t : t + 2].contiguous()
            if view == "ver":
                x = x.permute(1, 2, 0).contiguous().permute(2, 0, 1)
            x = torch.log(torch.nan_to_num(x, nan=1e-12).clamp_min(1e-12))
            parts.append((x - torch.mean(x)) / torch.std(x).clamp_min(1e-6))
        chunks.append(torch.cat(parts, dim=0))
    return torch.stack(chunks, dim=0)


def native_raw_average(seq: torch.Tensor) -> torch.Tensor:
    w = torch.tensor([0.7 ** (seq.shape[1] - 1 - j) for j in range(seq.shape[1])], dtype=seq.dtype, device=seq.device)
    w = w / w.sum()
    return torch.stack([(w.view(-1, 1, 1) * x).sum(0, keepdim=True) for x in seq], dim=0)


def inject_multipath(batch: dict, alpha: float) -> dict:
    if alpha == 0.0:
        return batch
    z = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
    for view in ("hor", "ver"):
        src = torch.nan_to_num(z["raw_hm_" + view + "_seq"], nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        delayed = torch.zeros_like(src)
        delayed[..., 12:, :] = src[..., :-12, :]
        seq = src + float(alpha) * delayed
        z["raw_hm_" + view + "_seq"] = seq
        z["raw_hm_" + view] = native_raw_average(seq)
        z["hm_" + view] = normalize_native_layout(seq, view)
    return z


def pair_mpjpe_sum(pred_set: np.ndarray, gt_set: np.ndarray) -> tuple[float, np.ndarray]:
    p_count = pred_set.shape[0]
    g_count = gt_set.shape[0]
    costs = np.zeros((p_count, g_count), dtype=np.float64)
    for pi in range(p_count):
        for gi in range(g_count):
            costs[pi, gi] = np.linalg.norm(pred_set[pi] - gt_set[gi], axis=-1).mean()
    row_ind, col_ind = linear_sum_assignment(costs)
    order = np.argsort(col_ind)
    row_ind = row_ind[order]
    col_ind = col_ind[order]
    joint_err = np.linalg.norm(pred_set[row_ind] - gt_set[col_ind], axis=-1)
    return float(joint_err.sum()), row_ind


def select_diverse_topk(cls_scores_b: np.ndarray, poses_b: np.ndarray, k: int, min_root_dist_m: float = 0.40) -> np.ndarray:
    order = np.argsort(-cls_scores_b)
    roots = 0.5 * (poses_b[:, 8, :] + poses_b[:, 11, :])
    chosen = []
    for idx in order:
        if len(chosen) == k:
            break
        if all(np.linalg.norm(roots[idx] - roots[c]) >= min_root_dist_m for c in chosen):
            chosen.append(int(idx))
    if len(chosen) < k:
        for idx in order:
            if int(idx) not in chosen:
                chosen.append(int(idx))
                if len(chosen) == k:
                    break
    return np.array(chosen, dtype=np.int64)


def load_fair_model(label: str):
    spec = MODELS[label]
    assert sha256(spec["ckpt"]) == spec["sha"]
    for mod_name in list(sys.modules.keys()):
        if mod_name == "src" or mod_name.startswith("src."):
            del sys.modules[mod_name]
    if str(spec["code"]) in sys.path:
        sys.path.remove(str(spec["code"]))
    sys.path.insert(0, str(spec["code"]))

    import hydra
    from src.data.hiber_dataset import hiber_collate
    from src.models.raptr_lightning_module import RAPTRLightningModule
    from src.utils.vis_utils import prepare_visualization_data

    cfg = OmegaConf.load(spec["cfg"])
    cfg.eval_figs_dir = str(OUT_DIR / f"_unused_{label}")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False

    dm = hydra.utils.instantiate(cfg.data)
    dm.setup("validate")
    ds = dm.data_val
    assert len(ds) == 5155
    ids = np.linspace(0, len(ds) - 1, 256, dtype=np.int64).tolist()
    assert hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest() == IDX_HASH

    mod = RAPTRLightningModule(cfg)
    ck = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
    mod.load_state_dict(ck["state_dict"], strict=True)
    del ck
    mod.model.drs_warmup_factor = mod.drs_inference_factor
    mod.model.uncertainty_graph_factor = 1.0
    mod = mod.cuda().eval()
    return mod, ds, ids, hiber_collate, prepare_visualization_data


def eval_autonomous_vs_oracle(label: str) -> dict:
    mod, ds, ids, hiber_collate, prepare_visualization_data = load_fair_model(label)
    loader = DataLoader(Subset(ds, ids), batch_size=16, shuffle=False, num_workers=0, collate_fn=hiber_collate)
    batches = list(loader)
    res = {}

    for sev in [0.0, 0.25, 0.50, 0.75]:
        skey = "clean" if sev == 0.0 else f"{sev:.2f}"
        sums = {
            "weak2d_matched_cm": 0.0,
            "autonomous_topk_cm": 0.0,
            "autonomous_diverse_topk_cm": 0.0,
            "oracle_3d_query_cm": 0.0,
            "random_query_cm": 0.0,
        }
        hits = {"top1_oracle_hit": 0, "topk_oracle_recall": 0, "diverse_oracle_recall": 0}
        total_people = 0
        total_frames = 0
        rng = np.random.default_rng(12345)

        with torch.inference_mode():
            for b in batches:
                z_cpu = inject_multipath(b, sev)
                z = {k: v.cuda() if torch.is_tensor(v) else v for k, v in z_cpu.items()}
                out = mod.model(z)
                vis = prepare_visualization_data(z, out[1], out[3], out[2], out[4], out[5], mod.num_keypoints, mod.protocol)

                core = mod.model
                first = core.forward_first(z["hm_hor"], z["hm_ver"])
                cls_scores = first[0][-1].squeeze(-1).sigmoid()  # (B, 10)
                kpt_refs = first[1][-1]
                B_cur, Q_cur = kpt_refs.shape[:2]
                flat_refs = kpt_refs.reshape(B_cur * Q_cur, -1)
                img_inds = torch.arange(B_cur, device=flat_refs.device).repeat_interleave(Q_cur)
                outputs_kpts, _, out_img_inds = core.decode_refined_queries(
                    first[2],
                    first[3],
                    flat_refs,
                    img_inds,
                    first[4],
                    raw_hm_hor=z.get("raw_hm_hor"),
                    raw_hm_ver=z.get("raw_hm_ver"),
                    raw_hm_hor_seq=z.get("raw_hm_hor_seq"),
                    raw_hm_ver_seq=z.get("raw_hm_ver_seq"),
                )
                _, ref_world_stack = core.project_refined_queries(outputs_kpts[-1:], out_img_inds, z["view_ids"])
                ref_np = ref_world_stack[-1].reshape(B_cur, Q_cur, core.num_keypoints, 3).detach().cpu().numpy()
                cls_np = cls_scores.detach().cpu().numpy()

                for b_idx, p_weak, t_gt in zip(torch.unique(out[5]).cpu().tolist(), vis["preds_3d_grouped"], vis["kpts_3d_selected"], strict=True):
                    p_weak_np = p_weak.detach().cpu().numpy()
                    gt_np = t_gt.detach().cpu().numpy()
                    g_count = gt_np.shape[0]
                    total_people += g_count
                    total_frames += 1

                    sw, _ = pair_mpjpe_sum(p_weak_np, gt_np)
                    sums["weak2d_matched_cm"] += sw

                    so, o_inds = pair_mpjpe_sum(ref_np[b_idx], gt_np)
                    sums["oracle_3d_query_cm"] += so
                    o_set = set(o_inds.tolist())

                    tk_inds = np.argsort(-cls_np[b_idx])[:g_count]
                    stk, _ = pair_mpjpe_sum(ref_np[b_idx, tk_inds], gt_np)
                    sums["autonomous_topk_cm"] += stk
                    hits["topk_oracle_recall"] += len(set(tk_inds.tolist()) & o_set)

                    if int(np.argmax(cls_np[b_idx])) in o_set:
                        hits["top1_oracle_hit"] += 1

                    div_inds = select_diverse_topk(cls_np[b_idx], ref_np[b_idx], g_count)
                    sdiv, _ = pair_mpjpe_sum(ref_np[b_idx, div_inds], gt_np)
                    sums["autonomous_diverse_topk_cm"] += sdiv
                    hits["diverse_oracle_recall"] += len(set(div_inds.tolist()) & o_set)

                    r_inds = rng.choice(Q_cur, size=g_count, replace=False)
                    sr, _ = pair_mpjpe_sum(ref_np[b_idx, r_inds], gt_np)
                    sums["random_query_cm"] += sr

        denom = total_people * 14.0
        res[skey] = {k: 100.0 * v / denom for k, v in sums.items()}
        res[skey]["top1_oracle_hit_rate"] = hits["top1_oracle_hit"] / max(total_frames, 1)
        res[skey]["topk_oracle_recall"] = hits["topk_oracle_recall"] / max(total_people, 1)
        res[skey]["diverse_oracle_recall"] = hits["diverse_oracle_recall"] / max(total_people, 1)
        print(f"[EXP2B FairRank] {label} {skey}: {json.dumps(res[skey])}", flush=True)
    del mod
    gc.collect()
    torch.cuda.empty_cache()
    return res


def eval_drs_gate_interventions_on_full() -> dict:
    """Inspect learned DRS gate values and test-time interventions on Full_fair."""
    mod, ds, ids, hiber_collate, prepare_visualization_data = load_fair_model("Full_fair")
    loader = DataLoader(Subset(ds, ids), batch_size=16, shuffle=False, num_workers=0, collate_fn=hiber_collate)
    batches = list(loader)

    gate_info = {}
    for li, layer in enumerate(mod.model.raptr_transformer.joint_decoder.layers):
        ca = layer.cross_attn
        gate_info[f"layer_{li}"] = {
            "drs_zero_strength_raw": float(ca.drs_zero_strength_raw.detach().cpu().item()),
            "drs_strength_logit": float(ca.drs_strength_logit.detach().cpu().item()),
        }
    print(f"[EXP2B DRS Gates] {json.dumps(gate_info)}", flush=True)

    # Test modes:
    # 1. learned_drs: exact trained Full_fair
    # 2. bypass_drs: enable_drs_gate = False
    # 3. support_only_no_range: range_agreement = 1 (zero range disagreement penalty)
    # 4. random_corrupted_raw_prior: shuffle spatial locations of raw_hm_hor/ver passed ONLY into DRS prior (keeping backbone memory intact!)
    modes = ["learned_drs", "support_only_no_range", "bypass_drs", "shuffled_drs_heatmap"]
    out_modes = {"gate_parameters": gate_info, "modes": {}}

    orig_range_stats = [
        layer.cross_attn._local_range_statistics for layer in mod.model.raptr_transformer.joint_decoder.layers
    ]

    for mode in modes:
        out_modes["modes"][mode] = {}
        # Configure mode
        mod.model.enable_drs_gate = (mode != "bypass_drs")
        for li, layer in enumerate(mod.model.raptr_transformer.joint_decoder.layers):
            if mode == "support_only_no_range":
                def zero_gap_range_stats(heatmap, locations, radius):
                    shape = locations.shape[:-1]
                    zeros = torch.zeros(shape, dtype=heatmap.dtype, device=heatmap.device)
                    ones = torch.ones(shape, dtype=heatmap.dtype, device=heatmap.device)
                    return zeros, ones
                layer.cross_attn._local_range_statistics = zero_gap_range_stats
            else:
                layer.cross_attn._local_range_statistics = orig_range_stats[li]

        for sev in [0.0, 0.25, 0.50, 0.75]:
            skey = "clean" if sev == 0.0 else f"{sev:.2f}"
            err_sum = 0.0
            total_people = 0
            rng = torch.Generator(device="cpu").manual_seed(12345)
            with torch.inference_mode():
                for b in batches:
                    z_cpu = inject_multipath(b, sev)
                    if mode == "shuffled_drs_heatmap":
                        # Permute spatial patches of raw_hm ONLY (backbone still receives intact hm_hor/hm_ver!)
                        for v in ("hor", "ver"):
                            perm_r = torch.randperm(160, generator=rng)
                            perm_c = torch.randperm(200, generator=rng)
                            z_cpu["raw_hm_" + v] = z_cpu["raw_hm_" + v][..., perm_r, :][..., :, perm_c]
                            z_cpu["raw_hm_" + v + "_seq"] = z_cpu["raw_hm_" + v + "_seq"][..., perm_r, :][..., :, perm_c]
                    z = {k: v.cuda() if torch.is_tensor(v) else v for k, v in z_cpu.items()}
                    out = mod.model(z)
                    vis = prepare_visualization_data(z, out[1], out[3], out[2], out[4], out[5], mod.num_keypoints, mod.protocol)
                    for p, t in zip(vis["preds_3d_grouped"], vis["kpts_3d_selected"], strict=True):
                        costs = p.new_zeros((p.shape[0], t.shape[0]))
                        for pi in range(p.shape[0]):
                            for ti in range(t.shape[0]):
                                costs[pi, ti] = torch.linalg.vector_norm(p[pi] - t[ti], dim=-1).mean()
                        pp, tt = linear_sum_assignment(costs.detach().cpu().numpy())
                        order = np.argsort(tt)
                        pp, tt = pp[order], tt[order]
                        err = torch.linalg.vector_norm(p[torch.as_tensor(pp, device=p.device)] - t[torch.as_tensor(tt, device=t.device)], dim=-1)
                        err_sum += float(err.sum().cpu())
                        total_people += int(len(t))
            out_modes["modes"][mode][skey] = 100.0 * err_sum / (total_people * 14.0)
        print(f"[EXP2B DRSMode] {mode}: {json.dumps(out_modes['modes'][mode])}", flush=True)

    # Restore
    mod.model.enable_drs_gate = True
    for li, layer in enumerate(mod.model.raptr_transformer.joint_decoder.layers):
        layer.cross_attn._local_range_statistics = orig_range_stats[li]
    del mod
    gc.collect()
    torch.cuda.empty_cache()
    return out_modes


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "fair_ranking_controls": {
            "M0_fair": eval_autonomous_vs_oracle("M0_fair"),
            "Full_fair": eval_autonomous_vs_oracle("Full_fair"),
        },
        "drs_interventions_on_full": eval_drs_gate_interventions_on_full(),
    }
    (OUT_DIR / "exp2b_fair_ranking_and_drs.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("EXP2B_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
