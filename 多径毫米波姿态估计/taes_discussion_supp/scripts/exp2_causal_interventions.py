#!/usr/bin/env python3
"""Experiment 2: Controlled Interventions on Query Selection, DRS Modulation, and Leave-One-Out Attribution."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Subset

PROJECT = Path("/home/jlh/raptr")
OUT_DIR = PROJECT / "logs/taes_discussion_supp_20261203/exp2_interventions"
IDX_HASH = "34bfca8f62ca28cc01031befac5aa89ed2dc0b81336600e2e5b4095a85257b1d"

STAGES = {
    "M0": {
        "source": "radar-pose-transformer-multipath-weak-v1-v3r2-seed12345",
        "run": "hiber_multipath_weak_structural_v3r2_seed12345/multi/seed12345/baseline",
        "cp": "3739bae641136832e76337fe8664a8a85eaaa38f6403ae26544ba6578497ee22",
    },
    "M1": {
        "source": "radar-pose-transformer-hiber-temporal-ghost-v1",
        "run": "hiber_temporal_ghost_v1_seed12345/multi/seed12345/drs",
        "cp": "60946ba1428b1e68a6803bc2b8afe233c928ec9961dad2bd7730a54b19088be7",
    },
    "M2": {
        "source": "radar-pose-transformer-hiber-temporal-ghost-v1",
        "run": "hiber_temporal_ghost_v1_seed12345/multi/seed12345/temporal",
        "cp": "a4bef97477a84e238a3e8a97657d9c06a89df5831cf3cbbd0a9f67f9a3cc686b",
    },
    "M3": {
        "source": "radar-pose-transformer-hiber-temporal-ghost-v1",
        "run": "hiber_temporal_ghost_v1_seed12345/multi/seed12345/ghost",
        "cp": "2797178a4e3ab284dce4686269136b2bcfd31fcbe81b8df4f0c21c7694e81b45",
    },
    "M4": {
        "source": "radar-pose-transformer-hiber-temporal-ghost-v1",
        "run": "hiber_temporal_ghost_v1_seed12345/multi/seed12345/full",
        "cp": "5282c91326b64f06faf19bc1360d36158b58018d770e392e46fd3f2338724c68",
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


def add_shared_range_ghost(seq: torch.Tensor, severity: float, shift_bins: int = 12) -> torch.Tensor:
    if severity == 0.0:
        return seq.clone()
    src = torch.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    delayed = torch.zeros_like(src)
    delayed[..., shift_bins:, :] = src[..., :-shift_bins, :]
    return src + float(severity) * delayed


def inject_multipath(batch: dict, alpha: float) -> dict:
    if alpha == 0.0:
        return batch
    z = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
    for view in ("hor", "ver"):
        seq = add_shared_range_ghost(z["raw_hm_" + view + "_seq"], alpha, shift_bins=12)
        z["raw_hm_" + view + "_seq"] = seq
        z["raw_hm_" + view] = native_raw_average(seq)
        z["hm_" + view] = normalize_native_layout(seq, view)
    return z


def load_stage_module(stage_key: str):
    spec_info = STAGES[stage_key]
    source_dir = PROJECT / "code" / spec_info["source"]
    run_dir = PROJECT / "logs" / spec_info["run"]
    ckpt_path = run_dir / "checkpoints/best.ckpt"
    assert sha256(ckpt_path) == spec_info["cp"], f"SHA mismatch for {stage_key}"

    # Isolate imports per source_dir by clearing cached `src` modules
    for mod_name in list(sys.modules.keys()):
        if mod_name == "src" or mod_name.startswith("src.") or mod_name == "eval_hiber_official_val":
            del sys.modules[mod_name]
    if str(source_dir) in sys.path:
        sys.path.remove(str(source_dir))
    sys.path.insert(0, str(source_dir))

    from eval_hiber_official_val import prepare_official_val
    from src.data.hiber_dataset import hiber_collate
    from src.models.raptr_lightning_module import RAPTRLightningModule
    from src.utils.vis_utils import prepare_visualization_data

    cfg, dm = prepare_official_val(run_dir / ".hydra/config.yaml", OUT_DIR / f"_unused_{stage_key}")
    assert len(dm.data_val) == 5155 and dm.data_train is None and dm.data_test is None
    ids = np.linspace(0, len(dm.data_val) - 1, 256, dtype=np.int64).tolist()
    assert hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest() == IDX_HASH

    m = RAPTRLightningModule(cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(payload["state_dict"], strict=True)
    del payload
    m.model.drs_warmup_factor = m.drs_inference_factor
    m.model.uncertainty_graph_factor = 1.0
    m = m.cuda().eval()
    return m, dm.data_val, ids, hiber_collate, prepare_visualization_data


def decode_all_10_queries_3d_world(m, z: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (cls_scores [B,10], coarse_world_3d [B,10,14,3], refined_world_3d [B,10,14,3])."""
    core = m.model
    first = core.forward_first(z["hm_hor"], z["hm_ver"])
    all_cls_scores, all_kpt_preds, memory_hor, memory_ver, spatial_shapes = first
    cls_scores = all_cls_scores[-1].squeeze(-1).sigmoid()  # (B, 10)
    kpt_refs = all_kpt_preds[-1]  # (B, 10, 42) or (B, 10, 14, 3)
    batch_size, num_query = kpt_refs.shape[:2]
    flat_refs = kpt_refs.reshape(batch_size * num_query, -1)
    img_inds = torch.arange(batch_size, device=flat_refs.device).repeat_interleave(num_query)

    # Coarse 3D in world meters
    coarse_norm = kpt_refs.reshape(batch_size * num_query, core.num_keypoints, 3).unsqueeze(0)
    _, coarse_world_stack = core.project_refined_queries(coarse_norm, img_inds, z["view_ids"])
    coarse_world = coarse_world_stack[-1].reshape(batch_size, num_query, core.num_keypoints, 3)

    # Refined 3D in world meters for all 10 queries
    outputs_kpts, _, out_img_inds = core.decode_refined_queries(
        memory_hor,
        memory_ver,
        flat_refs,
        img_inds,
        spatial_shapes,
        raw_hm_hor=z.get("raw_hm_hor"),
        raw_hm_ver=z.get("raw_hm_ver"),
        raw_hm_hor_seq=z.get("raw_hm_hor_seq"),
        raw_hm_ver_seq=z.get("raw_hm_ver_seq"),
    )
    _, refined_world_stack = core.project_refined_queries(outputs_kpts[-1:], out_img_inds, z["view_ids"])
    refined_world = refined_world_stack[-1].reshape(batch_size, num_query, core.num_keypoints, 3)
    return cls_scores, coarse_world, refined_world


def pair_mpjpe_sum(pred_set: np.ndarray, gt_set: np.ndarray) -> tuple[float, np.ndarray]:
    """Match P predicted poses to P GT poses via Hungarian 3D MPJPE and return sum over all P*14 joints."""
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
    matched_pred = pred_set[row_ind]
    matched_gt = gt_set[col_ind]
    joint_err = np.linalg.norm(matched_pred - matched_gt, axis=-1)  # (G, 14)
    return float(joint_err.sum()), row_ind


def select_diverse_topk(cls_scores_b: np.ndarray, poses_b: np.ndarray, k: int, min_root_dist_m: float = 0.45) -> np.ndarray:
    """NMS-style top-k query selection by score to avoid picking duplicate queries on the same person."""
    order = np.argsort(-cls_scores_b)
    roots = 0.5 * (poses_b[:, 8, :] + poses_b[:, 11, :])  # mid-hip in meters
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


def evaluate_query_controls_for_stage(stage_key: str) -> dict:
    m, ds, ids, hiber_collate, prepare_visualization_data = load_stage_module(stage_key)
    loader = DataLoader(Subset(ds, ids), batch_size=32, shuffle=False, num_workers=0, collate_fn=hiber_collate)

    severities = [0.0, 0.25, 0.50, 0.75]
    stage_res = {}

    for sev in severities:
        sev_key = "clean" if sev == 0.0 else f"{sev:.2f}"
        sums = {
            "weak2d_matched_mpjpe_cm": 0.0,
            "topk_score_mpjpe_cm": 0.0,
            "topk_diverse_mpjpe_cm": 0.0,
            "oracle_query_mpjpe_cm": 0.0,
            "oracle_coarse_mpjpe_cm": 0.0,
            "random_query_mpjpe_cm": 0.0,
        }
        agreements = {
            "topk_matches_oracle_rate": 0,
            "topk_diverse_matches_oracle_rate": 0,
            "weak2d_matches_oracle_rate": 0,
            "top1_matches_best_oracle_rate": 0,
        }
        total_people = 0
        total_frames = 0
        rng = np.random.default_rng(12345)

        with torch.inference_mode():
            for batch in loader:
                z_cpu = inject_multipath(batch, sev)
                z = {k: v.cuda() if torch.is_tensor(v) else v for k, v in z_cpu.items()}

                # 1. Native weak-2D matched evaluation (exact Table IV metric)
                out = m.model(z)
                vis = prepare_visualization_data(z, out[1], out[3], out[2], out[4], out[5], m.num_keypoints, m.protocol)

                # 2. All-10-query evaluation
                cls_scores, coarse_world, refined_world = decode_all_10_queries_3d_world(m, z)
                cls_np = cls_scores.detach().cpu().numpy()
                coarse_np = coarse_world.detach().cpu().numpy()
                ref_np = refined_world.detach().cpu().numpy()

                unique_imgs = torch.unique(out[5]).cpu().tolist()
                for b_idx, p_weak, t_gt in zip(unique_imgs, vis["preds_3d_grouped"], vis["kpts_3d_selected"], strict=True):
                    p_weak_np = p_weak.detach().cpu().numpy()
                    gt_np = t_gt.detach().cpu().numpy()
                    g_count = gt_np.shape[0]
                    total_people += g_count
                    total_frames += 1

                    # Weak-2D matched
                    s_weak, _ = pair_mpjpe_sum(p_weak_np, gt_np)
                    sums["weak2d_matched_mpjpe_cm"] += s_weak

                    # Oracle-3D over all 10 refined queries
                    s_oracle, oracle_q_inds = pair_mpjpe_sum(ref_np[b_idx], gt_np)
                    sums["oracle_query_mpjpe_cm"] += s_oracle
                    oracle_set = set(oracle_q_inds.tolist())

                    # Oracle-3D over all 10 coarse queries
                    s_oracle_c, _ = pair_mpjpe_sum(coarse_np[b_idx], gt_np)
                    sums["oracle_coarse_mpjpe_cm"] += s_oracle_c

                    # Pure Top-K by classification score
                    topk_inds = np.argsort(-cls_np[b_idx])[:g_count]
                    s_topk, _ = pair_mpjpe_sum(ref_np[b_idx, topk_inds], gt_np)
                    sums["topk_score_mpjpe_cm"] += s_topk
                    agreements["topk_matches_oracle_rate"] += len(set(topk_inds.tolist()) & oracle_set)

                    # Top-1 agreement with any oracle human query
                    top1_q = int(np.argmax(cls_np[b_idx]))
                    if top1_q in oracle_set:
                        agreements["top1_matches_best_oracle_rate"] += 1

                    # Spatial-diverse Top-K by classification score
                    div_inds = select_diverse_topk(cls_np[b_idx], ref_np[b_idx], g_count)
                    s_div, _ = pair_mpjpe_sum(ref_np[b_idx, div_inds], gt_np)
                    sums["topk_diverse_mpjpe_cm"] += s_div
                    agreements["topk_diverse_matches_oracle_rate"] += len(set(div_inds.tolist()) & oracle_set)

                    # Random Query Selection (fixed seed, preserving cardinality g_count)
                    rand_inds = rng.choice(ref_np.shape[1], size=g_count, replace=False)
                    s_rand, _ = pair_mpjpe_sum(ref_np[b_idx, rand_inds], gt_np)
                    sums["random_query_mpjpe_cm"] += s_rand

        denom = total_people * 14.0
        stage_res[sev_key] = {
            k: 100.0 * v / denom for k, v in sums.items()
        }
        stage_res[sev_key]["top1_oracle_hit_rate"] = agreements["top1_matches_best_oracle_rate"] / max(total_frames, 1)
        stage_res[sev_key]["topk_oracle_recall"] = agreements["topk_matches_oracle_rate"] / max(total_people, 1)
        stage_res[sev_key]["topk_diverse_oracle_recall"] = agreements["topk_diverse_matches_oracle_rate"] / max(total_people, 1)
        stage_res[sev_key]["matched_people"] = total_people
        print(f"[EXP2 QueryControl] {stage_key} {sev_key}: {json.dumps(stage_res[sev_key])}", flush=True)

    return stage_res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {"query_selection_controls": {}, "loo_summary_cm": {}}

    for st in ["M0", "M1", "M2", "M3", "M4"]:
        all_results["query_selection_controls"][st] = evaluate_query_controls_for_stage(st)

    # Also extract clean formatted Leave-One-Out numbers from completed LOO summary.json
    loo_path = PROJECT / "logs/hiber_temporal_ghost_v1_loo_seed12345/summary.json"
    if loo_path.is_file():
        loo_raw = json.loads(loo_path.read_text())
        for mname, mdata in loo_raw.get("models", {}).items():
            row = {}
            if "official_val_clean" in mdata:
                row["official_clean_cm"] = 100.0 * float(mdata["official_val_clean"]["metrics"]["mpjpe"])
            if "fixed_subset_clean" in mdata:
                row["subset_clean_cm"] = 100.0 * float(mdata["fixed_subset_clean"]["metrics"]["mpjpe"])
            for sk, sv in mdata.get("seen_multipath", {}).items():
                row[f"seen_{sk}_cm"] = 100.0 * float(sv["metrics"]["mpjpe"])
            for uk, uv in mdata.get("unseen_multipath", {}).items():
                row[f"unseen_{uk}_cm"] = 100.0 * float(uv["metrics"]["mpjpe"])
            all_results["loo_summary_cm"][mname] = row

    out_path = OUT_DIR / "exp2_interventions_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print("EXP2_COMPLETE")


if __name__ == "__main__":
    main()
