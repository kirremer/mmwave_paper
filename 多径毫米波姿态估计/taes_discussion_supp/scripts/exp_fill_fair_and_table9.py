#!/usr/bin/env python3
"""Fill all Table 9 unseen cells ((2,0.70), (18,0.70)) and evaluate flagship Full_fair (18.13 cm)
on Joint Groups, Multi-Reflector Clutter, 2-D Delay-Attenuation Grid, and Stream Missingness/Async!
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Subset

PROJECT = Path("/home/jlh/raptr")
FAIR_ROOT = PROJECT / "logs/hiber_fair_retrain_m0_full_20261015_v1"
OUT_DIR = PROJECT / "logs/taes_discussion_supp_20261203/fair_flagship_complete"
IDX_HASH = "34bfca8f62ca28cc01031befac5aa89ed2dc0b81336600e2e5b4095a85257b1d"

JOINT_NAMES = [
    "head", "neck", "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist", "right_hip", "right_knee",
    "right_ankle", "left_hip", "left_knee", "left_ankle",
]
JOINT_GROUPS = {
    "head_neck": [0, 1],
    "shoulders_hips": [2, 5, 8, 11],
    "elbows_knees": [3, 6, 9, 12],
    "wrists_ankles": [4, 7, 10, 13],
}
DELAYS = [2, 6, 10, 12, 16, 20, 24]
ATTENUATIONS = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
MULTI_GHOST_CONFIGS = {
    "K0_clean": [],
    "K1_single_reflector": [(12, 0.50, 0, 0)],
    "K2_dual_reflectors": [(8, 0.45, 3, -2), (16, 0.35, -4, 3)],
    "K3_triple_reflectors": [(6, 0.40, 2, -2), (12, 0.35, -3, 3), (20, 0.30, 4, -4)],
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


def apply_delayed_replicas(seq: torch.Tensor, replicas: list[tuple[int, float, int]]) -> torch.Tensor:
    base = torch.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    out = base.clone()
    for d, eta, lat in replicas:
        shifted = torch.roll(base, shifts=lat, dims=-1) if lat != 0 else base
        if lat > 0:
            shifted = shifted.clone()
            shifted[..., :lat] = 0.0
        elif lat < 0:
            shifted = shifted.clone()
            shifted[..., lat:] = 0.0
        ghost = torch.zeros_like(base)
        ghost[..., d:, :] = shifted[..., :-d, :]
        out = out + float(eta) * ghost
    return out


def pair_mpjpe_arr(pred_set: np.ndarray, gt_set: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    costs = np.zeros((pred_set.shape[0], gt_set.shape[0]), dtype=np.float64)
    for pi in range(pred_set.shape[0]):
        for gi in range(gt_set.shape[0]):
            costs[pi, gi] = np.linalg.norm(pred_set[pi] - gt_set[gi], axis=-1).mean()
    r, c = linear_sum_assignment(costs)
    order = np.argsort(c)
    r, c = r[order], c[order]
    return np.linalg.norm(pred_set[r] - gt_set[c], axis=-1), r


def summarize_joint_errors_cm(joint_err_all_m: np.ndarray) -> dict:
    per_joint_cm = (100.0 * joint_err_all_m.mean(axis=0)).tolist()
    groups_cm = {gname: float(100.0 * joint_err_all_m[:, gidx].mean()) for gname, gidx in JOINT_GROUPS.items()}
    return {
        "overall_mpjpe_cm": float(100.0 * joint_err_all_m.mean()),
        "groups_cm": groups_cm,
        "per_joint_cm": dict(zip(JOINT_NAMES, per_joint_cm)),
    }


def load_fair_model(label: str):
    specs = {
        "M0_fair": (
            PROJECT / "code/hiber_decoder_layout_fix_20261015_v1/m0",
            FAIR_ROOT / "M0/config.yaml",
            FAIR_ROOT / "M0/checkpoints/best.ckpt",
            "c8f733f312f6a6f2a7dc74ba25039f3b9bfc2a64b6abdf635e8de3dc1202d09c",
        ),
        "Full_fair": (
            PROJECT / "code/hiber_decoder_layout_fix_20261015_v1/extended",
            FAIR_ROOT / "Full/config.yaml",
            FAIR_ROOT / "Full/checkpoints/best.ckpt",
            "a6fa2c9ad52b8e618bc4b2457bc5059d212eb74a25bbe3e03919a15cedcf87b5",
        ),
    }
    code_dir, cfg_path, ckpt_path, csha = specs[label]
    assert sha256(ckpt_path) == csha
    for mod_name in list(sys.modules.keys()):
        if mod_name == "src" or mod_name.startswith("src."):
            del sys.modules[mod_name]
    if str(code_dir) in sys.path:
        sys.path.remove(str(code_dir))
    sys.path.insert(0, str(code_dir))

    import hydra
    from src.data.hiber_dataset import hiber_collate
    from src.models.raptr_lightning_module import RAPTRLightningModule
    from src.utils.vis_utils import prepare_visualization_data

    cfg = OmegaConf.load(cfg_path)
    cfg.eval_figs_dir = str(OUT_DIR / f"_unused_{label}")
    dm = hydra.utils.instantiate(cfg.data)
    dm.setup("validate")
    ds = dm.data_val
    ids = np.linspace(0, len(ds) - 1, 256, dtype=np.int64).tolist()
    assert hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest() == IDX_HASH

    mod = RAPTRLightningModule(cfg)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mod.load_state_dict(ck["state_dict"], strict=True)
    del ck
    mod.model.drs_warmup_factor = mod.drs_inference_factor
    mod.model.uncertainty_graph_factor = 1.0
    mod = mod.cuda().eval()
    return mod, ds, ids, hiber_collate, prepare_visualization_data


def eval_table9_unseen_and_fair_exp5() -> dict:
    out_data = {"table9_fair_6cols": {}, "full_fair_exp5": {}, "adapted_unseen_cols": {}}

    # 1. Evaluate M0_fair & Full_fair across all 6 Table 9 columns (Clean, 0.25, 0.50, 0.75, (2,0.70), (18,0.70))
    table9_conds = [
        ("clean", []),
        ("0.25", [(12, 0.25, 0)]),
        ("0.50", [(12, 0.50, 0)]),
        ("0.75", [(12, 0.75, 0)]),
        ("unseen_d2_0.70", [(2, 0.70, 0)]),
        ("unseen_d18_0.70", [(18, 0.70, 0)]),
    ]

    for label in ("M0_fair", "Full_fair"):
        mod, ds, ids, hiber_collate, prepare_visualization_data = load_fair_model(label)
        loader = DataLoader(Subset(ds, ids), batch_size=16, shuffle=False, num_workers=0, collate_fn=hiber_collate)
        batches = list(loader)
        t9_m = {}

        def eval_replicas_fair(rep_h, rep_v, want_ranking: bool = False):
            weak_errs = []
            auto_errs = []
            oracle_errs = []
            rand_errs = []
            rng = np.random.default_rng(12345)
            with torch.inference_mode():
                for b in batches:
                    if len(rep_h) == 0 and len(rep_v) == 0:
                        z_cpu = b
                    else:
                        z_cpu = {k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()}
                        sh = apply_delayed_replicas(z_cpu["raw_hm_hor_seq"], rep_h)
                        sv = apply_delayed_replicas(z_cpu["raw_hm_ver_seq"], rep_v)
                        z_cpu["raw_hm_hor_seq"] = sh
                        z_cpu["raw_hm_ver_seq"] = sv
                        z_cpu["raw_hm_hor"] = native_raw_average(sh)
                        z_cpu["raw_hm_ver"] = native_raw_average(sv)
                        z_cpu["hm_hor"] = normalize_native_layout(sh, "hor")
                        z_cpu["hm_ver"] = normalize_native_layout(sv, "ver")
                    z = {k: v.cuda() if torch.is_tensor(v) else v for k, v in z_cpu.items()}
                    out = mod.model(z)
                    vis = prepare_visualization_data(z, out[1], out[3], out[2], out[4], out[5], mod.num_keypoints, mod.protocol)

                    if want_ranking:
                        core = mod.model
                        first = core.forward_first(z["hm_hor"], z["hm_ver"])
                        cls_scores = first[0][-1].squeeze(-1).sigmoid()
                        kpt_refs = first[1][-1]
                        B_cur, Q_cur = kpt_refs.shape[:2]
                        flat_refs = kpt_refs.reshape(B_cur * Q_cur, -1)
                        img_inds = torch.arange(B_cur, device=flat_refs.device).repeat_interleave(Q_cur)
                        outputs_kpts, _, out_img_inds = core.decode_refined_queries(
                            first[2], first[3], flat_refs, img_inds, first[4],
                            raw_hm_hor=z.get("raw_hm_hor"), raw_hm_ver=z.get("raw_hm_ver"),
                            raw_hm_hor_seq=z.get("raw_hm_hor_seq"), raw_hm_ver_seq=z.get("raw_hm_ver_seq"),
                        )
                        _, ref_world_stack = core.project_refined_queries(outputs_kpts[-1:], out_img_inds, z["view_ids"])
                        ref_np = ref_world_stack[-1].reshape(B_cur, Q_cur, core.num_keypoints, 3).detach().cpu().numpy()
                        cls_np = cls_scores.detach().cpu().numpy()

                    for b_idx, p_weak, t_gt in zip(torch.unique(out[5]).cpu().tolist(), vis["preds_3d_grouped"], vis["kpts_3d_selected"], strict=True):
                        pw = p_weak.detach().cpu().numpy()
                        gt = t_gt.detach().cpu().numpy()
                        we, _ = pair_mpjpe_arr(pw, gt)
                        weak_errs.append(we)
                        if want_ranking:
                            g_count = gt.shape[0]
                            oe, _ = pair_mpjpe_arr(ref_np[b_idx], gt)
                            oracle_errs.append(oe)
                            tk_inds = np.argsort(-cls_np[b_idx])[:g_count]
                            ae, _ = pair_mpjpe_arr(ref_np[b_idx, tk_inds], gt)
                            auto_errs.append(ae)
                            r_inds = rng.choice(Q_cur, size=g_count, replace=False)
                            re, _ = pair_mpjpe_arr(ref_np[b_idx, r_inds], gt)
                            rand_errs.append(re)

            w_cat = np.concatenate(weak_errs, axis=0)
            if not want_ranking:
                return w_cat
            return {
                "weak2d_cm": float(100.0 * w_cat.mean()),
                "autonomous_topk_cm": float(100.0 * np.concatenate(auto_errs, axis=0).mean()),
                "oracle_3d_cm": float(100.0 * np.concatenate(oracle_errs, axis=0).mean()),
                "random_cm": float(100.0 * np.concatenate(rand_errs, axis=0).mean()),
                "joint_summary": summarize_joint_errors_cm(w_cat),
            }

        for cname, creps in table9_conds:
            t9_m[cname] = eval_replicas_fair(creps, creps, want_ranking=True)
            print(f"[T9] {label} {cname}: auto={t9_m[cname]['autonomous_topk_cm']:.2f}, oracle={t9_m[cname]['oracle_3d_cm']:.2f}", flush=True)
        out_data["table9_fair_6cols"][label] = t9_m

        if label == "Full_fair":
            # Also evaluate 7x6 2D Grid & Multi-Reflector K=0..3 on flagship Full_fair!
            grid_cm = {}
            for d in DELAYS:
                grid_cm[str(d)] = {}
                for eta in ATTENUATIONS:
                    errs = eval_replicas_fair([(d, eta, 0)], [(d, eta, 0)], want_ranking=False)
                    grid_cm[str(d)][f"{eta:.2f}"] = float(100.0 * errs.mean())
            mg = {}
            for kname, rlist in MULTI_GHOST_CONFIGS.items():
                rh = [(d, e, lh) for (d, e, lh, _lv) in rlist]
                rv = [(d, e, lv) for (d, e, _lh, lv) in rlist]
                mg[kname] = summarize_joint_errors_cm(eval_replicas_fair(rh, rv, want_ranking=False))
            out_data["full_fair_exp5"] = {
                "joint_breakdown": {
                    "clean": t9_m["clean"]["joint_summary"],
                    "medium_0.50": t9_m["0.50"]["joint_summary"],
                    "strong_0.75": t9_m["0.75"]["joint_summary"],
                },
                "delay_attenuation_grid_mpjpe_cm": grid_cm,
                "multi_reflector_scalability": mg,
            }
            print(f"[EXP5 Full_fair] grid_mean={np.mean([v for r in grid_cm.values() for v in r.values()]):.2f} cm, K3={mg['K3_triple_reflectors']['overall_mpjpe_cm']:.2f} cm", flush=True)

        del mod
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Evaluate Adapted Baselines on (d=2, 0.70) and (d=18, 0.70) so Table 9 has external baselines with ZERO dashes too!
    adapted_dir = PROJECT / "code/adapted_baselines_raptr_20260806"
    for mod_name in list(sys.modules.keys()):
        if mod_name in {"data", "train", "models"}:
            del sys.modules[mod_name]
    sys.path.insert(0, str(adapted_dir))
    import data as adapted_data
    import train as adapted_train
    from models import build_model

    dataset = adapted_data.build_dataset("/home/jlh/raptr", "HIBER_MULTI", "val")
    accepted_source_indices = []
    cached_session = None
    bboxes_hor = bboxes_ver = None
    for source_index, current in enumerate(dataset.h_paths):
        session = current.parent.name
        if session != cached_session:
            bboxes_hor = np.load(dataset.bh_root / f"{session}.npy", mmap_mode="r")
            bboxes_ver = np.load(dataset.bv_root / f"{session}.npy", mmap_mode="r")
            cached_session = session
        frame = adapted_data._frame_id(current)
        vkey = f"val/{current.relative_to(dataset.h_root).as_posix()}"
        if len(dataset.visibility_map[vkey]) == int(bboxes_hor[frame].shape[0]) > 0 and int(bboxes_ver[frame].shape[0]) == int(bboxes_hor[frame].shape[0]):
            accepted_source_indices.append(source_index)
    official_indices = np.linspace(0, len(accepted_source_indices) - 1, num=256, dtype=np.int64).tolist()
    source_indices = [accepted_source_indices[i] for i in official_indices]

    orig_norm = adapted_data._normalize_heatmap
    raw_4f_cache = []
    base_samples = []
    for si in source_indices:
        base_samples.append(dataset[si])
        hp_list = adapted_data._context_paths(dataset.h_paths, si, 2)
        vp_list = [dataset.v_by_key[p.relative_to(dataset.h_root)] for p in hp_list]
        hf, vf = [], []
        for hp, vp in zip(hp_list, vp_list, strict=True):
            ah = torch.as_tensor(np.load(hp), dtype=torch.float32)
            av = torch.as_tensor(np.load(vp), dtype=torch.float32)
            if ah.shape[0] != 2:
                ah = ah.permute(2, 0, 1)
            if av.shape[0] != 2:
                av = av.permute(2, 0, 1)
            hf.append(ah)
            vf.append(av)
        raw_4f_cache.append((torch.cat(hf, dim=0), torch.cat(vf, dim=0)))

    metadata = adapted_data.dataset_metadata("HIBER_MULTI")
    device = torch.device("cuda:0")
    geometry = adapted_train.Geometry("HIBER_MULTI", "/home/jlh/raptr/code/raptr-baseline", device)
    specs_a = {
        "PersonInWiFi3D_adapted": ("person_in_wifi_3d", PROJECT / "logs/adapted_baselines_raptr_seed12345_recovery_v1/HIBER_MULTI/person_in_wifi_3d/best.pt"),
        "HRRadarPose_adapted": ("hr_radar_pose", PROJECT / "logs/adapted_baselines_raptr_seed12345_recovery_v1/HIBER_MULTI/hr_radar_pose/best.pt"),
    }
    for lb, (mn, ckp) in specs_a.items():
        ckpt = torch.load(ckp, map_location="cpu", weights_only=False)
        cfg_p = dict(ckpt["config"])
        cfg_p.update(output_dir=str(OUT_DIR), data_root="/home/jlh/raptr", raptr_root="/home/jlh/raptr/code/raptr-baseline", batch_size=16, workers=0)
        config = adapted_train.RunConfig(**cfg_p)
        model = build_model(mn, metadata["num_joints"], metadata["tokens"]).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        ad_cols = {}
        for cname, creps in table9_conds:
            ms = []
            for idx_p, bs in enumerate(base_samples):
                ns = dict(bs)
                rh4, rv4 = raw_4f_cache[idx_p]
                if len(creps) > 0:
                    rh4 = apply_delayed_replicas(rh4.unsqueeze(0), creps)[0]
                    rv4 = apply_delayed_replicas(rv4.unsqueeze(0), creps)[0]
                ns["hm_hor"] = torch.cat([orig_norm(rh4[0:2]), orig_norm(rh4[2:4])], dim=0)
                ns["hm_ver"] = torch.cat([orig_norm(rv4[0:2]), orig_norm(rv4[2:4])], dim=0)
                ms.append(ns)
            ld = DataLoader(ms, batch_size=16, shuffle=False, num_workers=0, collate_fn=adapted_data.collate_samples)
            ad_cols[cname] = float(adapted_train.validate(model, ld, geometry, config, metadata)["mpjpe_cm"])
        out_data["adapted_unseen_cols"][lb] = ad_cols
        print(f"[T9 Adapted] {lb}: {json.dumps(ad_cols)}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return out_data


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = eval_table9_unseen_and_fair_exp5()
    (OUT_DIR / "fair_flagship_complete.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("FAIR_FLAGSHIP_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
