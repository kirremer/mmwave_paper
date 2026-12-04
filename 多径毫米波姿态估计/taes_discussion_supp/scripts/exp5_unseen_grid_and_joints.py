#!/usr/bin/env python3
"""Experiment 5: 2-D Unseen Multipath Delay-Attenuation Grid, Multi-Ghost Scalability, and Anatomical Joint-Group Breakdown."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Subset

PROJECT = Path("/home/jlh/raptr")
OUT_DIR = PROJECT / "logs/taes_discussion_supp_20261203/exp5_grid_joints"
IDX_HASH = "34bfca8f62ca28cc01031befac5aa89ed2dc0b81336600e2e5b4095a85257b1d"

JOINT_NAMES = [
    "head",
    "neck",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_hip",
    "left_knee",
    "left_ankle",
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
    """replicas: list of (delay_bins, attenuation, lateral_shift)."""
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


def summarize_joint_errors_cm(joint_err_all_m: np.ndarray) -> dict:
    """joint_err_all_m has shape (N_people, 14) in meters."""
    per_joint_cm = (100.0 * joint_err_all_m.mean(axis=0)).tolist()
    groups_cm = {
        gname: float(100.0 * joint_err_all_m[:, gidx].mean())
        for gname, gidx in JOINT_GROUPS.items()
    }
    return {
        "overall_mpjpe_cm": float(100.0 * joint_err_all_m.mean()),
        "groups_cm": groups_cm,
        "per_joint_cm": dict(zip(JOINT_NAMES, per_joint_cm)),
    }


def summarize_from_adapted_validate(val_res: dict) -> dict:
    pj = {k: float(v) for k, v in val_res["per_joint_cm"].items()}
    groups_cm = {
        gname: float(np.mean([pj[JOINT_NAMES[idx]] for idx in gidx]))
        for gname, gidx in JOINT_GROUPS.items()
    }
    return {
        "overall_mpjpe_cm": float(val_res["mpjpe_cm"]),
        "groups_cm": groups_cm,
        "per_joint_cm": pj,
    }


def eval_raptr_checkpoint(label: str, source_sub: str, run_sub: str, cp_sha: str, run_grid: bool = True) -> dict:
    cache_file = OUT_DIR / f"_partial_{label}.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        print(f"[EXP5] Loaded cached {label}: clean={cached['joint_breakdown']['clean']['overall_mpjpe_cm']:.3f} cm", flush=True)
        return cached
    source_dir = PROJECT / "code" / source_sub
    run_dir = PROJECT / "logs" / run_sub
    ckpt_path = run_dir / "checkpoints/best.ckpt"
    assert sha256(ckpt_path) == cp_sha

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

    cfg, dm = prepare_official_val(run_dir / ".hydra/config.yaml", OUT_DIR / f"_unused_{label}")
    ds = dm.data_val
    ids = np.linspace(0, len(ds) - 1, 256, dtype=np.int64).tolist()
    assert hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest() == IDX_HASH

    m = RAPTRLightningModule(cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(payload["state_dict"], strict=True)
    del payload
    m.model.drs_warmup_factor = m.drs_inference_factor
    m.model.uncertainty_graph_factor = 1.0
    m = m.cuda().eval()

    loader = DataLoader(Subset(ds, ids), batch_size=16, shuffle=False, num_workers=0, collate_fn=hiber_collate)
    batches = list(loader)

    def run_replicas(rep_h: list[tuple[int, float, int]], rep_v: list[tuple[int, float, int]]) -> np.ndarray:
        all_errs = []
        with torch.inference_mode():
            for b in batches:
                if len(rep_h) == 0 and len(rep_v) == 0:
                    z = b
                else:
                    z = {k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()}
                    sh = apply_delayed_replicas(z["raw_hm_hor_seq"], rep_h)
                    sv = apply_delayed_replicas(z["raw_hm_ver_seq"], rep_v)
                    z["raw_hm_hor_seq"] = sh
                    z["raw_hm_ver_seq"] = sv
                    z["raw_hm_hor"] = native_raw_average(sh)
                    z["raw_hm_ver"] = native_raw_average(sv)
                    z["hm_hor"] = normalize_native_layout(sh, "hor")
                    z["hm_ver"] = normalize_native_layout(sv, "ver")
                z_gpu = {k: v.cuda() if torch.is_tensor(v) else v for k, v in z.items()}
                out = m.model(z_gpu)
                vis = prepare_visualization_data(z_gpu, out[1], out[3], out[2], out[4], out[5], m.num_keypoints, m.protocol)
                for p, t in zip(vis["preds_3d_grouped"], vis["kpts_3d_selected"], strict=True):
                    costs = p.new_zeros((p.shape[0], t.shape[0]))
                    for pi in range(p.shape[0]):
                        for ti in range(t.shape[0]):
                            costs[pi, ti] = torch.linalg.vector_norm(p[pi] - t[ti], dim=-1).mean()
                    pp, tt = linear_sum_assignment(costs.detach().cpu().numpy())
                    order = np.argsort(tt)
                    pp, tt = pp[order], tt[order]
                    err = torch.linalg.vector_norm(p[torch.as_tensor(pp, device=p.device)] - t[torch.as_tensor(tt, device=t.device)], dim=-1)
                    all_errs.append(err.detach().cpu().numpy())
        return np.concatenate(all_errs, axis=0)

    # 1. Clean + Standard Strong (d=12, eta=0.75) Joint-Group Breakdown
    clean_errs = run_replicas([], [])
    med_errs = run_replicas([(12, 0.50, 0)], [(12, 0.50, 0)])
    strong_errs = run_replicas([(12, 0.75, 0)], [(12, 0.75, 0)])

    # 2. 7 x 6 Delay-Attenuation Grid
    grid_cm = {}
    grid_distal_cm = {}
    if run_grid:
        for d in DELAYS:
            grid_cm[str(d)] = {}
            grid_distal_cm[str(d)] = {}
            for eta in ATTENUATIONS:
                errs = run_replicas([(d, eta, 0)], [(d, eta, 0)])
                grid_cm[str(d)][f"{eta:.2f}"] = float(100.0 * errs.mean())
                grid_distal_cm[str(d)][f"{eta:.2f}"] = float(100.0 * errs[:, JOINT_GROUPS["wrists_ankles"]].mean())

    # 3. Multi-Reflector Scalability (K=0, 1, 2, 3)
    multi_ghost = {}
    for kname, rlist in MULTI_GHOST_CONFIGS.items():
        rh = [(d, e, lh) for (d, e, lh, _lv) in rlist]
        rv = [(d, e, lv) for (d, e, _lh, lv) in rlist]
        errs = run_replicas(rh, rv)
        multi_ghost[kname] = summarize_joint_errors_cm(errs)

    print(f"[EXP5] Completed {label}: clean={100.0*clean_errs.mean():.3f} cm", flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    res_obj = {
        "joint_breakdown": {
            "clean": summarize_joint_errors_cm(clean_errs),
            "medium_0.50": summarize_joint_errors_cm(med_errs),
            "strong_0.75": summarize_joint_errors_cm(strong_errs),
        },
        "delay_attenuation_grid_mpjpe_cm": grid_cm,
        "delay_attenuation_grid_distal_cm": grid_distal_cm,
        "multi_reflector_scalability": multi_ghost,
    }
    cache_file.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    return res_obj


def eval_adapted_baselines_joint_and_multighost() -> dict:
    adapted_dir = PROJECT / "code/adapted_baselines_raptr_20260806"
    for mod_name in list(sys.modules.keys()):
        if mod_name in {"data", "train", "models"}:
            del sys.modules[mod_name]
    sys.path.insert(0, str(adapted_dir))
    import data as adapted_data
    import train as adapted_train
    from models import build_model

    specs = {
        "PersonInWiFi3D_adapted": (
            "person_in_wifi_3d",
            PROJECT / "logs/adapted_baselines_raptr_seed12345_recovery_v1/HIBER_MULTI/person_in_wifi_3d/best.pt",
            "f0257e23cac1a2d22b2fb24f1d6675ad65934420a2216d89cefdfa843769dfdb",
        ),
        "HRRadarPose_adapted": (
            "hr_radar_pose",
            PROJECT / "logs/adapted_baselines_raptr_seed12345_recovery_v1/HIBER_MULTI/hr_radar_pose/best.pt",
            "ae09e20bfa19634ab24c1d3cd9852e94f09ea8c3cb7d55d27695cdb5c8ab0b63",
        ),
    }

    orig_norm = adapted_data._normalize_heatmap
    active_replicas: list[tuple[int, float, int]] = []
    active_view_tag = "hor"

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
        visible_count = len(dataset.visibility_map[vkey])
        person_count = int(bboxes_hor[frame].shape[0])
        if visible_count == person_count and person_count > 0 and int(bboxes_ver[frame].shape[0]) == person_count:
            accepted_source_indices.append(source_index)
    official_indices = np.linspace(0, len(accepted_source_indices) - 1, num=256, dtype=np.int64).tolist()
    source_indices = [accepted_source_indices[i] for i in official_indices]

    # Preload raw 4-frame sequences for the 256 source_indices
    raw_4f_cache = []
    base_samples = []
    for si in source_indices:
        s = dataset[si]
        base_samples.append(s)
        h_paths = adapted_data._context_paths(dataset.h_paths, si, 2)
        v_paths = [dataset.v_by_key[p.relative_to(dataset.h_root)] for p in h_paths]
        hf, vf = [], []
        for hp, vp in zip(h_paths, v_paths, strict=True):
            ah = torch.as_tensor(np.load(hp), dtype=torch.float32)
            av = torch.as_tensor(np.load(vp), dtype=torch.float32)
            if ah.shape[0] != 2:
                ah = ah.permute(2, 0, 1)
            if av.shape[0] != 2:
                av = av.permute(2, 0, 1)
            hf.append(ah)
            vf.append(av)
        raw_4f_cache.append((torch.cat(hf, dim=0), torch.cat(vf, dim=0)))

    def norm_4f_single(seq4: torch.Tensor) -> torch.Tensor:
        parts = []
        for t in (0, 2):
            parts.append(orig_norm(seq4[t : t + 2]))
        return torch.cat(parts, dim=0)

    metadata = adapted_data.dataset_metadata("HIBER_MULTI")
    device = torch.device("cuda:0")
    geometry = adapted_train.Geometry("HIBER_MULTI", "/home/jlh/raptr/code/raptr-baseline", device)

    out_all = {}
    for label, (mname, ckpt_path, csha) in specs.items():
        cache_file = OUT_DIR / f"_partial_{label}.json"
        if cache_file.is_file():
            out_all[label] = json.loads(cache_file.read_text(encoding="utf-8"))
            print(f"[EXP5] Loaded cached {label}: clean={out_all[label]['joint_breakdown']['clean']['overall_mpjpe_cm']:.3f} cm", flush=True)
            continue
        assert sha256(ckpt_path) == csha
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_payload = dict(ckpt["config"])
        cfg_payload.update(
            output_dir=str(OUT_DIR),
            data_root="/home/jlh/raptr",
            raptr_root="/home/jlh/raptr/code/raptr-baseline",
            batch_size=16,
            workers=0,
        )
        config = adapted_train.RunConfig(**cfg_payload)
        model = build_model(mname, metadata["num_joints"], metadata["tokens"]).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()

        def eval_adapted_cond(rep_h, rep_v) -> dict:
            mod_samples = []
            for idx_pos, base_s in enumerate(base_samples):
                ns = dict(base_s)
                rh4, rv4 = raw_4f_cache[idx_pos]
                if len(rep_h) > 0 or len(rep_v) > 0:
                    rh4 = apply_delayed_replicas(rh4.unsqueeze(0), rep_h)[0]
                    rv4 = apply_delayed_replicas(rv4.unsqueeze(0), rep_v)[0]
                ns["hm_hor"] = norm_4f_single(rh4)
                ns["hm_ver"] = norm_4f_single(rv4)
                mod_samples.append(ns)
            loader = DataLoader(mod_samples, batch_size=16, shuffle=False, num_workers=0, collate_fn=adapted_data.collate_samples)
            return summarize_from_adapted_validate(adapted_train.validate(model, loader, geometry, config, metadata))

        clean_s = eval_adapted_cond([], [])
        med_s = eval_adapted_cond([(12, 0.50, 0)], [(12, 0.50, 0)])
        strong_s = eval_adapted_cond([(12, 0.75, 0)], [(12, 0.75, 0)])

        grid_cm = {}
        grid_distal_cm = {}
        for d in DELAYS:
            grid_cm[str(d)] = {}
            grid_distal_cm[str(d)] = {}
            for eta in ATTENUATIONS:
                gs = eval_adapted_cond([(d, eta, 0)], [(d, eta, 0)])
                grid_cm[str(d)][f"{eta:.2f}"] = gs["overall_mpjpe_cm"]
                grid_distal_cm[str(d)][f"{eta:.2f}"] = gs["groups_cm"]["wrists_ankles"]

        mg = {}
        for kname, rlist in MULTI_GHOST_CONFIGS.items():
            rh = [(d, e, lh) for (d, e, lh, _lv) in rlist]
            rv = [(d, e, lv) for (d, e, _lh, lv) in rlist]
            mg[kname] = eval_adapted_cond(rh, rv)

        out_all[label] = {
            "joint_breakdown": {
                "clean": clean_s,
                "medium_0.50": med_s,
                "strong_0.75": strong_s,
            },
            "delay_attenuation_grid_mpjpe_cm": grid_cm,
            "delay_attenuation_grid_distal_cm": grid_distal_cm,
            "multi_reflector_scalability": mg,
        }
        cache_file.write_text(json.dumps(out_all[label], indent=2), encoding="utf-8")
        print(f"[EXP5] Completed {label}: clean={clean_s['overall_mpjpe_cm']:.3f} cm", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return out_all


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_adapted = eval_adapted_baselines_joint_and_multighost()
    res_raptr = eval_raptr_checkpoint(
        "M0_RAPTR",
        "radar-pose-transformer-multipath-weak-v1-v3r2-seed12345",
        "hiber_multipath_weak_structural_v3r2_seed12345/multi/seed12345/baseline",
        "3739bae641136832e76337fe8664a8a85eaaa38f6403ae26544ba6578497ee22",
        run_grid=True,
    )
    res_m1 = eval_raptr_checkpoint(
        "M1_DRS",
        "radar-pose-transformer-hiber-temporal-ghost-v1",
        "hiber_temporal_ghost_v1_seed12345/multi/seed12345/drs",
        "60946ba1428b1e68a6803bc2b8afe233c928ec9961dad2bd7730a54b19088be7",
        run_grid=False,
    )
    res_m2 = eval_raptr_checkpoint(
        "M2_LongTemp",
        "radar-pose-transformer-hiber-temporal-ghost-v1",
        "hiber_temporal_ghost_v1_seed12345/multi/seed12345/temporal",
        "a4bef97477a84e238a3e8a97657d9c06a89df5831cf3cbbd0a9f67f9a3cc686b",
        run_grid=False,
    )
    res_ours = eval_raptr_checkpoint(
        "M4_Ours",
        "radar-pose-transformer-hiber-temporal-ghost-v1",
        "hiber_temporal_ghost_v1_seed12345/multi/seed12345/full",
        "5282c91326b64f06faf19bc1360d36158b58018d770e392e46fd3f2338724c68",
        run_grid=True,
    )

    # Also extract full 5,155-frame official validation joint breakdown from FINAL_RESULTS.json if present
    fair_json = PROJECT / "logs/hiber_fair_retrain_m0_full_20261015_v1/FINAL_RESULTS.json"
    official_full_val_joints = {}
    if fair_json.is_file():
        fd = json.loads(fair_json.read_text())
        for mk in ("M0", "Full"):
            nm = fd["models"][mk]["native_metrics_cm"]
            jvals = [float(nm[f"val/mpjpe_{jn}"]) for jn in JOINT_NAMES]
            official_full_val_joints[mk] = {
                "overall_mpjpe_cm": float(nm["val/mpjpe"]),
                "groups_cm": {
                    gname: float(np.mean([jvals[idx] for idx in gidx]))
                    for gname, gidx in JOINT_GROUPS.items()
                },
                "per_joint_cm": dict(zip(JOINT_NAMES, jvals)),
            }

    payload = {
        "delays_bins": DELAYS,
        "attenuations": ATTENUATIONS,
        "training_envelope": {"delays_bins": [4, 12], "attenuations": [0.20, 0.60]},
        "official_5155_joint_breakdown": official_full_val_joints,
        "models": {
            **res_adapted,
            "M0_RAPTR": res_raptr,
            "M1_DRS": res_m1,
            "M2_LongTemp": res_m2,
            "M4_Ours": res_ours,
        },
    }
    (OUT_DIR / "exp5_grid_and_joints.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("EXP5_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
