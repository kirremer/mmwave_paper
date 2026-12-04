#!/usr/bin/env python3
"""Experiments 3 & 4: Robustness to Missing Radar Frames, View Dropouts, and Inter-Radar Temporal Desynchronization."""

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
OUT_DIR = PROJECT / "logs/taes_discussion_supp_20261203/exp3_4_robustness"
IDX_HASH = "34bfca8f62ca28cc01031befac5aa89ed2dc0b81336600e2e5b4095a85257b1d"

STAGES = {
    "M0_RAPTR": {
        "source": "radar-pose-transformer-multipath-weak-v1-v3r2-seed12345",
        "run": "hiber_multipath_weak_structural_v3r2_seed12345/multi/seed12345/baseline",
        "cp": "3739bae641136832e76337fe8664a8a85eaaa38f6403ae26544ba6578497ee22",
    },
    "M1_DRS": {
        "source": "radar-pose-transformer-hiber-temporal-ghost-v1",
        "run": "hiber_temporal_ghost_v1_seed12345/multi/seed12345/drs",
        "cp": "60946ba1428b1e68a6803bc2b8afe233c928ec9961dad2bd7730a54b19088be7",
    },
    "M2_LongTemp": {
        "source": "radar-pose-transformer-hiber-temporal-ghost-v1",
        "run": "hiber_temporal_ghost_v1_seed12345/multi/seed12345/temporal",
        "cp": "a4bef97477a84e238a3e8a97657d9c06a89df5831cf3cbbd0a9f67f9a3cc686b",
    },
    "M4_Ours": {
        "source": "radar-pose-transformer-hiber-temporal-ghost-v1",
        "run": "hiber_temporal_ghost_v1_seed12345/multi/seed12345/full",
        "cp": "5282c91326b64f06faf19bc1360d36158b58018d770e392e46fd3f2338724c68",
    },
}

ADAPTED_SPECS = {
    "PersonInWiFi3D_adapted": {
        "method": "person_in_wifi_3d",
        "ckpt": PROJECT / "logs/adapted_baselines_raptr_seed12345_recovery_v1/HIBER_MULTI/person_in_wifi_3d/best.pt",
        "sha": "f0257e23cac1a2d22b2fb24f1d6675ad65934420a2216d89cefdfa843769dfdb",
    },
    "HRRadarPose_adapted": {
        "method": "hr_radar_pose",
        "ckpt": PROJECT / "logs/adapted_baselines_raptr_seed12345_recovery_v1/HIBER_MULTI/hr_radar_pose/best.pt",
        "sha": "ae09e20bfa19634ab24c1d3cd9852e94f09ea8c3cb7d55d27695cdb5c8ab0b63",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_native_layout(seq: torch.Tensor, view: str) -> torch.Tensor:
    """Exact native per-2-frame scalar log standardization."""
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


def load_extended_raw_history(h_file_path: Path, v_file_path: Path, num_subframes: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Load `num_subframes` chronological radar frames ending at `h_file_path` (each .npy stores 2 frames)."""
    num_files = (num_subframes + 1) // 2
    stem_id = int(h_file_path.stem)
    h_dir = h_file_path.parent
    v_dir = v_file_path.parent

    h_chunks = []
    v_chunks = []
    for offset in range(num_files - 1, -1, -1):
        cand_id = stem_id - offset
        cand_h = h_dir / f"{cand_id:04d}.npy"
        cand_v = v_dir / f"{cand_id:04d}.npy"
        if not cand_h.is_file() or not cand_v.is_file():
            cand_h = h_file_path
            cand_v = v_file_path
        arr_h = torch.as_tensor(np.load(cand_h), dtype=torch.float32)
        arr_v = torch.as_tensor(np.load(cand_v), dtype=torch.float32)
        if arr_h.shape[0] != 2:
            arr_h = arr_h.permute(2, 0, 1)
        if arr_v.shape[0] != 2:
            arr_v = arr_v.permute(2, 0, 1)
        h_chunks.append(arr_h)
        v_chunks.append(arr_v)
    full_h = torch.cat(h_chunks, dim=0)[-num_subframes:]  # (16, 160, 200)
    full_v = torch.cat(v_chunks, dim=0)[-num_subframes:]  # (16, 160, 200)
    return full_h, full_v


def reconstruct_missing_1d_stream(stream_16: torch.Tensor, valid_mask_16: np.ndarray) -> torch.Tensor:
    """Reconstruct missing frames on a 16-frame timeline following Cui Jian Sec V-E:
    internal gaps -> linear interpolation between nearest valid endpoints;
    boundary gaps (e.g. up to current end) -> hold nearest valid frame.
    """
    out = stream_16.clone()
    T = stream_16.shape[0]
    valid_idx = np.where(valid_mask_16)[0]
    if len(valid_idx) == T:
        return out
    if len(valid_idx) == 0:
        return torch.zeros_like(out)

    for t in range(T):
        if valid_mask_16[t]:
            continue
        left_candidates = valid_idx[valid_idx < t]
        right_candidates = valid_idx[valid_idx > t]
        if len(left_candidates) > 0 and len(right_candidates) > 0:
            l_idx = int(left_candidates[-1])
            r_idx = int(right_candidates[0])
            alpha = float(t - l_idx) / float(r_idx - l_idx)
            out[t] = (1.0 - alpha) * stream_16[l_idx] + alpha * stream_16[r_idx]
        elif len(left_candidates) > 0:
            out[t] = stream_16[int(left_candidates[-1])]
        else:
            out[t] = stream_16[int(right_candidates[0])]
    return out


def apply_stream_condition(
    ext_h_batch: torch.Tensor,
    ext_v_batch: torch.Tensor,
    target_frames: int,
    condition: dict,
    sample_global_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply stream-level missingness or desynchronization on the 16-frame physical stream, then slice last `target_frames`."""
    B = ext_h_batch.shape[0]
    T_ext = ext_h_batch.shape[1]  # 16
    out_h = []
    out_v = []
    kind = condition["kind"]

    for bi in range(B):
        h16 = ext_h_batch[bi].clone()
        v16 = ext_v_batch[bi].clone()
        gid = int(sample_global_ids[bi])

        if kind == "clean":
            pass

        elif kind == "contiguous_missing":
            # Contiguous missing duration of k frames ending at the current boundary [16-k : 16]
            # (causal deployment outage: future frames unavailable, holds frame 15-k!)
            k = int(condition["k"])
            if k > 0:
                mask = np.ones(T_ext, dtype=bool)
                mask[T_ext - k :] = False
                h16 = reconstruct_missing_1d_stream(h16, mask)
                v16 = reconstruct_missing_1d_stream(v16, mask)

        elif kind == "internal_gap_missing":
            # Contiguous internal missing block of k frames inside the window (ending at T_ext-1, so current frame is valid or interpolated)
            k = int(condition["k"])
            if k > 0:
                mask = np.ones(T_ext, dtype=bool)
                mask[T_ext - 1 - k : T_ext - 1] = False
                h16 = reconstruct_missing_1d_stream(h16, mask)
                v16 = reconstruct_missing_1d_stream(v16, mask)

        elif kind == "random_drop_rate":
            # Independent packet drop rate p across both views (with optional multipath eta)
            p = float(condition["p"])
            eta = float(condition.get("eta", 0.0))
            if eta > 0.0:
                dh = torch.zeros_like(h16)
                dv = torch.zeros_like(v16)
                dh[:, 12:, :] = h16[:, :-12, :]
                dv[:, 12:, :] = v16[:, :-12, :]
                h16 = h16 + eta * dh
                v16 = v16 + eta * dv
            if p > 0.0:
                rng_h = np.random.default_rng(12345 + gid * 31 + int(round(p * 100)))
                rng_v = np.random.default_rng(54321 + gid * 31 + int(round(p * 100)))
                mask_h = rng_h.random(T_ext) >= p
                mask_v = rng_v.random(T_ext) >= p
                if not mask_h.any():
                    mask_h[0] = True
                if not mask_v.any():
                    mask_v[0] = True
                h16 = reconstruct_missing_1d_stream(h16, mask_h)
                v16 = reconstruct_missing_1d_stream(v16, mask_v)

        elif kind == "single_view_outage":
            # One radar view suffers a transient k-frame outage (zeroed/dropped packet burst) while the other view remains intact
            k = int(condition["k"])
            drop_view = condition["view"]  # 'hor' or 'ver' or 'alt'
            if k > 0:
                actual_view = ("hor" if (gid % 2 == 0) else "ver") if drop_view == "alt" else drop_view
                if actual_view == "hor":
                    h16[T_ext - k :] = 1e-12
                else:
                    v16[T_ext - k :] = 1e-12

        elif kind == "inter_view_skew":
            # Vertical radar lags behind horizontal radar by delta_t frames (real physical motion skew!)
            dt = int(condition["dt"])
            eta = float(condition.get("eta", 0.0))
            if dt > 0:
                # Shift v16 so its latest frame is T_ext - 1 - dt
                v_skewed = torch.empty_like(v16)
                v_skewed[dt:] = v16[:-dt]
                v_skewed[:dt] = v16[0:1].expand(dt, -1, -1)
                v16 = v_skewed
            if eta > 0.0:
                dh = torch.zeros_like(h16)
                dv = torch.zeros_like(v16)
                dh[:, 12:, :] = h16[:, :-12, :]
                dv[:, 12:, :] = v16[:, :-12, :]
                h16 = h16 + eta * dh
                v16 = v16 + eta * dv

        elif kind == "async_rate_set":
            # Cui Jian Sec V-F analogue: assign candidate sampling strides (e.g. [1, 2], [1, 2, 3], [1, 2, 4], [2, 4])
            # conditionally permuted across the two radar views per window, then resampled to common grid!
            strides = list(condition["strides"])
            eta = float(condition.get("eta", 0.0))
            if eta > 0.0:
                dh = torch.zeros_like(h16)
                dv = torch.zeros_like(v16)
                dh[:, 12:, :] = h16[:, :-12, :]
                dv[:, 12:, :] = v16[:, :-12, :]
                h16 = h16 + eta * dh
                v16 = v16 + eta * dv
            rng = np.random.default_rng(98765 + gid * 17 + sum(strides))
            chosen = rng.choice(strides, size=2, replace=(len(strides) < 2))
            sh, sv = int(chosen[0]), int(chosen[1])
            if sh > 1:
                mask_h = np.zeros(T_ext, dtype=bool)
                # Keep every sh-th frame anchored near T_ext - 1 - (gid % sh)
                phase_h = gid % sh
                for idx in range(T_ext - 1 - phase_h, -1, -sh):
                    mask_h[idx] = True
                if not mask_h.any():
                    mask_h[-1] = True
                h16 = reconstruct_missing_1d_stream(h16, mask_h)
            if sv > 1:
                mask_v = np.zeros(T_ext, dtype=bool)
                phase_v = (gid + 1) % sv
                for idx in range(T_ext - 1 - phase_v, -1, -sv):
                    mask_v[idx] = True
                if not mask_v.any():
                    mask_v[-1] = True
                v16 = reconstruct_missing_1d_stream(v16, mask_v)

        else:
            raise ValueError(f"Unknown condition kind: {kind}")

        out_h.append(h16[-target_frames:])
        out_v.append(v16[-target_frames:])

    return torch.stack(out_h, dim=0), torch.stack(out_v, dim=0)


def build_conditions() -> list[dict]:
    conds = [{"id": "clean", "kind": "clean"}]
    # Exp 3A: Contiguous outage D in {1, 2, 3, 4, 6} frames
    for k in [1, 2, 3, 4, 6]:
        conds.append({"id": f"contig_outage_k{k}", "kind": "contiguous_missing", "k": k})
    # Exp 3B: Random packet drop rate p in {0.10, 0.20, 0.30, 0.40, 0.50} (Clean & Medium Multipath eta=0.50)
    for p in [0.10, 0.20, 0.30, 0.40, 0.50]:
        conds.append({"id": f"rand_drop_p{int(p*100)}", "kind": "random_drop_rate", "p": p, "eta": 0.0})
        conds.append({"id": f"rand_drop_mp50_p{int(p*100)}", "kind": "random_drop_rate", "p": p, "eta": 0.50})
    # Exp 3C: Single-view transient dropout k in {1, 2, 3, 4}
    for k in [1, 2, 3, 4]:
        conds.append({"id": f"single_view_drop_k{k}", "kind": "single_view_outage", "k": k, "view": "alt"})
    # Exp 4A: Dual-radar inter-view clock skew dt in {1, 2, 3, 4, 6} frames (Clean & Medium Multipath eta=0.50)
    for dt in [1, 2, 3, 4, 6]:
        conds.append({"id": f"skew_dt{dt}", "kind": "inter_view_skew", "dt": dt, "eta": 0.0})
        conds.append({"id": f"skew_mp50_dt{dt}", "kind": "inter_view_skew", "dt": dt, "eta": 0.50})
    # Exp 4B: Heterogeneous dual-radar sampling-rate sets (analogous to CJ {50,40}, {50,40,30}, {50,40,30,20}, {50..10})
    rate_sets = [
        ("rates_1_2", [1, 2]),
        ("rates_1_2_3", [1, 2, 3]),
        ("rates_1_2_3_4", [1, 2, 3, 4]),
        ("rates_1_2_3_4_5", [1, 2, 3, 4, 5]),
    ]
    for rname, strides in rate_sets:
        conds.append({"id": rname, "kind": "async_rate_set", "strides": strides, "eta": 0.0})
        conds.append({"id": f"{rname}_mp50", "kind": "async_rate_set", "strides": strides, "eta": 0.50})
    return conds


def preload_256_extended_histories(ds, ids: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    cache = {}
    for idx in ids:
        si = ds.sample_indices[idx]
        h_win = ds._k_frame_window(si, ds.radar_hori_list, 8)
        v_win = ds._k_frame_window(si, ds.radar_vert_list, 8)
        h_chunks, v_chunks = [], []
        for hp, vp in zip(h_win, v_win, strict=True):
            ah = torch.as_tensor(np.load(hp), dtype=torch.float32)
            av = torch.as_tensor(np.load(vp), dtype=torch.float32)
            if ah.shape[0] != 2:
                ah = ah.permute(2, 0, 1)
            if av.shape[0] != 2:
                av = av.permute(2, 0, 1)
            ah = torch.nan_to_num(ah, nan=1e-12)
            av = torch.nan_to_num(av, nan=1e-12)
            h_chunks.append(ah)
            v_chunks.append(av)
        cache[idx] = (torch.cat(h_chunks, dim=0)[-16:], torch.cat(v_chunks, dim=0)[-16:])
    return cache


def evaluate_raptr_family(conditions: list[dict]) -> dict[str, dict[str, float]]:
    partial_path = OUT_DIR / "exp3_4_partial_raptr.json"
    results = json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.is_file() else {}
    ext_cache = None

    for stage_name, spec_info in STAGES.items():
        if stage_name in results and len(results[stage_name]) == len(conditions):
            print(f"[EXP3/4] Loaded cached {stage_name}: clean={results[stage_name]['clean']:.3f} cm", flush=True)
            if ext_cache is None:
                source_dir = PROJECT / "code" / spec_info["source"]
                run_dir = PROJECT / "logs" / spec_info["run"]
                for mod_name in list(sys.modules.keys()):
                    if mod_name == "src" or mod_name.startswith("src.") or mod_name == "eval_hiber_official_val":
                        del sys.modules[mod_name]
                if str(source_dir) in sys.path:
                    sys.path.remove(str(source_dir))
                sys.path.insert(0, str(source_dir))
                from eval_hiber_official_val import prepare_official_val
                _, dm = prepare_official_val(run_dir / ".hydra/config.yaml", OUT_DIR / f"_unused_{stage_name}")
                ds = dm.data_val
                ids = np.linspace(0, len(ds) - 1, 256, dtype=np.int64).tolist()
                print("Preloading 16-frame extended radar histories for 256 samples...", flush=True)
                ext_cache = preload_256_extended_histories(ds, ids)
            continue
        source_dir = PROJECT / "code" / spec_info["source"]
        run_dir = PROJECT / "logs" / spec_info["run"]
        ckpt_path = run_dir / "checkpoints/best.ckpt"
        assert sha256(ckpt_path) == spec_info["cp"]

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

        cfg, dm = prepare_official_val(run_dir / ".hydra/config.yaml", OUT_DIR / f"_unused_{stage_name}")
        ds = dm.data_val
        ids = np.linspace(0, len(ds) - 1, 256, dtype=np.int64).tolist()
        assert hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest() == IDX_HASH

        if ext_cache is None:
            print("Preloading 16-frame extended radar histories for 256 samples...", flush=True)
            ext_cache = preload_256_extended_histories(ds, ids)

        m = RAPTRLightningModule(cfg)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m.load_state_dict(payload["state_dict"], strict=True)
        del payload
        m.model.drs_warmup_factor = m.drs_inference_factor
        m.model.uncertainty_graph_factor = 1.0
        m = m.cuda().eval()

        target_frames = int(ds.num_frames)
        loader = DataLoader(Subset(ds, ids), batch_size=16, shuffle=False, num_workers=0, collate_fn=hiber_collate)

        # Preload batches once
        batches = []
        for bi, b in enumerate(loader):
            bids = ids[bi * 16 : bi * 16 + len(b["labels"])]
            ext_h = torch.stack([ext_cache[i][0] for i in bids], dim=0)
            ext_v = torch.stack([ext_cache[i][1] for i in bids], dim=0)
            batches.append((bids, b, ext_h, ext_v))

        stage_metrics = {}
        with torch.inference_mode():
            for cond in conditions:
                cid = cond["id"]
                err_sum = 0.0
                total_people = 0
                max_clean_diff = 0.0
                for bids, b, ext_h, ext_v in batches:
                    seq_h, seq_v = apply_stream_condition(ext_h, ext_v, target_frames, cond, bids)
                    z = {k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()}
                    z["raw_hm_hor_seq"] = seq_h
                    z["raw_hm_ver_seq"] = seq_v
                    z["raw_hm_hor"] = native_raw_average(seq_h)
                    z["raw_hm_ver"] = native_raw_average(seq_v)
                    z["hm_hor"] = normalize_native_layout(seq_h, "hor")
                    z["hm_ver"] = normalize_native_layout(seq_v, "ver")

                    if cid == "clean":
                        diff_h = float((z["hm_hor"] - b["hm_hor"]).abs().max())
                        diff_v = float((z["hm_ver"] - b["hm_ver"]).abs().max())
                        max_clean_diff = max(max_clean_diff, diff_h, diff_v)
                        assert max_clean_diff < 1e-5, f"Clean reconstruction mismatch: {max_clean_diff}"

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
                        err_sum += float(err.sum().cpu())
                        total_people += int(len(t))
                mpjpe_cm = 100.0 * err_sum / (total_people * 14.0)
                stage_metrics[cid] = mpjpe_cm
        results[stage_name] = stage_metrics
        (OUT_DIR / "exp3_4_partial_raptr.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[EXP3/4] Completed {stage_name}: clean={stage_metrics['clean']:.3f} cm", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    return results, ext_cache


def evaluate_adapted_baselines(conditions: list[dict], ext_cache: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, dict[str, float]]:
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
        visible_count = len(dataset.visibility_map[vkey])
        person_count = int(bboxes_hor[frame].shape[0])
        if visible_count == person_count and person_count > 0 and int(bboxes_ver[frame].shape[0]) == person_count:
            accepted_source_indices.append(source_index)
    assert len(accepted_source_indices) == 5155
    official_indices = np.linspace(0, len(accepted_source_indices) - 1, num=256, dtype=np.int64).tolist()
    assert hashlib.sha256("\n".join(map(str, official_indices)).encode("ascii")).hexdigest() == IDX_HASH
    source_indices = [accepted_source_indices[i] for i in official_indices]

    # Preload clean label samples and exact 16-frame histories for the 256 indices
    raw_samples = []
    adapted_ext_cache = {}
    for oid, si in zip(official_indices, source_indices, strict=True):
        raw_samples.append(dataset[si])
        h_paths = adapted_data._context_paths(dataset.h_paths, si, 8)
        v_paths = [dataset.v_by_key[p.relative_to(dataset.h_root)] for p in h_paths]
        hc, vc = [], []
        for hp, vp in zip(h_paths, v_paths, strict=True):
            ah = torch.as_tensor(np.load(hp), dtype=torch.float32)
            av = torch.as_tensor(np.load(vp), dtype=torch.float32)
            if ah.shape[0] != 2:
                ah = ah.permute(2, 0, 1)
            if av.shape[0] != 2:
                av = av.permute(2, 0, 1)
            hc.append(ah)
            vc.append(av)
        adapted_ext_cache[oid] = (torch.cat(hc, dim=0)[-16:], torch.cat(vc, dim=0)[-16:])
    metadata = adapted_data.dataset_metadata("HIBER_MULTI")
    device = torch.device("cuda:0")
    geometry = adapted_train.Geometry("HIBER_MULTI", "/home/jlh/raptr/code/raptr-baseline", device)

    def normalize_adapted_4f(seq4: torch.Tensor) -> torch.Tensor:
        # Adapted baseline normalizes each 2-frame file block via log + population std
        out_b = []
        for i in range(seq4.shape[0]):
            parts = []
            for t in (0, 2):
                v = torch.nan_to_num(seq4[i, t : t + 2], nan=1e-12, posinf=1e12, neginf=1e-12)
                v = v.clamp_min(1e-12).log()
                parts.append((v - v.mean()) / v.std(unbiased=False).clamp_min(1e-6))
            out_b.append(torch.cat(parts, dim=0))
        return torch.stack(out_b, dim=0)

    results = {}
    for label_name, bspec in ADAPTED_SPECS.items():
        assert sha256(bspec["ckpt"]) == bspec["sha"]
        ckpt = torch.load(bspec["ckpt"], map_location="cpu", weights_only=False)
        cfg_payload = dict(ckpt["config"])
        cfg_payload.update(
            output_dir=str(OUT_DIR),
            data_root="/home/jlh/raptr",
            raptr_root="/home/jlh/raptr/code/raptr-baseline",
            batch_size=16,
            workers=0,
        )
        config = adapted_train.RunConfig(**cfg_payload)
        model = build_model(bspec["method"], metadata["num_joints"], metadata["tokens"]).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()

        b_metrics = {}
        for cond in conditions:
            cid = cond["id"]
            # Build perturbed sample list of 256 samples, then batch via collate_samples
            mod_samples = []
            for pos_idx, oid in enumerate(official_indices):
                base_s = dict(raw_samples[pos_idx])
                ext_h1, ext_v1 = adapted_ext_cache[oid]
                seq_h, seq_v = apply_stream_condition(ext_h1.unsqueeze(0), ext_v1.unsqueeze(0), 4, cond, [oid])
                hm_h = normalize_adapted_4f(seq_h)[0]
                hm_v = normalize_adapted_4f(seq_v)[0]
                if cid == "clean":
                    assert float((hm_h - base_s["hm_hor"]).abs().max()) < 1e-5
                    assert float((hm_v - base_s["hm_ver"]).abs().max()) < 1e-5
                base_s["hm_hor"] = hm_h
                base_s["hm_ver"] = hm_v
                mod_samples.append(base_s)

            loader = DataLoader(mod_samples, batch_size=16, shuffle=False, num_workers=0, collate_fn=adapted_data.collate_samples)
            val_res = adapted_train.validate(model, loader, geometry, config, metadata)
            b_metrics[cid] = float(val_res["mpjpe_cm"])
        results[label_name] = b_metrics
        print(f"[EXP3/4] Completed {label_name}: clean={b_metrics['clean']:.3f} cm", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conditions = build_conditions()
    raptr_res, ext_cache = evaluate_raptr_family(conditions)
    adapted_res = evaluate_adapted_baselines(conditions, ext_cache)

    combined = {
        "conditions": conditions,
        "models": {**adapted_res, **raptr_res},
    }
    (OUT_DIR / "exp3_4_stream_robustness.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print("EXP3_4_COMPLETE")


if __name__ == "__main__":
    main()
