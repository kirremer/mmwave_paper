#!/usr/bin/env python3
"""Complete Zero-Dash Complexity, Latency, Standalone Peak VRAM, and DRAM Traffic Benchmark.
Runs each model in an isolated subprocess so Peak VRAM and sys.modules are 100% uncontaminated.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode


class MemoryTrafficMode(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.read_bytes = 0
        self.write_bytes = 0
        self.op_count = 0

    def _tensor_bytes(self, obj) -> int:
        total = 0
        if isinstance(obj, torch.Tensor):
            total += obj.numel() * obj.element_size()
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                total += self._tensor_bytes(x)
        elif isinstance(obj, dict):
            for x in obj.values():
                total += self._tensor_bytes(x)
        return total

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        op_name = str(func)
        is_view = any(
            k in op_name
            for k in (
                "view", "reshape", "permute", "transpose", "expand",
                "unsqueeze", "squeeze", "slice", "select", "alias",
                "detach", "as_strided", "split", "chunk",
            )
        )
        out = func(*args, **kwargs)
        if not is_view:
            self.read_bytes += self._tensor_bytes(args) + self._tensor_bytes(kwargs)
            self.write_bytes += self._tensor_bytes(out)
            self.op_count += 1
        return out


def prepend_path(*paths: Path) -> None:
    for p in reversed(paths):
        sys.path.insert(0, str(p))


def build_single_model(model_key: str, code_base: Path) -> tuple[nn.Module, tuple[Tensor, ...]]:
    if model_key == "person_in_wifi_3d":
        root = code_base / "baselines_official_20260806/person_in_wifi_3d"
        prepend_path(root / "third_party/mmdet", root / "third_party/mmcv", root)
        from mmcv import Config

        if "mmcv.ops" not in sys.modules:
            mmcv_ops = types.ModuleType("mmcv.ops")
            mmcv_ops.__file__ = "<unavailable-mmcv-ops>"
            mmcv_ops.__path__ = []
            mmcv_ops.__spec__ = importlib.machinery.ModuleSpec("mmcv.ops", loader=None, is_package=True)

            class UnavailableMMCVOp(nn.Module):
                def __init__(self, *args, **kwargs) -> None:
                    super().__init__()

            def unavailable_fn(*args, **kwargs):
                raise RuntimeError("unavailable")

            mmcv_ops.__getattr__ = lambda name: UnavailableMMCVOp if name[:1].isupper() else unavailable_fn
            sys.modules["mmcv.ops"] = mmcv_ops
            for sub in ("carafe", "merge_cells", "modulated_deform_conv", "multi_scale_deform_attn", "nms", "roi_align"):
                q = f"mmcv.ops.{sub}"
                m = types.ModuleType(q)
                m.__file__ = f"<unavailable-{q}>"
                m.__spec__ = importlib.machinery.ModuleSpec(q, loader=None)
                m.__getattr__ = mmcv_ops.__getattr__
                sys.modules[q] = m
        if "terminaltables" not in sys.modules:
            tt = types.ModuleType("terminaltables")
            tt.AsciiTable = lambda d, *a, **kw: types.SimpleNamespace(table="")
            sys.modules["terminaltables"] = tt
        for mod_n in ("pycocotools", "pycocotools.mask"):
            if mod_n not in sys.modules:
                sys.modules[mod_n] = types.ModuleType(mod_n)
        sys.modules["pycocotools"].mask = sys.modules["pycocotools.mask"]
        from opera.models import build_model

        cfg = Config.fromfile(str(root / "configs/wifi/petr_wifi.py"))
        cfg.model.backbone.init_cfg = None
        core = build_model(cfg.model)

        class Deploy(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.model = c

            def forward(self, csi: Tensor):
                bs = csi.shape[0]
                feat = self.model.head(csi.reshape(bs, -1, csi.shape[-1]))
                outs = self.model.bbox_head(feat, [dict() for _ in range(bs)])
                all_cls, all_kpt, _, _, memory = outs
                scores = all_cls[-1].squeeze(-1)
                top_q = scores.argmax(dim=-1)
                bi = torch.arange(bs, device=csi.device)
                refs = all_kpt[-1][bi, top_q]
                ref = self.model.bbox_head.forward_refine(memory, (refs, None, torch.ones_like(refs)), None, None)
                return scores[bi, top_q], ref[-1]

        return Deploy(core), (torch.randn(1, 3, 3, 20, 60),)

    if model_key == "hr_radar_pose":
        root = code_base / "baselines_official_20260806/hr_radar_pose_rt_pose"
        prepend_path(root)
        os.chdir(root)
        if "terminaltables" not in sys.modules:
            tt = types.ModuleType("terminaltables")
            tt.AsciiTable = lambda d, *a, **kw: types.SimpleNamespace(table="")
            sys.modules["terminaltables"] = tt
        if "spconv" not in sys.modules:
            sp = types.ModuleType("spconv")
            sp_pt = types.ModuleType("spconv.pytorch")
            sp_ut = types.ModuleType("spconv.utils")
            for x, n in ((sp, "spconv"), (sp_pt, "spconv.pytorch"), (sp_ut, "spconv.utils")):
                x.__spec__ = importlib.machinery.ModuleSpec(n, loader=None)

            class SparseConvolution(nn.Module):
                pass

            sp.conv = types.SimpleNamespace(SparseConvolution=SparseConvolution)
            sp_pt.conv = sp.conv
            sp_ut.rbbox_intersection = lambda *a, **k: None
            sp_ut.rbbox_iou = lambda *a, **k: None
            sp.pytorch = sp_pt
            sp.utils = sp_ut
            sys.modules.update({"spconv": sp, "spconv.pytorch": sp_pt, "spconv.utils": sp_ut})
        if "numba" not in sys.modules:
            nb = types.ModuleType("numba")
            nb.jit = lambda f=None, *a, **k: f if callable(f) else (lambda w: w)
            nb.njit = nb.jit
            sys.modules["numba"] = nb
        for mod_n in ("pycocotools", "pycocotools.mask", "det3d.ops.iou3d_nms.iou3d_nms_cuda"):
            if mod_n not in sys.modules:
                sys.modules[mod_n] = types.ModuleType(mod_n)
        sys.modules["pycocotools"].mask = sys.modules["pycocotools.mask"]
        if "munch" not in sys.modules:
            mc = types.ModuleType("munch")
            mc.DefaultMunch = dict
            sys.modules["munch"] = mc
        from det3d.models import build_detector
        from det3d.torchie import Config

        cfg = Config.fromfile(str(root / "configs/cruw_pose/hr3d_one_hm.py"))
        core = build_detector(cfg.model, train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg)

        class DeployHR(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.model = c

            def forward(self, radar: Tensor):
                feat = self.model.reader(radar)
                feat = self.model.backbone(feat)
                if self.model.with_neck:
                    feat = self.model.neck(feat)
                preds, _ = self.model.pose_head(feat)
                return preds[0]["hm"], preds[0]["reg"]

        return DeployHR(core), (torch.randn(1, 1, 16, 64, 160),)

    if model_key in ("person_in_wifi_3d_adapted", "hr_radar_pose_adapted"):
        prepend_path(code_base / "adapted_baselines_raptr_20260806")
        import models as adapted_models

        probe = adapted_models.RadarC4(128).eval()
        with torch.inference_mode():
            c4 = probe(torch.randn(1, 4, 160, 200))
            expected_tokens = int(c4.shape[-2] * c4.shape[-1] * 2)
        del probe, c4
        bname = "person_in_wifi_3d" if "wifi" in model_key else "hr_radar_pose"
        bmod = adapted_models.build_model(bname, num_joints=14, expected_tokens=expected_tokens)

        class DeployAdapted(nn.Module):
            def __init__(self, m, is_hr: bool):
                super().__init__()
                self.model = m
                self.is_hr = is_hr

            def forward(self, h: Tensor, v: Tensor):
                out = self.model(h, v)
                return self.model.decode(out) if self.is_hr else (out.class_logits, out.refined_3d)

        return DeployAdapted(bmod, bname == "hr_radar_pose"), (torch.randn(1, 4, 160, 200), torch.randn(1, 4, 160, 200))

    if model_key == "M0_vanilla_raptr":
        root = code_base / "raptr-baseline"
        prepend_path(root)
        from src.networks.raptr import RAPTR
        from src.utils.tensor_utils import inverse_sigmoid

        core = RAPTR(num_query=10, d_model=128, protocol="MULTI")

        class RAPTRDeploy(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.model = c

            def forward(self, h: Tensor, v: Tensor):
                first = self.model.forward_first(h, v)
                all_cls, all_kpt, mh, mv, sp = first
                sc = all_cls[-1].squeeze(-1)
                tq = sc.argmax(dim=-1)
                bi = torch.arange(h.shape[0], device=h.device)
                rp = all_kpt[-1][bi, tq]
                hs, init_r, inter_r, img_i = self.model.raptr_transformer.forward_refine(mh, mv, rp.detach(), bi, sp)
                hs = hs.permute(0, 2, 1, 3)
                ref = []
                for lvl in range(hs.shape[0]):
                    r = init_r if lvl == 0 else inter_r[lvl - 1]
                    logits = self.model.raptr_transformer.joint_kpt_branches[lvl](hs[lvl])
                    ref.append((logits + inverse_sigmoid(r)).sigmoid())
                return sc[bi, tq], torch.stack(ref), img_i

        return RAPTRDeploy(core), (torch.randn(1, 4, 160, 200), torch.randn(1, 4, 160, 200))

    if model_key in ("M1_DRS", "M2_LongTemp", "M3_GhostMix_EMA", "M4_Ours"):
        root = code_base / "radar-pose-transformer-hiber-temporal-ghost-v1"
        prepend_path(root)
        from src.networks.raptr import RAPTR

        enable_temp = model_key != "M1_DRS"
        n_frames = 8 if enable_temp else 4
        core = RAPTR(
            num_query=10,
            d_model=128,
            protocol="MULTI",
            hybrid_assignment_2d_weight=5.0,
            enable_drs_gate=True,
            drs_residual_floor=0.0,
            enable_scf_coordinate_refine=False,
            enable_scf_range_fusion=False,
            scf_kinematic_covariance=False,
            scf_layerwise_adapter=False,
            scf_coordinate_patch_radius=3,
            scf_coordinate_max_gain=0.25,
            scf_box_multi_hypothesis=True,
            enable_uncertainty_aux=False,
            enable_uncertainty_graph_refine=False,
            enable_projected_kinematic_loss=False,
            enable_weak_range_consistency=False,
            enable_weak_box_axis_loss=True,
            enable_weak_axis_consistency=False,
            enable_scf_axis_fusion=False,
            enable_ray_range_depth=False,
            enable_weak_root_relative_kinematic=False,
            weak_box_outside_margin=0.1,
            enable_dynamic_drs=False,
            drs_require_both_views=False,
            drs_absence_only=True,
            semantic_physical_sampling=True,
            drs_scene_normalization=False,
            semantic_feature_sampling=True,
            drs_local_scr=True,
            drs_scr_radius=3,
            drs_scr_margin=0.5,
            drs_zero_init_gate=True,
            drs_inference_factor=1.0,
            drs_motion_compensation=True,
            enable_scf_consistency_aux=False,
            enable_scf_v3_ranking=False,
            enable_scf_v4_ranking=False,
            enable_scf_v5_ranking=False,
            enable_long_temporal=enable_temp,
            temporal_context_frames=n_frames,
            temporal_residual_scale=0.25,
        )
        core.drs_warmup_factor = 1.0

        class StageDeploy(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.model = c

            def forward(self, h: Tensor, v: Tensor):
                first = self.model.forward_first(h, v)
                all_cls, all_kpt, mh, mv, sp = first
                sc = all_cls[-1].squeeze(-1)
                tq = sc.argmax(dim=-1)
                bi = torch.arange(h.shape[0], device=h.device)
                rp = all_kpt[-1][bi, tq]
                ref, _, _ = self.model.decode_refined_queries(
                    mh, mv, rp, bi, sp,
                    raw_hm_hor=h[:, -1:], raw_hm_ver=v[:, -1:],
                    raw_hm_hor_seq=h, raw_hm_ver_seq=v,
                )
                return sc[bi, tq], ref

        return StageDeploy(core), (torch.randn(1, n_frames, 160, 200), torch.randn(1, n_frames, 160, 200))

    raise ValueError(f"Unknown model key: {model_key}")


def run_single_worker(model_key: str, code_base: Path) -> dict:
    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)
    torch.backends.cudnn.benchmark = False

    props = torch.cuda.get_device_properties(0)
    theo_bw = 1344.0 if "5090" in props.name else 936.2

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, cpu_inputs = build_single_model(model_key, code_base)
    model = model.eval().cuda()
    inputs = tuple(x.cuda() for x in cpu_inputs)

    params = sum(p.numel() for p in model.parameters())

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        model(*inputs)
    torch.cuda.synchronize()
    standalone_infer_peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    with FlopCounterMode(display=False) as fc:
        model(*inputs)
    torch.cuda.synchronize()
    flops = int(fc.get_total_flops())
    flop_profile_peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    with torch.inference_mode():
        with MemoryTrafficMode() as mt:
            model(*inputs)
        torch.cuda.synchronize()

    warmup, iters = 60, 200
    with torch.inference_mode():
        for _ in range(warmup):
            model(*inputs)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for s, e in zip(starts, ends):
            s.record()
            model(*inputs)
            e.record()
        torch.cuda.synchronize()
    arr = np.asarray([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=np.float64)
    mean_ms = float(arr.mean())
    tot_bytes = mt.read_bytes + mt.write_bytes
    active_bw = (tot_bytes / 1e9) / (mean_ms / 1000.0)

    return {
        "gpu": props.name,
        "pytorch": torch.__version__,
        "params": params,
        "params_m": params / 1e6,
        "flops": flops,
        "gflops": flops / 1e9,
        "mean_ms": mean_ms,
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": 1000.0 / mean_ms,
        "standalone_infer_peak_mb": standalone_infer_peak_mb,
        "flop_profile_peak_mb": flop_profile_peak_mb,
        "traffic_mb": tot_bytes / (1024**2),
        "active_bw_gbs": active_bw,
        "bw_util_pct": 100.0 * active_bw / theo_bw,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker-model", type=str, default=None)
    args = parser.parse_args()

    if args.worker_model is not None:
        res = run_single_worker(args.worker_model, args.code_base)
        print("WORKER_JSON:" + json.dumps(res), flush=True)
        return

    models = [
        "person_in_wifi_3d",
        "hr_radar_pose",
        "person_in_wifi_3d_adapted",
        "hr_radar_pose_adapted",
        "M0_vanilla_raptr",
        "M1_DRS",
        "M2_LongTemp",
        "M3_GhostMix_EMA",
        "M4_Ours",
    ]
    all_res = {}
    for mk in models:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--code-base", str(args.code_base), "--out", str(args.out), "--worker-model", mk],
            capture_output=True,
            text=True,
            check=True,
        )
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("WORKER_JSON:")][-1]
        all_res[mk] = json.loads(line[len("WORKER_JSON:"):])
        print(f"[BENCH] {mk}: {all_res[mk]['params_m']:.3f}M, {all_res[mk]['gflops']:.3f}G, {all_res[mk]['mean_ms']:.2f}ms, peak={all_res[mk]['standalone_infer_peak_mb']:.1f}MB, traffic={all_res[mk]['traffic_mb']:.1f}MB", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print("ALL_BENCH_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
