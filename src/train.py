"""Resumable MPS training + CWD distillation + Supervised Gate Routing + ONNX export."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import DroneVehicleEOIRDataset, collate_detection
from src.evaluator import evaluate_suite, predict_pytorch
from src.models import GateEOIRYOLO, build_model, count_params, export_to_onnx

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "artifacts" / "splits"
RUNS_DIR = ROOT / "runs"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cast_to_fp32(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.float()
    if isinstance(obj, dict):
        return {k: cast_to_fp32(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cast_to_fp32(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cast_to_fp32(v) for v in obj)
    return obj


class ModelEMA:
    """Exponential Moving Average with ramp-up for stable weights & better INT8."""

    def __init__(self, model: nn.Module, decay: float = 0.992, tau: float = 250.0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.tau = tau
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


class CWDDistiller(nn.Module):
    """Channel-Wise FPN Knowledge Distillation (P3/P4/P5) + foreground response KD."""

    def __init__(self, student_ch: list[int], teacher_ch: list[int], temperature: float = 4.0):
        super().__init__()
        self.tau = temperature
        self.adapters = nn.ModuleList(
            [nn.Conv2d(sc, tc, kernel_size=1, stride=1, padding=0, bias=False) for sc, tc in zip(student_ch, teacher_ch)]
        )

    def cwd_loss(self, s_feats: list[torch.Tensor], t_feats: list[torch.Tensor]) -> torch.Tensor:
        total = torch.tensor(0.0, device=s_feats[0].device)
        for adapter, sf, tf in zip(self.adapters, s_feats, t_feats):
            sf_proj = adapter(sf.float())
            b, c, h, w = sf_proj.shape
            s_flat = sf_proj.view(b, c, h * w) / self.tau
            t_flat = tf.detach().float().view(b, c, h * w) / self.tau
            t_prob = F.softmax(t_flat, dim=-1)
            s_log_prob = F.log_softmax(s_flat, dim=-1)
            kl = F.kl_div(s_log_prob, t_prob, reduction="sum") / (b * c)
            total = total + kl * (self.tau ** 2)
        return total / len(s_feats)

    def response_loss(self, s_scores: torch.Tensor, t_scores: torch.Tensor) -> torch.Tensor:
        t_prob = torch.sigmoid(t_scores.detach().float())
        fg_weight = 1.0 + 4.0 * t_prob.max(dim=1, keepdim=True).values
        bce = F.binary_cross_entropy_with_logits(s_scores.float(), t_prob, reduction="none")
        return (bce * fg_weight).mean()


def extract_feats_and_scores(train_out: Any) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    if isinstance(train_out, dict) and "one2many" in train_out:
        o2m = train_out["one2many"]
        return o2m["feats"], o2m["scores"]
    if isinstance(train_out, dict) and "feats" in train_out:
        return train_out["feats"], train_out.get("scores")
    raise ValueError(f"Unsupported output structure: {type(train_out)}")


@torch.no_grad()
def measure_gate_alphas(model: nn.Module, records_path: Path, coco_path: Path, device: str) -> dict[str, float] | None:
    if not isinstance(model, GateEOIRYOLO):
        return None
    model.eval()
    stats: dict[str, float] = {}
    for label, reg, subset in [
        ("day", "clean", "day"),
        ("pitch_dark", "clean", "pitch_dark"),
        ("parallax_12px", "parallax_12px", None),
        ("eo_dead", "eo_dead", None),
        ("ir_washout", "ir_washout", None),
    ]:
        ds = DroneVehicleEOIRDataset(records_path, coco_path, modality="eoir", augment=False, stress_regime=reg)
        if subset is not None:
            ds.records = [r for r in ds.records if r["regime"] == subset][:120]
        else:
            ds.records = ds.records[:120]
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=collate_detection)
        vals = []
        for batch in loader:
            _, alpha = model.forward_stem(batch["img"].to(device))
            vals.append(float(alpha.mean().item()))
        stats[label] = round(float(np.mean(vals)), 4)
    return stats


def make_param_groups(modules: list[nn.Module], weight_decay: float) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for mod in modules:
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "bn" in name:
                no_decay.append(p)
            else:
                decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def run_final_eval_and_export(run_dir: Path, device: str, batch_size: int = 32) -> dict[str, Any]:
    best_ckpt_path = run_dir / "best.pt"
    if not best_ckpt_path.exists():
        best_ckpt_path = run_dir / "last.pt"
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model_type"], arch=cfg["arch"], nc=5).to(device)
    state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    n_params = count_params(model)

    val_rec = SPLITS_DIR / "val_1469.json"
    val_coco = SPLITS_DIR / "val_1469_coco.json"
    t0 = time.perf_counter()
    print(f"[{cfg['name']}] Running full val_1469 operational stress suite (epoch {ckpt['epoch']})...", flush=True)
    full_val = evaluate_suite(
        lambda ldr: predict_pytorch(model, ldr, device=device),
        val_rec,
        val_coco,
        modality=model.modality,
        regimes=["clean", "parallax_12px", "eo_dead", "ir_washout", "eo_glare_ir_noise"],
        batch_size=batch_size,
        num_workers=4,
        save_clean_preds_path=run_dir / "val_clean_preds.json",
    )
    gate_alphas = measure_gate_alphas(model, val_rec, val_coco, device=device)

    onnx_path = run_dir / "best_fp32.onnx"
    export_to_onnx(model, onnx_path)
    onnx_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)

    eval_sec = round(time.perf_counter() - t0, 1)
    summary = {
        "name": cfg["name"],
        "config": cfg,
        "params": n_params,
        "params_M": round(n_params / 1e6, 3),
        "onnx_fp32_mb": onnx_mb,
        "best_epoch": ckpt["epoch"],
        "eval_sec": eval_sec,
        "gate_alphas": gate_alphas,
        "val_1469": full_val,
        "history": ckpt.get("history", []),
    }
    (run_dir / "val_metrics.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[{cfg['name']}] EVAL DONE ({eval_sec}s) | clean={full_val['regimes']['clean']['mAP50']:.4f} "
        f"mAP50:95={full_val['regimes']['clean']['mAP50_95']:.4f} "
        f"dark={full_val['regimes']['pitch_dark']['mAP50']:.4f} day={full_val['regimes']['day']['mAP50']:.4f} "
        f"small={full_val['regimes']['clean']['AP_small']:.4f} "
        f"parallax={full_val['regimes']['parallax_12px']['mAP50']:.4f} "
        f"eo_dead={full_val['regimes']['eo_dead']['mAP50']:.4f} "
        f"ir_washout={full_val['regimes']['ir_washout']['mAP50']:.4f} "
        f"| OpRob={full_val['operational_robustness_mAP50']:.4f} | gate_alpha={gate_alphas}",
        flush=True,
    )
    return summary


def train_run(args: argparse.Namespace) -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    run_dir = RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        run_final_eval_and_export(run_dir, device=device, batch_size=args.batch_size)
        return

    set_seed(args.seed)
    use_amp = bool(args.amp and device == "mps")
    model = build_model(args.model_type, arch=args.arch, nc=5).to(device)

    if args.init_ckpt and not args.resume:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
        model.load_state_dict(state, strict=True)
        print(f"Initialized weights from {args.init_ckpt}", flush=True)

    n_params = count_params(model)
    teacher = None
    distiller = None
    if args.teacher_ckpt:
        t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
        t_cfg = t_ckpt["config"]
        teacher = build_model(t_cfg["model_type"], arch=t_cfg["arch"], nc=5).to(device)
        t_state = t_ckpt.get("ema_state_dict") or t_ckpt["model_state_dict"]
        teacher.load_state_dict(t_state)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            dummy = torch.zeros(1, model.in_channels, 512, 640, device=device)
            model.train()
            s_out = model(dummy)
            teacher.train()
            for m in teacher.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            t_out = teacher(dummy)
        s_feats, _ = extract_feats_and_scores(s_out)
        t_feats, _ = extract_feats_and_scores(t_out)
        distiller = CWDDistiller([f.shape[1] for f in s_feats], [f.shape[1] for f in t_feats], temperature=4.0).to(device)
        print(f"Loaded G4 Teacher ({args.teacher_ckpt})", flush=True)

    train_rec = SPLITS_DIR / f"{args.split}.json"
    train_coco = SPLITS_DIR / f"{args.split}_coco.json"
    val_rec = SPLITS_DIR / "val_1469.json"
    val_coco = SPLITS_DIR / "val_1469_coco.json"

    train_ds = DroneVehicleEOIRDataset(
        train_rec,
        train_coco,
        modality=model.modality,
        augment=True,
        robust_aug=args.robust_aug,
        robust_mode=args.robust_mode,
        rare_oversample=args.rare_oversample,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    criterion = model.init_criterion()
    opt_modules = [model] + ([distiller] if distiller is not None else [])
    optimizer = torch.optim.AdamW(make_param_groups(opt_modules, weight_decay=args.weight_decay), lr=args.lr)
    ema = ModelEMA(model, decay=0.992, tau=250.0)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(2 * len(train_loader), max(30, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(warmup_steps, 1))
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 1
    best_score = -1.0
    history: list[dict[str, Any]] = []
    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"

    if args.resume and last_ckpt_path.exists():
        ck = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        ema.ema.load_state_dict(ck["ema_state_dict"])
        ema.updates = ck.get("ema_updates", 0)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        if distiller is not None and "distiller_state_dict" in ck and ck["distiller_state_dict"] is not None:
            distiller.load_state_dict(ck["distiller_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_score = float(ck.get("best_score", -1.0))
        history = list(ck.get("history", []))
        print(f"[{args.name}] RESUMED from epoch {start_epoch - 1} (best_score={best_score:.4f})", flush=True)
    else:
        print(
            f"[{args.name}] START model_type={args.model_type} arch={args.arch} params={n_params/1e6:.2f}M "
            f"bs={args.batch_size} amp={use_amp} split={args.split} epochs={args.epochs} "
            f"robust={args.robust_aug}({args.robust_mode}) gate_w={args.gate_loss_weight} rare={args.rare_oversample}",
            flush=True,
        )

    end_epoch = min(args.epochs, start_epoch + args.chunk_epochs - 1) if args.chunk_epochs > 0 else args.epochs
    skipped_steps = 0

    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        if distiller is not None:
            distiller.train()
        ep_loss = 0.0
        ep_det = 0.0
        ep_kd = 0.0
        ep_gate = 0.0
        n_ok = 0
        t_ep = time.perf_counter()

        for batch in train_loader:
            imgs = batch["img"].to(device)
            targets = {
                "batch_idx": batch["batch_idx"].to(device),
                "cls": batch["cls"].to(device),
                "bboxes": batch["bboxes"].to(device),
            }
            gate_targets = batch["gate_targets"].to(device)
            optimizer.zero_grad(set_to_none=True)

            alpha_map = None
            with torch.autocast("mps", dtype=torch.float16, enabled=use_amp):
                if isinstance(model, GateEOIRYOLO) and args.gate_loss_weight > 0:
                    preds, alpha_map = model.forward_with_alpha(imgs)
                else:
                    preds = model(imgs)
            preds_fp32 = cast_to_fp32(preds)
            det_loss_vec, _ = criterion(preds_fp32, targets)
            det_loss = det_loss_vec.sum()
            loss = det_loss
            kd_val = 0.0
            gate_val = 0.0

            if alpha_map is not None and args.gate_loss_weight > 0:
                valid = gate_targets >= 0.0
                if valid.any():
                    a_sub = alpha_map[valid].float().clamp(1e-4, 1.0 - 1e-4)
                    t_sub = gate_targets[valid].view(-1, 1, 1, 1).expand_as(a_sub)
                    g_loss = F.binary_cross_entropy(a_sub, t_sub)
                    loss = loss + args.gate_loss_weight * g_loss
                    gate_val = float((args.gate_loss_weight * g_loss).item())

            if teacher is not None and distiller is not None:
                with torch.no_grad():
                    teacher.train()
                    for m in teacher.modules():
                        if isinstance(m, nn.BatchNorm2d):
                            m.eval()
                    with torch.autocast("mps", dtype=torch.float16, enabled=use_amp):
                        t_preds = teacher(imgs)
                t_preds_fp32 = cast_to_fp32(t_preds)
                s_feats, s_scores = extract_feats_and_scores(preds_fp32)
                t_feats, t_scores = extract_feats_and_scores(t_preds_fp32)
                kd_cwd = distiller.cwd_loss(s_feats, t_feats)
                kd_resp = distiller.response_loss(s_scores, t_scores) if (s_scores is not None and t_scores is not None) else 0.0
                kd_loss = args.distill_cwd_weight * kd_cwd + args.distill_logit_weight * kd_resp
                loss = loss + kd_loss
                kd_val = float(kd_loss.item())

            if not torch.isfinite(loss):
                skipped_steps += 1
                scheduler.step()
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            if not torch.isfinite(grad_norm):
                skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                continue
            optimizer.step()
            scheduler.step()
            ema.update(model)

            ep_loss += float(loss.item())
            ep_det += float(det_loss.item())
            ep_kd += kd_val
            ep_gate += gate_val
            n_ok += 1

        denom = max(n_ok, 1)
        ep_time = time.perf_counter() - t_ep
        rec = {
            "epoch": epoch,
            "loss": round(ep_loss / denom, 4),
            "det_loss": round(ep_det / denom, 4),
            "kd_loss": round(ep_kd / denom, 4),
            "gate_loss": round(ep_gate / denom, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "sec": round(ep_time, 1),
            "skipped": skipped_steps,
        }

        do_val = (epoch % args.val_every == 0) or (epoch == args.epochs) or (epoch == end_epoch)
        if do_val:
            fast_res = evaluate_suite(
                lambda ldr: predict_pytorch(ema.ema, ldr, device=device),
                val_rec,
                val_coco,
                modality=model.modality,
                regimes=["clean"],
                batch_size=args.batch_size,
                num_workers=4,
            )
            val_m50 = fast_res["regimes"]["clean"]["mAP50"]
            val_m5095 = fast_res["regimes"]["clean"]["mAP50_95"]
            val_small = fast_res["regimes"]["clean"]["AP_small"]
            val_dark = fast_res["regimes"]["pitch_dark"]["mAP50"]
            rec["val_clean_mAP50"] = val_m50
            rec["val_clean_mAP50_95"] = val_m5095
            rec["val_AP_small"] = val_small
            rec["val_dark_mAP50"] = val_dark
            sel_score = 0.7 * val_m50 + 0.3 * val_dark
            if sel_score > best_score:
                best_score = sel_score
                torch.save(
                    {
                        "config": vars(args),
                        "epoch": epoch,
                        "params": n_params,
                        "best_score": best_score,
                        "history": history + [rec],
                        "model_state_dict": ema.ema.state_dict(),
                        "ema_state_dict": ema.ema.state_dict(),
                    },
                    best_ckpt_path,
                )
            print(
                f"[{args.name}] ep {epoch:02d}/{args.epochs} | loss={rec['loss']:.3f} kd={rec['kd_loss']:.3f} gate={rec['gate_loss']:.3f} "
                f"| val mAP50={val_m50:.4f} mAP50:95={val_m5095:.4f} small={val_small:.4f} dark={val_dark:.4f} ({ep_time:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"[{args.name}] ep {epoch:02d}/{args.epochs} | loss={rec['loss']:.3f} kd={rec['kd_loss']:.3f} gate={rec['gate_loss']:.3f} lr={rec['lr']:.5f} ({ep_time:.1f}s)",
                flush=True,
            )
        history.append(rec)

        torch.save(
            {
                "config": vars(args),
                "epoch": epoch,
                "params": n_params,
                "best_score": best_score,
                "history": history,
                "ema_updates": ema.updates,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.ema.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "distiller_state_dict": distiller.state_dict() if distiller is not None else None,
            },
            last_ckpt_path,
        )

    print(f"[{args.name}] CHUNK FINISHED at epoch {end_epoch}/{args.epochs} (best_score={best_score:.4f})", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model_type", default="ir_only", choices=["rgb_only", "ir_only", "naive_4ch", "gate_eoir", "gate_eoir_noalign"])
    p.add_argument("--arch", default="yolo26n", choices=["yolo26n", "yolo11n", "yolo26s"])
    p.add_argument("--split", default="train_3200", choices=["train_3200", "train_4000", "train_8000"])
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--chunk_epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--val_every", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--robust_aug", action="store_true")
    p.add_argument("--robust_mode", default="heavy", choices=["heavy", "balanced"])
    p.add_argument("--gate_loss_weight", type=float, default=0.0)
    p.add_argument("--rare_oversample", action="store_true")
    p.add_argument("--init_ckpt", type=str, default="")
    p.add_argument("--teacher_ckpt", type=str, default="")
    p.add_argument("--distill_cwd_weight", type=float, default=0.5)
    p.add_argument("--distill_logit_weight", type=float, default=1.0)
    return p.parse_args()


if __name__ == "__main__":
    train_run(parse_args())
