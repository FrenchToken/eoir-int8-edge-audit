"""Equal-budget CUDA/MPS training & evaluation for DroneVehicle Official Full Split (17,990 / 1,469 / 8,980)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Allow running from repo root or remote directory
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import DroneVehicleEOIRDataset, collate_detection
from src.evaluator import evaluate_suite, predict_pytorch
from src.models import GateEOIRYOLO, build_model, count_params, export_to_onnx


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def remap_records_paths(records_path: Path, data_dir: Path, out_tmp: Path) -> Path:
    """Rewrite rgb_path and ir_path to point to local data_dir (portable across Mac & GCP)."""
    recs = json.loads(records_path.read_text())
    for r in recs:
        if "rgb_rel" in r and "ir_rel" in r:
            r["rgb_path"] = str(data_dir / r["rgb_rel"])
            r["ir_path"] = str(data_dir / r["ir_rel"])
        else:
            sp = r["split"]
            fn = r["file_name"]
            r["rgb_path"] = str(data_dir / f"{sp}_extracted" / sp / "rgb" / "images" / fn)
            r["ir_path"] = str(data_dir / f"{sp}_extracted" / sp / "ir" / "images" / fn)
    out_tmp.parent.mkdir(parents=True, exist_ok=True)
    out_tmp.write_text(json.dumps(recs))
    return out_tmp


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995, tau: float = 500.0):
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
            ds.records = [r for r in ds.records if r["regime"] == subset][:200]
        else:
            ds.records = ds.records[:200]
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, collate_fn=collate_detection)
        vals = []
        for batch in loader:
            _, alpha = model.forward_stem(batch["img"].to(device))
            vals.append(float(alpha.mean().item()))
        stats[label] = round(float(np.mean(vals)), 4)
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model_type", required=True, choices=["ir_only", "naive_4ch", "gate_eoir"])
    p.add_argument("--arch", default="yolo26n", choices=["yolo26n", "yolo26s"])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--splits_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--weights_dir", default="")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--val_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--robust_aug", action="store_true")
    p.add_argument("--robust_mode", default="balanced", choices=["heavy", "balanced"])
    p.add_argument("--gate_loss_weight", type=float, default=0.0)
    p.add_argument("--teacher_ckpt", type=str, default="")
    p.add_argument("--distill_cwd_weight", type=float, default=0.5)
    p.add_argument("--distill_logit_weight", type=float, default=1.0)
    args = p.parse_args()

    # Ensure src.models.ROOT points to where yolo26n.pt / yolo26s.pt live
    import src.models as sm
    if args.weights_dir:
        sm.ROOT = Path(args.weights_dir)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = device in ("cuda", "mps")
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    splits_dir = Path(args.splits_dir)
    run_dir = Path(args.out_dir) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Remap split paths locally
    tmp_dir = run_dir / "_remapped_splits"
    train_rec = remap_records_paths(splits_dir / "train_17990.json", data_dir, tmp_dir / "train_17990.json")
    train_coco = splits_dir / "train_17990_coco.json"
    val_rec = remap_records_paths(splits_dir / "val_1469.json", data_dir, tmp_dir / "val_1469.json")
    val_coco = splits_dir / "val_1469_coco.json"

    model = build_model(args.model_type, arch=args.arch, nc=5).to(device)
    n_params = count_params(model)

    teacher = None
    distiller = None
    if args.teacher_ckpt:
        t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
        t_cfg = t_ckpt["config"]
        teacher = build_model(t_cfg["model_type"], arch=t_cfg["arch"], nc=5).to(device)
        teacher.load_state_dict(t_ckpt.get("ema_state_dict") or t_ckpt["model_state_dict"])
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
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
        print(f"[{args.name}] Loaded Teacher {args.teacher_ckpt}", flush=True)

    train_ds = DroneVehicleEOIRDataset(
        train_rec,
        train_coco,
        modality=model.modality,
        augment=True,
        robust_aug=args.robust_aug,
        robust_mode=args.robust_mode,
        rare_oversample=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        drop_last=True,
        pin_memory=(device == "cuda"),
        persistent_workers=args.num_workers > 0,
    )

    criterion = model.init_criterion()
    opt_modules = [model] + ([distiller] if distiller is not None else [])
    optimizer = torch.optim.AdamW(make_param_groups(opt_modules, weight_decay=args.weight_decay), lr=args.lr)
    ema = ModelEMA(model, decay=0.995, tau=500.0)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(2 * len(train_loader), max(50, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(warmup_steps, 1))
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp_dtype == torch.float16))

    print(
        f"[{args.name}] START device={device} amp={use_amp}({amp_dtype}) model={args.model_type}/{args.arch} "
        f"params={n_params/1e6:.2f}M train={len(train_ds)} epochs={args.epochs} bs={args.batch_size} "
        f"robust={args.robust_aug}({args.robust_mode}) gate_w={args.gate_loss_weight} distill={bool(teacher)}",
        flush=True,
    )

    best_score = -1.0
    history: list[dict[str, Any]] = []
    best_ckpt_path = run_dir / "best.pt"
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        if distiller is not None:
            distiller.train()
        ep_loss = ep_det = ep_kd = ep_gate = 0.0
        n_ok = skipped = 0
        t_ep = time.perf_counter()

        for batch in train_loader:
            imgs = batch["img"].to(device, non_blocking=True)
            targets = {
                "batch_idx": batch["batch_idx"].to(device, non_blocking=True),
                "cls": batch["cls"].to(device, non_blocking=True),
                "bboxes": batch["bboxes"].to(device, non_blocking=True),
            }
            gate_targets = batch["gate_targets"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            alpha_map = None
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                if isinstance(model, GateEOIRYOLO) and args.gate_loss_weight > 0:
                    preds, alpha_map = model.forward_with_alpha(imgs)
                else:
                    preds = model(imgs)
            preds_fp32 = cast_to_fp32(preds)
            det_loss_vec, _ = criterion(preds_fp32, targets)
            det_loss = det_loss_vec.sum()
            loss = det_loss
            kd_val = gate_val = 0.0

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
                    with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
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
                skipped += 1
                scheduler.step()
                continue

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                if not torch.isfinite(grad_norm):
                    skipped += 1
                    scaler.update()
                    scheduler.step()
                    continue
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                if not torch.isfinite(grad_norm):
                    skipped += 1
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
        rec: dict[str, Any] = {
            "epoch": epoch,
            "loss": round(ep_loss / denom, 4),
            "det_loss": round(ep_det / denom, 4),
            "kd_loss": round(ep_kd / denom, 4),
            "gate_loss": round(ep_gate / denom, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "sec": round(ep_time, 1),
            "skipped": skipped,
        }

        if (epoch % args.val_every == 0) or (epoch == args.epochs):
            fast_res = evaluate_suite(
                lambda ldr: predict_pytorch(ema.ema, ldr, device=device),
                val_rec,
                val_coco,
                modality=model.modality,
                regimes=["clean"],
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            val_m50 = fast_res["regimes"]["clean"]["mAP50"]
            val_m5095 = fast_res["regimes"]["clean"]["mAP50_95"]
            val_dark = fast_res["regimes"]["pitch_dark"]["mAP50"]
            rec["val_clean_mAP50"] = val_m50
            rec["val_clean_mAP50_95"] = val_m5095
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
                f"| val mAP50={val_m50:.4f} mAP50:95={val_m5095:.4f} dark={val_dark:.4f} ({ep_time:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"[{args.name}] ep {epoch:02d}/{args.epochs} | loss={rec['loss']:.3f} kd={rec['kd_loss']:.3f} gate={rec['gate_loss']:.3f} lr={rec['lr']:.5f} ({ep_time:.1f}s)",
                flush=True,
            )
        history.append(rec)

    # Final export + val_1469 full stress eval
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["ema_state_dict"])
    model.eval()
    onnx_path = run_dir / "best_fp32.onnx"
    export_to_onnx(model, onnx_path)
    gate_alphas = measure_gate_alphas(model, val_rec, val_coco, device=device)

    full_val = evaluate_suite(
        lambda ldr: predict_pytorch(model, ldr, device=device),
        val_rec,
        val_coco,
        modality=model.modality,
        regimes=["clean", "parallax_12px", "eo_dead", "ir_washout"],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    summary = {
        "name": args.name,
        "config": vars(args),
        "params": n_params,
        "onnx_fp32_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "best_epoch": ckpt["epoch"],
        "total_train_sec": round(time.perf_counter() - t_start, 1),
        "gate_alphas": gate_alphas,
        "val_1469": full_val,
        "history": history,
    }
    (run_dir / "val_metrics.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[{args.name}] DONE ({summary['total_train_sec']}s) | val_1469 clean={full_val['regimes']['clean']['mAP50']:.4f} "
        f"dark={full_val['regimes']['pitch_dark']['mAP50']:.4f} parallax={full_val['regimes']['parallax_12px']['mAP50']:.4f} "
        f"eo_dead={full_val['regimes']['eo_dead']['mAP50']:.4f} ir_washout={full_val['regimes']['ir_washout']['mAP50']:.4f} "
        f"OpRob={full_val['operational_robustness_mAP50']:.4f} | alphas={gate_alphas}",
        flush=True,
    )


if __name__ == "__main__":
    main()
