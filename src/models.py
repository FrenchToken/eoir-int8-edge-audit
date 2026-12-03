"""Unified EO, IR, Naive 4-ch, and GateEOIR YOLO26/YOLO11 architectures."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG

ROOT = Path(__file__).resolve().parents[1]


def _load_pretrained_backbone(arch: str, nc: int = 5) -> DetectionModel:
    """Create DetectionModel(arch, nc=nc) and transfer all shape-matching COCO weights."""
    pt_path = ROOT / f"{arch}.pt"
    pre = YOLO(str(pt_path)).model
    m = DetectionModel(f"{arch}.yaml", ch=3, nc=nc, verbose=False)
    sd_pre = pre.state_dict()
    sd_new = m.state_dict()
    for k, v in sd_pre.items():
        if k in sd_new and sd_new[k].shape == v.shape:
            sd_new[k] = v.clone()
    m.load_state_dict(sd_new)
    for p in m.parameters():
        p.requires_grad_(True)
    m.args = copy.deepcopy(DEFAULT_CFG)
    return m


def _forward_from_layer(det_model: DetectionModel, x: torch.Tensor, start_idx: int) -> Any:
    """Run DetectionModel.model[start_idx:] preserving Ultralytics skip connections."""
    y: list[torch.Tensor | None] = [None] * start_idx
    for idx in range(start_idx, len(det_model.model)):
        m = det_model.model[idx]
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in det_model.save else None)
    return x


class SingleModalityYOLO(nn.Module):
    """Standard 3-channel YOLO26n / YOLO11n on either RGB-only or IR-only."""

    def __init__(self, arch: str = "yolo26n", modality: str = "ir", nc: int = 5):
        super().__init__()
        assert modality in ("rgb", "ir")
        self.arch = arch
        self.modality = modality
        self.nc = nc
        self.in_channels = 3
        self.det = _load_pretrained_backbone(arch, nc=nc)

    def init_criterion(self):
        return self.det.init_criterion()

    def forward(self, x: torch.Tensor):
        return self.det(x)

    def forward_export(self, x: torch.Tensor) -> torch.Tensor:
        out = self.det(x)
        return out[0] if isinstance(out, tuple) else out


class Naive4ChYOLO(nn.Module):
    """Naive early-fusion baseline: concatenate [R, G, B, IR] into expanded 4-ch layer 0."""

    def __init__(self, arch: str = "yolo26n", nc: int = 5):
        super().__init__()
        self.arch = arch
        self.modality = "eoir"
        self.nc = nc
        self.in_channels = 4
        self.det = _load_pretrained_backbone(arch, nc=nc)

        # Expand first conv from 3 -> 4 channels while preserving pretrained RGB filters
        c0: Conv = self.det.model[0]
        old_conv = c0.conv
        new_conv = nn.Conv2d(
            4,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            dilation=old_conv.dilation,
            groups=old_conv.groups,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_conv.weight * 0.75)
            new_conv.weight[:, 3:4].copy_(old_conv.weight.mean(dim=1, keepdim=True) * 0.75)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        c0.conv = new_conv

    def init_criterion(self):
        return self.det.init_criterion()

    def forward(self, x: torch.Tensor):
        return self.det(x)

    def forward_export(self, x: torch.Tensor) -> torch.Tensor:
        out = self.det(x)
        return out[0] if isinstance(out, tuple) else out


class ParallaxAlignBlock(nn.Module):
    """Lightweight INT8-friendly local alignment block (+-16 px receptive field at stride 4)."""

    def __init__(self, ch: int):
        super().__init__()
        # Multi-scale depthwise context over EO conditioned by IR
        self.dw_local = nn.Conv2d(ch, ch, kernel_size=5, stride=1, padding=2, groups=ch, bias=False)
        self.dw_wide = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=2, dilation=2, groups=ch, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(ch * 3, ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ch, eps=0.001, momentum=0.03),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, groups=ch, bias=False),
            nn.Conv2d(ch, ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ch, eps=0.001, momentum=0.03),
        )
        # Initialize residual near zero so pretrained stem features start clean
        nn.init.zeros_(self.fuse[-1].weight)

    def forward(self, f_eo: torch.Tensor, f_ir: torch.Tensor) -> torch.Tensor:
        ctx_local = self.dw_local(f_eo)
        ctx_wide = self.dw_wide(f_eo)
        delta = self.fuse(torch.cat([ctx_local, ctx_wide, f_ir], dim=1))
        return f_eo + delta


class QuadraticReliabilityGate(nn.Module):
    """
    Bounded EO/IR Reliability Gate (100% pure Conv/BN/Sigmoid ops for Static INT8).

    f_fused = alpha * f_eo + (1 - alpha) * f_ir + (alpha * (1 - alpha)) * interact([f_eo, f_ir])
    - EO dead  -> alpha -> 0 -> pure f_ir (zero noise leak from dead EO)
    - IR dead  -> alpha -> 1 -> pure f_eo (zero noise leak from washed-out IR)
    - Both ok  -> alpha ~ 0.5 -> convex blend + maximal cross-modal interaction
    """

    def __init__(self, ch: int):
        super().__init__()
        mid = max(ch, 32)
        self.gate_net = nn.Sequential(
            nn.Conv2d(ch * 3, mid, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid, eps=0.001, momentum=0.03),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch, kernel_size=1, stride=1, padding=0, bias=True),
        )
        # Start neutral (alpha = 0.5)
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

        self.interact = nn.Sequential(
            nn.Conv2d(ch * 2, ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ch, eps=0.001, momentum=0.03),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ch, eps=0.001, momentum=0.03),
        )
        nn.init.zeros_(self.interact[-1].weight)

    def forward(self, f_eo: torch.Tensor, f_ir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff = torch.abs(f_eo - f_ir)
        alpha = torch.sigmoid(self.gate_net(torch.cat([f_eo, f_ir, diff], dim=1)))
        one_minus = 1.0 - alpha
        synergy = (alpha * one_minus) * self.interact(torch.cat([f_eo, f_ir], dim=1))
        fused = alpha * f_eo + one_minus * f_ir + synergy
        return fused, alpha


class GateEOIRYOLO(nn.Module):
    """
    Novel Lightweight Edge EO+IR Detector:
    - Independent EO-stem (3->c1->c2) & IR-stem (1->c1->c2) with separate BatchNorm stats
      (eliminates night-RGB vs hot-IR dynamic-range & INT8 quantization clash)
    - ParallaxAlignBlock (+-16 px effective alignment at stride 4 via pure Conv2d)
    - QuadraticReliabilityGate (graceful degradation under EO-dead / IR-washout)
    - Shared pretrained YOLO26n / YOLO26s backbone + neck + DFL-free head
    """

    def __init__(self, arch: str = "yolo26n", nc: int = 5, use_align: bool = True):
        super().__init__()
        self.arch = arch
        self.modality = "eoir"
        self.nc = nc
        self.in_channels = 4
        self.use_align = use_align

        self.det = _load_pretrained_backbone(arch, nc=nc)
        c1 = self.det.model[0].conv.out_channels
        c2 = self.det.model[1].conv.out_channels

        # Clone pretrained layers [0, 1] for EO stem
        self.eo_stem = nn.Sequential(
            copy.deepcopy(self.det.model[0]),
            copy.deepcopy(self.det.model[1]),
        )
        # Build IR stem (1 -> c1 -> c2) initialized by summing pretrained RGB weights
        ir_l0 = Conv(1, c1, k=3, s=2)
        with torch.no_grad():
            ir_l0.conv.weight.copy_(self.det.model[0].conv.weight.sum(dim=1, keepdim=True))
            ir_l0.bn.load_state_dict(self.det.model[0].bn.state_dict())
        ir_l1 = copy.deepcopy(self.det.model[1])
        self.ir_stem = nn.Sequential(ir_l0, ir_l1)

        # Remove unused original stem params so they don't bloat state_dict / param count
        self.det.model[0] = nn.Identity()
        self.det.model[1] = nn.Identity()

        self.align_eo = ParallaxAlignBlock(c2) if use_align else None
        self.gate = QuadraticReliabilityGate(c2)

    def init_criterion(self):
        return self.det.init_criterion()

    def forward_stem(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eo = x[:, :3, :, :]
        ir = x[:, 3:4, :, :]
        f_eo = self.eo_stem(eo)
        f_ir = self.ir_stem(ir)
        if self.align_eo is not None:
            f_eo = self.align_eo(f_eo, f_ir)
        fused, alpha = self.gate(f_eo, f_ir)
        return fused, alpha

    def forward(self, x: torch.Tensor):
        fused, _ = self.forward_stem(x)
        return _forward_from_layer(self.det, fused, start_idx=2)

    def forward_with_alpha(self, x: torch.Tensor):
        fused, alpha = self.forward_stem(x)
        out = _forward_from_layer(self.det, fused, start_idx=2)
        return out, alpha

    def forward_export(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)
        return out[0] if isinstance(out, tuple) else out


class ExportWrapper(nn.Module):
    """Clean ONNX export wrapper returning a single tensor [B, 4+nc, N]."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_export(x)


def build_model(model_type: str, arch: str = "yolo26n", nc: int = 5) -> nn.Module:
    if model_type == "rgb_only":
        return SingleModalityYOLO(arch=arch, modality="rgb", nc=nc)
    if model_type == "ir_only":
        return SingleModalityYOLO(arch=arch, modality="ir", nc=nc)
    if model_type == "naive_4ch":
        return Naive4ChYOLO(arch=arch, nc=nc)
    if model_type == "gate_eoir":
        return GateEOIRYOLO(arch=arch, nc=nc, use_align=True)
    if model_type == "gate_eoir_noalign":
        return GateEOIRYOLO(arch=arch, nc=nc, use_align=False)
    raise ValueError(f"Unknown model_type: {model_type}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def export_to_onnx(model: nn.Module, out_path: Path, opset: int = 17) -> Path:
    model_cpu = copy.deepcopy(model).cpu().eval()
    wrapper = ExportWrapper(model_cpu).eval()
    ch = model_cpu.in_channels
    dummy = torch.randn(1, ch, 512, 640)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["images"],
        output_names=["preds"],
        dynamic_axes={"images": {0: "batch"}, "preds": {0: "batch"}},
        do_constant_folding=True,
        dynamo=False,
    )
    return out_path
