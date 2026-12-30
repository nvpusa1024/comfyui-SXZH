# -*- coding: utf-8 -*-
"""
三心转换 (SanxinConvert)
==========================

把任意上游节点产出的 LATENT 转换成下游模型能够直接使用的格式，
彻底解决“通道数 / 维度不匹配”导致的报错，例如：

    Qwen-Image 2.1 潜空间 = 64 通道 / 4D(图像)
        ↓ 直接喂给
    Krea2（Wan21 格式）= 16 通道 / 5D(视频)
        ✗ process_in 均值张量维度对不上 → 报错

本节点会同时处理「通道数」与「维度数」两件事，并提供两种转换模式：

1) 快速通道重塑（默认，无需 VAE）
   仅调整张量的形状（切 / 补 / 复制 / 分组均值），让下游采样器不再报维度错。
   适合潜空间语义接近的模型之间“接力”（例如同系列、或只是想让流程跑通）。

2) VAE 桥接（高质量，需要源 vae + 目标 target_vae）
   先用源 VAE 把潜变量解码回像素，再用目标 VAE 重新编码。
   这是跨模型“语义正确”的唯一方式，出来的图是真正可用的。

把下游 MODEL 接到 `model` 端口即可“自动跟随模型”获取目标通道数与维度，
无需手动填数字。
"""

import torch
import torch.nn.functional as F

import comfy.utils


class 三心转换:
    """把 LATENT 转换成下游任意模型可用的格式。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "method": (
                    [
                        "智能(跟随模型/输入)",
                        "切片前N通道",
                        "零填充",
                        "复制填充",
                        "分组均值压缩",
                        "VAE桥接(高质量)",
                    ],
                ),
                "target_channels": (
                    "INT",
                    {"default": 16, "min": 1, "max": 256, "step": 1},
                ),
                "target_dimensions": (
                    "INT",
                    {"default": 0, "min": 0, "max": 3, "step": 1},
                ),
            },
            "optional": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "target_vae": ("VAE",),
                "preserve_mask": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "convert"
    CATEGORY = "三心/SXZH"

    def convert(
        self,
        latent,
        method,
        target_channels,
        target_dimensions,
        model=None,
        vae=None,
        target_vae=None,
        preserve_mask=True,
    ):
        samples = latent["samples"]
        device = samples.device
        dtype = samples.dtype

        # ---------------------------------------------------------------
        # 方式 A：VAE 桥接（语义正确的跨模型转换）
        # ---------------------------------------------------------------
        if method == "VAE桥接(高质量)":
            if vae is None or target_vae is None:
                raise ValueError(
                    "「VAE桥接」模式需要同时连接 源vae 与 目标target_vae 两个端口。"
                )
            with torch.no_grad():
                pixels = vae.decode(samples)
                new = target_vae.encode(pixels)
            out = dict(latent)
            out["samples"] = new["samples"].to(device=device, dtype=dtype)
            # 解码/重编码后空间尺寸与遮罩可能不一致，谨慎起见丢弃遮罩
            out.pop("noise_mask", None)
            return (out,)

        # ---------------------------------------------------------------
        # 确定目标通道数 / 维度数
        # ---------------------------------------------------------------
        if model is not None:
            try:
                lf = model.get_model_object("latent_format")
                t_ch = int(getattr(lf, "latent_channels", target_channels))
                t_dim = int(getattr(lf, "latent_dimensions", 2))
            except Exception:
                t_ch = target_channels
                t_dim = (
                    target_dimensions
                    if target_dimensions > 0
                    else (3 if samples.dim() == 5 else 2)
                )
        else:
            t_ch = target_channels
            t_dim = (
                target_dimensions
                if target_dimensions > 0
                else (3 if samples.dim() == 5 else 2)
            )

        # ---------------------------------------------------------------
        # 维度对齐：(B, C, H, W) <-> (B, C, F, H, W)
        # ---------------------------------------------------------------
        if samples.dim() == 5 and t_dim == 2:
            # 视频潜变量 -> 图像：取首帧（多数图像接力场景够用）
            samples = samples[:, :, 0]
        elif samples.dim() == 4 and t_dim == 3:
            # 图像潜变量 -> 视频：补一帧（F=1）
            samples = samples.unsqueeze(2)

        # ---------------------------------------------------------------
        # 通道数对齐
        # ---------------------------------------------------------------
        C = samples.shape[1]
        if C != t_ch:
            samples = self._convert_channels(samples, C, t_ch, method)

        # ---------------------------------------------------------------
        # 组装输出
        # ---------------------------------------------------------------
        out = dict(latent)
        out["samples"] = samples.to(device=device, dtype=dtype)
        if preserve_mask and "noise_mask" in out:
            # 维度改变后遮罩尺寸可能不匹配，避免下游再报错则丢弃
            if out["noise_mask"].dim() != samples.dim():
                out.pop("noise_mask", None)
        else:
            out.pop("noise_mask", None)
        return (out,)

    # ------------------------------------------------------------------
    # 内部：通道数重塑
    # ------------------------------------------------------------------
    def _convert_channels(self, samples, C, T, method):
        is_5d = samples.dim() == 5
        if C > T:
            # 源通道多于目标：默认切片前 T 个；分组均值则把 C 均摊成 T 组求均值
            if method == "分组均值压缩":
                return self._group_mean(samples, C, T)
            return samples[:, :T]
        else:
            # 源通道少于目标
            if method == "复制填充":
                r = (T + C - 1) // C
                if is_5d:
                    return samples.repeat(1, r, 1, 1, 1)[:, :T]
                return samples.repeat(1, r, 1, 1)[:, :T]
            if method == "智能(跟随模型/输入)":
                # 能整除就复制，否则零填充
                if T % C == 0:
                    r = T // C
                    if is_5d:
                        return samples.repeat(1, r, 1, 1, 1)
                    return samples.repeat(1, r, 1, 1)
            # 默认 / 零填充
            if is_5d:
                return F.pad(samples, (0, 0, 0, 0, 0, 0, 0, T - C))
            return F.pad(samples, (0, 0, 0, 0, 0, T - C))

    @staticmethod
    def _group_mean(samples, C, T):
        """把 C 个通道按 T 组求均值，压缩成 T 个通道。"""
        is_5d = samples.dim() == 5
        group = max(1, C // T)
        need = group * T
        if need != C:
            if is_5d:
                samples = F.pad(samples, (0, 0, 0, 0, 0, 0, 0, need - C))
            else:
                samples = F.pad(samples, (0, 0, 0, 0, 0, need - C))
        if is_5d:
            # [B, T, group, F, H, W]
            samples = samples.view(samples.shape[0], T, group, *samples.shape[2:])
        else:
            # [B, T, group, H, W]
            samples = samples.view(samples.shape[0], T, group, *samples.shape[2:])
        return samples.mean(dim=2)


# 让 ComfyUI 识别中文节点标题
NODE_CLASS_MAPPINGS = {
    "三心转换": 三心转换,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "三心转换": "三心转换 (SXZH Latent Convert)",
}
