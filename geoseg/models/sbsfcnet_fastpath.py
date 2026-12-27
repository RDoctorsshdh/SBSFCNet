"""Single-file, inference-only optimizations and benchmark for approved residual SBSFCNet.

Training and accuracy tests do not import this file. No model source is modified.
Common fusion implementations are embedded here to keep SBSFCNet optimizations together.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import types

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from geoseg.models.SBSFCNet import SBSFCNet, EGA, MAMM, BE
from geoseg.models.SS2D import SS2D, selective_scan_fn


import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _depthwise_gate_kernel(
        query_ptr,
        key_ptr,
        query_weight_ptr,
        key_weight_ptr,
        output_ptr,
        height: tl.constexpr,
        width: tl.constexpr,
        channels: tl.constexpr,
        count: tl.constexpr,
        block: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        valid = offsets < count
        x = offsets % width
        packed = offsets // width
        y = packed % height
        packed = packed // height
        channel = packed % channels
        batch = packed // channels
        query_value = tl.zeros((block,), dtype=tl.float32)
        key_value = tl.zeros((block,), dtype=tl.float32)

        for row in tl.static_range(0, 3):
            source_y = y + row - 1
            valid_y = (source_y >= 0) & (source_y < height)
            for column in tl.static_range(0, 3):
                source_x = x + column - 1
                source_valid = (
                    valid & valid_y & (source_x >= 0) & (source_x < width)
                )
                source_offset = (
                    ((batch * channels + channel) * height + source_y)
                    * width
                    + source_x
                )
                weight_offset = channel * 9 + row * 3 + column
                query_value += tl.load(
                    query_ptr + source_offset,
                    mask=source_valid,
                    other=0.0,
                ) * tl.load(query_weight_ptr + weight_offset)
                key_value += tl.load(
                    key_ptr + source_offset,
                    mask=source_valid,
                    other=0.0,
                ) * tl.load(key_weight_ptr + weight_offset)

        gated = query_value * tl.sigmoid(key_value)
        tl.store(output_ptr + offsets, gated, mask=valid)


    @triton.jit
    def _mamm_branches_kernel(
        input_ptr,
        weight1_ptr,
        weight3_ptr,
        weight5_ptr,
        weight7_ptr,
        output_ptr,
        height: tl.constexpr,
        width: tl.constexpr,
        channels: tl.constexpr,
        count: tl.constexpr,
        block: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        valid = offsets < count
        x = offsets % width
        packed = offsets // width
        y = packed % height
        packed = packed // height
        channel = packed % channels
        batch = packed // channels
        input_value = tl.load(input_ptr + offsets, mask=valid, other=0.0)
        branch1 = input_value * tl.load(weight1_ptr + channel)
        branch3 = tl.zeros((block,), dtype=tl.float32)
        branch5 = tl.zeros((block,), dtype=tl.float32)
        branch7 = tl.zeros((block,), dtype=tl.float32)

        for row in tl.static_range(0, 7):
            source_y = y + row - 3
            valid_y = (source_y >= 0) & (source_y < height)
            for column in tl.static_range(0, 7):
                source_x = x + column - 3
                source_valid = (
                    valid & valid_y & (source_x >= 0) & (source_x < width)
                )
                source_offset = (
                    ((batch * channels + channel) * height + source_y)
                    * width
                    + source_x
                )
                value = tl.load(
                    input_ptr + source_offset,
                    mask=source_valid,
                    other=0.0,
                )
                branch7 += value * tl.load(
                    weight7_ptr + channel * 49 + row * 7 + column
                )
                if row >= 1:
                    if row <= 5:
                        if column >= 1:
                            if column <= 5:
                                branch5 += value * tl.load(
                                    weight5_ptr
                                    + channel * 25
                                    + (row - 1) * 5
                                    + column
                                    - 1
                                )
                if row >= 2:
                    if row <= 4:
                        if column >= 2:
                            if column <= 4:
                                branch3 += value * tl.load(
                                    weight3_ptr
                                    + channel * 9
                                    + (row - 2) * 3
                                    + column
                                    - 2
                                )

        plane = height * width
        batch_base = batch * 4 * channels * plane
        channel_offset = channel * plane + y * width + x
        branch_stride = channels * plane
        tl.store(output_ptr + batch_base + channel_offset, branch1, mask=valid)
        tl.store(
            output_ptr + batch_base + branch_stride + channel_offset,
            branch3,
            mask=valid,
        )
        tl.store(
            output_ptr + batch_base + 2 * branch_stride + channel_offset,
            branch5,
            mask=valid,
        )
        tl.store(
            output_ptr + batch_base + 3 * branch_stride + channel_offset,
            branch7,
            mask=valid,
        )


    @triton.jit
    def _sobel_attention_kernel(
        input_ptr,
        horizontal_weight_ptr,
        vertical_weight_ptr,
        projection_weight_ptr,
        output_ptr,
        height: tl.constexpr,
        width: tl.constexpr,
        channels: tl.constexpr,
        channel_block: tl.constexpr,
    ):
        pixel = tl.program_id(0)
        batch = pixel // (height * width)
        spatial = pixel % (height * width)
        y = spatial // width
        x = spatial % width
        channel = tl.arange(0, channel_block)
        channel_valid = channel < channels
        horizontal = tl.zeros((channel_block,), dtype=tl.float32)
        vertical = tl.zeros((channel_block,), dtype=tl.float32)

        for row in tl.static_range(0, 3):
            source_y = y + row - 1
            valid_y = (source_y >= 0) & (source_y < height)
            for column in tl.static_range(0, 3):
                source_x = x + column - 1
                source_valid = (
                    channel_valid
                    & valid_y
                    & (source_x >= 0)
                    & (source_x < width)
                )
                source_offset = (
                    ((batch * channels + channel) * height + source_y)
                    * width
                    + source_x
                )
                value = tl.load(
                    input_ptr + source_offset,
                    mask=source_valid,
                    other=0.0,
                )
                weight_offset = channel * 9 + row * 3 + column
                horizontal += value * tl.load(
                    horizontal_weight_ptr + weight_offset,
                    mask=channel_valid,
                    other=0.0,
                )
                vertical += value * tl.load(
                    vertical_weight_ptr + weight_offset,
                    mask=channel_valid,
                    other=0.0,
                )

        magnitude = tl.abs(horizontal) + tl.abs(vertical)
        projection = tl.load(
            projection_weight_ptr + channel,
            mask=channel_valid,
            other=0.0,
        )
        gate_logit = tl.sum(magnitude * projection, axis=0)
        gate = tl.sigmoid(gate_logit)
        output_offset = (
            ((batch * channels + channel) * height + y) * width + x
        )
        feature = tl.load(
            input_ptr + output_offset,
            mask=channel_valid,
            other=0.0,
        )
        tl.store(
            output_ptr + output_offset,
            feature + feature * gate,
            mask=channel_valid,
        )


def fused_depthwise_gate(query, key, query_weight, key_weight):
    if triton is None:
        raise RuntimeError("Triton is required")
    if not (query.is_cuda and query.dtype == torch.float32 and query.is_contiguous()):
        raise ValueError("The specialized kernel requires contiguous CUDA FP32 input")
    output = torch.empty_like(query)
    _, channels, height, width = query.shape
    count = query.numel()
    block = 256
    _depthwise_gate_kernel[(triton.cdiv(count, block),)](
        query,
        key,
        query_weight,
        key_weight,
        output,
        height,
        width,
        channels,
        count,
        block,
        num_warps=4,
    )
    return output


def fused_mamm_branches(feature, branches):
    if triton is None:
        raise RuntimeError("Triton is required")
    if not (feature.is_cuda and feature.dtype == torch.float32 and feature.is_contiguous()):
        raise ValueError("The specialized kernel requires contiguous CUDA FP32 input")
    batch, channels, height, width = feature.shape
    output = torch.empty(
        batch,
        channels * 4,
        height,
        width,
        device=feature.device,
        dtype=feature.dtype,
    )
    count = feature.numel()
    block = 128
    _mamm_branches_kernel[(triton.cdiv(count, block),)](
        feature,
        branches[0].weight,
        branches[1].weight,
        branches[2].weight,
        branches[3].weight,
        output,
        height,
        width,
        channels,
        count,
        block,
        num_warps=4,
    )
    return output


def fused_sobel_attention(
    feature, horizontal_weight, vertical_weight, projection_weight
):
    if triton is None:
        raise RuntimeError("Triton is required")
    if not (feature.is_cuda and feature.dtype == torch.float32 and feature.is_contiguous()):
        raise ValueError("The specialized kernel requires contiguous CUDA FP32 input")
    batch, channels, height, width = feature.shape
    output = torch.empty_like(feature)
    channel_block = triton.next_power_of_2(channels)
    _sobel_attention_kernel[(batch * height * width,)](
        feature,
        horizontal_weight,
        vertical_weight,
        projection_weight,
        output,
        height,
        width,
        channels,
        channel_block,
        num_warps=4,
    )
    return output


def _ega(self, query_feature, gate_feature):
    self._sbsfcnet_calls += 1
    query = self.query_norm(query_feature)
    gate = self.gate_norm(gate_feature)
    gated = fused_depthwise_gate(query, gate,
                                self.q_dw.weight, self.k_dw.weight)
    return query + self.out_pw(gated)

def _mamm(self, feature):
    self._sbsfcnet_calls += 1
    multi_scale = self.branch_mix(fused_mamm_branches(feature, self.branches))
    return feature + self.channel_attention(multi_scale + self.spatial_attention(feature))

def _sobel(self, feature):
    self._sbsfcnet_calls += 1
    return fused_sobel_attention(feature, self.sobel_x_conv.weight,
                                 self.sobel_y_conv.weight, self.edge_projection.weight)

def _fold_norms(module):
    count = 0
    for child in module.children():
        count += _fold_norms(child)
    if isinstance(module, nn.Sequential):
        keys = list(module._modules)
        for first, second in zip(keys, keys[1:]):
            conv, norm = module._modules[first], module._modules[second]
            if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                module._modules[first] = fuse_conv_bn_eval(conv, norm)
                module._modules[second] = nn.Identity()
                count += 1
    # timm RegNet uses ConvBnAct in some versions and plain conv/bn pairs in others.
    for conv_name, norm_name in (("conv", "bn"), ("conv1", "bn1"),
                                 ("conv2", "bn2"), ("conv3", "bn3")):
        conv, norm = getattr(module, conv_name, None), getattr(module, norm_name, None)
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
            # BatchNormAct2d subclasses may include an activation; retain it.
            activation = getattr(norm, "act", None)
            drop = getattr(norm, "drop", None)
            if drop is not None and not isinstance(drop, nn.Identity):
                continue
            setattr(module, conv_name, fuse_conv_bn_eval(conv, norm))
            setattr(module, norm_name, activation if activation is not None else nn.Identity())
            count += 1
    return count

def fastpath_call_counts(model):
    return {name: module._sbsfcnet_calls for name, module in model.named_modules()
            if hasattr(module, "_sbsfcnet_calls")}


@triton.jit
def _ss2d_merge_norm_gate(Y, Z, W, Bias, Out,
                         H: tl.constexpr, Width: tl.constexpr, D: tl.constexpr,
                         Z0: tl.constexpr, Z1: tl.constexpr, Z2: tl.constexpr, Z3: tl.constexpr,
                         Eps: tl.constexpr, CD: tl.constexpr, Pixels: tl.constexpr):
    spatial = tl.program_id(0) * Pixels + tl.arange(0, Pixels)
    batch = tl.program_id(1)
    channel = tl.arange(0, CD)
    length = H * Width
    row, column = spatial // Width, spatial % Width
    transposed = column * H + row
    mask = (channel[:, None] < D) & (spatial[None, :] < length)
    base = batch * 4 * D * length + channel[:, None] * length
    a = tl.load(Y + base + spatial[None, :], mask=mask, other=0.0)
    b = tl.load(Y + base + 2 * D * length + length - 1 - spatial[None, :], mask=mask, other=0.0)
    c = tl.load(Y + base + D * length + transposed[None, :], mask=mask, other=0.0)
    d = tl.load(Y + base + 3 * D * length + length - 1 - transposed[None, :], mask=mask, other=0.0)
    merged = ((a + b) + c) + d
    mean = tl.sum(merged, axis=0) / D
    centered = tl.where(channel[:, None] < D, merged - mean[None, :], 0.0)
    variance = tl.sum(centered * centered, axis=0) / D
    scale = tl.load(W + channel, mask=channel < D, other=0.0)
    bias = tl.load(Bias + channel, mask=channel < D, other=0.0)
    norm = centered * tl.libdevice.rsqrt(variance[None, :] + Eps)
    norm = norm * scale[:, None] + bias[:, None]
    z = tl.load(Z + batch * Z0 + row[None, :] * Z1 + column[None, :] * Z2
                + channel[:, None] * Z3, mask=mask, other=0.0)
    value = norm * (z * tl.sigmoid(z))
    tl.store(Out + (batch * length + spatial[None, :]) * D + channel[:, None], value, mask=mask)


def fused_ss2d_merge_norm_gate(y, z, norm):
    batch, height, width, channels = z.shape
    assert y.shape == (batch, 4, channels, height * width) and y.is_contiguous()
    assert y.is_cuda and y.dtype == z.dtype == torch.float32
    out = torch.empty((batch, height, width, channels), device=y.device, dtype=y.dtype)
    _ss2d_merge_norm_gate[(triton.cdiv(height * width, 8), batch)](
        y, z, norm.weight, norm.bias, out, height, width, channels,
        *z.stride(), norm.eps, triton.next_power_of_2(channels), 8, num_warps=4)
    return out


def _ss2d_forward(self, image, **kwargs):
    if self.training or torch.is_grad_enabled() or not image.is_cuda or image.dtype != torch.float32:
        raise ValueError("SBSFCNet SS2D fastpath requires CUDA FP32 eval inference")
    self._sbsfcnet_accel_calls += 1
    batch, height, width, _ = image.shape
    x, z = self.in_proj(image).chunk(2, dim=-1)
    x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))
    length, directions = height * width, 4
    ordered = torch.stack((x.view(batch, -1, length),
        x.transpose(2, 3).contiguous().view(batch, -1, length)), dim=1)
    xs = torch.cat((ordered, ordered.flip(-1)), dim=1)
    projected = self.x_proj_weight.shape[1]
    x_dbl = F.conv1d(xs.reshape(batch, directions * self.d_inner, length),
        self.x_proj_weight.reshape(directions * projected, self.d_inner, 1),
        groups=directions).view(batch, directions, projected, length)
    dt, Bs, Cs = x_dbl.split((self.dt_rank, self.d_state, self.d_state), dim=2)
    dt = F.conv1d(dt.reshape(batch, directions * self.dt_rank, length),
        self.dt_projs_weight.reshape(directions * self.d_inner, self.dt_rank, 1),
        groups=directions).view(batch, directions * self.d_inner, length)
    y = selective_scan_fn(xs.float().view(batch, -1, length), dt.contiguous().float(),
        self._sbsfcnet_accel_A, Bs.float(), Cs.float(), self._sbsfcnet_accel_D,
        z=None, delta_bias=self._sbsfcnet_accel_dt_bias, delta_softplus=True,
        return_last_state=False).view(batch, directions, self.d_inner, length).contiguous()
    y = fused_ss2d_merge_norm_gate(y, z, self.out_norm)
    out = self.out_proj(y)
    return self.dropout(out) if self.dropout is not None else out


def _backbone_forward(self, image):
    if self.training or torch.is_grad_enabled() or image.dtype != torch.float32 or not image.is_cuda:
        raise ValueError("Compiled SBSFCNet backbone requires CUDA FP32 eval inference")
    self._sbsfcnet_accel_calls += 1
    return self._sbsfcnet_accel_compiled(image)


def enable_sbsfcnet_fastpath(model, compile_backbone=True, fuse_ss2d=True, fold_batchnorm=True):
    """Call only after loading trained weights, eval(), float(), and cuda()."""
    assert not model.training and next(model.parameters()).is_cuda
    assert next(model.parameters()).dtype == torch.float32
    counts = dict(ega=0, mamm=0, sobel=0, folded_batchnorm=0, ss2d_fused=0, compiled_backbone=0)
    for module in model.modules():
        if hasattr(module, "_sbsfcnet_original_forward"):
            raise ValueError("SBSFCNet fastpath is already enabled")
        for kind, fn, key in ((EGA, _ega, "ega"), (MAMM, _mamm, "mamm"), (BE, _sobel, "sobel")):
            if isinstance(module, kind):
                module._sbsfcnet_original_forward = module.forward
                module.forward = types.MethodType(fn, module)
                module._sbsfcnet_calls = 0
                counts[key] += 1
                break
    assert (counts["ega"], counts["mamm"], counts["sobel"]) == (9, 4, 1)
    if fold_batchnorm:
        # pre_norm consumes a branch shared with the local output: do not fold
        # it into local_projection, which would change that local output.
        counts["folded_batchnorm"] = _fold_norms(model)
    if fuse_ss2d:
        with torch.inference_mode():
            for module in model.modules():
                if isinstance(module, SS2D):
                    module._sbsfcnet_accel_A = -module.A_logs.float().exp()
                    module._sbsfcnet_accel_D = module.Ds.float().view(-1)
                    module._sbsfcnet_accel_dt_bias = module.dt_projs_bias.float().view(-1)
                    module._sbsfcnet_accel_original_forward = module.forward
                    module.forward = types.MethodType(_ss2d_forward, module)
                    module._sbsfcnet_accel_calls = 0
                    counts["ss2d_fused"] += 1
        assert counts["ss2d_fused"] == 3
    if compile_backbone:
        backbone = model.backbone
        assert all(hasattr(backbone, k) for k in ("stem", "s1", "s2", "s3", "s4"))
        stem, s1, s2, s3, s4 = (getattr(backbone, k) for k in ("stem", "s1", "s2", "s3", "s4"))
        def stages(image):
            x = stem(image)
            a = s1(x); b = s2(a); c = s3(b); d = s4(c)
            return [a, b, c, d]
        backbone._sbsfcnet_accel_compiled = torch.compile(stages, fullgraph=True,
            options={"max_autotune": True, "triton.cudagraphs": False})
        backbone._sbsfcnet_accel_original_forward = backbone.forward
        backbone.forward = types.MethodType(_backbone_forward, backbone)
        backbone._sbsfcnet_accel_calls = 0
        counts["compiled_backbone"] = 1
    return counts


def ss2d_backbone_call_counts(model):
    return {name: m._sbsfcnet_accel_calls for name, m in model.named_modules()
            if hasattr(m, "_sbsfcnet_accel_calls")}


def validate_ss2d_kernel():
    rows = []
    for batch, channels, height, width, zeros in ((1, 48, 32, 32, False),
            (1, 48, 64, 64, False), (2, 16, 7, 9, False), (1, 3, 5, 7, True)):
        y = torch.randn(batch, 4, channels, height * width, device="cuda")
        if zeros: y.zero_()
        z = torch.randn(batch, height, width, 2 * channels, device="cuda")[..., channels:]
        norm = nn.LayerNorm(channels).cuda()
        with torch.inference_mode():
            norm.weight.copy_(torch.randn_like(norm.weight)); norm.bias.copy_(torch.randn_like(norm.bias))
            inv = y[:, 2:4].flip(-1)
            wh = y[:, 1].view(batch, channels, width, height).transpose(2, 3).contiguous().view(batch, channels, -1)
            invwh = inv[:, 1].view(batch, channels, width, height).transpose(2, 3).contiguous().view(batch, channels, -1)
            merged = y[:, 0] + inv[:, 0] + wh + invwh
            reference = norm(merged.transpose(1, 2).contiguous().view(batch, height, width, channels)) * F.silu(z)
            actual = fused_ss2d_merge_norm_gate(y, z, norm)
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
        rows.append(dict(shape=[batch, height, width, channels], noncontiguous_gate=not z.is_contiguous(),
            zero_variance=zeros, max_abs_error=(actual-reference).abs().max().item(), valid=True))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.checkpoint.is_file() and not args.output.exists()
    def gpu_processes():
        output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
            "--format=csv,noheader,nounits"], text=True)
        return {int(x) for x in output.splitlines() if x.strip().isdigit()}
    assert not gpu_processes(), "The benchmark requires an idle GPU"
    import thop
    torch.manual_seed(42); torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_properties(0)
    assert "V100" in gpu.name and gpu.total_memory >= 31 * 2**30
    model = SBSFCNet(decode_channels=96, num_heads=8, dropout=0.1, pretrained=False, num_classes=6).eval().float()
    ckpt = torch.load(str(args.checkpoint), map_location="cpu")
    weights = {k[4:]: v for k, v in ckpt["state_dict"].items() if k.startswith("net.")}
    model.load_state_dict(weights, strict=True); epoch = ckpt["epoch"]; del ckpt, weights
    params = sum(p.numel() for p in model.parameters()); assert params == 11684981
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.cuda()
    image = torch.randn(1, 3, 512, 512, device="cuda", dtype=torch.float32)
    owner = gpu_processes(); assert len(owner) == 1
    extra_costs = []
    def ssm_cost(module, inputs):
        b, h, w, c = inputs[0].shape
        k, d, n, rank = 4, module.d_inner, module.d_state, module.dt_rank
        projections = b*h*w*(k*d*(rank+2*n)+k*d*rank)
        scan = 9*b*h*w*(k*d)*n + b*h*w*(k*d)
        extra_costs.append(dict(input_shape=[b,h,w,c], d_inner=d, d_state=n,
            projection_macs=projections, scan_estimated_macs=scan, extra_macs=projections+scan))
    handles = [m.register_forward_pre_hook(ssm_cost) for m in model.modules() if isinstance(m, SS2D)]
    with torch.inference_mode(): macs, _ = thop.profile(model, inputs=(image,), verbose=False)
    for h in handles: h.remove()
    assert len(extra_costs) == 3
    for m in model.modules():
        m._buffers.pop("total_ops", None); m._buffers.pop("total_params", None)
        assert not m._forward_hooks and not m._forward_pre_hooks
    inputs = [image, torch.randn_like(image), torch.randn_like(image)]
    with torch.inference_mode(): references = [model(x).clone() for x in inputs]
    kernel_validation = validate_ss2d_kernel()
    def validate(candidate):
        errors, agreements = [], []
        with torch.inference_mode():
            for x, ref in zip(inputs, references):
                output = candidate(x)
                torch.testing.assert_close(output, ref, rtol=1e-4, atol=1e-4)
                errors.append((output-ref).abs().max().item())
                agreements.append((output.argmax(1)==ref.argmax(1)).float().mean().item())
        return dict(max_abs_error=max(errors), min_argmax_agreement=min(agreements),
            inputs_checked=3, rtol=1e-4, atol=1e-4)
    def trial(candidate):
        with torch.inference_mode():
            static = torch.empty_like(image); static.copy_(image)
            expected = candidate(image).clone()
            stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(20): candidate(static)
            torch.cuda.current_stream().wait_stream(stream); torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph): output = candidate(static)
            for _ in range(20): static.copy_(image); graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-4)
            error = (output-expected).abs().max().item()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(100): static.copy_(image); graph.replay()
            end.record(); end.synchronize(); total = begin.elapsed_time(end)
        return dict(fps=100000/total, latency_ms=total/100, total_timed_ms=total, graph_max_abs_error=error)
    variants = []
    specifications = (("reference_cuda_graph", False, False, False, False),
        ("fastpath_cuda_graph", True, False, False, False),
        ("fastpath_bn_fold_cuda_graph", True, True, False, False),
        ("compiled_backbone_fastpath_bn_fold_cuda_graph", True, True, True, False),
        ("compiled_backbone_fused_ss2d_fastpath_bn_fold_cuda_graph", True, True, True, True))
    for name, fast, fold, compiled, fused in specifications:
        candidate = copy.deepcopy(model)
        try:
            counts = enable_sbsfcnet_fastpath(candidate, compiled, fused, fold) if fast else {}
            validation = validate(candidate)
            trials = [trial(candidate) for _ in range(3)]
            latency = statistics.median(v["latency_ms"] for v in trials)
            calls, advanced = fastpath_call_counts(candidate), ss2d_backbone_call_counts(candidate)
            if fast: assert len(calls) == 14 and all(calls.values())
            if compiled: assert advanced.get("backbone", 0) > 0
            if fused: assert len(advanced) == 4 and all(advanced.values())
            result = dict(name=name, valid=True, fastpath=fast, fps=1000/latency, latency_ms=latency,
                timing_trials=3, trial_fps=[v["fps"] for v in trials],
                trial_latency_ms=[v["latency_ms"] for v in trials],
                graph_max_abs_error=max(v["graph_max_abs_error"] for v in trials),
                enabled_modules=counts, actual_fastpath_calls=calls, actual_ss2d_backbone_calls=advanced,
                validation=validation)
        except Exception as error:
            result = dict(name=name, valid=False, fastpath=fast, error=type(error).__name__+": "+str(error))
            if not fast: raise
        variants.append(result); print(json.dumps(result), flush=True)
        assert gpu_processes() == owner, "GPU process set changed during benchmark"
        del candidate; gc.collect(); torch.cuda.empty_cache()
    candidates = [v for v in variants if v["valid"] and v["fastpath"]]
    assert candidates, "No numerically verified fastpath remains"
    selected = max(candidates, key=lambda v: v["fps"])
    extra = sum(v["extra_macs"] for v in extra_costs)
    source_names = ("geoseg/models/SBSFCNet.py", "geoseg/models/SS2D.py", "geoseg/models/sbsfcnet_fastpath.py")
    result = dict(variant="dw3_bn_residual", model_module="geoseg.models.SBSFCNet",
        checkpoint=str(args.checkpoint), checkpoint_epoch0=epoch,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        gpu=gpu.name, gpu_memory_bytes=gpu.total_memory, torch=torch.__version__, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), thop=thop.__version__,
        protocol=dict(batch=1, input_shape=[1,3,512,512], dtype="float32", cuda_graph=True,
            graph_warmup=20, timed_iterations=100, capture_preparation=20, timing_trials=3,
            summary="median of three independent 100-iteration trials", amp=False, tf32=False, tta=False,
            memory_format="contiguous NCHW", timing="CUDA Events", includes="GPU input copy and full model graph replay",
            excludes="CPU/GPU transfer, preprocessing, TTA, postprocessing, compilation, capture"),
        params=params, params_m=params/1e6, trainable_params=trainable, thop_macs=macs,
        thop_gmacs=macs/1e9, thop_gflops_2x_macs=2*macs/1e9,
        ss2d_functional_and_scan_extra_macs=extra, ss2d_cost_breakdown=extra_costs,
        estimated_macs=macs+extra, gmacs=(macs+extra)/1e9, gflops_2x_macs=2*(macs+extra)/1e9,
        counting_note="THOP reference eval model before fastpath plus functional SS2D projections and scan estimate. "
            "Scan MAC-equivalent estimate=9*B*L*D*N+B*L*D, D=4*d_inner; GFLOPs=2*GMACs. "
            "Functional DWT/filtering, interpolation, pooling, elementwise and nonlinear operators are not fully counted.",
        selective_scan_estimate_source="https://github.com/MzeroMiko/VMamba",
        source_sha256={n:hashlib.sha256((REPO/n).read_bytes()).hexdigest() for n in source_names},
        kernel_validation=kernel_validation, target_fps=100, target_reached=selected["fps"]>=100,
        minimum_selected_trial_fps=min(selected["trial_fps"]), variants=variants,
        selected_variant=selected["name"], fps=selected["fps"], latency_ms=selected["latency_ms"],
        fastpath_verified=True, fastpath_call_counter_note="Python calls are counted before and during capture; "
            "CUDA Graph replay executes the captured kernels without Python forwards.",
        speedup_over_reference=selected["fps"]/variants[0]["fps"],
        speedup_observed=selected["fps"]>variants[0]["fps"])
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print("BENCHMARK_COMPLETE "+json.dumps({k:result[k] for k in
        ("params_m", "gmacs", "fps", "latency_ms", "selected_variant", "speedup_over_reference")}), flush=True)


if __name__ == "__main__":
    main()
