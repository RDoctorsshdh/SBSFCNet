"""SBSFCNet: boundary feedback with serial local convolution and global SS2D features."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class CBR(nn.Sequential):
    """Convolution, batch normalization, and ReLU6."""
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1,
                 norm_layer=nn.BatchNorm2d, bias=False):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, bias=bias,
                      dilation=dilation, stride=stride,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6(),
        )


class CB(nn.Sequential):
    """Convolution and batch normalization."""
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1,
                 norm_layer=nn.BatchNorm2d, bias=False):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, bias=bias,
                      dilation=dilation, stride=stride,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
        )


class CMLP(nn.Module):
    """Channel Multilayer Perceptron with a residual on its normalized input."""
    def __init__(self, num_channels, expansion_ratio=1.5, dropout=0.1):
        super().__init__()
        hidden_channels = int(num_channels * expansion_ratio)
        self.net = nn.Sequential(
            nn.Conv2d(num_channels, hidden_channels, 1, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_channels, num_channels, 1, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, feature):
        return feature + self.net(feature)


class EGA(nn.Module):
    """Efficient Gated Attention. K gates the normalized query Q."""
    def __init__(self, num_channels):
        super().__init__()
        self.query_norm = nn.BatchNorm2d(num_channels)
        self.gate_norm = nn.BatchNorm2d(num_channels)
        self.q_dw = nn.Conv2d(num_channels, num_channels, 3, padding=1,
                              groups=num_channels, bias=False)
        self.k_dw = nn.Conv2d(num_channels, num_channels, 3, padding=1,
                              groups=num_channels, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.out_pw = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, 1, bias=False),
            nn.ReLU(),
        )

    def forward(self, query_feature, gate_feature):
        # Align the boundary gate before BN. FGSM inputs already match.
        if gate_feature.shape[-2:] != query_feature.shape[-2:]:
            gate_feature = F.adaptive_avg_pool2d(gate_feature, query_feature.shape[-2:])
        query = self.query_norm(query_feature)
        gate = self.gate_norm(gate_feature)
        gated_feature = self.q_dw(query) * self.sigmoid(self.k_dw(gate))
        return query + self.out_pw(gated_feature)


class BE(nn.Module):
    """Boundary Enhancement with random, fixed Sobel or learnable Sobel filters."""
    def __init__(self, num_channels, sobel_mode="learnable"):
        super().__init__()
        if sobel_mode not in ("random", "fixed", "learnable"):
            raise ValueError(f"Unknown Sobel mode: {sobel_mode}")
        self.sobel_x_conv = nn.Conv2d(num_channels, num_channels, 3, padding=1,
                                      groups=num_channels, bias=False)
        self.sobel_y_conv = nn.Conv2d(num_channels, num_channels, 3, padding=1,
                                      groups=num_channels, bias=False)
        if sobel_mode != "random":
            sobel_x = self.sobel_x_conv.weight.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
            with torch.no_grad():
                self.sobel_x_conv.weight.copy_(sobel_x)
                self.sobel_y_conv.weight.copy_(sobel_x.T)
            self.sobel_x_conv.requires_grad_(sobel_mode == "learnable")
            self.sobel_y_conv.requires_grad_(sobel_mode == "learnable")
        self.edge_projection = nn.Conv2d(num_channels, 1, 1, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, feature):
        edge_magnitude = self.sobel_x_conv(feature).abs() + self.sobel_y_conv(feature).abs()
        boundary_attention = self.gate(self.edge_projection(edge_magnitude))
        return feature + feature * boundary_attention


class SD(nn.Module):
    """Semantic Denoising by shallow and deep feature fusion."""
    def __init__(self, num_channels):
        super().__init__()
        fused_channels = num_channels * 2
        self.fusion_conv = CB(fused_channels, fused_channels, kernel_size=3)
        self.channel_projection = CBR(fused_channels, num_channels, kernel_size=1)

    def forward(self, shallow_feature, deep_feature):
        deep_feature = F.interpolate(deep_feature, size=shallow_feature.shape[2:],
                                     mode="bilinear", align_corners=False)
        fused_feature = torch.cat([shallow_feature, deep_feature], dim=1)
        return self.channel_projection(self.fusion_conv(fused_feature))


class SDBEB(nn.Module):
    """Semantic Denoising and Boundary Enhancement Block."""
    def __init__(self, num_channels, sobel_mode="learnable"):
        super().__init__()
        self.semantic_denoising = SD(num_channels)
        self.boundary_enhancement = (
            nn.Identity() if sobel_mode == "none" else BE(num_channels, sobel_mode)
        )

    def forward(self, shallow_feature, deep_feature):
        return self.boundary_enhancement(self.semantic_denoising(shallow_feature, deep_feature))


class CLFB(nn.Module):
    """Cross-Level Feedback Block."""
    def __init__(self, num_channels, dropout=0.1):
        super().__init__()
        self.ega = EGA(num_channels)
        self.cmlp_norm = nn.BatchNorm2d(num_channels)
        self.cmlp = CMLP(num_channels, dropout=dropout)

    def forward(self, feature, boundary_feature):
        enhanced = self.ega(feature, boundary_feature)
        return self.cmlp(self.cmlp_norm(enhanced))


class SBFLM(nn.Module):
    """Semantic Boundary Enhancement and Feedback Linkage Module."""
    def __init__(self, num_channels, dropout=0.1, sobel_mode="learnable"):
        super().__init__()
        self.denoising_and_enhancement = SDBEB(num_channels, sobel_mode)
        self.l2 = CLFB(num_channels, dropout)
        self.l3 = CLFB(num_channels, dropout)
        self.l4 = CLFB(num_channels, dropout)

    def forward(self, level1, level2, level3, level4):
        boundary_feature = self.denoising_and_enhancement(level1, level4)
        level2 = self.l2(level2, boundary_feature)
        level3 = self.l3(level3, boundary_feature)
        level4 = self.l4(level4, boundary_feature)
        return boundary_feature, level2, level3, level4


class SAM(nn.Module):
    """Spatial Attention Module."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, feature):
        average_attention = torch.mean(feature, dim=1, keepdim=True)
        maximum_attention, _ = torch.max(feature, dim=1, keepdim=True)
        spatial_attention = self.gate(self.conv(torch.cat([average_attention, maximum_attention], dim=1)))
        return feature * spatial_attention


class CAM(nn.Module):
    """Channel Attention Module."""
    def __init__(self, num_channels, reduction_ratio=4):
        super().__init__()
        hidden_channels = max(num_channels // reduction_ratio, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_channels, hidden_channels, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_channels, num_channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, feature):
        return feature * self.net(feature)


class MAMM(nn.Module):
    """Multi-scale Attention Modeling Module."""
    def __init__(self, num_channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(num_channels, num_channels, 1, groups=num_channels, bias=False),
            nn.Conv2d(num_channels, num_channels, 3, padding=1, groups=num_channels, bias=False),
            nn.Conv2d(num_channels, num_channels, 5, padding=2, groups=num_channels, bias=False),
            nn.Conv2d(num_channels, num_channels, 7, padding=3, groups=num_channels, bias=False),
        ])
        self.branch_mix = CBR(num_channels * 4, num_channels, kernel_size=1)
        self.spatial_attention = SAM()
        self.channel_attention = CAM(num_channels)

    def forward(self, feature):
        multi_scale_feature = self.branch_mix(torch.cat([branch(feature) for branch in self.branches], dim=1))
        spatial_feature = self.spatial_attention(feature)
        attention_feature = self.channel_attention(multi_scale_feature + spatial_feature)
        return feature + attention_feature


class LocalGlobalFeatureExtractor(nn.Module):
    """Extract local features with depthwise 3x3 convolution and global features with residual SS2D."""
    def __init__(self, num_channels):
        super().__init__()
        try:
            from .SS2D import SS2D
        except ImportError as exc:
            raise ImportError("SBSFCNet global feature extraction requires mamba_ssm.") from exc
        self.depthwise_conv3x3 = nn.Conv2d(
            num_channels, num_channels, 3, padding=1,
            groups=num_channels, bias=False)
        self.local_projection = nn.Conv2d(num_channels, num_channels, 1, bias=False)
        self.pre_norm = nn.BatchNorm2d(num_channels)
        self.ss2d = SS2D(d_model=num_channels, dropout=0.0)
        self.output_projection = nn.Conv2d(num_channels, num_channels, 1, bias=False)

    def forward(self, feature):
        shortcut = feature
        local_feature = self.local_projection(self.depthwise_conv3x3(feature))
        global_feature = self.pre_norm(local_feature)
        # SS2D uses NHWC; the surrounding decoder uses NCHW.
        global_feature = global_feature.permute(0, 2, 3, 1).contiguous()
        global_feature = self.ss2d(global_feature)
        global_feature = global_feature.permute(0, 3, 1, 2).contiguous()
        global_feature = self.output_projection(global_feature)
        global_feature = shortcut + global_feature
        return local_feature, global_feature


class FGIM(nn.Module):
    """Frequency-Guided Interaction Module for one spatial-frequency pair."""
    def __init__(self, num_channels, dropout=0.1):
        super().__init__()
        self.ega = EGA(num_channels)
        self.cmlp_norm = nn.BatchNorm2d(num_channels)
        self.cmlp = CMLP(num_channels, dropout=dropout)

    def forward(self, spatial_feature, frequency_feature):
        # The spatial feature is Q, and the frequency feature is K.
        guided = self.ega(spatial_feature, frequency_feature)
        return self.cmlp(self.cmlp_norm(guided))


class FGSM(nn.Module):
    """Frequency-Guided Spatial Modeling Module."""
    def __init__(self, num_channels, reverse_pairing=False, dropout=0.1):
        super().__init__()
        self.reverse_pairing = reverse_pairing
        self.spatial_extractor = LocalGlobalFeatureExtractor(num_channels)
        self.low_frequency_interaction = FGIM(num_channels, dropout)
        self.high_frequency_interaction = FGIM(num_channels, dropout)
        self.output_projection = nn.Conv2d(num_channels * 2, num_channels, 1, bias=False)

    def forward(self, feature, low_frequency, high_frequency):
        local_feature, global_feature = self.spatial_extractor(feature)
        if self.reverse_pairing:
            local_feature = self.high_frequency_interaction(local_feature, high_frequency)
            global_feature = self.low_frequency_interaction(global_feature, low_frequency)
        else:
            local_feature = self.low_frequency_interaction(local_feature, low_frequency)
            global_feature = self.high_frequency_interaction(global_feature, high_frequency)
        return feature + self.output_projection(torch.cat([local_feature, global_feature], dim=1))


class WFP(nn.Module):
    """Wavelet Frequency Pyramid with one projection followed by AvgPool scaling."""
    def __init__(self, decode_channels, wavelet="haar"):
        super().__init__()
        try:
            from pytorch_wavelets import DWTForward
        except ImportError as exc:
            raise ImportError("SBSFCNet requires pytorch_wavelets.") from exc
        self.image_downsample = nn.Conv2d(3, 3, 3, stride=2, padding=1, bias=False)
        self.dwt_forward = DWTForward(J=1, wave=wavelet, mode="zero")
        self.low_frequency_projection = nn.Conv2d(3, decode_channels, 1, bias=False)
        self.high_frequency_projection = nn.Conv2d(9, decode_channels, 1, bias=False)
        self.frequency_downsample = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, image):
        downsampled_image = self.image_downsample(image)
        low_frequency, high_frequency_list = self.dwt_forward(downsampled_image)
        low_frequency = self.low_frequency_projection(low_frequency)
        high_frequency = self.high_frequency_projection(high_frequency_list[0].flatten(1, 2))
        low_frequency_f2 = self.frequency_downsample(low_frequency)
        high_frequency_f2 = self.frequency_downsample(high_frequency)
        low_frequency_f3 = self.frequency_downsample(low_frequency_f2)
        high_frequency_f3 = self.frequency_downsample(high_frequency_f2)
        return ((low_frequency, high_frequency),
                (low_frequency_f2, high_frequency_f2),
                (low_frequency_f3, high_frequency_f3))


class Decoder(nn.Module):
    """Decoder applying SBFLM, MAMM, and FGSM at their original stages."""
    def __init__(self, encoder_channels, decode_channels=96, num_heads=8,
                 dropout=0.1, num_classes=6, *, sbflm_only=False, sobel_mode="learnable",
                 reverse_pairing=False, bflm_only=None):
        super().__init__()
        if bflm_only is not None:  # Legacy ablation keyword.
            sbflm_only = bflm_only
        self.p1 = nn.Conv2d(encoder_channels[0], decode_channels, 1, bias=False)
        self.p2 = nn.Conv2d(encoder_channels[1], decode_channels, 1, bias=False)
        self.p3 = nn.Conv2d(encoder_channels[2], decode_channels, 1, bias=False)
        self.p4 = nn.Conv2d(encoder_channels[3], decode_channels, 1, bias=False)
        self.sbflm = SBFLM(decode_channels, dropout, sobel_mode)
        self.m4, self.m3, self.m2, self.m1 = (
            nn.Identity() if sbflm_only else MAMM(decode_channels) for _ in range(4)
        )
        self.r3 = nn.Conv2d(decode_channels * 2, decode_channels, 1, bias=False)
        self.r2 = nn.Conv2d(decode_channels * 2, decode_channels, 1, bias=False)
        self.r1 = nn.Conv2d(decode_channels * 2, decode_channels, 1, bias=False)
        self.wfp = None if sbflm_only else WFP(decode_channels)
        if not sbflm_only:
            self.f3, self.f2, self.f1 = (FGSM(decode_channels, reverse_pairing, dropout) for _ in range(3))
        self.head = nn.Sequential(
            CBR(decode_channels, decode_channels, kernel_size=3),
            nn.Dropout2d(p=dropout, inplace=True),
            nn.Conv2d(decode_channels, num_classes, 1),
        )

    def forward(self, image, encoder_level1, encoder_level2, encoder_level3,
                encoder_level4, output_size):
        if self.wfp is not None:
            frequency_f1, frequency_f2, frequency_f3 = self.wfp(image)
        level1, level2 = self.p1(encoder_level1), self.p2(encoder_level2)
        level3, level4 = self.p3(encoder_level3), self.p4(encoder_level4)
        boundary_feature, level2, level3, level4 = self.sbflm(level1, level2, level3, level4)

        decoded_level4 = self.m4(level4)
        decoded_level3 = F.interpolate(decoded_level4, size=level3.shape[-2:],
                                       mode="bilinear", align_corners=False)
        decoded_level3 = self.m3(self.r3(torch.cat([decoded_level3, level3], dim=1)))
        if self.wfp is not None:
            decoded_level3 = self.f3(decoded_level3, *frequency_f3)
        decoded_level2 = F.interpolate(decoded_level3, size=level2.shape[-2:],
                                       mode="bilinear", align_corners=False)
        decoded_level2 = self.m2(self.r2(torch.cat([decoded_level2, level2], dim=1)))
        if self.wfp is not None:
            decoded_level2 = self.f2(decoded_level2, *frequency_f2)
        decoded_level1 = F.interpolate(decoded_level2, size=boundary_feature.shape[-2:],
                                       mode="bilinear", align_corners=False)
        decoded_level1 = self.m1(self.r1(torch.cat([decoded_level1, boundary_feature], dim=1)))
        if self.wfp is not None:
            decoded_level1 = self.f1(decoded_level1, *frequency_f1)
        return F.interpolate(self.head(decoded_level1), size=output_size,
                             mode="bilinear", align_corners=False)


class SBSFCNet(nn.Module):
    def __init__(self, decode_channels=96, num_heads=4, dropout=0.1,
                 backbone_name="regnety_016.tv2_in1k", pretrained=True, num_classes=6,
                 *, sbflm_only=False, sobel_mode="learnable", reverse_pairing=False, bflm_only=None):
        super().__init__()
        self.backbone = self._build_backbone(backbone_name, pretrained)
        self.decoder = Decoder(self.backbone.feature_info.channels(), decode_channels,
                               num_heads, dropout, num_classes, sbflm_only=sbflm_only,
                               bflm_only=bflm_only,
                               sobel_mode=sobel_mode, reverse_pairing=reverse_pairing)

    @staticmethod
    def _build_backbone(backbone_name, pretrained):
        model_kwargs = dict(features_only=True, output_stride=32,
                            out_indices=(1, 2, 3, 4), pretrained=pretrained)
        if pretrained:
            model_kwargs["pretrained_cfg_overlay"] = {"hf_hub_id": None}
        try:
            return timm.create_model(backbone_name, **model_kwargs)
        except RuntimeError:
            if backbone_name != "regnety_016.tv2_in1k":
                raise
            return timm.create_model("regnety_016", **model_kwargs)

    def forward(self, image):
        output_size = image.shape[-2:]
        level1, level2, level3, level4 = self.backbone(image)
        return self.decoder(image, level1, level2, level3, level4, output_size)


__all__ = [
    "SBSFCNet", "SBFLM", "SDBEB",
    "SD", "BE", "CLFB",
    "EGA", "CMLP", "MAMM", "WFP", "FGSM", "LocalGlobalFeatureExtractor", "FGIM",
]


if __name__ == "__main__":
    model = SBSFCNet(decode_channels=96, num_classes=6, pretrained=False)
    print(model(torch.rand(1, 3, 512, 512)).shape)
