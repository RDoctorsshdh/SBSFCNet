"""Standalone SBSFCNet configuration for Vaihingen."""
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from geoseg.datasets.vaihingen_dataset import CLASSES, VaihingenDataset, train_aug, val_aug
from geoseg.losses import DiceLoss, JointLoss, SoftCrossEntropyLoss
from geoseg.models.SBSFCNet import SBSFCNet

_project_root = Path(__file__).resolve().parents[2]

max_epoch = 105
ignore_index = len(CLASSES)
train_batch_size = val_batch_size = 8
lr = backbone_lr = 5e-4
weight_decay = backbone_weight_decay = 2e-4
num_classes = len(CLASSES)
classes = CLASSES

weights_name = "SBSFCNet-regnety_016-e105"
weights_path = str(_project_root / "model_weights" / "vaihingen" / weights_name)
test_weights_name = weights_name
log_name = str(_project_root / "lightning_logs" / "vaihingen" / weights_name)

monitor = "val_F1"
monitor_mode = "max"
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None
gpus = "auto"
resume_ckpt_path = None

encoder_name = backbone_name = "regnety_016"
net = SBSFCNet(num_classes=num_classes, pretrained=True,
              decode_channels=96, num_heads=8, dropout=0.1)
loss = JointLoss(
    SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
    DiceLoss(smooth=0.05, ignore_index=ignore_index),
    1.0,
    1.0,
)
use_aux_loss = False

_data_root = Path(os.environ.get("GEOSEG_DATA_ROOT", str(_project_root.parent / "data"))).resolve()
train_dataset = VaihingenDataset(
    data_root=str(_data_root / "vaihingen" / "train"), mode="train",
    mosaic_ratio=0.25, transform=train_aug,
)
val_dataset = VaihingenDataset(
    data_root=str(_data_root / "vaihingen" / "test"), mode="val",
    mosaic_ratio=0.0, transform=val_aug,
)
test_dataset = VaihingenDataset(
    data_root=str(_data_root / "vaihingen" / "test"), mode="test",
    mosaic_ratio=0.0, transform=val_aug,
)
train_loader = DataLoader(
    train_dataset, batch_size=train_batch_size, num_workers=4,
    pin_memory=True, shuffle=True, drop_last=True,
)
val_loader = DataLoader(
    val_dataset, batch_size=val_batch_size, num_workers=4,
    pin_memory=True, shuffle=False, drop_last=False,
)

optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epoch)

output_mask_dir = None
output_mask_rgb_dir = None
test_time_aug = None
test_batch_size = 2
seed = 42
training_policy = "unified_cosine_lr5e4_wd2e4"
