"""Standalone SBSFCNet configuration for Potsdam."""
import torch
from torch.utils.data import DataLoader

from geoseg.datasets.potsdam_dataset import CLASSES, PotsdamDataset, train_aug, val_aug
from geoseg.losses import DiceLoss, JointLoss, SoftCrossEntropyLoss
from geoseg.models.SBSFCNet import SBSFCNet

# training hparam
max_epoch = 105
ignore_index = len(CLASSES)
train_batch_size = 8
val_batch_size = 8
lr = 5e-4
weight_decay = 2e-4
num_classes = len(CLASSES)
classes = CLASSES

weights_name = "SBSFCNet-regnety_016-e{}".format(max_epoch)
weights_path = "model_weights/potsdam/{}".format(weights_name)
test_weights_name = weights_name
log_name = "potsdam/{}".format(weights_name)

monitor = "val_F1"
monitor_mode = "max"
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None
gpus = "auto"
resume_ckpt_path = None

# define the network
decode_channels = 96
num_heads = 8
dropout = 0.1
pretrained = True
net = SBSFCNet(
    decode_channels=decode_channels,
    num_heads=num_heads,
    dropout=dropout,
    pretrained=pretrained,
    num_classes=num_classes,
)

# define the loss
loss = JointLoss(
    SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
    DiceLoss(smooth=0.05, ignore_index=ignore_index),
    1.0,
    1.0,
)
use_aux_loss = False

# define the dataloader
train_dataset = PotsdamDataset(data_root="data/potsdam/train", mode="train",
                               mosaic_ratio=0.25, transform=train_aug)
val_dataset = PotsdamDataset(transform=val_aug)
test_dataset = PotsdamDataset(data_root="data/potsdam/test", transform=val_aug)

train_loader = DataLoader(dataset=train_dataset, batch_size=train_batch_size, num_workers=4,
                          pin_memory=True, shuffle=True, drop_last=True)
val_loader = DataLoader(dataset=val_dataset, batch_size=val_batch_size, num_workers=4,
                        pin_memory=True, shuffle=False, drop_last=False)

# define the optimizer
optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epoch)
