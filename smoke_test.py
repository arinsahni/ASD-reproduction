"""Lightweight smoke test for MPS compatibility.

Run in your activated Python 3.11 .venv from the project root:

python3 smoke_test.py

This script verifies:
- device selection (cuda > mps > cpu)
- CIFAR-10 dataset path and trigger file existence
- ResNet-18 instantiation and forward pass on the selected device
- Poisoned dataset construction and a single iteration through a DataLoader
- Criterion (SCE) instantiation and a small loss computation
- MixMatch components basic execution path (without full training)
"""

import os
import sys
import torch
from utils.setup import get_device
from model.utils import get_network, get_criterion
from model.model import LinearModel
from data.utils import get_dataset, get_bd_transform, gen_poison_idx, get_loader
from data.dataset import PoisonLabelDataset, MixMatchDataset

print("Python:", sys.version.splitlines()[0])
print("torch:", getattr(torch, "__version__", "torch not installed"))

device = get_device()
print("Selected device:", device)

# Check dataset
dataset_dir = "./datasets/cifar-10-batches-py"
if not os.path.exists(dataset_dir):
    raise SystemExit(f"Dataset directory not found: {dataset_dir}")
print("Found CIFAR-10 directory")

# Check trigger
trigger = "./data/trigger/cifar_1.png"
if not os.path.exists(trigger):
    raise SystemExit(f"Trigger file not found: {trigger}")
print("Found trigger image")

# Instantiate backbone + linear classifier as used in ASD (`LinearModel`)
backbone = get_network({"resnet18_cifar": {"num_classes": 10}})
linear_model = (
    LinearModel(backbone, backbone.feature_dim, cfg["num_classes"])
    if "cfg" in globals()
    else None
)
if linear_model is None:
    # cfg not yet loaded; instantiate with num_classes=10 then move later
    linear_model = LinearModel(backbone, backbone.feature_dim, 10)
linear_model = linear_model.to(device)
print("Instantiated LinearModel (backbone + linear) and moved to device")

# Forward pass through the full LinearModel to get logits
x = torch.randn(2, 3, 32, 32).to(device)
out = linear_model(x)
print("Forward pass OK, output shape (logits):", out.shape)

# Load dataset and loader (no prefetch)
transform = {"pre": None, "primary": {"random_crop": None}, "remaining": None}
# Use library helpers to load transforms from config paths is complex; instead instantiate using repository helpers
from utils.setup import load_config

cfg, _, _ = load_config("./config/baseline_asd.yaml")
pre_transform = None
train_primary_transform = None
train_remaining_transform = None
# Use get_transform to build real transforms
from data.utils import get_transform

pre_transform = get_transform(cfg["transform"]["pre"])
train_primary_transform = get_transform(cfg["transform"]["train"]["primary"])
train_remaining_transform = get_transform(cfg["transform"]["train"]["remaining"])
train_transform = {
    "pre": pre_transform,
    "primary": train_primary_transform,
    "remaining": train_remaining_transform,
}

clean_train = get_dataset(
    cfg["dataset_dir"], train_transform, train=True, prefetch=False
)
print("Loaded CIFAR-10 training dataset, length =", len(clean_train))

# Backdoor transform and poisoned dataset
bd_transform = get_bd_transform(cfg["backdoor"])
poison_idx = gen_poison_idx(
    clean_train, cfg["backdoor"]["target_label"], cfg["backdoor"]["poison_ratio"]
)
poison_ds = PoisonLabelDataset(
    clean_train, bd_transform, poison_idx, cfg["backdoor"]["target_label"]
)
loader = get_loader(poison_ds, cfg["loader"], shuffle=True)
print("Constructed PoisonLabelDataset and DataLoader")

# Iterate one batch
batch = next(iter(loader))
print("One batch keys:", list(batch.keys()))

# Criterion test
crit = get_criterion(cfg["criterion"]).to(device)
imgs = batch["img"].to(device)
tgts = batch["target"].to(device)
with torch.no_grad():
    logits = linear_model(imgs)
crit.reduction = "mean"
loss = crit(logits, tgts)
print("Criterion compute OK, loss:", float(loss))

# Minimal MixMatch training iteration: create tiny labeled/unlabeled MixMatch datasets and loaders
from torch.utils.data import DataLoader
from utils.trainer.semi import mixmatch_train
import numpy as np
import logging

logger = logging.getLogger("smoke")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

# Build semi_idx: a small fraction labeled to keep loaders non-empty
semi_idx = np.zeros(len(poison_ds), dtype=int)
semi_idx[: max(1, len(poison_ds) // 20)] = 1

xdata = MixMatchDataset(poison_ds, semi_idx, labeled=True)
udata = MixMatchDataset(poison_ds, semi_idx, labeled=False)

small_loader_cfg = {"batch_size": 8, "num_workers": 0, "pin_memory": False}
xloader = DataLoader(xdata, **small_loader_cfg)
uloader = DataLoader(udata, **small_loader_cfg)

optim = torch.optim.SGD(linear_model.parameters(), lr=0.001)

print(
    "Running MixMatch training with temporary train_iteration=3 (smallest valid value)"
)
mm_res = mixmatch_train(
    linear_model,
    xloader,
    uloader,
    get_criterion(cfg["semi"]["criterion"]).to(device),
    optim,
    epoch=0,
    logger=logger,
    train_iteration=3,
    num_classes=cfg["num_classes"],
    alpha=cfg["semi"]["mixmatch"].get("alpha", 0.75),
    temperature=cfg["semi"]["mixmatch"].get("temperature", 0.5),
)
print("MixMatch iteration result:", mm_res)

print("\nSMOKE TEST PASSED: basic device paths functional.\n")
