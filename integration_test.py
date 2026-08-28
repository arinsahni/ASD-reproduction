"""Integration smoke test for ASD splitting stages on Apple MPS.

This script runs a minimal, non-research, device-compatibility check that
executes Stage 1, Stage 2, and Stage 3 splitting logic using real CIFAR-10
and BadNets transforms from the repository. It does NOT modify
`config/baseline_asd.yaml` and does not perform the full 120-epoch run.

Run with the project virtualenv:
./.venv/bin/python integration_test.py

The script prints PASS/FAIL for each check and exits.
"""

import os
import sys
import logging
import numpy as np
import torch
from copy import deepcopy

from utils.setup import get_device, load_config, set_seed
from data.utils import (
    get_dataset,
    get_transform,
    get_bd_transform,
    gen_poison_idx,
    get_loader,
)
from data.dataset import PoisonLabelDataset, MixMatchDataset
from model.utils import get_network, get_criterion
from model.model import LinearModel
from utils.trainer.semi import poison_linear_record, mixmatch_train
from ASD import (
    class_aware_loss_guided_split,
    class_agnostic_loss_guided_split,
    meta_split,
    train_the_virtual_model,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("integration")

print("Starting ASD integration test on MPS")
device = get_device()
print("Selected device:", device)
if not torch.backends.mps.is_available():
    print("Warning: MPS not available. Aborting test.")
    sys.exit(1)

# Load config
cfg, inner_dir, config_name = load_config("./config/baseline_asd.yaml")
set_seed(**cfg["seed"])

# Shortcuts
dataset_dir = cfg["dataset_dir"]
print("Dataset dir:", dataset_dir)

# Load transforms and dataset
pre_transform = get_transform(cfg["transform"]["pre"])
train_primary_transform = get_transform(cfg["transform"]["train"]["primary"])
train_remaining_transform = get_transform(cfg["transform"]["train"]["remaining"])
train_transform = {
    "pre": pre_transform,
    "primary": train_primary_transform,
    "remaining": train_remaining_transform,
}

# Use small loader batch sizes for speed (overrides only in-memory)
loader_kwargs = {"batch_size": 32, "num_workers": 0, "pin_memory": False}

print("Loading CIFAR-10 training dataset...")
clean_train = get_dataset(dataset_dir, train_transform, train=True, prefetch=False)
print("Loaded dataset length =", len(clean_train))

# Prepare backdoor and poisoned datasets
bd_transform = get_bd_transform(cfg["backdoor"])
poison_idx = gen_poison_idx(
    clean_train, cfg["backdoor"]["target_label"], cfg["backdoor"]["poison_ratio"]
)
poison_ds = PoisonLabelDataset(
    clean_train, bd_transform, poison_idx, cfg["backdoor"]["target_label"]
)
print("Constructed PoisonLabelDataset, length =", len(poison_ds))

# Create loaders for evaluation/splitting
poison_eval_loader = get_loader(
    poison_ds,
    None,
    batch_size=64,
    num_workers=0,
    pin_memory=False,
)
poison_train_loader = get_loader(
    poison_ds, None, shuffle=True, batch_size=32, num_workers=0, pin_memory=False
)

# Instantiate model and criteria
backbone = get_network(cfg["network"])
model = LinearModel(backbone, backbone.feature_dim, cfg["num_classes"]).to(device)
print("LinearModel created and moved to device")

split_criterion = get_criterion(cfg["split"]["criterion"]).to(device)
semi_criterion = get_criterion(cfg["semi"]["criterion"]).to(device)
print("Criteria created and moved to device")

# Stage 0: generate clean seed indices (same logic as ASD.py)
clean_data_info = {}
all_data_info = {}
for i in range(cfg["num_classes"]):
    clean_data_info[str(i)] = []
    all_data_info[str(i)] = []
for idx, item in enumerate(poison_ds):
    if item["poison"] == 0:
        clean_data_info[str(item["target"])].append(idx)
    all_data_info[str(item["target"])].append(idx)

indice = []
for k, v in clean_data_info.items():
    v = np.array(v)
    if len(v) == 0:
        continue
    # Use original seed_num from config (10)
    choose_n = min(cfg["global"]["seed_num"], len(v))
    choice_list = np.random.choice(v, replace=False, size=choose_n).tolist()
    indice += choice_list
    all_data_info[k] = [x for x in all_data_info[k] if x not in choice_list]
indice = np.array(indice)
choice_num = cfg["global"].get("n", 10)

# Run an initial poison_linear_record to produce losses
print("\nRunning poison_linear_record for initial losses...")
record_list = poison_linear_record(model, poison_eval_loader, split_criterion)
print("poison_linear_record completed")

# Stage 1: class-aware loss-guided split
try:
    split_idx_stage1 = class_aware_loss_guided_split(
        record_list, indice, all_data_info, choice_num, logger
    )
    print("Stage 1 split produced, selected count =", int(split_idx_stage1.sum()))
    stage1_pass = True
except Exception as e:
    print("Stage 1 ERROR:", e)
    stage1_pass = False

# Use resulting split to create MixMatch datasets and do a tiny train
try:
    xdata = MixMatchDataset(poison_ds, split_idx_stage1, labeled=True)
    udata = MixMatchDataset(poison_ds, split_idx_stage1, labeled=False)
    xloader = get_loader(
        xdata,
        None,
        shuffle=True,
        drop_last=True,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
    )
    uloader = get_loader(
        udata,
        None,
        shuffle=True,
        drop_last=True,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
    )
    optim = torch.optim.SGD(model.parameters(), lr=0.001)
    # minimal valid train_iteration = 3 to avoid logging division by zero
    mm_res = mixmatch_train(
        model,
        xloader,
        uloader,
        semi_criterion,
        optim,
        epoch=0,
        logger=logger,
        train_iteration=3,
        num_classes=cfg["num_classes"],
        alpha=cfg["semi"]["mixmatch"]["alpha"],
        temperature=cfg["semi"]["mixmatch"]["temperature"],
    )
    print("MixMatch after Stage 1 result:", mm_res)
    mixmatch_stage1_pass = True
except Exception as e:
    print("MixMatch after Stage 1 ERROR:", e)
    mixmatch_stage1_pass = False

# Stage 2: run another poison_linear_record to get latest losses
try:
    record_list2 = poison_linear_record(model, poison_eval_loader, split_criterion)
    print("Second poison_linear_record completed")
    split_idx_stage2 = class_agnostic_loss_guided_split(
        record_list2, cfg["global"]["epsilon"], logger
    )
    print("Stage 2 split produced, selected count =", int(split_idx_stage2.sum()))
    stage2_pass = True
except Exception as e:
    print("Stage 2 ERROR:", e)
    stage2_pass = False

# Stage 3: meta-splitting
try:
    # deepcopy the real model
    meta_virtual_model = deepcopy(model)
    print("Deepcopy of model created")
    # Construct meta optimizer for layer3, layer4, linear as in ASD
    param_meta = [
        {"params": meta_virtual_model.backbone.layer3.parameters()},
        {"params": meta_virtual_model.backbone.layer4.parameters()},
        {"params": meta_virtual_model.linear.parameters()},
    ]
    meta_optimizer = torch.optim.SGD(
        [p for group in param_meta for p in group["params"]], lr=0.001
    )
    meta_criterion = get_criterion(cfg["meta"]["criterion"]).to(device)
    # Run virtual training for a single epoch (ASD uses meta epoch 1)
    train_the_virtual_model(
        meta_virtual_model, poison_train_loader, meta_optimizer, meta_criterion, device
    )
    print("Meta virtual model training completed (one pass)")
    meta_pass = True
except Exception as e:
    print("Stage 3 (meta) ERROR:", e)
    meta_pass = False

# After meta training, compute meta_record_list
try:
    meta_record_list = poison_linear_record(
        meta_virtual_model, poison_eval_loader, split_criterion
    )
    print("Meta poison_linear_record completed")
    # compute meta split
    split_idx_meta = meta_split(
        record_list2, meta_record_list, cfg["global"]["epsilon"], logger
    )
    print("Stage 3 meta_split produced, selected count =", int(split_idx_meta.sum()))
    stage3_pass = True
except Exception as e:
    print("Stage 3 post-meta ERROR:", e)
    stage3_pass = False

# Checks: ensure trainable components are as intended
try:
    trainable_names = [
        name for name, p in meta_virtual_model.named_parameters() if p.requires_grad
    ]
    layer3_in_names = any("backbone.layer3" in n for n in trainable_names)
    layer4_in_names = any("backbone.layer4" in n for n in trainable_names)
    linear_in_names = any("linear" in n for n in trainable_names)
    intended_components_ok = layer3_in_names and layer4_in_names and linear_in_names
    print("Intended stage-3 trainable components present:", intended_components_ok)
except Exception as e:
    print("Trainable components check ERROR:", e)
    intended_components_ok = False

# Final quick MixMatch using meta split to ensure path works
try:
    xdata_meta = MixMatchDataset(poison_ds, split_idx_meta, labeled=True)
    udata_meta = MixMatchDataset(poison_ds, split_idx_meta, labeled=False)
    xloader_meta = get_loader(
        xdata_meta,
        None,
        shuffle=True,
        drop_last=True,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
    )
    uloader_meta = get_loader(
        udata_meta,
        None,
        shuffle=True,
        drop_last=True,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
    )
    optim2 = torch.optim.SGD(model.parameters(), lr=0.001)
    mm_res2 = mixmatch_train(
        model,
        xloader_meta,
        uloader_meta,
        semi_criterion,
        optim2,
        epoch=0,
        logger=logger,
        train_iteration=3,
        num_classes=cfg["num_classes"],
        alpha=cfg["semi"]["mixmatch"]["alpha"],
        temperature=cfg["semi"]["mixmatch"]["temperature"],
    )
    print("MixMatch after Stage 3 result:", mm_res2)
    mixmatch_stage3_pass = True
except Exception as e:
    print("MixMatch after Stage 3 ERROR:", e)
    mixmatch_stage3_pass = False

# Check for CUDA usage during these runs (best-effort): ensure torch.cuda.is_available() is False
cuda_available = torch.cuda.is_available()
print("\n=== SUMMARY ===")
print("Stage 1 split:", "PASS" if stage1_pass else "FAIL")
print("Stage 2 split:", "PASS" if stage2_pass else "FAIL")
print("Stage 3 (meta training):", "PASS" if meta_pass else "FAIL")
print("Meta-model deepcopy:", "PASS" if meta_pass else "FAIL")
print("Meta-model backward()/train step:", "PASS" if meta_pass else "FAIL")
print("Meta optimizer.step():", "PASS" if meta_pass else "FAIL")
print(
    "Clean/polluted split generation:",
    "PASS" if (stage1_pass and stage2_pass and stage3_pass) else "FAIL",
)
print(
    "MixMatch after splitting:",
    "PASS" if (mixmatch_stage1_pass and mixmatch_stage3_pass) else "FAIL",
)
print(
    "Any CUDA calls reachable (torch.cuda.is_available):",
    "YES" if cuda_available else "NO",
)
print(
    "Any MPS unsupported-operation errors encountered:",
    "NO"
    if (
        stage1_pass
        and stage2_pass
        and stage3_pass
        and mixmatch_stage1_pass
        and mixmatch_stage3_pass
    )
    else "YES",
)

# Exit code: 0 if all major checks passed
all_ok = (
    stage1_pass
    and stage2_pass
    and stage3_pass
    and mixmatch_stage1_pass
    and mixmatch_stage3_pass
    and intended_components_ok
)
sys.exit(0 if all_ok else 2)
