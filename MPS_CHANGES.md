MPS compatibility changes (automatically generated)

Modified files:
- utils/setup.py
  - Added `get_device()` helper to select cuda > mps > cpu.
  - Guarded `torch.backends.cudnn` assignments to avoid errors on non-CUDA platforms.
  - Reason: hardware/PyTorch compatibility (MPS/CPU).
  - No ASD algorithmic changes.

- ASD.py
  - Replaced CUDA-specific environment and device code with device-agnostic selection via `get_device()`.
  - Removed unconditional `CUDA_VISIBLE_DEVICES` and `torch.cuda.set_device` usage for single-device training.
  - Model and criteria now moved with `.to(device)` instead of `.cuda(gpu)`.
  - Distributed initialization (`dist.init_process_group`) preserved but only invoked when CUDA multi-GPU is available.
  - `load_state()` calls updated to pass `device` instead of `gpu`.
  - `train_the_virtual_model()` updated to accept `device` and move tensors with `.to(device)`.
  - Reason: hardware compatibility (MPS/CPU). No ASD algorithmic changes.

- model/utils.py
  - `load_state()` now loads checkpoints with `map_location='cpu'` to avoid CUDA-only map_location strings; optimizer state loading guarded.
  - Accepts `device` parameter for compatibility (function signature changed accordingly where used).
  - Reason: checkpoint loading compatibility (PyTorch).
  - Confirmed: no algorithmic changes.

- test.py
  - Use `get_device()` and `.to(device)` for model and criterion instead of `.cuda()`.
  - `load_state()` called with `device`.
  - Reason: hardware compatibility (MPS/CPU). No ASD algorithmic changes.

- data/prefetch.py
  - Prefetcher now uses CUDA streams only when CUDA is available.
  - On non-CUDA devices (MPS/CPU) performs normalization on the target device without CUDA streams and without using `.cuda()`.
  - Reason: prefetcher used CUDA streams which are not available on MPS.
  - This change is necessary to run data loading on MPS; it does not alter the dataset semantics.

- utils/trainer/semi.py
  - Replaced `.cuda(gpu, non_blocking=True)` calls with `.to(device)` using the model's device.
  - Ensures MixMatch training, linear_test(), and poison_linear_record() use the model's device for tensors.
  - Reason: hardware compatibility (MPS/CPU). No algorithmic changes.

- utils/trainer/log.py
  - Replaced deprecated `DataFrame.append()` with `pd.concat()` when appending a new result row in `result2csv()`.
  - Reason: pandas 2.0 removed `DataFrame.append()`; change preserves CSV structure and exact behavior while ensuring compatibility with pandas>=2.0.

Notes and rationale:
- All changes are minimal and target device movement and CUDA-only APIs. The ASD algorithm (splitting logic, meta-learning stages, loss functions, poison rates, network architecture, optimizers, and hyperparameters) remain untouched.
- Checkpoint loading now maps to CPU first to avoid errors when loading CUDA-saved checkpoints on MPS/CPU. This may skip optimizer state if it contains CUDA tensors; a warning is logged in that case.
- Prefetching using CUDA streams was disabled for non-CUDA devices; `config/baseline_asd.yaml` sets `prefetch: False` and `pin_memory: False` for loaders to match MPS.

Files created:
- smoke_test.py: A lightweight smoke test script to run locally to verify device selection, dataset presence, model forward pass, poisoned dataset construction, and criterion computation.

No intended ASD algorithmic behavior was changed.
