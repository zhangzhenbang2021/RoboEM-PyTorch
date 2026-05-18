# RoboEM Method and Code Walkthrough

This document is a technical guide for understanding and modifying this
repository. It explains the RoboEM method, the current repository layout, the
original TensorFlow inference pipeline, and the new PyTorch inference backend
that was added in this code revision.

Public repository note:

- The GitHub repository is published as a PyTorch overlay. The original RoboEM
  supplementary source code, pretrained model files, tracing binaries, and WKW
  dataset are not redistributed. This walkthrough assumes the overlay has been
  merged into a local copy of the official RoboEM supplementary package.

Reference:

- Schmidt, M., Motta, A., Sievers, M. and Helmstaedter, M. RoboEM: automated 3D
  flight tracing for synaptic-resolution connectomics. Nature Methods 21,
  875-885 (2024).

License note:

- See `RoboEM_license.txt`. The code is licensed for academic and non-profit
  research use. Commercial, clinical, or redistribution use requires separate
  permission from MPG.

Data note:

- The repository does not include the full EM WKW example dataset. The expected
  minimal example data path is
  `minimal_example/EM_dataset/2012-09-28_ex145_07x2_ROI2016_corrected/color/1`.
  That dataset is approximately 220 GB.

## Current Repository Status

The original project is a research code release, not a small installable
library. It contains Python model and tracing code, MATLAB task and NML tools,
and analysis scripts used around the RoboEM paper.

This working tree now contains two inference backends:

| Backend | Status | Main entry point |
| --- | --- | --- |
| TensorFlow/Keras | Original inference backend, preserved | `python/RoboEM_Tracer/tracer2.py` |
| PyTorch | New inference backend for the minimal example non-FCN model | `python/RoboEM_Tracer/tracer2_torch.py` |

The PyTorch backend replaces only the CNN inference layer. The task manager,
tracing state machine, WKW projection, WKW cache, and MATLAB post-processing are
still the original RoboEM components.

## Top-Level Layout

```text
.
├── README.md
├── RoboEM_license.txt
├── minimal_example/
│   ├── run_roboem_torch.sh
│   ├── EM_dataset/
│   ├── RoboEM_models/
│   └── RoboEM_tracings/
├── note/
│   ├── README_method.md
│   └── torch_validation_*.npz
├── python/
│   ├── RoboEM_Tracer/
│   ├── tf_models/RoboEM_TF2Model/
│   ├── torch_models/RoboEM_TorchModel/
│   ├── helper_scripts/
│   ├── jupyter/
│   └── libs/roboem-aux/
├── matlab/
├── auxiliaryMethods/
└── pipeline/
```

Important Python modules:

| Path | Purpose |
| --- | --- |
| `python/RoboEM_Tracer/tracer2.py` | Original main tracing/training entry point. |
| `python/RoboEM_Tracer/tracer2_torch.py` | PyTorch entry point that reuses `tracer2.py` and swaps the model backend. |
| `python/RoboEM_Tracer/taskmanager2.py` | Ray actor that manages tracings, batches, predictions, cache state, and checkpoints. |
| `python/RoboEM_Tracer/tracing.py` | RoboEM tracing state machine. |
| `python/RoboEM_Tracer/helper_functions.py` | Bishop-frame math, integration, flight policy, MC-dropout statistics. |
| `python/RoboEM_Tracer/wkw_data_projection2.py` | Rotated WKW volume projection into network input tensors. |
| `python/RoboEM_Tracer/cachemanager2.py` | WKW cube cache using symlinks and RAM-backed copies. |
| `python/tf_models/RoboEM_TF2Model/` | Original TensorFlow 2.3/Keras model backend. |
| `python/torch_models/RoboEM_TorchModel/` | New PyTorch model backend, conversion tools, and validation scripts. |

Important MATLAB modules:

| Path | Purpose |
| --- | --- |
| `auxiliaryMethods/roboem/@taskdef/` | MATLAB taskdef class for tasks, results, statistics, and NML export. |
| `auxiliaryMethods/@skeleton/` | WebKnossos NML skeleton I/O. |
| `matlab/+scripts/` | Paper, experiment, and dataset scripts. |
| `pipeline/+connectEM/` | Connectome-oriented post-processing and analysis utilities. |

## What RoboEM Does

RoboEM formulates neurite reconstruction as automated 3D flight tracing. Instead
of first producing a full voxel segmentation and then proofreading it, RoboEM
iteratively predicts how a local coordinate frame should move through the EM
volume.

At each step:

1. The current state is a local 3D frame, called a `tripod` in the code.
2. A small EM volume is sampled around that frame.
3. A 3D CNN predicts curvature components for the next step.
4. The frame is integrated forward.
5. The tracing state machine decides whether to continue, validate, stop, or
   reset.

## Core Data Structure: Tripod

The central state object is a tripod:

```text
tripod.shape = (N, 4, 3)

tripod[:, 0, :] = r   # position in nm
tripod[:, 1, :] = t   # tangent / flight direction
tripod[:, 2, :] = n1  # Bishop normal 1
tripod[:, 3, :] = n2  # Bishop normal 2
```

Code locations:

- `helper_functions.py::taskdefs2tripod`
- `helper_functions.py::pos_and_dir2tripod`
- `helper_functions.py::generate_tripods_on_sphere`
- `tracing.py::Tracing.tracing_tripod`

RoboEM uses a Bishop frame instead of a Frenet frame because it is a
rotation-minimizing frame and remains stable when curvature is small.

## Bishop-Frame Dynamics

Let `r(s)` be the path position, `t(s)` the tangent, and `n1(s), n2(s)` the
Bishop normal vectors. The CNN predicts curvature components `k1, k2`:

```text
dr/ds  = t
dt/ds  = k1 n1 + k2 n2
dn1/ds = -k1 t
dn2/ds = -k2 t
```

The curvature magnitude is:

```text
kappa = sqrt(k1^2 + k2^2)
```

Code locations:

- `helper_functions.py::euler_integration_step`
- `helper_functions.py::exact_parabola_integration_step`
- `helper_functions.py::gram_schmidt_orth`

The implementation re-orthogonalizes the frame after integration to prevent
numeric drift.

## Network Input Projection

The CNN sees an EM subvolume aligned with the current tripod, not an axis-aligned
global cube. The local axes are:

```text
X -> n1
Y -> n2
Z -> t
```

The global sampling coordinates are:

```text
p_global(X, Y, Z) = r + X n1 + Y n2 + Z t
```

Code locations:

- `wkw_data_projection2.py::get_config`
- `wkw_data_projection2.py::_get_single_minimal`
- `wkw_data_projection2.py::get_mult_minimal`

The minimal example model input shape is:

```text
(batch, 96, 96, 16, 1)
```

The channel order is TensorFlow-style NDHWC:

```text
(batch, x, y, z, channel)
```

The PyTorch backend keeps this public interface and converts internally to
NCDHW:

```text
(batch, channel, z, x, y)
```

## Model I/O Semantics

Input normalization:

```text
x_norm = (x - raw_mean) / raw_std
```

For the minimal example:

```text
raw_mean = 122.16
raw_std  = 18.58
```

Network output:

```text
y = [k1, k2, d2m]
```

The first two values are Bishop curvature components. The third value is a
distance-to-membrane related prediction used by the original tracing logic.

Inference output scaling:

```text
[k1, k2, d2m] = raw_network_output / [112, 112, 1]
```

Code locations:

- TensorFlow: `tf_models/RoboEM_TF2Model/custom_layers.py::NormCast`
- TensorFlow: `tf_models/RoboEM_TF2Model/custom_layers.py::Rescale`
- PyTorch: `torch_models/RoboEM_TorchModel/model.py::RoboEMTorch`

## Flight Policy During Training

Training uses a policy target that teaches the model to recover from perturbed
states near the ground-truth centerline. Let:

```text
GT  = ground-truth tripod
NET = perturbed network tripod
Gamma = r_gt - r_net
s = convergence distance
```

Using a second-order approximation:

```text
r_gt(s)  ~= r_gt  + s t_gt  + (s^2 / 2) k_gt
r_net(s) ~= r_net + s t_net + (s^2 / 2) k_net
```

Solving for `k_net` gives the target curvature vector. The code then projects it
onto the current normal plane:

```text
k1_net = k_net . n1_net
k2_net = k_net . n2_net
```

Code locations:

- `helper_functions.py::flight_policy`
- `taskmanager2.py::training_augmentation`

The current PyTorch work does not rewrite training. Training still belongs to
the original TensorFlow/Keras path.

## Integration and Step Size

During inference, predicted curvature is integrated into the next tripod. The
minimal example uses parabola integration:

```bash
--integration_method="parabola"
--stepsize_factor=5
```

The adaptive step size is:

```text
kappa = sqrt(k1^2 + k2^2)
v = stepsize_factor * base_step / (1 + 500 * kappa)
v = max(vmin * base_step, v)
```

Default values:

```text
base_step = 11.24 nm
vmin = 0.1
```

Code locations:

- `helper_functions.py::integration_step`
- `helper_functions.py::euler_integration_step`
- `helper_functions.py::exact_parabola_integration_step`

## Tracing Runtime Pipeline

Original TensorFlow entry point:

```bash
./minimal_example/run_roboem.sh
```

PyTorch entry point:

```bash
./minimal_example/run_roboem_torch.sh
```

High-level execution:

1. Parse command-line flags.
2. Read the legacy `params_1` model configuration.
3. Resolve checkpoint path and model initialization kwargs.
4. Start Ray.
5. Create a model actor:
   - TensorFlow: `ray_model.RoboEMWrapper`
   - PyTorch: `torch_ray_model.RoboEMTorchWrapper`
6. Load tracing YAML config.
7. Create `TaskManager`.
8. Load taskdef `.mat` file.
9. Initialize tracing objects.
10. Configure WKW projection and cache.
11. Enter async prediction loop:
    - select next tripods
    - project local EM volumes from WKW
    - run CNN prediction
    - push predictions into tracing state
    - checkpoint periodically
12. Save final `.mat` tracing result.
13. Export NML from MATLAB with `minimal_example/writeToNML.m`.

Code locations:

- `tracer2.py::setup_and_run_tracer`
- `tracer2.py::trace`
- `taskmanager2.py::get_next_batch`
- `taskmanager2.py::store_push_get`

## TaskManager

`TaskManager` coordinates all trace jobs. It owns:

- current tripod state
- pending predictions
- tracing state arrays
- WKW cache state
- dynamic stopping information
- checkpoint files

Important methods:

| Method | Purpose |
| --- | --- |
| `init_cache()` | Estimate WKW cube usage and prefill cache. |
| `get_next_batch()` | Select tripods ready for projection and prediction. |
| `store_push_get()` | Push predictions into tracing state and return new work. |
| `checkpoint()` | Save intermediate tracing state. |
| `terminate()` | Save final results and metadata. |
| `get_stats()` | Return runtime, cache, reset, and tracing statistics. |

## WKW Projection and Cache

RoboEM reads rotated local volumes from WKW datasets. Direct random WKW reads are
slow, so the original code uses:

1. Ray-parallel WKW projection.
2. A RAM-backed WKW cube cache under `/dev/shm`.

Projection pipeline:

```text
tripod -> local sampling grid -> global WKW coordinates -> bbox read
       -> trilinear interpolation -> network input
```

Cache strategy:

1. Create a WKW-like directory under `/dev/shm/roboem_<uuid>/`.
2. Symlink WKW files by default.
3. Replace high-priority symlinks with RAM-copied cube files.
4. Swap cubes back to symlinks when no longer needed.

Code locations:

- `wkw_data_projection2.py`
- `cachemanager2.py::WKWCache`
- `libs/roboem-aux/tinterp/`

This cache assumes Linux-like symlink and `/dev/shm` behavior.

## PyTorch Backend

The PyTorch backend is located in:

```text
python/torch_models/RoboEM_TorchModel/
```

Files:

| File | Purpose |
| --- | --- |
| `model.py` | PyTorch implementation of the RoboEM 3D CNN inference model. |
| `torch_ray_model.py` | Plain wrapper and Ray actor wrapper. |
| `torch_opred.py` | Legacy parameter bridge and checkpoint resolver. |
| `convert_tf_checkpoint.py` | Convert TF checkpoint variables to `.npz` and `.torch.pt`. |
| `smoke_test.py` | Quick CPU/CUDA/Ray inference test without WKW data. |
| `validate_against_tf.py` | Numeric validation against the original TensorFlow model. |
| `requirements_torch.txt` | PyTorch runtime dependency list. |

The PyTorch model preserves:

- NDHWC public input layout
- TensorFlow/Keras `SAME` and `VALID` padding semantics
- TensorFlow checkpoint weight layout conversion
- input normalization
- output scaling
- MC dropout output shape behavior

Weight conversion:

```text
Conv3D TF:     [x, y, z, in, out]
Conv3D Torch:  [out, in, z, x, y]

Dense TF:      [in, out]
Dense Torch:   [out, in]
```

The currently validated checkpoint is:

```text
minimal_example/RoboEM_models/SBEM/rawonly_adaptive_elu_rerun_pol_corr_v3/
  train/checkpoints/model.ckpt-700002
```

Converted files:

```text
model.ckpt-700002.tfvars.npz
model.ckpt-700002.torch.pt
```

## GPU Precision Policy

On Ampere GPUs such as A100, PyTorch may use TF32 by default for matmul and
cuDNN operations. That is faster, but it changed RoboEM output enough to fail
strict TensorFlow float32 equivalence.

The PyTorch backend therefore disables TF32 by default:

```python
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

Code location:

- `torch_ray_model.py::configure_cuda_precision`

This makes CPU and CUDA inference match the TensorFlow float32 reference within
`rtol=1e-5, atol=1e-5` on the validation samples used in this repository.

## Validation Summary

Environment:

```text
Python 3.8.5
torch 2.4.1+cu121
ray 1.1.0
numpy 1.18.5
scipy 1.4.1
wkw 1.1.11
GPU: NVIDIA A100 80GB PCIe
```

TensorFlow reference generation:

```bash
conda run -n roboEM_tf python \
  python/torch_models/RoboEM_TorchModel/validate_against_tf.py \
  --backend tf \
  --reference note/torch_validation_tf_reference.npz
```

PyTorch CPU validation:

```bash
conda run -n roboEM_torch python \
  python/torch_models/RoboEM_TorchModel/validate_against_tf.py \
  --backend torch \
  --device cpu \
  --reference note/torch_validation_tf_reference.npz \
  --output note/torch_validation_torch_cpu.npz \
  --rtol 1e-5 --atol 1e-5
```

PyTorch CUDA validation:

```bash
conda run -n roboEM_torch python \
  python/torch_models/RoboEM_TorchModel/validate_against_tf.py \
  --backend torch \
  --device cuda \
  --reference note/torch_validation_tf_reference.npz \
  --output note/torch_validation_torch_cuda.npz \
  --rtol 1e-5 --atol 1e-5
```

Results:

| Path | Device | Input batch | Max abs diff vs TF | Mean abs diff vs TF | Result |
| --- | --- | ---: | ---: | ---: | --- |
| PyTorch wrapper | CPU | 3 | `2.1457672e-06` | `3.8722322e-07` | `allclose=True` |
| PyTorch wrapper | CUDA A100 | 3 | `7.7486038e-07` | `1.2981602e-07` | `allclose=True` |

The validation batch contains:

- all-zero input
- fixed random uint8 input
- ramp uint8 input

Additional checks:

```bash
conda run -n roboEM_torch python -m py_compile \
  python/torch_models/RoboEM_TorchModel/model.py \
  python/torch_models/RoboEM_TorchModel/torch_ray_model.py \
  python/torch_models/RoboEM_TorchModel/torch_opred.py \
  python/torch_models/RoboEM_TorchModel/smoke_test.py \
  python/torch_models/RoboEM_TorchModel/validate_against_tf.py \
  python/RoboEM_Tracer/tracer2_torch.py

conda run -n roboEM_torch python -m pip check

conda run -n roboEM_torch python \
  python/torch_models/RoboEM_TorchModel/smoke_test.py --device cuda

conda run -n roboEM_torch python \
  python/torch_models/RoboEM_TorchModel/smoke_test.py --device cuda --ray
```

`minimal_example/run_roboem_torch.sh` has been checked up to WKW data access:

- PyTorch CUDA is detected.
- Ray starts a GPU actor.
- The actor uses `cuda:0`, mapped from Ray's `CUDA_VISIBLE_DEVICES`.
- TF32 is disabled inside the actor.
- Execution then stops because the 220 GB WKW example dataset is not present.
- The shell script now returns a non-zero exit code for this expected failure.

## Known Limitations

- The PyTorch backend currently covers inference for the minimal example
  non-FCN checkpoint.
- TensorFlow training has not been rewritten in PyTorch.
- FCN checkpoint loading from TensorFlow `.npz` has not been implemented.
- The full minimal example requires the external WKW EM dataset.
- Ray 1.1 may print a dashboard/metrics hostname-resolution warning on this
  machine. The warning does not prevent the GPU actor from running inference.
- The original TensorFlow environment uses TensorFlow 2.3.0 and may not have a
  matching CUDA runtime on modern systems. The TF reference validation was run on
  CPU.

## Practical Runbook

Activate the PyTorch environment:

```bash
conda activate roboEM_torch
```

Run a quick CUDA model test:

```bash
python python/torch_models/RoboEM_TorchModel/smoke_test.py --device cuda
```

Run the Ray CUDA actor path:

```bash
python python/torch_models/RoboEM_TorchModel/smoke_test.py --device cuda --ray
```

Run the tracing entry point:

```bash
./minimal_example/run_roboem_torch.sh
```

This last command requires:

```text
minimal_example/EM_dataset/2012-09-28_ex145_07x2_ROI2016_corrected/color/1
```

Without that dataset, the model initialization succeeds but WKW data loading
fails, as expected.
