# RoboEM PyTorch Inference Backend

This README describes the PyTorch inference backend added to the RoboEM
supplementary code. In the public GitHub repository, this backend is distributed
as an overlay: users must first obtain the official RoboEM supplementary package
and pretrained model from the official source, then merge these PyTorch files
into that tree.

The original RoboEM repository is a research code release for:

Schmidt, M., Motta, A., Sievers, M. and Helmstaedter, M. RoboEM: automated 3D
flight tracing for synaptic-resolution connectomics. Nature Methods 21,
875-885 (2024).

## What Changed

The original inference model was implemented in TensorFlow/Keras. This code
revision adds a PyTorch inference backend while preserving the original tracing
pipeline.

The PyTorch backend replaces:

- CNN model definition
- TensorFlow checkpoint loading for inference
- Ray model actor wrapper

The PyTorch backend reuses:

- legacy `params_1` model configuration
- WKW data projection
- WKW cache
- Ray task scheduling
- tracing state machine
- taskdef `.mat` format
- MATLAB NML export workflow

## Status

Supported now:

- Inference for the minimal example non-FCN checkpoint.
- CPU inference.
- CUDA inference with PyTorch GPU wheels.
- Ray GPU actor inference.
- TensorFlow-to-PyTorch checkpoint conversion.
- Numeric validation against the original TensorFlow model.

Not rewritten yet:

- TensorFlow training.
- FCN checkpoint conversion/loading.
- MATLAB post-processing.
- WKW data projection and cache internals.

The full minimal example still requires the external 220 GB WKW EM dataset.

## Repository Files

PyTorch backend:

```text
python/torch_models/RoboEM_TorchModel/
├── model.py
├── torch_ray_model.py
├── torch_opred.py
├── convert_tf_checkpoint.py
├── smoke_test.py
├── validate_against_tf.py
├── requirements_torch.txt
└── setup.py
```

Entry points:

```text
minimal_example/run_roboem_torch.sh
python/RoboEM_Tracer/tracer2_torch.py
```

Converted checkpoint files, generated locally after downloading the official
pretrained model:

```text
minimal_example/RoboEM_models/SBEM/rawonly_adaptive_elu_rerun_pol_corr_v3/
  train/checkpoints/model.ckpt-700002.tfvars.npz
minimal_example/RoboEM_models/SBEM/rawonly_adaptive_elu_rerun_pol_corr_v3/
  train/checkpoints/model.ckpt-700002.torch.pt
```

Validation artifacts, generated locally and not committed to the public
repository:

```text
note/torch_validation_tf_reference.npz
note/torch_validation_torch_cpu.npz
note/torch_validation_torch_cuda.npz
```

## Environment

The configured PyTorch environment is:

```bash
conda activate roboEM_torch
```

Key versions:

```text
Python 3.8.5
torch 2.4.1+cu121
ray 1.1.0
numpy 1.18.5
scipy 1.4.1
wkw 1.1.11
```

The dependency file is:

```text
python/torch_models/RoboEM_TorchModel/requirements_torch.txt
```

It uses CUDA 12.1 PyTorch wheels:

```text
--extra-index-url https://download.pytorch.org/whl/cu121
torch==2.4.1+cu121
```

## Model Compatibility

The PyTorch model keeps the original public tensor layout:

```text
(batch, x, y, z, channel)
```

Internally it converts to PyTorch's 3D convolution layout:

```text
(batch, channel, z, x, y)
```

The implementation preserves:

- TensorFlow/Keras `SAME` and `VALID` padding semantics.
- Input normalization.
- Output scaling.
- MC-dropout output shape behavior.
- Legacy model parameter translation.

Checkpoint weight mapping:

```text
Conv3D TF:     [x, y, z, in, out]
Conv3D Torch:  [out, in, z, x, y]

Dense TF:      [in, out]
Dense Torch:   [out, in]
```

The validated minimal example checkpoint is:

```text
minimal_example/RoboEM_models/SBEM/rawonly_adaptive_elu_rerun_pol_corr_v3/
  train/checkpoints/model.ckpt-700002
```

## GPU Precision Policy

On Ampere GPUs such as A100, PyTorch may use TF32 by default for CUDA matmul and
cuDNN operations. That is faster, but it caused the PyTorch CUDA output to differ
from the original TensorFlow float32 reference by about `9.38e-04` on the
validation batch.

The PyTorch backend now disables TF32 by default:

```python
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

This is implemented in:

```text
python/torch_models/RoboEM_TorchModel/torch_ray_model.py
```

With TF32 disabled, CPU and CUDA inference both match the TensorFlow reference
within `rtol=1e-5, atol=1e-5`.

## Quick Start

Run a CUDA smoke test without WKW data:

```bash
conda activate roboEM_torch
python python/torch_models/RoboEM_TorchModel/smoke_test.py --device cuda
```

Run the Ray GPU actor path:

```bash
python python/torch_models/RoboEM_TorchModel/smoke_test.py --device cuda --ray
```

Run the CPU fallback path:

```bash
python python/torch_models/RoboEM_TorchModel/smoke_test.py --device cpu
```

Run the tracing entry point:

```bash
./minimal_example/run_roboem_torch.sh
```

The tracing entry point requires the WKW dataset at:

```text
minimal_example/EM_dataset/2012-09-28_ex145_07x2_ROI2016_corrected/color/1
```

Without that dataset, model initialization succeeds and WKW loading fails, which
is expected.

## TensorFlow Equivalence Validation

The validation script compares PyTorch inference against the original TensorFlow
model on the same input batch.

Generate the TensorFlow reference:

```bash
conda run -n roboEM_tf python \
  python/torch_models/RoboEM_TorchModel/validate_against_tf.py \
  --backend tf \
  --reference note/torch_validation_tf_reference.npz
```

Validate PyTorch CPU:

```bash
conda run -n roboEM_torch python \
  python/torch_models/RoboEM_TorchModel/validate_against_tf.py \
  --backend torch \
  --device cpu \
  --reference note/torch_validation_tf_reference.npz \
  --output note/torch_validation_torch_cpu.npz \
  --rtol 1e-5 --atol 1e-5
```

Validate PyTorch CUDA:

```bash
conda run -n roboEM_torch python \
  python/torch_models/RoboEM_TorchModel/validate_against_tf.py \
  --backend torch \
  --device cuda \
  --reference note/torch_validation_tf_reference.npz \
  --output note/torch_validation_torch_cuda.npz \
  --rtol 1e-5 --atol 1e-5
```

Validation date: 2026-05-18.

Hardware:

```text
2 x NVIDIA A100 80GB PCIe
Driver 535.183.06
PyTorch CUDA 12.1 wheel
```

Validation input batch:

- all-zero uint8 input
- fixed random uint8 input
- ramp uint8 input

Results:

| Path | Device | Batch | Max abs diff vs TF | Mean abs diff vs TF | Result |
| --- | --- | ---: | ---: | ---: | --- |
| PyTorch wrapper | CPU | 3 | `2.1457672e-06` | `3.8722322e-07` | `allclose=True` |
| PyTorch wrapper | CUDA A100 | 3 | `7.7486038e-07` | `1.2981602e-07` | `allclose=True` |

Zero-input TensorFlow reference:

```text
[[-0.018163293600082397, 0.005800240207463503, 0.17107781767845154]]
```

Zero-input PyTorch CUDA output:

```text
[[-0.018163280561566353, 0.005800243467092514, 0.17107799649238586]]
```

## Checkpoint Conversion

The converter supports a two-environment workflow:

1. Run TensorFlow export in `roboEM_tf` to produce `.tfvars.npz`.
2. Run PyTorch export in `roboEM_torch` to produce `.torch.pt`.

Default behavior:

```bash
python python/torch_models/RoboEM_TorchModel/convert_tf_checkpoint.py --mode auto
```

`--mode auto` exports `.torch.pt` when the `.tfvars.npz` file already exists.
Otherwise it exports `.tfvars.npz`.

Explicit modes:

```bash
conda run -n roboEM_tf python \
  python/torch_models/RoboEM_TorchModel/convert_tf_checkpoint.py \
  --mode export-npz

conda run -n roboEM_torch python \
  python/torch_models/RoboEM_TorchModel/convert_tf_checkpoint.py \
  --mode export-pt
```

## Full Tracing Workflow

The PyTorch script mirrors the original minimal example:

```bash
./minimal_example/run_roboem_torch.sh
```

It uses:

```text
model_name      = rawonly_adaptive_elu_rerun_pol_corr_v3
pred_on_step    = 700002
integration     = parabola
stepsize_factor = 5
```

Current behavior on this machine:

- CUDA is detected.
- Ray allocates one GPU to the model actor.
- The actor logs `cuda:0`, mapped from Ray's `CUDA_VISIBLE_DEVICES`.
- TF32 is disabled.
- Execution stops at WKW loading because the 220 GB dataset is not present.
- The shell script returns a non-zero exit code for this expected missing-data
  failure.

## Development Checks

Syntax and environment checks:

```bash
conda run -n roboEM_torch python -m py_compile \
  python/torch_models/RoboEM_TorchModel/model.py \
  python/torch_models/RoboEM_TorchModel/torch_ray_model.py \
  python/torch_models/RoboEM_TorchModel/torch_opred.py \
  python/torch_models/RoboEM_TorchModel/smoke_test.py \
  python/torch_models/RoboEM_TorchModel/validate_against_tf.py \
  python/RoboEM_Tracer/tracer2_torch.py

conda run -n roboEM_torch python -m pip check
```

Expected dependency check output:

```text
No broken requirements found.
```

## Known Issues

Ray 1.1 may print a dashboard/metrics warning like:

```text
socket.gaierror: [Errno -2] Name or service not known
```

On this machine the warning does not prevent Ray GPU actors from starting or
running inference.

TensorFlow 2.3.0 expects older CUDA runtime libraries. The TensorFlow reference
validation was therefore run on CPU in `roboEM_tf`.

## Storage Note

The full WKW example dataset is large. On the validation machine:

```text
/     : approximately 73 GB free
/data : approximately 1.5 TB free, but not writable by the current user
```

Do not download the full 220 GB sample dataset into `/` unless more space is
available.
