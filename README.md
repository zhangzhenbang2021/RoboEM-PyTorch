<div align="center">

# RoboEM PyTorch Reimplementation

PyTorch inference overlay for **RoboEM**, an automated 3D flight tracing method
for synaptic-resolution connectomics.

[![Python](https://img.shields.io/badge/Python-3.8.5-blue.svg)](#environment)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1%2Bcu121-ee4c2c.svg)](#environment)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76b900.svg)](#validation)
[![Validated](https://img.shields.io/badge/Validated-A100%2080GB-success.svg)](#validation)
[![Scope](https://img.shields.io/badge/Scope-PyTorch%20overlay-lightgrey.svg)](#repository-scope)

Original paper:
[RoboEM: automated 3D flight tracing for synaptic-resolution connectomics](https://www.nature.com/articles/s41592-024-02226-5)

</div>

---

## Overview

This repository contains a PyTorch reimplementation of the RoboEM inference
backend. The original RoboEM supplementary code used TensorFlow/Keras for CNN
inference; this overlay keeps the RoboEM tracing pipeline interface and swaps
the neural-network runtime to PyTorch.

The port focuses on inference and validation:

| Area | PyTorch implementation |
| --- | --- |
| 3D CNN inference model | `python/torch_models/RoboEM_TorchModel/model.py` |
| TensorFlow checkpoint conversion | `convert_tf_checkpoint.py` |
| Ray model actor | `torch_ray_model.py` |
| Legacy parameter bridge | `torch_opred.py` |
| Tracing entry point | `python/RoboEM_Tracer/tracer2_torch.py` |

## Repository Scope

This public repository is intentionally an overlay, not a redistribution of the
full upstream RoboEM supplementary package.

The local working copy used during development contained the original RoboEM
supplement, pretrained model files, task definitions, MATLAB utilities, and
validation artifacts. Those files are useful for local testing, but they are not
committed here because the upstream `RoboEM_license.txt` states that further
distribution of the supplementary source code and binary files is prohibited.

Uploaded in this repository:

| Included | Reason |
| --- | --- |
| `python/torch_models/RoboEM_TorchModel/` | New PyTorch backend, checkpoint conversion, smoke tests, validation script |
| `python/RoboEM_Tracer/tracer2_torch.py` | PyTorch tracing entry point that plugs into the original tracer |
| `minimal_example/run_roboem_torch.sh` | PyTorch runner for the minimal example layout |
| `note/README_torch.md` | Detailed PyTorch backend notes |
| `note/README_method.md` | Method and code walkthrough for readers using the official supplement |
| `README.md` | GitHub entry point |
| `RoboEM_license.txt` | Upstream license notice kept for clarity |

Not uploaded:

| Excluded | Why |
| --- | --- |
| `auxiliaryMethods/`, `matlab/`, `pipeline/` | Original upstream supplementary source code |
| `python/tf_models/`, original `python/RoboEM_Tracer/*.py` | Original TensorFlow and tracing implementation |
| `minimal_example/RoboEM_models/` | Pretrained TensorFlow/PyTorch checkpoint binaries |
| `minimal_example/RoboEM_tracings/` | Original task and tracing binary data |
| `minimal_example/EM_dataset/` | External WKW EM dataset, around 220 GB |
| `note/torch_validation_*.npz` | Reproducible validation artifacts derived from local model outputs |
| `.conda/`, caches, build outputs | Local machine state |

## Contents

- [Repository Scope](#repository-scope)
- [Environment](#environment)
- [Code Map](#code-map)
- [Install Into RoboEM](#install-into-roboem)
- [Checkpoint Conversion](#checkpoint-conversion)
- [Run](#run)
- [Validation](#validation)
- [Detailed Notes](#detailed-notes)
- [Known Limitations](#known-limitations)
- [License](#license)
- [Citation](#citation)

## Environment

Validated environment:

```bash
conda create -n roboEM_torch python=3.8.5
conda activate roboEM_torch
pip install -r python/torch_models/RoboEM_TorchModel/requirements_torch.txt
```

Key versions:

| Package | Version |
| --- | --- |
| Python | `3.8.5` |
| PyTorch | `2.4.1+cu121` |
| Ray | `1.1.0` |
| NumPy | `1.18.5` |
| SciPy | `1.4.1` |
| WKW | `1.1.11` |

The PyTorch requirement file uses CUDA 12.1 wheels:

```text
--extra-index-url https://download.pytorch.org/whl/cu121
torch==2.4.1+cu121
```

For numerical equivalence validation, a separate TensorFlow environment is also
needed to load the original TensorFlow checkpoint:

```bash
conda create -n roboEM_tf python=3.8.5
conda activate roboEM_tf
# Install the original RoboEM TensorFlow dependencies from the supplement.
```

## Code Map

```text
python/
├── RoboEM_Tracer/
│   └── tracer2_torch.py           # PyTorch tracing entry point
└── torch_models/RoboEM_TorchModel/
    ├── model.py                   # PyTorch 3D CNN model
    ├── torch_ray_model.py         # PyTorch wrapper and Ray actor
    ├── torch_opred.py             # legacy parameter/checkpoint bridge
    ├── convert_tf_checkpoint.py   # TF checkpoint to PyTorch conversion
    ├── smoke_test.py              # quick CPU/CUDA/Ray tests
    ├── validate_against_tf.py     # numerical validation against TensorFlow
    ├── requirements_torch.txt
    └── setup.py

minimal_example/
└── run_roboem_torch.sh            # PyTorch demo runner

note/
├── README_method.md               # method and code walkthrough
├── README_torch.md                # PyTorch backend documentation
└── README_method                  # compatibility pointer
```

The overlay expects the official RoboEM supplement to provide:

```text
python/tf_models/RoboEM_TF2Model/
python/RoboEM_Tracer/tracer2.py
python/RoboEM_Tracer/taskmanager2.py
python/RoboEM_Tracer/tracing.py
python/RoboEM_Tracer/wkw_data_projection2.py
python/RoboEM_Tracer/cachemanager2.py
minimal_example/RoboEM_models/
minimal_example/RoboEM_tracings/
```

## Install Into RoboEM

1. Download the official RoboEM supplementary package and pretrained model from
   the paper's official supplementary source.
2. Copy or merge this repository's overlay files into that RoboEM code tree.
3. Create `roboEM_torch` and install the PyTorch requirements.
4. Convert the original TensorFlow checkpoint into `.torch.pt`.
5. Run the smoke tests or tracing entry point.

The expected minimal-example checkpoint location after installing the official
supplement is:

```text
minimal_example/RoboEM_models/SBEM/rawonly_adaptive_elu_rerun_pol_corr_v3/
  train/checkpoints/model.ckpt-700002
```

The full tracing demo also requires the external WKW dataset at:

```text
minimal_example/EM_dataset/2012-09-28_ex145_07x2_ROI2016_corrected/color/1
```

## Checkpoint Conversion

Export TensorFlow variables in the TensorFlow environment:

```bash
conda run -n roboEM_tf python \
  python/torch_models/RoboEM_TorchModel/convert_tf_checkpoint.py \
  --mode export-npz
```

Export the PyTorch checkpoint in the PyTorch environment:

```bash
conda run -n roboEM_torch python \
  python/torch_models/RoboEM_TorchModel/convert_tf_checkpoint.py \
  --mode export-pt
```

The generated local files are:

```text
model.ckpt-700002.tfvars.npz
model.ckpt-700002.torch.pt
```

They are not committed to this public repository.

## Run

Run a CUDA smoke test:

```bash
conda activate roboEM_torch
python python/torch_models/RoboEM_TorchModel/smoke_test.py --device cuda
```

Run the Ray GPU actor path:

```bash
python python/torch_models/RoboEM_TorchModel/smoke_test.py --device cuda --ray
```

Run CPU fallback:

```bash
python python/torch_models/RoboEM_TorchModel/smoke_test.py --device cpu
```

Run the PyTorch tracing entry point:

```bash
./minimal_example/run_roboem_torch.sh
```

Without the WKW dataset, the PyTorch model and Ray actor can initialize, but
the full tracing command will stop when WKW loading begins.

## Validation

Validation date: `2026-05-18`

Validation hardware:

```text
2 x NVIDIA A100 80GB PCIe
Driver 535.183.06
PyTorch CUDA 12.1 wheel
```

Validation inputs:

- all-zero uint8 input
- fixed random uint8 input
- ramp uint8 input

Results against the original TensorFlow model:

| Path | Device | Batch | Max abs diff | Mean abs diff | Result |
| --- | --- | ---: | ---: | ---: | --- |
| PyTorch wrapper | CPU | 3 | `2.1457672e-06` | `3.8722322e-07` | `allclose=True` |
| PyTorch wrapper | CUDA A100 | 3 | `7.7486038e-07` | `1.2981602e-07` | `allclose=True` |

Generate local TensorFlow reference outputs:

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

### CUDA Precision Policy

On Ampere GPUs such as A100, PyTorch may use TF32 by default. TF32 is faster,
but it changed RoboEM CUDA outputs enough to fail strict TensorFlow float32
equivalence. The PyTorch backend disables TF32 by default:

```python
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

With TF32 disabled, CPU and CUDA inference both match the TensorFlow reference
within `rtol=1e-5, atol=1e-5`.

## Detailed Notes

| File | Purpose |
| --- | --- |
| [`note/README_torch.md`](note/README_torch.md) | PyTorch backend details, environment, checkpoint conversion, smoke tests, validation, and limitations. |
| [`note/README_method.md`](note/README_method.md) | RoboEM method and code walkthrough for readers using the official supplement plus this overlay. |
| [`note/README_method`](note/README_method) | Short pointer to `note/README_method.md`. |

The port and documentation were completed with lightweight vibe-coding
assistance, followed by direct runtime validation.

## Known Limitations

| Limitation | Status |
| --- | --- |
| Full tracing still depends on the official RoboEM supplement | Expected |
| Pretrained model files are not redistributed | Download from the official RoboEM supplementary source |
| Full WKW dataset is not included | External dataset, around 220 GB |
| PyTorch training rewrite | Not implemented |
| FCN checkpoint conversion/loading | Not implemented |
| MATLAB post-processing rewrite | Not planned; original MATLAB code is reused locally |
| Ray 1.1 dashboard/metrics hostname warning | Non-fatal on the validation machine |

## License

The upstream RoboEM supplementary package is governed by `RoboEM_license.txt`.
That license permits academic and not-for-profit research use, but prohibits
further distribution of the upstream supplementary source code and binary files.

For that reason, this public repository contains only the PyTorch overlay and
documentation. Users must obtain the original RoboEM supplement and pretrained
model from the official source before running the full pipeline.

## Acknowledgements

This project builds on the RoboEM method and supplementary release by Martin
Schmidt, Alessandro Motta, Meike Sievers, and Moritz Helmstaedter. The PyTorch
backend is an engineering reimplementation layer for inference compatibility,
not a replacement for the original scientific contribution.

## Citation

Please cite the RoboEM paper when using this repository:

```bibtex
@article{Schmidt2024RoboEM,
  title = {RoboEM: automated 3D flight tracing for synaptic-resolution connectomics},
  author = {Schmidt, Martin and Motta, Alessandro and Sievers, Meike and Helmstaedter, Moritz},
  journal = {Nature Methods},
  volume = {21},
  pages = {875--885},
  year = {2024},
  doi = {10.1038/s41592-024-02226-5},
  url = {https://www.nature.com/articles/s41592-024-02226-5}
}
```
