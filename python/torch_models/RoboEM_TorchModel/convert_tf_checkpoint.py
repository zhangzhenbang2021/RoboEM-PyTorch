#!/usr/bin/env python
"""Convert a RoboEM TensorFlow checkpoint into Torch-ready files.

This script supports the two-env conversion workflow:
  1. With TensorFlow installed, read TF variables and write a raw .tfvars.npz.
  2. With PyTorch installed, read that .npz and export a .torch.pt state dict.

Run --mode export-npz in the original roboEM_tf environment and --mode export-pt
in roboEM_torch. The default --mode auto exports .torch.pt when the .npz already
exists, otherwise it exports the .npz.
"""

import argparse
import os
import sys

import numpy as np


def _repo_root_from_here():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _default_paths(repo_root):
    ckpt = os.path.join(
        repo_root,
        "minimal_example/RoboEM_models/SBEM/rawonly_adaptive_elu_rerun_pol_corr_v3/"
        "train/checkpoints/model.ckpt-700002")
    params = os.path.join(
        repo_root,
        "minimal_example/RoboEM_models/SBEM/rawonly_adaptive_elu_rerun_pol_corr_v3/train/params_1")
    return ckpt, params


def export_tf_vars(tf_checkpoint, output_npz):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for --mode export-npz.") from exc

    variables = {
        name: tf.compat.v1.train.load_variable(tf_checkpoint, name)
        for name, _shape in tf.compat.v1.train.list_variables(tf_checkpoint)
        if not name.startswith("OptimizeLoss/") and name != "global_step"
    }
    os.makedirs(os.path.dirname(output_npz), exist_ok=True)
    np.savez(output_npz, **variables)
    print(f"Wrote {len(variables)} TensorFlow variables to {output_npz}")


def export_torch_checkpoint(tfvars_npz, output_pt, params_file, fov_xy, fov_z):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for --mode export-pt.") from exc

    repo_root = _repo_root_from_here()
    tf_model_path = os.path.join(repo_root, "python/tf_models/RoboEM_TF2Model")
    if tf_model_path not in sys.path:
        sys.path.insert(0, tf_model_path)
    torch_model_path = os.path.dirname(__file__)
    if torch_model_path not in sys.path:
        sys.path.insert(0, torch_model_path)

    import legacy.params_legacy as legacy_params
    from legacy.helpers import translate_legacy_model_flags
    from model import RoboEMTorch, load_tf_npz_weights

    if not legacy_params.FLAGS.is_parsed():
        legacy_params.FLAGS(["convert_tf_checkpoint"])
    flags_dict = legacy_params.process_params()
    flags_dict.update(legacy_params.paramsfile2dict(params_file))
    flags_dict.update(mc_dropout=False, mc_dropout_samples=128)
    model_kwargs = translate_legacy_model_flags(flags_dict)

    model = RoboEMTorch(**model_kwargs)
    model.build_for_input(fov_xy=fov_xy, fov_z=fov_z)
    load_tf_npz_weights(model, tfvars_npz)
    payload = {
        "state_dict": model.state_dict(),
        "model_kwargs": model_kwargs,
        "source_tfvars_npz": os.path.abspath(tfvars_npz),
        "source_params_file": os.path.abspath(params_file),
    }
    os.makedirs(os.path.dirname(output_pt), exist_ok=True)
    torch.save(payload, output_pt)
    print(f"Wrote PyTorch checkpoint to {output_pt}")


def main(argv=None):
    repo_root = _repo_root_from_here()
    default_ckpt, default_params = _default_paths(repo_root)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("auto", "export-npz", "export-pt", "all"), default="auto")
    parser.add_argument("--tf-checkpoint", default=default_ckpt)
    parser.add_argument("--params-file", default=default_params)
    parser.add_argument("--output-npz", default=None)
    parser.add_argument("--output-pt", default=None)
    parser.add_argument("--fov-xy", type=int, default=96)
    parser.add_argument("--fov-z", type=int, default=16)
    args = parser.parse_args(argv)

    output_npz = args.output_npz or args.tf_checkpoint + ".tfvars.npz"
    output_pt = args.output_pt or args.tf_checkpoint + ".torch.pt"

    mode = args.mode
    if mode == "auto":
        mode = "export-pt" if os.path.exists(output_npz) else "export-npz"
        print(f"Auto-selected conversion mode: {mode}")

    if mode in ("export-npz", "all"):
        export_tf_vars(args.tf_checkpoint, output_npz)
    if mode in ("export-pt", "all"):
        export_torch_checkpoint(output_npz, output_pt, args.params_file, args.fov_xy, args.fov_z)


if __name__ == "__main__":
    main()
