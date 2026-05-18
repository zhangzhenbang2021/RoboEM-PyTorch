#!/usr/bin/env python
"""Validate RoboEM PyTorch inference against the original TensorFlow model.

Run the TensorFlow side in roboEM_tf to export reference inputs/outputs, then
run the PyTorch side in roboEM_torch against that reference archive.
"""

import argparse
import contextlib
import io
import os
import sys

import numpy as np


def _repo_root_from_here():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _default_models_dir(repo_root):
    return os.path.join(repo_root, "minimal_example/RoboEM_models/SBEM")


def _default_reference(repo_root):
    return os.path.join(repo_root, "note/torch_validation_tf_reference.npz")


def _add_path(path):
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)


def _load_legacy_config(args):
    repo_root = _repo_root_from_here()
    _add_path(os.path.join(repo_root, "python/tf_models/RoboEM_TF2Model"))

    import legacy.params_legacy as legacy_params
    from legacy.helpers import translate_legacy_model_flags

    if not legacy_params.FLAGS.is_parsed():
        legacy_params.FLAGS(["validate_against_tf"])

    params_dict = {
        "mc_dropout": False,
        "mc_dropout_samples": 128,
        "deactivate_all_GPUs": args.backend == "tf" or args.device == "cpu",
    }
    output_stream = None if args.show_flags else io.StringIO()
    with contextlib.redirect_stdout(output_stream) if output_stream is not None else contextlib.nullcontext():
        ckpt, flags_dict = legacy_params.set_flags_from_params_file(
            models_dir=args.models_dir,
            model_name=args.model_name,
            custom_params_dict=params_dict,
            pred_on_step=args.pred_on_step)
    model_kwargs = translate_legacy_model_flags(flags_dict)
    return ckpt, flags_dict, model_kwargs


def _make_inputs(flags_dict, num_channels_in, seed):
    fov_xy = int(flags_dict["fov"])
    fov_z = int(flags_dict["fov_lba"])
    shape = (1, fov_xy, fov_xy, fov_z, int(num_channels_in))

    rng = np.random.RandomState(seed)
    zeros = np.zeros(shape, dtype=np.uint8)
    random = rng.randint(0, 256, size=shape, dtype=np.uint8)
    ramp = (np.arange(np.prod(shape), dtype=np.uint32).reshape(shape) % 256).astype(np.uint8)
    return np.concatenate([zeros, random, ramp], axis=0)


def _run_tf(args):
    if not args.allow_tf_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    ckpt, flags_dict, model_kwargs = _load_legacy_config(args)

    from ray_model import RoboEMWrapperPlain

    inputs = _make_inputs(flags_dict, model_kwargs["num_channels_in"], args.seed)
    model = RoboEMWrapperPlain(
        ckpt_filepath=ckpt,
        fov_xy=flags_dict["fov"],
        fov_z=flags_dict["fov_lba"],
        num_cpus=args.num_cpus,
        **model_kwargs)
    outputs = model.predict(inputs)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(
        args.output,
        inputs=inputs,
        tf_outputs=outputs,
        seed=np.array(args.seed),
        ckpt=np.array(ckpt),
        model_name=np.array(args.model_name),
        pred_on_step=np.array(args.pred_on_step))
    print("backend tf")
    print("reference", args.output)
    print("checkpoint", ckpt)
    print("input_shape", inputs.shape)
    print("output_shape", outputs.shape)
    print("output", outputs.tolist())


def _torch_checkpoint_for(tf_ckpt):
    torch_ckpt = tf_ckpt + ".torch.pt"
    tfvars_npz = tf_ckpt + ".tfvars.npz"
    if os.path.exists(torch_ckpt):
        return torch_ckpt
    if os.path.exists(tfvars_npz):
        return tfvars_npz
    raise FileNotFoundError(f"Missing converted checkpoint: {torch_ckpt} or {tfvars_npz}")


def _run_torch(args):
    repo_root = _repo_root_from_here()
    _add_path(os.path.join(repo_root, "python/torch_models/RoboEM_TorchModel"))
    ckpt, flags_dict, model_kwargs = _load_legacy_config(args)

    import torch
    from torch_ray_model import RoboEMTorchWrapperPlain

    use_cuda = args.device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    model_kwargs["use_cuda"] = use_cuda

    with np.load(args.reference) as reference:
        inputs = reference["inputs"]
        tf_outputs = reference["tf_outputs"]

    model = RoboEMTorchWrapperPlain(
        ckpt_filepath=_torch_checkpoint_for(ckpt),
        fov_xy=flags_dict["fov"],
        fov_z=flags_dict["fov_lba"],
        num_cpus=args.num_cpus,
        **model_kwargs)
    torch_outputs = model.predict(inputs)

    diff = np.abs(torch_outputs - tf_outputs)
    max_abs_diff = float(np.max(diff))
    mean_abs_diff = float(np.mean(diff))
    allclose = bool(np.allclose(torch_outputs, tf_outputs, rtol=args.rtol, atol=args.atol))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        np.savez(
            args.output,
            inputs=inputs,
            tf_outputs=tf_outputs,
            torch_outputs=torch_outputs,
            abs_diff=diff,
            max_abs_diff=np.array(max_abs_diff),
            mean_abs_diff=np.array(mean_abs_diff),
            allclose=np.array(allclose),
            device=np.array(args.device))

    print("backend torch")
    print("device", args.device)
    print("checkpoint", _torch_checkpoint_for(ckpt))
    print("device_info", model.get_device_info())
    print("input_shape", inputs.shape)
    print("tf_output_shape", tf_outputs.shape)
    print("torch_output_shape", torch_outputs.shape)
    print("max_abs_diff", max_abs_diff)
    print("mean_abs_diff", mean_abs_diff)
    print("allclose", allclose)
    print("tf_outputs", tf_outputs.tolist())
    print("torch_outputs", torch_outputs.tolist())
    if not allclose:
        raise SystemExit(
            f"PyTorch outputs differ from TensorFlow beyond rtol={args.rtol}, atol={args.atol}.")


def main(argv=None):
    repo_root = _repo_root_from_here()
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("tf", "torch"), required=True)
    parser.add_argument("--models-dir", default=_default_models_dir(repo_root))
    parser.add_argument("--model-name", default="rawonly_adaptive_elu_rerun_pol_corr_v3")
    parser.add_argument("--pred-on-step", type=int, default=700002)
    parser.add_argument("--reference", default=_default_reference(repo_root))
    parser.add_argument("--output", default="")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--num-cpus", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--allow-tf-gpu", action="store_true")
    parser.add_argument("--show-flags", action="store_true")
    args = parser.parse_args(argv)

    args.models_dir = os.path.abspath(args.models_dir)
    if args.backend == "tf":
        if not args.output:
            args.output = args.reference
        _run_tf(args)
    else:
        _run_torch(args)


if __name__ == "__main__":
    main()
