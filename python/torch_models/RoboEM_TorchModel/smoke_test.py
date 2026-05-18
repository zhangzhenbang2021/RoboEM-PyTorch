#!/usr/bin/env python
"""Smoke-test the RoboEM PyTorch inference backend."""

import argparse
import contextlib
import io
import os
import sys

import numpy as np


def _repo_root_from_here():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _add_repo_paths(repo_root):
    paths = [
        os.path.join(repo_root, "python/torch_models/RoboEM_TorchModel"),
        os.path.join(repo_root, "python/tf_models/RoboEM_TF2Model"),
    ]
    for path in paths:
        if path not in sys.path:
            sys.path.insert(0, path)


def _default_models_dir(repo_root):
    return os.path.join(repo_root, "minimal_example/RoboEM_models/SBEM")


def _resolve_use_cuda(device, run_on_gpu):
    if device == "auto":
        return bool(run_on_gpu)
    if device == "cpu":
        return False
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        return True
    raise ValueError(f"Unsupported device mode: {device}")


def _load_config(args):
    import torch_opred

    params_dict = {
        "mc_dropout": args.mc_dropout,
        "mc_dropout_samples": args.mc_dropout_samples,
    }
    output_stream = None if args.show_flags else io.StringIO()
    with contextlib.redirect_stdout(output_stream) if output_stream is not None else contextlib.nullcontext():
        ckpt, run_on_gpu, flags_dict, model_kwargs = torch_opred.set_flags(
            models_dir=args.models_dir,
            model_name=args.model_name,
            pred_on_step=args.pred_on_step,
            params_dict=params_dict)
    model_kwargs["use_cuda"] = _resolve_use_cuda(args.device, run_on_gpu)
    return ckpt, flags_dict, model_kwargs


def _make_input(batch_size, flags_dict, model_kwargs):
    return np.zeros(
        (
            int(batch_size),
            int(flags_dict["fov"]),
            int(flags_dict["fov"]),
            int(flags_dict["fov_lba"]),
            int(model_kwargs["num_channels_in"]),
        ),
        dtype=np.uint8)


def _run_plain(args, ckpt, flags_dict, model_kwargs, input_array):
    from torch_ray_model import RoboEMTorchWrapperPlain

    model = RoboEMTorchWrapperPlain(
        ckpt_filepath=ckpt,
        fov_xy=flags_dict["fov"],
        fov_z=flags_dict["fov_lba"],
        num_cpus=args.num_cpus,
        **model_kwargs)
    return model.get_device_info(), model.predict(input_array)


def _run_ray(args, ckpt, flags_dict, model_kwargs, input_array):
    import ray
    from torch_ray_model import RoboEMTorchWrapper

    use_cuda = bool(model_kwargs.get("use_cuda", False))
    ray.init(include_dashboard=False, ignore_reinit_error=True)
    try:
        model = RoboEMTorchWrapper.options(
            num_cpus=args.num_cpus,
            num_gpus=int(use_cuda)).remote(
                ckpt_filepath=os.path.abspath(ckpt),
                fov_xy=flags_dict["fov"],
                fov_z=flags_dict["fov_lba"],
                num_cpus=args.num_cpus,
                **model_kwargs)
        info = ray.get(model.get_device_info.remote())
        output = ray.get(model.predict.remote(input_array))
    finally:
        ray.shutdown()
    return info, output


def main(argv=None):
    repo_root = _repo_root_from_here()
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default=_default_models_dir(repo_root))
    parser.add_argument("--model-name", default="rawonly_adaptive_elu_rerun_pol_corr_v3")
    parser.add_argument("--pred-on-step", type=int, default=700002)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--ray", action="store_true", help="Run the Ray actor path instead of the plain wrapper.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-cpus", type=int, default=1)
    parser.add_argument("--mc-dropout", action="store_true")
    parser.add_argument("--mc-dropout-samples", type=int, default=128)
    parser.add_argument("--show-flags", action="store_true")
    args = parser.parse_args(argv)

    _add_repo_paths(repo_root)
    args.models_dir = os.path.abspath(args.models_dir)

    ckpt, flags_dict, model_kwargs = _load_config(args)
    input_array = _make_input(args.batch_size, flags_dict, model_kwargs)
    if args.ray:
        device_info, output = _run_ray(args, ckpt, flags_dict, model_kwargs, input_array)
        backend = "ray"
    else:
        device_info, output = _run_plain(args, ckpt, flags_dict, model_kwargs, input_array)
        backend = "plain"

    print("backend", backend)
    print("checkpoint", ckpt)
    print("device_info", device_info)
    print("output_shape", output.shape)
    print("output", output.tolist())


if __name__ == "__main__":
    main()
