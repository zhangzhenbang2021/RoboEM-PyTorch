import os
import sys

import torch
from absl import flags
from absl import logging

_TF_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../tf_models/RoboEM_TF2Model"))
if _TF_MODEL_PATH not in sys.path:
    sys.path.insert(0, _TF_MODEL_PATH)

import legacy.params_legacy as params
from legacy.helpers import translate_legacy_model_flags


FLAGS = flags.FLAGS


def _torch_checkpoint_for(tf_ckpt_filepath):
    torch_path = tf_ckpt_filepath + ".torch.pt"
    npz_path = tf_ckpt_filepath + ".tfvars.npz"
    if os.path.exists(torch_path):
        return torch_path
    if os.path.exists(npz_path):
        return npz_path
    raise FileNotFoundError(
        "No converted PyTorch checkpoint found.\n"
        f"Expected one of:\n  {torch_path}\n  {npz_path}\n"
        "Run python/torch_models/RoboEM_TorchModel/convert_tf_checkpoint.py first.")


def _select_device(flags_dict):
    if flags_dict.get("deactivate_all_GPUs", False):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        logging.info("All GPUs are masked now.")
        return False
    if torch.cuda.is_available():
        logging.info(
            "PyTorch CUDA is available. Using one GPU for RoboEM. "
            "Visible CUDA device count: %d; first device: %s",
            torch.cuda.device_count(),
            torch.cuda.get_device_name(0))
        return True
    logging.info("PyTorch CUDA is not available. Falling back to CPU.")
    return False


def set_flags(models_dir=None, model_name=None, pred_on_step=None, params_dict=None):
    if models_dir is None and hasattr(FLAGS, "models_dir"):
        models_dir = FLAGS.models_dir
    if model_name is None and hasattr(FLAGS, "model_name"):
        model_name = FLAGS.model_name
    if pred_on_step is None and hasattr(FLAGS, "pred_on_step"):
        pred_on_step = FLAGS.pred_on_step
    params_dict = dict() if params_dict is None else dict(params_dict)
    params_dict.setdefault("mc_dropout", False)
    params_dict.setdefault("mc_dropout_samples", 128)
    params_dict.setdefault("deactivate_all_GPUs", False)
    for key in ("mc_dropout", "mc_dropout_samples", "deactivate_all_GPUs"):
        if hasattr(FLAGS, key):
            params_dict[key] = getattr(FLAGS, key)

    tf_ckpt_filepath, flags_dict = params.set_flags_from_params_file(
        models_dir=models_dir,
        model_name=model_name,
        custom_params_dict=params_dict,
        pred_on_step=pred_on_step)

    model_init_kwargs = translate_legacy_model_flags(flags_dict)
    torch_ckpt_filepath = _torch_checkpoint_for(tf_ckpt_filepath)
    run_on_gpu = _select_device(flags_dict)
    model_init_kwargs["use_cuda"] = run_on_gpu

    print("\nTorch model : \t%s \nModeldir : \t%s\n" % (flags_dict["model_name"], flags_dict["model_dir"]))
    print("Prediction on step : \t" + str(flags_dict["pred_on_step"]))
    print("TF ckpt filepath : \t" + tf_ckpt_filepath)
    print("Torch ckpt filepath : \t" + torch_ckpt_filepath + " \n")

    return torch_ckpt_filepath, run_on_gpu, flags_dict, model_init_kwargs
