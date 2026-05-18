import logging
import os
import sys

import numpy as np
import ray
import torch

_THIS_DIR = os.path.dirname(__file__)
if _THIS_DIR in sys.path:
    sys.path.remove(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from model import RoboEMTorch, load_tf_npz_weights, load_torch_checkpoint


logging.basicConfig(
    format="%(asctime)s.%(msecs)03d %(levelname)-8s %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S")


def configure_cuda_precision(allow_tf32=False):
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)


def create_roboem_model(
        *args,
        rng_seed=None,
        ckpt_filepath="",
        fov_xy=None,
        fov_z=None,
        device=None,
        **kwargs):
    if rng_seed is not None:
        torch.manual_seed(rng_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(rng_seed)
        np.random.seed(rng_seed)

    model = RoboEMTorch(*args, **kwargs)
    if fov_xy is not None and fov_z is not None:
        model.build_for_input(fov_xy=fov_xy, fov_z=fov_z)

    if ckpt_filepath:
        if ckpt_filepath.endswith(".npz"):
            load_tf_npz_weights(model, ckpt_filepath)
        else:
            load_torch_checkpoint(model, ckpt_filepath, map_location="cpu")

    if device is not None:
        model.to(device)
    model.eval()
    return model


class RoboEMTorchWrapperPlain(object):
    def __init__(self, **kwargs):
        self.model = None
        self.device = None
        self.build_model(**kwargs)

    def build_model(self, *args, num_cpus=0, use_cuda=None, allow_tf32=False, **kwargs):
        if self.model is not None:
            return
        if num_cpus and num_cpus > 0:
            torch.set_num_threads(int(num_cpus))
        if use_cuda is None:
            use_cuda = torch.cuda.is_available()
        elif use_cuda and not torch.cuda.is_available():
            logging.warning("CUDA was requested but is not available. Falling back to CPU.")
        configure_cuda_precision(allow_tf32=allow_tf32)
        self.device = torch.device("cuda:0" if use_cuda and torch.cuda.is_available() else "cpu")
        logging.info("PyTorch is initialized on %s with %d thread(s).",
                     self.device, torch.get_num_threads())
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            logging.info("Using CUDA device: %s (CUDA_VISIBLE_DEVICES=%s)",
                         torch.cuda.get_device_name(self.device),
                         os.environ.get("CUDA_VISIBLE_DEVICES", ""))
            logging.info("CUDA memory on selected device: %.1f GiB total.",
                         props.total_memory / 1024 ** 3)
            logging.info("CUDA TF32 enabled: matmul=%s, cudnn=%s",
                         torch.backends.cuda.matmul.allow_tf32,
                         torch.backends.cudnn.allow_tf32)
        self.model = create_roboem_model(*args, device=self.device, **kwargs)

    def predict(self, input_array, *args, **kwargs):
        if isinstance(input_array, list):
            try:
                input_array = ray.get(input_array)
            except Exception:
                pass
            input_array = np.concatenate(input_array)
        return self.model.predict_numpy(input_array, device=self.device)

    def get_device_info(self):
        info = {
            "device": str(self.device),
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "cuda_matmul_allow_tf32": (
                torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else None),
            "cudnn_allow_tf32": (
                torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else None),
        }
        if self.device is not None and self.device.type == "cuda":
            info["device_name"] = torch.cuda.get_device_name(self.device)
            info["allocated_bytes"] = torch.cuda.memory_allocated(self.device)
            info["reserved_bytes"] = torch.cuda.memory_reserved(self.device)
            info["max_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            info["total_memory_bytes"] = torch.cuda.get_device_properties(self.device).total_memory
        return info


@ray.remote
class RoboEMTorchWrapper(RoboEMTorchWrapperPlain):
    pass
