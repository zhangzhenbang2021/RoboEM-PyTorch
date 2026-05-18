#!/usr/bin/env python
"""PyTorch entrypoint for RoboEM tracing.

This file reuses the original tracer2 orchestration code and swaps only the
model/checkpoint backend. The WKW data projection, cache manager, tracing state
machine and TaskManager remain the original RoboEM implementation.
"""

import os
import shutil
import sys
import types


class _KerasCallbackStub:
    def __init__(self, *args, **kwargs):
        pass


class _KerasModelCheckpointStub(_KerasCallbackStub):
    def _should_save_on_batch(self, *args, **kwargs):
        return False

    def _save_model(self, *args, **kwargs):
        pass


class _KerasTensorBoardStub(_KerasCallbackStub):
    def _push_writer(self, *args, **kwargs):
        pass


class _TorchTracerTensorFlowStub:
    random = types.SimpleNamespace(set_seed=lambda seed: None)
    keras = types.SimpleNamespace(
        callbacks=types.SimpleNamespace(
            ModelCheckpoint=_KerasModelCheckpointStub,
            TensorBoard=_KerasTensorBoardStub,
            TerminateOnNaN=_KerasCallbackStub))


sys.modules.setdefault("tensorflow", _TorchTracerTensorFlowStub())

_tracer_dir = os.path.dirname(__file__)
_tf_model_path = os.path.abspath(os.path.join(_tracer_dir, "../tf_models/RoboEM_TF2Model"))
_torch_model_path = os.path.abspath(os.path.join(_tracer_dir, "../torch_models/RoboEM_TorchModel"))
if _tf_model_path not in sys.path:
    sys.path.insert(0, _tf_model_path)
if _torch_model_path not in sys.path:
    sys.path.insert(0, _torch_model_path)

_pythonpath_parts = [_torch_model_path, _tf_model_path, _tracer_dir]
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
os.environ["PYTHONPATH"] = os.pathsep.join(
    _pythonpath_parts + ([ _existing_pythonpath ] if _existing_pythonpath else []))

import tracer2 as _tracer2

if _torch_model_path in sys.path:
    sys.path.remove(_torch_model_path)
sys.path.insert(0, _torch_model_path)

import torch_opred
from torch_ray_model import RoboEMTorchWrapper as RoboEM


_tracer2.opred = torch_opred
_tracer2.RoboEM = RoboEM


if __name__ == "__main__":
    try:
        if not os.path.exists(_tracer2.default_caching_basedir):
            os.makedirs(_tracer2.default_caching_basedir)
        _tracer2.app.run(main=_tracer2.setup_and_run_tracer)
    finally:
        try:
            if os.path.exists(_tracer2.default_caching_basedir):
                print(f"\nTrying to clean up wkw cache directory at \n{_tracer2.default_caching_basedir}\n")
                shutil.rmtree(_tracer2.default_caching_basedir)
                assert not os.path.exists(_tracer2.default_caching_basedir)
                print(f"Removed directory at \n{_tracer2.default_caching_basedir}\nsuccessfully.\n")
        except Exception as exc:
            RuntimeWarning(
                f"\n!!!\nWhile cleaning up \n{_tracer2.default_caching_basedir}\n"
                f", the following error occurred:\n{exc}\n!!!\n")
