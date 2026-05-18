import math
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _as_tuple(values: Sequence, dtype=None):
    if dtype is None:
        return tuple(values)
    return tuple(dtype(v) for v in values)


def _require_same_len(group_name: str, **values):
    lengths = {name: len(value) for name, value in values.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{group_name} must have matching lengths, got {lengths}.")


def _same_pad_1d(in_size: int, kernel: int, stride: int, dilation: int = 1):
    out_size = math.ceil(float(in_size) / float(stride))
    pad_total = max((out_size - 1) * stride + (kernel - 1) * dilation + 1 - in_size, 0)
    pad_before = pad_total // 2
    pad_after = pad_total - pad_before
    return pad_before, pad_after


class KerasLikeConv3d(nn.Module):
    """Conv3d with TensorFlow/Keras channels-last semantics.

    The public RoboEM tensor layout is NDHWC where D means the third spatial
    axis in the original code: (batch, x, y, z, channel). Internally PyTorch
    uses NCDHW, represented here as (batch, channel, z, x, y).
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size_xyz: Sequence[int],
            stride_xyz: Sequence[int],
            padding: str,
            bias: bool = True):
        super().__init__()
        self.kernel_size_xyz = _as_tuple(kernel_size_xyz, int)
        self.stride_xyz = _as_tuple(stride_xyz, int)
        self.padding = padding.upper()
        if self.padding not in {"SAME", "VALID"}:
            raise ValueError(f"Unsupported padding: {padding}")

        kernel_zyx = (self.kernel_size_xyz[2], self.kernel_size_xyz[0], self.kernel_size_xyz[1])
        stride_zyx = (self.stride_xyz[2], self.stride_xyz[0], self.stride_xyz[1])
        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_zyx,
            stride=stride_zyx,
            padding=0,
            bias=bias)

    def forward(self, x):
        if self.padding == "SAME":
            _, _, z, xdim, ydim = x.shape
            kz, kx, ky = self.conv.kernel_size
            sz, sx, sy = self.conv.stride
            pz = _same_pad_1d(z, kz, sz)
            px = _same_pad_1d(xdim, kx, sx)
            py = _same_pad_1d(ydim, ky, sy)
            # F.pad order for 5D tensors is W, H, D.
            x = F.pad(x, (py[0], py[1], px[0], px[1], pz[0], pz[1]))
        return self.conv(x)


class MCDropout(nn.Module):
    def __init__(self, rate: float, mc_dropout: bool = False, num_cpy: int = 0):
        super().__init__()
        self.rate = float(rate)
        self.mc_dropout = bool(mc_dropout)
        self.num_cpy = int(num_cpy)

    def forward(self, x, training: bool = False):
        if self.mc_dropout:
            if not training and self.num_cpy > 0:
                x = x.repeat((self.num_cpy,) + (1,) * (x.ndim - 1))
            training = True
        return F.dropout(x, p=self.rate, training=training)


class SplitMC(nn.Module):
    def __init__(self, mc_dropout: bool = False, num_cpy: int = 0):
        super().__init__()
        self.mc_dropout = bool(mc_dropout)
        self.num_cpy = int(num_cpy)

    def forward(self, x, training: bool = False):
        if self.mc_dropout and not training and self.num_cpy > 0:
            if x.shape[0] % self.num_cpy != 0:
                raise ValueError(
                    f"Batch size {x.shape[0]} is not divisible by mc_dropout_samples={self.num_cpy}.")
            new_shape = (self.num_cpy, x.shape[0] // self.num_cpy) + tuple(x.shape[1:])
            x = x.reshape(new_shape)
            # Move Monte-Carlo sample axis to the end, matching the TF SplitMC layer.
            perm = tuple(range(1, x.ndim)) + (0,)
            x = x.permute(perm)
        return x


class RoboEMTorch(nn.Module):
    """PyTorch implementation of the RoboEM 3D CNN inference model."""

    def __init__(
            self,
            name: str = "RoboEM",
            num_channels_in: int = 1,
            channels_in_mean: Sequence[float] = (122.16,),
            channels_in_std: Sequence[float] = (18.58,),
            act_fn: str = "elu",
            filters: Sequence[int] = (24, 36, 48, 64, 64, 64, 64),
            kernel_size_xy: Sequence[int] = (5, 5, 5, 3, 3, 3, 3),
            kernel_size_z: Sequence[int] = (3, 3, 3, 2, 2, 2, 2),
            strides_xy: Sequence[int] = (2, 2, 2, 1, 1, 1, 1),
            strides_z: Sequence[int] = (1, 1, 1, 1, 1, 1, 1),
            padding: Sequence[str] = ("SAME", "VALID", "VALID", "VALID", "VALID", "VALID", "VALID"),
            use_dropout: bool = True,
            dropout_rate: float = 0.5,
            mc_dropout: bool = False,
            mc_dropout_samples: int = 128,
            fcn: bool = False,
            flatten_fcn_output: bool = True,
            filters_fc: Sequence[int] = (100, 50, 10),
            kernel_size_xy_fc: Sequence[int] = (1, 1, 1),
            kernel_size_z_fc: Sequence[int] = (8, 1, 1),
            strides_xy_fc: Sequence[int] = (1, 1, 1),
            strides_z_fc: Sequence[int] = (1, 1, 1),
            padding_fc: Sequence[str] = ("VALID", "VALID", "VALID"),
            num_channels_out: int = 3,
            channels_out_scale: Sequence[float] = (28 * 4, 28 * 4, 1),
            l2_regularization: Optional[float] = None,
            optimizer: str = "Adam",
            initial_lr: Optional[float] = None,
            global_clipnorm: float = -1,
            **kwargs):
        super().__init__()
        if l2_regularization not in (None, 0, 0.0):
            # In TF this only affects training regularizers, not inference.
            pass
        self.name = name
        self.num_channels_in = int(num_channels_in)
        num_channels_out = int(num_channels_out)
        self.channels_in_mean = tuple(float(v) for v in channels_in_mean)
        self.channels_in_std = tuple(float(v) for v in channels_in_std)
        self.channels_out_scale = tuple(float(v) for v in channels_out_scale)
        self.fcn = bool(fcn)
        self.flatten_fcn_output = bool(flatten_fcn_output)
        self.act_fn = act_fn.lower()
        filters = _as_tuple(filters, int)
        kernel_size_xy = _as_tuple(kernel_size_xy, int)
        kernel_size_z = _as_tuple(kernel_size_z, int)
        strides_xy = _as_tuple(strides_xy, int)
        strides_z = _as_tuple(strides_z, int)
        padding = tuple(str(pad).upper() for pad in padding)
        filters_fc = _as_tuple(filters_fc, int)
        kernel_size_xy_fc = _as_tuple(kernel_size_xy_fc, int)
        kernel_size_z_fc = _as_tuple(kernel_size_z_fc, int)
        strides_xy_fc = _as_tuple(strides_xy_fc, int)
        strides_z_fc = _as_tuple(strides_z_fc, int)
        padding_fc = tuple(str(pad).upper() for pad in padding_fc)

        if self.num_channels_in != len(self.channels_in_mean) or self.num_channels_in != len(self.channels_in_std):
            raise ValueError("num_channels_in, channels_in_mean and channels_in_std must agree.")
        if num_channels_out != len(self.channels_out_scale):
            raise ValueError("num_channels_out and channels_out_scale must agree.")
        if self.act_fn not in {"elu", "relu"}:
            raise ValueError(f"Unsupported activation function: {act_fn}")
        if not 0 <= float(dropout_rate) < 1:
            raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}.")
        if len(filters) == 0:
            raise ValueError("At least one convolutional layer is required.")
        if len(filters_fc) == 0:
            raise ValueError("At least one fully connected/fcn layer is required.")
        _require_same_len(
            "Convolutional layer parameters",
            filters=filters,
            kernel_size_xy=kernel_size_xy,
            kernel_size_z=kernel_size_z,
            strides_xy=strides_xy,
            strides_z=strides_z,
            padding=padding)
        if self.fcn:
            _require_same_len(
                "FCN layer parameters",
                filters_fc=filters_fc,
                kernel_size_xy_fc=kernel_size_xy_fc,
                kernel_size_z_fc=kernel_size_z_fc,
                strides_xy_fc=strides_xy_fc,
                strides_z_fc=strides_z_fc,
                padding_fc=padding_fc)

        self.register_buffer(
            "input_mean",
            torch.tensor(self.channels_in_mean, dtype=torch.float32).view(1, self.num_channels_in, 1, 1, 1))
        self.register_buffer(
            "input_std",
            torch.tensor(self.channels_in_std, dtype=torch.float32).view(1, self.num_channels_in, 1, 1, 1))
        self.register_buffer(
            "output_scale",
            torch.tensor(self.channels_out_scale, dtype=torch.float32))

        convs = []
        in_channels = self.num_channels_in
        for out_channels, kxy, kz, sxy, sz, pad in zip(
                filters, kernel_size_xy, kernel_size_z, strides_xy, strides_z, padding):
            convs.append(KerasLikeConv3d(
                in_channels=in_channels,
                out_channels=int(out_channels),
                kernel_size_xyz=(int(kxy), int(kxy), int(kz)),
                stride_xyz=(int(sxy), int(sxy), int(sz)),
                padding=pad))
            in_channels = int(out_channels)
        self.convs = nn.ModuleList(convs)

        self.dropout = MCDropout(dropout_rate, mc_dropout=mc_dropout, num_cpy=mc_dropout_samples) \
            if use_dropout else None
        self.split_mc = SplitMC(mc_dropout=mc_dropout, num_cpy=mc_dropout_samples) \
            if use_dropout else None

        if self.fcn:
            fc_convs = []
            in_channels_fc = in_channels
            for out_channels, kxy, kz, sxy, sz, pad in zip(
                    filters_fc, kernel_size_xy_fc, kernel_size_z_fc, strides_xy_fc, strides_z_fc, padding_fc):
                fc_convs.append(KerasLikeConv3d(
                    in_channels=in_channels_fc,
                    out_channels=int(out_channels),
                    kernel_size_xyz=(int(kxy), int(kxy), int(kz)),
                    stride_xyz=(int(sxy), int(sxy), int(sz)),
                    padding=pad))
                in_channels_fc = int(out_channels)
            self.fc_convs = nn.ModuleList(fc_convs)
            self.final_conv = KerasLikeConv3d(
                in_channels=in_channels_fc,
                out_channels=int(num_channels_out),
                kernel_size_xyz=(1, 1, 1),
                stride_xyz=(1, 1, 1),
                padding="VALID")
            self.fcs = nn.ModuleList()
            self.final_fc = None
        else:
            self.fc_convs = nn.ModuleList()
            self.final_conv = None
            fcs = []
            in_features = None
            for out_features in filters_fc:
                fcs.append(nn.LazyLinear(int(out_features)) if in_features is None
                           else nn.Linear(in_features, int(out_features)))
                in_features = int(out_features)
            self.fcs = nn.ModuleList(fcs)
            self.final_fc = nn.Linear(in_features, int(num_channels_out))

    def _activate(self, x):
        if self.act_fn == "elu":
            return F.elu(x)
        if self.act_fn == "relu":
            return F.relu(x)
        raise ValueError(f"Unsupported activation function: {self.act_fn}")

    def _normalize(self, x):
        # Public input: NDHWC / (batch, x, y, z, channels)
        if x.ndim != 5:
            raise ValueError(f"Expected 5D NDHWC input, got shape {tuple(x.shape)}")
        if x.shape[-1] != self.num_channels_in:
            raise ValueError(f"Expected {self.num_channels_in} input channel(s), got {x.shape[-1]}.")
        x = x.to(dtype=torch.float32)
        x = x.permute(0, 4, 3, 1, 2).contiguous()
        return (x - self.input_mean) / self.input_std

    def forward(self, x, training: bool = False):
        x = self._normalize(x)
        for conv in self.convs:
            x = self._activate(conv(x))

        if self.dropout is not None:
            x = self.dropout(x, training=training)

        if self.fcn:
            for conv in self.fc_convs:
                x = self._activate(conv(x))
            x = self.final_conv(x)
            if not training:
                x = x / self.output_scale.view(1, -1, 1, 1, 1)
            if self.split_mc is not None:
                x = self.split_mc(x, training=training)
            # Convert NCDHW back to NDHWC before optional squeeze.
            x = x.permute(0, 3, 4, 2, 1).contiguous()
            if self.flatten_fcn_output:
                x = x.squeeze(dim=1).squeeze(dim=1).squeeze(dim=1)
            return x

        # Match Keras Flatten on channels-last tensors.
        x = x.permute(0, 3, 4, 2, 1).contiguous().reshape(x.shape[0], -1)
        for fc in self.fcs:
            x = self._activate(fc(x))
        x = self.final_fc(x)

        if not training:
            x = x / self.output_scale.view(1, -1)
        if self.split_mc is not None:
            x = self.split_mc(x, training=training)
        return x

    def predict_numpy(self, input_array: np.ndarray, device: Optional[torch.device] = None):
        self.eval()
        with torch.inference_mode():
            if not isinstance(input_array, np.ndarray):
                input_array = np.asarray(input_array)
            if input_array.ndim != 5:
                raise ValueError(f"Expected 5D NDHWC input, got shape {input_array.shape}.")
            if input_array.shape[-1] != self.num_channels_in:
                raise ValueError(
                    f"Expected {self.num_channels_in} input channel(s), got {input_array.shape[-1]}.")
            if not np.issubdtype(input_array.dtype, np.number):
                raise TypeError(f"Expected a numeric input array, got dtype {input_array.dtype}.")
            needs_copy = (
                not input_array.flags.writeable
                or not input_array.flags.c_contiguous
                or any(stride < 0 for stride in input_array.strides))
            if needs_copy:
                input_array = np.array(input_array, copy=True, order="C")
            tensor = torch.from_numpy(input_array)
            if device is not None:
                tensor = tensor.to(device)
            output = self(tensor, training=False)
            return output.detach().cpu().numpy()

    def build_for_input(self, fov_xy: int, fov_z: int):
        if self.fcn:
            return
        dummy = torch.zeros((1, int(fov_xy), int(fov_xy), int(fov_z), self.num_channels_in), dtype=torch.uint8)
        with torch.no_grad():
            self(dummy, training=False)


def load_tf_npz_weights(model: RoboEMTorch, npz_path: str):
    """Load raw TensorFlow checkpoint variables saved as an npz archive."""
    state = model.state_dict()

    def as_tensor(array, axes=None):
        if axes is not None:
            array = np.transpose(array, axes)
        return torch.from_numpy(np.ascontiguousarray(array))

    with np.load(npz_path) as weights:
        expected_keys = []
        for idx, conv in enumerate(model.convs, start=1):
            prefix = f"conv{idx}_3d_{conv.kernel_size_xyz[0]}x{conv.kernel_size_xyz[1]}x{conv.kernel_size_xyz[2]}_str_{conv.stride_xyz[0]}x{conv.stride_xyz[1]}x{conv.stride_xyz[2]}//"
            expected_keys.extend([prefix + "kernel", prefix + "bias"])
        if model.fcn:
            raise NotImplementedError("Loading FCN checkpoints from TF npz is not implemented yet.")
        for idx in range(1, len(model.fcs) + 1):
            expected_keys.extend([f"fc{idx}//kernel", f"fc{idx}//bias"])
        expected_keys.extend(["final_fc//kernel", "final_fc//bias"])
        missing_keys = [key for key in expected_keys if key not in weights.files]
        if missing_keys:
            raise KeyError(f"Missing TensorFlow variable(s) in {npz_path}: {missing_keys}")

        for idx, conv in enumerate(model.convs, start=1):
            prefix = f"conv{idx}_3d_{conv.kernel_size_xyz[0]}x{conv.kernel_size_xyz[1]}x{conv.kernel_size_xyz[2]}_str_{conv.stride_xyz[0]}x{conv.stride_xyz[1]}x{conv.stride_xyz[2]}//"
            state[f"convs.{idx - 1}.conv.weight"] = as_tensor(weights[prefix + "kernel"], axes=(4, 3, 2, 0, 1))
            state[f"convs.{idx - 1}.conv.bias"] = as_tensor(weights[prefix + "bias"])

        for idx in range(1, len(model.fcs) + 1):
            state[f"fcs.{idx - 1}.weight"] = as_tensor(weights[f"fc{idx}//kernel"], axes=(1, 0))
            state[f"fcs.{idx - 1}.bias"] = as_tensor(weights[f"fc{idx}//bias"])

        state["final_fc.weight"] = as_tensor(weights["final_fc//kernel"], axes=(1, 0))
        state["final_fc.bias"] = as_tensor(weights["final_fc//bias"])
    model.load_state_dict(state)
    return model


def load_torch_checkpoint(model: RoboEMTorch, checkpoint_path: str, map_location="cpu"):
    try:
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    return checkpoint
