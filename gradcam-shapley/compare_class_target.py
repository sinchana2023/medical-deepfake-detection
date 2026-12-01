"""Compare Grad-CAM and ShapleyCAM on this project's target pattern.

The checkpoint heatmaps in this repository still come from src/gradcam.py.
This script does not replace them. It calls pytorch-grad-cam on the same
geometry: one logit, and a hook on the last block, whose activation has
already run, followed by pooling, dropout, and a linear layer.

The warning quoted in the class writeup is the patch in
https://github.com/jacobgil/pytorch-grad-cam/pull/619
The released package does not warn yet. Point PYTHONPATH at that checkout
to see warned=True.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch_grad_cam import GradCAM, ShapleyCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
except ImportError as exc:
    raise SystemExit(
        "pytorch-grad-cam is not installed. Install grad-cam, or run with "
        "PYTHONPATH set to a checkout of "
        "https://github.com/jacobgil/pytorch-grad-cam/pull/619"
    ) from exc


def _fixed_input() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.rand(1, 3, 8, 8, generator=generator)


def _assign_fixed_conv_and_linear(conv: nn.Conv2d, linear: nn.Linear) -> None:
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        conv.weight.copy_(torch.randn(conv.weight.shape, generator=generator) * 0.2)
        conv.bias.fill_(1.25)
        linear.weight.copy_(torch.randn(linear.weight.shape, generator=generator) * 0.2)
        linear.bias.zero_()


class _DownstreamActivationNet(nn.Module):
    """Hook conv. The activation still sits between that layer and the score."""

    def __init__(self, activation: str):
        super().__init__()
        self.activation = activation
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 2)
        _assign_fixed_conv_and_linear(self.conv, self.fc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        if self.activation == "silu":
            features = F.silu(features)
        else:
            raise ValueError(self.activation)
        return self.fc(self.pool(features).flatten(1))


class _LastBlock(nn.Module):
    def __init__(self, activation: str):
        super().__init__()
        self.activation = activation
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        if self.activation == "relu":
            return F.relu(features)
        if self.activation == "silu":
            return F.silu(features)
        raise ValueError(self.activation)


class _LastBlockThenLinearHead(nn.Module):
    """Hook block. Pooling, dropout, and one linear logit follow it.

    That is the class target: layer4[-1] or features[-1], then a linear head.
    """

    def __init__(self, activation: str):
        super().__init__()
        self.block = _LastBlock(activation)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(4, 1)
        _assign_fixed_conv_and_linear(self.block.conv, self.fc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.block(x)).flatten(1)
        return self.fc(self.dropout(features))


def _weights(model: nn.Module, layer: nn.Module, cam_cls):
    captured = {}
    original = cam_cls.get_cam_weights

    def wrapped(self, input_tensor, target_layer, target_category, activations, grads):
        if cam_cls is ShapleyCAM:
            hvp = torch.autograd.grad(
                outputs=grads,
                inputs=activations,
                grad_outputs=activations,
                retain_graph=True,
                allow_unused=True,
            )[0]
            captured["hvp"] = None if hvp is None else hvp.detach().cpu().clone()
        weights = original(
            self, input_tensor, target_layer, target_category, activations, grads
        )
        captured["weights"] = torch.tensor(weights)
        return weights

    cam_cls.get_cam_weights = wrapped
    try:
        model.eval()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with cam_cls(model, [layer]) as cam:
                cam(input_tensor=_fixed_input(), targets=[ClassifierOutputTarget(0)])
        captured["warned"] = any(
            "second-order term is absent" in str(item.message) for item in caught
        )
    finally:
        cam_cls.get_cam_weights = original
    return captured


def _report(title: str, factory, layer_name: str) -> None:
    grad_model = factory()
    grad = _weights(grad_model, getattr(grad_model, layer_name), GradCAM)
    shapley_model = factory()
    shapley = _weights(shapley_model, getattr(shapley_model, layer_name), ShapleyCAM)
    gap = (shapley["weights"] - grad["weights"]).abs().max().item()
    hvp = shapley["hvp"]
    hvp_max = None if hvp is None else hvp.abs().max().item()
    print(f"{title}: max|HVP|={hvp_max} weight_gap={gap:.3e} warned={shapley['warned']}")


def main() -> None:
    torch.manual_seed(0)
    _report("SiLU after the hooked conv", lambda: _DownstreamActivationNet("silu"), "conv")
    _report(
        "SiLU inside the hooked block, then one linear logit",
        lambda: _LastBlockThenLinearHead("silu"),
        "block",
    )
    _report(
        "ReLU inside the hooked block, then one linear logit",
        lambda: _LastBlockThenLinearHead("relu"),
        "block",
    )


if __name__ == "__main__":
    main()
