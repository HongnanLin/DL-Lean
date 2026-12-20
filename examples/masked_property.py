"""Run with property-check --trusted-file examples/masked_property.py --require-mask."""
import torch

property_options={"prefix": (2,), "suffix": (4,)}


def reference(x, mask):
    return torch.where(mask, 2*x, 0.)


def candidate(x, mask):
    active = x.masked_fill(~mask, 0.)
    return active+active


def native(x, mask):
    return x.masked_fill(~mask, 0.)


def disabled(x, mask):
    return torch.where(mask, x, torch.zeros_like(x))
