"""CPU differential test of bounded kernel replay versus PyTorch float64 autograd."""

from pathlib import Path
import json
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from atlas_dl_lean import checks_l1_l2 as l1, evidence as ev, native_cases


def cases(d):
    return {
        "silu": ("x", "    return x/(1 + np.exp(-x))", [(3, d)], F.silu),
        "layernorm": (
            "x",
            "    z = x - x.mean(axis=-1, keepdims=True)\n"
            "    v = np.mean(z*z, axis=-1, keepdims=True)\n"
            "    return z / np.sqrt(v+0.00001)",
            [(3, d)],
            lambda x: F.layer_norm(x, (d,)),
        ),
        "linear": ("x,w,b", "    return x @ w.T + b", [(2, d), (3, d), (3,)], F.linear),
        "attention": (
            "q,k,v",
            "    z = np.matmul(q, k.T)/np.sqrt(q.shape[1])\n"
            "    e = np.exp(z-z.max(axis=1, keepdims=True))\n"
            "    return (e/np.sum(e,axis=1,keepdims=True)) @ v",
            [(2, d), (3, d), (3, 2)],
            lambda q, k, v: F.scaled_dot_product_attention(q, k, v),
        ),
        "masked": ("x", "    return x[:,1:]", [(2, d)], lambda x: x[:, 1:]),
        "bivariate": (
            "x,y",
            "    return (np.sin(x)*np.cos(y)+np.cos(x)*np.sin(y)).sum(1)",
            [(3, d), (3, d)],
            lambda x, y: (x + y).sin().sum(1),
        ),
    }


def verify(folder):
    torch.set_num_threads(1)
    rng = np.random.default_rng(800972)
    max_forward = max_backward = 0.0
    calls = grad_checks = tensors = 0
    for width in (3, 4, 7, 8):
        for name, (args, expr, shapes, oracle) in cases(width).items():
            path = folder / (name + ".py")
            path.write_text("import numpy as np\ndef kernel(" + args + "):\n" + expr + "\n")
            fn = native_cases.kernel(path, "kernel")
            spec = dict(function="kernel", shapes=shapes)
            if name == "masked":
                spec.update(masked_indices=[0])
            ev.atomic(folder / "grad.json", spec)
            report = ev.recompute("grad_check", [folder / "grad.json", path])
            if report["status"] != "pass" or len(report["inputs"]) != len(shapes):
                raise ValueError((name, width, report))
            for magnitude in (0.01, 0.7, 3.0):
                arrays = [rng.standard_normal(s) * magnitude for s in shapes]
                args_t = [
                    torch.tensor(x, dtype=torch.float64, device="cpu", requires_grad=True)
                    for x in arrays
                ]
                if magnitude == 0.7:
                    if not torch.autograd.gradcheck(oracle, tuple(args_t), atol=1e-5, rtol=1e-4):
                        raise ValueError("PyTorch gradcheck failed")
                    grad_checks += 1
                actual = fn(*arrays)
                expected = oracle(*args_t)
                ref = expected.detach().numpy()
                np.testing.assert_allclose(actual, ref, atol=1e-11, rtol=1e-10)
                max_forward = max(max_forward, float(np.max(abs(actual - ref))))
                direction = rng.standard_normal(ref.shape)
                truth = torch.autograd.grad(expected, args_t, torch.from_numpy(direction))
                observed = l1._numpy_fd_grad(fn, arrays, direction)
                for a, b in zip(observed, truth, strict=True):
                    np.testing.assert_allclose(a, b.numpy(), atol=1e-5, rtol=1e-4)
                    max_backward = max(max_backward, float(np.max(abs(a - b.numpy()))))
                    tensors += 1
                calls += 1
    return dict(
        status="pass",
        torch=str(torch.__version__),
        numpy=np.__version__,
        device="cpu",
        operations=sorted(cases(4)),
        forward_trials=calls,
        gradcheck_trials=grad_checks,
        vjp_tensors=tensors,
        forward_abs_max=max_forward,
        vjp_abs_max=max_backward,
        vjp_atol=1e-5,
        vjp_rtol=1e-4,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(verify(Path(tmp)), indent=2))
