"""Layer 1 & Layer 2 Deterministic Verifiers for Deep Learning Code.

Layer 1 (Tensor Contracts, Autograd Information-Flow Proofs & TRAINCHECK):
  - `grad_check`: tests for gradient leakage across masked inputs (`||dY/dX_masked|| < tol`),
    non-zero gradient flow into attributed intermediate layers, and finite/non-negative invariants.
  - `eq_check`: multi-scale random-tensor differential test between a paper reference formula
    and the actual implementation (forward + backward).
  - `traincheck`: early-step (first 3-5 iterations) silent-bug invariant verification
    (TRAINCHECK 2025): non-zero trainable updates, zero frozen drift, finite grad norms,
    healthy regularizer-to-main-loss ratio.

Layer 2 (Metamorphic Testing, Placebo Confounder Oracle & Grader Mutation Testing):
  - `metamorphic_check`: off-switch identity, batch/merge invariance, cross-table controller
    identity, and the Placebo/Negative-Control confounder killer.
  - `eval_mutate`: feeds 8 adversarial poison inputs into an answer parser / scorer to expose
    case sensitivity, empty-string false positives, repetition loopholes, and empty-alias bugs;
    plus a static scanner for scalar-EOS bugs on multi-EOS models & SSH tail deadlocks.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
from .documents import loads
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable


def _load_callable(spec: str) -> Callable[..., Any]:
    """Load `path/to/file.py:func_name` or `pkg.mod:func_name`."""
    if ":" not in spec:
        raise ValueError(f"Callable spec must be '<module_or_file>:<attr>', got: {spec}")
    mod_part, attr = spec.rsplit(":", 1)
    p = Path(mod_part)
    if p.suffix == ".py" or "/" in mod_part:
        if not p.is_file():
            raise FileNotFoundError(f"Python file not found: {p}")
        mod_name = f"_atlas_dl_lean_dyn_{abs(hash(str(p.resolve())))}"
        mspec = importlib.util.spec_from_file_location(mod_name, str(p.resolve()))
        if mspec is None or mspec.loader is None:
            raise ImportError(f"Cannot load spec from {p}")
        mod = importlib.util.module_from_spec(mspec)
        sys.modules[mod_name] = mod
        mspec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_part)
    fn = getattr(mod, attr)
    if not callable(fn):
        raise TypeError(f"{spec} is not callable")
    return fn


def _try_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except ImportError:
        return None


def _numpy_output(raw):
    import numpy as np

    output = np.asarray(raw)
    if output.dtype.kind not in "biuf":
        raise ValueError("expected real numeric tensor output")
    return output.astype(np.float64, copy=False)


def _numpy_fd_grad(fn: Callable[..., Any], xs: list[Any], w: Any, eps: float = 1e-6) -> list[Any]:
    import numpy as np

    grads = []
    for idx, arr in enumerate(xs):
        g = np.zeros_like(arr, dtype=np.float64)
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            mi = it.multi_index
            orig = arr[mi]
            try:
                arr[mi] = orig + eps
                y_pos = _numpy_output(fn(*xs)).copy()
                arr[mi] = orig - eps
                y_neg = _numpy_output(fn(*xs)).copy()
            finally:
                arr[mi] = orig
            if not (y_pos.shape == y_neg.shape == np.shape(w)):
                raise ValueError("output shape changed under finite differences")
            if np.isfinite(y_pos).all() and np.isfinite(y_neg).all():
                g[mi] = float(np.sum((y_pos - y_neg) * w) / (2.0 * eps))
            else:
                g[mi] = np.nan
            it.iternext()
        grads.append(g)
    return grads


def _backend(name):
    if name not in ("auto", "numpy", "torch"):
        raise ValueError("invalid tensor backend")
    torch = None if name == "numpy" else _try_import_torch()
    if name == "torch" and torch is None:
        raise ValueError("PyTorch unavailable, install the torch extra")
    return torch


def _alternate_shapes(shapes):
    """Keep shared contracting dimensions aligned when changing the first input width."""
    width = shapes[0][-1]
    return [[n + 1 if n == width else n for n in s] for s in shapes]


def run_eq_check(
    ref_spec,
    impl_spec,
    *,
    shapes,
    n_trials=32,
    atol=1e-5,
    rtol=1e-4,
    check_grad=True,
    seed=2026,
    shape_cases=(),
    fixed_reason="",
    backend="auto",
):
    """Differential tests, not a proof for all shapes. Also test opposite parity by default."""
    if n_trials < 2:
        raise ValueError("need at least two trials")
    if not shapes or not all(s and all(type(n) is int and n > 0 for n in s) for s in shapes):
        raise ValueError("invalid input shapes")
    cases = [shapes, *shape_cases]
    if not fixed_reason.strip():
        neighbor = _alternate_shapes(shapes)
        if neighbor not in cases:
            cases.append(neighbor)
    results = []
    ref = ref_spec if callable(ref_spec) else _load_callable(ref_spec)
    impl = impl_spec if callable(impl_spec) else _load_callable(impl_spec)
    for offset, case in enumerate(cases):
        if len(case) != len(shapes):
            raise ValueError("inconsistent input arity across shape cases")
        try:
            result = _eq_one(
                ref,
                impl,
                shapes=case,
                n_trials=n_trials,
                atol=atol,
                rtol=rtol,
                check_grad=check_grad,
                seed=seed + offset,
                backend=backend,
            )
        except (RuntimeError, ValueError, TypeError, IndexError, ArithmeticError) as exc:
            raise ValueError(f"shape case {case}: {exc}") from exc
        results.append(dict(result, shapes=case, seed=seed + offset))
    failures = [f"{r['shapes']}: {s}" for r in results for s in r["failures"]]
    warnings = [s for r in results for s in r["warnings"]]
    report = dict(
        results[0],
        cases=results,
        fixed_reason=fixed_reason,
        failures=failures,
        warnings=warnings,
        gradient_pairs=sum(r["gradient_pairs"] for r in results),
        status="fail" if failures else ("warn" if warnings else "pass"),
    )
    for k in ("max_fwd_abs_err", "max_fwd_rel_err", "max_grad_abs_err"):
        report[k] = max((r[k] for r in results if r[k] is not None), default=None)
    return report


def _eq_one(
    ref_spec: str,
    impl_spec: str,
    *,
    shapes: list[list[int]],
    n_trials: int = 32,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    check_grad: bool = True,
    seed: int = 2026,
    backend: str = "auto",
) -> dict[str, Any]:
    """One declared shape family."""
    torch = _backend(backend)
    if (
        n_trials < 2
        or not shapes
        or not all(sh and all(type(n) is int and n > 0 for n in sh) for sh in shapes)
        or not all(math.isfinite(x) and x >= 0 for x in (atol, rtol))
    ):
        raise ValueError("require valid tolerances, shapes and random plus zero trials")
    ref_fn, impl_fn = ref_spec, impl_spec
    scales = [1e-3, 1e-1, 1.0, 10.0, 100.0]
    max_fwd_abs = 0.0
    max_fwd_rel = 0.0
    max_grad_abs = 0.0
    grad_pairs = 0
    failures: list[str] = []

    if torch is not None:
        gen = torch.Generator().manual_seed(seed)
        for trial in range(n_trials):
            scale = scales[trial % len(scales)]
            xs_ref, xs_impl = [], []
            for sh in shapes:
                t = (
                    torch.zeros(sh, dtype=torch.float64)
                    if trial == n_trials - 1
                    else torch.randn(sh, generator=gen, dtype=torch.float64) * scale
                )
                xs_ref.append(t.clone().detach().requires_grad_(check_grad))
                xs_impl.append(t.clone().detach().requires_grad_(check_grad))
            y_ref = ref_fn(*xs_ref)
            y_impl = impl_fn(*xs_impl)
            if not isinstance(y_ref, torch.Tensor) or not isinstance(y_impl, torch.Tensor):
                failures.append(
                    f"trial {trial}: non-tensor output ({type(y_ref).__name__} vs {type(y_impl).__name__})"
                )
                break
            if tuple(y_ref.shape) != tuple(y_impl.shape):
                failures.append(
                    f"trial {trial}: shape mismatch {tuple(y_ref.shape)} vs {tuple(y_impl.shape)}"
                )
                break
            if y_ref.is_complex() or y_impl.is_complex():
                raise ValueError("expected real numeric tensor output")
            if check_grad and y_ref.requires_grad != y_impl.requires_grad:
                failures.append(f"trial {trial}: detached output or gradient connectivity differs")
                break
            if (
                not y_ref.numel()
                or not torch.isfinite(y_ref).all()
                or not torch.isfinite(y_impl).all()
            ):
                failures.append(
                    f"trial {trial} (scale={scale}): empty or nonfinite reference/implementation output"
                )
                break
            diff = (y_ref.double() - y_impl.double()).abs()
            abs_err = float(diff.max().item()) if diff.numel() else 0.0
            denom = float(y_ref.double().abs().max().item()) if y_ref.numel() else 1.0
            rel_err = abs_err / max(denom, 1e-12)
            max_fwd_abs = max(max_fwd_abs, abs_err)
            max_fwd_rel = max(max_fwd_rel, rel_err)
            if not torch.allclose(y_impl.double(), y_ref.double(), rtol=rtol, atol=atol):
                failures.append(
                    f"trial {trial} (scale={scale}): forward mismatch abs={abs_err:.3e}, rel={rel_err:.3e} > tol"
                )
                if len(failures) >= 5:
                    break
            if check_grad and y_ref.requires_grad:
                w = torch.randn(y_ref.shape, generator=gen, dtype=torch.float64)
                (y_ref.double() * w).sum().backward()
                (y_impl.double() * w).sum().backward()
                for idx, (tr, ti) in enumerate(zip(xs_ref, xs_impl)):
                    if (tr.grad is None) != (ti.grad is None):
                        failures.append(
                            f"trial {trial} input[{idx}]: gradient connectivity differs"
                        )
                        break
                    if tr.grad is not None and ti.grad is not None:
                        grad_pairs += 1
                        if not torch.isfinite(tr.grad).all() or not torch.isfinite(ti.grad).all():
                            failures.append(f"trial {trial}: nonfinite gradient")
                            break
                        gdiff = float((tr.grad.double() - ti.grad.double()).abs().max().item())
                        max_grad_abs = max(max_grad_abs, gdiff)
                        if not torch.allclose(
                            ti.grad.double(), tr.grad.double(), rtol=rtol, atol=atol
                        ):
                            failures.append(
                                f"trial {trial} input[{idx}] (scale={scale}): grad mismatch abs={gdiff:.3e}"
                            )
                            break
                if len(failures) >= 5:
                    break
        backend = "torch"
    else:
        import numpy as np

        rng = np.random.default_rng(seed)
        for trial in range(n_trials):
            scale = scales[trial % len(scales)]
            xs_r = [
                np.zeros(sh, dtype=np.float64)
                if trial == n_trials - 1
                else rng.standard_normal(sh) * scale
                for sh in shapes
            ]
            xs_i = [a.copy() for a in xs_r]
            y_ref = _numpy_output(ref_fn(*xs_r))
            y_impl = _numpy_output(impl_fn(*xs_i))
            if y_ref.shape != y_impl.shape:
                failures.append(f"trial {trial}: shape mismatch {y_ref.shape} vs {y_impl.shape}")
                break
            if not y_ref.size or not np.isfinite(y_ref).all() or not np.isfinite(y_impl).all():
                failures.append(
                    f"trial {trial} (scale={scale}): empty or nonfinite reference/implementation output"
                )
                break
            abs_err = float(np.max(np.abs(y_ref - y_impl))) if y_ref.size else 0.0
            denom = float(np.max(np.abs(y_ref))) if y_ref.size else 1.0
            rel_err = abs_err / max(denom, 1e-12)
            max_fwd_abs = max(max_fwd_abs, abs_err)
            max_fwd_rel = max(max_fwd_rel, rel_err)
            if not np.allclose(y_impl, y_ref, rtol=rtol, atol=atol):
                failures.append(
                    f"trial {trial} (scale={scale}): forward mismatch abs={abs_err:.3e}, rel={rel_err:.3e} > tol"
                )
                if len(failures) >= 5:
                    break
            if check_grad and trial < 4 and sum(a.size for a in xs_r) <= 128:
                w = rng.standard_normal(y_ref.shape)
                gr = _numpy_fd_grad(ref_fn, [a.copy() for a in xs_r], w)
                gi = _numpy_fd_grad(impl_fn, [a.copy() for a in xs_i], w)
                for idx, (a, b) in enumerate(zip(gr, gi)):
                    grad_pairs += 1
                    if not np.isfinite(a).all() or not np.isfinite(b).all():
                        failures.append(f"trial {trial}: nonfinite gradient")
                        break
                    gdiff = float(np.max(np.abs(a - b))) if a.size else 0.0
                    max_grad_abs = max(max_grad_abs, gdiff)
                    if not np.allclose(b, a, rtol=rtol, atol=max(atol, 1e-4)):
                        failures.append(
                            f"trial {trial} input[{idx}] (scale={scale}): finite-diff grad mismatch abs={gdiff:.3e}"
                        )
                        break
        backend = "numpy_fd"

    return {
        "check": "eq_check",
        "backend": backend,
        "gradient_pairs": grad_pairs,
        "status": "fail" if failures else ("warn" if check_grad and not grad_pairs else "pass"),
        "warnings": ["requested gradient comparison was not exercised"]
        if check_grad and not grad_pairs
        else [],
        "trials": n_trials,
        "max_fwd_abs_err": max_fwd_abs,
        "max_fwd_rel_err": max_fwd_rel,
        "max_grad_abs_err": max_grad_abs if grad_pairs else None,
        "failures": failures,
    }


def run_grad_check(
    fn_spec: str,
    *,
    input_shape: list[int],
    masked_slices: list[int] | None = None,
    require_nonzero_input_grad: bool = True,
    require_nonnegative_output: bool = False,
    tol: float = 1e-6,
    seed: int = 2026,
    backend: str = "auto",
) -> dict[str, Any]:
    """Probe an input Jacobian with a fixed random projection."""
    torch = _backend(backend)
    if not input_shape or not all(type(n) is int and n > 0 for n in input_shape):
        raise ValueError("invalid gradient input shape")
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("invalid gradient tolerance")
    if masked_slices:
        width = input_shape[1 if len(input_shape) >= 2 else 0]
        if any(type(i) is not int or not 0 <= i < width for i in masked_slices):
            raise ValueError("invalid mask indices")
    fn = fn_spec if callable(fn_spec) else _load_callable(fn_spec)
    failures: list[str] = []
    leak_max = None
    grad_norm = None

    if torch is not None:
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(input_shape, generator=gen, dtype=torch.float64, requires_grad=True)
        y = fn(x)
        if not isinstance(y, torch.Tensor):
            return {
                "check": "grad_check",
                "status": "fail",
                "failures": [f"Expected Tensor, got {type(y).__name__}"],
            }
        if y.is_complex():
            raise ValueError("expected real numeric tensor output")
        if not y.numel() or not torch.isfinite(y).all():
            failures.append("NON_FINITE_OUTPUT: NaN or Inf detected")
        out_min = float(y.min().item()) if y.numel() else None
        out_max = float(y.max().item()) if y.numel() else None
        out_shape = list(y.shape)
        if require_nonnegative_output and out_min is not None and out_min < 0.0:
            failures.append(f"NEGATIVE_COORDINATE_OR_VALUE: min(output) = {out_min:.6g} < 0")
        if y.requires_grad:
            w = torch.randn(y.shape, generator=gen, dtype=torch.float64)
            g = torch.autograd.grad((y.double() * w).sum(), x, allow_unused=True)[0]
            if g is None:
                grad_norm = 0.0
                if require_nonzero_input_grad:
                    failures.append(
                        "SEVERED_BACKPROP: dL/dx is None (detached tensor broke gradient flow)"
                    )
            else:
                grad_norm = float(g.norm().item())
                if require_nonzero_input_grad and grad_norm <= tol:
                    failures.append(
                        f"VANISHING_OR_SEVERED_GRAD: ||dL/dx|| = {grad_norm:.3e} <= {tol}"
                    )
                if masked_slices:
                    dim_idx = 1 if g.ndim >= 2 else 0
                    masked_g = g.index_select(
                        dim_idx, torch.tensor(masked_slices, dtype=torch.long)
                    )
                    leak_max = float(masked_g.abs().max().item())
                    if leak_max > tol:
                        failures.append(
                            f"MASK_INFORMATION_LEAK: ||dY/dX_masked||_inf = {leak_max:.3e} > {tol} at {masked_slices[:10]}"
                        )
        elif require_nonzero_input_grad:
            failures.append("SEVERED_BACKPROP: output has requires_grad=False")
        backend = "torch"
    else:
        import numpy as np

        rng = np.random.default_rng(seed)
        x = rng.standard_normal(input_shape)
        y = _numpy_output(fn(x.copy()))
        if not y.size or not np.isfinite(y).all():
            failures.append("NON_FINITE_OUTPUT: NaN or Inf detected")
        out_min = float(np.min(y)) if y.size else None
        out_max = float(np.max(y)) if y.size else None
        out_shape = list(y.shape)
        if require_nonnegative_output and out_min is not None and out_min < 0.0:
            failures.append(f"NEGATIVE_COORDINATE_OR_VALUE: min(output) = {out_min:.6g} < 0")
        w = rng.standard_normal(y.shape)
        g = _numpy_fd_grad(fn, [x.copy()], w)[0]
        grad_norm = float(np.linalg.norm(g))
        if require_nonzero_input_grad and grad_norm <= tol:
            failures.append(f"SEVERED_BACKPROP: ||dL/dx|| = {grad_norm:.3e} <= {tol}")
        if masked_slices:
            dim_idx = 1 if g.ndim >= 2 else 0
            masked_g = np.take(g, masked_slices, axis=dim_idx)
            leak_max = float(np.max(np.abs(masked_g)))
            if leak_max > tol:
                failures.append(
                    f"MASK_INFORMATION_LEAK: ||dY/dX_masked||_inf = {leak_max:.3e} > {tol} at {masked_slices[:10]}"
                )
        backend = "numpy_fd"

    if (
        not all(math.isfinite(x) for x in (grad_norm, leak_max, out_min, out_max) if x is not None)
        or out_min is None
    ):
        failures.append("NONFINITE_OR_EMPTY_OUTPUT_OR_GRADIENT")

    def finite(v):
        return v if v is None or math.isfinite(v) else None

    return {
        "check": "grad_check",
        "backend": backend,
        "status": "pass" if not failures else "fail",
        "output_shape": out_shape,
        "output_min": finite(out_min),
        "output_max": finite(out_max),
        "input_grad_norm": finite(grad_norm),
        "masked_grad_leak_max": finite(leak_max),
        "failures": failures,
    }


def run_traincheck(spec_path: Path) -> dict[str, Any]:
    """Certify a finite early trajectory. A scalar snapshot can diagnose, never certify."""
    doc = loads(spec_path.read_bytes())
    if not isinstance(doc, dict):
        raise ValueError("expected a training JSON object")
    steps = doc.get("steps")
    if steps is None:
        out = _train_step(doc)
        if out["status"] == "pass":
            out["status"] = "warn"
        out.setdefault("warnings", []).append("snapshot only; provide steps 1..3 or longer")
        return out
    if not isinstance(steps, list) or len(steps) < 3:
        raise ValueError("need at least three consecutive optimizer steps")
    required = {
        "step",
        "trainable_params_changed_count",
        "frozen_params_max_delta",
        "grad_norm",
        "main_loss",
    }
    failures, warnings = [], []
    observed = {
        k
        for k in (
            "reg_loss",
            "adapter_activation_norm_ratio",
            "intervention_trigger_rate",
            "missing_grad_count",
            "trainable_count",
        )
        if any(isinstance(row, dict) and k in row for row in steps)
    }
    indexed = doc.get("schema") == "atlas.optimizer-trace@1" or "collector" in doc
    active, updated = set(), set()
    if indexed:
        names = doc.get("trainable_names")
        if (
            doc.get("schema") != "atlas.optimizer-trace@1"
            or doc.get("collector") not in ("torch", "external")
            or not isinstance(names, list)
            or not names
            or not all(isinstance(k, str) and k.strip() for k in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "require a unique trainable parameter list and a supported trace collector"
            )
        observed.update(
            ("missing_grad_count", "trainable_count", "nonzero_grad_indices", "updated_indices")
        )
    for i, row in enumerate(steps, 1):
        if (
            not isinstance(row, dict)
            or not (required | observed) <= row.keys()
            or type(row["step"]) is not int
            or row["step"] != i
        ):
            raise ValueError(
                f"incomplete/out-of-order step {i}, need {sorted(required | observed)}"
            )
        result = _train_step(row)
        if indexed:
            for key, target in (("nonzero_grad_indices", active), ("updated_indices", updated)):
                indices = row[key]
                if (
                    not isinstance(indices, list)
                    or not all(type(j) is int and 0 <= j < len(names) for j in indices)
                    or len(set(indices)) != len(indices)
                ):
                    raise ValueError(f"step {i}: invalid or duplicate {key}")
                target.update(indices)
            if (
                row["trainable_count"] != len(names)
                or row["trainable_params_changed_count"] != len(row["updated_indices"])
                or bool(row["grad_norm"]) != bool(row["nonzero_grad_indices"])
            ):
                failures.append(f"step {i}: inconsistent gradient/update indices")
        if row.get("trainable_count") != steps[0].get("trainable_count"):
            failures.append(f"step {i}: trainable parameter set changed")
        failures.extend(f"step {i}: {x}" for x in result.get("failures", ()))
        warnings.extend(f"step {i}: {x}" for x in result.get("warnings", ()))
    if active - updated:
        failures.append(
            f"PARTIAL_OPTIMIZER: {len(active - updated)} tensors with nonzero gradients never updated"
        )
    return dict(
        check="traincheck",
        steps_checked=len(steps),
        failures=failures,
        warnings=warnings,
        parameter_observations=indexed,
        active_tensors=len(active) if indexed else None,
        updated_tensors=len(updated) if indexed else None,
        status="fail" if failures else ("warn" if warnings else "pass"),
    )


def _train_step(data):
    failures: list[str] = []
    warnings: list[str] = []
    if (
        "trainable_params_changed_count" in data
        and type(data["trainable_params_changed_count"]) is not int
        or "allow_sparse_trigger" in data
        and type(data["allow_sparse_trigger"]) is not bool
    ):
        raise ValueError("invalid update count or sparse-trigger flag")
    for k in (
        "trainable_params_changed_count",
        "frozen_params_max_delta",
        "grad_norm",
        "main_loss",
        "reg_loss",
        "intervention_trigger_rate",
        "adapter_activation_norm_ratio",
    ):
        if k in data and (type(data[k]) not in (float, int) or not math.isfinite(data[k])):
            return dict(check="traincheck", status="fail", failures=["invalid " + k])
    if "missing_grad_count" in data or "trainable_count" in data:
        total, missing = data.get("trainable_count"), data.get("missing_grad_count")
        if (
            type(total) is not int
            or total <= 0
            or type(missing) is not int
            or not 0 <= missing <= total
            or data.get("trainable_params_changed_count", 0) > total
        ):
            failures.append("INVALID_PARAMETER_COUNTS")
        elif missing:
            failures.append(
                f"DISCONNECTED_PARAMETERS: {missing} trainable tensors without gradients"
            )
    if "trainable_params_changed_count" not in data:
        warnings.append("unverified optimizer update count")
    if (
        data.get("frozen_params_max_delta", 0) < 0
        or data.get("adapter_activation_norm_ratio", 0) < 0
    ):
        failures.append("negative absolute change or norm ratio")
    if not 0 <= data.get("intervention_trigger_rate", 0) <= 1:
        failures.append("invalid trigger probability")
    if data.get("trainable_params_changed_count", 1) <= 0:
        failures.append("DEAD_OPTIMIZER: 0 trainable parameters changed after optimizer.step()")
    if float(data.get("frozen_params_max_delta", 0.0)) > 1e-7:
        failures.append(
            f"FROZEN_WEIGHT_CORRUPTION: frozen max delta = {data['frozen_params_max_delta']}"
        )
    gn = data.get("grad_norm")
    if gn is None or not math.isfinite(float(gn)) or float(gn) <= 0.0:
        failures.append(f"INVALID_GRAD_NORM: grad_norm={gn} (zero, NaN, or Inf)")

    main_loss = data.get("main_loss")
    reg_loss = data.get("reg_loss")
    ratio = None
    if main_loss is not None and reg_loss is not None and float(main_loss) > 0:
        ratio = float(reg_loss) / float(main_loss)
        if ratio < 0.01:
            failures.append(
                f"REGULARIZER_DILUTED_NOOP: reg_loss/main_loss = {ratio:.4f} < 0.01 "
                f"(reg={reg_loss}, main={main_loss}; e.g. broken 1/L Fisher scaling or 1000x weak Frobenius penalty)"
            )
        elif ratio > 20.0:
            failures.append(
                f"REGULARIZER_EXPLOSION: reg_loss/main_loss = {ratio:.2f} > 20.0 "
                f"(e.g. unscaled InfLoRA/penalty drowning task loss)"
            )

    trig = data.get("intervention_trigger_rate")
    if trig is not None and float(trig) < 0.05 and not data.get("allow_sparse_trigger"):
        failures.append(
            f"SILENT_NOOP_INTERVENTION: intervention_trigger_rate = {float(trig) * 100:.2f}% < 5% "
            f"(e.g. RUDDER c=128 or decode-only SUB never firing on short answers)"
        )

    act_ratio = data.get("adapter_activation_norm_ratio")
    if act_ratio is not None and float(act_ratio) > 5.0:
        failures.append(
            f"ADAPTER_SCALE_INFLATION: ||A_t x|| ratio = {float(act_ratio):.2f}x > 5x "
            f"(e.g. missing 1/sqrt(d_in) scaling in InfLoRA)"
        )

    return {
        "check": "traincheck",
        "status": "fail" if failures else ("warn" if warnings else "pass"),
        "reg_to_main_ratio": round(ratio, 5) if ratio is not None else None,
        "failures": failures,
        "warnings": warnings,
    }


def run_metamorphic_check(spec_path: Path) -> dict[str, Any]:
    """Layer 2 Metamorphic Relations & Placebo Confounder Killer."""
    data = loads(spec_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    warnings: list[str] = []

    numeric = (
        "off_switch_max_diff",
        "batch_invariance_max_diff_pp",
        "merge_invariance_max_diff_pp",
    )
    if not (
        any(k in data for k in numeric)
        or data.get("placebo")
        or (data.get("table1_controller") and data.get("table2_controller"))
    ):
        return dict(check="metamorphic", status="fail", failures=["no control evidence"])
    for k in numeric + ("off_switch_tol", "batch_tol_pp", "merge_tol_pp"):
        if k in data and (
            type(data[k]) not in (float, int) or not math.isfinite(data[k]) or data[k] < 0
        ):
            return dict(check="metamorphic", status="fail", failures=["invalid " + k])
    if "placebo" in data and not isinstance(data["placebo"], dict):
        return dict(check="metamorphic", status="fail", failures=["invalid placebo"])
    off_diff = data.get("off_switch_max_diff")
    if off_diff is not None and float(off_diff) > float(data.get("off_switch_tol", 1e-5)):
        failures.append(f"OFF_SWITCH_NON_IDENTITY: method-off vs native diff = {off_diff}")

    bs_diff = data.get("batch_invariance_max_diff_pp")
    batch_limit = data.get("batch_tol_pp", 0.3)
    # Subtracting nearby fractional scores can add a few ulps at the pp boundary.
    if (
        bs_diff is not None
        and bs_diff > batch_limit
        and not math.isclose(bs_diff, batch_limit, rel_tol=1e-13, abs_tol=0.0)
    ):
        failures.append(f"BATCH_SIZE_SENSITIVITY: bs=1 vs bs=N drift = {bs_diff}pp > tolerance")

    merge_diff = data.get("merge_invariance_max_diff_pp")
    if merge_diff is not None and float(merge_diff) > float(data.get("merge_tol_pp", 0.3)):
        failures.append(f"MERGE_PIPELINE_ASYMMETRY: merged vs unmerged drift = {merge_diff}pp")

    c1 = data.get("table1_controller")
    c2 = data.get("table2_controller")
    if c1 and c2 and str(c1).strip() != str(c2).strip():
        failures.append(
            f"CROSS_TABLE_CONTROLLER_SWAP: Table 1 ran '{c1}' while Table 2 ran '{c2}' "
            f"(mutually incompatible controllers across headline & retention tables)"
        )

    # Check how much of the measured gain survives the placebo intervention.
    placebo = data.get("placebo")
    if isinstance(placebo, dict):
        ours_gain = float(placebo["ours_gain"])
        plac_gain = float(placebo["placebo_gain"])
        max_share = float(placebo.get("max_placebo_share", 0.25))
        if (
            not all(math.isfinite(x) for x in (ours_gain, plac_gain, max_share))
            or not 0 <= max_share <= 1
        ):
            failures.append("invalid placebo evidence")
        elif ours_gain <= 0:
            warnings.append("no positive gain for mechanism attribution")
        elif ours_gain > 0:
            share = plac_gain / ours_gain
            if share > max_share:
                failures.append(
                    f"CONFOUNDER_PROVEN_BY_PLACEBO: disabling/shuffling core signal retains "
                    f"{share * 100:.1f}% of the claimed gain (placebo={plac_gain:+.3f} vs ours={ours_gain:+.3f}; "
                    f"threshold <= {max_share * 100:.0f}%)"
                )

    return {
        "check": "metamorphic",
        "status": "fail" if failures else ("warn" if warnings else "pass"),
        "failures": failures,
        "warnings": warnings,
    }


_SCALAR_EOS_RE = re.compile(r"eos_token_id\s*=\s*(?:int\s*\(\s*)?[a-zA-Z0-9_.]+\.eos_token_id\b")
_GEN_CFG_EOS_RE = re.compile(r"generation_config\.eos_token_id")
_SSH_TAIL_DEADLOCK_RE = re.compile(r"tail\s+-f\b(?!.*--pid)")
_CTRL_SWAP_RE = re.compile(r'if\s+task\s*==\s*["\']short["\']')
_STATS_HELPER_TOKENS = ("bootstrap", "ci95", "holm", "fdr", "placebo")


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _is_scalar_eos_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and _call_name(node.func) == "int" and node.args:
        return _is_scalar_eos_expr(node.args[0])
    chain = _attr_chain(node)
    return chain.endswith(".eos_token_id") and "generation_config" not in chain


def _line_snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()[:140]
    return ""


def _has_main_guard(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            left = node.test.left
            if isinstance(left, ast.Name) and left.id == "__name__":
                for comp in node.test.comparators:
                    if isinstance(comp, ast.Constant) and comp.value == "__main__":
                        return True
    return False


def _scan_python_ast(pf: Path, txt: str) -> list[dict[str, Any]]:
    """AST-based static audit catching multiline kwargs, syntax errors, and dead stats helpers."""
    findings: list[dict[str, Any]] = []
    lines = txt.splitlines()
    try:
        tree = ast.parse(txt, filename=str(pf))
        # Parsing alone accepts a stray top-level return, break or await.
        compile(tree, str(pf), "exec", dont_inherit=True)
    except (SyntaxError, RecursionError, ValueError) as exc:
        lineno = int(getattr(exc, "lineno", None) or 1)
        findings.append(
            {
                "rule": "PYTHON_SYNTAX_ERROR",
                "severity": "fail",
                "file": str(pf),
                "line": lineno,
                "snippet": _line_snippet(lines, lineno) or str(exc),
                "advice": f"Fix Python syntax error before GPU launch: {exc}",
            }
        )
        return findings

    has_gen_cfg_eos = bool(_GEN_CFG_EOS_RE.search(txt))
    referenced_names: set[str] = set()
    defined_stats_fns: list[tuple[str, int]] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lname = node.name.lower()
            if any(tok in lname for tok in _STATS_HELPER_TOKENS):
                defined_stats_fns.append((node.name, node.lineno))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            referenced_names.add(node.id)
        elif isinstance(node, ast.Call):
            cname = _call_name(node.func)
            # 1) Multiline-safe from_pretrained(..., dtype=...)
            if cname == "from_pretrained":
                for kw in node.keywords:
                    if kw.arg == "dtype":
                        ln = int(getattr(kw, "lineno", node.lineno) or node.lineno)
                        findings.append(
                            {
                                "rule": "HF_DTYPE_KWARG_COMPAT",
                                "severity": "warn",
                                "file": str(pf),
                                "line": ln,
                                "snippet": _line_snippet(lines, ln),
                                "advice": "Use torch_dtype= instead of dtype= in from_pretrained() for transformers compatibility.",
                            }
                        )
            # 2) Multiline-safe scalar eos_token_id in generate() / GenerationConfig()
            if cname in {"generate", "GenerationConfig"} and not has_gen_cfg_eos:
                for kw in node.keywords:
                    if kw.arg == "eos_token_id" and _is_scalar_eos_expr(kw.value):
                        ln = int(getattr(kw, "lineno", node.lineno) or node.lineno)
                        findings.append(
                            {
                                "rule": "SCALAR_EOS_ON_MULTI_EOS_RISK",
                                "severity": "warn",
                                "file": str(pf),
                                "line": ln,
                                "snippet": _line_snippet(lines, ln),
                                "advice": "Use model.generation_config.eos_token_id (list) so multi-EOS models like Qwen2.5-VL [151645, 151643] do not miss secondary EOS.",
                            }
                        )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "tail" in val and _SSH_TAIL_DEADLOCK_RE.search(val) and "|" in val and "&" in val:
                ln = int(getattr(node, "lineno", 1) or 1)
                findings.append(
                    {
                        "rule": "SSH_ORPHAN_TAIL_DEADLOCK",
                        "severity": "fail",
                        "file": str(pf),
                        "line": ln,
                        "snippet": _line_snippet(lines, ln),
                        "advice": "Use `tail --pid=$PID -f` so background tail exits cleanly when the GPU worker finishes.",
                    }
                )

    # 3) Catch defined-but-never-called bootstrap / CI / FDR / placebo helpers in entrypoint scripts
    if _has_main_guard(tree):
        for fn_name, lineno in defined_stats_fns:
            if fn_name not in referenced_names:
                findings.append(
                    {
                        "rule": "DEFINED_UNUSED_STATS_HELPER",
                        "severity": "warn",
                        "file": str(pf),
                        "line": lineno,
                        "snippet": _line_snippet(lines, lineno),
                        "advice": f"Stats/control helper `{fn_name}` is defined in this entrypoint script but never called; wire it in or run `atlas-dl-lean stats-check`.",
                    }
                )

    # 4) Cross-task controller swap line check
    for lineno, line in enumerate(lines, 1):
        if _CTRL_SWAP_RE.search(line):
            findings.append(
                {
                    "rule": "POTENTIAL_CROSS_TASK_CONTROLLER_SWAP",
                    "severity": "warn",
                    "file": str(pf),
                    "line": lineno,
                    "snippet": line.strip()[:140],
                    "advice": "Verify the same controller/method runs consistently on headline and retention tasks.",
                }
            )
        elif not has_gen_cfg_eos and _SCALAR_EOS_RE.search(line):
            # Fallback for non-Call assignments like `eos_token_id = tok.eos_token_id` if not already caught
            already = any(
                f["rule"] == "SCALAR_EOS_ON_MULTI_EOS_RISK" and f["line"] == lineno
                for f in findings
            )
            if not already:
                findings.append(
                    {
                        "rule": "SCALAR_EOS_ON_MULTI_EOS_RISK",
                        "severity": "warn",
                        "file": str(pf),
                        "line": lineno,
                        "snippet": line.strip()[:140],
                        "advice": "Use model.generation_config.eos_token_id (list) so multi-EOS models like Qwen2.5-VL [151645, 151643] do not miss secondary EOS.",
                    }
                )
    return findings


def _scan_shell_script(sf: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    try:
        txt = sf.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [
            dict(rule="UNREADABLE_SOURCE", file=str(sf), line=1, severity="fail", advice=str(exc))
        ]
    # 1) Deterministic bash -n syntax check
    try:
        proc = subprocess.run(
            ["bash", "--noprofile", "--norc", "-n", "--", str(sf)],
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
            capture_output=True,
            text=True,
            errors="replace",
            timeout=5,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "bash -n failed").strip().splitlines()[0][:160]
            findings.append(
                {
                    "rule": "BASH_SYNTAX_ERROR",
                    "severity": "fail",
                    "file": str(sf),
                    "line": 1,
                    "snippet": err_msg,
                    "advice": "Fix bash syntax error before GPU launch.",
                }
            )
    except (OSError, subprocess.SubprocessError) as exc:
        findings.append(
            dict(
                rule="BASH_VALIDATION_UNAVAILABLE",
                file=str(sf),
                line=1,
                severity="fail",
                advice=str(exc),
            )
        )
    # 2) SSH orphan tail -f deadlock check
    for lineno, line in enumerate(txt.splitlines(), 1):
        if _SSH_TAIL_DEADLOCK_RE.search(line) and "|" in line and "&" in line:
            findings.append(
                {
                    "rule": "SSH_ORPHAN_TAIL_DEADLOCK",
                    "severity": "fail",
                    "file": str(sf),
                    "line": lineno,
                    "snippet": line.strip()[:140],
                    "advice": "Use `tail --pid=$PID -f` so background tail exits cleanly when the GPU worker finishes.",
                }
            )
    return findings


def scan_scripts_static(
    scan_dir: Path | None = None, files: list[Path] | None = None
) -> dict[str, Any]:
    """AST + shell static scanner for proven recurring silent bugs in project scripts."""
    findings: list[dict[str, Any]] = []
    py_files: list[Path] = []
    sh_files: list[Path] = []

    from collections import Counter
    from .discovery import walk
    from .evidence import PRIVATE

    skipped = Counter()
    if files is not None or (scan_dir is not None and not scan_dir.is_dir()):
        seen: set[Path] = set()
        for raw_f in files if files is not None else [scan_dir]:
            path = Path(raw_f).absolute()
            try:
                valid = (
                    not PRIVATE.search(str(path))
                    and path.suffix in (".py", ".sh")
                    and path not in seen
                    and path.resolve() == path
                    and path.is_file()
                    and path.stat().st_nlink == 1
                )
            except (OSError, RuntimeError):
                valid = False
            if not valid:
                findings.append(
                    dict(
                        rule="MISSING_OR_RESTRICTED_INPUT",
                        line=1,
                        severity="fail",
                        advice="Use distinct ordinary .py or .sh sources",
                    )
                )
                continue
            seen.add(path)
            (py_files if path.suffix == ".py" else sh_files).append(path)
        if not seen and not findings:
            findings.append(
                dict(
                    rule="EMPTY_INPUT",
                    line=1,
                    severity="fail",
                    advice="Specify at least one source",
                )
            )
    elif scan_dir is not None:
        if scan_dir.resolve() != scan_dir.absolute() or PRIVATE.search(str(scan_dir) + "/"):
            findings.append(
                dict(
                    rule="RESTRICTED_INPUT",
                    line=1,
                    severity="fail",
                    advice="Use a direct source path",
                )
            )
        else:
            for path in walk(scan_dir, suffixes=(".py", ".sh"), skipped=skipped):
                (py_files if path.suffix == ".py" else sh_files).append(path)
            for kind, count in skipped.items():
                findings.append(
                    dict(
                        rule="SKIPPED_" + kind.upper(),
                        line=1,
                        severity="fail" if kind.startswith("unreadable") else "warn",
                        advice=f"{count} excluded {kind} during source discovery",
                    )
                )
            if not (py_files or sh_files):
                findings.append(
                    dict(
                        rule="NO_SOURCES",
                        line=1,
                        severity="warn",
                        advice="No .py or .sh files found in the scan directory",
                    )
                )
    else:
        findings.append(
            dict(
                rule="EMPTY_INPUT", line=1, severity="fail", advice="Specify a source or directory"
            )
        )

    for pf in py_files:
        try:
            txt = pf.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(
                dict(
                    rule="UNREADABLE_SOURCE", file=str(pf), line=1, severity="fail", advice=str(exc)
                )
            )
            continue
        findings.extend(_scan_python_ast(pf, txt))

    for sf in sh_files:
        findings.extend(_scan_shell_script(sf))

    has_fail = any(f["severity"] == "fail" for f in findings)
    return {
        "check": "static_scan",
        "engine": "python_ast+bash_n",
        "status": "fail" if has_fail else ("warn" if findings else "pass"),
        "files_scanned": len(py_files) + len(sh_files),
        **({"discovery_skipped": dict(skipped)} if skipped else {}),
        "finding_count": len(findings),
        "findings": findings[:40],
    }


def run_eval_mutate(
    parser_spec: str | None = None,
    *,
    mode: str = "yesno",
    scan_dir: str = "",
    scan_files: list[str] | None = None,
) -> dict[str, Any]:
    """Layer 2 Grader Mutation Testing (8 poison inputs) + optional static script scan."""
    failures: list[str] = []
    details: dict[str, Any] = {}

    if parser_spec:
        fn = parser_spec if callable(parser_spec) else _load_callable(parser_spec)
        if mode not in ("yesno", "mc", "alias_match"):
            raise ValueError("unknown parser profile")
        if mode == "yesno":
            r_Y, r_y = fn("Yes"), fn("yes")
            r_N, r_n = fn("No"), fn("no")
            if r_Y != r_y:
                failures.append("CASE_SENSITIVE_YES_PARSER")
            if r_N != r_n:
                failures.append("CASE_SENSITIVE_NO_PARSER")
            if r_Y == r_N:
                failures.append("DEGENERATE_PARSER")

            # Never infer the positive label from the parser being tested.
            def label(x):
                if isinstance(x, str):
                    return x.strip().casefold()
                if type(x) in (int, bool) and x in (0, 1):
                    return "yes" if x else "no"
                return None

            for text, expected in (
                ("Yes", "yes"),
                ("yes", "yes"),
                ("No", "no"),
                ("no", "no"),
                (" YES ", "yes"),
                (" NO ", "no"),
            ):
                if label(fn(text)) != expected:
                    failures.append(f"YESNO_LABEL_MISMATCH: {text!r} must mean {expected}")
            for tag, poison in [
                ("empty", ""),
                ("whitespace", "   \n\t "),
                ("prefix_word_trap", "nothing to report here"),
                ("repetition_loop", "sticker " * 30),
                ("yes_prefix", "yesterday"),
                ("no_prefix", "nobody"),
            ]:
                out = fn(poison)
                invalid = (
                    out is None
                    or type(out) is int
                    and out == -1
                    or isinstance(out, str)
                    and out.strip().lower() in ("", "invalid", "unparsed")
                )
                if not invalid:
                    rule = (
                        "EMPTY_INPUT_FALSE_POSITIVE"
                        if tag in ("empty", "whitespace")
                        else "REPETITION_FALSE_POSITIVE"
                        if tag == "repetition_loop"
                        else "PREFIX_WORD_BOUNDARY_BUG"
                    )
                    failures.append(f"{rule} ({tag}): parser returned {out!r}")
            details["yesno_outputs"] = {"Yes": r_Y, "yes": r_y, "No": r_N, "no": r_n}
        elif mode == "mc":
            # Multiple choice A-D mutation checks
            r_clean = fn("Answer: (B)")
            r_short = fn("B. The suitcase is on the book.")
            r_empty = fn("")
            r_trap = fn("A long explanation concluding with Answer: (C)")
            for label in "ABCD":
                if fn(f"Answer: ({label})") != label:
                    failures.append(f"MC_POSITIVE_CONTROL: expected {label}")
            if r_trap != "C":
                failures.append("MC_FINAL_ANSWER: expected C")
            if r_empty not in (None, "", "invalid", "unparsed", False, -1):
                failures.append(f"EMPTY_MC_FALSE_POSITIVE: parser('')={r_empty!r}")
            if r_clean != r_short:
                failures.append(
                    f"OFFICIAL_VS_CUSTOM_PROMPT_FRAGILITY: 'Answer: (B)' -> {r_clean!r} "
                    f"vs 'B. The suitcase...' -> {r_short!r}"
                )
            if r_trap == "A":
                failures.append(
                    "FIRST_LETTER_A_TRAP: 'A long explanation... Answer: (C)' falsely parsed as 'A'"
                )
            details["mc_outputs"] = {
                "clean": r_clean,
                "short": r_short,
                "empty": r_empty,
                "trap": r_trap,
            }
        elif mode == "alias_match":
            # Tests fn(prediction, aliases) against empty alias "" trap
            empty_hit = fn("completely unrelated text", [""])
            if not fn("Paris", ["London", "Paris"]) or fn("Berlin", ["London", "Paris"]):
                failures.append("ALIAS_POSITIVE_NEGATIVE_CONTROL_FAILED")
            if empty_hit:
                failures.append(
                    "EMPTY_ALIAS_SUBSTRING_BUG: empty alias '' unconditionally matched unrelated prediction"
                )
            details["empty_alias_hit"] = empty_hit

    if not (parser_spec or scan_files or scan_dir):
        failures.append("NO_MUTATION_OR_SCAN_TARGET")
    static_res = None
    if scan_files:
        static_res = scan_scripts_static(files=[Path(p) for p in scan_files])
    elif scan_dir:
        static_res = scan_scripts_static(Path(scan_dir))
    if static_res and (
        not static_res["files_scanned"]
        or scan_files
        and len(scan_files) != static_res["files_scanned"]
    ):
        failures.append("EMPTY_OR_INCOMPLETE_SCAN: supply distinct readable .py/.sh files")
    if static_res and static_res["status"] == "fail":
        failures.append(
            f"STATIC_SCAN_FAIL: {static_res['finding_count']} findings in {scan_files or scan_dir}"
        )

    return {
        "check": "eval_mutate",
        "status": "fail"
        if failures
        else ("warn" if static_res and static_res["status"] == "warn" else "pass"),
        "parser_details": details,
        "static_scan": static_res,
        "failures": failures,
    }
