"""Optional PyTorch observation at the optimizer boundary. No hooks or training on import."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path

from . import evidence as ev


class OptimizerTrace:
    """Construct before the first forward, wrap optimizer.step after backward and unscaling.

    Keeps CPU copies of dense parameters for the first few updates. The model
    must have fixed parameters. Lazy, complex and sharded parameters need a
    different collector.
    """

    def __init__(self, model, *, project=None, panel_key="primary", max_snapshot_bytes=None):
        import torch

        self._torch, self._model = torch, model
        self._params = dict(model.named_parameters())
        self._trainable = {name for name, p in self._params.items() if p.requires_grad}
        self._indices = {name: i for i, name in enumerate(sorted(self._trainable))}
        ev.require(self._trainable, "no trainable parameters")
        ev.require(
            all(
                p.is_floating_point() and p.layout == torch.strided and not p.is_meta
                for p in self._params.values()
            ),
            "expected dense materialized floating parameters",
        )
        self.snapshot_bytes = sum(p.numel() * p.element_size() for p in self._params.values())
        ev.require(
            max_snapshot_bytes is None or self.snapshot_bytes <= max_snapshot_bytes,
            f"parameter snapshots need {self.snapshot_bytes} bytes on CPU",
        )
        self.steps = []
        self._frozen = {
            k: self._copy(p) for k, p in self._params.items() if k not in self._trainable
        }
        self._active = self._broken = False
        self._project = Path(project).resolve() if project is not None else None
        self._panel_key = panel_key
        if self._project:
            from . import obligations

            entry, self._revision, _, _ = ev._history(self._project)
            plan = entry["plan"]
            self._v = obligations.validate(
                plan["panels"][panel_key], obligations._names(plan, panel_key)
            )
            ev.require(self._v["method"] == "trainable", "expected a frozen trainable profile")
            # Do not load evaluation examples during training.
            self._implementation = ev.digest(ev.local(self._project, self._v["implementation"]))

    @staticmethod
    def _copy(tensor):
        return tensor.detach().to(device="cpu", copy=True)

    def _structure(self):
        current = dict(self._model.named_parameters())
        ev.require(
            current.keys() == self._params.keys()
            and all(
                p is self._params[k] and p.requires_grad == (k in self._trainable)
                for k, p in current.items()
            ),
            "parameters or trainability changed while tracing",
        )

    @contextmanager
    def step(self, loss, **metrics):
        """Wrap one optimizer step. A failed observation invalidates the whole prefix."""
        ev.require(not (self._active or self._broken), "nested or interrupted trace")
        self._active = True
        try:
            with self._observe(loss, metrics):
                yield
        except BaseException:
            self._broken = True
            raise
        finally:
            self._active = False

    @contextmanager
    def _observe(self, loss, metrics):
        ev.require(
            set(metrics)
            <= {"reg_loss", "intervention_trigger_rate", "adapter_activation_norm_ratio"},
            "only optional diagnostic measurements may be supplied",
        )
        torch = self._torch
        self._structure()
        row = dict(
            step=len(self.steps) + 1,
            main_loss=float(loss.detach().item()),
            trainable_count=len(self._trainable),
            **{k: float(x) for k, x in metrics.items()},
        )
        before, norms, active = {}, [], []
        for name, param in self._params.items():
            if name not in self._trainable:
                continue
            before[name] = self._copy(param)
            if param.grad is not None:
                grad = param.grad.detach()
                if grad.is_sparse:
                    grad = grad.coalesce().values()
                norms.append(float(torch.linalg.vector_norm(grad, dtype=torch.float64).item()))
                if norms[-1] > 0:
                    active.append(self._indices[name])
        row.update(
            missing_grad_count=len(self._trainable) - len(norms), grad_norm=math.hypot(*norms)
        )
        ev.require(
            all(math.isfinite(x) for x in row.values()), "nonfinite loss, gradient or diagnostic"
        )
        yield
        self._structure()
        frozen_delta, changed = 0.0, []
        for name, param in self._params.items():
            value = param.detach().cpu()
            ev.require(
                bool(torch.isfinite(value).all()), "nonfinite parameter after optimizer update"
            )
            if name in self._trainable:
                if not torch.equal(value, before[name]):
                    changed.append(self._indices[name])
            elif value.numel():
                delta = (value.double() - self._frozen[name].double()).abs().max().item()
                frozen_delta = max(frozen_delta, float(delta))
        row.update(
            trainable_params_changed_count=len(changed),
            frozen_params_max_delta=frozen_delta,
            nonzero_grad_indices=sorted(active),
            updated_indices=sorted(changed),
        )
        self.steps.append(row)

    def report(self):
        ev.require(
            not (self._active or self._broken) and len(self.steps) >= 3,
            "need three completed optimizer updates",
        )
        return dict(
            schema="atlas.optimizer-trace@1",
            collector="torch",
            torch_version=str(self._torch.__version__),
            trainable_names=sorted(self._indices),
            steps=[
                dict(
                    row,
                    nonzero_grad_indices=list(row["nonzero_grad_indices"]),
                    updated_indices=list(row["updated_indices"]),
                )
                for row in self.steps
            ],
        )

    def save(self):
        """Bind to the frozen implementation and completed predictions. Never overwrite an earlier trace."""
        root = self._project
        ev.require(root is not None, "pass project at construction for a bound trace")
        data = self.report()
        ev.require(ev._history(root)[1] == self._revision, "benchmark changed during training")
        for field in ("implementation", "panel", "predictions"):
            data[field + "_sha256"] = ev.digest(ev.local(root, self._v[field]))
        ev.require(
            data["implementation_sha256"] == self._implementation,
            "implementation changed during training",
        )
        data.update(benchmark_revision=self._revision, panel_key=self._panel_key)
        target = root / self._v["telemetry"]
        ev.require(
            target.resolve() == target
            and target.is_relative_to(root)
            and all(
                not part.startswith(".") or part == ".atlas-autopilot"
                for part in target.relative_to(root).parts
            ),
            "unsafe telemetry path",
        )
        payload = json.dumps(data, allow_nan=False, indent=2)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as f:
            f.write(payload + "\n")
        return target
