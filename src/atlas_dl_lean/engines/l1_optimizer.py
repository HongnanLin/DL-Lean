"""Compatibility prefix recorder. Sample small blocks instead of copying full parameters."""

from ..core.integrity import require
from .l1_train_trace import LightweightTrainTrace


class OptimizerTrace(LightweightTrainTrace):
    """Backward-compatible every-step API for existing atlas.optimizer-trace@1 consumers."""
    _legacy=True

    def __init__(self, model, *, project=None, panel_key="primary", max_snapshot_bytes=None):
        super().__init__(model,total_steps=None,optimizer=None,project=project,panel_key=panel_key,
                         max_snapshot_bytes=max_snapshot_bytes)

    def report(self):
        import torch
        require(not (self._active or self._broken) and len(self.steps)>=3,"need three completed optimizer updates")
        rows=[]
        for step in self.steps:
            groups=step["groups"]
            require(not any(g["nan_count"] or g["inf_count"] for g in groups.values()),"nonfinite trajectory")
            row={k:step[k] for k in ("step","main_loss","reg_loss","intervention_trigger_rate",
                                     "adapter_activation_norm_ratio") if k in step}
            row.update(trainable_count=len(self._indices),missing_grad_count=groups["0"]["missing"],
                       grad_norm=groups["0"]["grad_l2"],
                       trainable_params_changed_count=len(step["updated_indices"]),
                       frozen_params_changed_count=groups.get("frozen",{}).get("frozen_changes",0),
                       frozen_params_max_delta=groups.get("frozen",{}).get("frozen_max_observed_delta",0.),
                       nonzero_grad_indices=list(step["nonzero_grad_indices"]),
                       updated_indices=list(step["updated_indices"]))
            rows.append(row)
        return dict(schema="atlas.optimizer-trace@1",collector="torch",torch_version=str(torch.__version__),
                    trainable_names=list(self._indices),steps=rows,
                    measurement_scope="local norms and sampled blocks")
