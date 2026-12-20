"""Sparse-in-time optimizer observations. No hooks and no model-sized copies."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math
from operator import itemgetter
from pathlib import Path

from ..core.integrity import PRIVATE, atomic, digest, directory_lock, local, require, typed
from .l1_invariants import check_observations, replay_witness

__all__ = ["LightweightTrainTrace","check_observations","replay_witness","milestones","assess","merge_shards"]

SCHEMA = "dl-lean.train-trace@2"


def milestones(total):
    require(type(total) is int and total>0,"declare the optimizer step count")
    return sorted(i for i in {1,2,3,10,50,(total+1)//2,total} if 1<=i<=total)


def _local(p):
    return p.to_local() if callable(getattr(p,"to_local",None)) else p


def _chunks(value, size=1024):
    if value.numel() <= size:
        yield value
    elif value.is_contiguous():
        view=value.view(-1)
        for start in range(0,view.numel(),size):
            yield view.narrow(0,start,min(size,view.numel()-start))
    else:
        dim=max(range(value.ndim),key=lambda j:value.shape[j])
        half=value.shape[dim]//2
        yield from _chunks(value.narrow(dim,0,half),size)
        yield from _chunks(value.narrow(dim,half,value.shape[dim]-half),size)


def _norm(t):
    """Native reductions first. A dtype=double norm can allocate a complete converted model."""
    import torch
    native=float(torch.linalg.vector_norm(t).item())
    if math.isfinite(native):
        return native,0,0
    nan=inf=0
    value=0.
    for block in _chunks(t):
        nan+=int(torch.count_nonzero(block.isnan()).item())
        inf+=int(torch.count_nonzero(block.isinf()).item())
        value=math.hypot(value,float(torch.linalg.vector_norm(block.double()).item()))
    if nan or inf:
        return None,nan,inf
    require(math.isfinite(value),"finite tensor exceeded available norm precision")
    return value,0,0


def _sample(t, width, out=None):
    """Three short contiguous blocks without flattening a non-contiguous full tensor."""
    import torch
    n=t.numel()
    if n<=3*width:
        return out.copy_(t.reshape(-1)) if out is not None else t.reshape(-1).to("cpu",copy=True)
    offsets=(0,(n-width)//2,n-width)
    if t.is_contiguous():
        flat=t.view(-1)
        if out is not None and t.device.type=="cpu":
            for j,start in enumerate(offsets):
                out.narrow(0,j*width,width).copy_(flat.narrow(0,start,width))
            return out
        return torch.cat([flat.narrow(0,i,width) for i in offsets]).cpu()
    positions=torch.cat([torch.arange(i,i+width,device=t.device) for i in offsets])
    coords=[]
    for length in reversed(t.shape):
        coords.append(positions%length)
        positions=positions//length
    return t[tuple(reversed(coords))].cpu()


def _bytes(tensor):
    import torch
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def _frozen_digest(t, width):
    """Use the original CPU storage without an extra dense tensor, even for transposes."""
    if t.device.type!="cpu" or t.numel()<=3*width:
        return None
    import torch
    view=t.permute(sorted(range(t.ndim),key=lambda d:-t.stride(d))) if not t.is_contiguous() else t
    h=hashlib.sha256()
    blocks=(view,) if view.is_contiguous() else _chunks(view)
    for block in blocks:
        raw=block.contiguous().view(-1).view(torch.uint8).numpy()
        h.update(memoryview(raw))
    return h.digest()


def _combine(a,b):
    return None if a is None or b is None else math.hypot(a,b)


def _lr(value):
    if hasattr(value,"item"):
        value=value.item()
    require(typed(value) and value>=0,"invalid optimizer rate")
    return float(value)


def _group():
    return dict(parameters=0,trainable=0,active=0,changed=0,missing=0,parameter_l2=0.,grad_l2=0.,
                sampled_update_l2=0.,sampled_elements=0,nan_count=0,inf_count=0,
                frozen_max_observed_delta=0.,frozen_changes=0,ema_error_ratio=0.,sparse_uncoalesced=0)


_GROUP_FIELDS=(*_group(),"dead_fraction","block_sha256")
_GROUP_VALUES=itemgetter(*_GROUP_FIELDS)
_LIST_FIELDS=("rates","expected_rates","optimizer_omissions","nonzero_grad_indices","updated_indices")
_STEP_FIELDS=("step","main_loss",*_LIST_FIELDS,"reg_loss","intervention_trigger_rate","adapter_activation_norm_ratio")


def _pack(row):
    fields=tuple(tuple(row[k]) if k in _LIST_FIELDS and row.get(k) is not None else row.get(k)
                 for k in _STEP_FIELDS)
    groups=tuple((key,_GROUP_VALUES(g)) for key,g in row["groups"].items())
    return fields,groups


def _unpack(packed):
    fields,groups=packed
    row={k:[*v] if k in _LIST_FIELDS and v is not None else v for k,v in zip(_STEP_FIELDS,fields,strict=True)
         if v is not None or k=="expected_rates"}
    row["groups"]={k:dict(zip(_GROUP_FIELDS,g,strict=True)) for k,g in groups}
    return row


def _add(group,key,tensor):
    norm,nan,inf=_norm(tensor)
    group["nan_count"]+=nan
    group["inf_count"]+=inf
    if key:
        group[key]=_combine(group[key],norm)
    return norm


def _finite(x):
    return x if math.isfinite(x) else None


class LightweightTrainTrace:
    """Construct before training. Wrap each optimizer and optional EMA step after backward.

    All tensor storage is local to the process or DTensor shard. For sparse
    uncoalesced gradients the measured norm is over stored entries. Reported
    differences are measured on sampled blocks, not full parameter updates.
    """
    _legacy = False

    def __init__(self, model, *, total_steps, optimizer, expected_lr=None, extra_steps=(),
                 block_size=16, max_grad_norm=None, min_grad_norm=0., ema_model=None, ema_decay=None,
                 shard_id="local", project=None, panel_key="primary", max_snapshot_bytes=None):
        import torch
        self.model, self.optimizer = model, optimizer
        self.total=total_steps
        self.plan=[] if self._legacy else milestones(total_steps)
        extra_steps=list(extra_steps)
        require(all(type(i) is int and 1<=i<=total_steps for i in extra_steps),"invalid sample step")
        self.plan=sorted(set(self.plan+extra_steps))
        require(type(block_size) is int and 1<=block_size<=256, "invalid block size")
        require(typed(min_grad_norm) and min_grad_norm>=0 and (max_grad_norm is None or
                typed(max_grad_norm) and max_grad_norm>min_grad_norm), "invalid gradient bounds")
        self.width,self.min_grad,self.max_grad=block_size,min_grad_norm,max_grad_norm
        self._expected=expected_lr
        self._first_drift=None
        self._rate_checks=0
        self.shard_id=str(shard_id)
        require(self.shard_id.strip(), "name the local shard")
        self._params=dict(model.named_parameters())
        self._indices={key:i for i,key in enumerate(sorted(k for k,t in self._params.items() if t.requires_grad))}
        require(self._indices,"no trainable parameters")
        self._groups=self._mapping()
        self.ema_model,self.decay=ema_model,ema_decay
        self._ema=dict(ema_model.named_parameters()) if ema_model is not None else {}
        require((ema_model is None and ema_decay is None) or (self._ema.keys()==self._params.keys()
                and typed(ema_decay) and 0<=ema_decay<1), "incompatible EMA or missing decay")
        self._delta=torch.empty(2,3*block_size,dtype=torch.float64,device="cpu")
        self._slots={}
        self._current={}
        self._layout={}
        self._frozen={}
        self._cpu_fingerprints={}
        self.snapshot_bytes=self.model_bytes=0
        for name,p in self._params.items():
            t=_local(p).detach()
            require(t.is_floating_point() and t.layout==torch.strided and not t.is_meta,
                    "need materialized floating local shards")
            self._layout[name]=(t.shape,t.dtype,t.device)
            self.model_bytes+=t.numel()*t.element_size()
            self.snapshot_bytes+=min(t.numel(),3*block_size)*t.element_size()
            if t.is_contiguous() and t.device.type=="cpu":
                if p.requires_grad:
                    self._slots[name]=torch.empty(min(t.numel(),3*block_size),dtype=t.dtype,device="cpu")
                if t.dtype not in self._current:
                    self._current[t.dtype]=torch.empty(3*block_size,dtype=t.dtype,device="cpu")
            if not p.requires_grad:
                self._frozen[name]=(_sample(t,block_size),_norm(t)[0])
                self._cpu_fingerprints[name]=_frozen_digest(t,block_size)
            if self._ema:
                shadow=_local(self._ema[name]).detach()
                require(shadow.is_floating_point() and shadow.shape==t.shape and
                        (not t.numel() or shadow.data_ptr()!=t.data_ptr()),"EMA aliases or shape mismatch")
                self.snapshot_bytes+=min(t.numel(),3*block_size)*shadow.element_size()
        require(max_snapshot_bytes is None or self.snapshot_bytes<=max_snapshot_bytes,
                f"sampled parameter snapshots need {self.snapshot_bytes} bytes on CPU")
        self._active=self._broken=False
        self._number=0
        self.steps=[]
        self._project=Path(project).resolve() if project is not None else None
        self._panel_key=panel_key
        if self._project:
            from .. import obligations, evidence as ev
            entry,self._revision,_,_=ev._history(self._project)
            plan=entry["plan"]
            self._v=obligations.validate(plan["panels"][panel_key],obligations._names(plan,panel_key))
            require(self._v["method"]=="trainable","need a frozen trainable profile")
            self._implementation=digest(local(self._project,self._v["implementation"]))

    def _mapping(self):
        if self.optimizer is None:
            require(self._legacy,"provide the optimizer")
            return {id(p):0 for p in self._params.values()}
        mapping={}
        for i,g in enumerate(self.optimizer.param_groups):
            for t in g["params"]:
                require(id(t) not in mapping,"duplicate optimizer parameter")
                mapping[id(t)]=i
        return mapping

    def _structure(self):
        current=dict(self.model.named_parameters())
        require(self._params.keys()==current.keys() and self._groups==self._mapping(),
                "parameters or optimizer groups changed")
        for name,p in current.items():
            t=_local(p)
            require(p is self._params[name] and (name in self._indices)==p.requires_grad and
                    self._layout[name]==(t.shape,t.dtype,t.device), "parameter or trainability changed")
        if self._ema:
            rows=dict(self.ema_model.named_parameters())
            require(rows.keys()==self._ema.keys() and all(v is rows[k] for k,v in self._ema.items()),
                    "EMA membership changed")

    def _rates(self):
        lr=[_lr(g["lr"]) for g in self.optimizer.param_groups] if self.optimizer else []
        expected=self._expected(self._number) if callable(self._expected) else self._expected
        if expected is not None:
            expected=[_lr(v) for v in expected] if isinstance(expected,(list,tuple)) else [_lr(expected)]*len(lr)
            require(len(lr)==len(expected),"need one expected rate per group")
            self._rate_checks+=1
        return lr,expected

    def _between(self,loss,metrics):
        # Never synchronize a device loss on a non-observation step. LR contracts use group scalars only.
        if not hasattr(loss,"device") or loss.device.type=="cpu":
            require(math.isfinite(float(loss.detach().item() if hasattr(loss,"detach") else loss)),
                    "nonfinite inter-checkpoint loss")
        require(set(metrics) <= {"reg_loss","intervention_trigger_rate","adapter_activation_norm_ratio"}
                and all(typed(v) for v in metrics.values()),"invalid training diagnostic")
        if self._expected is not None:
            rates,expected=self._rates()
            if expected is not None and self._first_drift is None:
                for i,(a,b) in enumerate(zip(rates,expected)):
                    if not math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-14):
                        self._first_drift=(self._number,i,a,b)
                        break

    def _before(self,loss,metrics):
        import torch
        self._structure()
        require(set(metrics) <= {"reg_loss","intervention_trigger_rate","adapter_activation_norm_ratio"},
                "unsupported training measurement")
        loss=float(loss.detach().item()) if isinstance(loss,torch.Tensor) else float(loss)
        require(math.isfinite(loss) and all(typed(v) for v in metrics.values()),"nonfinite loss or diagnostic")
        lr,expected=self._rates()
        row=dict(step=self._number,main_loss=loss,rates=lr,expected_rates=expected,groups={},
                 nonzero_grad_indices=[],updated_indices=[],optimizer_omissions=[],**metrics)
        saved={}
        for name,p in self._params.items():
            t=_local(p).detach()
            train=p.requires_grad
            key=str(self._groups.get(id(p),-1)) if train else "frozen"
            group=row["groups"].setdefault(key,_group())
            group["parameters"]+=1
            if train:
                group["trainable"]+=1
                if key=="-1":
                    row["optimizer_omissions"].append(self._indices[name])
                if p.grad is None:
                    group["missing"]+=1
                else:
                    grad=_local(p.grad).detach()
                    if grad.is_sparse:
                        group["sparse_uncoalesced"]+=int(not grad.is_coalesced())
                        grad=grad._values()
                    elif grad.layout!=torch.strided:
                        grad=grad.values()
                    size=_add(group,"grad_l2",grad)
                    if size:
                        row["nonzero_grad_indices"].append(self._indices[name])
                        group["active"]+=1
                before=_sample(t,self.width,self._slots.get(name))
                norm=_add(group,None,t)
            else:
                before,norm=self._frozen[name]
            ema=_sample(_local(self._ema[name]).detach(),self.width) if self._ema else None
            saved[name]=(before,norm,ema,key)
        return row,saved

    def _after(self,row,saved):
        self._structure()
        hashes={k:hashlib.sha256() for k in row["groups"]}
        for name,p in self._params.items():
            before,pre_norm,shadow,key=saved[name]
            group=row["groups"][key]
            t=_local(p).detach()
            current_slot=self._current.get(t.dtype)
            target=current_slot[:t.numel()] if current_slot is not None and t.device.type=="cpu" else None
            after=_sample(t,self.width,target)
            group["sampled_elements"]+=after.numel()
            hashes[key].update(_bytes(after))
            norm=_add(group,"parameter_l2",t)
            # Reuse one bounded CPU buffer even with mixed-precision parameters.
            difference=self._delta[0,:after.numel()]
            difference.copy_(after)
            difference.sub_(self._delta[1,:before.numel()].copy_(before))
            delta=_add(group,"sampled_update_l2",difference)
            changed=bool(delta) or pre_norm!=norm
            if p.requires_grad:
                if changed:
                    group["changed"]+=1
                    row["updated_indices"].append(self._indices[name])
            else:
                full=_frozen_digest(t,self.width)
                if full is not None:
                    changed |= full!=self._cpu_fingerprints[name]
                    hashes[key].update(full)
                group["frozen_changes"]+=int(changed)
                if delta and difference.numel():
                    group["frozen_max_observed_delta"]=max(group["frozen_max_observed_delta"],
                                                           difference.abs_().max().item())
                if norm is not None and pre_norm is not None and t.numel():
                    group["frozen_max_observed_delta"]=max(group["frozen_max_observed_delta"],
                                                           abs(norm-pre_norm)/math.sqrt(t.numel()))
            if shadow is not None and after.numel():
                current=_local(self._ema[name]).detach()
                _add(group,None,current)
                observed=_sample(current,self.width).double()
                expected=shadow.double()*self.decay+after.double()*(1-self.decay)
                import torch
                tolerance=max(1e-7,4*torch.finfo(current.dtype).eps)*(1+expected.abs())
                ratio=_finite(float(((observed-expected).abs()/tolerance).max().item()))
                if ratio is None:
                    group["nan_count"]+=1
                else:
                    group["ema_error_ratio"]=max(group["ema_error_ratio"],ratio)
        for k,group in row["groups"].items():
            group["dead_fraction"]=1-group["active"]/group["trainable"] if group["trainable"] else None
            group["block_sha256"]=hashes[k].hexdigest()
        row["nonzero_grad_indices"].sort()
        row["updated_indices"].sort()
        return row

    @contextmanager
    def step(self,loss,**metrics):
        """Enter after backward and unscaling. Enclose the optimizer and any EMA update."""
        require(not self._broken and not self._active,"nested or interrupted trace")
        require(self._legacy or self._number<self.total,"too many optimizer steps")
        self._active=True
        self._number+=1
        try:
            if self._legacy or self._number in self.plan:
                row,saved=self._before(loss,metrics)
                yield
                measured=self._after(row,saved)
                self.steps.append(measured if self._legacy else _pack(measured))
            else:
                self._between(loss,metrics)
                yield
        except BaseException:
            self._broken=True
            raise
        finally:
            self._active=False

    def report(self):
        require(not (self._broken or self._active) and self._number==self.total,"incomplete optimizer trace")
        rows=[_unpack(step) for step in self.steps]
        record=dict(schema=SCHEMA,total_steps=self.total,checkpoints=self.plan[:],steps=rows,
                    trainable_names=list(self._indices),shard_id=self.shard_id,ema_decay=self.decay,
                    parameter_groups=[self._groups.get(id(self._params[k]),-1) for k in self._indices],
                    lr_checks=self._rate_checks,first_interstep_lr_drift=list(self._first_drift) if self._first_drift else None,
                    min_grad_norm=self.min_grad,max_grad_norm=self.max_grad,block_size=self.width,
                    parameter_bytes=self.model_bytes,snapshot_bytes=self.snapshot_bytes)
        record.update(assess(record))
        return record

    def save(self):
        """Bind to predictions and the registered implementation. Never import project code."""
        from .. import evidence as ev
        root=self._project
        require(root is not None,"pass project at construction for a bound trace")
        data=self.report()
        require(ev._history(root)[1]==self._revision,"benchmark changed during training")
        for field in ("implementation","panel","predictions"):
            data[field+"_sha256"]=digest(local(root,self._v[field]))
        require(data["implementation_sha256"]==self._implementation,"implementation changed during training")
        data.update(benchmark_revision=self._revision,panel_key=self._panel_key)
        target=root/self._v["telemetry"]
        rel=target.relative_to(root)
        require(target.resolve()==target and not PRIVATE.search(str(rel)) and
                all(not k.startswith(".") or k==".atlas-autopilot" for k in rel.parts),"unsafe telemetry path")
        target.parent.mkdir(parents=True,exist_ok=True)
        with directory_lock(target.parent,writer=True):
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            atomic(target,data)
        return target


def assess(record):
    """Derive the outcome from measurements, ignoring any supplied verdict."""
    import re
    total=record["total_steps"]
    plan,rows,names=record["checkpoints"],record["steps"],record["trainable_names"]
    require(record["schema"]==SCHEMA and isinstance(plan,list) and
            set(milestones(total))<=set(plan) and sorted(set(plan))==plan and
            all(type(i) is int and 1<=i<=total for i in plan) and
            [r["step"] for r in rows]==plan,"incomplete or unordered checkpoints")
    require(isinstance(names,list) and names and all(isinstance(x,str) and x.strip() for x in names)
            and len(set(names))==len(names),"invalid parameter identities")
    require(type(record["parameter_bytes"]) is int and record["parameter_bytes"]>0
            and type(record["snapshot_bytes"]) is int and record["snapshot_bytes"]>0 and
            type(record["block_size"]) is int and 1<=record["block_size"]<=256,"invalid storage accounting")
    minimum,maximum=record["min_grad_norm"],record["max_grad_norm"]
    require(typed(minimum) and minimum>=0 and (maximum is None or typed(maximum) and maximum>minimum),
            "invalid registered gradient bounds")
    failures,notes=[],set()
    live,updated=set(),set()
    layout=None
    frozen=None
    membership=record.get("parameter_groups")
    if membership is not None:
        require(isinstance(membership,list) and len(membership)==len(names)
                and all(type(i) is int and -1<=i<len(rows[0]["rates"]) for i in membership),
                "invalid parameter group map")
    checks=record.get("lr_checks",sum(r["expected_rates"] is not None for r in rows))
    sampled=sum(r["expected_rates"] is not None for r in rows)
    require(type(checks) is int and sampled<=checks<=total-len(rows)+sampled, "invalid LR coverage")
    if checks<total:
        notes.add("learning-rate contract not checked at every step")
    if record.get("first_interstep_lr_drift") is not None:
        step,index,actual,target=record["first_interstep_lr_drift"]
        require(type(step) is int and 1<=step<=total and step not in plan and checks>sampled
                and type(index) is int and 0<=index<len(rows[0]["rates"]) and typed(actual)
                and typed(target) and min(actual,target)>=0
                and not math.isclose(actual,target,rel_tol=1e-7,abs_tol=1e-14),"invalid interstep LR drift")
        failures.append(f"step {step}: LR_SCHEDULE group {index}")
    for row in rows:
        step=row["step"]
        prefix=f"step {step}: "
        require(type(step) is int and typed(row["main_loss"]),"invalid step or loss")
        rates,expected=row["rates"],row["expected_rates"]
        require(type(rates) is list and rates and all(typed(r) and r>=0 for r in rates),"invalid learning rates")
        if expected is not None:
            require(type(expected) is list and len(expected)==len(rates)
                    and all(typed(r) and r>=0 for r in expected),"invalid LR contract")
            if not all(math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-14) for a,b in zip(rates,expected)):
                failures.append(prefix+"LR_SCHEDULE")
        else:
            notes.add("no predeclared learning-rate schedule")
        for key in ("optimizer_omissions","nonzero_grad_indices","updated_indices"):
            values=row[key]
            require(isinstance(values,list) and len(set(values))==len(values) and
                    all(type(i) is int and 0<=i<len(names) for i in values), "invalid parameter index")
        if row["optimizer_omissions"]:
            failures.append(prefix+"PARTIAL_OPTIMIZER")
        groups=row["groups"]
        structure={key:(g["parameters"],g["trainable"],g["sampled_elements"]) for key,g in groups.items()}
        require(layout is None or layout==structure,"group layout changed")
        layout=structure
        require(sum(g["trainable"] for g in groups.values())==len(names)
                and sum(g["active"] for g in groups.values())==len(row["nonzero_grad_indices"])
                and sum(g["changed"] for g in groups.values())==len(row["updated_indices"]),
                "inconsistent parameter measurements")
        if membership is not None:
            for field,indices in (("trainable",range(len(names))),("active",row["nonzero_grad_indices"]),
                                  ("changed",row["updated_indices"])):
                counts=[0]*(len(rates)+1)
                for i in indices:
                    counts[membership[i]]+=1
                require(all(counts[int(k)]==g[field] for k,g in groups.items() if k!="frozen"),
                        "parameter identities contradict group measurements")
        train_active=train_changed=0
        global_grad=0.
        for key,g in groups.items():
            require(set(g)==set(_group())|{"dead_fraction","block_sha256"} and
                    re.fullmatch("[a-f0-9]{64}",g["block_sha256"]) and
                    key in {"-1","frozen",*map(str,range(len(rates)))}, "missing or unknown group")
            for field in ("parameters","trainable","active","changed","missing","sampled_elements",
                          "nan_count","inf_count","frozen_changes","sparse_uncoalesced"):
                require(type(g[field]) is int and g[field]>=0,"invalid optimizer count")
            n=g["trainable"]
            require(g["parameters"]>0 and (n==0 if key=="frozen" else n==g["parameters"])
                    and g["changed"]<=n and g["missing"]+g["active"]<=n
                    and g["dead_fraction"]==(1-g["active"]/n if n else None),"impossible optimizer measurements")
            invalid=g["nan_count"]+g["inf_count"]
            if invalid:
                failures.append(prefix+"NONFINITE_PARAMETER_OR_GRADIENT")
            for field in ("grad_l2","parameter_l2","sampled_update_l2","frozen_max_observed_delta","ema_error_ratio"):
                require((invalid and g[field] is None) or typed(g[field]) and g[field]>=0,"invalid norm")
            require(invalid or bool(g["grad_l2"])==bool(g["active"]),"inconsistent gradient summary")
            if g["ema_error_ratio"]>1:
                failures.append(prefix+"EMA_CONTAMINATION")
            if g["frozen_changes"] or g["frozen_max_observed_delta"]:
                failures.append(prefix+"FROZEN_WEIGHT_CORRUPTION")
            if key=="frozen":
                if frozen and frozen!=g["block_sha256"]:
                    failures.append(prefix+"FROZEN_BLOCK_CHANGED")
                frozen=g["block_sha256"]
                continue
            if g["sparse_uncoalesced"]:
                notes.add("sparse norms refer to stored entries before duplicate-index reduction")
            if g["missing"]:
                failures.append(prefix+"DISCONNECTED_PARAMETERS")
            global_grad=_combine(global_grad,g["grad_l2"])
            train_active+=g["active"]
            train_changed+=g["changed"]
            if key!="-1" and rates[int(key)]>0 and g["active"] and not g["changed"]:
                failures.append(prefix+"DEAD_OPTIMIZER_GROUP")
        if not train_active or global_grad is None or global_grad<=minimum:
            failures.append(prefix+"INVALID_GRAD_NORM")
        if maximum is not None and global_grad is not None and global_grad>maximum:
            failures.append(prefix+"EXPLODING_GRADIENT")
        paused=expected is not None and all(x==0 for x in expected)
        if not paused:
            for i in row["nonzero_grad_indices"]:
                if expected is None or membership is None or membership[i]<0 or expected[membership[i]]!=0:
                    live.add(i)
            if not train_changed:
                failures.append(prefix+"DEAD_OPTIMIZER")
        updated.update(row["updated_indices"])
    if not updated:
        failures.append("DEAD_OPTIMIZER: no observed updates in the full schedule")
    if live-updated:
        failures.append("PARTIAL_OPTIMIZER: nonzero gradients without observed updates")
    return dict(check="traincheck",status="fail" if failures else "pass",failures=failures,
                warnings=sorted(notes),steps_checked=len(rows),parameter_observations=True,
                active_tensors=len(live),updated_tensors=len(updated),checkpoints=plan[:],
                update_scope="sampled blocks plus full local norms; CPU frozen storage checked at observations",
                verified=False)


def merge_shards(records, *, expected_shards):
    """Explicit local aggregation, no collectives, no double counting missing ranks."""
    ids=[d["shard_id"] for d in records]
    require(ids and len(set(ids))==len(ids) and set(ids)==set(map(str,expected_shards)),
            "duplicate or missing shard")
    results=[assess(d) for d in records]
    first=records[0]
    require(all(r["total_steps"]==first["total_steps"] and r["checkpoints"]==first["checkpoints"]
                for r in records),"incompatible shard clocks")
    failures=[f"{shard}: {msg}" for shard,r in zip(ids,results) for msg in r["failures"]]
    traces=[]
    for rows in zip(*(d["steps"] for d in records)):
        grouped={}
        for row in rows:
            for k,g in row["groups"].items():
                group=grouped.setdefault(k,dict(grad_l2=0.,parameter_l2=0.,sampled_update_l2=0.,
                                                 nan_count=0,inf_count=0))
                for name in ("grad_l2","parameter_l2","sampled_update_l2"):
                    group[name]=_combine(group[name],g[name])
                for name in ("nan_count","inf_count"):
                    group[name]+=g[name]
        traces.append(dict(step=rows[0]["step"],groups=grouped))
    return dict(status="fail" if failures else "pass",steps=traces,shards=ids,failures=failures,verified=False)
