"""Explicit, trusted, CPU-only differential tests. Never invoked by persisted certificate replay."""
from __future__ import annotations

import inspect
import math
from pathlib import Path
import runpy

from ..core.integrity import PRIVATE, digest, require, typed

SIZES = (17, 32, 64, 129, 257)


def _takes_mask(fn):
    target=fn.forward if hasattr(fn,"forward") else fn
    try:
        return "mask" in inspect.signature(target).parameters
    except (TypeError,ValueError):
        return False


def _trainable(fn):
    if not hasattr(fn,"named_parameters"):
        return {}
    return {k:v for k,v in fn.named_parameters() if v.requires_grad}


def _distance(a,b,atol,rtol):
    import torch
    require(a.shape==b.shape and a.dtype==b.dtype and a.device==b.device,"shape, dtype or device mismatch")
    require(a.is_floating_point() and a.numel() and a.device.type=="cpu","expected nonempty CPU outputs")
    require(torch.isfinite(a).all().item() and torch.isfinite(b).all().item(),"nonfinite output or derivative")
    a,b=a.detach().double(),b.detach().double()
    error=(a-b).abs()
    return float(error.max().item()),bool((error<=atol+rtol*a.abs()).all().item())


def _run(fn, value, mask, seed):
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        before=value.detach().clone()
        kwargs={"mask":mask.clone()} if mask is not None else {}
        if isinstance(fn,torch.nn.Module):
            # BatchNorm and similar layers update their buffers even under no_grad.
            # Isolate them without copying any parameters or detaching their VJP.
            state={name:b.detach().clone() for name,b in fn.named_buffers()}
            result=torch.func.functional_call(fn,state,(value,),kwargs) if state else fn(value,**kwargs)
        else:
            result=fn(value,**kwargs)
        require(isinstance(result,torch.Tensor) and torch.equal(before,value.detach()),"mutating or non-tensor operation")
        return result


def _case(functions, x, mask, seed, atol, rtol, vjps, gen, compare_parameters):
    import torch
    ref,calc,disabled,native=functions
    failures=[]
    left=x.clone().requires_grad_(True)
    right=x.clone().requires_grad_(True)
    a=_run(ref,left,mask,seed)
    b=_run(calc,right,mask,seed)
    forward,ok=_distance(a,b,atol,rtol)
    if not ok:
        failures.append("FORWARD_MISMATCH")
    pa,pb=(_trainable(f) if compare_parameters else {} for f in (ref,calc))
    require(pa.keys()==pb.keys(),"different parameter sets; provide equivalent wrappers")
    require(a.requires_grad and b.requires_grad,"detached output")
    maximum=masked=0.
    for i in range(vjps):
        vector=torch.randn(a.shape,generator=gen,dtype=a.dtype,device="cpu")
        values=[]
        for y,arg,params in ((a,left,pa),(b,right,pb)):
            gradients=torch.autograd.grad(y,[arg,*[params[k] for k in sorted(params)]],grad_outputs=vector,
                                          retain_graph=i+1<vjps,allow_unused=False)
            values.append(gradients)
            if mask is not None:
                hidden=gradients[0].masked_select(~mask.expand_as(x))
                require(hidden.numel()>0,"no masked inputs")
                masked=max(masked,float(hidden.abs().max().item()))
        for j,(ga,gb) in enumerate(zip(*values)):
            err,ok=_distance(ga,gb,atol,rtol)
            maximum=max(maximum,err)
            if not ok:
                failures.append("INPUT_GRADIENT_MISMATCH" if j==0 else "PARAMETER_GRADIENT_MISMATCH")
    if masked!=0:
        failures.append("MASK_GRADIENT_LEAK")
    with torch.no_grad():
        off=_run(disabled,x.clone(),mask if _takes_mask(disabled) else None,seed)
        baseline=_run(native,x.clone(),mask if _takes_mask(native) else None,seed)
        switch,ok=_distance(baseline,off,1e-6,0.)
        if not ok:
            failures.append("OFF_SWITCH_DRIFT")
    return dict(max_forward_error=forward,max_backward_error=maximum,
                max_masked_gradient=masked if mask is not None else None,off_switch_max_error=switch,
                compared_parameters=len(pa),failures=sorted(set(failures)))


def property_check(reference,candidate,*,disabled,native,seed=2026,lengths=SIZES,
                   prefix=(2,),suffix=(),dtype=None,require_mask=None,vjps=2,atol=1e-6,rtol=1e-5,
                   compare_parameters=True):
    """Check dense floating modules or functions. True in mask means a valid input.

    Shape is (*prefix, length, *suffix), mask is broadcast over suffix axes.
    A unary module without a declared mask contract cannot receive a mask attestation.
    Wrappers may explicitly disable named-parameter matching to compare input derivatives only.
    """
    import torch
    require(type(seed) is int and 0<=seed<2**62 and type(vjps) is int and 2<=vjps<=8,
            "set a nonnegative seed and 2..8 independent vector-Jacobian products")
    require(all(typed(t) and 0<=t<=1e-4 for t in (atol,rtol)), "invalid equivalence tolerances")
    require(require_mask is None or type(require_mask) is bool,"bad mask contract")
    require(type(compare_parameters) is bool,"invalid parameter comparison setting")
    functions=(reference,candidate,disabled,native)
    require(all(map(callable,functions)),"provide four trusted callables")
    for fn in functions:
        if hasattr(fn,"parameters"):
            require(all(t.device.type=="cpu" for t in (*fn.parameters(),*fn.buffers())), "CPU modules only")
    lengths=tuple(lengths)
    require(1<=len(lengths)<=64 and len(lengths)==len(set(lengths)) and all(type(n) is int and n>=2
            for n in lengths), "provide unique sequence lengths")
    require(all(type(n) is int and n>0 for n in (*prefix,*suffix))
            and math.prod((*prefix,*suffix))*max(lengths)<=4_000_000, "oversized property input")
    declared=(_takes_mask(reference),_takes_mask(candidate))
    use_mask=any(declared) or require_mask is True
    if use_mask:
        require(all(declared),"both callables must accept mask=, True means valid")
    if dtype is None:
        dtype=next((p.dtype for f in functions for p in _trainable(f).values()),torch.float64)
    require(dtype in (torch.float16,torch.bfloat16,torch.float32,torch.float64), "unsupported CPU dtype")
    rows,issues=[],[]
    for n in lengths:
        gen=torch.Generator(device="cpu").manual_seed((seed+n)%(2**63))
        shape=(*prefix,n,*suffix)
        x=torch.randn(shape,generator=gen,dtype=dtype,device="cpu")
        mask=None
        if use_mask:
            mask=torch.rand((*prefix,n,*([1]*len(suffix))),generator=gen,device="cpu")>.3
            mask.select(len(prefix),0).fill_(True)
            mask.select(len(prefix),n-1).fill_(False)
        try:
            with torch.enable_grad():
                value=_case(functions,x,mask,seed+n,atol,rtol,vjps,gen,compare_parameters)
        except (RuntimeError,TypeError,ValueError,ArithmeticError,IndexError,AssertionError) as exc:
            value=dict(failures=["EXECUTION_ERROR"],error=type(exc).__name__,detail=str(exc)[:240])
        rows.append(dict(length=n,shape=list(shape),**value))
        issues.extend(f"length {n}: {v}" for v in value["failures"])
    return dict(schema="dl-lean.trusted-property@1",status="fail" if issues else "pass",verified=False,
                checks=rows,failures=issues,seed=seed,vjps=vjps,mask_checked=use_mask,
                compare_parameters=compare_parameters,atol=atol,rtol=rtol,off_tolerance=1e-6,
                covers_registered_lengths=set(SIZES)<=set(lengths),dtype=str(dtype))


def trusted_file(path, *, seed=2026, require_mask=False):
    """The caller explicitly elects to run a trusted file. Not a sandbox or a release certificate."""
    p=Path(path).absolute()
    require(p==p.resolve() and p.suffix==".py" and p.is_file() and not PRIVATE.search(p.as_posix())
            and p.stat().st_nlink==1,"provide a direct trusted .py file")
    sha=digest(p)
    scope=runpy.run_path(str(p),run_name="__dl_lean_trusted__")
    options=scope.get("property_options",{})
    require(type(options) is dict and set(options)<={"prefix","suffix","dtype","vjps","compare_parameters"},
            "invalid property options")
    result=property_check(scope["reference"],scope["candidate"],disabled=scope["disabled"],native=scope["native"],
                          seed=seed,require_mask=require_mask,**options)
    require(digest(p)==sha,"trusted file changed while executing")
    return dict(result,source_sha256=sha)
