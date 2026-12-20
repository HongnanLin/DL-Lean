"""Replay a bounded subset of tensor formulas and label parsers without importing user code.

This is deliberately a small expression interpreter. No exec, imports, callable
lookup on user objects or deserialization of Python objects in the release gate.
Unsupported functions must be separated into testable pure kernels.
"""

from __future__ import annotations

import ast
import math
import operator
from pathlib import Path

import numpy as np

from . import checks_l1_l2 as checks
from .documents import loads
from .evidence import digest, require

_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_MATH = {
    name: getattr(np, name)
    for name in (
        "abs",
        "exp",
        "log",
        "log1p",
        "sqrt",
        "tanh",
        "sin",
        "cos",
        "square",
        "maximum",
        "minimum",
        "clip",
    )
}
_TEXT = {
    name: getattr(str, name)
    for name in ("strip", "lower", "upper", "casefold", "startswith", "endswith")
}


def _small(value):
    if isinstance(value, np.ndarray):
        require(value.dtype.kind in "bifu" and value.size <= 4096, "unexpected shape or dtype")
    elif isinstance(value, str):
        require(len(value) <= 2048, "long literal")
    elif type(value) is int:
        require(value.bit_length() <= 128, "large integer")
    return value


def _matmul(a, b):
    require(
        all(isinstance(x, np.ndarray) and x.ndim == 2 for x in (a, b)),
        "matrix products require two rank-2 tensors",
    )
    require(
        a.shape[1] == b.shape[0]
        and a.shape[0] * b.shape[1] <= 4096
        and a.shape[0] * a.shape[1] * b.shape[1] <= 262144,
        "invalid or oversized matrix product",
    )
    return _small(a @ b)


def _reduce(fn, value, args, kwargs):
    require(
        isinstance(value, np.ndarray) and len(args) <= 1 and not (args and "axis" in kwargs),
        "one tensor and optional axis required",
    )
    axis = args[0] if args else kwargs.get("axis")
    keep = kwargs.get("keepdims", False)
    require((axis is None or type(axis) is int) and type(keep) is bool, "invalid reduction options")
    return _small(
        {"sum": np.sum, "mean": np.mean, "max": np.max, "min": np.min}[fn](
            value, axis=axis, keepdims=keep
        )
    )


def _value(node, env):
    def get(x):
        return _value(x, env)

    if isinstance(node, ast.Name):
        require(node.id in env, "only local variables are supported")
        return env[node.id]
    if isinstance(node, ast.Constant):
        require(type(node.value) in (str, int, float, type(None), bool), "unsupported constant")
        return _small(node.value)
    if isinstance(node, ast.IfExp):
        return get(node.body if get(node.test) else node.orelse)
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd, ast.Not):
        return {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}[
            type(node.op)
        ](get(node.operand))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        return _matmul(get(node.left), get(node.right))
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        a, b = get(node.left), get(node.right)
        require(
            all(isinstance(x, (int, float, np.number, np.ndarray)) for x in (a, b)),
            "numeric operands required",
        )
        require(math.prod(np.broadcast_shapes(np.shape(a), np.shape(b))) <= 4096, "large broadcast")
        if isinstance(node.op, ast.Pow):
            require(type(b) in (int, float) and abs(b) <= 8, "power must be a small scalar")
        return _small(_ARITHMETIC[type(node.op)](a, b))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        a, b = get(node.left), get(node.comparators[0])
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            require(
                math.prod(np.broadcast_shapes(np.shape(a), np.shape(b))) <= 4096, "large comparison"
            )
        return _small(_COMPARE[type(node.ops[0])](a, b))
    if isinstance(node, ast.Attribute) and node.attr == "T":
        value = get(node.value)
        require(isinstance(value, np.ndarray) and value.ndim == 2, "transpose requires a matrix")
        return value.T
    if isinstance(node, ast.Attribute) and node.attr == "shape":
        value = get(node.value)
        require(type(value) is np.ndarray, "shape requires a tensor")
        return value.shape
    if isinstance(node, ast.Dict):
        require(
            all(isinstance(k, ast.Constant) and type(k.value) is str for k in node.keys),
            "map needs string keys",
        )
        keys = [get(k) for k in node.keys]
        require(len(set(keys)) == len(keys), "duplicate key")
        return dict(zip(keys, map(get, node.values)))
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(get(v) for v in node.elts)
    if isinstance(node, ast.Slice):
        return slice(
            *(get(v) if v is not None else None for v in (node.lower, node.upper, node.step))
        )
    if isinstance(node, ast.Subscript):
        key = get(node.slice)
        require(
            all(type(x) in (int, slice) for x in (key if isinstance(key, tuple) else (key,))),
            "unsupported index",
        )
        return _small(get(node.value)[key])
    if isinstance(node, ast.Call):
        require(
            all(k.arg in ("axis", "keepdims") for k in node.keywords)
            and len({k.arg for k in node.keywords}) == len(node.keywords),
            "unsupported keyword",
        )
        kwargs = {k.arg: get(k.value) for k in node.keywords}
        args = [get(v) for v in node.args]
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("sum", "mean", "max", "min"):
            owner = node.func.value
            if isinstance(owner, ast.Name) and owner.id == "np":
                require(args, "missing tensor")
                value = args.pop(0)
            else:
                value = get(owner)
            return _reduce(node.func.attr, value, args, kwargs)
        require(not kwargs, "only reductions support axis and keepdims")
        if isinstance(node.func, ast.Name) and node.func.id == "abs" and len(args) == 1:
            return abs(args[0])
        if isinstance(node.func, ast.Attribute):
            base, fn = node.func.value, node.func.attr
            if isinstance(base, ast.Name) and base.id == "np" and fn == "matmul":
                require(len(args) == 2, "matmul expects two tensors")
                return _matmul(*args)
            if isinstance(base, ast.Name) and base.id == "np" and fn in _MATH:
                require(
                    "np" not in env
                    and 1
                    <= len(args)
                    <= (3 if fn == "clip" else 2 if fn in ("maximum", "minimum") else 1),
                    "unsupported arguments",
                )
                require(
                    all(isinstance(x, (float, int, np.ndarray, np.number)) for x in args),
                    "invalid numerical arguments",
                )
                require(
                    math.prod(np.broadcast_shapes(*(np.shape(x) for x in args))) <= 4096,
                    "large broadcast",
                )
                return _small(_MATH[fn](*args))
            value = get(base)
            if type(value) is str and fn in _TEXT:
                return _TEXT[fn](value, *args)
            if type(value) is dict and fn == "get":
                return value.get(*args)
    raise ValueError(
        f"unsupported expression {type(node).__name__} at line {getattr(node, 'lineno', '?')}"
    )


def kernel(path, symbol):
    require(
        path.suffix == ".py" and path.stat().st_size <= 128 * 1024, "expected a small .py kernel"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == symbol]
    require(len(definitions) == 1, "expected one named kernel")
    for node in tree.body:
        if isinstance(node, ast.Import) and len(node.names) == 1:
            alias = node.names[0]
            require(
                alias.name == "numpy" and alias.asname == "np",
                "only import numpy as np is supported",
            )
        else:
            require(
                isinstance(node, ast.FunctionDef)
                or isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant),
                "kernel file must contain only functions and a NumPy import",
            )
    fn = definitions[0]
    require(
        not any(isinstance(n, ast.FunctionDef) and n.name in ("np", "abs") for n in tree.body),
        "restricted binding is shadowed",
    )
    if any(isinstance(n, ast.Name) and n.id == "np" for n in ast.walk(fn)):
        require(any(isinstance(n, ast.Import) for n in tree.body), "missing import numpy as np")
    require(
        not fn.decorator_list
        and not fn.args.vararg
        and not fn.args.kwarg
        and not fn.args.kwonlyargs
        and not fn.args.defaults
        and len(list(ast.walk(fn))) <= 256,
        "use a small undecorated kernel with explicit positional inputs",
    )
    names = [x.arg for x in fn.args.posonlyargs + fn.args.args]
    require(len(set(names)) == len(names) and not set(names) & {"np", "abs"}, "ambiguous arguments")
    body = fn.body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    require(body and isinstance(body[-1], ast.Return), "kernel must finish with a return")

    def evaluate(*args):
        require(len(args) == len(names), "wrong kernel arity")
        env = dict(zip(names, args))
        for node in body[:-1]:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id not in ("np", "abs")
            ):
                env[node.targets[0].id] = _value(node.value, env)
            elif (
                isinstance(node, ast.If)
                and len(node.body) == 1
                and isinstance(node.body[0], ast.Return)
                and not node.orelse
            ):
                if _value(node.test, env):
                    return _value(node.body[0].value, env)
            else:
                raise ValueError("unsupported kernel statement")
        return _value(body[-1].value, env)

    return evaluate


def run(name, paths):
    require(paths[0].stat().st_size <= 16384, "oversize check specification")
    spec = loads(paths[0].read_bytes())
    require(type(spec) is dict, "expected a check specification")
    fn = kernel(paths[-1], spec["function"])
    if name == "parser_check":
        require(set(spec) == {"function", "mode"}, "unexpected parser option")
        result = checks.run_eval_mutate(fn, mode=spec["mode"])
        result.update(check=name, mode=spec["mode"])
    else:
        shapes = spec["shapes"]
        require(
            type(shapes) is list
            and 1 <= len(shapes) <= 4
            and all(
                isinstance(s, list)
                and 0 < len(s) <= 6
                and all(type(n) is int and 0 < n <= 64 for n in s)
                for s in shapes
            )
            and all(
                sum(math.prod(s) for s in group) <= 128
                for group in (shapes, checks._alternate_shapes(shapes))
            ),
            "use small nonempty shapes for complete finite-difference coverage",
        )
        if name == "eq_check":
            require(
                set(spec) == {"function", "reference", "shapes"}, "unexpected equivalence option"
            )
            ref = kernel(paths[1], spec["reference"])
            result = checks.run_eq_check(ref, fn, shapes=shapes, backend="numpy")
        else:
            require(
                name == "grad_check"
                and set(spec) <= {"function", "shapes", "masked_indices", "nonnegative"},
                "unexpected gradient option",
            )
            require(
                type(spec.get("masked_indices", [])) is list
                and type(spec.get("nonnegative", False)) is bool,
                "invalid gradient options",
            )
            fixed = [
                np.random.default_rng(4021 + i).standard_normal(shape)
                for i, shape in enumerate(shapes)
            ]

            def verify_input(i):
                def apply(x):
                    return fn(*[x if j == i else value for j, value in enumerate(fixed)])

                return checks.run_grad_check(
                    apply,
                    input_shape=shapes[i],
                    masked_slices=spec.get("masked_indices") if i == 0 else None,
                    require_nonnegative_output=spec.get("nonnegative", False),
                    backend="numpy",
                    seed=2026 + i,
                )

            inputs = [verify_input(i) for i in range(len(shapes))]
            failures = [
                f"input {i}: {error}" for i, r in enumerate(inputs) for error in r["failures"]
            ]
            result = dict(
                inputs[0], inputs=inputs, failures=failures, status="fail" if failures else "pass"
            )
    result.update(
        engine="bounded-expression@1",
        sha256=[digest(p) for p in paths],
        scorer_sha256=digest(Path(__file__)),
    )
    return result
