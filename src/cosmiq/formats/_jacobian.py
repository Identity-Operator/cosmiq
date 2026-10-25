"""∂slots/∂parameters with autograd, for `formats.dumps(schedule, jacobian_wrt=...)`.

By default the Jacobian is per row (`affine: false`): exact at the parameters it was
computed at, and nowhere else. `affine: true` (one shared J and an intercept s₀, so that
slots = s₀ + J·θ at any θ) is written only when the caller passes `assume_affine=True`,
promising that drive() has no value-dependent control flow, and these checks also pass:

1. **The graph.** Every autograd node between the slots and the parameters is an affine
   operation (adds, subtractions, negation, products and quotients by constants, indexing,
   stacking, reshapes, dtype casts, sums). A product of two parameter-dependent tensors, a
   quotient by one, or any other function (sigmoid, abs, clamp, ...) makes it non-affine.
   Branches that don't lead to a parameter are ignored.
2. **The numbers.** J is the same in every row, and so is the intercept s₀ = s - J·θ.
3. **The rounding.** `discretize` moved no free slot. Its straight-through node records
   what it moved; when a free slot moved, the rows are the rounded values, not s₀ + J·θ,
   so the Jacobian is per row (`affine: false`).

These are necessary, not sufficient. Autograd records the one evaluation it saw: a branch
taken in plain Python (`min(w, cap)`, an `if` on a value) leaves no node, so a piecewise map
looks affine. Hence the opt-in. With `affine: true`, rows = s₀ + J·θ exactly at the written
θ, s₀ is the continuous intercept, and a server evaluating s₀ + J·θ at other parameters
relies on the caller's promise and must discretise the result (plan §4.6).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from cosmiq._errors import FormatError
from cosmiq._schedule import Schedule
from cosmiq.formats._document import SlotIndex
from cosmiq.formats._models import MAX_PARAMETERS

_AFFINE = frozenset(
    {
        "AddBackward0",
        "AddBackward1",
        "AliasBackward0",
        "AsStridedBackward0",
        "CatBackward0",
        "CloneBackward0",
        "CopySlices",
        "DivBackward1",
        "ExpandBackward0",
        "IndexBackward0",
        "MeanBackward0",
        "MeanBackward1",
        "MulBackward1",
        "_StraightThroughBackward",
        "NegBackward0",
        "PermuteBackward0",
        "RepeatBackward0",
        "ReshapeAliasBackward0",
        "SelectBackward0",
        "SliceBackward0",
        "SqueezeBackward0",
        "SqueezeBackward1",
        "SqueezeBackward2",
        "SqueezeBackward3",
        "StackBackward0",
        "SubBackward0",
        "SubBackward1",
        "SumBackward0",
        "SumBackward1",
        "TBackward0",
        "ToCopyBackward0",
        "TransposeBackward0",
        "UnbindBackward0",
        "UnsafeViewBackward0",
        "UnsqueezeBackward0",
        "ViewBackward0",
    }
)
"""Autograd nodes that are affine in every input."""


def _names(wrt: Mapping[str, torch.Tensor]) -> tuple[list[str], list[torch.Tensor]]:
    names: list[str] = []
    tensors: list[torch.Tensor] = []
    for key, tensor in wrt.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"jacobian_wrt[{key!r}] must be a tensor, not {type(tensor).__name__}")
        if not tensor.requires_grad:
            raise FormatError(
                f"jacobian_wrt[{key!r}] doesn't require grad, so autograd can't say how the "
                f"slots depend on it: leave it out, or make it a parameter"
            )
        tensors.append(tensor)
        if tensor.dim() == 0:
            names.append(key)
        else:
            for flat in range(tensor.numel()):
                where = np.unravel_index(flat, tuple(tensor.shape))
                names.append(f"{key}[{','.join(str(int(i)) for i in where)}]")
    if len(names) > MAX_PARAMETERS:
        raise FormatError(f"{len(names)} parameters, above the limit of {MAX_PARAMETERS}")
    return names, tensors


def jacobian(
    schedule: Schedule, wrt: Mapping[str, torch.Tensor], index: SlotIndex, *, assume_affine: bool
) -> dict[str, Any]:
    """The `jacobian` section of the document; affine only on request (module docstring)."""
    names, tensors = _names(wrt)
    slots = [schedule.channels[name].values[:, k] for name, k in index]
    batch, width = schedule.batch_size, len(slots)
    sizes = [t.numel() for t in tensors]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    matrices = np.zeros((batch, width, len(names)))
    for j, slot in enumerate(slots):
        for b in range(batch):
            value = slot[b]
            if not value.requires_grad or not tensors:
                continue
            grads = torch.autograd.grad(value, tensors, retain_graph=True, allow_unused=True)
            for i, grad in enumerate(grads):
                if grad is not None:
                    flat = grad.detach().to(torch.float64).reshape(-1).cpu().numpy()
                    matrices[b, j, offsets[i] : offsets[i + 1]] = flat

    theta = np.concatenate(
        [t.detach().to(torch.float64).reshape(-1).cpu().numpy() for t in tensors] or [np.zeros(0)]
    )
    values = (
        np.stack([s.detach().cpu().numpy() for s in slots], axis=1)
        if slots
        else np.zeros((batch, 0))
    )
    intercepts = values - np.einsum("bsp,p->bs", matrices, theta)
    shared = all(np.array_equal(matrices[0], m) for m in matrices[1:])
    same_intercept = all(np.array_equal(intercepts[0], c) for c in intercepts[1:])
    roots = [s.grad_fn for s in slots if s.grad_fn is not None]
    moved = any(_rounded(schedule, name, k) for name, k in index)
    affine = (
        assume_affine and shared and same_intercept and not moved and _affine_graph(roots, tensors)
    )
    if affine:
        return {
            "parameters": names,
            "affine": True,
            "matrix": _sparse(matrices[0]),
            "intercept": intercepts[0].tolist(),
            "values": theta.tolist(),
            "per_row": None,
        }
    return {
        "parameters": names,
        "affine": False,
        "matrix": None,
        "intercept": None,
        "values": None,
        "per_row": [_sparse(m) for m in matrices],
    }


def _rounded(schedule: Schedule, name: Any, k: int) -> bool:
    """True when discretize's straight-through rounding moved slot k of `name`."""
    moved = getattr(schedule.channels[name].values.grad_fn, "moved", None)
    return moved is not None and bool(moved[:, k].any())


def _sparse(matrix: np.ndarray[Any, Any]) -> dict[str, list[Any]]:
    rows, columns = np.nonzero(matrix)
    return {
        "rows": rows.tolist(),
        "columns": columns.tolist(),
        "values": matrix[rows, columns].tolist(),
    }


def _affine_graph(roots: list[Any], targets: list[torch.Tensor]) -> bool:
    """True when every node on a path from `roots` to `targets` is affine (see the module
    docstring). Iterative, so deep graphs don't hit the recursion limit."""
    leaves = {id(t) for t in targets if t.grad_fn is None}
    stops = {t.grad_fn for t in targets if t.grad_fn is not None}
    reaches: dict[Any, bool] = {}
    stack: list[tuple[Any, bool]] = [(root, False) for root in roots]
    while stack:
        node, expanded = stack.pop()
        if node in reaches:
            continue
        children = [child for child, _ in node.next_functions if child is not None]
        if node in stops:
            reaches[node] = True
        elif not children:
            reaches[node] = id(getattr(node, "variable", None)) in leaves
        elif expanded:
            reaches[node] = any(reaches[child] for child in children)
        else:
            stack.append((node, True))
            stack.extend((child, False) for child in children if child not in reaches)
    for node, reached in reaches.items():
        if not reached or node in stops or not node.next_functions:
            continue
        name = node.name()
        inputs = [
            reaches.get(child, False) for child, _ in node.next_functions if child is not None
        ]
        if name == "MulBackward0":
            if sum(inputs) > 1:
                return False
        elif name == "DivBackward0":
            denominator = node.next_functions[1][0]
            if denominator is not None and reaches[denominator]:
                return False
        elif name not in _AFFINE:
            return False
    return True
