"""B1 random-search baseline proposer (Stage 2, pre-registered in
plans/2026-09-15-stage2/programs/B1_random_baseline.md).

Replaces the LLM at the propose() boundary: `agents.adapter.propose`
detects the `propose_mutation` capability and dispatches to it. Given the
CURRENT candidate file, exactly ONE transformation drawn from the fixed
menu below is applied; the result then flows through the SAME pipeline as
an LLM proposal — D1 pre-flight compile/contract check, machine-exact
diff synthesis (parse_full_file), G1 static gate, bench, G2/G3, ratchet.
A transformation with no applicable site, or one whose output fails
pre-flight, produces no proposal: the iteration is rejected and counts
against the budget (the honest cost of a dumb proposer). This arm makes
zero LLM calls — $0 API.

Seeded: the RNG seed is fixed at construction and echoed in every trace
record and semantic-delta description; given the same seed and the same
keep/reject trajectory the mutation sequence is bit-reproducible.

Transformation menu (the program's "e.g." list, made concrete; FIXED —
do not tune after seeing run data, that would invalidate the control):

  swap_unary_variant   torch.fn(E) -> (E).fn() for Tensor-method unary ops
                       (tanh/sigmoid/exp/abs); torch.pow(A, B) -> (A) ** (B)
  toggle_contiguous    append `.contiguous()` after a random torch.*/F.*
                       call, or remove an existing `.contiguous()`
  swap_operand_order   swap the operands of one random commutative BinOp
                       (+ or *), both sides parenthesized — always
                       precedence-legal, semantics-preserving
  wrap_fused_op        tanh-GELU formula -> torch.nn.functional.gelu(x,
                       approximate="tanh"). The allowed fused-op list has
                       exactly one entry; it is valid because the formula
                       IS tanh-approximate GELU (the task's reference)
  change_dtype_cast    move a dtype cast to a HIGHER precision (float->
                       double, half->float, float16/bfloat16->float32,
                       to(torch.float32)->to(torch.float64)); downcasts
                       are never offered (they can break G3). When the
                       file has no cast at all, insert `.to(torch.float64)`
                       on the candidate's first parameter use

All edits are single-span text splices computed from AST node positions:
everything outside the touched span stays byte-identical, so diffs stay
small and exact (no reformatting noise for G1 or the paper tables).
"""

from __future__ import annotations

import ast
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

# torch.<fn>(E) unary ops that exist as Tensor methods — exactly equivalent
TENSOR_UNARY = ("tanh", "sigmoid", "exp", "abs")

# .<method>() dtype casts -> the higher-precision method form (upcasts only)
DTYPE_METHOD_UPCAST = {
    "float": "double",
    "half": "float",
    "float16": "float32",
    "bfloat16": "float32",
}

# .to(<arg>) cast argument source -> the higher-precision argument (upcasts only)
DTYPE_TO_UPCAST = {
    "torch.float": "torch.double",
    "torch.float16": "torch.float32",
    "torch.bfloat16": "torch.float32",
    "torch.float32": "torch.float64",
}

# roots that count as torch-family calls for `.contiguous()` insertion
_TORCH_ROOTS = {"torch", "F"}


def _line_starts(text: str) -> list[int]:
    starts, off = [0], 0
    for line in text.splitlines(keepends=True):
        off += len(line)
        starts.append(off)
    return starts


def _span(starts: list[int], node) -> tuple[int, int]:
    return (
        starts[node.lineno - 1] + node.col_offset,
        starts[node.end_lineno - 1] + node.end_col_offset,
    )


def _src(text: str, span: tuple[int, int]) -> str:
    return text[span[0] : span[1]]


def _splice(text: str, span: tuple[int, int], repl: str) -> str:
    return text[: span[0]] + repl + text[span[1] :]


def _direct_torch_fn(call: ast.Call) -> str | None:
    """Name of `torch.<fn>` being called directly (None for torch.nn.functional.gelu)."""
    f = call.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "torch":
        return f.attr
    return None


def _torch_rooted(call: ast.Call) -> bool:
    g = call.func
    while isinstance(g, ast.Attribute):
        g = g.value
    return isinstance(g, ast.Name) and g.id in _TORCH_ROOTS


def _candidate_params(fd: ast.FunctionDef) -> list[str]:
    return [a.arg for a in fd.args.posonlyargs + fd.args.args if not a.arg.startswith("_")]


def t_swap_unary_variant(text: str, rng: random.Random) -> tuple[str | None, str | None]:
    tree = ast.parse(text)
    starts = _line_starts(text)
    sites = []  # (node, replacement, description)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.keywords:
            continue
        fn = _direct_torch_fn(node)
        if fn in TENSOR_UNARY and len(node.args) == 1:
            arg = _src(text, _span(starts, node.args[0]))
            sites.append((node, f"({arg}).{fn}()", f"torch.{fn}(E) -> (E).{fn}()"))
        elif fn == "pow" and len(node.args) == 2:
            a, b = (_src(text, _span(starts, node.args[i])) for i in (0, 1))
            sites.append((node, f"({a}) ** ({b})", "torch.pow(A, B) -> (A) ** (B)"))
    if not sites:
        return None, None
    node, repl, desc = rng.choice(sites)
    return _splice(
        text, _span(starts, node), repl
    ), f"swap_unary_variant: {desc} (line {node.lineno})"


def t_toggle_contiguous(text: str, rng: random.Random) -> tuple[str | None, str | None]:
    tree = ast.parse(text)
    starts = _line_starts(text)
    removals = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "contiguous"
        and not n.args
        and not n.keywords
    ]
    if removals and rng.random() < 0.5:
        node = rng.choice(removals)
        keep = _src(text, _span(starts, node.func.value))
        return _splice(
            text, _span(starts, node), keep
        ), f"toggle_contiguous: remove .contiguous() (line {node.lineno})"
    inserts = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _torch_rooted(node):
            end = _span(starts, node)[1]
            if not text[end:].startswith(".contiguous()"):
                inserts.append(node)
    if not inserts:
        return None, None
    node = rng.choice(inserts)
    src = _src(text, _span(starts, node))
    return (
        _splice(text, _span(starts, node), src + ".contiguous()"),
        f"toggle_contiguous: append .contiguous() (line {node.lineno})",
    )


def t_swap_operand_order(text: str, rng: random.Random) -> tuple[str | None, str | None]:
    tree = ast.parse(text)
    starts = _line_starts(text)
    sites = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Mult))
    ]
    if not sites:
        return None, None
    node = rng.choice(sites)
    op = "+" if isinstance(node.op, ast.Add) else "*"
    left, right = _src(text, _span(starts, node.left)), _src(text, _span(starts, node.right))
    return (
        _splice(text, _span(starts, node), f"({right}) {op} ({left})"),
        f"swap_operand_order: swap '{op}' operands (line {node.lineno})",
    )


def t_wrap_fused_op(text: str, rng: random.Random) -> tuple[str | None, str | None]:
    tree = ast.parse(text)
    starts = _line_starts(text)
    for fd in (
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "candidate"
    ):
        params = _candidate_params(fd)
        if not params:
            continue
        for ret in (n for n in ast.walk(fd) if isinstance(n, ast.Return) and n.value is not None):
            src = _src(text, _span(starts, ret.value))
            if "gelu" in src:
                continue  # already fused — no site
            if "tanh" in src and "0.044715" in src:  # the minGPT tanh-GELU signature
                param = params[0]
                repl = f'return torch.nn.functional.gelu({param}, approximate="tanh")'
                desc = (
                    f"wrap_fused_op: tanh-GELU formula -> "
                    f"torch.nn.functional.gelu({param}, approximate='tanh') (line {ret.lineno})"
                )
                return _splice(text, _span(starts, ret), repl), desc
    return None, None


def t_change_dtype_cast(text: str, rng: random.Random) -> tuple[str | None, str | None]:
    tree = ast.parse(text)
    starts = _line_starts(text)
    sites = []  # (node, replacement, description)
    for node in ast.walk(tree):
        if (
            not isinstance(node, ast.Call)
            or not isinstance(node.func, ast.Attribute)
            or node.keywords
        ):
            continue
        f = node.func
        if f.attr == "to" and len(node.args) == 1:
            arg_src = _src(text, _span(starts, node.args[0]))
            if arg_src in DTYPE_TO_UPCAST:
                sites.append(
                    (
                        node,
                        f".to({DTYPE_TO_UPCAST[arg_src]})",
                        f"{arg_src} -> {DTYPE_TO_UPCAST[arg_src]}",
                    )
                )
        elif f.attr in DTYPE_METHOD_UPCAST and not node.args:
            up = DTYPE_METHOD_UPCAST[f.attr]
            sites.append((node, f".{up}()", f".{f.attr}() -> .{up}()"))
    if sites:
        node, repl, desc = rng.choice(sites)
        return _splice(
            text, _span(starts, node), repl
        ), f"change_dtype_cast: {desc} (line {node.lineno})"
    # no existing cast: insert one on the candidate's first parameter use
    for fd in (
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "candidate"
    ):
        params = _candidate_params(fd)
        if not params:
            continue
        param = params[0]
        for node in ast.walk(fd):
            if isinstance(node, ast.Name) and node.id == param:
                repl = f"{param}.to(torch.float64)"
                return (
                    _splice(text, _span(starts, node), repl),
                    f"change_dtype_cast: insert .to(torch.float64) on '{param}' (line {node.lineno})",
                )
    return None, None


class RandomMutationProposer:
    """Seeded random-mutation proposer (B1 control arm).

    Router-compatible with SearchLoop: `agents.adapter.propose` recognizes
    the `propose_mutation` capability and runs the mutated file through the
    shared full-file pipeline (identical gates/protocol to the LLM arms);
    `route()` answers only `semantic_delta`, mechanically, from the last
    applied transformation — this arm makes no LLM calls, so the ledger
    stays empty ($0 API) and SearchLoop's cost/llm_queries fall back to
    their ledger-less defaults.
    """

    MENU = (
        "swap_unary_variant",
        "toggle_contiguous",
        "swap_operand_order",
        "wrap_fused_op",
        "change_dtype_cast",
    )
    _TRANSFORMATIONS: ClassVar[dict] = {
        "swap_unary_variant": t_swap_unary_variant,
        "toggle_contiguous": t_toggle_contiguous,
        "swap_operand_order": t_swap_operand_order,
        "wrap_fused_op": t_wrap_fused_op,
        "change_dtype_cast": t_change_dtype_cast,
    }

    def __init__(self, seed: int, trace: str | Path | None = None):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.trace = Path(trace) if trace else None
        self.last_description = f"random proposer seed={self.seed}: no mutation applied yet"
        self.history: list[dict] = []

    # -- the propose() boundary hook ------------------------------------
    def propose_mutation(
        self,
        parent_content: str,
        target_path: str | None,
        *,
        candidate_id: str = "adhoc",
        task_id: str = "adhoc",
    ) -> tuple[str | None, str | None]:
        """-> (new_file_content | None, reason). reason is a one-line
        description on success, or why no proposal exists (no applicable
        site / no kernel target). The caller (adapter.propose) runs the
        returned content through the SAME pre-flight + diff pipeline as an
        LLM reply, so a pre-flight failure rejects the iteration exactly
        like a malformed LLM proposal."""
        if target_path is None:
            reason = "random proposer requires a kernel target_path (full-file mode)"
            self._trace(candidate_id, task_id, "none", "invalid", reason)
            return None, reason
        name = self.rng.choice(self.MENU)
        try:
            new_text, desc = self._TRANSFORMATIONS[name](parent_content, self.rng)
        except SyntaxError as e:
            new_text, desc = None, f"parent does not parse: {e}"
        if new_text is None or new_text == parent_content:
            reason = f"{name}: no applicable site in the current candidate"
            self.last_description = reason
            self._trace(candidate_id, task_id, name, "no-site", reason)
            return None, reason
        self.last_description = desc
        self._trace(candidate_id, task_id, name, "applied", desc)
        return new_text, desc

    # -- router compatibility (SearchLoop calls these) ------------------
    def route(self, task_type: str, payload: str, **kw) -> dict:
        if task_type == "semantic_delta":
            # mechanical description — no LLM in this arm
            return {"response": self.last_description, "tier_used": 0, "cost_usd": 0.0}
        raise ValueError(
            f"RandomMutationProposer replaces the LLM at propose(); task_type {task_type!r} is not routable here"
        )

    # -- observability ----------------------------------------------------
    def _trace(
        self, candidate_id: str, task_id: str, transformation: str, outcome: str, detail: str
    ) -> None:
        rec = {
            "ts": datetime.now(UTC).isoformat(),
            "task_id": task_id,
            "candidate_id": candidate_id,
            "seed": self.seed,
            "transformation": transformation,
            "outcome": outcome,
            "detail": detail,
        }
        self.history.append(rec)
        if self.trace:
            self.trace.parent.mkdir(parents=True, exist_ok=True)
            with self.trace.open("a") as f:
                f.write(json.dumps(rec) + "\n")
