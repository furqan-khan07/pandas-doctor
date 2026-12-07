"""PDD012: `[0]` on a Series whose index holds labels, `df.agg({"a": "mean"})[0]`.

On a Series with a non-integer index, pandas 2 treats `s[0]` as a position (with a
FutureWarning). pandas 3 treats it as a label and raises `KeyError`. `.iloc[0]` means the
position on every version.

Reported for results whose index is known to hold labels:

- `.agg({...})` / `.aggregate({...})` with a dict of single functions: indexed by the dict keys
- `.value_counts()`: indexed by the counted values
- a reduction (`.sum()`, `.mean()`, ...) or `.dtypes` on a frame whose columns are named
  strings, such as `pd.DataFrame({"a": ...})` or `pd.read_csv(path)`

A frame built from an array (`pd.DataFrame(arr)`) has integer column labels 0, 1, ..., so
`pd.DataFrame(arr).sum()[0]` is a label lookup that works everywhere and is not reported.
"""

from __future__ import annotations

import re

import libcst as cst

from pandas_doctor.findings import Fix
from pandas_doctor.static.analysis import code, keyword, literal_value
from pandas_doctor.static.rules.base import FileContext
from pandas_doctor.static.rules.frames import FrameRule, single_key, string_columns

REDUCTIONS = frozenset(
    {
        "sum",
        "mean",
        "median",
        "min",
        "max",
        "std",
        "var",
        "sem",
        "prod",
        "count",
        "nunique",
        "any",
        "all",
        "skew",
        "kurt",
        "idxmin",
        "idxmax",
    }
)
# Methods that keep a frame's columns, looked through on the way to the frame.
SAME_COLUMNS = frozenset(
    {"isna", "isnull", "notna", "notnull", "abs", "fillna", "astype", "round", "dropna", "copy"}
)

VALUE_COUNTS_CAVEAT = (
    "Identical when the counted values are not integers. With integer values, `[0]` reads the "
    "count of the value 0 on every pandas version, and `.iloc[0]` the largest count."
)


def _position(node: cst.Subscript) -> str | None:
    """`x[0]` / `x[-1]` -> "0" / "-1"; else None."""
    key = single_key(node)
    if isinstance(key, cst.Integer):
        return key.value
    if (
        isinstance(key, cst.UnaryOperation)
        and isinstance(key.operator, cst.Minus)
        and isinstance(key.expression, cst.Integer)
    ):
        return f"-{key.expression.value}"
    return None


def _method(node: cst.BaseExpression) -> tuple[str, cst.Call] | None:
    if isinstance(node, cst.Call) and isinstance(node.func, cst.Attribute):
        return node.func.attr.value, node
    return None


# Calls whose results are grouped or windowed: `.agg({...})` on them gives a frame.
GROUPERS = frozenset({"groupby", "resample", "rolling", "expanding", "ewm", "pivot_table"})


def _grouped(node: cst.BaseExpression) -> bool:
    while True:
        if isinstance(node, cst.Call):
            if isinstance(node.func, cst.Attribute) and node.func.attr.value in GROUPERS:
                return True
            node = node.func
        elif isinstance(node, (cst.Attribute, cst.Subscript)):
            node = node.value
        else:
            return False


def _across_rows(call: cst.Call) -> bool:
    """A reduction down each column (the default), so the result is indexed by column."""
    axis = keyword(call, "axis")
    return axis is None or literal_value(axis.value) in (0, "index")


def _dict_of_single_functions(call: cst.Call) -> bool:
    if len(call.args) != 1 or call.args[0].keyword is not None:
        return False
    arg = call.args[0].value
    return (
        isinstance(arg, cst.Dict)
        and bool(arg.elements)
        and all(
            isinstance(el, cst.DictElement)
            and isinstance(el.key, cst.SimpleString)
            and not isinstance(el.value, (cst.List, cst.Tuple, cst.Set))
            for el in arg.elements
        )
    )


class PositionalGetitem(FrameRule):
    code = "PDD012"
    name = "positional-getitem"
    summary = (
        "s[0] on a label-indexed Series (value_counts()[0], agg({...})[0]); KeyError on pandas 3"
    )
    fix_safety = "mixed"
    triggers = ("[",)
    # `<one of the methods>(...)[int]` (one level of nested parentheses) or `.dtypes[int]`
    trigger_pattern = re.compile(
        r"(value_counts|agg|aggregate|dtypes|" + "|".join(sorted(REDUCTIONS)) + r")"
        r"(\((?:[^()]|\([^()]*\))*\))?\s*\[\s*-?\d+\s*\]"
    )

    def __init__(self, ctx: FileContext) -> None:
        super().__init__(ctx)
        self.targets: set[int] = set()

    def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
        self.targets.add(id(node.target))

    def visit_AugAssign(self, node: cst.AugAssign) -> None:
        self.targets.add(id(node.target))

    def visit_Subscript(self, node: cst.Subscript) -> None:
        if id(node) in self.targets:
            return
        pos = _position(node)
        if pos is None:
            return
        found = self._labelled(node.value)
        if found is None:
            return
        what, safe = found
        replacement = node.with_changes(
            value=cst.Attribute(value=node.value, attr=cst.Name("iloc"))
        )
        self.report(
            node,
            f"`{what}[{pos}]` looks up the label {pos}, not position {pos}: pandas 2 falls back to "
            "the position with a FutureWarning, pandas 3 raises KeyError",
            suggestion=code(replacement),
            fix=Fix(
                node,
                replacement,
                "use `.iloc`",
                safe=safe,
                caveat=None if safe else VALUE_COUNTS_CAVEAT,
            ),
        )

    def _labelled(self, value: cst.BaseExpression) -> tuple[str, bool] | None:
        """(what to call it, whether `.iloc` is identical on pandas 2) when `value` is a
        Series indexed by labels; None when it isn't known to be."""
        found = _method(value)
        if found is not None:
            name, call = found
            if _grouped(call.func):
                return None
            if name in {"agg", "aggregate"} and _dict_of_single_functions(call):
                return f".{name}({{...}})", True
            if name == "value_counts":
                return ".value_counts()", False
            if (
                name in REDUCTIONS and _across_rows(call) and self._named_frame(call.func.value)  # type: ignore[attr-defined]
            ):
                return f".{name}()", True
            return None
        if (
            isinstance(value, cst.Attribute)
            and value.attr.value == "dtypes"
            and self._named_frame(value.value)
        ):
            return ".dtypes", True
        return None

    def _named_frame(self, node: cst.BaseExpression) -> bool:
        while (found := _method(node)) is not None and found[0] in SAME_COLUMNS:
            node = found[1].func.value  # type: ignore[attr-defined]
        return string_columns(self.frame_facts(), node)
