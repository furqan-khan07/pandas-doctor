"""PDD010: writing through a column, `df["a"].loc[mask] = v`.

`df["a"]` is a new Series. Under Copy-on-Write, always on in pandas 3, a write into it never
reaches `df`: the line does nothing except emit a `ChainedAssignmentError` warning. The fix
writes to the frame in one step, `df.loc[mask, "a"] = v`.

Covered spellings: `df["a"].loc[m]`, `df["a"].iloc[i]`, `df["a"].at[i]`, `df["a"][m]` and
`df.a.loc[m]`, as `=` or augmented (`-=`) targets.

The same spelling is fine on a dict of frames (`net["res_gen"].loc[m] = v` writes into the
frame the dict holds) and on an object holding a frame (`self.data.loc[m] = v`). So the rule
only reports when the code around it shows `df` is a DataFrame (see `rules.frames`), and
skips two-key writes like `x[k].loc[:, "c"] = v`, which only make sense when `x[k]` is a frame.
"""

from __future__ import annotations

import re

import libcst as cst

from pandas_doctor.findings import Fix
from pandas_doctor.static.analysis import code
from pandas_doctor.static.rules.frames import (
    ATTR_FORM_ATTRS,
    NOT_COLUMNS,
    STRONG_ATTRS,
    WEAK_ATTRS,
    FrameRule,
    column_key,
    simple,
    single_key,
)

_INDEXERS = {"loc", "iloc", "at", "iat"}

CAVEAT = (
    "On pandas 2 without Copy-on-Write the original wrote to the frame too, unless the new values "
    "changed the column's dtype; then only this rewrite does."
)


def _column(node: cst.BaseExpression) -> tuple[cst.BaseExpression, str] | None:
    """`df["a"]` -> (`df`, `"a"`); `df.a` -> (`df`, `"a"` quoted); else None."""
    if isinstance(node, cst.Subscript):
        key = single_key(node)
        if key is not None and column_key(key) and simple(node.value):
            return node.value, code(key)
    if (
        isinstance(node, cst.Attribute)
        and node.attr.value not in NOT_COLUMNS
        and simple(node.value)
    ):
        return node.value, f'"{node.attr.value}"'
    return None


class ChainedAssignment(FrameRule):
    code = "PDD010"
    name = "chained-assignment"
    summary = "Write through a column (df['a'].loc[m] = v); does nothing on pandas 3"
    fix_safety = "unsafe"
    triggers = ("[",)
    # an indexer after a column (`][`, `].loc[`, `.a.loc[`), then `]` and `=` or `op=` later on the line
    trigger_pattern = re.compile(
        r"(\](\.(loc|iloc|at|iat))?|\w\.\w+\.(loc|iloc|at|iat))\[.*\]\s*([-+*/%&|^@]|//|\*\*|<<|>>)?=(?!=)"
    )

    def visit_Assign(self, node: cst.Assign) -> None:
        for target in node.targets:
            self._check(target.target, "=")

    def visit_AugAssign(self, node: cst.AugAssign) -> None:
        self._check(node.target, code(node.operator))

    def _check(self, target: cst.BaseExpression, op: str) -> None:
        if not isinstance(target, cst.Subscript):
            return
        rows = single_key(target)
        if rows is None and not (
            len(target.slice) == 1 and isinstance(target.slice[0].slice, cst.Slice)
        ):
            return  # `x[k].loc[a, b]`: `x[k]` is a frame, so this is not a column write
        inner = target.value
        indexer = None
        if isinstance(inner, cst.Attribute) and inner.attr.value in _INDEXERS:
            indexer = inner.attr.value
            inner = inner.value
        found = _column(inner)
        if found is None:
            return
        frame, col = found
        if indexer is None and isinstance(inner, cst.Attribute):
            return  # `obj.attr[k] = v` is an ordinary item write on whatever `attr` is
        if indexer is None:
            signals = STRONG_ATTRS
        elif isinstance(inner, cst.Attribute):
            signals = ATTR_FORM_ATTRS
        else:
            signals = WEAK_ATTRS
        if not self.frame_facts().is_frame(code(frame), signals):
            return
        rows_code = code(target.slice[0].slice)
        frame_code = code(frame)
        written = f"{code(inner)}{'.' + indexer if indexer else ''}[{rows_code}]"
        message = (
            f"`{written} {op} ...` writes to a temporary Series, not to `{frame_code}`; "
            "on pandas 3 (Copy-on-Write) it does nothing"
        )
        if indexer in (None, "loc"):
            new = f"{frame_code}.loc[{rows_code}, {col}]"
        elif indexer == "at":
            new = f"{frame_code}.at[{rows_code}, {col}]"
        else:
            new = f"{frame_code}.{indexer}[{rows_code}, {frame_code}.columns.get_loc({col})]"
        fix = None
        if indexer == "loc":
            fix = Fix(
                target,
                cst.parse_expression(new),
                "write through the frame",
                safe=False,
                caveat=CAVEAT,
            )
        note = None
        if indexer is None:
            note = (
                f"`.loc` looks up labels; if `{rows_code}` is a position, use "
                f"`{frame_code}.iloc[{rows_code}, {frame_code}.columns.get_loc({col})]`."
            )
        self.report(target, message, suggestion=new, note=note, fix=fix)
