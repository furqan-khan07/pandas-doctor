"""PDD011: an `inplace=True` method on a column, `df["a"].fillna(0, inplace=True)`.

`df["a"]` is a new Series, so under Copy-on-Write (always on in pandas 3) the in-place call
changes that Series and never `df`: the line does nothing except emit a
`ChainedAssignmentError` warning. The fix assigns the result back:
`df["a"] = df["a"].fillna(0)`.

Only reported when the code around it shows `df` is a DataFrame (see `rules.frames`):
`frames["a"].fillna(0, inplace=True)` on a dict of frames is fine.
"""

from __future__ import annotations

import libcst as cst

from pandas_doctor.findings import Fix
from pandas_doctor.static.analysis import code, keyword, literal_value
from pandas_doctor.static.rules.frames import (
    ATTR_FORM_ATTRS,
    NOT_COLUMNS,
    WEAK_ATTRS,
    FrameRule,
    column_key,
    simple,
    single_key,
)

METHODS = frozenset({"fillna", "replace", "clip", "ffill", "bfill", "interpolate", "where", "mask"})

CAVEAT = (
    "On pandas 2 without Copy-on-Write the original changed the frame too, unless the call "
    "changed the column's dtype; then only this rewrite does."
)


class ColumnInplace(FrameRule):
    code = "PDD011"
    name = "column-inplace"
    summary = "inplace=True method on a column (df['a'].fillna(0, inplace=True)); does nothing on pandas 3"
    fix_safety = "unsafe"
    triggers = ("inplace",)

    def visit_Expr(self, node: cst.Expr) -> None:
        call = node.value
        if not isinstance(call, cst.Call) or not isinstance(call.func, cst.Attribute):
            return
        method = call.func.attr.value
        if method not in METHODS:
            return
        inplace = keyword(call, "inplace")
        if inplace is None or literal_value(inplace.value) is not True:
            return
        column = call.func.value
        if isinstance(column, cst.Subscript):
            key = single_key(column)
            if key is None or not column_key(key) or not simple(column.value):
                return
        elif isinstance(column, cst.Attribute):
            if column.attr.value in NOT_COLUMNS or not simple(column.value):
                return
        else:
            return
        signals = ATTR_FORM_ATTRS if isinstance(column, cst.Attribute) else WEAK_ATTRS
        if not self.frame_facts().is_frame(code(column.value), signals):
            return
        if isinstance(column, cst.Attribute):
            lhs = f'{code(column.value)}["{column.attr.value}"]'
        else:
            lhs = code(column)
        message = (
            f"`{code(column)}.{method}(..., inplace=True)` changes a temporary Series, not "
            f"`{code(column.value)}`; on pandas 3 (Copy-on-Write) it does nothing"
        )
        args = [a for a in call.args if a is not inplace]
        if args:
            args[-1] = args[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)
        new_call = call.with_changes(args=args)
        target = cst.parse_expression(lhs)
        assert isinstance(target, cst.Subscript)
        replacement = cst.Assign(targets=[cst.AssignTarget(target=target)], value=new_call)
        self.report(
            node,
            message,
            suggestion=f"{lhs} = {code(new_call)}",
            fix=Fix(node, replacement, "assign the result back", safe=False, caveat=CAVEAT),
        )
