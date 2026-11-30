"""PDD009: calls that pandas 3 removed, so they raise there.

Each finding names a spelling that works on both pandas 2 and pandas 3:

- `.fillna(method="ffill")` / `"bfill"` (also `"pad"`, `"backfill"`) -> `.ffill()` / `.bfill()`
- `.pad()` / `.backfill()` -> `.ffill()` / `.bfill()`
- `.resample(...).fillna("ffill")` -> `.resample(...).ffill()` (also bfill, nearest, asfreq)
- `.applymap(f)` -> `.map(f)`
- old frequency aliases in offset arguments: `"H"`, `"T"`, `"15T"`, `"M"`, `"A-DEC"` ->
  `"h"`, `"min"`, `"15min"`, `"ME"`, `"YE-DEC"`
- `"5T"` / `unit="T"` in `pd.Timedelta` / `pd.to_timedelta` -> `"5min"` / `unit="min"`
- `read_csv(delim_whitespace=True)` -> `read_csv(sep=r"\\s+")`
- `to_datetime(infer_datetime_format=...)` -> drop the argument
- `groupby(..., axis=0)` -> drop the argument

Reported without a fix, because the replacement depends on what the code wants:
`groupby(..., axis=1)`, `groupby(...).fillna(value)`, `groupby(...).apply(..., include_groups=True)`
and the `mode.use_inf_as_na` option.

Period frequencies are left alone: `"M"` is still the monthly period alias, so `to_period`,
`period_range` and `asfreq` (which takes either kind) are not checked.
"""

from __future__ import annotations

import re

import libcst as cst

from pandas_doctor.findings import Fix
from pandas_doctor.static.analysis import code, keyword, literal_value
from pandas_doctor.static.rules.base import Rule

_REMOVED = "removed in pandas 3"
_NEEDS_22 = "Identical on pandas 2.2 and newer; older pandas doesn't know the new alias."

# Offset aliases pandas 3 no longer accepts, and their replacements.
_OFFSET_ALIASES = {
    "H": "h",
    "T": "min",
    "S": "s",
    "L": "ms",
    "U": "us",
    "N": "ns",
    "BH": "bh",
    "CBH": "cbh",
    "M": "ME",
    "BM": "BME",
    "CBM": "CBME",
    "SM": "SME",
    "Q": "QE",
    "BQ": "BQE",
    "A": "YE",
    "Y": "YE",
    "BA": "BYE",
    "BY": "BYE",
    "AS": "YS",
    "BAS": "BYS",
}
# Replacements that every pandas release already understands.
_ALWAYS_VALID = {"min", "ms", "us", "ns"}
# Aliases that take an anchor such as "-DEC".
_ANCHORED = {"Q", "BQ", "A", "Y", "BA", "BY", "AS", "BAS"}
# Fixed-width aliases: the only ones `floor`/`ceil`/`round` and offset windows accept.
_FIXED = {"H", "T", "S", "L", "U", "N"}
# Timedelta string and `unit=` spellings pandas 3 removed ("H" and "S" still work there).
_TIMEDELTA_UNITS = {"T": "min", "L": "ms", "U": "us", "N": "ns"}

_ALIAS_RE = re.compile(r"(?P<n>[+-]?\d*)(?P<base>[A-Z]+)(?P<anchor>-[A-Z]{3})?")
_TIMEDELTA_RE = re.compile(r"(?P<n>\d+(?:\.\d+)?)(?P<space>\s*)(?P<unit>[TLUN])")

_FILL_METHODS = {"ffill": "ffill", "pad": "ffill", "bfill": "bfill", "backfill": "bfill"}
_RESAMPLE_FILLS = {**_FILL_METHODS, "nearest": "nearest", "asfreq": "asfreq"}
_DATE_RANGES = {"date_range", "bdate_range", "timedelta_range"}


def _new_alias(value: str, *, fixed_only: bool = False) -> tuple[str, bool] | None:
    """The pandas 3 spelling of a removed offset alias, and whether every pandas release
    accepts that spelling; None when `value` is not a removed alias."""
    m = _ALIAS_RE.fullmatch(value)
    if m is None or m["base"] not in _OFFSET_ALIASES:
        return None
    if fixed_only and m["base"] not in _FIXED:
        return None
    if m["anchor"] and m["base"] not in _ANCHORED:
        return None
    base = _OFFSET_ALIASES[m["base"]]
    return f"{m['n']}{base}{m['anchor'] or ''}", base in _ALWAYS_VALID


def _new_timedelta(value: str) -> str | None:
    """`"15T"` -> `"15min"`; None when `value` uses no removed unit."""
    m = _TIMEDELTA_RE.fullmatch(value.strip())
    if m is None:
        return None
    return value.replace(m.group(0), f"{m['n']}{m['space']}{_TIMEDELTA_UNITS[m['unit']]}")


def _plain_string(node: cst.BaseExpression) -> str | None:
    """The text of a string literal with no escapes and no f/b prefix, else None."""
    if not isinstance(node, cst.SimpleString) or set(node.prefix.lower()) - {"r", "u"}:
        return None
    value = node.evaluated_value
    if (
        not isinstance(value, str)
        or node.value[len(node.prefix) + len(node.quote) : -len(node.quote)] != value
    ):
        return None
    return value


def _restring(node: cst.SimpleString, value: str) -> cst.SimpleString:
    return node.with_changes(value=f"{node.prefix}{node.quote}{value}{node.quote}")


def _func_name(call: cst.Call) -> str | None:
    func = call.func
    if isinstance(func, cst.Attribute):
        return func.attr.value
    if isinstance(func, cst.Name):
        return func.value
    return None


def _receiver(call: cst.Call) -> cst.BaseExpression | None:
    return call.func.value if isinstance(call.func, cst.Attribute) else None


def _called(node: cst.BaseExpression | None, name: str) -> bool:
    """Whether `node` is `<something>.name(...)`, looking through one `[...]` selection."""
    if isinstance(node, cst.Subscript):
        node = node.value
    return isinstance(node, cst.Call) and _func_name(node) == name


def _chain_has(node: cst.BaseExpression | None, name: str) -> bool:
    """Whether a call to `.name(...)` appears anywhere along a method chain."""
    while node is not None:
        if isinstance(node, cst.Call):
            if _func_name(node) == name:
                return True
            node = _receiver(node)
        elif isinstance(node, (cst.Attribute, cst.Subscript)):
            node = node.value
        else:
            return False
    return False


def _without(call: cst.Call, drop: set[str], **attr: str) -> cst.Call:
    """`call` minus the keyword arguments in `drop`, optionally renaming the method."""
    args = [a for a in call.args if a.keyword is None or a.keyword.value not in drop]
    if args and len(args) < len(call.args):
        args[-1] = args[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)
    new = call.with_changes(args=args)
    if "name" in attr and isinstance(call.func, cst.Attribute):
        new = new.with_changes(func=call.func.with_changes(attr=cst.Name(attr["name"])))
    return new


def _keywords(call: cst.Call) -> set[str]:
    return {a.keyword.value for a in call.args if a.keyword is not None}


def _positional(call: cst.Call) -> list[cst.Arg]:
    return [a for a in call.args if a.keyword is None and not a.star]


class Pandas3Removed(Rule):
    code = "PDD009"
    name = "pandas3-removed"
    summary = "API removed in pandas 3 (fillna(method=), applymap, 'H'/'T'/'M' aliases, ...); raises there"
    fix_safety = "mixed"
    triggers = (
        "fillna",
        "applymap",
        ".pad(",
        ".backfill(",
        "freq",
        "resample",
        "rolling",
        "floor",
        "ceil",
        "round",
        "imedelta",
        "to_offset",
        "delim_whitespace",
        "infer_datetime_format",
        "groupby",
        "include_groups",
        "use_inf_as_na",
    )

    def visit_Call(self, node: cst.Call) -> None:
        name = _func_name(node)
        if name is None:
            return
        handler = {
            "fillna": self._check_fillna,
            "pad": self._check_pad,
            "backfill": self._check_backfill,
            "applymap": self._check_applymap,
            "read_csv": self._delim_whitespace,
            "read_table": self._delim_whitespace,
            "read_fwf": self._delim_whitespace,
            "to_datetime": self._check_to_datetime,
            "groupby": self._check_groupby,
            "apply": self._check_apply,
            "set_option": self._inf_as_na,
            "option_context": self._inf_as_na,
        }.get(name)
        if handler is not None:
            handler(node)
        self._check_frequency(node, name)

    # -- filling ---------------------------------------------------------------------

    def _check_fillna(self, node: cst.Call) -> None:
        receiver = _receiver(node)
        method_arg = keyword(node, "method")
        method = literal_value(method_arg.value) if method_arg is not None else None
        if _called(receiver, "resample") and method_arg is None:
            self._resampler_fillna(node)
            return
        if isinstance(method, str) and method in _FILL_METHODS:
            new = _FILL_METHODS[method]
            value = keyword(node, "value")
            extra = _keywords(node) - {"method", "limit", "axis", "inplace", "value"}
            grouped = _chain_has(receiver, "groupby") or _chain_has(receiver, "resample")
            fixable = (
                not _positional(node)
                and not extra
                and (value is None or literal_value(value.value) is None)
                and not (grouped and _keywords(node) - {"method", "limit", "value"})
            )
            replacement = _without(node, {"method", "value"}, name=new)
            self.report(
                node,
                f"`fillna(method={method!r})` was {_REMOVED} and raises TypeError there",
                suggestion=code(replacement),
                fix=Fix(node, replacement, f"use `.{new}()`") if fixable else None,
                fix_skipped=None
                if fixable
                else "the call passes arguments `.ffill()`/`.bfill()` don't take",
            )
            return
        if method_arg is None and _called(receiver, "groupby"):
            self.report(
                node,
                f"`groupby(...).fillna(...)` was {_REMOVED} and raises AttributeError there",
                note="Fill before grouping, or use `groupby(...).ffill()` / `.bfill()` to fill within groups.",
            )

    def _resampler_fillna(self, node: cst.Call) -> None:
        pos = _positional(node)
        method = literal_value(pos[0].value) if len(pos) == 1 else None
        if not (isinstance(method, str) and method in _RESAMPLE_FILLS):
            self.report(
                node, f"`resample(...).fillna(...)` was {_REMOVED} and raises AttributeError there"
            )
            return
        new = _RESAMPLE_FILLS[method]
        allowed = set() if new == "asfreq" else {"limit"}
        args = [a for a in node.args if a.keyword is not None]
        replacement = node.with_changes(
            func=node.func.with_changes(attr=cst.Name(new)),
            args=[*args[:-1], args[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)]
            if args
            else [],
        )
        fixable = _keywords(node) <= allowed
        self.report(
            node,
            f"`resample(...).fillna({method!r})` was {_REMOVED} and raises AttributeError there",
            suggestion=code(replacement),
            fix=Fix(node, replacement, f"use `.{new}()`") if fixable else None,
        )

    def _check_pad(self, node: cst.Call) -> None:
        self._renamed_filler(node, "pad", "ffill")

    def _check_backfill(self, node: cst.Call) -> None:
        self._renamed_filler(node, "backfill", "bfill")

    def _renamed_filler(self, node: cst.Call, old: str, new: str) -> None:
        receiver = _receiver(node)
        # `np.pad(a, 1)`, `F.pad(x, ...)` and `s.str.pad(5)` take positional arguments
        if receiver is None or _positional(node) or code(receiver).endswith(".str"):
            return
        if not _keywords(node) <= {"axis", "inplace", "limit"}:
            return
        replacement = _without(node, set(), name=new)
        self.report(
            node,
            f"`.{old}()` was {_REMOVED} and raises AttributeError there",
            suggestion=code(replacement),
            fix=Fix(node, replacement, f"use `.{new}()`"),
        )

    # -- renamed methods and arguments ---------------------------------------------

    def _check_applymap(self, node: cst.Call) -> None:
        # DataFrame.applymap(func, na_action=None, **kwargs): exactly one positional argument
        if not isinstance(node.func, cst.Attribute) or len(_positional(node)) != 1:
            return
        if any(a.star for a in node.args):
            return
        replacement = _without(node, set(), name="map")
        self.report(
            node,
            f"`.applymap()` was {_REMOVED} and raises AttributeError there",
            suggestion=code(replacement),
            fix=Fix(
                node,
                replacement,
                "use `.map()`",
                safe=False,
                caveat="Same behaviour on pandas 2.1 and newer; older pandas has no DataFrame.map.",
            ),
        )

    def _delim_whitespace(self, node: cst.Call) -> None:
        arg = keyword(node, "delim_whitespace")
        if arg is None:
            return
        value = literal_value(arg.value)
        has_sep = bool(_keywords(node) & {"sep", "delimiter"}) or len(_positional(node)) > 1
        replacement: cst.Call | None = None
        if value is False:
            replacement = _without(node, {"delim_whitespace"})
        elif value is True and not has_sep:
            replacement = node.with_changes(
                args=[
                    a.with_changes(keyword=cst.Name("sep"), value=cst.SimpleString(r'r"\s+"'))
                    if a is arg
                    else a
                    for a in node.args
                ]
            )
        self.report(
            node,
            f"`delim_whitespace=` was {_REMOVED} and raises TypeError there",
            suggestion=code(replacement) if replacement is not None else 'sep=r"\\s+"',
            fix=Fix(node, replacement, 'use `sep=r"\\s+"`') if replacement is not None else None,
        )

    def _check_to_datetime(self, node: cst.Call) -> None:
        if keyword(node, "infer_datetime_format") is None:
            return
        replacement = _without(node, {"infer_datetime_format"})
        self.report(
            node,
            f"`infer_datetime_format=` was {_REMOVED} and raises TypeError there",
            suggestion=code(replacement),
            fix=Fix(
                node,
                replacement,
                "drop `infer_datetime_format=`",
                safe=False,
                caveat="Identical on pandas 2.0 and newer, where the argument already does nothing.",
            ),
        )

    def _check_groupby(self, node: cst.Call) -> None:
        arg = keyword(node, "axis")
        if arg is None:
            return
        value = literal_value(arg.value)
        if value in (0, "index"):
            replacement = _without(node, {"axis"})
            self.report(
                node,
                f"`groupby(axis=...)` was {_REMOVED} and raises TypeError there",
                suggestion=code(replacement),
                fix=Fix(node, replacement, "drop `axis=0`"),
            )
        else:
            self.report(
                node,
                f"`groupby(axis=...)` was {_REMOVED} and raises TypeError there",
                note="To group columns, transpose first: `df.T.groupby(...)`.",
            )

    def _check_apply(self, node: cst.Call) -> None:
        arg = keyword(node, "include_groups")
        if (
            arg is not None
            and literal_value(arg.value) is True
            and _called(_receiver(node), "groupby")
        ):
            self.report(
                node,
                f"`include_groups=True` was {_REMOVED} and raises ValueError there",
                note="Select the grouping columns inside the function from the group's name, or pass "
                "them as columns: `groupby(...)[cols].apply(...)`.",
            )

    def _inf_as_na(self, node: cst.Call) -> None:
        if any(_plain_string(a.value) == "mode.use_inf_as_na" for a in node.args):
            self.report(
                node,
                f"the `mode.use_inf_as_na` option was {_REMOVED} and raises OptionError there",
                note="Replace infinities explicitly: `df.replace([np.inf, -np.inf], np.nan)`.",
            )

    # -- frequency aliases -----------------------------------------------------------

    def _check_frequency(self, node: cst.Call, name: str) -> None:
        candidates: list[tuple[cst.BaseExpression, bool]] = []  # (argument, fixed-width only)
        pos = _positional(node)
        freq = keyword(node, "freq")
        if name in _DATE_RANGES or name in {"Grouper", "shift"}:
            if freq is not None:
                candidates.append((freq.value, name == "timedelta_range"))
        elif name == "resample":
            rule = keyword(node, "rule")
            if rule is not None:
                candidates.append((rule.value, False))
            elif pos:
                candidates.append((pos[0].value, False))
        elif name in {"floor", "ceil", "round"} and isinstance(node.func, cst.Attribute):
            target = freq.value if freq is not None else (pos[0].value if pos else None)
            if target is not None:
                candidates.append((target, True))
        elif name == "rolling" and isinstance(node.func, cst.Attribute):
            window = keyword(node, "window")
            target = window.value if window is not None else (pos[0].value if pos else None)
            if target is not None:
                candidates.append((target, True))
        elif name == "to_offset" and pos:
            candidates.append((pos[0].value, False))
        elif name in {"Timedelta", "to_timedelta"}:
            self._check_timedelta(node, pos)
            return
        for arg, fixed_only in candidates:
            value = _plain_string(arg)
            found = _new_alias(value, fixed_only=fixed_only) if value is not None else None
            if found is None:
                continue
            new, safe = found
            assert isinstance(arg, cst.SimpleString)
            self.report(
                arg,
                f"frequency alias {value!r} was {_REMOVED} and raises ValueError there; use {new!r}",
                suggestion=new,
                fix=Fix(
                    arg,
                    _restring(arg, new),
                    f"use {new!r}",
                    safe=safe,
                    caveat=None if safe else _NEEDS_22,
                ),
            )

    def _check_timedelta(self, node: cst.Call, pos: list[cst.Arg]) -> None:
        unit = keyword(node, "unit")
        if unit is not None:
            value = _plain_string(unit.value)
            if value in _TIMEDELTA_UNITS:
                assert isinstance(unit.value, cst.SimpleString)
                new_unit = _TIMEDELTA_UNITS[value]
                self.report(
                    unit.value,
                    f"unit {value!r} was {_REMOVED} and raises ValueError there; use {new_unit!r}",
                    suggestion=new_unit,
                    fix=Fix(unit.value, _restring(unit.value, new_unit), f"use {new_unit!r}"),
                )
        if pos:
            value = _plain_string(pos[0].value)
            new = _new_timedelta(value) if value is not None else None
            if new is not None:
                arg = pos[0].value
                assert isinstance(arg, cst.SimpleString)
                self.report(
                    arg,
                    f"timedelta string {value!r} uses a unit {_REMOVED}, which raises ValueError there; "
                    f"use {new!r}",
                    suggestion=new,
                    fix=Fix(arg, _restring(arg, new), f"use {new!r}"),
                )
