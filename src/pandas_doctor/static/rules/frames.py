"""Is this expression a DataFrame? Evidence from the code around it.

Rules about columns (`df["a"].loc[m] = v`) only hold when `df` is a DataFrame. The same
spelling on a dict of frames (`net["res_gen"].loc[m] = v`) or an object holding a frame
(`self.data.loc[m] = v`) is fine, so these rules need a reason to believe `df` is a frame.
The reason comes from the enclosing function (or module): how `df` was assigned, how it is
annotated, and which attributes the code uses on it. Matching is by source text, so
`net.ext_grid` is one "variable" whether or not `net` is.

Everything here errs towards "not known to be a frame": a missed finding costs less than a
false one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import libcst as cst

from pandas_doctor.static.analysis import code, dotted_name, keyword, literal_value, walk
from pandas_doctor.static.rules.base import FileContext, Rule

# Attributes only a DataFrame (or a Series) has; dicts, lists and numpy arrays have none.
STRONG_ATTRS = frozenset(
    {
        "loc",
        "iloc",
        "at",
        "iat",
        "columns",
        "iterrows",
        "itertuples",
        "select_dtypes",
        "to_csv",
        "to_parquet",
        "sort_values",
        "pivot_table",
        "melt",
        "dtypes",
    }
)
# Attributes a frame has, along with numpy arrays or xarray objects. Enough when the
# expression being checked already uses a pandas-only accessor such as `.loc`.
WEAK_ATTRS = STRONG_ATTRS | {
    "shape",
    "empty",
    "merge",
    "groupby",
    "set_index",
    "reset_index",
    "query",
}
# For `obj.attr` columns: custom objects often have `.empty` or `.merge`, rarely `.shape`.
ATTR_FORM_ATTRS = STRONG_ATTRS | {"shape"}

# `pd.<name>(...)` calls that return a DataFrame.
_FACTORIES = frozenset(
    {
        "DataFrame",
        "read_csv",
        "read_parquet",
        "read_excel",
        "read_sql",
        "read_sql_query",
        "read_json",
        "read_table",
        "read_feather",
        "read_pickle",
        "merge",
        "concat",
        "pivot_table",
        "crosstab",
        "json_normalize",
    }
)
# `<frame>.<name>(...)` methods whose result is still a frame.
_FRAME_METHODS = frozenset({"merge", "pivot_table", "to_frame", "assign", "query", "reset_index"})
_FRAME_ANNOTATIONS = frozenset({"pd.DataFrame", "DataFrame", "pandas.DataFrame"})
# Accessors and properties that are not columns: `df.T.loc[...]` is not `df["T"]`.
NOT_COLUMNS = frozenset(
    {"T", "index", "columns", "values", "str", "dt", "cat", "sparse", "plot", "style", "array"}
    | STRONG_ATTRS
)


def simple(node: cst.BaseExpression) -> bool:
    """A name, attribute chain or literal-keyed subscript: safe to repeat in a rewrite."""
    if dotted_name(node) is not None:
        return True
    if isinstance(node, cst.Subscript) and len(node.slice) == 1:
        el = node.slice[0].slice
        return (
            isinstance(el, cst.Index)
            and isinstance(el.value, (cst.SimpleString, cst.Name, cst.Integer))
            and simple(node.value)
        )
    return False


def single_key(node: cst.Subscript) -> cst.BaseExpression | None:
    """`x[k]` -> `k`; None for `x[a, b]`, `x[1:2]` and `x[*a]`."""
    if len(node.slice) != 1:
        return None
    el = node.slice[0].slice
    if not isinstance(el, cst.Index) or el.star is not None:
        return None
    return el.value


def column_key(key: cst.BaseExpression) -> bool:
    """Could `x[key]` select one column? Lists, tuples and comparisons can't."""
    return isinstance(
        key,
        (cst.SimpleString, cst.ConcatenatedString, cst.FormattedString, cst.Name, cst.Attribute),
    )


def _is_pandas_call(call: cst.Call, names: frozenset[str]) -> bool:
    spelled = dotted_name(call.func)
    if spelled is None:
        return False
    module, _, attr = spelled.rpartition(".")
    return attr in names and module in {"", "pd", "pandas"}


def frame_valued(value: cst.BaseExpression) -> bool:
    """Whether an assigned value is plainly a DataFrame."""
    if isinstance(value, cst.Call):
        if _is_pandas_call(value, _FACTORIES):
            return not _sheets_dict(value)
        func = value.func
        if isinstance(func, cst.Attribute) and func.attr.value in _FRAME_METHODS:
            return True
    if isinstance(value, cst.Subscript) and isinstance(value.value, cst.Attribute):
        # `df.loc[...]`, `df.iloc[...]`: a frame or a Series, either way pandas
        return value.value.attr.value in {"loc", "iloc"}
    return False


def _sheets_dict(call: cst.Call) -> bool:
    """`read_excel(sheet_name=None)` or a list of sheets: a dict of frames."""
    sheets = keyword(call, "sheet_name")
    return sheets is not None and not isinstance(literal_value(sheets.value), (str, int))


def _not_frame(value: cst.BaseExpression) -> bool:
    if isinstance(value, cst.Call) and _is_pandas_call(value, frozenset({"read_excel"})):
        return _sheets_dict(value)
    if isinstance(value, (cst.Dict, cst.DictComp, cst.List, cst.ListComp, cst.Tuple, cst.Set)):
        return True
    return isinstance(value, cst.Call) and dotted_name(value.func) in {
        "dict",
        "list",
        "tuple",
        "defaultdict",
        "collections.defaultdict",
        "OrderedDict",
        "np.array",
        "np.zeros",
        "np.empty",
        "np.ones",
    }


@dataclass
class ScopeFacts:
    """What one function (or module) says about each expression, keyed by source text."""

    attrs: dict[str, set[str]] = field(default_factory=dict)
    assigned: dict[str, list[cst.BaseExpression]] = field(default_factory=dict)
    annotated: set[str] = field(default_factory=set)

    @classmethod
    def of(cls, scope: cst.CSTNode) -> ScopeFacts:
        facts = cls()
        for n in walk(scope):
            if isinstance(n, cst.Attribute):
                facts.attrs.setdefault(code(n.value), set()).add(n.attr.value)
            elif isinstance(n, cst.Assign):
                for t in n.targets:
                    facts.assigned.setdefault(code(t.target), []).append(n.value)
            elif isinstance(n, cst.AnnAssign):
                if code(n.annotation.annotation) in _FRAME_ANNOTATIONS:
                    facts.annotated.add(code(n.target))
                if n.value is not None:
                    facts.assigned.setdefault(code(n.target), []).append(n.value)
            elif (
                isinstance(n, cst.Param)
                and n.annotation is not None
                and code(n.annotation.annotation) in _FRAME_ANNOTATIONS
            ):
                facts.annotated.add(n.name.value)
        return facts

    def is_frame(self, expr: str, signals: frozenset[str] = STRONG_ATTRS) -> bool:
        """Whether `expr` (source text) is known to be a DataFrame in this scope.

        `signals` are the attributes whose use on `expr` counts as evidence. Any
        assignment of a dict, list or array to `expr` cancels all evidence.
        """
        values = self.assigned.get(expr, [])
        if any(_not_frame(v) for v in values):
            return False
        if expr in self.annotated or any(frame_valued(v) for v in values):
            return True
        return bool(self.attrs.get(expr, set()) & signals)


class FrameRule(Rule):
    """A rule that asks whether expressions are frames. It tracks the enclosing function
    during the traversal, so asking needs no parent links."""

    def __init__(self, ctx: FileContext) -> None:
        super().__init__(ctx)
        self._scopes: list[cst.CSTNode] = [ctx.module]
        self._facts: dict[int, ScopeFacts] = {}

    def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
        self._scopes.append(node)

    def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
        self._scopes.pop()

    def frame_facts(self) -> ScopeFacts:
        """What the enclosing function (or the module) says about each expression."""
        scope = self._scopes[-1]
        if id(scope) not in self._facts:
            self._facts[id(scope)] = ScopeFacts.of(scope)
        return self._facts[id(scope)]


def string_columns(facts: ScopeFacts, node: cst.BaseExpression) -> bool:
    """Whether `node` is a DataFrame whose column labels are known to be strings.

    `pd.DataFrame(array)` has integer column labels 0, 1, ...; only constructions that name
    the columns count: a dict of string keys, `columns=[...]` of strings, `read_csv`/
    `read_parquet` with a header row, or a `df[["a", "b"]]` selection.
    """
    if isinstance(node, cst.Subscript):
        key = single_key(node)
        return isinstance(key, cst.List) and _all_strings(key)
    name = code(node)
    values = facts.assigned.get(name, [])
    if len(values) != 1:
        return False
    value = values[0]
    if isinstance(value, cst.Subscript):
        return string_columns(facts, value)
    if not isinstance(value, cst.Call):
        return False
    if _is_pandas_call(value, frozenset({"DataFrame"})):
        cols = keyword(value, "columns")
        if cols is not None:
            return isinstance(cols.value, (cst.List, cst.Tuple)) and _all_strings(cols.value)
        positional = [a for a in value.args if a.keyword is None]
        return (
            bool(positional)
            and isinstance(positional[0].value, cst.Dict)
            and all(
                isinstance(el, cst.DictElement) and isinstance(el.key, cst.SimpleString)
                for el in positional[0].value.elements
            )
        )
    if _is_pandas_call(value, frozenset({"read_csv", "read_parquet"})):
        header = keyword(value, "header")
        names = keyword(value, "names")
        if header is not None and literal_value(header.value) is None:
            return False
        return names is None or (
            isinstance(names.value, (cst.List, cst.Tuple)) and _all_strings(names.value)
        )
    return False


def _all_strings(node: cst.List | cst.Tuple) -> bool:
    return bool(node.elements) and all(
        isinstance(el, cst.Element) and isinstance(el.value, cst.SimpleString)
        for el in node.elements
    )
