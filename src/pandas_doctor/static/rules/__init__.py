"""The rule registry."""

from __future__ import annotations

from pandas_doctor.static.rules.base import FileContext, Rule
from pandas_doctor.static.rules.pdd001_iterrows import IterrowsLoop
from pandas_doctor.static.rules.pdd002_apply_rowwise import RowwiseApply
from pandas_doctor.static.rules.pdd003_concat_in_loop import ConcatInLoop
from pandas_doctor.static.rules.pdd004_elementwise_apply import ElementwiseApply
from pandas_doctor.static.rules.pdd005_groupby_apply import GroupbyApply
from pandas_doctor.static.rules.pdd007_cell_loop import CellLoop
from pandas_doctor.static.rules.pdd009_pandas3_removed import Pandas3Removed
from pandas_doctor.static.rules.pdd010_chained_assignment import ChainedAssignment
from pandas_doctor.static.rules.pdd011_column_inplace import ColumnInplace
from pandas_doctor.static.rules.pdd012_positional_getitem import PositionalGetitem

ALL_RULES: tuple[type[Rule], ...] = (
    IterrowsLoop,
    RowwiseApply,
    ConcatInLoop,
    ElementwiseApply,
    GroupbyApply,
    CellLoop,
    Pandas3Removed,
    ChainedAssignment,
    ColumnInplace,
    PositionalGetitem,
)

BY_CODE: dict[str, type[Rule]] = {rule.code: rule for rule in ALL_RULES}

__all__ = ["ALL_RULES", "BY_CODE", "FileContext", "Rule"]
