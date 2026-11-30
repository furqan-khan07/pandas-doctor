from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.frequencies import to_offset

from pandas_doctor.static.rules.pdd009_pandas3_removed import (
    _ANCHORED,
    _OFFSET_ALIASES,
    _TIMEDELTA_UNITS,
)
from tests.helpers import findings, fixed, run

PANDAS3 = int(pd.__version__.split(".")[0]) >= 3
PANDAS_22 = tuple(int(p) for p in pd.__version__.split(".")[:2]) >= (2, 2)


def pdd009(source: str) -> list[Any]:
    return findings(source, "PDD009")


def _frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=48, freq="30min")
    rng = np.random.default_rng(0)
    vals = rng.normal(size=48)
    vals[[1, 2, 3, 10, 30, 31]] = np.nan
    return pd.DataFrame(
        {"k": rng.integers(0, 3, 48), "a": vals, "b": rng.normal(size=48).round(2)}, index=idx
    )


# (original, expected rewrite) pairs whose fix the checker applies; each runs on `df`.
CASES = [
    ('out = df.fillna(method="ffill")', "out = df.ffill()"),
    ('out = df.fillna(method="pad", limit=1)', "out = df.ffill(limit=1)"),
    ("out = df.fillna(method='bfill', axis=0)", "out = df.bfill(axis=0)"),
    (
        'out = df.copy(); out.fillna(method="backfill", inplace=True)',
        "out = df.copy(); out.bfill(inplace=True)",
    ),
    (
        'out = df.groupby("k").fillna(method="ffill", limit=2)',
        'out = df.groupby("k").ffill(limit=2)',
    ),
    ('out = df["a"].pad()', 'out = df["a"].ffill()'),
    ('out = df.resample("2h").fillna("ffill")', 'out = df.resample("2h").ffill()'),
    (
        'out = df.resample("15min").fillna("nearest", limit=1)',
        'out = df.resample("15min").nearest(limit=1)',
    ),
    ('out = df.resample("15min").fillna("asfreq")', 'out = df.resample("15min").asfreq()'),
    ('out = df[["a", "b"]].applymap(str)', 'out = df[["a", "b"]].map(str)'),
    ('out = df.resample("H").sum()', 'out = df.resample("h").sum()'),
    ('out = df.resample("M").mean()', 'out = df.resample("ME").mean()'),
    ('out = df.resample(rule="2T").sum()', 'out = df.resample(rule="2min").sum()'),
    (
        'out = df.groupby(pd.Grouper(freq="Q")).sum()',
        'out = df.groupby(pd.Grouper(freq="QE")).sum()',
    ),
    (
        'out = pd.date_range("2020", periods=5, freq="A-JUN")',
        'out = pd.date_range("2020", periods=5, freq="YE-JUN")',
    ),
    (
        'out = pd.date_range("2020", periods=5, freq="BM")',
        'out = pd.date_range("2020", periods=5, freq="BME")',
    ),
    (
        'out = pd.bdate_range("2020", periods=5, freq="BH")',
        'out = pd.bdate_range("2020", periods=5, freq="bh")',
    ),
    ('out = df.index.floor("15T")', 'out = df.index.floor("15min")'),
    ('out = df["a"].rolling("2H").sum()', 'out = df["a"].rolling("2h").sum()'),
    ('out = df.shift(freq="30T")', 'out = df.shift(freq="30min")'),
    (
        'out = pd.timedelta_range(0, periods=4, freq="5T")',
        'out = pd.timedelta_range(0, periods=4, freq="5min")',
    ),
    ('out = pd.Timedelta("90T")', 'out = pd.Timedelta("90min")'),
    (
        'out = pd.to_timedelta(df["b"].abs(), unit="L")',
        'out = pd.to_timedelta(df["b"].abs(), unit="ms")',
    ),
    (
        "out = pd.read_csv(io.StringIO(TEXT), delim_whitespace=True)",
        'out = pd.read_csv(io.StringIO(TEXT), sep=r"\\s+")',
    ),
    (
        "out = pd.read_csv(io.StringIO(TEXT), delim_whitespace=False, sep=' ')",
        "out = pd.read_csv(io.StringIO(TEXT), sep=' ')",
    ),
    (
        'out = pd.to_datetime(["2024-01-05", "2024-02-06"], infer_datetime_format=True)',
        'out = pd.to_datetime(["2024-01-05", "2024-02-06"])',
    ),
    ('out = df.groupby("k", axis=0).sum()', 'out = df.groupby("k").sum()'),
]

TEXT = "x  y\n1   2\n3 4\n"


def _run(source: str) -> dict[str, Any]:
    return run(f"import io\n{source}", {"df": _frame(), "TEXT": TEXT})


def _equal(a: object, b: object) -> None:
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_freq=False)  # type: ignore[arg-type]
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b, check_freq=False)  # type: ignore[arg-type]
    elif isinstance(a, pd.Index):
        pd.testing.assert_index_equal(a, b, exact=True)  # type: ignore[arg-type]
    else:
        assert a == b


@pytest.mark.parametrize(("source", "expected"), CASES)
def test_fix(source: str, expected: str) -> None:
    assert len(pdd009(source)) >= 1
    assert fixed(source, unsafe=True) == expected


@pytest.mark.parametrize(("source", "expected"), CASES)
def test_fix_runs_on_pandas_3_where_the_original_raises(source: str, expected: str) -> None:
    if not PANDAS3:
        pytest.skip("pandas 3 only")
    with pytest.raises((TypeError, ValueError, AttributeError)):
        _run(source)
    _run(expected)


@pytest.mark.parametrize(("source", "expected"), CASES)
def test_fix_is_identical_on_pandas_2(source: str, expected: str) -> None:
    if PANDAS3 or not PANDAS_22:
        pytest.skip("needs pandas 2.2.x, where both spellings work")
    _equal(_run(source)["out"], _run(expected)["out"])


@pytest.mark.parametrize("base", sorted(_OFFSET_ALIASES))
def test_alias_table(base: str) -> None:
    spellings = [base, f"3{base}"] + ([f"{base}-JUN"] if base in _ANCHORED else [])
    for old in spellings:
        new = old.replace(base, _OFFSET_ALIASES[base], 1)
        assert to_offset(new) is not None
        if PANDAS3:
            with pytest.raises(ValueError):
                to_offset(old)
        elif PANDAS_22:
            with pytest.warns(FutureWarning):
                assert to_offset(old) == to_offset(new)


@pytest.mark.parametrize("unit", sorted(_TIMEDELTA_UNITS))
def test_timedelta_units(unit: str) -> None:
    new = _TIMEDELTA_UNITS[unit]
    assert pd.Timedelta(f"7{new}") == pd.to_timedelta(7, unit=new)
    if PANDAS3:
        with pytest.raises(ValueError):
            pd.Timedelta(f"7{unit}")
    else:
        assert pd.Timedelta(f"7{unit}") == pd.Timedelta(f"7{new}")


@pytest.mark.parametrize(
    ("source", "fix_safe"),
    [
        ('df.fillna(method="ffill")', True),
        ('df.resample("15T").sum()', True),
        ('pd.Timedelta("5T")', True),
        ("pd.read_csv(f, delim_whitespace=True)", True),
        ('df.resample("H").sum()', False),  # "h" needs pandas 2.2
        ('pd.date_range("2020", periods=2, freq="M")', False),
        ("df.applymap(str)", False),  # DataFrame.map needs pandas 2.1
        ("pd.to_datetime(x, infer_datetime_format=True)", False),
    ],
)
def test_fix_safety(source: str, fix_safe: bool) -> None:
    (found,) = pdd009(source)
    assert found.fix is not None and found.fix.safe is fix_safe
    if not fix_safe:
        assert fixed(source, unsafe=False) == source


@pytest.mark.parametrize(
    "source",
    [
        'df.groupby("k").fillna(0)',
        "df.groupby(key, axis=1).sum()",
        'df.groupby("k").apply(f, include_groups=True)',
        'pd.set_option("mode.use_inf_as_na", True)',
        "df.fillna(method='ffill', downcast='infer')",
        "pd.read_csv(f, delim_whitespace=flag)",
        "df.resample('D').fillna(method_name)",
    ],
)
def test_reported_without_fix(source: str) -> None:
    (found,) = pdd009(source)
    assert found.fix is None


@pytest.mark.parametrize(
    "source",
    [
        'pd.period_range("2020", periods=3, freq="M")',  # "M" is still the monthly period alias
        'idx.to_period("M")',
        'ser.asfreq("M")',  # PeriodIndex.asfreq takes period aliases
        'pd.date_range("2020", periods=3, freq="W-SUN")',
        'pd.date_range("2020", periods=3, freq="MS")',
        'df.resample("D").sum()',
        'pd.Timedelta("1H")',  # still accepted on pandas 3
        "pd.to_timedelta(x, unit='s')",
        "df.round(2)",
        'df.index.floor("M")',  # not a fixed frequency: invalid on every version
        'df.rolling("M").sum()',
        "np.pad(a, 1)",
        "F.pad(x, (1, 1))",
        "s.str.pad(5)",
        "df.fillna(0)",
        "df.fillna(method=None, value=0)",
        "df.groupby('k').apply(f, include_groups=False)",
        "df.groupby('k').sum()",
        'f"{x:H}"',
        'pd.date_range("2020", periods=3, freq=f"{n}H")',
        'df.resample(f"{n}T").sum()',
        # calls that aren't pandas, named like pandas ones:
        "timedelta(days=1)",
        "datetime.timedelta(hours=2)",
        "frequency(x)",
        "Timedelta(5)",
        "dispatch.applymap(arr, func, *args, engine=engine)",  # vectorbt's own helper
    ],
)
def test_not_reported(source: str) -> None:
    assert pdd009(source) == []
