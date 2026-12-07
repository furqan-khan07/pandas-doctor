"""PDD010-PDD012: code that silently does nothing (or raises) once pandas 3 turns on Copy-on-Write."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.helpers import findings, fixed, run

PANDAS3 = int(pd.__version__.split(".")[0]) >= 3


def found(source: str, code: str) -> list[Any]:
    return findings(source, code)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "value": [1.0, -2.0, 3.0, np.nan],
            "flag": [True, False, False, True],
            "va": [10.0, 20.0, 30.0, 40.0],
        },
        index=[5, 6, 7, 8],
    )


class TestPDD010:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            # pandapower cim2pp/convert_measurements.py
            (
                """
                def f(analogs, assets):
                    psr = pd.merge(analogs, assets, how="inner")
                    psr["value"].loc[~psr["positiveFlowIn"]] = psr.loc[~psr["positiveFlowIn"]]["value"] * (-1)
                """,
                'psr.loc[~psr["positiveFlowIn"], "value"]',
            ),
            # pandapower grid_equivalents/auxiliary.py
            (
                """
                def f(net, add_eg, va_ave):
                    if net.ext_grid.shape[0]:
                        net.ext_grid.va_degree.loc[add_eg] -= va_ave
                """,
                'net.ext_grid.loc[add_eg, "va_degree"]',
            ),
            (
                'df = pd.read_csv("x.csv")\ndf["a"].iloc[0] = 1',
                'df.iloc[0, df.columns.get_loc("a")]',
            ),
            ('df = pd.DataFrame({"a": [1]})\ndf["a"].at[0] = 1', 'df.at[0, "a"]'),
            ('df = pd.DataFrame({"a": [1]})\ndf["a"][df["a"] > 0] = 1', 'df.loc[df["a"] > 0, "a"]'),
            ("def f(df: pd.DataFrame, c, m):\n    df[c].loc[m] = 0", "df.loc[m, c]"),
            ('df.columns = ["a"]\ndf["a"].loc[1:3] = 0', 'df.loc[1:3, "a"]'),
        ],
    )
    def test_reported(self, source: str, expected: str) -> None:
        (finding,) = found(source, "PDD010")
        assert finding.suggestion == expected

    @pytest.mark.parametrize(
        "source",
        [
            # dict of frames (pandapower results_gen.py): writes into the frame the dict holds
            'def f(net, q):\n    net["res_gen"].loc[:, "q_mvar"] = q',
            'def f(net, m):\n    net["res_gen"].loc[m] = 0',
            # object holding a frame
            "def f(self, m):\n    self.data.loc[m] = 0",
            "def f(net, m):\n    net.ext_grid.loc[m] = 0",
            # FinanceToolkit overview_model.py: a dict of frames, two-key write
            "positions = {}\npositions[column].loc[:, ticker] = x",
            "positions = {}\npositions[column].loc[ticker] = x",
            # gridstatus nyiso.py: read_excel with a list of sheets gives a dict of frames
            'g = pd.read_excel(u, sheet_name=["A", "B"])\ng["A"]["Type"] = "x"',
            'g = pd.read_excel(u, sheet_name=None)\ng["A"]["Type"] = "x"',
            'g = pd.read_excel(u, sheet_name=None)\ng["A"]["Type"] = "x"\ng = pd.concat(g.values())',
            # nothing says `d` is a frame
            'd["a"].loc[m] = 0',
            'd["a"][0] = 1',
            # a frame, but evidence numpy arrays share is not enough for `x[k][i]`
            "arr.shape\narr[0][1] = 2",
            # rebinding to a dict cancels the evidence
            'df = {}\ndf.loc\ndf["a"].loc[m] = 0',
            # ordinary item writes
            'df = pd.DataFrame()\ndf["a"] = 1',
            "df = pd.DataFrame()\ndf.loc[m, 'a'] = 1",
            "df = pd.DataFrame()\nobj.attr[0] = 1",
            "df = pd.DataFrame()\ndf.T.loc['a'] = 1",
        ],
    )
    def test_not_reported(self, source: str) -> None:
        assert found(source, "PDD010") == []

    def test_fix_writes_to_the_frame(self) -> None:
        source = 'df["value"].loc[~df["flag"]] = df.loc[~df["flag"], "value"] * -1\n'
        source = "df.loc\n" + source
        new = fixed(source)
        assert 'df.loc[~df["flag"], "value"] =' in new
        expected = _frame()
        expected.loc[~expected["flag"], "value"] *= -1
        pd.testing.assert_frame_equal(run(new, {"df": _frame()})["df"], expected)
        if PANDAS3:  # the original changes nothing there
            pd.testing.assert_frame_equal(run(source, {"df": _frame()})["df"], _frame())

    def test_augmented_fix(self) -> None:
        source = "df.shape\ndf.va.loc[[5, 7]] -= 10\n"
        new = fixed(source)
        assert 'df.loc[[5, 7], "va"] -= 10' in new
        out = run(new, {"df": _frame()})["df"]
        assert out["va"].tolist() == [0.0, 20.0, 20.0, 40.0]
        if PANDAS3:
            pd.testing.assert_frame_equal(run(source, {"df": _frame()})["df"], _frame())

    def test_fix_needs_unsafe(self) -> None:
        source = 'df.loc\ndf["value"].loc[df["flag"]] = 0\n'
        assert fixed(source, unsafe=False) == source

    def test_only_loc_is_fixed(self) -> None:
        (finding,) = found('df.loc\ndf["a"][m] = 0', "PDD010")
        assert finding.fix is None
        assert ".iloc" in (finding.note or "")


class TestPDD011:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            # recommenders evaluation/python_evaluation.py
            (
                """
                def f(pairs, similarity_df, col_sim):
                    item_pair_sim = pairs.merge(similarity_df, on=["i1", "i2"], how="left")
                    item_pair_sim[col_sim].fillna(0, inplace=True)
                """,
                "item_pair_sim[col_sim] = item_pair_sim[col_sim].fillna(0)",
            ),
            (
                'df = pd.read_csv("x")\ndf["a"].replace({1: 2}, inplace=True)',
                'df["a"] = df["a"].replace({1: 2})',
            ),
            ("df.iloc\ndf.a.clip(lower=0, inplace=True)", 'df["a"] = df.a.clip(lower=0)'),
            ('df.loc\ndf["a"].ffill(inplace=True, limit=1)', 'df["a"] = df["a"].ffill(limit=1)'),
            ('df.loc\ndf["a"].interpolate(inplace=True)', 'df["a"] = df["a"].interpolate()'),
            (
                'df.loc\ndf["a"].where(df["a"] > 0, 0, inplace=True)',
                'df["a"] = df["a"].where(df["a"] > 0, 0)',
            ),
        ],
    )
    def test_reported(self, source: str, expected: str) -> None:
        (finding,) = found(source, "PDD011")
        assert finding.suggestion == expected

    @pytest.mark.parametrize(
        "source",
        [
            'frames = {}\nframes["a"].fillna(0, inplace=True)',  # dict of frames
            'd["a"].fillna(0, inplace=True)',  # nothing says `d` is a frame
            # PyPSA network/io.py: an object holding a frame; `.empty` is not enough for `obj.attr`
            "if component.empty:\n    pass\ncomponent.static.replace({'bus': m}, inplace=True)",
            "def f(self):\n    self.df.fillna(0, inplace=True)",  # object holding a frame
            'df.loc\ndf["a"].fillna(0, inplace=False)',
            'df.loc\ndf["a"].fillna(0)',
            "df.loc\ndf.fillna(0, inplace=True)",  # the frame itself
            'df.loc\ndf[["a", "b"]].fillna(0, inplace=True)',  # not a column
            'df.loc\ndf["a"].dropna(inplace=True)',  # not in the method list
            'df.loc\nx = df["a"].fillna(0, inplace=True)',  # result used: some other mistake
        ],
    )
    def test_not_reported(self, source: str) -> None:
        assert found(source, "PDD011") == []

    def test_fix(self) -> None:
        source = 'df.loc\ndf["value"].fillna(0, inplace=True)\n'
        new = fixed(source)
        assert 'df["value"] = df["value"].fillna(0)' in new
        out = run(new, {"df": _frame()})["df"]
        assert out["value"].tolist() == [1.0, -2.0, 3.0, 0.0]
        if PANDAS3:
            pd.testing.assert_frame_equal(run(source, {"df": _frame()})["df"], _frame())
        assert fixed(source, unsafe=False) == source


class TestPDD012:
    @pytest.mark.parametrize(
        ("source", "expected", "safe"),
        [
            # NeuroKit
            ('n = data["Label"].value_counts()[0]', 'data["Label"].value_counts().iloc[0]', False),
            ('x = df.agg({"c": "mean"})[0]', 'df.agg({"c": "mean"}).iloc[0]', True),
            (
                'x = df.aggregate({"c": "mean", "d": max})[-1]',
                'df.aggregate({"c": "mean", "d": max}).iloc[-1]',
                True,
            ),
            ('df = pd.DataFrame({"a": [1]})\nx = df.sum()[0]', "df.sum().iloc[0]", True),
            (
                'df = pd.DataFrame(arr, columns=["a", "b"])\nx = df.isna().sum()[1]',
                "df.isna().sum().iloc[1]",
                True,
            ),
            ('df = pd.read_csv("x.csv")\nx = df.dtypes[0]', "df.dtypes.iloc[0]", True),
            ('x = df[["a", "b"]].mean()[0]', 'df[["a", "b"]].mean().iloc[0]', True),
        ],
    )
    def test_reported(self, source: str, expected: str, safe: bool) -> None:
        (finding,) = found(source, "PDD012")
        assert finding.suggestion == expected
        assert finding.fix.safe is safe

    @pytest.mark.parametrize(
        "source",
        [
            # causalml metrics/visualize.py: unknown frame, may have RangeIndex columns
            "x = get_std_diffs(X, W).sum()[0]",
            "df = pd.DataFrame(arr)\nx = df.sum()[0]",  # integer column labels
            'df = pd.read_csv("x", header=None)\nx = df.sum()[0]',
            'df = pd.DataFrame({"a": [1]})\nx = df.sum(axis=1)[0]',  # indexed by rows
            'x = df.groupby("k").agg({"c": "mean"})[0]',  # a frame
            'x = df.agg({"c": ["mean", "max"]})[0]',  # a frame
            'x = df.agg(["mean"])[0]',
            "x = s.mode()[0]",  # RangeIndex
            "x = s.value_counts().index[0]",
            "x = s.value_counts().iloc[0]",
            'x = s.value_counts()["a"]',
            "x = s.value_counts()[0:2]",
            "x = df.sum()[0]",  # nothing known about df
        ],
    )
    def test_not_reported(self, source: str) -> None:
        assert found(source, "PDD012") == []

    def test_assignment_target_not_reported(self) -> None:
        assert found('df.agg({"c": "mean"})[0] = 1', "PDD012") == []

    def test_safe_fix_matches_pandas_2(self) -> None:
        source = 'df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})\nx = df.agg({"a": "mean", "b": "max"})[1]\n'
        new = fixed(source, unsafe=False)
        assert ".iloc[1]" in new
        assert run(new, {})["x"] == 4.0
        if PANDAS3:
            with pytest.raises(KeyError):
                run(source, {})
        else:
            assert run(source, {})["x"] == 4.0

    def test_value_counts_needs_unsafe(self) -> None:
        source = "x = s.value_counts()[0]\n"
        assert fixed(source, unsafe=False) == source
        new = fixed(source)
        assert run(new, {"s": pd.Series(["b", "a", "b"])})["x"] == 2


class TestPDD001Upcast:
    def test_kept_loop_note_mentions_row_tuples(self) -> None:
        (finding,) = found("for i, row in df.iterrows():\n    print(row['id'])", "PDD001")
        assert "itertuples" in (finding.note or "")
        assert 'to_dict("records")' in (finding.note or "")

    def test_upcast_is_real(self) -> None:
        df = pd.DataFrame({"id": [3], "x": [0.5]})
        _, row = next(df.iterrows())
        assert isinstance(row["id"], float)
        assert isinstance(next(df.itertuples(index=False)).id, (int, np.integer))
        assert isinstance(df.to_dict("records")[0]["id"], int)
