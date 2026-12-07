# Changelog

## Unreleased

- PDD009: calls pandas 3 removed, which raise there. It covers `fillna(method=)`, `.pad()`/`.backfill()`,
  `resample(...).fillna("ffill")`, `applymap`, old frequency aliases (`"H"`, `"T"`, `"M"`, `"A-DEC"`, ...)
  in offset arguments, `"5T"`/`unit="T"` in `Timedelta`, `delim_whitespace`, `infer_datetime_format`
  and `groupby(axis=0)`, each with a fix. Fixes valid on every pandas release apply with `--fix`; the ones
  needing pandas 2.1+ or 2.2+ need `--unsafe-fixes`. `groupby(axis=1)`, `groupby(...).fillna(value)`,
  `include_groups=True` and `mode.use_inf_as_na` are reported without a fix.
- `pandas-doctor rules` marks a rule with both kinds of fix as `fix+`.
- PDD010: writes through a column, `df["a"].loc[m] = v` (also `.iloc`, `.at`, `df["a"][m]`, `df.a.loc[m] -= v`),
  which do nothing on pandas 3. Unsafe fix for the `.loc` form: `df.loc[m, "a"] = v`.
- PDD011: `inplace=True` on a column, `df["a"].fillna(0, inplace=True)` (also `replace`, `clip`, `ffill`, `bfill`,
  `interpolate`, `where`, `mask`), which does nothing on pandas 3. Unsafe fix: `df["a"] = df["a"].fillna(0)`.
- PDD010 and PDD011 only report when the surrounding code shows the base is a DataFrame, not a dict of frames or an
  object holding one.
- PDD012: `[0]` on a Series indexed by labels (`value_counts()[0]`, `agg({...})[0]`, `df.sum()[0]` on a frame with
  string columns), which raises KeyError on pandas 3. Fix: `.iloc[0]` (unsafe for `value_counts`, where integer values
  make `[0]` a real label).
- PDD001: kept `iterrows` loops get a note that rows turn ints into floats, and that `itertuples(index=False)` or
  `to_dict("records")` keep each column's type.

## 0.1.2 (2026-11-12)

- MCP tools have titles, read-only/idempotent annotations, a description for every parameter, and
  descriptions that say when to use each tool and what `verify_rewrite` runs.
- The Claude Code plugin is a skill only; set up the MCP server with `claude mcp add` (see README).
- Dependabot and CodeQL.

## 0.1.1 (2026-11-12)

- Listed in the MCP Registry as `io.github.furqan-khan07/pandas-doctor` (`server.json`), with setup snippets for
  Claude Code, Cursor and other MCP clients in the README.
- A real-data example: `examples/taxi/features.py` on a month of NYC taxi trips.
- A Colab notebook to try it in the browser (`examples/try_it.ipynb`).
- `%%doctor --rewrite` no longer tells you to use `--rewrite`; it says the rewrite is in the new cell.
- `llms.txt` for AI tools that read it.

## 0.1.0 (2026-11-12)

First release.

- `pandas-doctor check`: static rules for `.py` files and notebooks, with text/JSON output,
  `--diff`, `--fix` and `--unsafe-fixes`, and config in `[tool.pandas-doctor]`. Findings are
  warnings or info; info (an `iterrows` loop with no vectorised rewrite) never fails the check.
- `pandas-doctor run script.py`: runs the script and checks each rewrite on its data
  (identical / equal values with different scalar types / equal within tolerance /
  different). It times both versions, applies only rewrites that are verified *and*
  faster, and has `--diff`, `--fix`, `--json`, `--rtol` and `--strict-types`.
- `pandas-doctor verify`: check any original/rewrite pair on given inputs.
- `%%doctor` notebook magic, with `--rewrite`.
- Rules:
  - PDD001: iterrows loops.
  - PDD002: row-wise apply.
  - PDD003: concat in a loop, an unsafe fix.
  - PDD004: element-wise apply/map.
  - PDD005: groupby-apply aggregates.
  - PDD007: cell-by-cell loops.
  - Runtime-only PDD006 (astype loops) and PDD008 (category memory).
- Integrations: pre-commit hook, GitHub Action, MCP server (`pandas-doctor mcp`) and a Claude Code
  plugin.
