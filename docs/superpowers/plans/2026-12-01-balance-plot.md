# Balance Plot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After `propensity_matching`, the chat model can draw a love plot of covariate balance with `viz_balance`.

**Architecture:** Matching saves its balance tables as a dataset `<output_name>_balance` (fixed column list) and names `viz_balance(dataset = '...')` in its reply; `viz_balance` reads that table and calls a new p2a-core chart `balance_plot`. Same pattern as the saved coefficient table and `viz_coefficient`.

**Tech Stack:** Rust, plotters (via the existing chart helpers in `visualization/charts.rs`), rmcp tool macros, polars.

**Spec:** `docs/superpowers/specs/2026-12-01-balance-plot-design.md`

## Global Constraints

- Builds and tests run on gazelle (rsync the worktree to `gazelle:bench/prompt2analytics/`).
- MCP tool names unchanged; `TIER1_TOOLS` and the tier1 prompt unchanged (byte-identical).
- Every new request struct has `#[serde(deny_unknown_fields)]`; every numeric field gets a rule in `tools/limits/rules.rs`.
- Balance table columns, in order: `covariate, smd_before, smd_after, var_ratio_before, var_ratio_after, ecdf_max_before, ecdf_max_after`.
- Threshold default 0.1; must be finite and > 0.
- No test_validate changes; never commit `performance/`.

## Review Focus

1. A covariate whose SMD is NaN (constant covariate) must not break the plot: skipped and counted.
2. A second matching with the same output name replaces the earlier balance table, never another dataset of that name (suffix `_2`).
3. A user dataset that happens to be called `<x>_matched_balance` but is not a balance table is never overwritten.
4. `viz_balance` on the matched sample (not the balance table) refuses and names the right dataset to pass.
5. A threshold of 0, negative or NaN is refused, not drawn.

---

### Task 1: `balance_plot` chart in p2a-core

**Files:**
- Modify: `crates/p2a-core/src/visualization/charts.rs` (after `coefficient_plot`); re-export where `coefficient_plot` is re-exported.

**Interfaces:**
- Produces: `pub struct BalancePlotResult { pub image_base64: String, pub svg: Option<String>, pub n_covariates: usize, pub n_skipped: usize }` and
  `pub fn balance_plot(names: &[String], before: &[f64], after: &[f64], threshold: f64, config: ChartConfig) -> Result<BalancePlotResult, VisualizationError>`.

- [ ] Step 1: tests in the charts test module: `balance_plot_draws_one_row_per_covariate` (3 names → `n_covariates == 3`, non-empty PNG); `balance_plot_skips_nan_rows` (one NaN in `after` → `n_covariates == 2`, `n_skipped == 1`); `balance_plot_refuses_bad_input` (empty, mismatched lengths, threshold 0 / -1 / NaN → `Err(InvalidData)`).
- [ ] Step 2: run `cargo test -p p2a-core --lib --no-default-features --features ci -- balance_plot` → fails to compile.
- [ ] Step 3: implement. Horizontal layout as `coefficient_plot` (covariates on y in table order, x = SMD), x range covering all values, 0 and ±threshold; grey line at 0, dashed lines at ±threshold; before = hollow circle, after = filled circle in `DEFAULT_SERIES_COLOR`; legend "Before matching" / "After matching"; default title "Covariate Balance", x label "Standardized mean difference".
- [ ] Step 4: rerun → pass.
- [ ] Step 5: commit `feat(viz): balance_plot draws a love plot of standardized mean differences`.

### Task 2: matching saves its balance table and names the plot call

**Files:**
- Modify: `crates/p2a-mcp/src/tools/handlers/causal.rs` (`propensity_matching`, new helpers next to `effect_call_line`).

**Interfaces:**
- Produces: `pub(crate) const BALANCE_TABLE_COLUMNS: [&str; 7]`; `pub(crate) fn is_balance_table(ds: &Dataset) -> bool`; `fn balance_table(result: &MatchResult) -> Result<Dataset, String>`; `pub(crate) fn balance_call_line(table: &str) -> String` naming `viz_balance(dataset = '<table>')`.
- Consumes: `regression::save_table(datasets, base, table, is_balance_table)`.

- [ ] Step 1: tests: `the_matching_reply_names_a_viz_balance_call` (the `k = 'v'` pairs of `balance_call_line("lalonde_matched_balance")` deserialize into `BalancePlotRequest`, dataset equal); `matching_saves_its_balance_table` (bundled lalonde through `server_with`, call `propensity_matching` with treat and the lalonde starter covariates: the reply names `lalonde_matched_balance`, the dataset has exactly `BALANCE_TABLE_COLUMNS`, its `smd_before`/`smd_after` equal the `std_diff` of a direct `match_it_with` result row by row, and a second call reuses the name); `matching_never_overwrites_a_dataset_named_like_its_balance_table` (preloaded `lalonde_matched_balance` with other columns survives; the table goes to `lalonde_matched_balance_2`).
- [ ] Step 2: run → fail (missing items). Task 3's request struct is needed by the first test; write Task 3 Step 3's struct first if compiling in this order.
- [ ] Step 3: implement; save under `format!("{name}_balance")`; reply line after the "Matched sample saved" line and before `effect_call_line`.
- [ ] Step 4: rerun → pass.
- [ ] Step 5: commit with Task 3 (they share the request struct).

### Task 3: `viz_balance` tool and its wiring

**Files:**
- Modify: `tools/requests/viz.rs` (`BalancePlotRequest { dataset: String, threshold: Option<f64>, title: Option<String> }`), `tools/handlers/viz.rs` (handler; redirects), `tools/limits/rules.rs` (`threshold`: `Exempt("reference line on the plot; costs nothing")`), `server.rs` (`dispatch!("viz_balance" => BalancePlotRequest => viz_balance)`), `tools/registry.rs` (`("viz_balance", C::Visualization, &["propensity_matching"], Some("cobalt::love.plot()"))`), `llm/tool_index.rs` (`CORE_TOOLS` gains `"viz_balance"`), `docs/guides/MCP_TOOL_EXAMPLES.md`, regenerated `README.md` and `docs/mcp/tools-reference.md`, tool counts 273 → 274 and 266 → 267 in README and CLAUDE.md.

- [ ] Step 1: tests in viz.rs: `viz_balance_plots_a_saved_balance_table` (image content, text reports the counts over the threshold before and after); `viz_balance_refuses_other_datasets` (matched sample → error naming `propensity_matching` and `_balance`); `viz_balance_refuses_a_bad_threshold` (0, -0.1, NaN); `plots_of_a_balance_table_point_to_viz_balance` (scatter, line, boxplot). In tool_index.rs: `the_balance_reply_names_a_core_tool` (registered tools named as `name(` in `balance_call_line` = `["viz_balance"]`, all in `CORE_TOOLS`).
- [ ] Step 2: run → fail.
- [ ] Step 3: implement; the redirect reuses the coefficient refusal shape with a balance wording.
- [ ] Step 4: `cargo run -p p2a-mcp --example generate_tool_docs`; update counts; run the CI p2a-mcp test set → all pass (including `tool_examples_doc`, registry and limits exhaustiveness tests).
- [ ] Step 5: commit `feat(mcp): viz_balance plots the balance table matching saves`.

### Task 4: verification

- [ ] fmt; clippy (CI lines) with no new warnings in changed files; p2a-core viz tests; p2a-mcp CI test set; dioxus wasm check.
- [ ] Gazelle backend rebuild and browser replay with openai/gpt-4o: lalonde starter, then "is the matched sample balanced? show it" → love plot.
