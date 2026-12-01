# Balance plot after matching: design

## Why

In the web chat, after the lalonde matching, a request like "is the matched sample balanced?
show it" ends in a table. The model tries a grouped boxplot or answers from the SMD table,
because no tool draws a balance plot. Reviewers trying the demo hit this right after the
starter prompt.

## Goal

After `propensity_matching`, the chat model can draw a love plot of the balance before and
after matching, with the same numbers as the printed balance table, without rerunning the
matching.

Non-goals: balance plots for CBPS, WeightIt, TWANG, entropy balancing and SBW (matching only
for now); an interactive (HTML) version; recomputing balance from data.

Anti-goals: a plot whose numbers differ from the printed table; changing the matched sample or
the matching reply's existing numbers; changing the tier1 tool list or prompt.

## Approaches

- **A. Saved balance table plus a `viz_balance` tool (chosen).** Matching saves its balance
  table as a dataset; a new tool draws the love plot from it; the matching reply names the
  exact call. Same pattern as the saved coefficient table and `viz_coefficient`. Costs a new
  tool (273 -> 274).
- B. A `plot = true` option on `propensity_matching`. Rejected: the model would have to rerun
  the matching to show the plot, which re-registers the matched sample.
- C. Matching always returns the plot. Rejected: an image on every matching call, and a change
  to what the model sees after matching in every run.

## Design

1. **Balance table dataset.** `propensity_matching` saves `<output_name>_balance` (default
   `<dataset>_matched_balance`) next to the matched sample, one row per covariate (as in the
   printed table, level indicators included), columns in this order:
   `covariate, smd_before, smd_after, var_ratio_before, var_ratio_after, ecdf_max_before,
   ecdf_max_after`, from `MatchResult::balance_before` / `balance_after` (`std_diff`,
   `var_ratio`, `ecdf_max`; NaN stays NaN, i.e. missing). Replacement rule as for coefficient
   tables: replace an earlier balance table of that name, never another dataset (suffix
   `_2`, `_3`, ...). `is_balance_table(ds)` recognises the exact column list.
2. **Reply line.** The matching reply gains one line naming
   `viz_balance(dataset = '<saved name>')`, before the existing effect-call line. A test
   parses the suggested call into the new request struct.
3. **`viz_balance` tool** (viz handlers). Request: `dataset` (required), `threshold`
   (default 0.1, finite and > 0), `title`, `width`, `height` as the other static viz tools;
   `#[serde(deny_unknown_fields)]`. Refuses a dataset that is not a balance table, naming
   `propensity_matching`. Draws a static PNG: one row per covariate in table order, a dot for
   before (hollow) and after (filled) at the signed SMD, a vertical line at 0 and dashed lines
   at +/- threshold, legend "Before matching" / "After matching". The text part reports how
   many covariates exceed the threshold before and after.
4. **Core chart.** `p2a_core::visualization::charts::balance_plot(names, before, after,
   threshold, config) -> Result<_, VisualizationError>` next to `coefficient_plot`; NaN SMDs
   are skipped with a note, an empty or mismatched input is an error.
5. **Reaching the tool.** `viz_balance` goes into `CORE_TOOLS` (index mode). `viz_scatter`,
   `viz_line` and `viz_boxplot` on a balance table refuse with a pointer to `viz_balance`, as
   they do for coefficient tables. `TIER1_TOOLS` and the tier1 prompt are unchanged.
6. **Wiring.** Limits rules for the new fields, the `dispatch!` arm, a `CATEGORY_TABLE` row
   (visualization; related `propensity_matching`; R equivalent `cobalt::love.plot`), an
   example in `docs/guides/MCP_TOOL_EXAMPLES.md`, regenerated tool docs, and the tool counts
   (273 -> 274, 266 -> 267) wherever the docs tests check them, plus CLAUDE.md.

## Checks

- Tests first: the saved table's columns and values equal the result's balance tables; the
  reply's call deserialises; the plot draws and refuses non-balance datasets; the redirects.
- p2a-mcp CI test set, p2a-core viz tests, fmt, clippy clean on the changed files, wasm check.
- Browser replay on gazelle with openai/gpt-4o: lalonde starter, then "is the matched sample
  balanced? show it".

## Left to the builder

Colours and marker sizes (follow `coefficient_plot`), the exact wording of the reply line and
refusals, and where the threshold count appears in the text.

## Outside this repo

The paper states tool counts in prose; they are not touched here and drift by one until the
next re-pin of `SOFTWARE_VERSION`.
