//! Data munging tool handlers.
//!
//! This module defines data munging tool handlers using the `#[tool_router(router = munging_router)]` pattern.

use rmcp::{
    ErrorData as McpError,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, Content},
    tool, tool_router,
};
use std::collections::HashMap;

use crate::server::AnalyticsServer;
use crate::tools::common::parse_choice_value;
use crate::tools::handlers::data::format_significant;
use crate::tools::limits::{self, Family, LimitViolation};
use crate::tools::requests::munging::*;
use p2a_core::options::Choices;

use p2a_core::{
    data::{
        Dataset,
        munging::{
            AggFn,
            AggSpec,
            ArithOp,
            BinOptions,
            BinStrategy,
            CastOptions,
            FillStrategy,
            JoinType,
            MungeError,
            MutateExpr,
            OneHotOutcome,
            // Feature engineering
            ShiftOptions,
            aggregate::value_counts_with,
            bin_with,
            clean::{FillStrategyKind, ReplaceOptions, fill_na_by, fill_na_with, replace_with},
            concat,
            deduplicate,
            diff_with,
            drop_columns,
            // Clean operations
            drop_na,
            estimate_join_shape,
            // Transform operations
            filter,
            filter_in,
            fresh_seed,
            // Aggregate operations
            group_by,
            // Join operations
            join,
            lag_with,
            lead_with,
            melt,
            mutate,
            normalize,
            one_hot_encode_with,
            pct_change_with,
            // Reshape operations
            pivot,
            regex_count,
            regex_extract,
            regex_replace,
            regex_replace_bytes,
            rename,
            sample,
            sample_rows,
            select,
            sort,
            standardize,
            str_concat,
            str_length,
            str_split,
            str_split_part_count,
            str_substring,
            take_rows,
            to_lowercase,
            to_uppercase,
            // String operations
            trim,
        },
    },
    regression::{CovarianceType, run_ols},
    stats::correlation_matrix,
};

/// The fill strategy of `munge_fill_na` and of the cleaning tools' `fill_na`: keywords are case-
/// and separator-insensitive ([`FillStrategy::parse`]) and the constant comes from `value` with its
/// case kept. No strategy with a value means 'constant'; neither is an error. An error is the text
/// of a tool error; an unknown keyword adds how to pass a constant.
pub(crate) fn parse_fill_strategy(
    strategy: Option<&str>,
    value: Option<&str>,
) -> Result<FillStrategy, String> {
    let keyword = match (strategy.map(str::trim).filter(|s| !s.is_empty()), value) {
        (Some(keyword), _) => keyword,
        (None, Some(_)) => "constant",
        (None, None) => {
            return Err(format!(
                "fill_na needs a strategy ({}) or a fill value in 'value'",
                FillStrategyKind::choices().help()
            ));
        }
    };
    FillStrategy::parse(keyword, value).map_err(|e| {
        let mut message = match e {
            MungeError::InvalidExpression(m) => m,
            other => other.to_string(),
        };
        if keyword.parse::<FillStrategyKind>().is_err() {
            message.push_str(
                ". To fill with a constant, use strategy 'constant' and put the fill value in \
                 'value'.",
            );
        }
        message
    })
}

/// How a cleaning log names a fill strategy: "mode", "constant 'Unknown'" (the value cut to 40
/// characters).
pub(crate) fn fill_label(strategy: &FillStrategy) -> String {
    match strategy {
        FillStrategy::Constant(v) => format!("constant '{}'", p2a_text::ellipsize(v, 40)),
        other => other.kind().to_string(),
    }
}

/// A value as a reply prints it: "NA (missing)" for a missing value, text quoted (cut to 40
/// characters), anything else as polars writes the value ("2", "true", "2.5").
fn cell_label(v: &p2a_core::polars::prelude::AnyValue, quoted: bool) -> String {
    use p2a_core::polars::prelude::AnyValue;
    match v {
        AnyValue::Null => "NA (missing)".to_string(),
        v if quoted => format!("'{}'", p2a_text::ellipsize(&v.str_value(), 40)),
        v => v.str_value().into_owned(),
    }
}

/// The `how` of `drop_na`, as the core takes it.
pub(crate) const DROP_HOW: Choices<&'static str> = Choices {
    option: "how",
    values: &[(&["any"], "any"), (&["all"], "all")],
};

/// The operations of `batch_process`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchOperation {
    Describe,
    Correlation,
    Ols,
}

const BATCH_OPERATIONS: Choices<BatchOperation> = Choices {
    option: "operation",
    values: &[
        (&["describe"], BatchOperation::Describe),
        (&["correlation"], BatchOperation::Correlation),
        (&["ols"], BatchOperation::Ols),
    ],
};

/// The comparisons of `compare_datasets`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Comparison {
    Summary,
    Distribution,
    Correlation,
}

const COMPARISONS: Choices<Comparison> = Choices {
    option: "comparison_type",
    values: &[
        (&["summary"], Comparison::Summary),
        (&["distribution"], Comparison::Distribution),
        (&["correlation"], Comparison::Correlation),
    ],
};

#[tool_router(router = munging_router, vis = "pub")]
impl AnalyticsServer {
    /// Batch process multiple datasets with the same operation.
    #[tool(
        description = "Run the same analysis (describe, correlation, or OLS regression) on multiple datasets at once. Useful for comparing results across datasets or processing survey waves."
    )]
    pub async fn batch_process(
        &self,
        Parameters(request): Parameters<BatchProcessRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::polars::prelude::*;

        if request.datasets.is_empty() {
            return Ok(CallToolResult::error(vec![Content::text(
                "At least one dataset must be specified".to_string(),
            )]));
        }

        let operation = match parse_choice_value(&BATCH_OPERATIONS, &request.operation) {
            Ok(op) => op,
            Err(e) => return Ok(CallToolResult::error(vec![Content::text(e)])),
        };

        let datasets = self.datasets.read().await;
        let mut results = Vec::new();
        let mut combined_stats: Option<Vec<(String, Vec<f64>)>> =
            if request.combine_results.unwrap_or(false) {
                Some(Vec::new())
            } else {
                None
            };

        for ds_name in &request.datasets {
            let dataset = match datasets.get(ds_name) {
                Some(ds) => ds,
                None => {
                    results.push(format!("Dataset '{}': NOT FOUND", ds_name));
                    continue;
                }
            };

            let df = dataset.df();
            let result = match operation {
                BatchOperation::Describe => {
                    // Summary statistics of the requested columns, or of every numeric one
                    let columns: Vec<String> = match request.columns {
                        Some(ref cols) => cols.clone(),
                        None => numeric_column_names(df),
                    };

                    let mut stats_output = format!("Dataset: {}\n", ds_name);
                    stats_output.push_str(&format!("{:-<60}\n", ""));

                    for col_name in &columns {
                        match column_summary(dataset, col_name) {
                            Ok(st) => {
                                stats_output.push_str(&format!(
                                    "  {}: n={}, mean={:.4}, std={:.4}, min={:.4}, max={:.4}\n",
                                    col_name, st.n, st.mean, st.sd, st.min, st.max
                                ));
                                if let Some(ref mut combined) = combined_stats {
                                    combined.push((
                                        format!("{}:{}", ds_name, col_name),
                                        vec![st.n as f64, st.mean, st.sd, st.min, st.max],
                                    ));
                                }
                            }
                            Err(e) => {
                                stats_output.push_str(&format!("  {}: {}\n", col_name, e));
                            }
                        }
                    }
                    stats_output
                }
                BatchOperation::Correlation => {
                    // Correlations of the requested columns, or of every numeric one
                    let columns: Vec<String> = match request.columns {
                        Some(ref cols) => cols.clone(),
                        None => numeric_column_names(df),
                    };
                    match correlation_of(dataset, &columns) {
                        Ok(corr) => format!("Dataset: {}\n{}", ds_name, corr.to_string_table()),
                        Err(e) => format!("Dataset '{}': Error - {}", ds_name, e),
                    }
                }
                BatchOperation::Ols => {
                    // Run OLS regression
                    if let Some(ref cols) = request.columns {
                        if cols.len() < 2 {
                            format!(
                                "Dataset '{}': OLS requires at least 2 columns (dependent + independent)",
                                ds_name
                            )
                        } else {
                            let y_col = &cols[0];
                            let x_cols: Vec<&str> = cols[1..].iter().map(|s| s.as_str()).collect();

                            match run_ols(dataset, y_col, &x_cols, true, CovarianceType::HC1) {
                                Ok(ols_result) => {
                                    let mut output = format!("Dataset: {}\n{:-<60}\n", ds_name, "");
                                    output.push_str(&format!(
                                        "R²: {:.4}, Adj R²: {:.4}\n",
                                        ols_result.r_squared, ols_result.adj_r_squared
                                    ));
                                    output.push_str(&format!(
                                        "F-stat: {:.4}\n",
                                        ols_result.f_statistic
                                    ));
                                    for coef in &ols_result.coefficients {
                                        output.push_str(&format!(
                                            "  {}: coef={:.4}, se={:.4}, t={:.4}, p={:.4}\n",
                                            coef.name,
                                            coef.estimate,
                                            coef.std_error,
                                            coef.t_value,
                                            coef.p_value
                                        ));
                                    }
                                    output
                                }
                                Err(e) => format!("Dataset '{}': Error - {}", ds_name, e),
                            }
                        }
                    } else {
                        format!(
                            "Dataset '{}': OLS requires columns to be specified",
                            ds_name
                        )
                    }
                }
            };

            results.push(result);
        }

        let mut output = format!("Batch Processing Results\n{}\n\n", "=".repeat(40));
        output.push_str(&format!("Datasets processed: {}\n", request.datasets.len()));
        output.push_str(&format!("Operation: {}\n\n", request.operation));

        for result in results {
            output.push_str(&result);
            output.push_str("\n\n");
        }

        // Add combined summary if requested
        if let Some(combined) = combined_stats {
            if !combined.is_empty() {
                output.push_str(&format!("Combined Summary\n{}\n", "-".repeat(40)));
                for (name, stats) in combined {
                    output.push_str(&format!(
                        "{}: n={}, mean={:.4}, std={:.4}, min={:.4}, max={:.4}\n",
                        name, stats[0] as usize, stats[1], stats[2], stats[3], stats[4]
                    ));
                }
            }
        }

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// Compare the same columns across multiple datasets.
    #[tool(
        description = "Compare statistics for specific columns across multiple datasets. Useful for comparing distributions, means, and correlations between different datasets (e.g., treatment vs control, before vs after). Missing values (null or NaN) are skipped; differences are of the first two datasets (second minus first)."
    )]
    pub async fn compare_datasets(
        &self,
        Parameters(request): Parameters<CompareDatasetRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::polars::prelude::*;

        if request.datasets.len() < 2 {
            return Ok(CallToolResult::error(vec![Content::text(
                "At least two datasets must be specified for comparison".to_string(),
            )]));
        }

        if request.columns.is_empty() {
            return Ok(CallToolResult::error(vec![Content::text(
                "At least one column must be specified for comparison".to_string(),
            )]));
        }

        let comparison_type = request.comparison_type.as_deref().unwrap_or("summary");
        let comparison = match parse_choice_value(&COMPARISONS, comparison_type) {
            Ok(c) => c,
            Err(e) => return Ok(CallToolResult::error(vec![Content::text(e)])),
        };
        let datasets = self.datasets.read().await;

        let mut output = format!("Dataset Comparison\n{}\n\n", "=".repeat(40));
        output.push_str(&format!("Datasets: {:?}\n", request.datasets));
        output.push_str(&format!("Columns: {:?}\n", request.columns));
        output.push_str(&format!("Comparison type: {}\n\n", comparison_type));

        // Collect statistics for each dataset and column (an error names why a column has none)
        let mut all_stats: HashMap<String, HashMap<String, Result<ColumnSummary, String>>> =
            HashMap::new();

        for ds_name in &request.datasets {
            let dataset = match datasets.get(ds_name) {
                Some(ds) => ds,
                None => {
                    output.push_str(&format!("Warning: Dataset '{}' not found\n", ds_name));
                    continue;
                }
            };

            let ds_stats = request
                .columns
                .iter()
                .map(|c| (c.clone(), column_summary(dataset, c)))
                .collect();
            all_stats.insert(ds_name.clone(), ds_stats);
        }

        let summary_of = |ds: &str, col: &str| -> Option<&ColumnSummary> {
            all_stats.get(ds)?.get(col)?.as_ref().ok()
        };

        match comparison {
            Comparison::Summary => {
                // Side-by-side comparison table
                for col_name in &request.columns {
                    output.push_str(&format!("\nColumn: {}\n{}\n", col_name, "-".repeat(60)));
                    output.push_str(&format!(
                        "{:<20} {:>10} {:>12} {:>12} {:>12} {:>12}\n",
                        "Dataset", "N", "Mean", "Std Dev", "Min", "Max"
                    ));
                    output.push_str(&format!("{}\n", "-".repeat(80)));

                    for ds_name in &request.datasets {
                        match all_stats.get(ds_name).and_then(|s| s.get(col_name)) {
                            Some(Ok(st)) => output.push_str(&format!(
                                "{:<20} {:>10} {:>12.4} {:>12.4} {:>12.4} {:>12.4}\n",
                                ds_name, st.n, st.mean, st.sd, st.min, st.max
                            )),
                            Some(Err(e)) => {
                                output.push_str(&format!("{:<20} {}\n", ds_name, e));
                            }
                            None => {}
                        }
                    }

                    // Calculate and show differences between first two datasets
                    if request.datasets.len() >= 2 {
                        let ds1 = &request.datasets[0];
                        let ds2 = &request.datasets[1];
                        if let (Some(stats1), Some(stats2)) =
                            (summary_of(ds1, col_name), summary_of(ds2, col_name))
                        {
                            let mean_diff = stats2.mean - stats1.mean;
                            let pct_diff = if stats1.mean.abs() > 1e-10 {
                                (mean_diff / stats1.mean) * 100.0
                            } else {
                                f64::NAN
                            };
                            output.push_str(&format!(
                                "\nDifference ({} - {}): mean diff = {:.4} ({:.2}%)\n",
                                ds2, ds1, mean_diff, pct_diff
                            ));
                        }
                    }
                }
            }
            Comparison::Distribution => {
                // Distribution comparison (basic)
                for col_name in &request.columns {
                    output.push_str(&format!(
                        "\nColumn: {} - Distribution Comparison\n{}\n",
                        col_name,
                        "-".repeat(60)
                    ));

                    for ds_name in &request.datasets {
                        match all_stats.get(ds_name).and_then(|s| s.get(col_name)) {
                            Some(Ok(st)) => {
                                let range = st.max - st.min;
                                let cv = if st.mean.abs() > 1e-10 {
                                    st.sd / st.mean.abs()
                                } else {
                                    f64::NAN
                                };
                                output.push_str(&format!(
                                    "{}: n={}, range={:.4}, CV={:.4}\n",
                                    ds_name, st.n, range, cv
                                ));
                            }
                            Some(Err(e)) => output.push_str(&format!("{}: {}\n", ds_name, e)),
                            None => {}
                        }
                    }
                }
            }
            Comparison::Correlation => {
                // Correlation comparison (if multiple columns)
                if request.columns.len() < 2 {
                    output.push_str("Correlation comparison requires at least 2 columns\n");
                } else {
                    let mut matrices = Vec::with_capacity(request.datasets.len());
                    for ds_name in &request.datasets {
                        let Some(dataset) = datasets.get(ds_name) else {
                            matrices.push(None);
                            continue;
                        };
                        match correlation_of(dataset, &request.columns) {
                            Ok(corr) => {
                                output.push_str(&format!(
                                    "\n{}\n{}",
                                    ds_name,
                                    corr.to_string_table()
                                ));
                                matrices.push(Some(corr));
                            }
                            Err(e) => {
                                output.push_str(&format!("\n{}: Error - {}\n", ds_name, e));
                                matrices.push(None);
                            }
                        }
                    }
                    // The difference of the first two datasets, cell by cell
                    if let [Some(c1), Some(c2), ..] = matrices.as_slice() {
                        output.push_str(&format!(
                            "\nDifference ({} - {})\n{}",
                            request.datasets[1],
                            request.datasets[0],
                            correlation_difference(c1, c2)
                        ));
                    }
                }
            }
        }

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// Filter rows in a dataset based on a condition.
    #[tool(
        description = "Filter rows in a dataset based on a column condition. Supports operators: 'eq', 'ne', 'gt', 'ge', 'lt', 'le', 'contains', 'not_contains', 'starts_with', 'ends_with', 'regex', 'not_regex' with one `value`, and 'in' / 'not_in' with a list of `values` (keep or drop several values in one call). Values are parsed based on the column type."
    )]
    pub async fn munge_filter(
        &self,
        Parameters(request): Parameters<FilterDatasetRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let list_op = match request.op.trim().to_ascii_lowercase().as_str() {
            "in" | "%in%" => Some(false),
            "not_in" | "notin" | "not in" | "!in" => Some(true),
            _ => None,
        };
        let filtered = match (list_op, &request.value, &request.values) {
            (Some(negate), None, Some(values)) => {
                let values: Vec<&str> = values.iter().map(String::as_str).collect();
                filter_in(dataset, &request.column, &values, negate)
            }
            (Some(_), _, _) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Filter failed: op '{}' takes the list `values` (e.g. \"values\": [\"a\", \"b\"]) and no `value`.",
                    request.op
                ))]));
            }
            (None, Some(value), None) => filter(dataset, &request.column, &request.op, value),
            (None, _, _) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Filter failed: op '{}' takes one `value` and no `values`; use op 'in' or 'not_in' for a list.",
                    request.op
                ))]));
            }
        };
        let result = match filtered {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Filter failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());
        let n_rows = result.nrows();
        let n_cols = result.ncols();

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Filtered dataset saved as '{}' ({} rows, {} columns)",
                result_name, n_rows, n_cols
            ),
            &replaced,
        ))]))
    }

    /// Select specific columns from a dataset.
    #[tool(description = "Select (keep) specific columns from a dataset, dropping all others.")]
    pub async fn munge_select(
        &self,
        Parameters(request): Parameters<SelectColumnsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let cols: Vec<&str> = request.columns.iter().map(|s| s.as_str()).collect();
        let result = match select(dataset, &cols) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Select failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());
        let n_rows = result.nrows();
        let n_cols = result.ncols();

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Selected {} columns, saved as '{}' ({} rows)",
                n_cols, result_name, n_rows
            ),
            &replaced,
        ))]))
    }

    /// Drop columns from a dataset.
    #[tool(description = "Drop (remove) specific columns from a dataset.")]
    pub async fn munge_drop_columns(
        &self,
        Parameters(request): Parameters<DropColumnsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let cols: Vec<&str> = request.columns.iter().map(|s| s.as_str()).collect();
        let result = match drop_columns(dataset, &cols) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Drop columns failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());
        let n_rows = result.nrows();
        let n_cols = result.ncols();

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Dropped {} columns, saved as '{}' ({} rows, {} columns remaining)",
                request.columns.len(),
                result_name,
                n_rows,
                n_cols
            ),
            &replaced,
        ))]))
    }

    /// Rename columns in a dataset.
    #[tool(description = "Rename columns in a dataset. Provide pairs of [old_name, new_name].")]
    pub async fn munge_rename(
        &self,
        Parameters(request): Parameters<RenameColumnsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let renames: Vec<(&str, &str)> = request
            .renames
            .iter()
            .filter_map(|pair| {
                if pair.len() >= 2 {
                    Some((pair[0].as_str(), pair[1].as_str()))
                } else {
                    None
                }
            })
            .collect();

        let result = match rename(dataset, &renames) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Rename failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Renamed {} columns, saved as '{}'",
                renames.len(),
                result_name
            ),
            &replaced,
        ))]))
    }

    /// Sort a dataset by one or more columns.
    #[tool(description = "Sort a dataset by one or more columns in ascending or descending order.")]
    pub async fn munge_sort(
        &self,
        Parameters(request): Parameters<SortDatasetRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let by_cols: Vec<&str> = request.by.iter().map(|s| s.as_str()).collect();
        let descending = request.descending.unwrap_or(false);
        let descending_flags: Vec<bool> = vec![descending; by_cols.len()];

        let result = match sort(dataset, &by_cols, &descending_flags) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Sort failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());
        let n_rows = result.nrows();

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Sorted by {:?} ({}), saved as '{}' ({} rows)",
                request.by,
                if descending {
                    "descending"
                } else {
                    "ascending"
                },
                result_name,
                n_rows
            ),
            &replaced,
        ))]))
    }

    /// Join two datasets on key columns.
    #[tool(
        description = "Join two datasets on key columns. Supports 'left', 'right', 'inner', and 'full' join types. A full join has one column per key; missing keys match each other, as in dplyr and base::merge."
    )]
    pub async fn munge_join(
        &self,
        Parameters(request): Parameters<JoinDatasetsRequest>,
    ) -> Result<CallToolResult, McpError> {
        // Owned copies (polars columns are reference-counted): the read lock is
        // released before the join is estimated and computed.
        let (left_ds, right_ds) = {
            let datasets = self.datasets.read().await;
            (
                datasets.get(&request.left).cloned(),
                datasets.get(&request.right).cloned(),
            )
        };

        let left_ds = match left_ds {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Left dataset '{}' not found.",
                    request.left
                ))]));
            }
        };

        let right_ds = match right_ds {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Right dataset '{}' not found.",
                    request.right
                ))]));
            }
        };

        let left_on: Vec<&str> = request.left_on.iter().map(|s| s.as_str()).collect();
        let right_on_vec: Option<Vec<&str>> = request
            .right_on
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());
        let right_on: Option<&[&str]> = right_on_vec.as_deref();
        let suffix: Option<&str> = request.suffix.as_deref();

        let join_type_name = request.join_type.as_deref().unwrap_or("left");
        let join_type = match join_type_name {
            "left" => JoinType::Left,
            "right" => JoinType::Right,
            "inner" => JoinType::Inner,
            "full" => JoinType::Full,
            _ => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Unknown join type: '{}'. Use 'left', 'right', 'inner', or 'full'.",
                    join_type_name
                ))]));
            }
        };

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| format!("{}_{}", request.left, request.right));

        // With a join_output_rows budget or dataset quotas, predict the
        // result size from per-key counts before joining: its rows, how often
        // a row of each dataset repeats in it, and so what the rows of both
        // datasets' columns take.
        let limits = limits::current();
        if limits.join_output_rows.is_some() || bound::active() {
            let shape =
                match estimate_join_shape(&left_ds, &right_ds, &left_on, right_on, join_type) {
                    Ok(shape) => shape,
                    Err(e) => return Ok(join_failed(&e)),
                };
            let rows = shape.rows;
            if let Err(v) = limits.check_budget(
                "munge_join",
                "join_output_rows",
                rows,
                limits.join_output_rows,
            ) {
                return Ok(refused(v));
            }
            if bound::active() {
                let bytes = bound::join(
                    left_ds.df(),
                    right_ds.df(),
                    &shape,
                    suffix.unwrap_or("_right"),
                );
                let repeats = shape.max_left_repeat.max(shape.max_right_repeat);
                let mut advice = vec!["select fewer columns first (munge_select)"];
                if repeats > 1 {
                    advice.insert(0, "join on keys that repeat less");
                } else {
                    advice.push("filter the rows first");
                }
                bound::admit(
                    "munge_join",
                    &result_name,
                    bytes,
                    || {
                        let cause =
                            format!("{rows} joined rows (`left_on`, `join_type` {join_type_name})");
                        if repeats > 1 {
                            format!("{cause}, a row of one dataset repeated up to {repeats} times")
                        } else {
                            cause
                        }
                    },
                    &advice,
                )
                .await?;
            }
        }

        let result = match join(&left_ds, &right_ds, &left_on, right_on, join_type, suffix) {
            Ok(ds) => ds,
            Err(e) => return Ok(join_failed(&e)),
        };
        let n_rows = result.nrows();
        let n_cols = result.ncols();

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, None);
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "{} join completed, saved as '{}' ({} rows, {} columns)",
                join_type_name, result_name, n_rows, n_cols
            ),
            &replaced,
        ))]))
    }

    /// Concatenate multiple datasets vertically.
    #[tool(
        description = "Concatenate (row-bind) multiple datasets vertically, as dplyr::bind_rows: the result has every column of any dataset, missing in the rows of a dataset that lacks it; integer and float columns of one name combine as float; text and numbers do not."
    )]
    pub async fn munge_concat(
        &self,
        Parameters(request): Parameters<ConcatDatasetsRequest>,
    ) -> Result<CallToolResult, McpError> {
        // Owned copies (polars columns are reference-counted): the read lock
        // is released before the result is bounded and built.
        let mut owned: Vec<Dataset> = Vec::with_capacity(request.datasets.len());
        {
            let datasets = self.datasets.read().await;
            for name in &request.datasets {
                match datasets.get(name) {
                    Some(ds) => owned.push(ds.clone()),
                    None => {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "Dataset '{}' not found.",
                            name
                        ))]));
                    }
                }
            }
        }
        let ds_list: Vec<&Dataset> = owned.iter().collect();

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| "concatenated".to_string());

        // A dataset may be listed many times, and a column one dataset
        // lacks is filled with nulls in it.
        if bound::active() {
            let frames: Vec<_> = ds_list.iter().map(|ds| ds.df()).collect();
            let bytes = bound::concat(&frames);
            bound::admit(
                "munge_concat",
                &result_name,
                bytes,
                || {
                    let rows: usize = ds_list.iter().map(|ds| ds.nrows()).sum();
                    format!(
                        "row-binding the {} `datasets` ({rows} rows)",
                        request.datasets.len()
                    )
                },
                &["list fewer datasets", "filter their rows first"],
            )
            .await?;
        }

        let result = match concat(&ds_list) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Concat failed: {}",
                    e
                ))]));
            }
        };

        let n_rows = result.nrows();
        let n_cols = result.ncols();

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, None);
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Concatenated {} datasets, saved as '{}' ({} rows, {} columns)",
                request.datasets.len(),
                result_name,
                n_rows,
                n_cols
            ),
            &replaced,
        ))]))
    }

    /// Group by columns and compute aggregations.
    #[tool(
        description = "Group a dataset by columns and compute aggregations: one row per group, sorted by the group columns, missing values last (as dplyr::summarise). Supported functions: 'count', 'sum', 'mean', 'median', 'min', 'max', 'std', 'var', 'first', 'last'."
    )]
    pub async fn munge_group_by(
        &self,
        Parameters(request): Parameters<GroupByRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let by_cols: Vec<&str> = request.by.iter().map(|s| s.as_str()).collect();

        // Parse aggregation specs
        let mut agg_specs: Vec<AggSpec> = Vec::new();
        for spec in &request.aggs {
            if spec.len() >= 2 {
                let col = &spec[0];
                let func_str = spec[1].to_lowercase();
                let agg_fn = match func_str.as_str() {
                    "count" => AggFn::Count,
                    "sum" => AggFn::Sum,
                    "mean" => AggFn::Mean,
                    "median" => AggFn::Median,
                    "min" => AggFn::Min,
                    "max" => AggFn::Max,
                    "std" => AggFn::Std,
                    "var" => AggFn::Var,
                    "first" => AggFn::First,
                    "last" => AggFn::Last,
                    _ => {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "Unknown aggregation function: '{}'. Use: count, sum, mean, median, min, max, std, var, first, last.",
                            func_str
                        ))]));
                    }
                };
                agg_specs.push(AggSpec::new(col, agg_fn));
            }
        }

        if agg_specs.is_empty() {
            return Ok(CallToolResult::error(vec![Content::text(
                "At least one aggregation spec is required. Format: [[\"column\", \"function\"], ...]".to_string()
            )]));
        }

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| format!("{}_grouped", request.dataset));

        // One column of every group per aggregation, which `aggs` may list
        // many of.
        if bound::active()
            && let Some((bytes, groups)) = bound::group_by(dataset.df(), &by_cols, &agg_specs)
        {
            bound::admit(
                "munge_group_by",
                &result_name,
                bytes,
                || format!("{} `aggs` over up to {groups} groups", agg_specs.len()),
                &[
                    "list fewer aggregations",
                    "group by fewer distinct values",
                    "filter the rows first",
                ],
            )
            .await?;
        }

        let result = match group_by(&dataset, &by_cols, &agg_specs) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Group by failed: {}",
                    e
                ))]));
            }
        };

        let n_rows = result.nrows();
        let n_cols = result.ncols();

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Grouped by {:?} with {} aggregations, saved as '{}' ({} groups, {} columns)",
                request.by,
                agg_specs.len(),
                result_name,
                n_rows,
                n_cols
            ),
            &replaced,
        ))]))
    }

    /// Compute value counts for a column.
    #[tool(
        description = "Count the rows per distinct value of a column, most frequent first (tied counts in the order the values first appear); missing values are one group (R: dplyr::count(sort = TRUE)). normalize = true gives proportions instead: count / number of rows, the missing group included (dplyr's n / sum(n)). Saves the table as a dataset (column 'count' or 'proportion') and shows its first 10 rows."
    )]
    pub async fn munge_value_counts(
        &self,
        Parameters(request): Parameters<ValueCountsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();
        let Some(dataset) = dataset else {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Dataset '{}' not found.",
                request.dataset
            ))]));
        };
        let normalize = request.normalize.unwrap_or(false);
        let measure = if normalize { "proportion" } else { "count" };

        let result = match value_counts_with(&dataset, &request.column, normalize) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Value counts failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| format!("{}_value_counts", request.column));
        let n_values = result.nrows();

        let mut output = format!(
            "Value counts for '{}' ({} rows; missing values form one group{})\n{}\n",
            request.column,
            dataset.nrows(),
            if normalize {
                "; proportion = count / rows"
            } else {
                ""
            },
            "=".repeat(40)
        );
        let show_n = 10.min(n_values);
        output.push_str(&format!(
            "Showing {show_n} of {n_values} distinct values:\n\n"
        ));

        let df = result.df();
        if let (Ok(values), Ok(tallies)) = (df.column(&request.column), df.column(measure)) {
            let quoted = matches!(
                values.dtype(),
                p2a_core::polars::prelude::DataType::String
                    | p2a_core::polars::prelude::DataType::Categorical(..)
                    | p2a_core::polars::prelude::DataType::Enum(..)
            );
            for i in 0..show_n {
                let (Ok(value), Ok(tally)) = (values.get(i), tallies.get(i)) else {
                    continue;
                };
                let label = cell_label(&value, quoted);
                output.push_str(&tally_line(&label, &tally, normalize));
            }
        }

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        output.push_str(&format!(
            "\nFull result saved as '{}' (columns: {}, {measure})",
            result_name, request.column
        ));

        Ok(CallToolResult::success(vec![Content::text(with_note(
            output, &replaced,
        ))]))
    }

    /// Pivot a dataset from long to wide format.
    #[tool(
        description = "Pivot a dataset from long to wide format. Index columns remain as rows, 'on' column values become new column names, and 'values' column fills those columns."
    )]
    pub async fn munge_pivot(
        &self,
        Parameters(request): Parameters<PivotDatasetRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let index: Vec<&str> = request.index.iter().map(|s| s.as_str()).collect();

        // The wide table's columns and cells were checked against the pivot budgets before this
        // handler ran (`Limits::check_pivot`, `PIVOT_RULES`), on every governed path and stdio,
        // so that a refusal is a 422 `limit_exceeded` like the other request limits.
        let result = match pivot(dataset, &index, &request.on, &request.values) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Pivot failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| format!("{}_pivoted", request.dataset));
        let n_rows = result.nrows();
        let n_cols = result.ncols();

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Pivoted to wide format, saved as '{}' ({} rows, {} columns)",
                result_name, n_rows, n_cols
            ),
            &replaced,
        ))]))
    }

    /// Melt a dataset from wide to long format.
    #[tool(
        description = "Melt a dataset from wide to long format. ID variables remain as-is, value variables are unpivoted into rows."
    )]
    pub async fn munge_melt(
        &self,
        Parameters(request): Parameters<MeltDatasetRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let id_vars: Vec<&str> = request.id_vars.iter().map(|s| s.as_str()).collect();
        let value_vars: Vec<&str> = request.value_vars.iter().map(|s| s.as_str()).collect();
        let variable_name = request.variable_name.as_deref().unwrap_or("variable");
        let value_name = request.value_name.as_deref().unwrap_or("value");
        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| format!("{}_melted", request.dataset));

        // Every row once per value variable, its id columns repeated.
        if bound::active()
            && let Some(bytes) = bound::melt(
                dataset.df(),
                &id_vars,
                &value_vars,
                variable_name,
                value_name,
            )
        {
            bound::admit(
                "munge_melt",
                &result_name,
                bytes,
                || {
                    format!(
                        "{} rows times {} `value_vars`, each with {} `id_vars`",
                        dataset.nrows(),
                        value_vars.len(),
                        id_vars.len()
                    )
                },
                &["list fewer value_vars or id_vars", "filter the rows first"],
            )
            .await?;
        }

        let result = match melt(&dataset, &id_vars, &value_vars, variable_name, value_name) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Melt failed: {}",
                    e
                ))]));
            }
        };

        let n_rows = result.nrows();
        let n_cols = result.ncols();

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Melted to long format, saved as '{}' ({} rows, {} columns)",
                result_name, n_rows, n_cols
            ),
            &replaced,
        ))]))
    }

    /// Drop rows with null values.
    #[tool(
        description = "Drop rows containing missing values. how: 'any' (default; drop a row with any missing value in the checked columns) or 'all' (only rows missing in every checked column); case-insensitive, anything else is an error."
    )]
    pub async fn munge_drop_na(
        &self,
        Parameters(request): Parameters<DropNaRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let columns: Option<Vec<&str>> = request
            .columns
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());
        let how = match parse_choice_value(&DROP_HOW, request.how.as_deref().unwrap_or("any")) {
            Ok(how) => how,
            Err(e) => return Ok(CallToolResult::error(vec![Content::text(e)])),
        };

        let orig_rows = dataset.nrows();
        let result = match drop_na(dataset, columns.as_deref(), how) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Drop NA failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());
        let n_rows = result.nrows();
        let dropped = orig_rows - n_rows;

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Dropped {} rows with null values, saved as '{}' ({} rows remaining)",
                dropped, result_name, n_rows
            ),
            &replaced,
        ))]))
    }

    /// Fill missing values using a strategy.
    #[tool(
        description = "Fill missing values (null, and NaN in float columns). strategy: 'mean' or 'median' of the observed values (numeric columns; integer columns become float), 'mode' (the most frequent observed value; ties go to the first value in sorted order, as R's names(which.max(table(x)))), 'forward'/'backward' (the last or next observed value, as tidyr::fill), 'zero' (0, FALSE or an empty string), or 'constant' with the fill value in 'value' (kept as given and read in the column's type). Keywords are case-insensitive. Without 'columns' every column is filled, and a column whose type cannot take the strategy or the constant is skipped and listed. A column without observed values is an error for mean, median and mode. With 'group_by', a forward or backward fill stays within each group, in row order (tidyr::fill on a grouped frame); the other strategies do not take 'group_by'."
    )]
    pub async fn munge_fill_na(
        &self,
        Parameters(request): Parameters<FillNaRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let columns: Option<Vec<&str>> = request
            .columns
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());

        let strategy = match parse_fill_strategy(Some(&request.strategy), request.value.as_deref())
        {
            Ok(strategy) => strategy,
            Err(e) => return Ok(CallToolResult::error(vec![Content::text(e)])),
        };

        let group_by: Vec<&str> = request
            .group_by
            .iter()
            .flatten()
            .map(String::as_str)
            .collect();
        let grouped = !group_by.is_empty();

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // A constant written into every null of a String column, or a mean
        // that widens a column to Float64, can make the result far larger.
        let bounded = if bound::active() {
            match bound::fill_na(dataset.df(), columns.as_deref(), &strategy, grouped) {
                Ok(bounded) => bounded,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "Fill NA failed: {e}"
                    ))]));
                }
            }
        } else {
            None
        };
        if let Some(bytes) = bounded {
            bound::admit(
                "munge_fill_na",
                &result_name,
                bytes,
                || {
                    let df = dataset.df();
                    let nulls: usize = match columns.as_deref() {
                        Some(names) => names
                            .iter()
                            .filter_map(|n| df.column(n).ok())
                            .map(|c| c.null_count())
                            .sum(),
                        None => df.get_columns().iter().map(|c| c.null_count()).sum(),
                    };
                    match &strategy {
                        FillStrategy::Constant(value) => format!(
                            "filling {nulls} nulls with the {}-byte constant `value`",
                            value.len()
                        ),
                        FillStrategy::Mean | FillStrategy::Median => format!(
                            "filling {nulls} nulls with the `strategy` {}, which makes each \
                             numeric column Float64",
                            strategy.kind()
                        ),
                        _ => format!(
                            "filling {nulls} nulls with the `strategy` {}",
                            strategy.kind()
                        ),
                    }
                },
                if matches!(strategy, FillStrategy::Constant(_)) {
                    &[
                        "fill fewer columns",
                        "use a shorter constant",
                        "filter the rows first",
                    ]
                } else {
                    &["fill fewer columns", "filter the rows first"]
                },
            )
            .await?;
        }

        // With no columns named, a column the strategy or the constant does not fit is left as it
        // is; the summary names it, so the caller learns which columns were not filled.
        let filled = if grouped {
            fill_na_by(&dataset, columns.as_deref(), &strategy, &group_by)
        } else {
            fill_na_with(&dataset, columns.as_deref(), &strategy)
        };
        let outcome = match filled {
            Ok(outcome) => outcome,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Fill NA failed: {}",
                    e
                ))]));
            }
        };
        let summary = outcome.summary();

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), outcome.dataset);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!("{summary}\nSaved as '{result_name}'."),
            &replaced,
        ))]))
    }

    /// Remove duplicate rows.
    #[tool(
        description = "Remove duplicate rows from a dataset; the rows kept keep their order (as dplyr::distinct). Specify which duplicate to keep: 'first', 'last', or 'none'."
    )]
    pub async fn munge_deduplicate(
        &self,
        Parameters(request): Parameters<DeduplicateRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let columns: Option<Vec<&str>> = request
            .columns
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());
        let keep = request.keep.as_deref().unwrap_or("first");

        let orig_rows = dataset.nrows();
        let result = match deduplicate(dataset, columns.as_deref(), keep) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Deduplicate failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());
        let n_rows = result.nrows();
        let removed = orig_rows - n_rows;

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Removed {} duplicate rows, saved as '{}' ({} rows remaining)",
                removed, result_name, n_rows
            ),
            &replaced,
        ))]))
    }

    /// Trim whitespace from string columns.
    #[tool(
        description = "Trim leading and trailing whitespace from string columns. If no columns specified, trims all string columns."
    )]
    pub async fn str_trim(
        &self,
        Parameters(request): Parameters<TrimRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let columns: Option<Vec<&str>> = request
            .columns
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());

        let result = match trim(dataset, columns.as_deref()) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Trim failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        let cols_desc = request
            .columns
            .as_ref()
            .map(|c| c.join(", "))
            .unwrap_or_else(|| "all string columns".to_string());

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Trimmed whitespace from {}, saved as '{}'",
                cols_desc, result_name
            ),
            &replaced,
        ))]))
    }

    /// Convert string column to lowercase.
    #[tool(description = "Convert all characters in a string column to lowercase.")]
    pub async fn str_to_lowercase(
        &self,
        Parameters(request): Parameters<ToLowercaseRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());
        // A case mapping can take up to three times a character's bytes.
        if bound::active() {
            let bounded = match bound::case_mapped(dataset.df(), &request.column, false) {
                Ok(bounded) => bounded,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "To lowercase failed: {e}"
                    ))]));
                }
            };
            if let Some(bytes) = bounded {
                bound::admit(
                    "str_to_lowercase",
                    &result_name,
                    bytes,
                    || "converting `column` to lowercase".to_string(),
                    &["filter the rows first"],
                )
                .await?;
            }
        }

        let result = match to_lowercase(&dataset, &request.column) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "To lowercase failed: {}",
                    e
                ))]));
            }
        };

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Converted '{}' to lowercase, saved as '{}'",
                request.column, result_name
            ),
            &replaced,
        ))]))
    }

    /// Convert string column to uppercase.
    #[tool(description = "Convert all characters in a string column to uppercase.")]
    pub async fn str_to_uppercase(
        &self,
        Parameters(request): Parameters<ToUppercaseRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());
        // A case mapping can take up to three times a character's bytes.
        if bound::active() {
            let bounded = match bound::case_mapped(dataset.df(), &request.column, true) {
                Ok(bounded) => bounded,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "To uppercase failed: {e}"
                    ))]));
                }
            };
            if let Some(bytes) = bounded {
                bound::admit(
                    "str_to_uppercase",
                    &result_name,
                    bytes,
                    || "converting `column` to uppercase".to_string(),
                    &["filter the rows first"],
                )
                .await?;
            }
        }

        let result = match to_uppercase(&dataset, &request.column) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "To uppercase failed: {}",
                    e
                ))]));
            }
        };

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Converted '{}' to uppercase, saved as '{}'",
                request.column, result_name
            ),
            &replaced,
        ))]))
    }

    /// Replace exact values in a column.
    #[tool(
        description = "Replace exact values in a column with a new value. Use to clean sentinel values like -99, 'N/A', or 'missing' by replacing them (new_value null, or omitted, writes missing values, as R's dplyr::na_if). For pattern-based replacement, use str_regex_replace. Call this directly — do NOT call head_dataset or describe_dataset first."
    )]
    pub async fn str_replace_value(
        &self,
        Parameters(request): Parameters<ReplaceValueRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // A missing new value adds no text to a String column.
        let new_value = request.new_value.as_deref();
        // Each matching value of a String column becomes `new_value`.
        if bound::active() {
            let bounded = match bound::replace_value(
                dataset.df(),
                &request.column,
                &request.old_value,
                new_value.unwrap_or(""),
            ) {
                Ok(bounded) => bounded,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "Replace failed: {e}"
                    ))]));
                }
            };
            if let Some((bytes, matches)) = bounded {
                bound::admit(
                    "str_replace_value",
                    &result_name,
                    bytes,
                    || {
                        format!(
                            "replacing {matches} values of `column` with the {}-byte `new_value`",
                            new_value.map_or(0, str::len)
                        )
                    },
                    &["use a shorter new_value", "filter the rows first"],
                )
                .await?;
            }
        }

        let outcome = match replace_with(
            &dataset,
            &request.column,
            &request.old_value,
            new_value,
            &ReplaceOptions::default(),
        ) {
            Ok(outcome) => outcome,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Replace failed: {}",
                    e
                ))]));
            }
        };
        let summary = outcome.summary();

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), outcome.dataset);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!("{summary}\nSaved as '{result_name}'."),
            &replaced,
        ))]))
    }

    /// Replace substrings matching a regex pattern.
    #[tool(
        description = "Replace substrings matching a regex pattern with a replacement string. Supports capture groups ($1, $2, etc.) in the replacement."
    )]
    pub async fn str_regex_replace(
        &self,
        Parameters(request): Parameters<RegexReplaceRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // Each match becomes the replacement, its group references
        // expanded: the text the replaced column will hold is counted first.
        if bound::active() {
            let text = match regex_replace_bytes(
                &dataset,
                &request.column,
                &request.pattern,
                &request.replacement,
            ) {
                Ok(text) => text,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "Regex replace failed: {}",
                        e
                    ))]));
                }
            };
            let bytes = bound::regex_replace(dataset.df(), &request.column, text);
            bound::admit(
                "str_regex_replace",
                &result_name,
                bytes,
                || {
                    format!(
                        "replacing the matches of `pattern` with the {}-byte `replacement`",
                        request.replacement.len()
                    )
                },
                &[
                    "use a shorter replacement or fewer group references",
                    "use a pattern that matches less",
                ],
            )
            .await?;
        }

        let result = match regex_replace(
            &dataset,
            &request.column,
            &request.pattern,
            &request.replacement,
        ) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Regex replace failed: {}",
                    e
                ))]));
            }
        };

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Replaced pattern '{}' in '{}', saved as '{}'",
                request.pattern, request.column, result_name
            ),
            &replaced,
        ))]))
    }

    /// Extract substrings matching a regex pattern into a new column.
    #[tool(
        description = "Extract substrings matching a regex pattern into a new column. Use capture groups () to specify what to extract, or extract the whole match."
    )]
    pub async fn str_regex_extract(
        &self,
        Parameters(request): Parameters<RegexExtractRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let group = request.group.unwrap_or(1);

        let result = match regex_extract(
            dataset,
            &request.column,
            &request.pattern,
            &request.new_column,
            group,
        ) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Regex extract failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Extracted pattern '{}' from '{}' into '{}', saved as '{}'",
                request.pattern, request.column, request.new_column, result_name
            ),
            &replaced,
        ))]))
    }

    /// Count regex pattern matches in each row.
    #[tool(
        description = "Count the number of times a regex pattern matches in each row, creating a new integer column with the counts."
    )]
    pub async fn str_regex_count(
        &self,
        Parameters(request): Parameters<RegexCountRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let result = match regex_count(
            dataset,
            &request.column,
            &request.pattern,
            &request.new_column,
        ) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Regex count failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Counted pattern '{}' matches from '{}' into '{}', saved as '{}'",
                request.pattern, request.column, request.new_column, result_name
            ),
            &replaced,
        ))]))
    }

    /// Split a string column into multiple columns.
    #[tool(
        description = "Split a string column by a pattern (supports regex) into multiple columns named prefix_0, prefix_1, etc."
    )]
    pub async fn str_split(
        &self,
        Parameters(request): Parameters<StrSplitRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before splitting.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // With a str_split_parts budget or dataset quotas, count the output
        // columns first.
        let limits = limits::current();
        if limits.str_split_parts.is_some() || bound::active() {
            let parts = match str_split_part_count(
                &dataset,
                &request.column,
                &request.pattern,
                request.max_splits,
            ) {
                Ok(parts) => parts,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "String split failed: {}",
                        e
                    ))]));
                }
            };
            if let Err(v) = limits.check_budget(
                "str_split",
                "str_split_parts",
                parts as u64,
                limits.str_split_parts.map(|v| v as u64),
            ) {
                return Ok(refused(v));
            }
            if bound::active()
                && let Some(bytes) =
                    bound::split(dataset.df(), &request.column, &request.prefix, parts)
            {
                bound::admit(
                    "str_split",
                    &result_name,
                    bytes,
                    || format!("splitting `column` by `pattern` into {parts} columns"),
                    &[
                        "set max_splits",
                        "split a smaller dataset",
                        "filter the rows first",
                    ],
                )
                .await?;
            }
        }

        let result = match str_split(
            &dataset,
            &request.column,
            &request.pattern,
            request.max_splits,
            &request.prefix,
        ) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "String split failed: {}",
                    e
                ))]));
            }
        };

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Split '{}' by '{}' into columns with prefix '{}', saved as '{}'",
                request.column, request.pattern, request.prefix, result_name
            ),
            &replaced,
        ))]))
    }

    /// Concatenate multiple string columns.
    #[tool(
        description = "Concatenate multiple string columns into a new column, optionally with a separator between values."
    )]
    pub async fn str_concat(
        &self,
        Parameters(request): Parameters<StrConcatRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let columns: Vec<&str> = request.columns.iter().map(|s| s.as_str()).collect();
        let separator = request.separator.as_deref();
        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // Every row gets a separator between two listed values: the result
        // can be far larger than the dataset.
        if bound::active()
            && let Some(bytes) = bound::str_concat(
                dataset.df(),
                &columns,
                &request.new_column,
                separator.unwrap_or(""),
            )
        {
            bound::admit(
                "str_concat",
                &result_name,
                bytes,
                || {
                    format!(
                        "concatenating {} `columns` with a {}-byte `separator` on {} rows",
                        columns.len(),
                        separator.map_or(0, str::len),
                        dataset.nrows()
                    )
                },
                &[
                    "concatenate fewer or shorter columns",
                    "use a shorter separator",
                    "filter the rows first",
                ],
            )
            .await?;
        }

        let result = match str_concat(&dataset, &columns, &request.new_column, separator) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "String concat failed: {}",
                    e
                ))]));
            }
        };

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Concatenated {} columns into '{}', saved as '{}'",
                request.columns.len(),
                request.new_column,
                result_name
            ),
            &replaced,
        ))]))
    }

    /// Get string lengths.
    #[tool(
        description = "Create a new column containing the length (number of characters) of each string in the source column."
    )]
    pub async fn str_length(
        &self,
        Parameters(request): Parameters<StrLengthRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let result = match str_length(dataset, &request.column, &request.new_column) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "String length failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Created length column '{}' from '{}', saved as '{}'",
                request.new_column, request.column, result_name
            ),
            &replaced,
        ))]))
    }

    /// Extract a substring from a string column.
    #[tool(
        description = "Extract a substring from each string in a column. Supports negative indices to count from end."
    )]
    pub async fn str_substring(
        &self,
        Parameters(request): Parameters<StrSubstringRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let result = match str_substring(dataset, &request.column, request.start, request.length) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "String substring failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        let length_desc = request
            .length
            .map(|l| format!(", length {}", l))
            .unwrap_or_else(|| " to end".to_string());

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Extracted substring from '{}' (start: {}{}), saved as '{}'",
                request.column, request.start, length_desc, result_name
            ),
            &replaced,
        ))]))
    }

    /// Create lag or lead columns for time series data.
    #[tool(
        description = "Create a lag or lead column for time series or panel data: a lag takes the value k periods back, a lead the value k periods ahead. Without 'direction' the sign of periods decides (positive: lag, negative: lead). With direction 'lead', the absolute value of periods is used; direction 'lag' with a negative periods is an error. The shift is by row position within the 'group_by' groups, in row order (dplyr::lag), unless 'time' names an integer time column: then the lag of period t is the value of period t - k of the same group, missing when that period is not in the data (plm::lag), and rows keep their order."
    )]
    pub async fn munge_lag_lead(
        &self,
        Parameters(request): Parameters<LagLeadRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = match datasets.get(&request.dataset) {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let direction = match (request.direction.as_deref(), request.periods < 0) {
            (None, false) => "lag",
            (None, true) => "lead",
            (Some("lag"), true) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "periods is negative ({}) but direction is 'lag'; give a positive periods for \
                     a lag, or direction 'lead'",
                    request.periods
                ))]));
            }
            (Some(d @ ("lag" | "lead")), _) => d,
            (Some(other), _) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Unknown direction: '{}'. Use 'lag' or 'lead'.",
                    other
                ))]));
            }
        };
        let Ok(periods) = usize::try_from(request.periods.unsigned_abs()) else {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "periods {} is out of range",
                request.periods
            ))]));
        };
        let group_by_cols: Option<Vec<&str>> = request
            .group_by
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());
        let opts = ShiftOptions {
            group_by: group_by_cols.as_deref(),
            time: request.time.as_deref(),
        };

        let result = if direction == "lag" {
            lag_with(dataset, &request.column, periods, &opts)
        } else {
            lead_with(dataset, &request.column, periods, &opts)
        };

        let result = match result {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Lag/lead failed: {}",
                    e
                ))]));
            }
        };

        let result_name = request
            .result_name
            .unwrap_or_else(|| request.dataset.clone());
        let new_col = format!("{}_{}{}", request.column, direction, periods);

        drop(datasets);
        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!("Created '{}' column, saved as '{}'", new_col, result_name),
            &replaced,
        ))]))
    }

    /// Standardize or normalize columns.
    #[tool(
        description = "Standardize (z-score) or normalize (0-1 range) numeric columns. Standardize subtracts mean and divides by std. Normalize scales to [0, 1]."
    )]
    pub async fn munge_standardize(
        &self,
        Parameters(request): Parameters<StandardizeRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let cols: Vec<&str> = request.columns.iter().map(|s| s.as_str()).collect();
        let method = request.method.as_deref().unwrap_or("standardize");
        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // One new Float64 column per listed column, whatever its width.
        let suffix = match method {
            "standardize" => Some("standardized"),
            "normalize" => Some("normalized"),
            _ => None,
        };
        if bound::active()
            && let Some(suffix) = suffix
            && let Some(bytes) = bound::standardize(dataset.df(), &cols, suffix)
        {
            bound::admit(
                "munge_standardize",
                &result_name,
                bytes,
                || {
                    format!(
                        "{} new columns of `columns` on {} rows",
                        cols.len(),
                        dataset.nrows()
                    )
                },
                &["list fewer columns", "filter the rows first"],
            )
            .await?;
        }

        let result = match method {
            "standardize" => standardize(&dataset, &cols),
            "normalize" => normalize(&dataset, &cols),
            _ => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Unknown method: '{}'. Use 'standardize' or 'normalize'.",
                    method
                ))]));
            }
        };

        let result = match result {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "{} failed: {}",
                    method, e
                ))]));
            }
        };

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Applied {} to {} columns, saved as '{}'",
                method,
                request.columns.len(),
                result_name
            ),
            &replaced,
        ))]))
    }

    /// Bin a numeric column into intervals, as R's cut().
    #[tool(
        description = "Bin a numeric column into intervals as R's cut(): missing values and values outside the edges get NA (null), intervals are (a, b] unless right = false, include_lowest closes the outer edge. Strategies: 'uniform' (equal width; the range is widened by 0.1% as cut(x, n)), 'quantile' (type-7 quantile edges, open outer bins), 'custom' (strictly increasing break points). The reply lists the edges, the rows per bin and the NA rows."
    )]
    pub async fn munge_bin(
        &self,
        Parameters(request): Parameters<BinColumnRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy (polars columns are reference-counted): the read lock
        // is released at the end of this statement, not held while binning.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let strategy = match request.strategy.to_lowercase().as_str() {
            name @ ("uniform" | "equal_width" | "quantile") => {
                let n_bins = match bin_count(&request.bins, &request.strategy) {
                    Ok(n) => n,
                    Err(message) => return Ok(CallToolResult::error(vec![Content::text(message)])),
                };
                let limits = limits::current();
                if let Err(v) = limits.check_budget(
                    "munge_bin",
                    Family::Bins.key(),
                    n_bins as u64,
                    limits.cap(Family::Bins),
                ) {
                    return Ok(refused(v));
                }
                if name == "quantile" {
                    BinStrategy::Quantile(n_bins)
                } else {
                    BinStrategy::EqualWidth(n_bins)
                }
            }
            "custom" => BinStrategy::Custom(request.bins.clone()),
            _ => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Unknown strategy: '{}'. Use 'uniform', 'quantile', or 'custom'.",
                    request.strategy
                ))]));
            }
        };

        let labels = request
            .labels
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect::<Vec<_>>());

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // Every row gets its bin's label, a `labels` string or `bin_<i>`.
        if bound::active() {
            let n_bins = match &strategy {
                BinStrategy::EqualWidth(n) | BinStrategy::Quantile(n) => *n,
                BinStrategy::Custom(edges) => edges.len().saturating_sub(1),
            };
            let longest = match &labels {
                Some(labels) => labels.iter().map(|l| l.len()).max().unwrap_or(0),
                None => format!("bin_{}", n_bins.saturating_sub(1)).len(),
            };
            // No bins (one custom edge): the core reports it, not the quota.
            if n_bins > 0
                && let Some(bytes) = bound::bin(dataset.df(), &request.column, longest)
            {
                let rows = dataset.nrows();
                let (cause, advice): (String, &[&str]) = if labels.is_some() {
                    (
                        format!(
                            "a label of up to {longest} bytes (`labels`) on each of {rows} rows"
                        ),
                        &["use shorter labels", "filter the rows first"],
                    )
                } else if n_bins > 1 {
                    (
                        format!(
                            "the bin labels bin_0..bin_{} (`bins`) on each of {rows} rows",
                            n_bins - 1
                        ),
                        &["filter the rows first"],
                    )
                } else {
                    (
                        format!("the bin label bin_0 (`bins`) on each of {rows} rows"),
                        &["filter the rows first"],
                    )
                };
                bound::admit("munge_bin", &result_name, bytes, || cause, advice).await?;
            }
        }

        let options = BinOptions {
            right: request.right.unwrap_or(true),
            include_lowest: request.include_lowest.unwrap_or(false),
        };
        let outcome = match bin_with(
            &dataset,
            &request.column,
            strategy,
            labels.as_deref(),
            &options,
        ) {
            Ok(outcome) => outcome,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Bin failed: {}",
                    e
                ))]));
            }
        };
        let text = format!(
            "Binned '{}' with the {} strategy into {} bins, saved as '{}' (new column '{}').\n{}",
            request.column,
            request.strategy,
            outcome.counts.len(),
            result_name,
            outcome.column,
            outcome.summary()
        );

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), outcome.dataset);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            text, &replaced,
        ))]))
    }

    /// One-hot encode a categorical column.
    #[tool(
        description = "One-hot encode a categorical column, creating a 0/1 indicator column {column}_{level} for each level, in R's factor order (numbers ascending, text by bytes, FALSE before TRUE, dates in order), as model.matrix. A missing value gets no indicator of its own: its row is missing in every indicator. Use drop_first=true to drop the first level (a treatment contrast) and avoid multicollinearity in regression."
    )]
    pub async fn munge_one_hot_encode(
        &self,
        Parameters(request): Parameters<OneHotEncodeRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before encoding.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        // With an onehot_levels budget, count the distinct values before any
        // label is built (a null is no level; a NaN may count as one, which
        // only over-counts).
        let limits = limits::current();
        if limits.onehot_levels.is_some()
            && let Ok(column) = dataset.df().column(&request.column)
        {
            let levels = match column.n_unique() {
                Ok(levels) => levels.saturating_sub(usize::from(column.null_count() > 0)),
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "One-hot encode failed: {}",
                        e
                    ))]));
                }
            };
            if let Err(v) = limits.check_budget(
                "munge_one_hot_encode",
                "onehot_levels",
                levels as u64,
                limits.onehot_levels.map(|v| v as u64),
            ) {
                return Ok(refused(v));
            }
        }

        let drop_first = request.drop_first.unwrap_or(false);
        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // One Int32 column of every row per distinct value.
        if bound::active() {
            let bounded = match bound::one_hot(dataset.df(), &request.column) {
                Ok(bounded) => bounded,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "One-hot encode failed: {}",
                        e
                    ))]));
                }
            };
            if let Some((bytes, levels)) = bounded {
                bound::admit(
                    "munge_one_hot_encode",
                    &result_name,
                    bytes,
                    || {
                        format!(
                            "up to {levels} dummy columns of `column` on {} rows",
                            dataset.nrows()
                        )
                    },
                    &[
                        "encode a column with fewer distinct values",
                        "filter the rows first",
                    ],
                )
                .await?;
            }
        }

        let outcome = match one_hot_encode_with(&dataset, &request.column, drop_first) {
            Ok(outcome) => outcome,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "One-hot encode failed: {}",
                    e
                ))]));
            }
        };

        let n_cols = outcome.dataset.ncols();
        let text = one_hot_reply(&request.column, &outcome, &result_name, n_cols);

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), outcome.dataset);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            text, &replaced,
        ))]))
    }

    /// Compute differences or percent changes.
    #[tool(
        description = "Compute differences (x - lag(x, k)) or percent changes ((x - lag(x, k)) / lag(x, k), as a fraction) of a column; integer columns give float percent changes. periods is at least 1. The lag is by row position within the 'group_by' groups, in row order, unless 'time' names an integer time column: then it is period t - k of the same group, missing when that period is not in the data (plm), and rows keep their order."
    )]
    pub async fn munge_diff(
        &self,
        Parameters(request): Parameters<DiffRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let periods = match request.periods.unwrap_or(1) {
            p if p >= 1 => p as usize,
            p => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "periods must be at least 1, got {p}"
                ))]));
            }
        };
        let diff_type = request.diff_type.as_deref().unwrap_or("diff");
        if !matches!(diff_type, "diff" | "pct_change") {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Unknown diff type: '{}'. Use 'diff' or 'pct_change'.",
                diff_type
            ))]));
        }
        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());
        let new_col = format!("{}_{}{}", request.column, diff_type, periods);

        // The new column can be wider than the one it is computed from.
        if bound::active()
            && let Some(bytes) = bound::diff(dataset.df(), &request.column, &new_col)
        {
            bound::admit(
                "munge_diff",
                &result_name,
                bytes,
                || format!("the new column of `column` on {} rows", dataset.nrows()),
                &["filter the rows first"],
            )
            .await?;
        }

        let group_by_cols: Option<Vec<&str>> = request
            .group_by
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());
        let opts = ShiftOptions {
            group_by: group_by_cols.as_deref(),
            time: request.time.as_deref(),
        };
        let result = if diff_type == "diff" {
            diff_with(&dataset, &request.column, periods, &opts)
        } else {
            pct_change_with(&dataset, &request.column, periods, &opts)
        };

        let result = match result {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Diff/pct_change failed: {}",
                    e
                ))]));
            }
        };

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!("Created '{}' column, saved as '{}'", new_col, result_name),
            &replaced,
        ))]))
    }

    /// Sample rows from a dataset.
    #[tool(
        description = "Randomly sample rows from a dataset. Useful for creating training/test splits or working with large datasets."
    )]
    pub async fn munge_sample(
        &self,
        Parameters(request): Parameters<SampleDatasetRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let replace = request.replace.unwrap_or(false);
        // Without a seed, a fresh one: the rows drawn for the bound are the sample's.
        let seed = request.seed.unwrap_or_else(fresh_seed);
        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| format!("{}_sample", request.dataset));

        // With replacement, `n` can be far above the dataset's rows (without,
        // polars refuses that), and the sample draws a row index for each
        // sampled row before it gathers them.
        let mut drawn = None;
        if bound::active() {
            let cause = || format!("{} sampled rows (`n`)", request.n);
            let advice: &[&str] = &[
                "sample fewer rows",
                "select fewer columns first (munge_select)",
            ];
            let df = dataset.df();
            if replace && bound::has_text(df) {
                // What a String column takes depends on the rows drawn: draw
                // them once the rest of the result fits (its views alone take
                // more than the row indices), then count their text.
                // A dataset without rows gives no rows, whatever `n`.
                let rows = if dataset.nrows() == 0 {
                    0
                } else {
                    request.n as u64
                };
                let without_text = bound::sample_without_text(df, rows);
                bound::refuse_unless_part_fits(
                    "munge_sample",
                    &result_name,
                    without_text,
                    "its text",
                    cause,
                    advice,
                )
                .await?;
                let picked = match sample_rows(dataset.nrows(), request.n, true, seed) {
                    Ok(picked) => picked,
                    Err(e) => {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "Sample failed: {e}"
                        ))]));
                    }
                };
                let bytes = match bound::sample_drawn(df, &picked) {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "Sample failed: {e}"
                        ))]));
                    }
                };
                bound::admit("munge_sample", &result_name, bytes, cause, advice).await?;
                drawn = Some(picked);
            } else {
                let (rows, indices) = if replace {
                    let rows = if dataset.nrows() == 0 {
                        0
                    } else {
                        request.n as u64
                    };
                    (rows, rows.saturating_mul(bound::ROW_INDEX_BYTES))
                } else {
                    (request.n.min(dataset.nrows()) as u64, 0)
                };
                // A column narrower than a row index (a Boolean, an Int8)
                // takes less than the indices drawn for it.
                let bytes = bound::sample(df, rows, replace).max(indices);
                bound::admit("munge_sample", &result_name, bytes, cause, advice).await?;
            }
        }

        let result = match drawn {
            Some(picked) => take_rows(&dataset, &picked),
            // Nothing to draw from: the empty dataset, with or without replacement.
            None if replace && dataset.nrows() == 0 => Ok(dataset.clone()),
            None => sample(&dataset, Some(request.n), None, replace, Some(seed)),
        };
        let result = match result {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Sample failed: {}",
                    e
                ))]));
            }
        };

        let n_rows = result.nrows();

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        Ok(CallToolResult::success(vec![Content::text(with_note(
            format!(
                "Sampled {} rows (replace={}), saved as '{}'",
                n_rows, replace, result_name
            ),
            &replaced,
        ))]))
    }

    /// Create a new column by computation.
    #[tool(
        description = "Create a new column by applying arithmetic operations or functions. Supports: arithmetic (+, -, *, /), functions (log, exp, sqrt, abs, square), or constant values. Operands must be numeric or boolean columns; convert text columns with munge_cast first."
    )]
    pub async fn munge_mutate(
        &self,
        Parameters(request): Parameters<MutateColumnRequest>,
    ) -> Result<CallToolResult, McpError> {
        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        let expr = match request.expr_type.as_str() {
            "arithmetic" => {
                let op = match request.operator.as_deref() {
                    Some("+") => ArithOp::Add,
                    Some("-") => ArithOp::Sub,
                    Some("*") => ArithOp::Mul,
                    Some("/") => ArithOp::Div,
                    Some(other) => {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "Unknown operator: '{}'. Use '+', '-', '*', or '/'.",
                            other
                        ))]));
                    }
                    None => {
                        return Ok(CallToolResult::error(vec![Content::text(
                            "Arithmetic expressions require an 'operator' field.".to_string(),
                        )]));
                    }
                };

                let right = request.right.as_deref().ok_or_else(|| {
                    McpError::invalid_request(
                        "Arithmetic expressions require a 'right' field",
                        None,
                    )
                })?;

                MutateExpr::Arithmetic(request.left.clone(), op, right.to_string())
            }
            "function" => {
                let func = request.operator.as_deref().unwrap_or("log");
                MutateExpr::Function(func.to_string(), request.left.clone())
            }
            "constant" => MutateExpr::Constant(request.left.clone()),
            other => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Unknown expression type: '{}'. Use 'arithmetic', 'function', or 'constant'.",
                    other
                ))]));
            }
        };

        // Arithmetic combines two columns; a number in an operand is the usual
        // misreading, and "column '2' not found" alone does not say how to recover.
        if let MutateExpr::Arithmetic(left, _, right) = &expr {
            let has = |c: &str| dataset.df().column(c).is_ok();
            if let Some(number) = [left, right]
                .into_iter()
                .find(|o| !has(o.as_str()) && o.trim().parse::<f64>().is_ok())
            {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Mutate failed: '{number}' is not a column of '{}'. Arithmetic operands \
                     are column names; for a column holding the number {number} use \
                     expr_type 'constant' with left = '{number}', then combine the two \
                     columns with an arithmetic expression.",
                    request.dataset
                ))]));
            }
        }

        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // A constant is written on every row, a computed column is Float64:
        // either can be far larger than the column it is computed from.
        if bound::active()
            && let Some(bytes) = bound::mutate(dataset.df(), &request.new_column, &expr)
        {
            let rows = dataset.nrows();
            let (cause, advice): (String, &[&str]) = match &expr {
                MutateExpr::Constant(value) if value.parse::<f64>().is_err() => (
                    format!(
                        "the new column (`expr_type` constant, a {}-byte `left`) on {rows} rows",
                        value.len()
                    ),
                    &["use a shorter constant", "filter the rows first"],
                ),
                _ => (
                    format!(
                        "the new Float64 column `new_column` (`expr_type` {}) on {rows} rows",
                        request.expr_type
                    ),
                    &["filter the rows first"],
                ),
            };
            bound::admit("munge_mutate", &result_name, bytes, || cause, advice).await?;
        }

        let result = match mutate(&dataset, &request.new_column, expr) {
            Ok(ds) => ds,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Mutate failed: {}",
                    e
                ))]));
            }
        };

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        let saved = if result_name == request.dataset {
            format!(
                "Created column '{}' in '{}' (the dataset was changed in place; pass result_name \
                 to keep the original)",
                request.new_column, result_name
            )
        } else {
            format!(
                "Created column '{}', saved as '{}'",
                request.new_column, result_name
            )
        };
        Ok(CallToolResult::success(vec![Content::text(with_note(
            saved, &replaced,
        ))]))
    }

    /// Cast column(s) to a different data type.
    #[tool(
        description = "Cast column(s) to int, float, string or bool. Text is parsed as R's as.numeric/as.integer/as.logical do (trimmed; '3.7' to int is 3); text that cannot be parsed becomes missing and the reply says how many values (strict = true refuses instead). Use after cleaning sentinel values."
    )]
    pub async fn munge_cast(
        &self,
        Parameters(request): Parameters<CastColumnRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::data::munging::{cast_columns_with, cast_with};

        // An owned copy: the read lock is released before the result is
        // bounded and built.
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();

        let dataset = match dataset {
            Some(ds) => ds,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Dataset '{}' not found.",
                    request.dataset
                ))]));
            }
        };

        // Build list of (column, dtype) pairs from either single or batch mode
        let cast_pairs: Vec<(String, String)> = if let Some(ref casts) = request.casts {
            // Batch mode
            let mut pairs = Vec::new();
            for pair in casts {
                if pair.len() != 2 {
                    return Ok(CallToolResult::error(vec![Content::text(
                        "Each entry in 'casts' must be a [column, dtype] pair.".to_string(),
                    )]));
                }
                pairs.push((pair[0].clone(), pair[1].clone()));
            }
            pairs
        } else if let (Some(col), Some(dt)) = (&request.column, &request.dtype) {
            // Single column mode
            vec![(col.clone(), dt.clone())]
        } else {
            return Ok(CallToolResult::error(vec![Content::text(
                "Provide either 'column' + 'dtype' for single-column casting, or 'casts' for batch casting.".to_string(),
            )]));
        };

        let cast_refs: Vec<(&str, &str)> = cast_pairs
            .iter()
            .map(|(c, d)| (c.as_str(), d.as_str()))
            .collect();
        let result_name = request
            .result_name
            .clone()
            .unwrap_or_else(|| request.dataset.clone());

        // A cast can widen every value: a boolean to a string, a category to
        // its label on every row.
        if bound::active() {
            let bounded = match bound::cast(dataset.df(), &cast_refs) {
                Ok(bounded) => bounded,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "Cast failed: {}",
                        e
                    ))]));
                }
            };
            if let Some(bytes) = bounded {
                let parameters = if request.casts.is_some() {
                    "`casts`"
                } else {
                    "`column` to `dtype`"
                };
                bound::admit(
                    "munge_cast",
                    &result_name,
                    bytes,
                    || format!("casting {parameters} on {} rows", dataset.nrows()),
                    &[
                        "cast fewer columns or to a narrower type",
                        "filter the rows first",
                    ],
                )
                .await?;
            }
        }

        let options = CastOptions {
            strict: request.strict.unwrap_or(false),
        };
        let cast_result = if cast_refs.len() == 1 {
            cast_with(&dataset, cast_refs[0].0, cast_refs[0].1, &options)
                .map(|(ds, report)| (ds, vec![report]))
        } else {
            cast_columns_with(&dataset, &cast_refs, &options)
        };
        let (result, reports) = match cast_result {
            Ok(done) => done,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Cast failed: {}",
                    e
                ))]));
            }
        };

        let cast_desc: Vec<String> = cast_pairs
            .iter()
            .map(|(c, d)| format!("{} -> {}", c, d))
            .collect();

        let mut datasets = self.datasets.write().await;
        let replaced = saved_note(&datasets, &result_name, Some(request.dataset.as_str()));
        datasets.insert(result_name.clone(), result);

        let mut text = format!(
            "Cast columns [{}], saved as '{}'",
            cast_desc.join(", "),
            result_name
        );
        for note in reports.iter().filter_map(|r| r.note()) {
            text.push_str(&format!("\nWarning: {note}"));
        }

        Ok(CallToolResult::success(vec![Content::text(with_note(
            text, &replaced,
        ))]))
    }
}

/// The reply of `munge_one_hot_encode`: the dummy columns (the first 20 when there are more), the
/// dropped level and, when the column has missing values, what their rows hold.
fn one_hot_reply(
    column: &str,
    outcome: &OneHotOutcome,
    result_name: &str,
    n_cols: usize,
) -> String {
    const SHOWN: usize = 20;
    let mut names: Vec<String> = outcome
        .columns
        .iter()
        .take(SHOWN)
        .map(|c| p2a_text::ellipsize(c, 60).into_owned())
        .collect();
    if outcome.columns.len() > SHOWN {
        names.push(format!("... ({} in all)", outcome.columns.len()));
    }
    let list = if names.is_empty() {
        "no columns".to_string()
    } else {
        names.join(", ")
    };
    let mut text = format!("One-hot encoded '{column}' into {list}");
    if let Some(level) = &outcome.dropped {
        text.push_str(&format!(
            " (dropped level: {})",
            p2a_text::ellipsize(level, 60)
        ));
    }
    text.push_str(&format!(
        ", saved as '{result_name}' ({n_cols} total columns)"
    ));
    if outcome.n_missing > 0 {
        text.push_str(&format!(
            "; rows with a missing {column} are missing in every dummy"
        ));
    }
    text
}

/// The bin count of the `uniform` and `quantile` strategies: `bins[0]`, which
/// must be a whole number of at least 1 (5 when `bins` is empty).
fn bin_count(bins: &[f64], strategy: &str) -> Result<usize, String> {
    let Some(&v) = bins.first() else {
        return Ok(5);
    };
    let invalid = || {
        format!(
            "`bins` must be a whole number of at least 1 for the '{strategy}' strategy (got {v})"
        )
    };
    if !(v.is_finite() && v >= 1.0 && v.fract() == 0.0) {
        return Err(invalid());
    }
    // `as u64` saturates above u64::MAX; the budget and the core refuse such counts.
    usize::try_from(v as u64).map_err(|_| invalid())
}

/// " (replaced the existing dataset 'name')" when `result_name` names a dataset other than the
/// `source` the tool read, so a call that overwrites says so; "" otherwise. Read under the write
/// lock, just before the insert.
fn saved_note(
    datasets: &HashMap<String, Dataset>,
    result_name: &str,
    source: Option<&str>,
) -> String {
    if source != Some(result_name) && datasets.contains_key(result_name) {
        format!(" (replaced the existing dataset '{result_name}')")
    } else {
        String::new()
    }
}

/// The tool's reply with the [`saved_note`] after its first line.
fn with_note(text: impl Into<String>, note: &str) -> String {
    let text = text.into();
    if note.is_empty() {
        return text;
    }
    match text.find('\n') {
        Some(i) => format!("{}{note}{}", &text[..i], &text[i..]),
        None => format!("{text}{note}"),
    }
}

/// Present-value summary statistics of one column.
struct ColumnSummary {
    n: usize,
    mean: f64,
    sd: f64,
    min: f64,
    max: f64,
}

/// The summary of the numeric column `column`, missing values (null or NaN) skipped; an error
/// text for a column that is absent, not numeric, holds an infinite value or has no present value.
fn column_summary(dataset: &Dataset, column: &str) -> Result<ColumnSummary, String> {
    let (values, _) = crate::tools::common::numeric_column(
        dataset,
        column,
        p2a_core::data::columns::NaPolicy::Omit,
    )?;
    let n = values.len();
    if n == 0 {
        return Err("no present values".to_string());
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1).max(1) as f64;
    Ok(ColumnSummary {
        n,
        mean,
        sd: variance.sqrt(),
        min: values.iter().copied().fold(f64::INFINITY, f64::min),
        max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    })
}

/// The names of the numeric columns of `df`.
fn numeric_column_names(df: &p2a_core::polars::prelude::DataFrame) -> Vec<String> {
    df.get_columns()
        .iter()
        .filter(|c| c.dtype().is_primitive_numeric())
        .map(|c| c.name().to_string())
        .collect()
}

/// The correlation matrix of `columns` of `dataset` (a missing column is an error).
fn correlation_of(
    dataset: &Dataset,
    columns: &[String],
) -> Result<p2a_core::stats::CorrelationMatrix, String> {
    let names: Vec<&str> = columns.iter().map(String::as_str).collect();
    let sub = p2a_core::data::munging::select(dataset, &names).map_err(|e| e.to_string())?;
    correlation_matrix(&sub).map_err(|e| e.to_string())
}

/// `second - first`, cell by cell over the columns both matrices hold, NaN printed as NA.
fn correlation_difference(
    first: &p2a_core::stats::CorrelationMatrix,
    second: &p2a_core::stats::CorrelationMatrix,
) -> String {
    let shared: Vec<(usize, usize, &str)> = first
        .columns
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let j = second.columns.iter().position(|d| d == c)?;
            Some((i, j, c.as_str()))
        })
        .collect();
    let mut out = format!("{:>12}", "");
    for (_, _, c) in &shared {
        out.push_str(&format!("{:>12}", p2a_text::ellipsize(c, 10)));
    }
    out.push('\n');
    for (i1, j1, c) in &shared {
        out.push_str(&format!("{:>12}", p2a_text::ellipsize(c, 10)));
        for (i2, j2, _) in &shared {
            let d = second.matrix[*j1][*j2] - first.matrix[*i1][*i2];
            if d.is_nan() {
                out.push_str(&format!("{:>12}", "NA"));
            } else {
                out.push_str(&format!("{:>12.4}", d));
            }
        }
        out.push('\n');
    }
    out
}

/// One printed row of a value-count table: the count, or the proportion with its percentage; a
/// tally that is not a number prints as its text.
fn tally_line(label: &str, tally: &p2a_core::polars::prelude::AnyValue, normalize: bool) -> String {
    match tally.extract::<f64>() {
        Some(p) if normalize => {
            format!("  {label}: {} ({:.1}%)\n", format_significant(p), 100.0 * p)
        }
        _ => format!("  {label}: {}\n", tally.str_value()),
    }
}

/// A join the core refused, as an in-band tool error that says "Join failed:"
/// once: the core's join refusals are [`MungeError::JoinError`]s, which already
/// read that way, so only another error variant would get the prefix here.
fn join_failed(e: &MungeError) -> CallToolResult {
    let text = match e {
        MungeError::JoinError(_) => e.to_string(),
        _ => format!("Join failed: {e}"),
    };
    CallToolResult::error(vec![Content::text(text)])
}

/// A request refused by a resource limit: logged, and returned as an in-band
/// tool error whose text names the parameter, the requested size and the limit.
fn refused(v: LimitViolation) -> CallToolResult {
    tracing::info!(
        tool = %v.tool,
        knob = v.override_key,
        requested = %v.requested,
        limit = %v.limit,
        "tool request refused by a resource limit"
    );
    CallToolResult::error(vec![Content::text(v.message)])
}

/// Upper bounds of munging results, admitted against the dataset quotas
/// before a tool builds them (see the module).
mod bound;

#[cfg(test)]
mod tests {
    use super::*;

    /// A number where arithmetic expects a column gets a hint to use a constant.
    #[test]
    fn mutate_hints_constant_for_a_numeric_operand() {
        use crate::tools::common::test_support::{server_with, text};
        let df = p2a_core::polars::prelude::df!("x" => [1.0, 2.0, 3.0]).unwrap();
        let (rt, server) = server_with(vec![("d", df)]);
        let args = serde_json::json!({"dataset": "d", "new_column": "z", "expr_type": "arithmetic",
            "left": "1.0", "operator": "*", "right": "x"});
        let r = rt
            .block_on(server.munge_mutate(Parameters(serde_json::from_value(args).unwrap())))
            .unwrap();
        assert_eq!(r.is_error, Some(true));
        let t = text(&r);
        assert!(
            t.contains("'1.0' is not a column") && t.contains("expr_type 'constant'"),
            "{t}"
        );
    }
    use crate::config::SessionConfig;
    use crate::session::{DATASET_QUOTA_EXCEEDED, DatasetAdmission, Session, SessionManager};
    use crate::tools::limits::{self, Limits};
    use p2a_core::data::munging::{
        JoinShape, JoinType, MungeResult, cast_columns, concat, fill_na, replace,
    };
    use p2a_core::data::munging::{bin, diff, one_hot_encode, pct_change};
    use p2a_core::polars::prelude::*;
    use rmcp::model::RawContent;
    use std::sync::Arc;

    fn server_with(datasets: Vec<(&str, DataFrame)>) -> AnalyticsServer {
        let server = AnalyticsServer::new();
        for (name, df) in datasets {
            server
                .datasets
                .blocking_write()
                .insert(name.to_string(), Dataset::new(df));
        }
        server
    }

    fn run(
        limits: Limits,
        fut: impl std::future::Future<Output = Result<CallToolResult, McpError>>,
    ) -> CallToolResult {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        limits::with_limits(limits, || rt.block_on(fut)).expect("refusals are in-band tool errors")
    }

    fn text(r: &CallToolResult) -> String {
        match &r.content[0].raw {
            RawContent::Text(t) => t.text.clone(),
            _ => String::new(),
        }
    }

    /// A mean per group, the call a chat makes for "which firms invested the most on average".
    /// Polars computes it on its streaming engine (one or two plain key columns; only sum, mean,
    /// min, max, first or last; 15 rows or more in a debug build of polars, 1,000 in a release
    /// build), which blocks on a runtime of its own: tokio refuses that on the thread that runs
    /// the tool inside the server's runtime.
    #[test]
    fn munge_group_by_computes_plain_aggregates_inside_the_servers_runtime() {
        // halves, so that every partial sum is exact in whatever order the engine adds them
        let n = 1_200usize;
        let server = server_with(vec![(
            "panel",
            df!(
                "firm" => (0..n).map(|i| ((i + 2) % 3) as i64).collect::<Vec<_>>(),
                "inv" => (0..n).map(|i| i as f64 * 0.5).collect::<Vec<_>>(),
            )
            .unwrap(),
        )]);
        let r = run(
            Limits::off(),
            server.munge_group_by(Parameters(GroupByRequest {
                dataset: "panel".into(),
                by: vec!["firm".into()],
                aggs: vec![
                    vec!["inv".into(), "mean".into()],
                    vec!["inv".into(), "sum".into()],
                ],
                result_name: None,
            })),
        );
        assert_ne!(r.is_error, Some(true), "{}", text(&r));
        let datasets = server.datasets.blocking_read();
        let grouped = datasets["panel_grouped"].df();
        // firm f holds the rows i with (i + 2) % 3 == f: 400 rows each
        let expected = df!(
            "firm" => [0i64, 1, 2],
            "inv_mean" => [299.75, 300.25, 299.25],
            "inv_sum" => [119_900.0, 120_100.0, 119_700.0],
        )
        .unwrap();
        assert!(grouped.equals(&expected), "{grouped}");
    }

    #[test]
    fn munge_filter_in_and_not_in_take_a_list_of_values() {
        let df = df!("c" => ["ok", "slow", "good service, thanks", "fine", "ok"]).unwrap();
        let server = server_with(vec![("d", df)]);
        let filtered = |args: serde_json::Value| {
            let r = run(
                Limits::off(),
                server.munge_filter(Parameters(serde_json::from_value(args).unwrap())),
            );
            (r.is_error, text(&r))
        };
        let (err, t) = filtered(
            serde_json::json!({"dataset": "d", "column": "c", "op": "not_in",
            "values": ["ok", "slow", "fine"], "result_name": "rest"}),
        );
        assert_eq!(err, Some(false), "{t}");
        assert!(t.contains("'rest' (1 rows"), "{t}");
        let (err, t) = filtered(
            serde_json::json!({"dataset": "d", "column": "c", "op": "IN",
            "values": ["ok", "fine"], "result_name": "std"}),
        );
        assert_eq!(err, Some(false), "{t}");
        assert!(t.contains("'std' (3 rows"), "{t}");
        // A list operator needs `values`; the others need `value`.
        let (err, t) =
            filtered(serde_json::json!({"dataset": "d", "column": "c", "op": "in", "value": "ok"}));
        assert_eq!(err, Some(true));
        assert!(t.contains("`values`"), "{t}");
        let (err, t) = filtered(
            serde_json::json!({"dataset": "d", "column": "c", "op": "eq", "values": ["ok"]}),
        );
        assert_eq!(err, Some(true));
        assert!(t.contains("`value`"), "{t}");
    }

    fn hosted_with(o: &str) -> Limits {
        Limits::hosted().with_overrides(&[o.to_string()]).unwrap()
    }

    fn noise(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (i as f64 * 0.73).sin() * 5.0 + i as f64 * 0.1)
            .collect()
    }

    fn comparison_frames() -> Vec<(&'static str, DataFrame)> {
        let n = 12;
        let a = noise(n);
        let b: Vec<f64> = a
            .iter()
            .enumerate()
            .map(|(i, v)| v * 0.5 + (i % 3) as f64)
            .collect();
        let c: Vec<f64> = (0..n).map(|i| ((i * 7) % 5) as f64 + 0.25).collect();
        let b2: Vec<f64> = a
            .iter()
            .enumerate()
            .map(|(i, v)| -v + (i % 4) as f64)
            .collect();
        vec![
            (
                "d1",
                df!("a" => a.clone(), "b" => b, "c" => c.clone()).unwrap(),
            ),
            ("d2", df!("a" => a, "b" => b2, "c" => c).unwrap()),
        ]
    }

    #[test]
    fn compare_datasets_correlates_the_requested_columns_as_tables() {
        let server = server_with(comparison_frames());
        let r = run(
            Limits::off(),
            server.compare_datasets(Parameters(CompareDatasetRequest {
                datasets: vec!["d1".into(), "d2".into()],
                columns: vec!["a".into(), "b".into()],
                comparison_type: Some("correlation".into()),
            })),
        );
        let t = text(&r);
        assert!(r.is_error != Some(true), "{t}");
        assert!(!t.contains("CorrelationMatrix {"), "{t}");
        assert!(t.contains("Difference (d2 - d1)"), "{t}");
        // two 2 x 2 tables and the difference: no column c anywhere in the tables
        let table_lines: Vec<&str> = t
            .lines()
            .filter(|l| l.trim_start().starts_with('c'))
            .collect();
        assert!(table_lines.is_empty(), "{t}");
        let header = format!("{:>12}{:>12}{:>12}", "", "a", "b");
        assert_eq!(t.matches(&header).count(), 3, "{t}");
    }

    #[test]
    fn batch_correlation_uses_the_requested_or_every_numeric_column() {
        let server = server_with(comparison_frames());
        let call = |columns: Option<Vec<String>>| {
            let r = run(
                Limits::off(),
                server.batch_process(Parameters(BatchProcessRequest {
                    datasets: vec!["d1".into()],
                    operation: "correlation".into(),
                    columns,
                    combine_results: None,
                })),
            );
            text(&r)
        };
        let t = call(Some(vec!["a".into(), "c".into()]));
        assert!(
            t.contains(&format!("{:>12}{:>12}{:>12}", "", "a", "c")),
            "{t}"
        );
        assert!(!t.contains("CorrelationMatrix {"), "{t}");
        let t = call(None);
        assert!(
            t.contains(&format!("{:>12}{:>12}{:>12}{:>12}", "", "a", "b", "c")),
            "{t}"
        );
    }

    #[test]
    fn summaries_skip_nan_and_name_a_column_that_is_not_numeric() {
        let df = df!(
            "x" => [Some(1.0), Some(f64::NAN), None, Some(3.0)],
            "s" => ["p", "q", "r", "s"]
        )
        .unwrap();
        let server = server_with(vec![("d1", df.clone()), ("d2", df)]);
        let r = run(
            Limits::off(),
            server.compare_datasets(Parameters(CompareDatasetRequest {
                datasets: vec!["d1".into(), "d2".into()],
                columns: vec!["x".into(), "s".into()],
                comparison_type: None,
            })),
        );
        let t = text(&r);
        // n = 2 present values, mean 2 (finite)
        let row = format!("{:<20} {:>10} {:>12.4}", "d1", 2, 2.0);
        assert!(t.contains(&row), "{t}");
        assert!(!t.contains("NaN"), "{t}");
        let s_section = &t[t.find("Column: s").unwrap()..];
        assert!(s_section.contains("non-numeric"), "{t}");
        let r = run(
            Limits::off(),
            server.batch_process(Parameters(BatchProcessRequest {
                datasets: vec!["d1".into()],
                operation: "describe".into(),
                columns: Some(vec!["x".into(), "s".into()]),
                combine_results: None,
            })),
        );
        let t = text(&r);
        assert!(t.contains("  x: n=2, mean=2.0000"), "{t}");
        assert!(t.contains("  s: "), "{t}");
    }

    /// TOOL-39: every `result_name` says what happens without it: the source is overwritten, or
    /// a fixed default name is used and a dataset of that name replaced.
    #[test]
    fn result_names_say_what_they_overwrite() {
        let tools = AnalyticsServer::munging_router().list_all();
        let mut seen = 0;
        for tool in &tools {
            let Some(field) = tool
                .input_schema
                .get("properties")
                .and_then(|p| p.get("result_name"))
            else {
                continue;
            };
            seen += 1;
            let text = field.to_string();
            assert!(
                text.contains("If not provided, overwrites the source dataset")
                    || (text.contains("Default '")
                        && text.contains("a dataset of that name is replaced")),
                "{}: {text}",
                tool.name
            );
        }
        assert!(seen >= 30, "{seen} result_name fields");
        let names = |s: &str| {
            let mut m = HashMap::new();
            m.insert(s.to_string(), Dataset::new(df!("x" => [1.5]).unwrap()));
            m
        };
        let d = names("concatenated");
        assert_eq!(
            saved_note(&d, "concatenated", None),
            " (replaced the existing dataset 'concatenated')"
        );
        assert_eq!(saved_note(&d, "concatenated", Some("concatenated")), "");
        assert_eq!(saved_note(&d, "fresh", None), "");
        assert_eq!(
            with_note("Saved as 'c'\nmore", " (x)"),
            "Saved as 'c' (x)\nmore"
        );
    }

    #[test]
    fn munge_bin_validates_the_bin_count() {
        let server = server_with(vec![("d", df!("x" => noise(40)).unwrap())]);
        let req = |bins: Vec<f64>| BinColumnRequest {
            dataset: "d".into(),
            column: "x".into(),
            strategy: "uniform".into(),
            bins,
            labels: None,
            right: None,
            include_lowest: None,
            result_name: Some("b".into()),
        };
        let r = run(
            Limits::hosted(),
            server.munge_bin(Parameters(req(vec![1e18]))),
        );
        assert_eq!(r.is_error, Some(true));
        let t = text(&r);
        assert!(
            t.contains("needs 1000000000000000000 (bins)") && t.contains("limit of 1000"),
            "{t}"
        );
        for bad in [2.5, -1.0, 0.0] {
            let r = run(Limits::off(), server.munge_bin(Parameters(req(vec![bad]))));
            assert_eq!(r.is_error, Some(true));
            assert!(text(&r).contains("whole number"), "{}", text(&r));
        }
        // No profile: the core refuses the impossible allocation; the process survives.
        assert_eq!(
            run(Limits::off(), server.munge_bin(Parameters(req(vec![1e18])))).is_error,
            Some(true)
        );
        let ok = run(
            Limits::hosted(),
            server.munge_bin(Parameters(req(vec![4.0]))),
        );
        assert_ne!(ok.is_error, Some(true), "{}", text(&ok));
    }

    #[test]
    fn munge_join_refuses_output_above_budget() {
        let v: Vec<f64> = (0..20).map(|i| i as f64 * 0.37 + 0.11).collect();
        let server = server_with(vec![("a", df!("k" => vec![1i64; 20], "v" => v).unwrap())]);
        let req = || JoinDatasetsRequest {
            left: "a".into(),
            right: "a".into(),
            left_on: vec!["k".into()],
            right_on: None,
            join_type: Some("inner".into()),
            suffix: None,
            result_name: Some("j".into()),
        };
        let r = run(
            hosted_with("join_output_rows=100"),
            server.munge_join(Parameters(req())),
        );
        assert_eq!(r.is_error, Some(true));
        let t = text(&r);
        assert!(
            t.contains("needs 400 (join_output_rows)") && t.contains("limit of 100"),
            "{t}"
        );
        assert!(server.datasets.blocking_read().get("j").is_none());
        let ok = run(Limits::off(), server.munge_join(Parameters(req())));
        assert!(text(&ok).contains("(400 rows"), "{}", text(&ok));
    }

    /// A refused join says "Join failed:" once, whether the hosted size
    /// estimate or the join itself refuses it (the core's join errors already
    /// carry that prefix).
    #[test]
    fn munge_join_errors_say_join_failed_once() {
        let server = server_with(vec![
            (
                "p",
                df!("id" => [1i64, 2, 3], "x" => [0.4, 1.3, 2.1]).unwrap(),
            ),
            (
                "s",
                df!("id" => [1i64, 2, 4], "y" => [3.2, 0.7, 1.9], "code" => ["a", "b", "c"])
                    .unwrap(),
            ),
        ]);
        let req = |left_on: &[&str], right_on: Option<&[&str]>| JoinDatasetsRequest {
            left: "p".into(),
            right: "s".into(),
            left_on: left_on.iter().map(|s| s.to_string()).collect(),
            right_on: right_on.map(|r| r.iter().map(|s| s.to_string()).collect()),
            join_type: Some("inner".into()),
            suffix: None,
            result_name: Some("o".into()),
        };
        let cases: [(&[&str], Option<&[&str]>, &str); 6] = [
            (
                &[],
                None,
                "Join failed: a join needs at least one key column, but left_on is empty",
            ),
            (
                &["id"],
                Some(&["id", "y"]),
                "Join failed: left_on has 1 columns but right_on has 2 columns",
            ),
            // A missing key names its parameter and the dataset that lacks it.
            (
                &["nope"],
                None,
                "Join failed: left_on column 'nope' is not in the left dataset",
            ),
            (
                &["id"],
                Some(&["nope"]),
                "Join failed: right_on column 'nope' is not in the right dataset",
            ),
            (
                &["x"],
                None,
                "Join failed: left_on column 'x' is not in the right dataset (right_on is not \
                 given, so the left_on names are used for both datasets)",
            ),
            // polars refuses keys of different types; the core wraps its error.
            (&["id"], Some(&["code"]), "Join failed: "),
        ];
        for (profile, limits) in [("off", Limits::off()), ("hosted", Limits::hosted())] {
            for (left_on, right_on, want) in cases {
                let r = run(
                    limits.clone(),
                    server.munge_join(Parameters(req(left_on, right_on))),
                );
                assert_eq!(r.is_error, Some(true), "{profile}: {}", text(&r));
                let t = text(&r);
                assert!(t.starts_with(want), "{profile}: {t}");
                assert_eq!(t.matches("Join failed").count(), 1, "{profile}: {t}");
            }
        }
        assert!(server.datasets.blocking_read().get("o").is_none());
    }

    #[test]
    fn one_hot_refuses_too_many_levels() {
        let cat: Vec<String> = (0..24).map(|i| format!("c{}", i % 8)).collect();
        let server = server_with(vec![("d", df!("cat" => cat, "y" => noise(24)).unwrap())]);
        let req = || OneHotEncodeRequest {
            dataset: "d".into(),
            column: "cat".into(),
            drop_first: None,
            result_name: Some("o".into()),
        };
        let r = run(
            hosted_with("onehot_levels=5"),
            server.munge_one_hot_encode(Parameters(req())),
        );
        assert_eq!(r.is_error, Some(true));
        assert!(text(&r).contains("needs 8 (onehot_levels)"), "{}", text(&r));
        assert_ne!(
            run(
                Limits::off(),
                server.munge_one_hot_encode(Parameters(req()))
            )
            .is_error,
            Some(true)
        );
    }

    #[test]
    fn str_split_refuses_too_many_parts() {
        let server = server_with(vec![("d", df!("s" => ["a,b,c,d", "e"]).unwrap())]);
        let req = || StrSplitRequest {
            dataset: "d".into(),
            column: "s".into(),
            pattern: ",".into(),
            max_splits: None,
            prefix: "p".into(),
            result_name: Some("o".into()),
        };
        let r = run(
            hosted_with("str_split_parts=3"),
            server.str_split(Parameters(req())),
        );
        assert_eq!(r.is_error, Some(true));
        assert!(
            text(&r).contains("needs 4 (str_split_parts)"),
            "{}",
            text(&r)
        );
        let ok = run(Limits::off(), server.str_split(Parameters(req())));
        assert_ne!(ok.is_error, Some(true), "{}", text(&ok));
        assert!(
            server
                .datasets
                .blocking_read()
                .get("o")
                .unwrap()
                .df()
                .column("p_3")
                .is_ok()
        );
    }

    // ---- Results bounded by the dataset quotas before they are built ------

    /// A session holding some datasets, a server that shares them (as a
    /// governed call's session-scoped server does) and a current-thread
    /// runtime, so that a test can run a handler with the dataset quotas
    /// installed as the governor installs them for a call.
    struct QuotaSession {
        rt: tokio::runtime::Runtime,
        manager: Arc<SessionManager>,
        session: Arc<Session>,
        server: AnalyticsServer,
    }

    impl QuotaSession {
        fn new(datasets: Vec<(&str, DataFrame)>) -> Self {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let manager = Arc::new(SessionManager::new(SessionConfig {
                ttl_minutes: 60,
                max_sessions: 4,
                evict_idle_minutes: None,
            }));
            let session = rt.block_on(async {
                let id = manager.create_session(None).await.unwrap();
                manager.get_session(&id).await.unwrap()
            });
            {
                let mut held = session.datasets.blocking_write();
                for (name, df) in datasets {
                    held.insert(name.to_string(), Dataset::new(df));
                }
            }
            let mut server = AnalyticsServer::new();
            server.datasets = Arc::clone(&session.datasets);
            Self {
                rt,
                manager,
                session,
                server,
            }
        }

        /// What the session's datasets are charged now.
        fn held(&self) -> u64 {
            self.rt.block_on(self.session.refresh_data_bytes())
        }

        /// Run a handler's call under the hosted limits with a session quota
        /// of `quota` bytes installed (`None`: no quota, as in stdio and the
        /// off profile).
        fn call(
            &self,
            quota: Option<u64>,
            call: impl std::future::Future<Output = Result<CallToolResult, McpError>>,
        ) -> Result<CallToolResult, McpError> {
            self.call_with(quota.map(|q| (Some(q), None)), call)
        }

        /// Run a handler's call with only a server total of `total` bytes
        /// installed, no session quota.
        fn call_total(
            &self,
            total: u64,
            call: impl std::future::Future<Output = Result<CallToolResult, McpError>>,
        ) -> Result<CallToolResult, McpError> {
            self.call_with(Some((None, Some(total))), call)
        }

        fn call_with(
            &self,
            quotas: Option<(Option<u64>, Option<u64>)>,
            call: impl std::future::Future<Output = Result<CallToolResult, McpError>>,
        ) -> Result<CallToolResult, McpError> {
            let _admission = quotas.map(|(per_session, total)| {
                DatasetAdmission::install(
                    per_session,
                    total,
                    Arc::clone(&self.session),
                    Arc::clone(&self.manager),
                )
            });
            limits::with_limits(Limits::hosted(), || self.rt.block_on(call))
        }

        fn has(&self, name: &str) -> bool {
            self.session.datasets.blocking_read().contains_key(name)
        }

        fn frame(&self, name: &str) -> DataFrame {
            self.session.datasets.blocking_read()[name].df().clone()
        }
    }

    /// The text of a dataset-quota refusal a handler made before building
    /// anything: its `DATASET_QUOTA_EXCEEDED` error (a handler that built the
    /// result returns it, and only the governor's check after the call could
    /// refuse it then).
    fn refused_before_building(outcome: Result<CallToolResult, McpError>) -> String {
        match outcome {
            Err(e) => {
                assert_eq!(e.code, DATASET_QUOTA_EXCEEDED, "{}", e.message);
                e.message.to_string()
            }
            Ok(r) => panic!("built instead of being refused: {}", text(&r)),
        }
    }

    /// `big` is refused before it builds anything when the session quota
    /// leaves `headroom` bytes above what the session holds, naming each of
    /// `mentions` and the limit, and the session's datasets stay as they
    /// were; `small`, under the same quota, runs and stores `small_out`.
    fn refuses_then_fits(
        qs: &QuotaSession,
        headroom: u64,
        big: impl std::future::Future<Output = Result<CallToolResult, McpError>>,
        mentions: &[&str],
        small: impl std::future::Future<Output = Result<CallToolResult, McpError>>,
        small_out: &str,
    ) {
        let held = qs.held();
        let names: Vec<String> = qs
            .session
            .datasets
            .blocking_read()
            .keys()
            .cloned()
            .collect();
        let quota = held + headroom;
        let message = refused_before_building(qs.call(Some(quota), big));
        for needle in mentions
            .iter()
            .chain(&["was not run", "per session", "Nothing was built"])
        {
            assert!(message.contains(needle), "missing {needle:?}: {message}");
        }
        let mut after: Vec<String> = qs
            .session
            .datasets
            .blocking_read()
            .keys()
            .cloned()
            .collect();
        let mut before = names;
        before.sort();
        after.sort();
        assert_eq!(after, before, "the refusal stored a dataset: {message}");
        assert_eq!(
            qs.held(),
            held,
            "the refusal changed the datasets: {message}"
        );
        let ok = qs
            .call(Some(quota), small)
            .unwrap_or_else(|e| panic!("an ordinary call is refused: {}", e.message));
        assert_ne!(ok.is_error, Some(true), "{}", text(&ok));
        assert!(qs.has(small_out));
    }

    fn short_strings(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("v{}", i % 7)).collect()
    }

    /// A small dataset for the ordinary calls: ASCII strings, numbers and a
    /// four-level category.
    fn small_frame() -> DataFrame {
        let s: Vec<String> = (0..60).map(|i| format!("p{},q{}", i % 5, i % 3)).collect();
        let g: Vec<String> = (0..60).map(|i| format!("g{}", i % 4)).collect();
        df!("s" => s, "g" => g, "x" => noise(60), "y" => noise(60).iter().map(|v| v * 0.5 + 1.0).collect::<Vec<_>>())
            .unwrap()
    }

    #[test]
    fn str_concat_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![(
            "d",
            df!("s" => short_strings(2_000), "x" => noise(2_000)).unwrap(),
        )]);
        let req = |separator: &str, result: &str| StrConcatRequest {
            dataset: "d".into(),
            columns: vec!["s".into(), "s".into()],
            new_column: "c".into(),
            separator: Some(separator.into()),
            result_name: Some(result.into()),
        };
        // 2,000 rows, each with a 1,000-byte separator: about 2 MB of text.
        let wide = "|".repeat(1_000);
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server.str_concat(Parameters(req(&wide, "big"))),
            &["`columns`", "1000-byte `separator`", "2000 rows"],
            qs.server.str_concat(Parameters(req("-", "small"))),
            "small",
        );
        // No quota installed (stdio, the off profile): the same call runs.
        let ran = qs
            .call(None, qs.server.str_concat(Parameters(req(&wide, "big"))))
            .unwrap();
        assert_ne!(ran.is_error, Some(true), "{}", text(&ran));
        let built = qs.frame("big");
        let first = built
            .column("c")
            .unwrap()
            .str()
            .unwrap()
            .get(0)
            .unwrap()
            .len();
        assert_eq!(first, 2 + 1_000 + 2);
    }

    #[test]
    fn str_replace_value_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![("d", df!("s" => short_strings(2_000)).unwrap())]);
        let req = |new_value: &str, result: &str| ReplaceValueRequest {
            dataset: "d".into(),
            column: "s".into(),
            old_value: "v3".into(),
            new_value: Some(new_value.into()),
            result_name: Some(result.into()),
        };
        // 286 of 2,000 rows replaced by 2,000 bytes each: about 570 kB.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server
                .str_replace_value(Parameters(req(&"w".repeat(2_000), "big"))),
            &["286 values", "2000-byte `new_value`"],
            qs.server.str_replace_value(Parameters(req("w", "small"))),
            "small",
        );
    }

    #[test]
    fn str_regex_replace_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![("d", df!("s" => short_strings(2_000)).unwrap())]);
        let req = |pattern: &str, replacement: &str, result: &str| RegexReplaceRequest {
            dataset: "d".into(),
            column: "s".into(),
            pattern: pattern.into(),
            replacement: replacement.into(),
            result_name: Some(result.into()),
        };
        // Every row's "v" becomes 1,000 bytes: about 2 MB.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server
                .str_regex_replace(Parameters(req("v", &"y".repeat(1_000), "big"))),
            &["`pattern`", "1000-byte `replacement`"],
            qs.server
                .str_regex_replace(Parameters(req("v", "w", "small"))),
            "small",
        );
        // Group references count: 500 copies of each two-byte match.
        let refs = "$0".repeat(500);
        refused_before_building(
            qs.call(
                Some(qs.held() + (256 << 10)),
                qs.server
                    .str_regex_replace(Parameters(req(r"v\d", &refs, "big"))),
            ),
        );
    }

    /// 2,000 rows of 86 bytes whose case mapping takes 246 (upper) or 126
    /// (lower) bytes each, and a small ASCII dataset.
    fn case_frames(upper: bool) -> QuotaSession {
        let grows = if upper { "ΐ" } else { "İ" };
        let u: Vec<String> = (0..2_000)
            .map(|i| format!("{}{i:06}", grows.repeat(40)))
            .collect();
        QuotaSession::new(vec![("d", df!("u" => u).unwrap()), ("e", small_frame())])
    }

    #[test]
    fn str_to_uppercase_is_refused_before_building_a_result_above_the_quota() {
        let qs = case_frames(true);
        let req = |dataset: &str, column: &str, result: &str| ToUppercaseRequest {
            dataset: dataset.into(),
            column: column.into(),
            result_name: Some(result.into()),
        };
        refuses_then_fits(
            &qs,
            200 << 10,
            qs.server.str_to_uppercase(Parameters(req("d", "u", "big"))),
            &["converting `column`"],
            qs.server
                .str_to_uppercase(Parameters(req("e", "s", "small"))),
            "small",
        );
    }

    #[test]
    fn str_to_lowercase_is_refused_before_building_a_result_above_the_quota() {
        let qs = case_frames(false);
        let req = |dataset: &str, column: &str, result: &str| ToLowercaseRequest {
            dataset: dataset.into(),
            column: column.into(),
            result_name: Some(result.into()),
        };
        refuses_then_fits(
            &qs,
            200 << 10,
            qs.server.str_to_lowercase(Parameters(req("d", "u", "big"))),
            &["converting `column`"],
            qs.server
                .str_to_lowercase(Parameters(req("e", "s", "small"))),
            "small",
        );
    }

    #[test]
    fn str_split_is_refused_before_building_a_result_above_the_quota() {
        let parts: Vec<String> = (0..2_000)
            .map(|i| {
                (0..40)
                    .map(|p| format!("{}", (i + p) % 10))
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect();
        let qs = QuotaSession::new(vec![
            ("d", df!("s" => parts).unwrap()),
            ("e", small_frame()),
        ]);
        let req = |dataset: &str, result: &str| StrSplitRequest {
            dataset: dataset.into(),
            column: "s".into(),
            pattern: ",".into(),
            max_splits: None,
            prefix: "p".into(),
            result_name: Some(result.into()),
        };
        // 40 String columns of 2,000 rows: about 1.4 MB of views.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server.str_split(Parameters(req("d", "big"))),
            &["40 columns", "`pattern`"],
            qs.server.str_split(Parameters(req("e", "small"))),
            "small",
        );
    }

    #[test]
    fn munge_fill_na_is_refused_before_building_a_result_above_the_quota() {
        let s: Vec<Option<&str>> = (0..2_000)
            .map(|i| (i % 10 == 0).then_some("kept"))
            .collect();
        let qs = QuotaSession::new(vec![("d", df!("s" => s, "x" => noise(2_000)).unwrap())]);
        let req = |value: &str, result: &str| FillNaRequest {
            dataset: "d".into(),
            columns: Some(vec!["s".into()]),
            strategy: "constant".into(),
            value: Some(value.into()),
            group_by: None,
            result_name: Some(result.into()),
        };
        // 1,800 nulls filled with 1,000 bytes each: about 1.8 MB.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server
                .munge_fill_na(Parameters(req(&"z".repeat(1_000), "big"))),
            &["1800 nulls", "`value`"],
            qs.server.munge_fill_na(Parameters(req("none", "small"))),
            "small",
        );
    }

    #[test]
    fn munge_mutate_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![("d", df!("x" => noise(2_000)).unwrap())]);
        let req = |left: &str, result: &str| MutateColumnRequest {
            dataset: "d".into(),
            new_column: "c".into(),
            expr_type: "constant".into(),
            left: left.into(),
            operator: None,
            right: None,
            result_name: Some(result.into()),
        };
        // A 1,000-byte constant on 2,000 rows: about 2 MB.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server
                .munge_mutate(Parameters(req(&"q".repeat(1_000), "big"))),
            &["`expr_type` constant", "`left`"],
            qs.server.munge_mutate(Parameters(req("1.5", "small"))),
            "small",
        );
    }

    #[test]
    fn munge_bin_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![("d", df!("x" => noise(2_000)).unwrap())]);
        let req = |strategy: &str, bins: Vec<f64>, labels: Option<Vec<String>>, result: &str| {
            BinColumnRequest {
                dataset: "d".into(),
                column: "x".into(),
                strategy: strategy.into(),
                bins,
                labels,
                right: None,
                include_lowest: None,
                result_name: Some(result.into()),
            }
        };
        // A 1,000-byte label on each of 2,000 rows: about 2 MB.
        let labels = Some(vec!["L".repeat(1_000), "R".repeat(1_000)]);
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server.munge_bin(Parameters(req(
                "custom",
                vec![-1e9, 0.0, 1e9],
                labels,
                "big",
            ))),
            &["`labels`"],
            qs.server
                .munge_bin(Parameters(req("uniform", vec![4.0], None, "small"))),
            "small",
        );
    }

    #[test]
    fn munge_one_hot_encode_is_refused_before_building_a_result_above_the_quota() {
        let levels: Vec<String> = (0..4_000).map(|i| format!("c{}", i % 400)).collect();
        let qs = QuotaSession::new(vec![
            ("d", df!("c" => levels).unwrap()),
            ("e", small_frame()),
        ]);
        let req = |dataset: &str, column: &str, result: &str| OneHotEncodeRequest {
            dataset: dataset.into(),
            column: column.into(),
            drop_first: Some(true),
            result_name: Some(result.into()),
        };
        // 400 Int32 columns of 4,000 rows: about 6.4 MB.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server
                .munge_one_hot_encode(Parameters(req("d", "c", "big"))),
            &["400 dummy columns", "`column`"],
            qs.server
                .munge_one_hot_encode(Parameters(req("e", "g", "small"))),
            "small",
        );
    }

    #[test]
    fn munge_concat_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![("d", df!("x" => noise(2_000)).unwrap())]);
        let req = |copies: usize, result: &str| ConcatDatasetsRequest {
            datasets: vec!["d".to_string(); copies],
            result_name: Some(result.into()),
        };
        // 100 copies of 16 kB of values.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server.munge_concat(Parameters(req(100, "big"))),
            &["100 `datasets`"],
            qs.server.munge_concat(Parameters(req(2, "small"))),
            "small",
        );
    }

    #[test]
    fn munge_melt_is_refused_before_building_a_result_above_the_quota() {
        let mut df = df!(
            "id" => noise(1_000),
            "name" => (0..1_000).map(|i| format!("a name long enough for a buffer {i}")).collect::<Vec<_>>()
        )
        .unwrap();
        for v in 0..40 {
            df.with_column(Column::new(format!("v{v}").into(), noise(1_000)))
                .unwrap();
        }
        let qs = QuotaSession::new(vec![("d", df), ("e", small_frame())]);
        let req = |dataset: &str, value_vars: Vec<String>, result: &str| MeltDatasetRequest {
            dataset: dataset.into(),
            id_vars: vec!["id".into(), "name".into()],
            value_vars,
            variable_name: None,
            value_name: None,
            result_name: Some(result.into()),
        };
        // 40,000 long rows with both id columns: about 2 MB.
        let all: Vec<String> = (0..40).map(|v| format!("v{v}")).collect();
        let mut small = small_frame();
        small.rename("s", "name".into()).unwrap();
        small.rename("x", "id".into()).unwrap();
        qs.session
            .datasets
            .blocking_write()
            .insert("e".into(), Dataset::new(small));
        refuses_then_fits(
            &qs,
            512 << 10,
            qs.server.munge_melt(Parameters(req("d", all, "big"))),
            &["40 `value_vars`"],
            qs.server
                .munge_melt(Parameters(req("e", vec!["y".into()], "small"))),
            "small",
        );
    }

    #[test]
    fn munge_sample_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![(
            "d",
            df!("x" => noise(100), "y" => noise(100)).unwrap(),
        )]);
        let req = |n: usize, result: &str| SampleDatasetRequest {
            dataset: "d".into(),
            n,
            replace: Some(true),
            seed: Some(3),
            result_name: Some(result.into()),
        };
        // 100,000 sampled rows of two Float64 columns: 1.6 MB.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server.munge_sample(Parameters(req(100_000, "big"))),
            &["100000 sampled rows (`n`)"],
            qs.server.munge_sample(Parameters(req(50, "small"))),
            "small",
        );
    }

    #[test]
    fn munge_join_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![
            ("a", df!("k" => vec![1i64; 300], "v" => noise(300)).unwrap()),
            (
                "b",
                df!("k" => (0..300i64).collect::<Vec<_>>(), "w" => noise(300)).unwrap(),
            ),
        ]);
        let req = |right: &str, result: &str| JoinDatasetsRequest {
            left: "a".into(),
            right: right.into(),
            left_on: vec!["k".into()],
            right_on: None,
            join_type: Some("inner".into()),
            suffix: None,
            result_name: Some(result.into()),
        };
        // 90,000 joined rows (every key equal) of three columns: 2.2 MB.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server.munge_join(Parameters(req("a", "big"))),
            &["90000 joined rows", "`left_on`"],
            qs.server.munge_join(Parameters(req("b", "small"))),
            "small",
        );
    }

    #[test]
    fn munge_group_by_is_refused_before_building_a_result_above_the_quota() {
        let g: Vec<String> = (0..4_000).map(|i| format!("g{}", i % 4)).collect();
        let qs = QuotaSession::new(vec![(
            "d",
            df!("id" => (0..4_000i64).collect::<Vec<_>>(), "g" => g, "x" => noise(4_000)).unwrap(),
        )]);
        let fns = [
            "count", "sum", "mean", "median", "min", "max", "std", "var", "first", "last",
        ];
        let req = |by: &str, result: &str| GroupByRequest {
            dataset: "d".into(),
            by: vec![by.into()],
            aggs: fns
                .iter()
                .map(|f| vec!["x".to_string(), f.to_string()])
                .collect(),
            result_name: Some(result.into()),
        };
        // 4,000 groups of ten aggregations: about 720 kB.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server.munge_group_by(Parameters(req("id", "big"))),
            &["10 `aggs`", "4000 groups"],
            qs.server.munge_group_by(Parameters(req("g", "small"))),
            "small",
        );
    }

    #[test]
    fn munge_cast_is_refused_before_building_a_result_above_the_quota() {
        let b: Vec<bool> = (0..40_000).map(|i| i % 3 == 0).collect();
        let qs = QuotaSession::new(vec![("d", df!("b" => b).unwrap())]);
        let req = |dtype: &str, result: &str| CastColumnRequest {
            dataset: "d".into(),
            column: Some("b".into()),
            dtype: Some(dtype.into()),
            casts: None,
            strict: None,
            result_name: Some(result.into()),
        };
        // 40,000 booleans (5 kB) as strings: 720 kB of views.
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server.munge_cast(Parameters(req("string", "big"))),
            &["`column`", "`dtype`"],
            qs.server.munge_cast(Parameters(req("int32", "small"))),
            "small",
        );
    }

    #[test]
    fn munge_standardize_is_refused_before_building_a_result_above_the_quota() {
        let mut df = df!("x0" => noise(2_000)).unwrap();
        for c in 1..50 {
            df.with_column(Column::new(format!("x{c}").into(), noise(2_000)))
                .unwrap();
        }
        let qs = QuotaSession::new(vec![("d", df)]);
        let req = |columns: Vec<String>, method: &str| StandardizeRequest {
            dataset: "d".into(),
            columns,
            method: Some(method.into()),
            result_name: None,
        };
        // In place: 50 new Float64 columns of 2,000 rows add 800 kB.
        let all: Vec<String> = (0..50).map(|c| format!("x{c}")).collect();
        for method in ["standardize", "normalize"] {
            let held = qs.held();
            refused_before_building(
                qs.call(
                    Some(held + (256 << 10)),
                    qs.server
                        .munge_standardize(Parameters(req(all.clone(), method))),
                ),
            );
            assert_eq!(qs.held(), held);
        }
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server
                .munge_standardize(Parameters(req(all.clone(), "standardize"))),
            &["50 new columns", "`columns`"],
            qs.server
                .munge_standardize(Parameters(req(vec!["x0".into()], "normalize"))),
            "d",
        );
    }

    #[test]
    fn munge_diff_is_refused_before_building_a_result_above_the_quota() {
        let qs = QuotaSession::new(vec![
            ("d", df!("x" => noise(40_000)).unwrap()),
            ("e", small_frame()),
        ]);
        let req = |dataset: &str, diff_type: &str, result: &str| DiffRequest {
            dataset: dataset.into(),
            column: "x".into(),
            periods: Some(1),
            diff_type: Some(diff_type.into()),
            group_by: None,
            time: None,
            result_name: Some(result.into()),
        };
        // In a new dataset: 320 kB of values and 320 kB more.
        refused_before_building(qs.call(
            Some(qs.held() + (256 << 10)),
            qs.server.munge_diff(Parameters(req("d", "diff", "big"))),
        ));
        refuses_then_fits(
            &qs,
            256 << 10,
            qs.server
                .munge_diff(Parameters(req("d", "pct_change", "big"))),
            &["the new column", "`column`"],
            qs.server.munge_diff(Parameters(req("e", "diff", "small"))),
            "small",
        );
    }

    /// `n` rows of a key `k` (50 values, each repeated), a number `x` and a
    /// String `note` of a few bytes, but for one 4,000-byte note.
    fn one_long_note(n: usize) -> DataFrame {
        let note: Vec<String> = (0..n)
            .map(|i| {
                if i == 7 {
                    "N".repeat(4_000)
                } else {
                    format!("note {}", i % 10)
                }
            })
            .collect();
        df!(
            "k" => (0..n).map(|i| (i % 50) as i64).collect::<Vec<_>>(),
            "x" => noise(n),
            "note" => note
        )
        .unwrap()
    }

    /// A lookup table of the 50 keys of [`one_long_note`], each once.
    fn lookup() -> DataFrame {
        df!(
            "k" => (0..50i64).collect::<Vec<_>>(),
            "label" => (0..50).map(|k| format!("label {k}")).collect::<Vec<_>>(),
            "w" => noise(50)
        )
        .unwrap()
    }

    #[test]
    fn munge_join_charges_each_side_by_how_often_its_rows_repeat() {
        let qs = QuotaSession::new(vec![("a", one_long_note(2_000)), ("b", lookup())]);
        let req = |left: &str, right: &str, how: &str, result: &str| JoinDatasetsRequest {
            left: left.into(),
            right: right.into(),
            left_on: vec!["k".into()],
            right_on: None,
            join_type: Some(how.into()),
            suffix: None,
            result_name: Some(result.into()),
        };
        // Each row of `a` appears once and each row of `b` up to 40 times:
        // about 200 kB, although one note is 4,000 bytes.
        for (left, right, how) in [("a", "b", "left"), ("a", "b", "inner"), ("b", "a", "right")] {
            let quota = qs.held() + (256 << 10);
            let result = format!("{left}_{how}_{right}");
            let ran = qs
                .call(
                    Some(quota),
                    qs.server
                        .munge_join(Parameters(req(left, right, how, &result))),
                )
                .unwrap_or_else(|e| panic!("{how} join refused: {}", e.message));
            assert_ne!(ran.is_error, Some(true), "{}", text(&ran));
            assert_eq!(qs.frame(&result).height(), 2_000);
        }
        // A join whose rows repeat on neither side is not told to use keys
        // that repeat less.
        let one_to_one = refused_before_building(
            qs.call(
                Some(qs.held() + 1_024),
                qs.server
                    .munge_join(Parameters(req("b", "b", "inner", "bb"))),
            ),
        );
        assert!(
            !one_to_one.contains("repeat") && one_to_one.contains("munge_select"),
            "{one_to_one}"
        );
        let many_to_one = refused_before_building(
            qs.call(
                Some(qs.held() + 1_024),
                qs.server
                    .munge_join(Parameters(req("a", "b", "left", "ab"))),
            ),
        );
        assert!(
            many_to_one.contains("up to 40 times") && many_to_one.contains("repeat less"),
            "{many_to_one}"
        );
    }

    #[test]
    fn munge_sample_bounds_a_bootstrap_by_the_rows_it_draws() {
        let qs = QuotaSession::new(vec![("d", one_long_note(2_000))]);
        let req = |n: usize, seed: Option<u64>, result: &str| SampleDatasetRequest {
            dataset: "d".into(),
            n,
            replace: Some(true),
            seed,
            result_name: Some(result.into()),
        };
        // A bootstrap of the 2,000 rows: about 100 kB, although one note is
        // 4,000 bytes.
        for (seed, result) in [(Some(1), "boot"), (None, "unseeded")] {
            let quota = qs.held() + (256 << 10);
            let ran = qs
                .call(
                    Some(quota),
                    qs.server.munge_sample(Parameters(req(2_000, seed, result))),
                )
                .unwrap_or_else(|e| panic!("bootstrap refused: {}", e.message));
            assert_ne!(ran.is_error, Some(true), "{}", text(&ran));
            assert_eq!(qs.frame(result).height(), 2_000);
        }
        // The same rows as the sample without quotas draws.
        let free = qs
            .call(
                None,
                qs.server
                    .munge_sample(Parameters(req(2_000, Some(1), "free"))),
            )
            .unwrap();
        assert_ne!(free.is_error, Some(true), "{}", text(&free));
        assert!(qs.frame("boot").equals_missing(&qs.frame("free")));
        // Far more rows than the quota holds are refused before any is
        // drawn, with advice the tool can follow.
        let message = refused_before_building(
            qs.call(
                Some(qs.held() + (256 << 10)),
                qs.server
                    .munge_sample(Parameters(req(200_000, Some(1), "big"))),
            ),
        );
        // The refusal comes from the check of the result without its text,
        // made before any row is drawn, and nothing is stored.
        assert!(
            message.contains("200000 sampled rows (`n`)")
                && message.contains("without its text")
                && message.contains("select fewer columns first (munge_select)")
                && !message.contains("sample fewer columns"),
            "{message}"
        );
        assert!(!qs.has("big"));
    }

    /// The second stage of a bootstrap's bound: the result without its text
    /// fits the quota, the drawn rows' text does not, and the final check
    /// refuses the result before it is built.
    #[test]
    fn munge_sample_refuses_a_bootstrap_whose_drawn_text_does_not_fit() {
        let n = 200;
        let note: Vec<String> = (0..n)
            .map(|i| format!("{i:03}{}", "w".repeat(1_997)))
            .collect();
        let df = df!("x" => noise(n), "note" => note).unwrap();
        let seed = 11;
        let drawn = sample_rows(n, n, true, seed).unwrap();
        let without_text = bound::sample_without_text(&df, n as u64);
        let with_text = bound::sample_drawn(&df, &drawn).unwrap();
        assert!(
            with_text > without_text + 100_000,
            "{without_text} {with_text}"
        );
        let qs = QuotaSession::new(vec![("d", df)]);
        let quota = qs.held() + without_text + (with_text - without_text) / 2;
        let message = refused_before_building(qs.call(
            Some(quota),
            qs.server.munge_sample(Parameters(SampleDatasetRequest {
                dataset: "d".into(),
                n,
                replace: Some(true),
                seed: Some(seed),
                result_name: Some("drawn".into()),
            })),
        ));
        assert!(
            message.contains("200 sampled rows (`n`)") && !message.contains("without its text"),
            "{message}"
        );
        assert!(!qs.has("drawn"));
        assert_eq!(qs.session.datasets.blocking_read().len(), 1);
    }

    #[test]
    fn munge_fill_na_names_the_columns_a_constant_does_not_fit() {
        // No columns named: the text constant fills the String column and leaves the Float64
        // column as it is, and the reply says so.
        let server = server_with(vec![(
            "d",
            df!("x" => [Some(1.5), None, Some(2.25)], "s" => [Some("a"), None, None]).unwrap(),
        )]);
        let out = run(
            Limits::off(),
            server.munge_fill_na(Parameters(FillNaRequest {
                dataset: "d".into(),
                columns: None,
                strategy: "constant".into(),
                value: Some("none".into()),
                group_by: None,
                result_name: Some("f".into()),
            })),
        );
        assert_ne!(out.is_error, Some(true), "{}", text(&out));
        let t = text(&out);
        assert!(t.contains("s (2, with 'none')"), "{t}");
        assert!(t.contains("skipped 1 column: x ("), "{t}");
        let filled = server
            .datasets
            .blocking_read()
            .get("f")
            .unwrap()
            .df()
            .clone();
        assert_eq!(filled.column("s").unwrap().null_count(), 0);
        assert_eq!(filled.column("x").unwrap().null_count(), 1);
    }

    #[test]
    fn munge_fill_na_charges_a_forward_or_backward_fill_its_filled_text() {
        // A 4,000-byte value on the first row, a short one on every tenth and
        // nulls between: a forward fill copies the long value into the nine
        // nulls after it, a backward fill into none.
        let s: Vec<Option<String>> = (0..2_000)
            .map(|i| match i {
                0 => Some("L".repeat(4_000)),
                i if i % 10 == 0 => Some(format!("kept {i}")),
                _ => None,
            })
            .collect();
        let qs = QuotaSession::new(vec![("d", df!("s" => s, "x" => noise(2_000)).unwrap())]);
        for strategy in ["forward", "backward"] {
            let quota = qs.held() + (256 << 10);
            let ran = qs
                .call(
                    Some(quota),
                    qs.server.munge_fill_na(Parameters(FillNaRequest {
                        dataset: "d".into(),
                        columns: Some(vec!["s".into()]),
                        strategy: strategy.into(),
                        value: None,
                        group_by: None,
                        result_name: Some(strategy.into()),
                    })),
                )
                .unwrap_or_else(|e| panic!("{strategy} fill refused: {}", e.message));
            assert_ne!(ran.is_error, Some(true), "{}", text(&ran));
            // A backward fill leaves the nulls after the last value.
            let nulls = if strategy == "forward" { 0 } else { 9 };
            let filled = qs.frame(strategy);
            assert_eq!(
                filled.column("s").unwrap().null_count(),
                nulls,
                "{strategy}"
            );
        }
    }

    /// A forward fill of block labels in one array shares the source's
    /// buffers, so the bound counts at most those buffers: it covers the
    /// quota charge and stays within twice it. The same column in two
    /// arrays keeps the exact filled text.
    #[test]
    fn a_one_array_block_label_fill_is_bounded_by_its_buffers() {
        let labels: Vec<Option<String>> = (0..20_000)
            .map(|i| (i % 1_000 == 0).then(|| format!("{i:>5} {}", "L".repeat(400))))
            .collect();
        let df = df!("s" => labels).unwrap();
        assert_eq!(df.column("s").unwrap().n_chunks(), 1);
        let ds = Dataset::new(df.clone());
        let built = fill_na(&ds, Some(&["s"]), FillStrategy::Forward).unwrap();
        let charged = crate::session::datasets_bytes_of([("", &built)]);
        let bound = bound::fill_na(&df, Some(&["s"]), &FillStrategy::Forward, false)
            .unwrap()
            .unwrap();
        assert!(bound >= charged, "bound {bound} < charged {charged}");
        assert!(
            bound <= 2 * charged,
            "bound {bound} > 2 x charged {charged}"
        );
        // Two arrays: the filled text crosses them and is counted exactly.
        let mut two = df.slice(0, 10_000);
        two.vstack_mut(&df.slice(10_000, 10_000)).unwrap();
        let two_source = two.column("s").unwrap().as_materialized_series();
        assert_eq!(two_source.n_chunks(), 2);
        let filled = fill_na(
            &Dataset::new(two.clone()),
            Some(&["s"]),
            FillStrategy::Forward,
        )
        .unwrap();
        assert_eq!(
            bound::filled_text(two_source, true).unwrap(),
            bound::text_bytes(filled.df().column("s").unwrap().as_materialized_series())
        );
    }

    #[test]
    fn munging_refusals_give_advice_that_applies() {
        let s: Vec<Option<&str>> = (0..2_000)
            .map(|i| (i % 10 == 0).then_some("kept"))
            .collect();
        let qs = QuotaSession::new(vec![
            ("d", df!("s" => s, "x" => noise(2_000)).unwrap()),
            ("e", df!("x" => Vec::<f64>::new()).unwrap()),
        ]);
        let fill = |strategy: &str, value: Option<&str>| FillNaRequest {
            dataset: "d".into(),
            columns: Some(vec!["s".into()]),
            strategy: strategy.into(),
            value: value.map(Into::into),
            group_by: None,
            result_name: Some("f".into()),
        };
        // a forward fill has no constant to shorten; a constant fill has
        let forward = refused_before_building(qs.call(
            Some(qs.held() + 1),
            qs.server.munge_fill_na(Parameters(fill("forward", None))),
        ));
        assert!(!forward.contains("shorter constant"), "{forward}");
        let constant = refused_before_building(
            qs.call(
                Some(qs.held() + 1),
                qs.server
                    .munge_fill_na(Parameters(fill("constant", Some(&"z".repeat(100))))),
            ),
        );
        assert!(constant.contains("use a shorter constant"), "{constant}");
        // the regex advice is an instruction too
        let regex = refused_before_building(qs.call(
            Some(qs.held() + 1),
            qs.server.str_regex_replace(Parameters(RegexReplaceRequest {
                dataset: "d".into(),
                column: "s".into(),
                pattern: "k".into(),
                replacement: "y".repeat(1_000),
                result_name: Some("r".into()),
            })),
        ));
        assert!(regex.contains("use a pattern that matches less"), "{regex}");
        // one custom edge is the core's error, not a quota refusal
        let one_edge = qs
            .call(
                Some(qs.held() + 1),
                qs.server.munge_bin(Parameters(BinColumnRequest {
                    dataset: "d".into(),
                    column: "x".into(),
                    strategy: "custom".into(),
                    bins: vec![0.5],
                    labels: None,
                    right: None,
                    include_lowest: None,
                    result_name: Some("b".into()),
                })),
            )
            .unwrap_or_else(|e| panic!("refused: {}", e.message));
        assert_eq!(one_edge.is_error, Some(true));
        assert!(text(&one_edge).contains("two edges"), "{}", text(&one_edge));
        // a bootstrap of an empty dataset draws nothing, whatever `n`
        let empty = qs
            .call(
                Some(qs.held() + (64 << 10)),
                qs.server.munge_sample(Parameters(SampleDatasetRequest {
                    dataset: "e".into(),
                    n: 1_000_000,
                    replace: Some(true),
                    seed: None,
                    result_name: Some("es".into()),
                })),
            )
            .unwrap_or_else(|e| panic!("refused: {}", e.message));
        assert_ne!(empty.is_error, Some(true), "{}", text(&empty));
        assert_eq!(qs.frame("es").height(), 0);
    }

    #[test]
    fn a_refusal_by_the_server_total_says_to_try_again_later() {
        let qs = QuotaSession::new(vec![("d", df!("s" => short_strings(2_000)).unwrap())]);
        let req = StrConcatRequest {
            dataset: "d".into(),
            columns: vec!["s".into(), "s".into()],
            new_column: "c".into(),
            separator: Some("|".repeat(1_000)),
            result_name: Some("big".into()),
        };
        let total = qs.held() + (64 << 10);
        let message =
            refused_before_building(qs.call_total(total, qs.server.str_concat(Parameters(req))));
        assert!(
            message.contains("the server's memory for session data would reach")
                && message.contains("use a shorter separator")
                && message.ends_with("or try again later.")
                && !message.contains("new session"),
            "{message}"
        );
        assert!(!qs.has("big"));
    }

    #[test]
    fn munge_bin_names_the_labels_it_writes_in_a_refusal() {
        let qs = QuotaSession::new(vec![("d", df!("x" => noise(2_000)).unwrap())]);
        let req = |strategy: &str, bins: Vec<f64>, labels: Option<Vec<String>>| BinColumnRequest {
            dataset: "d".into(),
            column: "x".into(),
            strategy: strategy.into(),
            bins,
            labels,
            right: None,
            include_lowest: None,
            result_name: Some("b".into()),
        };
        let auto = refused_before_building(
            qs.call(
                Some(qs.held() + 1_024),
                qs.server
                    .munge_bin(Parameters(req("uniform", vec![4.0], None))),
            ),
        );
        assert!(
            auto.contains("the bin labels bin_0..bin_3 (`bins`) on each of 2000 rows")
                && !auto.contains("`labels`")
                && !auto.contains("shorter labels"),
            "{auto}"
        );
        let given = refused_before_building(qs.call(
            Some(qs.held() + 1_024),
            qs.server.munge_bin(Parameters(req(
                "custom",
                vec![-1e9, 0.0, 1e9],
                Some(vec!["low".into(), "high".into()]),
            ))),
        ));
        assert!(
            given.contains("a label of up to 4 bytes (`labels`)")
                && given.contains("use shorter labels"),
            "{given}"
        );
    }

    #[test]
    fn munge_mutate_names_what_makes_its_column_large() {
        let qs = QuotaSession::new(vec![(
            "d",
            df!("x" => noise(2_000), "y" => noise(2_000)).unwrap(),
        )]);
        let req = |expr_type: &str, left: &str, operator: Option<&str>, right: Option<&str>| {
            MutateColumnRequest {
                dataset: "d".into(),
                new_column: "c".into(),
                expr_type: expr_type.into(),
                left: left.into(),
                operator: operator.map(Into::into),
                right: right.map(Into::into),
                result_name: Some("m".into()),
            }
        };
        for (expr_type, left, operator, right) in [
            ("arithmetic", "x", Some("*"), Some("y")),
            ("function", "x", Some("log"), None),
            ("constant", "2.5", None, None),
        ] {
            let message = refused_before_building(
                qs.call(
                    Some(qs.held() + 1_024),
                    qs.server
                        .munge_mutate(Parameters(req(expr_type, left, operator, right))),
                ),
            );
            assert!(
                message.contains(&format!(
                    "the new Float64 column `new_column` (`expr_type` {expr_type}) on 2000 rows"
                )) && !message.contains("-byte")
                    && !message.contains("shorter constant"),
                "{message}"
            );
        }
        let constant = refused_before_building(
            qs.call(
                Some(qs.held() + 1_024),
                qs.server
                    .munge_mutate(Parameters(req("constant", &"q".repeat(20), None, None))),
            ),
        );
        assert!(
            constant.contains("a 20-byte `left`") && constant.contains("use a shorter constant"),
            "{constant}"
        );
    }

    /// A column name the dataset lacks is the tool's own error, not a quota
    /// refusal of a result that cannot be built.
    #[test]
    fn a_missing_column_is_reported_by_the_tool_not_refused_by_a_quota() {
        let qs = QuotaSession::new(vec![(
            "d",
            df!("id" => noise(2_000), "x" => noise(2_000)).unwrap(),
        )]);
        let melt = MeltDatasetRequest {
            dataset: "d".into(),
            id_vars: vec!["id".into()],
            value_vars: vec!["x".into(), "nope".into()],
            variable_name: None,
            value_name: None,
            result_name: Some("long".into()),
        };
        let mutate = |expr_type: &str, left: &str, operator: &str, right: Option<&str>| {
            MutateColumnRequest {
                dataset: "d".into(),
                new_column: "c".into(),
                expr_type: expr_type.into(),
                left: left.into(),
                operator: Some(operator.into()),
                right: right.map(Into::into),
                result_name: Some("m".into()),
            }
        };
        let quota = qs.held() + 1_024;
        let mut answers = vec![(
            "Melt failed",
            qs.call(Some(quota), qs.server.munge_melt(Parameters(melt))),
        )];
        for request in [
            mutate("arithmetic", "x", "+", Some("nope")),
            mutate("arithmetic", "nope", "+", Some("x")),
            mutate("function", "nope", "log", None),
        ] {
            answers.push((
                "Mutate failed",
                qs.call(Some(quota), qs.server.munge_mutate(Parameters(request))),
            ));
        }
        for (want, answer) in answers {
            let answer = answer.unwrap_or_else(|e| panic!("refused by a quota: {}", e.message));
            assert_eq!(answer.is_error, Some(true), "{}", text(&answer));
            assert!(
                text(&answer).starts_with(want) && text(&answer).contains("nope"),
                "{}",
                text(&answer)
            );
        }
        assert!(!qs.has("long") && !qs.has("m"));
    }

    #[test]
    fn munge_group_by_charges_a_numeric_aggregate_its_own_width() {
        let qs = QuotaSession::new(vec![(
            "d",
            df!("id" => (0..4_000i64).collect::<Vec<_>>(), "x" => noise(4_000)).unwrap(),
        )]);
        // Five Float64 aggregates of 4,000 groups: about 200 kB.
        let ran = qs
            .call(
                Some(qs.held() + (256 << 10)),
                qs.server.munge_group_by(Parameters(GroupByRequest {
                    dataset: "d".into(),
                    by: vec!["id".into()],
                    aggs: ["sum", "mean", "median", "std", "var"]
                        .iter()
                        .map(|f| vec!["x".to_string(), f.to_string()])
                        .collect(),
                    result_name: Some("g".into()),
                })),
            )
            .unwrap_or_else(|e| panic!("group-by refused: {}", e.message));
        assert_ne!(ran.is_error, Some(true), "{}", text(&ran));
        assert_eq!(qs.frame("g").height(), 4_000);
    }

    /// `munge_cast` bounds a cast to every type name the core casts to (so
    /// that no cast the core accepts is built without a bound).
    #[test]
    fn munge_cast_bounds_every_type_name_the_core_casts_to() {
        let df = df!("x" => [1.5f64, 2.5], "s" => ["2", "x"]).unwrap();
        let ds = Dataset::new(df.clone());
        for name in [
            "int", "int64", "integer", "int32", "float", "float64", "double", "float32", "string",
            "str", "text", "bool", "boolean", "Float", "STRING",
        ] {
            assert!(
                p2a_core::data::munging::cast(&ds, "x", name).is_ok(),
                "{name}"
            );
            for column in ["x", "s"] {
                assert!(
                    bound::cast(&df, &[(column, name)]).unwrap().is_some(),
                    "{column} {name}"
                );
            }
        }
        assert!(p2a_core::data::munging::cast(&ds, "x", "utf9").is_err());
        assert_eq!(bound::cast(&df, &[("x", "utf9")]), Ok(None));
    }

    /// A frame of two chunks with nulls, inline and out-of-line strings,
    /// characters whose case mapping grows, numbers, booleans, repeated keys
    /// and a Categorical column.
    fn mixed_frame() -> DataFrame {
        let part = |offset: usize, n: usize| {
            let rows = offset..offset + n;
            let s: Vec<Option<String>> = rows
                .clone()
                .map(|i| match i % 4 {
                    0 => None,
                    1 => Some(format!("short{}", i % 3)),
                    _ => Some(format!("a fairly long value number {i}")),
                })
                .collect();
            let t: Vec<String> = rows
                .clone()
                .map(|i| format!("{}-ΐİ-{}", "x".repeat(i % 20), i % 9))
                .collect();
            let x: Vec<Option<f64>> = rows
                .clone()
                .map(|i| (i % 5 != 0).then(|| (i as f64 * 0.37).sin() * 3.0 + 0.1))
                .collect();
            let k: Vec<i64> = rows.clone().map(|i| (i % 6) as i64).collect();
            let i32s: Vec<i32> = rows.clone().map(|i| i as i32 * 3 - 7).collect();
            let b: Vec<bool> = rows.map(|i| i % 3 == 0).collect();
            let mut df =
                df!("s" => s, "t" => t, "x" => x, "k" => k, "i" => i32s, "b" => b).unwrap();
            let cat = df
                .column("t")
                .unwrap()
                .cast(&DataType::from_categories(Categories::global()))
                .unwrap()
                .with_name("cat".into());
            df.with_column(cat).unwrap();
            df
        };
        let mut df = part(0, 40);
        df.vstack_mut(&part(40, 25)).unwrap();
        assert!(df.max_n_chunks() > 1);
        df
    }

    /// A String column `name` of `df`'s height chunked like `df`'s columns
    /// (in [`mixed_frame`], arrays of 40 and 25 rows): polars gathers every
    /// column of a frame by the arrays of its key columns.
    fn chunked_like(
        df: &DataFrame,
        name: &str,
        value: impl Fn(usize) -> Option<String>,
    ) -> StringChunked {
        let height = df.height();
        let split = if df.max_n_chunks() > 1 { 40 } else { height };
        let mut column = StringChunked::from_iter_options(name.into(), (0..split).map(&value));
        if split < height {
            column
                .append(&StringChunked::from_iter_options(
                    name.into(),
                    (split..height).map(&value),
                ))
                .unwrap();
        }
        column
    }

    /// `df` with a String column `f` and its Binary copy `fb`: mostly
    /// nulls, a value every eleventh row and two long values, each followed
    /// and preceded by nulls across the end of the first array (row 40 of
    /// [`mixed_frame`]).
    fn with_sparse_text(df: &DataFrame) -> DataFrame {
        let f = chunked_like(df, "f", |i| match i {
            38 => Some("F".repeat(300)),
            47 => Some("B".repeat(200)),
            i if i % 11 == 0 => Some(format!("v{i}")),
            _ => None,
        });
        let fb = f.as_binary().with_name("fb".into());
        let mut df = df.clone();
        df.with_column(f.into_column()).unwrap();
        df.with_column(fb.into_column()).unwrap();
        df
    }

    /// `df` with a String column `note` of short values but one 300-byte
    /// value.
    fn with_one_long_note(df: &DataFrame) -> DataFrame {
        let note = chunked_like(df, "note", |i| {
            Some(if i == 5 {
                "#".repeat(300)
            } else {
                format!("n{}", i % 4)
            })
        });
        let mut df = df.clone();
        df.with_column(note.into_column()).unwrap();
        df
    }

    /// Assert that `bound` is at least what the quotas charge for the
    /// dataset the tool built (stored under an empty name: the admission
    /// adds the name's charge itself).
    #[track_caller]
    fn covers(what: &str, bound: Option<u64>, built: MungeResult<Dataset>) {
        let built = built.unwrap_or_else(|e| panic!("{what}: {e}"));
        let bound = bound.unwrap_or_else(|| panic!("{what}: no bound"));
        let charged = crate::session::datasets_bytes_of([("", &built)]);
        let columns: Vec<String> = built
            .df()
            .get_columns()
            .iter()
            .map(|c| {
                let charge = crate::session::series_bytes(c.as_materialized_series());
                format!("{} {:?} {charge}", c.name(), c.dtype())
            })
            .collect();
        assert!(
            bound >= charged,
            "{what}: bound {bound} < charged {charged} ({})",
            columns.join(", ")
        );
    }

    #[test]
    fn option_tables_are_consistent() {
        DROP_HOW.validate().unwrap();
        BATCH_OPERATIONS.validate().unwrap();
        COMPARISONS.validate().unwrap();
        assert_eq!(parse_choice_value(&DROP_HOW, " ALL "), Ok("all"));
    }

    #[test]
    fn value_count_labels_quote_text_and_name_missing() {
        // DATA-65: values printed as values, not polars' Debug form
        assert_eq!(
            tally_line("'a'", &AnyValue::Float64(0.25), true),
            "  'a': 0.25 (25.0%)\n"
        );
        assert_eq!(tally_line("'a'", &AnyValue::UInt32(3), false), "  'a': 3\n");
        // a tally that is not a number prints as its text, not as NaN
        assert_eq!(
            tally_line("'a'", &AnyValue::String("n/a"), true),
            "  'a': n/a\n"
        );
        assert_eq!(cell_label(&AnyValue::Null, false), "NA (missing)");
        assert_eq!(cell_label(&AnyValue::String("N/A"), true), "'N/A'");
        assert_eq!(cell_label(&AnyValue::Int64(2), false), "2");
        assert_eq!(cell_label(&AnyValue::Boolean(true), false), "true");
    }

    #[test]
    fn parse_fill_strategy_reads_keywords_and_values() {
        // DATA-28 / LLM-12: keywords case-insensitive with aliases, constants from `value`, unknown refused
        assert!(matches!(
            parse_fill_strategy(Some("ffill"), None),
            Ok(FillStrategy::Forward)
        ));
        assert!(matches!(
            parse_fill_strategy(Some("Most Frequent"), None),
            Ok(FillStrategy::Mode)
        ));
        assert!(
            matches!(parse_fill_strategy(None, Some("Unknown")), Ok(FillStrategy::Constant(v)) if v == "Unknown")
        );
        assert!(
            matches!(parse_fill_strategy(Some(" "), Some("x")), Ok(FillStrategy::Constant(v)) if v == "x")
        );
        let none = parse_fill_strategy(None, None).unwrap_err();
        assert_eq!(
            none,
            "fill_na needs a strategy (mean | median | mode | forward | backward | zero | constant) or a fill value in 'value'"
        );
        let unknown = parse_fill_strategy(Some("Unknown"), None).unwrap_err();
        assert_eq!(
            unknown,
            "unknown fill strategy 'Unknown'; expected one of: mean, median, mode, forward, backward, zero, constant. \
                            To fill with a constant, use strategy 'constant' and put the fill value in 'value'."
        );
        let stray = parse_fill_strategy(Some("mean"), Some("3")).unwrap_err();
        assert!(
            stray.contains("only used with strategy 'constant', not 'mean'")
                && !stray.contains("To fill with"),
            "{stray}"
        );
        assert_eq!(
            fill_label(&FillStrategy::Constant("Unknown".into())),
            "constant 'Unknown'"
        );
        assert_eq!(fill_label(&FillStrategy::Mode), "mode");
    }

    #[test]
    fn result_bounds_never_undercount_what_the_quotas_charge() {
        // polars shares a String column's buffers when it gathers from one
        // array and copies each value it gathers from several.
        let mut single = mixed_frame();
        single.as_single_chunk();
        assert_eq!(single.max_n_chunks(), 1);
        for df in [mixed_frame(), single] {
            bounds_cover(&df);
        }
    }

    fn bounds_cover(df: &DataFrame) {
        let df = df.clone();
        let ds = Dataset::new(df.clone());
        let long = "#".repeat(40);
        for sep in ["", "-", long.as_str()] {
            covers(
                "str_concat",
                bound::str_concat(&df, &["s", "t", "s"], "c", sep),
                str_concat(&ds, &["s", "t", "s"], "c", Some(sep)),
            );
            covers(
                "str_concat of one column",
                bound::str_concat(&df, &["s"], "s", sep),
                str_concat(&ds, &["s"], "s", Some(sep)),
            );
        }
        for (old, new) in [("short1", long.as_str()), ("short2", ""), ("none", "x")] {
            covers(
                "str_replace_value",
                bound::replace_value(&df, "s", old, new)
                    .unwrap()
                    .map(|(bytes, _)| bytes),
                replace(&ds, "s", old, new),
            );
        }
        for (pattern, replacement) in [("o", "$0$0$0"), ("", "_"), (r"\d+", long.as_str())] {
            let text = regex_replace_bytes(&ds, "t", pattern, replacement).unwrap();
            covers(
                "str_regex_replace",
                Some(bound::regex_replace(&df, "t", text)),
                regex_replace(&ds, "t", pattern, replacement),
            );
        }
        covers(
            "str_to_uppercase",
            bound::case_mapped(&df, "t", true).unwrap(),
            to_uppercase(&ds, "t"),
        );
        covers(
            "str_to_lowercase",
            bound::case_mapped(&df, "t", false).unwrap(),
            to_lowercase(&ds, "t"),
        );
        let parts = str_split_part_count(&ds, "t", "-", None).unwrap();
        covers(
            "str_split",
            bound::split(&df, "t", "p", parts),
            str_split(&ds, "t", "-", None, "p"),
        );
        for strategy in [
            FillStrategy::Constant(long.clone()),
            FillStrategy::Constant("7".into()),
            FillStrategy::Mean,
            FillStrategy::Median,
            FillStrategy::Forward,
            FillStrategy::Backward,
            FillStrategy::Zero,
            FillStrategy::Mode,
        ] {
            for columns in [None, Some(&["s", "x"][..])] {
                let built = fill_na(&ds, columns, strategy.clone());
                if built.is_err() {
                    continue; // a constant that does not parse for a column
                }
                covers(
                    &format!("munge_fill_na {strategy:?} {columns:?}"),
                    bound::fill_na(&df, columns, &strategy, false).unwrap(),
                    built,
                );
            }
        }
        // A mode fill copies the most frequent value into every null: a long
        // mode and many nulls.
        let mut moded = df.clone();
        let m = chunked_like(&df, "m", |i| match i % 10 {
            0 => Some("M".repeat(100)),
            1 => Some(format!("u{i}")),
            _ => None,
        });
        moded.with_column(m.into_column()).unwrap();
        covers(
            "munge_fill_na mode of long text",
            bound::fill_na(&moded, Some(&["m"]), &FillStrategy::Mode, false).unwrap(),
            fill_na(
                &Dataset::new(moded.clone()),
                Some(&["m"]),
                FillStrategy::Mode,
            ),
        );
        // Mostly nulls, two long values, a fill that crosses the arrays: the
        // filled text is counted exactly.
        let sparse = with_sparse_text(&df);
        let sparse_ds = Dataset::new(sparse.clone());
        for strategy in [FillStrategy::Forward, FillStrategy::Backward] {
            let columns = Some(&["f", "fb"][..]);
            let built = fill_na(&sparse_ds, columns, strategy.clone());
            if let Ok(built) = &built {
                for c in ["f", "fb"] {
                    let filled = built.df().column(c).unwrap().as_materialized_series();
                    let source = sparse.column(c).unwrap().as_materialized_series();
                    let forward = matches!(strategy, FillStrategy::Forward);
                    let counted = bound::filled_text(source, forward).unwrap();
                    let text = bound::text_bytes(filled);
                    if source.n_chunks() == 1 {
                        // One array: capped at the shared buffers (`covers` below
                        // checks the quota charge is still covered).
                        assert!(counted <= text, "{strategy:?} {c}: {counted} > {text}");
                    } else {
                        assert_eq!(counted, text, "{strategy:?} {c}");
                    }
                }
            }
            covers(
                &format!("munge_fill_na of sparse text {strategy:?}"),
                bound::fill_na(&sparse, columns, &strategy, false).unwrap(),
                built,
            );
        }
        for expr in [
            MutateExpr::Constant(long.clone()),
            MutateExpr::Constant("short".into()),
            MutateExpr::Constant("2.5".into()),
            MutateExpr::Arithmetic("x".into(), ArithOp::Mul, "i".into()),
            MutateExpr::Function("log".into(), "k".into()),
        ] {
            covers(
                "munge_mutate",
                bound::mutate(&df, "x", &expr),
                mutate(&ds, "x", expr.clone()),
            );
        }
        let labels = [long.as_str(), "lo"];
        covers(
            "munge_bin with labels",
            bound::bin(&df, "x", long.len()),
            bin(
                &ds,
                "x",
                BinStrategy::Custom(vec![-10.0, 0.0, 10.0]),
                Some(&labels),
            ),
        );
        covers(
            "munge_bin",
            bound::bin(&df, "x", "bin_9".len()),
            bin(&ds, "x", BinStrategy::EqualWidth(10), None),
        );
        for (column, drop_first) in [("k", false), ("s", true), ("cat", false)] {
            covers(
                "munge_one_hot_encode",
                bound::one_hot(&df, column).unwrap().map(|(bytes, _)| bytes),
                one_hot_encode(&ds, column, drop_first),
            );
        }
        let other = Dataset::new(df.select(["k", "s"]).unwrap());
        let extra = Dataset::new(df!("z" => noise(9), "k" => vec![3i64; 9]).unwrap());
        covers(
            "munge_concat",
            Some(bound::concat(&[&df, other.df(), extra.df(), &df])),
            concat(&[&ds, &other, &extra, &ds]),
        );
        // A null-free String column bound with a frame that lacks it gains nulls, and so a
        // validity bitmap.
        let texts: Vec<String> = (0..9)
            .map(|i| format!("a text value {i} stored out of line"))
            .collect();
        let s_only = Dataset::new(df!("k" => vec![1i64; 9], "s" => texts).unwrap());
        let no_s = Dataset::new(df!("k" => vec![2i64; 9]).unwrap());
        covers(
            "munge_concat text gains nulls",
            Some(bound::concat(&[s_only.df(), no_s.df()])),
            concat(&[&s_only, &no_s]),
        );
        covers(
            "munge_melt",
            bound::melt(
                &df,
                &["k", "s", "cat"],
                &["x", "i", "b"],
                "variable",
                "value",
            ),
            melt(
                &ds,
                &["k", "s", "cat"],
                &["x", "i", "b"],
                "variable",
                "value",
            ),
        );
        for (n, replace) in [(500usize, true), (30, false)] {
            covers(
                "munge_sample",
                Some(bound::sample(&df, n as u64, replace)),
                sample(&ds, Some(n), None, replace, Some(7)),
            );
        }
        // A sample with replacement whose rows are drawn first: the drawn
        // rows' text, exactly.
        for (n, seed) in [(500usize, 7u64), (3, 1), (0, 2)] {
            let rows = sample_rows(df.height(), n, true, seed).unwrap();
            let taken = take_rows(&ds, &rows).unwrap();
            for c in ["s", "t"] {
                assert_eq!(
                    bound::drawn_text(df.column(c).unwrap().as_materialized_series(), &rows)
                        .unwrap(),
                    bound::text_bytes(taken.df().column(c).unwrap().as_materialized_series()),
                    "{c}"
                );
            }
            let drawn = bound::sample_drawn(&df, &rows).unwrap();
            assert!(bound::sample_without_text(&df, n as u64) <= drawn);
            covers("munge_sample of drawn rows", Some(drawn), Ok(taken));
        }
        let joins = [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
        ];
        for join_type in joins {
            let shape = estimate_join_shape(&ds, &other, &["k"], None, join_type).unwrap();
            covers(
                "munge_join",
                Some(bound::join(&df, other.df(), &shape, "_right")),
                join(&ds, &other, &["k"], None, join_type, None),
            );
        }
        // One long value in a text column of each side: a 1:1 join (on the
        // unique `i`) and a many-to-one join on a lookup of `k` are charged
        // each row as often as it repeats, not every row at the longest
        // value.
        let noted = with_one_long_note(&df);
        let noted_ds = Dataset::new(noted.clone());
        let lookup = Dataset::new(
            df!(
                "k" => (0..6i64).collect::<Vec<_>>(),
                "label" => (0..6).map(|k| if k == 2 { "L".repeat(200) } else { format!("k{k}") })
                    .collect::<Vec<_>>()
            )
            .unwrap(),
        );
        let pairs = Dataset::new(noted.select(["i", "note"]).unwrap());
        for (what, right, on) in [("1:1", &pairs, "i"), ("many-to-one", &lookup, "k")] {
            for join_type in joins {
                let shape = estimate_join_shape(&noted_ds, right, &[on], None, join_type).unwrap();
                let bytes = bound::join(&noted, right.df(), &shape, "_right");
                // Every row at a column's longest value, as for any rows.
                let any = JoinShape {
                    max_left_repeat: shape.rows,
                    max_right_repeat: shape.rows,
                    ..shape
                };
                let at_longest = bound::join(&noted, right.df(), &any, "_right");
                assert!(
                    bytes + 10_000 < at_longest,
                    "{what} {join_type:?}: {bytes} vs {at_longest}"
                );
                covers(
                    &format!("munge_join {what} {join_type:?}"),
                    Some(bytes),
                    join(&noted_ds, right, &[on], None, join_type, None),
                );
            }
        }
        let aggs: Vec<AggSpec> = [
            ("x", AggFn::Count),
            ("x", AggFn::Sum),
            ("i", AggFn::Mean),
            ("x", AggFn::Median),
            ("s", AggFn::Min),
            ("t", AggFn::Max),
            ("x", AggFn::Std),
            ("i", AggFn::Var),
            ("s", AggFn::First),
            ("cat", AggFn::Last),
            ("t", AggFn::NUnique),
        ]
        .into_iter()
        .map(|(c, f)| AggSpec::new(c, f))
        .collect();
        for by in [&["k"][..], &["k", "b"], &["s"]] {
            covers(
                "munge_group_by",
                bound::group_by(&df, by, &aggs).map(|(bytes, _)| bytes),
                group_by(&ds, by, &aggs),
            );
        }
        for casts in [
            &[("cat", "string")][..],
            &[("b", "string"), ("x", "int")],
            &[("i", "float"), ("i", "string"), ("i", "int32")],
            &[("k", "string"), ("s", "string"), ("x", "bool")],
        ] {
            covers(
                "munge_cast",
                bound::cast(&df, casts).unwrap(),
                cast_columns(&ds, casts),
            );
        }
        covers(
            "munge_standardize",
            bound::standardize(&df, &["x", "i", "k"], "standardized"),
            standardize(&ds, &["x", "i", "k"]),
        );
        covers(
            "munge_standardize normalize",
            bound::standardize(&df, &["x", "i"], "normalized"),
            normalize(&ds, &["x", "i"]),
        );
        covers(
            "munge_diff",
            bound::diff(&df, "i", "i_diff1"),
            diff(&ds, "i", 1),
        );
        covers(
            "munge_diff pct_change",
            bound::diff(&df, "x", "x_pct_change2"),
            pct_change(&ds, "x", 2),
        );
    }

    /// Through the governor (the HTTP route's and the chat's path), a
    /// result above the session quota is refused by the check before it is
    /// built, not by the quota check after the call; one that fits runs.
    #[cfg(feature = "http")]
    #[tokio::test]
    async fn a_governed_call_is_refused_before_it_builds() {
        use crate::exec::{CallOrigin, ExecConfig, ToolCallError, ToolGovernor};
        let sessions = Arc::new(SessionManager::new(SessionConfig {
            ttl_minutes: 60,
            max_sessions: 4,
            evict_idle_minutes: None,
        }));
        let id = sessions.create_session(None).await.unwrap();
        let session = sessions.get_session(&id).await.unwrap();
        session.datasets.write().await.insert(
            "d".into(),
            Dataset::new(df!("s" => short_strings(2_000)).unwrap()),
        );
        let governor = ToolGovernor::new(
            ExecConfig {
                session_data_bytes: Some(1 << 20),
                ..Default::default()
            },
            sessions,
        );
        let server = Arc::new(AnalyticsServer::new());
        let request = |separator: String, result: &str| {
            serde_json::json!({
                "dataset": "d", "columns": ["s", "s"], "new_column": "c",
                "separator": separator, "result_name": result,
            })
        };
        let refused = governor
            .call(
                Arc::clone(&server),
                Arc::clone(&session),
                "str_concat",
                request("|".repeat(1_000), "big"),
                CallOrigin::Http,
            )
            .await;
        match refused {
            Err(ToolCallError::QuotaExceeded(message)) => {
                assert!(message.starts_with("str_concat was not run"), "{message}");
                assert!(message.contains("limit 1.00 MiB per session"), "{message}");
            }
            other => panic!("expected a quota refusal, got {other:?}"),
        }
        assert!(!session.datasets.read().await.contains_key("big"));
        let ran = governor
            .call(
                server,
                Arc::clone(&session),
                "str_concat",
                request(" ".into(), "small"),
                CallOrigin::Http,
            )
            .await
            .unwrap();
        assert!(ran.success);
        assert!(session.datasets.read().await.contains_key("small"));
    }
}
