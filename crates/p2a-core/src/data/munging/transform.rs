//! Core data transformation operations: filter, select, rename, mutate, sort.

use polars::prelude::PlSmallStr;
use polars::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};

use super::error::{MungeError, MungeResult};
use crate::data::Dataset;
use crate::data::columns::is_numeric_dtype;

/// Comparison operators for filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterOp {
    /// Equal to
    Eq,
    /// Not equal to
    Ne,
    /// Greater than
    Gt,
    /// Greater than or equal to
    Ge,
    /// Less than
    Lt,
    /// Less than or equal to
    Le,
    /// String contains substring
    Contains,
    /// String does not contain substring
    NotContains,
    /// String starts with prefix
    StartsWith,
    /// String ends with suffix
    EndsWith,
    /// String matches regex pattern
    Regex,
    /// String does not match regex pattern
    NotRegex,
}

impl FilterOp {
    /// The canonical name of every operator, in the order of the enum. [`FilterOp::from_str`]
    /// also takes symbols and aliases (`>=`, `like`, `matches`, ...).
    pub const NAMES: &'static [&'static str] = &[
        "eq",
        "ne",
        "gt",
        "ge",
        "lt",
        "le",
        "contains",
        "not_contains",
        "starts_with",
        "ends_with",
        "regex",
        "not_regex",
    ];

    /// Parse operator from string.
    pub fn from_str(s: &str) -> MungeResult<Self> {
        match s.to_lowercase().as_str() {
            "eq" | "==" | "=" => Ok(FilterOp::Eq),
            "ne" | "!=" | "<>" => Ok(FilterOp::Ne),
            "gt" | ">" => Ok(FilterOp::Gt),
            "ge" | ">=" => Ok(FilterOp::Ge),
            "lt" | "<" => Ok(FilterOp::Lt),
            "le" | "<=" => Ok(FilterOp::Le),
            "contains" | "like" => Ok(FilterOp::Contains),
            "not_contains" | "notcontains" | "not contains" => Ok(FilterOp::NotContains),
            "starts_with" | "startswith" | "starts" => Ok(FilterOp::StartsWith),
            "ends_with" | "endswith" | "ends" => Ok(FilterOp::EndsWith),
            "regex" | "matches" | "regexp" => Ok(FilterOp::Regex),
            "not_regex" | "notregex" | "not_matches" => Ok(FilterOp::NotRegex),
            _ => Err(MungeError::InvalidOperator(s.to_string())),
        }
    }

    /// Check if this operator is a string-only operator
    pub fn is_string_only(&self) -> bool {
        matches!(
            self,
            FilterOp::Contains
                | FilterOp::NotContains
                | FilterOp::StartsWith
                | FilterOp::EndsWith
                | FilterOp::Regex
                | FilterOp::NotRegex
        )
    }
}

/// Filter rows based on a condition.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `column` - Column to filter on
/// * `op` - Comparison operator. Supported operators:
///   - Comparison: eq, ne, gt, ge, lt, le
///   - String: contains, not_contains, starts_with, ends_with, regex, not_regex
/// * `value` - Value to compare against (parsed based on column type)
///
/// # Example
/// ```ignore
/// // Numeric filter
/// let filtered = filter(&dataset, "age", "ge", "18")?;
///
/// // String contains
/// let filtered = filter(&dataset, "name", "contains", "Smith")?;
///
/// // Regex filter
/// let filtered = filter(&dataset, "email", "regex", r"^[\w.-]+@[\w.-]+\.\w+$")?;
/// ```
pub fn filter(dataset: &Dataset, column: &str, op: &str, value: &str) -> MungeResult<Dataset> {
    let df = dataset.df();
    let mask = filter_mask(df, column, FilterOp::from_str(op)?, value)?;
    Ok(Dataset::new(df.filter(&mask)?))
}

/// Keep the rows whose `column` value is one of `values` (R's `x %in% values`), or, with
/// `negate`, the rows whose value is none of them (`!(x %in% values)`). Each value is parsed by
/// the column's type as [`filter`]'s `eq` parses it. A missing cell is in no list: `in` drops
/// it and `not_in` keeps it, as in R.
pub fn filter_in(
    dataset: &Dataset,
    column: &str,
    values: &[&str],
    negate: bool,
) -> MungeResult<Dataset> {
    let df = dataset.df();
    if values.is_empty() {
        return Err(MungeError::InvalidValue {
            column: column.to_string(),
            value: String::new(),
            reason: "the list of values is empty".to_string(),
        });
    }
    let mut listed = BooleanChunked::full(PlSmallStr::from_static("in"), false, df.height());
    for value in values {
        let mask = filter_mask(df, column, FilterOp::Eq, value)?.fill_null_with_values(false)?;
        listed = &listed | &mask;
    }
    let mask = if negate { !&listed } else { listed };
    Ok(Dataset::new(df.filter(&mask)?))
}

/// The row mask of `column op value` (a missing cell gives a missing entry, which
/// `DataFrame::filter` drops).
fn filter_mask(
    df: &DataFrame,
    column: &str,
    op: FilterOp,
    value: &str,
) -> MungeResult<BooleanChunked> {
    // Check column exists
    if df.column(column).is_err() {
        return Err(MungeError::ColumnNotFound(column.to_string()));
    }

    let col_series = df.column(column)?;
    let dtype = col_series.dtype();

    // String-only operators require string columns
    if op.is_string_only() && !matches!(dtype, DataType::String) {
        return Err(MungeError::TypeMismatch {
            column: column.to_string(),
            expected: "string".to_string(),
            found: format!("{:?}", dtype),
        });
    }

    // Build the filter mask based on column type. Integers compare as integers when the value
    // is one (exactly, also above 2^53) and as floats when it is a fraction, as R's `x > 2.5`.
    let invalid = |reason: &str| MungeError::InvalidValue {
        column: column.to_string(),
        value: value.to_string(),
        reason: reason.to_string(),
    };
    let as_float = || -> MungeResult<f64> {
        value
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| !v.is_nan())
            .ok_or_else(|| invalid("Cannot parse as a number"))
    };
    let mask = match dtype {
        DataType::Int64 | DataType::Int32 | DataType::Int16 | DataType::Int8 => {
            match value.trim().parse::<i64>() {
                Ok(val) => {
                    let casted = col_series.cast(&DataType::Int64)?;
                    apply_numeric_filter_i64(&casted, op, val)?
                }
                Err(_) => {
                    let val = as_float()?;
                    let as_f64 = col_series.cast(&DataType::Float64)?;
                    apply_numeric_filter_f64(&as_f64, op, val)?
                }
            }
        }
        DataType::UInt64 | DataType::UInt32 | DataType::UInt16 | DataType::UInt8 => {
            match value.trim().parse::<u64>() {
                Ok(val) => {
                    let casted = col_series.cast(&DataType::UInt64)?;
                    apply_numeric_filter_u64(&casted, op, val)?
                }
                Err(_) => {
                    let val = as_float()?;
                    let as_f64 = col_series.cast(&DataType::Float64)?;
                    apply_numeric_filter_f64(&as_f64, op, val)?
                }
            }
        }
        DataType::Float64 | DataType::Float32 => {
            let val = as_float()?;
            // Float32 compares as Float64 (`f64()` refused a Float32 column).
            let as_f64 = col_series.cast(&DataType::Float64)?;
            apply_numeric_filter_f64(&as_f64, op, val)?
        }
        DataType::String => apply_string_filter(col_series, op, value)?,
        DataType::Boolean => {
            // R's as.logical: TRUE/true/T/True and FALSE/false/F/False
            let val = super::clean::parse_bool(column, value)?;
            apply_bool_filter(col_series, op, val)?
        }
        _ => {
            return Err(MungeError::TypeMismatch {
                column: column.to_string(),
                expected: "numeric, string, or boolean".to_string(),
                found: format!("{:?}", dtype),
            });
        }
    };
    Ok(mask)
}

/// A string operator on a numeric column (guarded before the comparison).
fn not_numeric_op(series: &Column, op: FilterOp) -> MungeError {
    MungeError::TypeMismatch {
        column: series.name().to_string(),
        expected: format!("a string column for {op:?}"),
        found: series.dtype().to_string(),
    }
}

fn apply_numeric_filter_i64(
    series: &Column,
    op: FilterOp,
    value: i64,
) -> MungeResult<BooleanChunked> {
    let ca = series.i64()?;
    Ok(match op {
        FilterOp::Eq => ca.equal(value),
        FilterOp::Ne => ca.not_equal(value),
        FilterOp::Gt => ca.gt(value),
        FilterOp::Ge => ca.gt_eq(value),
        FilterOp::Lt => ca.lt(value),
        FilterOp::Le => ca.lt_eq(value),
        // String-only operators should not reach here (caught earlier)
        _ => return Err(not_numeric_op(series, op)),
    })
}

fn apply_numeric_filter_u64(
    series: &Column,
    op: FilterOp,
    value: u64,
) -> MungeResult<BooleanChunked> {
    let ca = series.u64()?;
    Ok(match op {
        FilterOp::Eq => ca.equal(value),
        FilterOp::Ne => ca.not_equal(value),
        FilterOp::Gt => ca.gt(value),
        FilterOp::Ge => ca.gt_eq(value),
        FilterOp::Lt => ca.lt(value),
        FilterOp::Le => ca.lt_eq(value),
        _ => return Err(not_numeric_op(series, op)),
    })
}

fn apply_numeric_filter_f64(
    series: &Column,
    op: FilterOp,
    value: f64,
) -> MungeResult<BooleanChunked> {
    // na-ok: comparison mask, not extraction; null rows get a null mask and DataFrame::filter drops them
    let ca = series.f64()?;
    Ok(match op {
        FilterOp::Eq => ca.equal(value),
        FilterOp::Ne => ca.not_equal(value),
        FilterOp::Gt => ca.gt(value),
        FilterOp::Ge => ca.gt_eq(value),
        FilterOp::Lt => ca.lt(value),
        FilterOp::Le => ca.lt_eq(value),
        _ => return Err(not_numeric_op(series, op)),
    })
}

fn apply_string_filter(series: &Column, op: FilterOp, value: &str) -> MungeResult<BooleanChunked> {
    let ca = series.str()?;
    Ok(match op {
        FilterOp::Eq => ca.equal(value),
        FilterOp::Ne => ca.not_equal(value),
        FilterOp::Gt => ca.gt(value),
        FilterOp::Ge => ca.gt_eq(value),
        FilterOp::Lt => ca.lt(value),
        FilterOp::Le => ca.lt_eq(value),
        FilterOp::Contains => ca
            .into_iter()
            .map(|opt| opt.map(|s| s.contains(value)))
            .collect(),
        FilterOp::NotContains => ca
            .into_iter()
            .map(|opt| opt.map(|s| !s.contains(value)))
            .collect(),
        FilterOp::StartsWith => ca
            .into_iter()
            .map(|opt| opt.map(|s| s.starts_with(value)))
            .collect(),
        FilterOp::EndsWith => ca
            .into_iter()
            .map(|opt| opt.map(|s| s.ends_with(value)))
            .collect(),
        FilterOp::Regex => {
            let re = Regex::new(value).map_err(|e| {
                MungeError::InvalidExpression(format!("Invalid regex pattern '{}': {}", value, e))
            })?;
            ca.into_iter()
                .map(|opt| opt.map(|s| re.is_match(s)))
                .collect()
        }
        FilterOp::NotRegex => {
            let re = Regex::new(value).map_err(|e| {
                MungeError::InvalidExpression(format!("Invalid regex pattern '{}': {}", value, e))
            })?;
            ca.into_iter()
                .map(|opt| opt.map(|s| !re.is_match(s)))
                .collect()
        }
    })
}

fn apply_bool_filter(series: &Column, op: FilterOp, value: bool) -> MungeResult<BooleanChunked> {
    let ca = series.bool()?;
    // For boolean comparison, we compare each element manually
    let result: BooleanChunked = match op {
        FilterOp::Eq => ca.into_iter().map(|opt| opt.map(|v| v == value)).collect(),
        FilterOp::Ne => ca.into_iter().map(|opt| opt.map(|v| v != value)).collect(),
        _ => {
            return Err(MungeError::InvalidExpression(format!(
                "only eq and ne compare a boolean column, not {op:?}"
            )));
        }
    };
    Ok(result)
}

/// Filter with multiple conditions (AND logic).
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `conditions` - Vec of (column, operator, value) tuples
///
/// # Example
/// ```ignore
/// let filtered = filter_and(&dataset, &[
///     ("age", "ge", "18"),
///     ("status", "eq", "active"),
/// ])?;
/// ```
pub fn filter_and(dataset: &Dataset, conditions: &[(&str, &str, &str)]) -> MungeResult<Dataset> {
    let mut result = dataset.clone();
    for (column, op, value) in conditions {
        result = filter(&result, column, op, value)?;
    }
    Ok(result)
}

/// Select specific columns from a dataset.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `columns` - Column names to keep
///
/// # Example
/// ```ignore
/// let subset = select(&dataset, &["id", "name", "value"])?;
/// ```
pub fn select(dataset: &Dataset, columns: &[&str]) -> MungeResult<Dataset> {
    let df = dataset.df();

    // Validate all columns exist
    for col in columns {
        if df.column(col).is_err() {
            return Err(MungeError::ColumnNotFound(col.to_string()));
        }
    }

    // Convert to owned strings for Polars API
    let col_names: Vec<String> = columns.iter().map(|s| s.to_string()).collect();
    let selected = df.select(&col_names)?;
    Ok(Dataset::new(selected))
}

/// Drop specific columns from a dataset.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `columns` - Column names to drop
///
/// # Example
/// ```ignore
/// let reduced = drop_columns(&dataset, &["temp_col", "debug_info"])?;
/// ```
pub fn drop_columns(dataset: &Dataset, columns: &[&str]) -> MungeResult<Dataset> {
    let mut df = dataset.df().clone();

    for col in columns {
        if df.column(col).is_err() {
            return Err(MungeError::ColumnNotFound(col.to_string()));
        }
        df = df.drop(col)?;
    }

    Ok(Dataset::new(df))
}

/// Rename columns in a dataset.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `renames` - Vec of (old_name, new_name) pairs
///
/// # Example
/// ```ignore
/// let renamed = rename(&dataset, &[("old_col", "new_col")])?;
/// ```
pub fn rename(dataset: &Dataset, renames: &[(&str, &str)]) -> MungeResult<Dataset> {
    let mut df = dataset.df().clone();

    for (old_name, new_name) in renames {
        if df.column(old_name).is_err() {
            return Err(MungeError::ColumnNotFound(old_name.to_string()));
        }
        // Polars rename returns &mut DataFrame, so we need to work around it
        let new_name_str: PlSmallStr = (*new_name).into();
        df.rename(old_name, new_name_str)?;
    }

    Ok(Dataset::new(df))
}

/// Arithmetic operations for mutate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl ArithOp {
    pub fn from_str(s: &str) -> MungeResult<Self> {
        match s {
            "+" | "add" => Ok(ArithOp::Add),
            "-" | "sub" => Ok(ArithOp::Sub),
            "*" | "mul" => Ok(ArithOp::Mul),
            "/" | "div" => Ok(ArithOp::Div),
            _ => Err(MungeError::InvalidOperator(s.to_string())),
        }
    }
}

/// Expression types for mutate operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MutateExpr {
    /// Constant value
    Constant(String),
    /// Copy from another column
    Copy(String),
    /// Arithmetic between two columns: (col1, op, col2)
    Arithmetic(String, ArithOp, String),
    /// Arithmetic with constant: (col, op, constant)
    ArithmeticConst(String, ArithOp, f64),
    /// Apply function to column: (function_name, column)
    Function(String, String),
}

/// A mutate operand: the column `name` as Float64. Numbers and booleans are
/// numeric, as in R arithmetic (`TRUE + 1` is 2); text is refused (R:
/// "non-numeric argument to binary operator") instead of cast to nulls. A
/// column whose cells are all null passes, since no value is lost.
fn numeric_operand(df: &DataFrame, name: &str) -> MungeResult<Column> {
    let col = df
        .column(name)
        .map_err(|_| MungeError::ColumnNotFound(name.to_string()))?;
    if !is_numeric_dtype(col.dtype(), true) && col.null_count() != col.len() {
        return Err(MungeError::TypeMismatch {
            column: name.to_string(),
            expected: super::numeric_expectation(col.dtype(), "numeric or boolean"),
            found: col.dtype().to_string(),
        });
    }
    Ok(col.cast(&DataType::Float64)?)
}

/// Create or update a column with computed values.
///
/// Arithmetic and function operands must be numeric or boolean columns: a
/// text column is an error (convert it with `cast` first).
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `new_col` - Name for the new/updated column
/// * `expr` - Expression defining the computation
///
/// # Example
/// ```ignore
/// // Copy a column
/// let ds = mutate(&dataset, "x_copy", MutateExpr::Copy("x".to_string()))?;
///
/// // Arithmetic between columns
/// let ds = mutate(&dataset, "total", MutateExpr::Arithmetic(
///     "price".to_string(), ArithOp::Mul, "quantity".to_string()
/// ))?;
///
/// // Apply function
/// let ds = mutate(&dataset, "log_x", MutateExpr::Function("log".to_string(), "x".to_string()))?;
/// ```
pub fn mutate(dataset: &Dataset, new_col: &str, expr: MutateExpr) -> MungeResult<Dataset> {
    let df = dataset.df();

    let new_series = match expr {
        MutateExpr::Constant(value) => {
            // Try to parse as f64, otherwise use string
            if let Ok(val) = value.parse::<f64>() {
                Column::new(new_col.into(), vec![val; df.height()])
            } else {
                Column::new(new_col.into(), vec![value.as_str(); df.height()])
            }
        }
        MutateExpr::Copy(col_name) => {
            let col = df.column(&col_name)?;
            col.clone().with_name(new_col.into())
        }
        MutateExpr::Arithmetic(col1, op, col2) => {
            let s1 = numeric_operand(df, &col1)?;
            let s2 = numeric_operand(df, &col2)?;
            // na-ok: numeric dtype checked above; the cast creates no nulls
            let ca1 = s1.f64()?;
            // na-ok: numeric dtype checked above; the cast creates no nulls
            let ca2 = s2.f64()?;

            let result: Float64Chunked = match op {
                ArithOp::Add => ca1 + ca2,
                ArithOp::Sub => ca1 - ca2,
                ArithOp::Mul => ca1 * ca2,
                ArithOp::Div => ca1 / ca2,
            };
            result.into_column().with_name(new_col.into())
        }
        MutateExpr::ArithmeticConst(col_name, op, constant) => {
            let s = numeric_operand(df, &col_name)?;
            // na-ok: numeric dtype checked above; the cast creates no nulls
            let ca = s.f64()?;

            let result: Float64Chunked = match op {
                ArithOp::Add => ca + constant,
                ArithOp::Sub => ca - constant,
                ArithOp::Mul => ca * constant,
                ArithOp::Div => ca / constant,
            };
            result.into_column().with_name(new_col.into())
        }
        MutateExpr::Function(func_name, col_name) => {
            let s = numeric_operand(df, &col_name)?;
            // na-ok: numeric dtype checked above; the cast creates no nulls
            let ca = s.f64()?;

            let result: Float64Chunked = match func_name.to_lowercase().as_str() {
                "log" | "ln" => ca.apply(|v| v.map(|x| x.ln())),
                "log10" => ca.apply(|v| v.map(|x| x.log10())),
                "log2" => ca.apply(|v| v.map(|x| x.log2())),
                "exp" => ca.apply(|v| v.map(|x| x.exp())),
                "sqrt" => ca.apply(|v| v.map(|x| x.sqrt())),
                "abs" => ca.apply(|v| v.map(|x| x.abs())),
                "square" => ca.apply(|v| v.map(|x| x * x)),
                "floor" => ca.apply(|v| v.map(|x| x.floor())),
                "ceil" => ca.apply(|v| v.map(|x| x.ceil())),
                "round" => ca.apply(|v| v.map(|x| x.round())),
                "sin" => ca.apply(|v| v.map(|x| x.sin())),
                "cos" => ca.apply(|v| v.map(|x| x.cos())),
                "tan" => ca.apply(|v| v.map(|x| x.tan())),
                _ => {
                    return Err(MungeError::InvalidExpression(format!(
                        "Unknown function: {}",
                        func_name
                    )));
                }
            };
            result.into_column().with_name(new_col.into())
        }
    };

    let mut new_df = df.clone();
    // Remove existing column if present, then add new one
    if new_df.column(new_col).is_ok() {
        new_df = new_df.drop(new_col)?;
    }
    new_df = new_df.with_column(new_series)?.clone();

    Ok(Dataset::new(new_df))
}

/// Sort dataset by one or more columns.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `columns` - Column names to sort by
/// * `descending` - Whether each column should be sorted descending (must match length of columns)
///
/// # Example
/// ```ignore
/// let sorted = sort(&dataset, &["category", "value"], &[false, true])?;
/// ```
pub fn sort(dataset: &Dataset, columns: &[&str], descending: &[bool]) -> MungeResult<Dataset> {
    let df = dataset.df();

    if columns.len() != descending.len() {
        return Err(MungeError::ColumnCountMismatch {
            expected: columns.len(),
            found: descending.len(),
        });
    }

    // Validate columns exist
    for col in columns {
        if df.column(col).is_err() {
            return Err(MungeError::ColumnNotFound(col.to_string()));
        }
    }

    // Convert column names to Vec<String> for Polars API
    let col_names: Vec<String> = columns.iter().map(|s| s.to_string()).collect();

    let sorted = df.sort(
        &col_names,
        SortMultipleOptions::new().with_order_descending_multi(descending.to_vec()),
    )?;
    Ok(Dataset::new(sorted))
}

/// Take the first n rows.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `n` - Number of rows to take
pub fn head(dataset: &Dataset, n: usize) -> MungeResult<Dataset> {
    let df = dataset.df().head(Some(n));
    Ok(Dataset::new(df))
}

/// Take the last n rows.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `n` - Number of rows to take
pub fn tail(dataset: &Dataset, n: usize) -> MungeResult<Dataset> {
    let df = dataset.df().tail(Some(n));
    Ok(Dataset::new(df))
}

/// Slice rows by index range.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `offset` - Starting row index
/// * `length` - Number of rows to take
pub fn slice(dataset: &Dataset, offset: i64, length: usize) -> MungeResult<Dataset> {
    let df = dataset.df().slice(offset, length);
    Ok(Dataset::new(df))
}

/// Sample random rows from the dataset.
///
/// # Arguments
/// * `dataset` - Source dataset
/// * `n` - Number of rows to sample (mutually exclusive with fraction)
/// * `fraction` - Fraction of rows to sample (mutually exclusive with n)
/// * `with_replacement` - Whether to sample with replacement
/// * `seed` - Random seed for reproducibility
pub fn sample(
    dataset: &Dataset,
    n: Option<usize>,
    fraction: Option<f64>,
    with_replacement: bool,
    seed: Option<u64>,
) -> MungeResult<Dataset> {
    let df = dataset.df();

    let sampled = if let Some(n_rows) = n {
        df.sample_n_literal(n_rows, with_replacement, false, seed)?
    } else if let Some(frac) = fraction {
        df.sample_frac(
            &Series::new("".into(), &[frac]),
            with_replacement,
            false,
            seed,
        )?
    } else {
        return Err(MungeError::InvalidExpression(
            "Must specify either n or fraction for sampling".to_string(),
        ));
    };

    Ok(Dataset::new(sampled))
}

/// A seed for a draw the caller did not seed: random on every call, so an unseeded sample is a
/// fresh one, as R's `sample` without `set.seed`.
pub fn fresh_seed() -> u64 {
    rand::random()
}

/// The row indices [`sample`] takes for `n` rows of a dataset of `height`
/// rows with `seed`, in the order it takes them:
/// `take_rows(dataset, &sample_rows(dataset.nrows(), n, r, seed)?)` is
/// `sample(dataset, Some(n), None, r, Some(seed))`. A caller that has to
/// know which rows a sample takes before the sample is built draws them
/// with this. It builds an index of all `height` rows first (4 bytes a row,
/// polars' row index type), then the `n` drawn.
///
/// # Errors
///
/// [`MungeError::InvalidExpression`] when `height` is above polars' largest
/// row index, and polars' error for `n` above `height` without replacement
/// (as [`sample`]).
pub fn sample_rows(
    height: usize,
    n: usize,
    with_replacement: bool,
    seed: u64,
) -> MungeResult<IdxCa> {
    let rows = IdxSize::try_from(height).map_err(|_| {
        MungeError::InvalidExpression(format!("cannot sample a dataset of {height} rows"))
    })?;
    let all = IdxCa::from_vec(PlSmallStr::EMPTY, (0..rows).collect());
    Ok(all.sample_n(n, with_replacement, false, Some(seed))?)
}

/// The rows `rows` of `dataset`, in that order (a row may be taken more than
/// once).
///
/// # Errors
///
/// Polars' error for a row index that `dataset` does not have.
pub fn take_rows(dataset: &Dataset, rows: &IdxCa) -> MungeResult<Dataset> {
    Ok(Dataset::new(dataset.df().take(rows)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::df;

    fn test_dataset() -> Dataset {
        let df = df! {
            "id" => [1, 2, 3, 4, 5],
            "name" => ["Alice", "Bob", "Charlie", "Diana", "Eve"],
            "age" => [25, 30, 35, 28, 22],
            "score" => [85.5, 92.0, 78.5, 88.0, 95.5],
            "active" => [true, true, false, true, false],
        }
        .unwrap();
        Dataset::new(df)
    }

    #[test]
    fn sample_rows_are_the_rows_sample_takes() {
        let part = |rows: std::ops::Range<i64>| {
            df! {
                "i" => rows.clone().collect::<Vec<_>>(),
                "s" => rows
                    .map(|i| (i % 4 != 0).then(|| format!("value {i}")))
                    .collect::<Vec<_>>(),
            }
            .unwrap()
        };
        let mut df = part(0..40);
        df.vstack_mut(&part(40..57)).unwrap();
        let ds = Dataset::new(df);
        for (n, replace) in [
            (0, true),
            (10, true),
            (200, true),
            (0, false),
            (20, false),
            (57, false),
        ] {
            for seed in [0, 1, 42, u64::MAX] {
                let want = sample(&ds, Some(n), None, replace, Some(seed)).unwrap();
                let rows = sample_rows(ds.nrows(), n, replace, seed).unwrap();
                assert_eq!(rows.len(), n);
                let got = take_rows(&ds, &rows).unwrap();
                assert!(
                    got.df().equals_missing(want.df()),
                    "n {n}, replace {replace}, seed {seed}"
                );
            }
        }
        // Without replacement, no more rows than the dataset has.
        assert!(sample_rows(57, 58, false, 1).is_err());
        assert!(sample(&ds, Some(58), None, false, Some(1)).is_err());
        assert_eq!(sample_rows(0, 5, true, 1).unwrap().len(), 0);
    }

    #[test]
    fn filter_in_keeps_the_rows_whose_value_is_listed() {
        let df = df! {
            "id" => [1, 2, 3, 4, 5, 6],
            "comment" => [Some("ok"), Some("slow"), None, Some("good service, thanks"), Some("ok"), Some("fine")],
            "n" => [1i64, 2, 3, 4, 5, 6],
        }
        .unwrap();
        let ds = Dataset::new(df);
        let ids = |d: &Dataset| -> Vec<i32> {
            d.df()
                .column("id")
                .unwrap()
                .i32()
                .unwrap()
                .into_no_null_iter()
                .collect() // na-ok: test fixture without nulls
        };
        // A listed value may hold a comma; a missing cell is in no list (R's `%in%`).
        let kept = filter_in(&ds, "comment", &["ok", "good service, thanks"], false).unwrap();
        assert_eq!(ids(&kept), vec![1, 4, 5]);
        // not_in keeps the missing cell, as `!(x %in% v)` does.
        let kept = filter_in(&ds, "comment", &["ok", "slow", "fine"], true).unwrap();
        assert_eq!(ids(&kept), vec![3, 4]);
        // Numbers parse by the column's type; a fraction matches no integer.
        let kept = filter_in(&ds, "n", &["2", "5", "6.5"], false).unwrap();
        assert_eq!(ids(&kept), vec![2, 5]);
        assert!(filter_in(&ds, "n", &["two"], false).is_err());
        assert!(filter_in(&ds, "comment", &[], false).is_err());
        assert!(filter_in(&ds, "nope", &["ok"], false).is_err());
    }

    #[test]
    fn test_filter_numeric() {
        let ds = test_dataset();
        let filtered = filter(&ds, "age", "ge", "30").unwrap();
        assert_eq!(filtered.nrows(), 2);

        let filtered = filter(&ds, "age", "lt", "25").unwrap();
        assert_eq!(filtered.nrows(), 1);
    }

    #[test]
    fn test_filter_string() {
        let ds = test_dataset();
        let filtered = filter(&ds, "name", "eq", "Alice").unwrap();
        assert_eq!(filtered.nrows(), 1);
    }

    #[test]
    fn test_filter_float() {
        let ds = test_dataset();
        let filtered = filter(&ds, "score", "gt", "90.0").unwrap();
        assert_eq!(filtered.nrows(), 2);
        // The float arm trims and refuses NaN as the integer arms do.
        assert_eq!(filter(&ds, "score", "gt", " 90.0 ").unwrap().nrows(), 2);
        for nan in ["NaN", "nan"] {
            assert!(
                matches!(
                    filter(&ds, "score", "gt", nan),
                    Err(MungeError::InvalidValue { .. })
                ),
                "{nan}"
            );
        }
    }

    #[test]
    fn test_filter_and() {
        let ds = test_dataset();
        let filtered = filter_and(&ds, &[("age", "ge", "25"), ("active", "eq", "true")]).unwrap();
        assert_eq!(filtered.nrows(), 3);
    }

    #[test]
    fn test_select() {
        let ds = test_dataset();
        let selected = select(&ds, &["id", "name"]).unwrap();
        assert_eq!(selected.ncols(), 2);
        assert!(selected.column_names().contains(&"id".to_string()));
        assert!(selected.column_names().contains(&"name".to_string()));
    }

    #[test]
    fn test_drop_columns() {
        let ds = test_dataset();
        let reduced = drop_columns(&ds, &["active", "score"]).unwrap();
        assert_eq!(reduced.ncols(), 3);
        assert!(!reduced.column_names().contains(&"active".to_string()));
    }

    #[test]
    fn test_rename() {
        let ds = test_dataset();
        let renamed = rename(&ds, &[("id", "user_id"), ("name", "user_name")]).unwrap();
        assert!(renamed.column_names().contains(&"user_id".to_string()));
        assert!(renamed.column_names().contains(&"user_name".to_string()));
        assert!(!renamed.column_names().contains(&"id".to_string()));
    }

    #[test]
    fn test_mutate_constant() {
        let ds = test_dataset();
        let mutated = mutate(&ds, "flag", MutateExpr::Constant("1".to_string())).unwrap();
        assert!(mutated.column_names().contains(&"flag".to_string()));
    }

    #[test]
    fn test_mutate_copy() {
        let ds = test_dataset();
        let mutated = mutate(&ds, "age_copy", MutateExpr::Copy("age".to_string())).unwrap();
        assert!(mutated.column_names().contains(&"age_copy".to_string()));
    }

    #[test]
    fn test_mutate_arithmetic() {
        let ds = test_dataset();
        let mutated = mutate(
            &ds,
            "age_plus_score",
            MutateExpr::Arithmetic("age".to_string(), ArithOp::Add, "score".to_string()),
        )
        .unwrap();
        assert!(
            mutated
                .column_names()
                .contains(&"age_plus_score".to_string())
        );
    }

    #[test]
    fn test_mutate_function() {
        let ds = test_dataset();
        let mutated = mutate(
            &ds,
            "log_score",
            MutateExpr::Function("log".to_string(), "score".to_string()),
        )
        .unwrap();
        assert!(mutated.column_names().contains(&"log_score".to_string()));
    }

    #[test]
    fn test_sort() {
        let ds = test_dataset();
        let sorted = sort(&ds, &["age"], &[true]).unwrap();
        let ages: Vec<i32> = sorted
            .df()
            .column("age")
            .unwrap()
            .i32()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert_eq!(ages, vec![35, 30, 28, 25, 22]);
    }

    #[test]
    fn test_head_tail() {
        let ds = test_dataset();
        let h = head(&ds, 2).unwrap();
        assert_eq!(h.nrows(), 2);

        let t = tail(&ds, 2).unwrap();
        assert_eq!(t.nrows(), 2);
    }

    #[test]
    fn test_slice() {
        let ds = test_dataset();
        let sliced = slice(&ds, 1, 2).unwrap();
        assert_eq!(sliced.nrows(), 2);
    }

    #[test]
    fn test_sample() {
        let ds = test_dataset();
        let sampled = sample(&ds, Some(2), None, false, Some(42)).unwrap();
        assert_eq!(sampled.nrows(), 2);

        let sampled = sample(&ds, None, Some(0.4), false, Some(42)).unwrap();
        assert_eq!(sampled.nrows(), 2);
    }

    /// The error text of a call that must fail (`Dataset` is not `Debug`).
    fn err_text(r: MungeResult<Dataset>) -> String {
        match r {
            Ok(_) => panic!("expected an error"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn test_mutate_refuses_text_operands() {
        // DATA-37. R: c("$5", "10", "2,000") * 2 is an error ("non-numeric argument to
        // binary operator"), as is log(c("1", "2")) ("non-numeric argument to mathematical
        // function"); the non-strict cast made the text null instead.
        let ds = Dataset::new(df!("p" => ["$5", "10", "2,000"], "q" => [6.0, 3.0, 1.5]).unwrap());
        let e = err_text(mutate(
            &ds,
            "pq",
            MutateExpr::Arithmetic("p".into(), ArithOp::Mul, "q".into()),
        ));
        assert!(e.contains("'p'") && e.contains("numeric"), "{e}");
        let e = err_text(mutate(
            &ds,
            "qp",
            MutateExpr::Arithmetic("q".into(), ArithOp::Mul, "p".into()),
        ));
        assert!(e.contains("'p'") && e.contains("numeric"), "{e}");
        assert!(
            mutate(
                &ds,
                "p2",
                MutateExpr::ArithmeticConst("p".into(), ArithOp::Mul, 2.0)
            )
            .is_err()
        );
        assert!(mutate(&ds, "lp", MutateExpr::Function("log".into(), "p".into())).is_err());
        assert!(matches!(
            mutate(&ds, "z", MutateExpr::Function("log".into(), "nope".into())),
            Err(MungeError::ColumnNotFound(_))
        ));
    }

    #[test]
    fn test_mutate_accepts_integer_and_boolean_operands() {
        // Regression guard (passes before and after): R c(TRUE, FALSE, NA) + 1 = 2 1 NA.
        let ds =
            Dataset::new(df!("b" => [Some(true), Some(false), None], "k" => [1i64, 1, 1]).unwrap());
        let out = mutate(
            &ds,
            "s",
            MutateExpr::Arithmetic("b".into(), ArithOp::Add, "k".into()),
        )
        .unwrap();
        assert_eq!(
            out.df()
                .column("s")
                .unwrap()
                .f64()
                .unwrap()
                .into_iter()
                .collect::<Vec<_>>(),
            vec![Some(2.0), Some(1.0), None]
        );
    }

    #[test]
    fn test_filter_float32_column() {
        // Incidental: the Float32 arm called .f64() on a Float32 column and errored.
        let ds = Dataset::new(df!("v" => [1.5f32, 2.5, 3.5]).unwrap());
        assert_eq!(filter(&ds, "v", "gt", "2.0").unwrap().nrows(), 2);
    }

    #[test]
    fn test_validate_filter_integer_with_nulls() {
        use p2a_validation::{Check, Tol};
        // case data_munging_filter: dplyr::filter drops rows whose condition is NA (Int64 and Float64 with NA)
        let (case, ds) = crate::test_support::load_case("data_munging_filter");
        let ids = |d: &Dataset| -> Vec<f64> {
            d.df()
                .column("id")
                .unwrap()
                .cast(&DataType::Float64)
                .unwrap()
                .f64()
                .unwrap()
                .into_iter()
                .map(Option::unwrap)
                .collect()
        };
        Check::new(&case)
            .vector(
                "ids_x_ge_5",
                &ids(&filter(&ds, "x", "ge", "5").unwrap()),
                Tol::exact(),
            )
            .vector(
                "ids_y_lt_9",
                &ids(&filter(&ds, "y", "lt", "9").unwrap()),
                Tol::exact(),
            )
            .finish();
    }

    fn ids(ds: &Dataset) -> Vec<i64> {
        ds.df()
            .column("id")
            .unwrap()
            .cast(&DataType::Int64)
            .unwrap()
            .i64()
            .unwrap()
            .into_no_null_iter()
            .collect()
    }

    #[test]
    fn filter_compares_unsigned_fractional_and_r_logical_values() {
        // value_counts' count column is UInt32
        let counts = crate::data::munging::value_counts(
            &Dataset::new(df!("g" => ["a", "b", "a", "c", "a", "b"]).unwrap()),
            "g",
        )
        .unwrap();
        assert_eq!(filter(&counts, "count", "gt", "1").unwrap().nrows(), 2);
        let df = df!(
            "id" => [1i64, 2, 3, 4],
            "x" => [1i64, 2, 3, 4],
            "b" => [true, false, true, false],
        )
        .unwrap();
        for dt in [DataType::UInt8, DataType::UInt16, DataType::UInt32] {
            let mut d = df.clone();
            let u = d
                .column("x")
                .unwrap()
                .cast(&dt)
                .unwrap()
                .with_name("u".into());
            d.with_column(u).unwrap();
            let out = filter(&Dataset::new(d), "u", "ge", "3").unwrap();
            assert_eq!(ids(&out), [3, 4], "{dt}");
        }
        // dplyr::filter(x > 2.5) on an integer column
        let ds = Dataset::new(df.clone());
        assert_eq!(ids(&filter(&ds, "x", "gt", "2.5").unwrap()), [3, 4]);
        assert_eq!(filter(&ds, "x", "eq", "2.5").unwrap().nrows(), 0);
        assert_eq!(ids(&filter(&ds, "x", "le", "2.0").unwrap()), [1, 2]);
        // above 2^53, digits compare exactly as i64
        let big = Dataset::new(
            df!("id" => [1i64, 2], "x" => [9_007_199_254_740_993i64, 9_007_199_254_740_992])
                .unwrap(),
        );
        assert_eq!(
            ids(&filter(&big, "x", "eq", "9007199254740993").unwrap()),
            [1]
        );
        // R's as.logical
        for t in ["TRUE", "True", "true", "T"] {
            assert_eq!(ids(&filter(&ds, "b", "eq", t).unwrap()), [1, 3], "{t}");
        }
        for f in ["FALSE", "False", "false", "F"] {
            assert_eq!(ids(&filter(&ds, "b", "eq", f).unwrap()), [2, 4], "{f}");
        }
        assert!(matches!(
            filter(&ds, "b", "eq", "yes"),
            Err(MungeError::InvalidValue { .. })
        ));
        // the operator list is the parser's
        let msg = filter(&ds, "x", "in", "1").err().unwrap().to_string();
        let names = [
            "eq",
            "ne",
            "gt",
            "ge",
            "lt",
            "le",
            "contains",
            "not_contains",
            "starts_with",
            "ends_with",
            "regex",
            "not_regex",
        ];
        for op in names {
            assert!(msg.contains(op), "{msg}");
        }
        assert_eq!(FilterOp::NAMES, names);
        assert!(!msg.contains("not_in") && !msg.contains(" in,"), "{msg}");
        // a string operator on a number is a type error
        assert!(matches!(
            filter(&ds, "x", "contains", "1"),
            Err(MungeError::TypeMismatch { .. })
        ));
    }
}
