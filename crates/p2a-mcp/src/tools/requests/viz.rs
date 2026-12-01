//! Request types for visualization tools.

use schemars::JsonSchema;
use serde::Deserialize;

// ============================================================================
// Static Chart Requests (PNG output)
// ============================================================================

/// Request to generate a histogram.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistogramRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Column name to plot
    #[schemars(description = "Name of the numeric column to create histogram from.")]
    pub column: String,

    /// Number of bins (optional, auto-calculated if not specified)
    #[schemars(
        description = "Number of bins (at least 1). Default R's nclass.Sturges: ceiling(log2(n) + 1)."
    )]
    pub bins: Option<usize>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate a scatter plot.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScatterPlotRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// X-axis column name
    #[schemars(description = "Name of the column for X-axis values.")]
    pub x_column: String,

    /// Y-axis column name
    #[schemars(description = "Name of the column for Y-axis values.")]
    pub y_column: String,

    /// Column whose values colour the points (optional)
    #[schemars(
        description = "Optional column whose values get their own colour and marker shape (at most 12), such as a treatment indicator or a region."
    )]
    pub group_column: Option<String>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate a line chart.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineChartRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// X-axis column name
    #[schemars(
        description = "Name of the column for X-axis values: numeric, or dates (date columns or text such as 1949-01)."
    )]
    pub x_column: String,

    /// Y-axis column names (one or more series)
    #[schemars(
        description = "Names of the columns to plot as lines (can be multiple for multi-series)."
    )]
    pub y_columns: Vec<String>,

    /// Column that splits the rows into one line each (optional)
    #[schemars(
        description = "Optional column whose values get one line each (at most 12): the unit column of panel data, such as firm or country."
    )]
    pub group_column: Option<String>,

    /// Lower edge of a shaded band (optional)
    #[schemars(
        description = "Optional column with the lower edge of a shaded band (with upper_column), e.g. lower_95 of a saved forecast."
    )]
    pub lower_column: Option<String>,

    /// Upper edge of a shaded band (optional)
    #[schemars(
        description = "Optional column with the upper edge of a shaded band (with lower_column), e.g. upper_95 of a saved forecast."
    )]
    pub upper_column: Option<String>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate a box plot.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BoxPlotRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Column names to include in box plot
    #[schemars(
        description = "Names of numeric columns to create box plots for; exactly one with group_column."
    )]
    pub columns: Vec<String>,

    /// Column that splits the values into one box per group (optional)
    #[schemars(
        description = "Optional column whose values get one box each for the single column in columns (R's boxplot(y ~ group)), at most 30 groups, in R factor order: numbers numerically, text alphabetically."
    )]
    pub group_column: Option<String>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate a correlation heatmap.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeatmapRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Column names to include (optional, uses all numeric if not specified)
    #[schemars(
        description = "Names of numeric (integer or float) columns to correlate and draw; an unknown or non-numeric name is refused. If not specified, uses all numeric columns. At most 127 fit the image."
    )]
    pub columns: Option<Vec<String>>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the heatmap.")]
    pub title: Option<String>,
}

// ============================================================================
// Interactive Chart Requests (HTML/Plotly output)
// ============================================================================

/// Request to generate an interactive scatter plot (HTML/Plotly output).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScatterInteractiveRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// X-axis column name
    #[schemars(description = "Name of the column for X-axis values.")]
    pub x_column: String,

    /// Y-axis column name
    #[schemars(description = "Name of the column for Y-axis values.")]
    pub y_column: String,

    /// Group column for separate traces (optional)
    #[schemars(
        description = "Optional column for grouping data points into separate traces with different colors, in factor order (numbers numerically, text in C order); a missing group is shown as \"NA\", last."
    )]
    pub group_column: Option<String>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate an interactive histogram (HTML/Plotly output).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistogramInteractiveRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Column name to plot
    #[schemars(description = "Name of the numeric column to create histogram from.")]
    pub column: String,

    /// Group column for separate traces (optional)
    #[schemars(
        description = "Optional column for grouping data into separate overlaid histograms, in factor order; a missing group is shown as \"NA\", last."
    )]
    pub group_column: Option<String>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate an interactive line chart (HTML/Plotly output).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineInteractiveRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// X-axis column name
    #[schemars(
        description = "Name of the column for X-axis values: numeric, or dates (date columns or text such as 1949-01)."
    )]
    pub x_column: String,

    /// Y-axis column name
    #[schemars(description = "Name of the column for Y-axis values.")]
    pub y_column: String,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

// ============================================================================
// Specialized Chart Requests
// ============================================================================

/// Request to generate an event study plot.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventStudyRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Column name for time/period relative to treatment
    #[schemars(
        description = "Column with time periods relative to treatment (e.g., -3, -2, -1, 0, 1, 2, 3)."
    )]
    pub time_column: String,

    /// Column name for point estimates
    #[schemars(description = "Column with coefficient estimates at each time period.")]
    pub estimate_column: String,

    /// Column name for lower confidence interval bound
    #[schemars(description = "Column with lower bound of confidence interval.")]
    pub ci_lower_column: String,

    /// Column name for upper confidence interval bound
    #[schemars(description = "Column with upper bound of confidence interval.")]
    pub ci_upper_column: String,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate a coefficient plot.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoefficientPlotRequest {
    /// Name/ID of the dataset
    #[schemars(
        description = "Name or ID of a dataset holding one row per coefficient, such as the table regression_ols saves (named in its reply)."
    )]
    pub dataset: String,

    /// Column name for variable/coefficient names
    #[schemars(
        description = "Column with variable names or coefficient labels (default 'term', as in a saved coefficient table)."
    )]
    pub name_column: Option<String>,

    /// Column name for coefficient estimates
    #[schemars(description = "Column with coefficient point estimates (default 'estimate').")]
    pub estimate_column: Option<String>,

    /// Column name for lower confidence interval bound
    #[schemars(
        description = "Column with lower bound of confidence interval (default 'ci_lower')."
    )]
    pub ci_lower_column: Option<String>,

    /// Column name for upper confidence interval bound
    #[schemars(
        description = "Column with upper bound of confidence interval (default 'ci_upper')."
    )]
    pub ci_upper_column: Option<String>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,

    /// Horizontal orientation (optional, default: true)
    #[schemars(
        description = "If true, draw horizontal error bars (default). If false, draw vertical."
    )]
    pub horizontal: Option<bool>,
}

/// Request to generate a balance (love) plot.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BalancePlotRequest {
    /// Name/ID of the balance table
    #[schemars(
        description = "Name of the balance table propensity_matching saved (named in its reply, '<matched sample>_balance')."
    )]
    pub dataset: String,

    /// Balance threshold (optional, default 0.1)
    #[schemars(
        description = "Threshold for the absolute standardized mean difference, drawn as dashed lines at plus and minus its value (default 0.1)."
    )]
    pub threshold: Option<f64>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate an IRF (Impulse Response Function) plot.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IrfPlotRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Column name for time horizon
    #[schemars(description = "Column with time horizon (0, 1, 2, ...).")]
    pub horizon_column: String,

    /// Column name for response values
    #[schemars(description = "Column with impulse response values.")]
    pub response_column: String,

    /// Column name for lower confidence interval bound (optional)
    #[schemars(description = "Optional column with lower bound of confidence interval.")]
    pub ci_lower_column: Option<String>,

    /// Column name for upper confidence interval bound (optional)
    #[schemars(description = "Optional column with upper bound of confidence interval.")]
    pub ci_upper_column: Option<String>,

    /// Label for the shock (optional)
    #[schemars(description = "Optional label for the shock variable.")]
    pub shock_label: Option<String>,

    /// Label for the response (optional)
    #[schemars(description = "Optional label for the response variable.")]
    pub response_label: Option<String>,

    /// Chart title (optional)
    #[schemars(description = "Optional title for the chart.")]
    pub title: Option<String>,
}

/// Request to generate residual diagnostic plots.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResidualDiagnosticsRequest {
    /// Name/ID of the dataset
    #[schemars(
        description = "Name or ID of a previously loaded dataset containing regression results."
    )]
    pub dataset: String,

    /// Column name for fitted/predicted values
    #[schemars(description = "Column with fitted (predicted) values from regression.")]
    pub fitted_column: String,

    /// Column name for residual values
    #[schemars(description = "Column with residual values (observed - fitted).")]
    pub residuals_column: String,

    /// Column name for leverage (hat) values (optional)
    #[schemars(
        description = "Optional column with the model's hat values (R: hatvalues(model)). Without it, the hat values of a regression on one predictor are used, which is exact only for such a model."
    )]
    pub leverage_column: Option<String>,
}

/// Request to visualize hierarchical clustering results as a dendrogram.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DendrogramRequest {
    /// Linkage matrix from hierarchical clustering (JSON array of arrays)
    #[schemars(
        description = "One [cluster1, cluster2, height, size] row per merge (scipy linkage format, 0-based ids: samples 0..n-1, row i creates cluster n + i)."
    )]
    pub linkage_matrix: Vec<Vec<f64>>,

    /// Optional labels for leaf nodes
    #[schemars(
        description = "One label per sample (rows + 1), in sample order. Default: the sample indices."
    )]
    pub labels: Option<Vec<String>>,

    /// Chart width
    #[schemars(description = "Width of the chart in pixels (default: 800).")]
    pub width: Option<u32>,

    /// Chart height
    #[schemars(description = "Height of the chart in pixels (default: 600).")]
    pub height: Option<u32>,

    /// Chart title
    #[schemars(description = "Title for the dendrogram (default: 'Dendrogram').")]
    pub title: Option<String>,
}
