//! Causal inference tools handlers.
//!
//! This module provides MCP tool handlers for causal inference:
//! - IV methods (GMM-IV, 2SLS, first-stage, Sargan, MTE, Balke-Pearl bounds)
//! - Difference-in-Differences (DiD, staggered DiD, Bacon decomposition, ETWFE)
//! - Treatment effects (IPW, AIPW, DoubleML, CBPS, WeightIt, entropy balance, SBW, TWANG)
//! - Propensity score matching (MatchIt)
//! - TMLE family (TMLE, C-TMLE, LTMLE)
//! - Standardization and G-formula
//! - Mediation analysis
//! - Synthetic control (classic, gsynth, SCPI)
//! - Regression discontinuity (sharp, fuzzy, multi-cutoff)

use rmcp::{
    ErrorData as McpError, handler::server::wrapper::Parameters, model::*, tool, tool_router,
};

/// Maximum number of elements allowed in a single matrix allocation.
/// Prevents denial-of-service via extremely large dimension inputs.
const MAX_MATRIX_ELEMENTS: usize = 10_000_000;

/// Maximum number of time points allowed for longitudinal methods.
const MAX_TIME_POINTS: usize = 1_000;

/// gsynth replicates when the bootstrap is on and `bootstrap_reps` is unset: gsynth's `nboots`.
const GSYNTH_DEFAULT_BOOTSTRAP: usize = 200;

/// Bins listed in rd_plot's reply; the rest are counted.
const RD_PLOT_BINS_LISTED: usize = 80;

use crate::server::AnalyticsServer;
use crate::tools::common::{option_message, parse_choice};
use crate::tools::requests::causal::{
    BPBoundsRequest, BaconDecompRequest, CTmleRequest, CbpsRequest, DiDRequest, DoubleMLRequest,
    DoublyRobustRequest, EValueRequest, EntropyBalanceRequest, EtwfeRequest, FirstStageRequest,
    FuzzyRdRequest, GFormulaRequest, GeneralGmmIvRequest, GsynthRequest, IV2SLSRequest,
    IVMTERequest, IpwRequest, LtmleRequest, MarginalEffectsRequest, MatchItRequest,
    MediationRequest, NaturalEffectsRequest, RdBandwidthRequest, RdDensityRequest,
    RdEstimateRequest, RdMultiRequest, RdPlotRequest, SBWRequest, SarganTestRequest, ScpiRequest,
    SensemakrRequest, StaggeredDiDRequest, StdRegRequest, SyntheticControlRequest, TmleRequest,
    TwangRequest, WeightItRequest,
};

use crate::tools::common::{chart_content, parse_option};
use p2a_core::econometrics::rd::rd_bandwidth_with;
use p2a_core::econometrics::rddensity::{
    DensityBwSelect, DensityKernel, DensityVce, RdDensityConfig, run_rd_density,
};
use p2a_core::econometrics::rdplot::{RdPlotConfig, run_rd_plot};
use p2a_core::econometrics::staggered_did::BasePeriodType;
use p2a_core::linalg::design::DesignMatrix;
use p2a_core::options::Choices;
use p2a_core::regression::HacKernel;
use p2a_core::regression::ModelType as MarginalModel;
use p2a_core::visualization::{ChartConfig, rd_plot_chart};
use p2a_core::{
    AttEstimationMethod, BPBoundsConfig, BandwidthMethod, CTmleConfig, CTmleQModel, CbpsConfig,
    CbpsMethod, ComparisonGroup, ControlGroup as EtwfeControlGroup, DRMethod, DistanceMethod,
    DoublyRobustConfig, EffectEstimationMethod, EffectScale, Estimand, EtwfeConfig, GFormulaConfig,
    GFormulaData, GFormulaIntervention, GFormulaOutcomeType, GModel, GeneralGmmConfig,
    GeneralGmmResult, GmmMethod, GmmVcov, GsynthConfig, GsynthEstimator, GsynthForce, IVMTEConfig,
    IpwConfig, KernelType, MatchMethod, MatchResult, MedflexConfig, MedflexResult, MediationConfig,
    PoolingWeights, PredictorSpec, PropensityModel, QModel, RdConfig, RdMultiBandwidth,
    RdMultiConfig, RdMultiResult, SBWConfig, SBWEstimand, SCPIConfig, SCPIConstraint, SEMethod,
    SelectionOrder, StaggeredDidConfig, StdRegConfig, StdRegEstimand, StdRegModel, StopMethod,
    StoppingRule, SynthConfig, TimeAggregation, TmleConfig, TwangConfig, TwangEstimand,
    VOptimization, VarianceMethod, VceType, WeightEstimand, WeightItConfig, WeightMethod,
    bacon_decomp, ctmle,
    diagnostics::{
        did_diagnostics, ipw_diagnostics, iv_diagnostics, matching_diagnostics, rd_diagnostics,
        staggered_did_diagnostics,
    },
    match_it, run_bp_bounds, run_cbps, run_did, run_doubly_robust, run_etwfe,
    run_first_stage_diagnostics, run_fuzzy_rd, run_gformula, run_gmm_iv, run_gsynth,
    run_ipw_treatment, run_iv2sls, run_ivmte, run_medflex_dataset, run_mediation_analysis, run_rd,
    run_rd_multi_dataset, run_scpi, run_staggered_did, run_stdreg, run_synthetic_control, run_tmle,
    run_twang, sargan_test, sbw, tmle, weightit,
};

/// An RD option (`vce`, `kernel`, `bwselect`) by name, `default` when it is absent, or the
/// message for a name the core refused: the core message alone, which names the parameter
/// and the valid values.
fn rd_option<T>(
    name: Option<&str>,
    default: T,
    parse: fn(&str) -> p2a_core::EconResult<T>,
) -> Result<T, String> {
    match name {
        None => Ok(default),
        Some(s) => parse(s).map_err(|e| match e {
            p2a_core::EconError::InvalidSpecification { message } => message,
            other => other.to_string(),
        }),
    }
}

/// Unwraps a `Result<T, String>`, or returns the message as a tool error from the handler.
macro_rules! tool_try {
    ($e:expr) => {
        match $e {
            Ok(v) => v,
            Err(msg) => return Ok(CallToolResult::error(vec![Content::text(msg)])),
        }
    };
}

/// For a logit or probit fit, the average change in the predicted probability when each 0/1
/// regressor goes from 0 to 1 (`marginaleffects::avg_comparisons`), as text to append to the
/// marginal-effects table; empty when no regressor is 0/1. The table's AME of a 0/1 regressor
/// is the average slope dP/dx, which is not the effect of switching it on.
fn binary_changes(
    dataset: &p2a_core::data::Dataset,
    result: &p2a_core::regression::MarginalEffectsResult,
    y: &str,
    x: &[&str],
) -> Result<String, p2a_core::errors::EconError> {
    use p2a_core::data::columns::{ColumnRequest, NaPolicy};
    use p2a_core::traits::estimator::z_critical;

    // The rows the model used: complete in the outcome and every regressor.
    let cols = ColumnRequest::new(dataset.df())
        .numeric(y)
        .numerics(x)
        .na(NaPolicy::Omit)
        .extract()?;
    let binary: Vec<&str> = x
        .iter()
        .copied()
        .filter(|c| {
            let v = cols.numeric(c);
            v.iter().all(|&a| a == 0.0 || a == 1.0) && v.contains(&0.0) && v.contains(&1.0)
        })
        .collect();
    if binary.is_empty() {
        return Ok(String::new());
    }
    let z = z_critical(0.95)?;
    let mut out = String::from(
        "\n\n0/1 regressors: the AME above is the average slope dP/dx, not the effect of \
         switching the variable on. The average change in P(y = 1) from 0 to 1, the other \
         regressors as observed (marginaleffects::avg_comparisons):",
    );
    for c in binary {
        // An aliased regressor has no coefficient and no change; the table already says so.
        let Ok(r) = p2a_core::regression::contrasts(dataset, result, c, &[0.0, 1.0]) else {
            continue;
        };
        let e = &r.contrasts[0];
        out.push_str(&format!(
            "\n  {c}: {:.4} (SE {:.4}, z = {:.2}, p = {:.4}, 95% CI [{:.4}, {:.4}])",
            e.estimate,
            e.std_error,
            e.z_value,
            e.p_value,
            e.estimate - z * e.std_error,
            e.estimate + z * e.std_error,
        ));
    }
    Ok(out)
}

/// The models marginal_effects fits.
static MARGINAL_MODEL: Choices<MarginalModel> = Choices {
    option: "model",
    values: &[
        (&["ols", "linear", "lm"], MarginalModel::Ols),
        (&["logit", "logistic"], MarginalModel::Logit),
        (&["probit"], MarginalModel::Probit),
    ],
};

/// The effect measures the E-value takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffectMeasure {
    Rr,
    Or,
    Hr,
    Smd,
    Rd,
}

static EFFECT_MEASURE: Choices<EffectMeasure> = Choices {
    option: "effect_type",
    values: &[
        (
            &["rr", "risk_ratio", "riskratio", "relative_risk"],
            EffectMeasure::Rr,
        ),
        (&["or", "odds_ratio", "oddsratio"], EffectMeasure::Or),
        (&["hr", "hazard_ratio", "hazardratio"], EffectMeasure::Hr),
        (
            &[
                "smd",
                "standardized_mean_difference",
                "standardised_mean_difference",
            ],
            EffectMeasure::Smd,
        ),
        (
            &["rd", "risk_difference", "riskdifference"],
            EffectMeasure::Rd,
        ),
    ],
};

/// The regime an LTMLE estimate is contrasted with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContrastKind {
    Never,
    Always,
    Dynamic,
    None,
}

static LTMLE_CONTRAST: Choices<ContrastKind> = Choices {
    option: "contrast",
    values: &[
        (
            &["never", "never_treat", "control", "untreated"],
            ContrastKind::Never,
        ),
        (
            &["always", "always_treat", "treat", "treated"],
            ContrastKind::Always,
        ),
        (
            &["dynamic", "rule", "threshold_rule"],
            ContrastKind::Dynamic,
        ),
        (&["none", "no_contrast"], ContrastKind::None),
    ],
};

/// The matched sample as MatchIt::match.data builds it: the units with positive weight, in data
/// order, with `distance` (the propensity score, when one was used), `weights` and `subclass`
/// (null for units outside every subclass) appended.
fn matched_sample(
    dataset: &p2a_core::data::Dataset,
    result: &MatchResult,
) -> Result<p2a_core::data::Dataset, String> {
    use p2a_core::polars::prelude::{BooleanChunked, Column, IntoColumn, NamedFrom, Series};
    let df = dataset.df();
    let n = df.height();
    if result.weights.len() != n || result.subclass.len() != n {
        return Err(format!(
            "the matching result has {} weights and {} subclass labels for {n} rows",
            result.weights.len(),
            result.subclass.len()
        ));
    }
    // A score vector of another length cannot be aligned with the rows: refused, never dropped.
    let ps = match result.propensity_scores.as_ref() {
        Some(p) if p.len() != n => {
            return Err(format!(
                "the matching result has {} propensity scores for {n} rows",
                p.len()
            ));
        }
        p => p,
    };
    let mut added: Vec<&str> = Vec::new();
    if ps.is_some() {
        added.push("distance");
    }
    added.extend(["weights", "subclass"]);
    let names = df.get_column_names();
    for c in &added {
        if names.iter().any(|x| x.as_str() == *c) {
            return Err(format!(
                "the dataset already has a column '{c}'; MatchIt::match.data adds distance, weights and subclass. Rename it first"
            ));
        }
    }
    let mut out = df.clone();
    let mut columns: Vec<Column> = Vec::new();
    if let Some(p) = ps {
        columns.push(Series::new("distance".into(), p.as_slice()).into_column());
    }
    columns.push(Series::new("weights".into(), result.weights.as_slice()).into_column());
    let sub: Vec<Option<i64>> = result
        .subclass
        .iter()
        .map(|s| s.map(|v| v as i64))
        .collect();
    columns.push(Series::new("subclass".into(), sub).into_column());
    for c in columns {
        out.with_column(c).map_err(|e| e.to_string())?;
    }
    let keep: BooleanChunked = result.weights.iter().map(|w| *w > 0.0).collect();
    let out = out.filter(&keep).map_err(|e| e.to_string())?;
    Ok(p2a_core::data::Dataset::new(out))
}

impl AnalyticsServer {}

// Helper function for formatting diagnostic warnings
fn format_diagnostic_warnings(report: &p2a_core::diagnostics::IdentificationReport) -> String {
    let mut output = String::new();
    if !report.warnings.is_empty() {
        output.push_str("\n\n=== IDENTIFICATION DIAGNOSTICS ===\n");
        for warning in &report.warnings {
            let severity_str = match warning.severity {
                p2a_core::diagnostics::WarningSeverity::Critical => "[CRITICAL]",
                p2a_core::diagnostics::WarningSeverity::Warning => "[WARNING]",
                p2a_core::diagnostics::WarningSeverity::Caution => "[CAUTION]",
                p2a_core::diagnostics::WarningSeverity::Info => "[INFO]",
            };
            output.push_str(&format!("{} {}\n", severity_str, warning.message));
            if !warning.remediation.is_empty() {
                output.push_str(&format!(
                    "  Remediation: {}\n",
                    warning.remediation.join("; ")
                ));
            }
        }
    }
    output
}

/// Columns of the balance table `propensity_matching` saves, in order.
pub(crate) const BALANCE_TABLE_COLUMNS: [&str; 7] = [
    "covariate",
    "smd_before",
    "smd_after",
    "var_ratio_before",
    "var_ratio_after",
    "ecdf_max_before",
    "ecdf_max_after",
];

/// Whether `ds` is a balance table as `propensity_matching` saves it (exactly its columns).
pub(crate) fn is_balance_table(ds: &p2a_core::Dataset) -> bool {
    let names = ds.df().get_column_names();
    names.len() == BALANCE_TABLE_COLUMNS.len()
        && names
            .iter()
            .zip(BALANCE_TABLE_COLUMNS)
            .all(|(n, want)| n.as_str() == want)
}

/// The balance before and after matching, one row per covariate as printed (level
/// indicators included); a statistic that does not exist (a binary covariate's variance
/// ratio) stays NaN.
pub(crate) fn balance_table(result: &MatchResult) -> Result<p2a_core::Dataset, String> {
    use p2a_core::polars::prelude::{DataFrame, NamedFrom, Series};
    let before = &result.balance_before.covariates;
    let after = &result.balance_after.covariates;
    if before.len() != after.len() || before.iter().zip(after).any(|(b, a)| b.name != a.name) {
        return Err("the balance tables before and after matching differ in covariates".into());
    }
    let col = |name: &str, v: Vec<f64>| Series::new(name.into(), v).into();
    let df = DataFrame::new(vec![
        Series::new(
            "covariate".into(),
            before.iter().map(|b| b.name.clone()).collect::<Vec<_>>(),
        )
        .into(),
        col("smd_before", before.iter().map(|b| b.std_diff).collect()),
        col("smd_after", after.iter().map(|b| b.std_diff).collect()),
        col(
            "var_ratio_before",
            before.iter().map(|b| b.var_ratio).collect(),
        ),
        col(
            "var_ratio_after",
            after.iter().map(|b| b.var_ratio).collect(),
        ),
        col(
            "ecdf_max_before",
            before.iter().map(|b| b.ecdf_max).collect(),
        ),
        col("ecdf_max_after", after.iter().map(|b| b.ecdf_max).collect()),
    ])
    .map_err(|e| e.to_string())?;
    Ok(p2a_core::Dataset::new(df))
}

/// The matching reply's line naming the call that plots the saved balance table, or, when
/// the chat does not offer viz_balance (`plot` false), the call that shows its `rows` rows.
pub(crate) fn balance_call_line(table: &str, rows: usize, plot: bool) -> String {
    if plot {
        format!(
            "Balance table saved as '{table}'. To show the balance as a plot, run \
             viz_balance(dataset = '{table}'), which draws each covariate's standardized mean \
             difference before and after matching."
        )
    } else {
        format!(
            "Balance table saved as '{table}'. To show the balance, run \
             head_dataset(dataset = '{table}', n = {rows}): each covariate's standardized mean \
             difference before (smd_before) and after (smd_after) matching."
        )
    }
}

/// The matching reply's last line: the call that estimates the effect on the matched sample.
pub(crate) fn effect_call_line(name: &str, treatment: &str) -> String {
    format!(
        "Matching does not estimate the effect. When the question asks for it, run next: \
         regression_ols(dataset = '{name}', y = <outcome>, x = ['{treatment}'], weights = \
         'weights'); the coefficient of {treatment} is the effect on the treated (unweighted \
         estimates are wrong whenever the matching weights differ)."
    )
}

#[tool_router(router = causal_router, vis = "pub")]
impl AnalyticsServer {
    /// Run IV/2SLS regression.
    #[tool(
        description = "Run Instrumental Variables (2SLS) regression. Use when an explanatory variable is endogenous (correlated with the error term). Requires valid instruments. Includes first-stage diagnostics: the partial F of the excluded instruments (the HC1 Wald F with robust = true, the default) and instrument strength. Prefer this over iv_first_stage for a complete IV analysis."
    )]
    pub async fn iv_2sls(
        &self,
        Parameters(request): Parameters<IV2SLSRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let robust = request.robust.unwrap_or(true);
        let x_exog_refs: Vec<&str> = request.x_exog.iter().map(|s| s.as_str()).collect();
        let x_endog_refs: Vec<&str> = request.x_endog.iter().map(|s| s.as_str()).collect();
        let instruments_refs: Vec<&str> = request.instruments.iter().map(|s| s.as_str()).collect();

        let result = match run_iv2sls(
            dataset,
            &request.y,
            &x_exog_refs,
            &x_endog_refs,
            &instruments_refs,
            robust,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "IV/2SLS estimation failed: {}",
                    e
                ))]));
            }
        };

        // Run identification diagnostics
        let mut output = result.to_string();
        if let Ok(diag_report) = iv_diagnostics(dataset, &result) {
            output.push_str(&format_diagnostic_warnings(&diag_report));
        }

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// Run first-stage diagnostics for IV/2SLS.
    #[tool(
        description = "Run ONLY first-stage diagnostics to test instrument strength. Reports the partial F of the excluded instruments (F > 10 suggests strong instruments), R-squared, and coefficient estimates. Note: iv_2sls already includes first-stage results — use this only when you need first-stage diagnostics without the full 2SLS estimation."
    )]
    pub async fn iv_first_stage(
        &self,
        Parameters(request): Parameters<FirstStageRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let instruments: Vec<&str> = request.instruments.iter().map(|s| s.as_str()).collect();
        let controls: Option<Vec<&str>> = request
            .controls
            .as_ref()
            .map(|c| c.iter().map(|s| s.as_str()).collect());

        let result = match run_first_stage_diagnostics(
            dataset,
            &request.endogenous_var,
            &instruments,
            controls.as_deref(),
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "First-stage diagnostics failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Sargan test of overidentifying restrictions for IV/2SLS.
    #[tool(
        description = "Run Sargan test of overidentifying restrictions for IV/2SLS. Tests whether instruments are valid (uncorrelated with error term). H0: instruments are valid. Rejection suggests at least one invalid instrument. Requires more instruments than endogenous variables."
    )]
    pub async fn iv_sargan_test(
        &self,
        Parameters(request): Parameters<SarganTestRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let x_exog: Vec<&str> = request.x_exog.iter().map(|s| s.as_str()).collect();
        let x_endog: Vec<&str> = request.x_endog.iter().map(|s| s.as_str()).collect();
        let instruments: Vec<&str> = request.instruments.iter().map(|s| s.as_str()).collect();

        let result = match sargan_test(dataset, &request.y, &x_exog, &x_endog, &instruments) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Sargan test failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Compute Balke-Pearl bounds on the Average Causal Effect (ACE).
    #[tool(
        description = "Compute Balke-Pearl bounds for nonparametric IV analysis. Provides sharp bounds on the Average Causal Effect (ACE) without parametric assumptions. All three variables (instrument Z, treatment D, outcome Y) must be binary (0/1). Returns bounds with optional bootstrap confidence intervals. Also reports the Wald (standard IV) estimate for comparison. Use monotonicity=true if you can assume no defiers (instrument only affects treatment in one direction)."
    )]
    pub async fn bp_bounds(
        &self,
        Parameters(request): Parameters<BPBoundsRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::linalg::design::DesignMatrix;

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        // Extract instrument variable (Z)
        let z = match DesignMatrix::extract_column(dataset.df(), &request.instrument) {
            Ok(col) => col,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Failed to extract instrument variable '{}': {:?}",
                    request.instrument, e
                ))]));
            }
        };

        // Extract treatment variable (D)
        let d = match DesignMatrix::extract_column(dataset.df(), &request.treatment) {
            Ok(col) => col,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Failed to extract treatment variable '{}': {:?}",
                    request.treatment, e
                ))]));
            }
        };

        // Extract outcome variable (Y)
        let y = match DesignMatrix::extract_column(dataset.df(), &request.outcome) {
            Ok(col) => col,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Failed to extract outcome variable '{}': {:?}",
                    request.outcome, e
                ))]));
            }
        };

        // Convert confidence level to alpha
        let alpha = 1.0 - request.confidence_level.unwrap_or(0.95);

        // Build config
        let mut config = BPBoundsConfig::default();
        config.monotonicity = request.monotonicity.unwrap_or(false);
        config.bootstrap_ci = request.bootstrap_ci.unwrap_or(true);
        config.n_bootstrap = request.n_bootstrap.unwrap_or(1000);
        config.alpha = alpha;
        config.seed = request.seed;

        // Run Balke-Pearl bounds
        let result = match run_bp_bounds(&z.view(), &d.view(), &y.view(), config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Balke-Pearl bounds failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Estimate Marginal Treatment Effects (MTE) using instrumental variables.
    #[tool(
        description = "Estimate marginal treatment effects by local IV (Heckman & Vytlacil 2005): P(Z, X) by a probit (default), logit or linear first stage; Y on a polynomial in P and the covariates; MTE(u) its derivative; ATE, ATT, ATU, LATE over the propensity support and PRTE with Heckman-Vytlacil weights, delta-method SEs (HC1 covariance of the MTE polynomial; the first-stage estimation error is not included; bootstrap_reps > 0 includes it) or seeded bootstrap SEs, and the share of each estimand's weight extrapolated outside the support."
    )]
    pub async fn iv_mte(
        &self,
        Parameters(request): Parameters<IVMTERequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::econometrics::MTEEstimand;
        let propensity_model = tool_try!(parse_option(
            request.propensity_model.as_deref(),
            PropensityModel::Probit
        ));
        let estimand = tool_try!(parse_option(
            request.estimand.as_deref(),
            MTEEstimand::MTECurve
        ));
        let x_names: Vec<&str> = request.x.iter().flatten().map(String::as_str).collect();
        if x_names
            .iter()
            .any(|c| *c == request.y || *c == request.d || *c == request.z)
        {
            return Ok(CallToolResult::error(vec![Content::text(
                "x must not repeat y, d or z",
            )]));
        }
        let reps = request.bootstrap_reps.unwrap_or(0);
        let seed = self.seed_or_global(None).await;

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        // y, d, z and the covariates are read jointly; a missing value or an unknown column
        // is a tool error naming it.
        let mut names: Vec<&str> = vec![&request.y, &request.d, &request.z];
        names.extend(x_names.iter().copied());
        let cols = match crate::tools::common::numeric_columns(
            dataset,
            &names,
            crate::tools::common::NaPolicy::Fail,
        ) {
            Ok(c) => c,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "MTE estimation failed: {e}"
                ))]));
            }
        };
        let y = cols.numeric_array(&request.y);
        let d = cols.numeric_array(&request.d);
        let z = cols.numeric_array(&request.z);
        let x = if x_names.is_empty() {
            None
        } else {
            match cols.matrix(&x_names, false) {
                Ok(m) => Some(m.data),
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "MTE estimation failed: {e}"
                    ))]));
                }
            }
        };

        let mut config = IVMTEConfig::default();
        config.mte_degree = request.mte_degree.unwrap_or(2);
        config.n_grid = request.n_grid.unwrap_or(100);
        config.propensity_model = propensity_model;
        config.estimand = estimand;
        config.prte_weights = request.prte_weights.clone();
        config.include_covariates = true;
        config.propensity_covariates = x.is_some();
        config.bootstrap_se = reps > 0;
        if reps > 0 {
            config.n_bootstrap = reps;
        }
        config.seed = seed;

        let x_view = x.as_ref().map(|m| m.view());
        let result = match run_ivmte(&y.view(), &d.view(), &z.view(), x_view.as_ref(), config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "MTE estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Callaway-Sant'Anna staggered difference-in-differences.
    #[tool(
        description = "Estimate group-time average treatment effects with staggered adoption as Callaway & Sant'Anna (2021) and R's did::att_gt (did 2.5.1 defaults: varying base period, units treated in the first period dropped) with did::aggte aggregations (dynamic/event, group, and the overall ATT as aggte's default group-weighted aggregation, with the simple one beside it). Without covariates every method is the difference in mean outcome changes; with covariates, 'outcome_regression' is DRDID reg_did_panel, 'ipw' std_ipw_did_panel and 'doubly_robust' drdid_panel, with covariates taken from the earlier of the two periods of each cell, as did. Comparison units: never treated (default) or not yet treated; anticipation shifts the base period. bootstrap = 0 gives analytic influence-function standard errors for every method. Returns ATT(g,t), the aggregations, a pre-trend test and identification diagnostics."
    )]
    pub async fn staggered_did(
        &self,
        Parameters(request): Parameters<StaggeredDiDRequest>,
    ) -> Result<CallToolResult, McpError> {
        let comparison_group = tool_try!(parse_option(
            request.comparison_group.as_deref(),
            ComparisonGroup::NeverTreated
        ));
        let estimation_method = tool_try!(parse_option(
            request.estimation_method.as_deref(),
            AttEstimationMethod::OutcomeRegression
        ));
        let base_period_type = tool_try!(parse_option(
            request.base_period_type.as_deref(),
            BasePeriodType::Varying
        ));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        // Build config
        let config = StaggeredDidConfig {
            comparison_group,
            estimation_method,
            base_period_type,
            base_period: request.base_period.unwrap_or(-1),
            bootstrap: request.bootstrap.unwrap_or(999),
            anticipation: request.anticipation.unwrap_or(0),
            seed: Some(self.seed_for(None).await),
            min_obs_per_cell: request.min_obs_per_cell.unwrap_or(1),
            ..Default::default()
        };

        // Parse covariates
        let cov_refs: Option<Vec<&str>> = request
            .covariates
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());

        let result = match run_staggered_did(
            dataset,
            &request.outcome,
            &request.treatment_time,
            &request.time_col,
            &request.unit_col,
            cov_refs.as_deref(),
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Staggered DiD estimation failed: {}",
                    e
                ))]));
            }
        };

        // Run identification diagnostics
        let mut output = result.to_string();
        let diag_report = staggered_did_diagnostics(&result);
        output.push_str(&format_diagnostic_warnings(&diag_report));

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// Perform Goodman-Bacon decomposition for staggered DiD.
    #[tool(
        description = "Decompose a two-way fixed effects (TWFE) DiD estimate into weighted 2x2 comparisons using Goodman-Bacon (2021) decomposition. Reveals which comparisons (treated vs. never-treated, treated vs. not-yet-treated, later vs. earlier treated, later vs. always-treated units, treated from the first period) contribute to the overall estimate and with what weights. The treatment column must be 0/1 and absorbing (once 1, a unit stays treated). Essential for understanding potential biases from 'forbidden' comparisons when treatment effects are heterogeneous over time."
    )]
    pub async fn bacon_decomp(
        &self,
        Parameters(request): Parameters<BaconDecompRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let result = match bacon_decomp(
            dataset,
            &request.outcome,
            &request.unit_col,
            &request.time_col,
            &request.treatment_col,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Goodman-Bacon decomposition failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Extended Two-Way Fixed Effects (ETWFE) estimation.
    #[tool(
        description = "Estimate staggered-adoption treatment effects by extended two-way fixed effects as R's etwfe::etwfe(ivar = unit) and etwfe::emfx: the saturated cohort x period design with unit and period fixed effects (unbalanced panels exact), not-yet-treated (default) or never-treated controls, time-invariant controls demeaned within cohort and interacted with the cells and the periods, unit-clustered SEs (default 'cluster': CR1 with fixest's small-sample factor; etwfe and fixest default to iid SEs, which vcov = 'iid' gives), and the emfx aggregations simple, event, group and calendar with delta-method SEs. The treatment column must equal 1(period >= first_treat > 0)."
    )]
    pub async fn etwfe(
        &self,
        Parameters(request): Parameters<EtwfeRequest>,
    ) -> Result<CallToolResult, McpError> {
        let cgroup = tool_try!(parse_option(
            request.cgroup.as_deref(),
            EtwfeControlGroup::NotYet
        ));
        use p2a_core::econometrics::etwfe::{EtwfeAggregation, EtwfeVcov};
        let vcov = tool_try!(parse_option(request.vcov.as_deref(), EtwfeVcov::Cluster));
        let aggregation: Option<EtwfeAggregation> = match request.aggregation.as_deref() {
            None => None,
            Some(s) => Some(tool_try!(
                s.parse::<EtwfeAggregation>().map_err(option_message)
            )),
        };
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        // Build config
        let mut config = EtwfeConfig::default();
        config.tref = request.tref;
        config.gref = request.gref;
        config.cgroup = cgroup;
        config.vcov = vcov;
        config.anticipation = 0;

        // Parse controls
        let control_refs: Option<Vec<&str>> = request
            .controls
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());

        let result = match run_etwfe(
            dataset,
            &request.outcome,
            &request.unit_col,
            &request.time_col,
            &request.treatment,
            &request.first_treat,
            control_refs.as_deref(),
            Some(config),
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "ETWFE estimation failed: {}",
                    e
                ))]));
            }
        };

        let text = match aggregation {
            Some(which) => {
                let mut s = result.aggregation_text(which);
                crate::tools::common::append_notes(&mut s, None, &result.warnings);
                s
            }
            None => result.to_string(),
        };
        Ok(CallToolResult::success(vec![Content::text(text)]))
    }

    /// Run IPW treatment effect estimation.
    #[tool(
        description = "Estimate the ATE or ATT by inverse probability weighting with a logistic propensity score (normalised Hajek weights, scores trimmed at trim and 1 - trim). Standard errors: analytic M-estimation SE with the propensity score estimated (default, bootstrap = 0); the efficient-influence-function value is also reported (se_eif); bootstrap > 0 resamples every row and refits the propensity model and the trimming in each replicate, seeded by the session seed (default 42). The output names the SE method; positivity diagnostics judge the scores before trimming. For matched samples with balance diagnostics, use propensity_matching instead."
    )]
    pub async fn treatment_ipw(
        &self,
        Parameters(request): Parameters<IpwRequest>,
    ) -> Result<CallToolResult, McpError> {
        let estimand = tool_try!(parse_option(request.estimand.as_deref(), Estimand::ATE));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = IpwConfig::default();
        config.trim = request.trim.unwrap_or(0.05);
        config.estimand = estimand;
        config.bootstrap = request.bootstrap.unwrap_or(0);
        config.normalized = true;
        config.seed = self.seed_or_global(None).await;

        let result = match run_ipw_treatment(
            dataset,
            &request.outcome,
            &request.treatment,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "IPW estimation failed: {}",
                    e
                ))]));
            }
        };

        // Run identification diagnostics
        let mut output = result.to_string();
        let diag_report = ipw_diagnostics(&result);
        output.push_str(&format_diagnostic_warnings(&diag_report));

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// Run Doubly Robust (AIPW) treatment effect estimation.
    #[tool(
        description = "Estimate the ATE or ATT by augmented IPW (doubly robust: consistent if either the logistic propensity model or the linear outcome model is correct), or by weighting ('ipw') or outcome regression ('regression') alone. Regression adjustment averages the predicted contrast over the treated for ATT. AIPW uses its influence-function SE; 'ipw' and 'regression' use analytic SEs by default (M-estimation for 'ipw', the stacked-equation sandwich for 'regression'), or with bootstrap >= 2 a bootstrap that resamples every row and refits the propensity and outcome models in each replicate, seeded by the session seed (default 42). Returns the effect, its SE and confidence interval, and model fit diagnostics."
    )]
    pub async fn treatment_doubly_robust(
        &self,
        Parameters(request): Parameters<DoublyRobustRequest>,
    ) -> Result<CallToolResult, McpError> {
        let method = tool_try!(parse_option(request.method.as_deref(), DRMethod::AIPW));
        let estimand = tool_try!(parse_option(request.estimand.as_deref(), Estimand::ATE));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = DoublyRobustConfig::default();
        config.method = method;
        config.trim = request.trim.unwrap_or(0.05);
        config.estimand = estimand;
        config.bootstrap = request.bootstrap.unwrap_or(0);
        config.seed = self.seed_or_global(None).await;

        let result = match run_doubly_robust(
            dataset,
            &request.outcome,
            &request.treatment,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Doubly robust estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Double/Debiased Machine Learning (DoubleML) estimation.
    #[tool(
        description = "Treatment effects by double/debiased machine learning as R's DoubleML (Chernozhukov et al. 2018) with K-fold cross-fitting: PLR, IRM (ATE), PLIV and IIVM (LATE) with DoubleML's scores; learners OLS (default), lasso or ridge (glmnet at lambda), logistic regression for binary nuisances with propensities trimmed to [trim, 1 - trim]; folds seeded (session seed, else 42) or from fold_column. IRM/IIVM need a 0/1 treatment (and instrument). Columns must not contain missing values; integer and boolean columns are accepted."
    )]
    pub async fn treatment_double_ml(
        &self,
        Parameters(request): Parameters<DoubleMLRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::econometrics::doubleml::{
            DML_DEFAULT_LAMBDA, DMLModelType, DoubleMLConfig, MLMethod, run_double_ml,
            run_double_ml_iv,
        };

        let model_type = tool_try!(parse_option(
            request.model_type.as_deref(),
            DMLModelType::PLR
        ));
        let ml_method = tool_try!(parse_option(request.ml_method.as_deref(), MLMethod::OLS));
        let model_label = request.model_type.as_deref().unwrap_or("plr");
        if model_type.needs_instrument() && request.instrument.is_none() {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "model '{model_label}' needs instrument (the instrument column)"
            ))]));
        }
        if !model_type.needs_instrument() && request.instrument.is_some() {
            return Ok(CallToolResult::error(vec![Content::text(
                "instrument is only used with pliv and iivm",
            )]));
        }

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        // y, d, X, the instrument and the fold column are read jointly; DoubleML refuses
        // missing data, so a missing value in any of them is a tool error naming the column
        // (NaPolicy::Fail).
        let n = dataset.df().height();
        let p = request.covariates.len();
        if n.checked_mul(p)
            .is_none_or(|total| total > MAX_MATRIX_ELEMENTS)
        {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Matrix dimensions too large: {} rows x {} covariates exceeds limit of {} elements.",
                n, p, MAX_MATRIX_ELEMENTS
            ))]));
        }
        if request.fold_column.is_some() && request.n_folds.is_some() {
            return Ok(CallToolResult::error(vec![Content::text(
                "n_folds is not used with fold_column: the folds are the column's distinct labels. \
                 Set one of the two."
                    .to_string(),
            )]));
        }
        let mut names: Vec<&str> = vec![request.outcome.as_str(), request.treatment.as_str()];
        names.extend(request.covariates.iter().map(String::as_str));
        names.extend(request.instrument.as_deref());
        names.extend(request.fold_column.as_deref());
        let cols = match crate::tools::common::numeric_columns(
            dataset,
            &names,
            crate::tools::common::NaPolicy::Fail,
        ) {
            Ok(c) => c,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Double ML: {e}"
                ))]));
            }
        };
        let y = cols.numeric_array(&request.outcome);
        let d = cols.numeric_array(&request.treatment);
        let cov_names: Vec<&str> = request.covariates.iter().map(String::as_str).collect();
        let x = if cov_names.is_empty() {
            ndarray::Array2::zeros((cols.n(), 0))
        } else {
            match cols.matrix(&cov_names, false) {
                Ok(m) => m.data,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "Double ML: {e}"
                    ))]));
                }
            }
        };
        let folds = match request.fold_column.as_deref() {
            None => None,
            Some(c) => {
                let mut labels = Vec::with_capacity(cols.n());
                for (i, &v) in cols.numeric(c).iter().enumerate() {
                    if !(v.is_finite()
                        && v.fract() == 0.0
                        && (0.0..=f64::from(u32::MAX)).contains(&v))
                    {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "fold_column '{c}' must hold non-negative whole numbers; row {} is {v}",
                            i + 1
                        ))]));
                    }
                    labels.push(v as usize);
                }
                Some(labels)
            }
        };

        // The treatment type is the core's: binary exactly when d is coded 0/1.
        let config = DoubleMLConfig {
            n_folds: request.n_folds.unwrap_or(5),
            model_type,
            ml_method,
            seed: self.seed_or_global(request.seed).await,
            trim: request.trim.unwrap_or(0.01),
            lambda: request.lambda.unwrap_or(DML_DEFAULT_LAMBDA),
            folds,
            ..Default::default()
        };

        let result = if let Some(z_name) = request.instrument.as_deref() {
            let z = cols.numeric_array(z_name);
            run_double_ml_iv(&y.view(), &d.view(), &z.view(), &x.view(), config)
        } else {
            run_double_ml(&y.view(), &d.view(), &x.view(), config)
        };
        let result = match result {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Double ML estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Covariate Balancing Propensity Score (CBPS) estimation.
    #[tool(
        description = "Estimate propensity scores by the covariate balancing propensity score (Imai & Ratkovic 2014) as R's CBPS::CBPS: method 'over' (default), 'exact' or 'logit'; estimand 'ATE' (default; R's default is ATT = 1) or 'ATT'. Returns coefficients with SEs, scores, inverse-probability weights, balance before and after weighting, CBPS's J = g'Wg (over and exact) and, for 'over', Hansen's test on n J; exact and logit fits carry no J test."
    )]
    pub async fn treatment_cbps(
        &self,
        Parameters(request): Parameters<CbpsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let method = tool_try!(parse_option(request.method.as_deref(), CbpsMethod::Over));
        let estimand = tool_try!(parse_option(
            request.estimand.as_deref(),
            p2a_core::econometrics::cbps::CbpsEstimand::Ate
        ));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = CbpsConfig::default();
        config.method = method;
        config.estimand = estimand;
        config.balance_threshold = request.balance_threshold.unwrap_or(0.1);
        config.tolerance = 1e-8;
        config.max_iter = 100;

        let result = match run_cbps(dataset, &request.treatment, &cov_refs, Some(config)) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "CBPS estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Compute flexible inverse probability weights using multiple methods.
    #[tool(
        description = "Compute balancing weights as R's WeightIt: 'logistic' (glm propensity, default), 'entropy' (entropy balancing, exact dual), 'energy' (Huling & Mak energy-distance QP, exact; WeightIt energy at lambda = 0; at most 2000 reweighted units) or 'stable' (stable balancing weights QP with exact balance, as WeightIt optweight); estimand ATE (default), ATT or ATC. Returns weights, balance before and after, and the effective sample size (ESS); a low ESS means highly variable weights."
    )]
    pub async fn treatment_weightit(
        &self,
        Parameters(request): Parameters<WeightItRequest>,
    ) -> Result<CallToolResult, McpError> {
        let method = tool_try!(parse_option(
            request.method.as_deref(),
            WeightMethod::Logistic
        ));
        let estimand = tool_try!(parse_option(
            request.estimand.as_deref(),
            WeightEstimand::ATE
        ));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = WeightItConfig::default();
        config.method = method;
        config.estimand = estimand;
        config.intercept = true;
        config.stabilize = request.stabilize.unwrap_or(false);
        config.trim_quantile = request.trim_quantile.unwrap_or(1.0);
        config.trim_lower = request.trim_lower.unwrap_or(false);
        config.max_iter = 200;
        config.tolerance = 1e-8;

        let result = match weightit(dataset, &request.treatment, &cov_refs, config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "WeightIt estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run entropy balancing for exact covariate mean balance.
    #[tool(
        description = "Compute entropy balancing weights (Hainmueller 2012) by the exact dual: weights closest to uniform in entropy that balance the covariate means exactly; estimand ATT (default: controls to the treated means), ATE (both groups to the pooled means) or ATC; infeasible targets are an error. Returns weights, the balance table and the effective sample size per group."
    )]
    pub async fn treatment_entropy_balance(
        &self,
        Parameters(request): Parameters<EntropyBalanceRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::econometrics::weightit::{EntropyBalanceConfig, entropy_balance_with};
        let estimand = tool_try!(parse_option(
            request.estimand.as_deref(),
            WeightEstimand::ATT
        ));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = EntropyBalanceConfig::default();
        config.estimand = estimand;
        config.targets = request.target_means.clone();
        let result = match entropy_balance_with(dataset, &request.treatment, &cov_refs, &config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Entropy balancing failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Compute stable balancing weights for causal inference.
    #[tool(
        description = "Compute stable balancing weights (Zubizarreta 2015), the minimum-variance weights with exact or approximately balanced covariate means, solved exactly as a quadratic program; ATT (default), ATC, or ATE (one QP per group to the pooled means). Returns weights, balance before and after, the effective sample size and the solver record."
    )]
    pub async fn treatment_sbw(
        &self,
        Parameters(request): Parameters<SBWRequest>,
    ) -> Result<CallToolResult, McpError> {
        let estimand = tool_try!(parse_option(request.estimand.as_deref(), SBWEstimand::ATT));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = SBWConfig::default();
        config.estimand = estimand;
        config.balance_tol = request.balance_tol.unwrap_or(0.0);
        config.min_weight = request.min_weight.unwrap_or(0.0);
        config.normalize_to_n = true;
        config.max_iter = 1000;
        config.tolerance = 1e-8;
        config.balance_penalty = request.balance_penalty.unwrap_or(1000.0);

        let result = match sbw(dataset, &request.treatment, &cov_refs, config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Stable Balancing Weights estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run twang GBM propensity score estimation.
    #[tool(
        description = "Estimate propensity scores using Gradient Boosted Machine (GBM) with automatic tuning for covariate balance (twang). Unlike logistic regression, twang uses machine learning and automatically selects the optimal number of iterations based on balance metrics (standardized effect sizes or KS statistics). Particularly useful when you need good balance across many covariates. Returns propensity scores, IPW weights, optimal iteration number, and balance diagnostics before/after weighting."
    )]
    pub async fn treatment_twang(
        &self,
        Parameters(request): Parameters<TwangRequest>,
    ) -> Result<CallToolResult, McpError> {
        let stop_method = tool_try!(parse_option(
            request.stop_method.as_deref(),
            StopMethod::ESMean
        ));
        let estimand = tool_try!(parse_option(
            request.estimand.as_deref(),
            TwangEstimand::ATT
        ));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = TwangConfig::default();
        config.n_trees = request.n_trees.unwrap_or(3000);
        config.shrinkage = request.shrinkage.unwrap_or(0.01);
        config.stop_method = stop_method;
        config.estimand = estimand;
        config.balance_threshold = request
            .balance_threshold
            .unwrap_or(TwangConfig::default().balance_threshold);
        config.min_node_size = 10;

        let result = match run_twang(dataset, &request.treatment, &cov_refs, Some(config)) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "twang estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run propensity score matching (MatchIt) for causal inference.
    #[tool(
        description = "Match treated and control units as R's MatchIt::matchit: 'nearest' (default; PS by logit or probit glm, or Mahalanobis/Euclidean distance; m.order, ratio, caliper, replacement), optimal 'full' matching (optmatch::fullmatch; refused above 1e7 treated-control pairs, optmatch's default maximum problem size), 'cem' (Sturges bins; one-sided strata are left unmatched with a warning) or 'subclass'. Text covariates are expanded into level indicators as MatchIt does. Returns the summary.matchit balance tables before and after matching (standardized mean differences, variance ratios, eCDF mean and max), sample sizes and effective sample sizes, and registers the matched sample (MatchIt::match.data: distance, weights, subclass) under output_name for weighted outcome analyses: estimate the effect with regression_ols on it with weights = 'weights', as MatchIt recommends. The balance table is also saved, as '<output_name>_balance', which viz_balance plots. Options the chosen method does not use are ignored with a warning, as MatchIt. For direct effect estimation by reweighting, use treatment_ipw."
    )]
    pub async fn propensity_matching(
        &self,
        Parameters(request): Parameters<MatchItRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::econometrics::matching::{
            MOrder, MatchMethodKind, MatchOptions, match_it_with,
        };
        let method_kind = tool_try!(parse_option(
            request.method.as_deref(),
            MatchMethodKind::Nearest
        ));
        let distance: Option<DistanceMethod> = match request.distance.as_deref() {
            None => None,
            Some(s) => Some(tool_try!(
                s.parse::<DistanceMethod>().map_err(option_message)
            )),
        };
        let m_order: Option<MOrder> = match request.m_order.as_deref() {
            None => None,
            Some(s) => Some(tool_try!(s.parse::<MOrder>().map_err(option_message))),
        };
        let name = request
            .output_name
            .clone()
            .unwrap_or_else(|| format!("{}_matched", request.dataset));
        if name == request.dataset {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "output_name must differ from the input dataset ('{name}'), which is kept unchanged"
            ))]));
        }
        let method_name = match method_kind {
            MatchMethodKind::Nearest => "nearest",
            MatchMethodKind::Cem => "cem",
            MatchMethodKind::Full => "full",
            MatchMethodKind::Subclass => "subclass",
        };
        // options the chosen method does not use, reported as MatchIt warns
        let mut warnings: Vec<String> = Vec::new();
        let mut unused = |given: bool, option: &str, used: bool| {
            if given && !used {
                warnings.push(format!(
                    "{option} is not used with method '{method_name}' and was ignored"
                ));
            }
        };
        let nearest = method_kind == MatchMethodKind::Nearest;
        unused(request.ratio.is_some(), "ratio", nearest);
        unused(request.caliper.is_some(), "caliper", nearest);
        unused(request.replace.is_some(), "replace", nearest);
        unused(request.m_order.is_some(), "m_order", nearest);
        unused(
            request.n_subclasses.is_some(),
            "n_subclasses",
            method_kind == MatchMethodKind::Subclass,
        );
        unused(
            request.distance.is_some(),
            "distance",
            method_kind != MatchMethodKind::Cem,
        );
        let method = match method_kind {
            MatchMethodKind::Cem => MatchMethod::CoarsenedExact {
                cutpoints: None,
                n_bins: None,
            },
            MatchMethodKind::Full => MatchMethod::Full {
                min_ratio: 0.0,
                max_ratio: f64::INFINITY,
            },
            MatchMethodKind::Subclass => MatchMethod::Subclass {
                n_subclasses: request.n_subclasses.unwrap_or(5),
            },
            MatchMethodKind::Nearest => MatchMethod::NearestNeighbor {
                ratio: request.ratio.unwrap_or(1),
                caliper: request.caliper,
                replace: request.replace.unwrap_or(false),
            },
        };
        let mut opts = MatchOptions::default();
        opts.m_order = m_order;
        opts.seed = self.seed_or_global(None).await;

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let result: MatchResult = match match_it_with(
            dataset,
            &request.treatment,
            &cov_refs,
            method,
            distance,
            &opts,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Propensity score matching failed: {}",
                    e
                ))]));
            }
        };
        let n = dataset.df().height();
        let sample = tool_try!(matched_sample(dataset, &result));
        drop(datasets);
        let k = sample.df().height();
        let balance = tool_try!(balance_table(&result));
        let balance_rows = balance.df().height();
        // Another dataset under the output name is replaced; the reply says so. The balance
        // table replaces only an earlier balance table of its name.
        let (replaced, balance_name) = {
            let mut datasets = self.datasets.write().await;
            let replaced = datasets.insert(name.clone(), sample).is_some();
            let balance_name = crate::tools::handlers::regression::save_table(
                &mut datasets,
                &format!("{name}_balance"),
                balance,
                is_balance_table,
            );
            (replaced, balance_name)
        };

        // The saved datasets and the calls to run next come first: a later turn shows the
        // model only the first 2,000 bytes of this reply.
        let added = if result.propensity_scores.is_some() {
            "distance, weights, subclass"
        } else {
            "weights, subclass"
        };
        let mut output = format!(
            "Matched sample saved as '{name}': {k} of {n} rows (units with positive weight, as MatchIt::match.data); added columns: {added}"
        );
        if replaced {
            output.push_str(&format!(" (replacing the existing dataset '{name}')"));
        }
        output.push('\n');
        output.push_str(&balance_call_line(
            &balance_name,
            balance_rows,
            self.chat_offers("viz_balance"),
        ));
        output.push('\n');
        output.push_str(&effect_call_line(&name, &request.treatment));
        output.push_str("\n\n");
        output.push_str(&result.to_string());
        let diag_report = matching_diagnostics(&result);
        output.push_str(&format_diagnostic_warnings(&diag_report));
        crate::tools::common::append_notes(&mut output, None, &warnings);
        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// Run Targeted Maximum Likelihood Estimation (TMLE) for causal inference.
    #[tool(
        description = "Average treatment effect by targeted maximum likelihood (TMLE; van der Laan & Rubin 2006), doubly robust: a logistic propensity model truncated to [ps_lower, ps_upper], an initial outcome model Q (logistic by default, a continuous outcome rescaled to [0, 1] by its range as R's tmle, or linear) and a fluctuation along the clever covariates H1 = A/g and H0 = (1-A)/(1-g). Returns the ATE on the outcome's original scale with influence-curve standard errors and confidence intervals."
    )]
    pub async fn treatment_tmle(
        &self,
        Parameters(request): Parameters<TmleRequest>,
    ) -> Result<CallToolResult, McpError> {
        let q_model = tool_try!(parse_option(request.q_model.as_deref(), QModel::Logistic));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        // Propensity score truncation bounds
        let ps_lower = request.ps_lower.unwrap_or(0.01);
        let ps_upper = request.ps_upper.unwrap_or(0.99);

        let mut config = TmleConfig::default();
        config.q_model = q_model;
        config.g_model = GModel::Logistic;
        config.truncate_ps = (ps_lower, ps_upper);
        config.max_iter = 100;
        config.tolerance = 1e-8;

        let result = match tmle(
            dataset,
            &request.outcome,
            &request.treatment,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "TMLE estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Collaborative Targeted Maximum Likelihood Estimation (C-TMLE) for causal inference.
    #[tool(
        description = "Average treatment effect by collaborative TMLE (C-TMLE; van der Laan & Gruber 2010): greedy forward (default), backward or prespecified selection of the propensity covariates with a fixed initial outcome model Q (ctmle's ctmleDiscrete also updates Q; p2a does not), a real V-fold cross-validated risk (RSS, VarIC or penalised RSS), and the TMLE at the selected step with influence-curve SEs. Returns the ATE, the selected covariates and the selection path with the criterion at each step."
    )]
    pub async fn collaborative_tmle(
        &self,
        Parameters(request): Parameters<CTmleRequest>,
    ) -> Result<CallToolResult, McpError> {
        let q_model = tool_try!(parse_option(
            request.q_model.as_deref(),
            CTmleQModel::Logistic
        ));
        let stopping_rule = match request.stopping_rule.as_deref() {
            None => StoppingRule::CVMinimum,
            Some(s) => tool_try!(
                StoppingRule::parse_with(s, request.max_covariates).map_err(option_message)
            ),
        };
        let cv_criterion = tool_try!(parse_option(
            request.cv_criterion.as_deref(),
            p2a_core::econometrics::ctmle::CVCriterion::RSS
        ));
        let order = tool_try!(parse_option(
            request.order.as_deref(),
            SelectionOrder::Forward
        ));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        // Propensity score truncation bounds
        let ps_lower = request.ps_lower.unwrap_or(0.025);
        let ps_upper = request.ps_upper.unwrap_or(0.975);

        let config = CTmleConfig {
            n_folds: request.n_folds.unwrap_or(5),
            max_covariates: request.max_covariates,
            stopping_rule,
            order,
            cv_criterion,
            q_model,
            gbound: (ps_lower, ps_upper),
            ..Default::default()
        };

        let result = match ctmle(
            dataset,
            &request.outcome,
            &request.treatment,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "C-TMLE estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Parametric G-Formula for time-varying treatments.
    #[tool(
        description = "Estimate counterfactual risks or means under treatment regimes by the parametric g-formula (Robins 1986; Hernan & Robins 2020, ch. 17 and 21): covariate, treatment and outcome models fitted per period (continuous, binary, or a pooled logistic discrete-time hazard for survival outcomes), risks under always/never treat, the natural course or a threshold rule, standardised over the covariates (exactly for static regimes without time-varying covariates, else by seeded Monte Carlo), with bootstrap CIs. R equivalent: gfoRmula (written out)."
    )]
    pub async fn gformula(
        &self,
        Parameters(request): Parameters<GFormulaRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::econometrics::gformula::GFormulaRegime;
        let regime = tool_try!(parse_option(
            request.intervention.as_deref(),
            GFormulaRegime::AlwaysTreat
        ));
        let intervention = tool_try!(
            GFormulaIntervention::from_regime(
                regime,
                request.threshold_variable,
                request.threshold_cutoff,
                request.threshold_above,
            )
            .map_err(option_message)
        );
        let outcome_type = tool_try!(parse_option(
            request.outcome_type.as_deref(),
            GFormulaOutcomeType::Continuous
        ));
        use ndarray::{Array1, Array2};
        use p2a_core::linalg::design::DesignMatrix;
        let survival = outcome_type == GFormulaOutcomeType::Survival;
        if survival && request.time_col.is_none() {
            return Ok(CallToolResult::error(vec![Content::text(
                "outcome_type 'survival' needs time_col (the last period observed) and an event column (event_col, default outcome)",
            )]));
        }
        if !survival && (request.time_col.is_some() || request.event_col.is_some()) {
            return Ok(CallToolResult::error(vec![Content::text(
                "time_col and event_col are only used with outcome_type 'survival'",
            )]));
        }

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let n = dataset.df().height();
        let t_max = request.time_points;

        // Validate time points are within reasonable limits
        if t_max > MAX_TIME_POINTS {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "time_points ({}) exceeds maximum allowed ({})",
                t_max, MAX_TIME_POINTS
            ))]));
        }

        // Validate treatment columns match time points
        if request.treatment_cols.len() != t_max {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Number of treatment columns ({}) must match time_points ({})",
                request.treatment_cols.len(),
                t_max
            ))]));
        }

        let baseline_names: Vec<&str> = request
            .baseline_covariates
            .iter()
            .map(String::as_str)
            .collect();
        let tv_names: Vec<&str> = request
            .time_varying_covariates
            .iter()
            .map(String::as_str)
            .collect();
        let treatment_name = {
            let first = request
                .treatment_cols
                .first()
                .map(String::as_str)
                .unwrap_or("A");
            first.strip_suffix("_t0").unwrap_or(first).to_string()
        };
        let gformula_data = if survival {
            // baseline covariates, time and event are read jointly (a missing value is a tool
            // error); the treatment and time-varying cells may be missing after a subject's
            // last period
            let time_col = request.time_col.as_deref().unwrap_or_default();
            let event_col = request.event_col.as_deref().unwrap_or(&request.outcome);
            let mut names = baseline_names.clone();
            names.push(time_col);
            names.push(event_col);
            let cols = match crate::tools::common::numeric_columns(
                dataset,
                &names,
                crate::tools::common::NaPolicy::Fail,
            ) {
                Ok(c) => c,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "G-formula: {e}"
                    ))]));
                }
            };
            let baseline = if baseline_names.is_empty() {
                Array2::zeros((n, 0))
            } else {
                match cols.matrix(&baseline_names, false) {
                    Ok(m) => m.data,
                    Err(e) => {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "G-formula: {e}"
                        ))]));
                    }
                }
            };
            let time = cols.numeric_array(time_col);
            let event = cols.numeric_array(event_col);
            let cells = |name: &str| -> Result<Array1<f64>, String> {
                p2a_core::data::columns::numeric_options(dataset.df(), name)
                    .map(|v| v.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect())
                    .map_err(|e| format!("G-formula: {e}"))
            };
            let mut treatments: Vec<Array1<f64>> = Vec::with_capacity(t_max);
            for c in &request.treatment_cols {
                treatments.push(tool_try!(cells(c)));
            }
            let mut time_varying: Vec<Array2<f64>> = Vec::with_capacity(t_max);
            for t in 0..t_max {
                let mut m = Array2::zeros((n, tv_names.len()));
                for (j, base) in tv_names.iter().enumerate() {
                    let v = tool_try!(cells(&format!("{base}_t{t}")));
                    m.column_mut(j).assign(&v);
                }
                time_varying.push(m);
            }
            GFormulaData::new_survival(baseline, time_varying, treatments, time, event)
        } else {
            // Extract baseline covariates
            let n_baseline = request.baseline_covariates.len();
            let mut baseline = Array2::zeros((n, n_baseline));
            for (j, col_name) in request.baseline_covariates.iter().enumerate() {
                let col = match DesignMatrix::extract_column(dataset.df(), col_name) {
                    Ok(c) => c,
                    Err(e) => {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "Failed to extract baseline covariate '{}': {:?}",
                            col_name, e
                        ))]));
                    }
                };
                for i in 0..n {
                    baseline[[i, j]] = col[i];
                }
            }

            // Extract time-varying covariates for each time point
            let n_tv = request.time_varying_covariates.len();
            let mut time_varying: Vec<Array2<f64>> = Vec::with_capacity(t_max);
            for t in 0..t_max {
                let mut tv_matrix = Array2::zeros((n, n_tv));
                for (j, base_name) in request.time_varying_covariates.iter().enumerate() {
                    let col_name = format!("{}_t{}", base_name, t);
                    let col = match DesignMatrix::extract_column(dataset.df(), &col_name) {
                        Ok(c) => c,
                        Err(e) => {
                            return Ok(CallToolResult::error(vec![Content::text(format!(
                                "Failed to extract time-varying covariate '{}': {:?}. \
                                 Expected columns named '{}' for each time point t=0..{}.",
                                col_name,
                                e,
                                format!("{}_t0, {}_t1, ...", base_name, base_name),
                                t_max - 1
                            ))]));
                        }
                    };
                    for i in 0..n {
                        tv_matrix[[i, j]] = col[i];
                    }
                }
                time_varying.push(tv_matrix);
            }

            // Extract treatments for each time point
            let mut treatments: Vec<Array1<f64>> = Vec::with_capacity(t_max);
            for col_name in &request.treatment_cols {
                let col = match DesignMatrix::extract_column(dataset.df(), col_name) {
                    Ok(c) => c,
                    Err(e) => {
                        return Ok(CallToolResult::error(vec![Content::text(format!(
                            "Failed to extract treatment column '{}': {:?}",
                            col_name, e
                        ))]));
                    }
                };
                treatments.push(col);
            }

            // Extract outcome
            let outcome = match DesignMatrix::extract_column(dataset.df(), &request.outcome) {
                Ok(c) => c,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "Failed to extract outcome '{}': {:?}",
                        request.outcome, e
                    ))]));
                }
            };

            GFormulaData::new(baseline, time_varying, treatments, outcome)
        };
        let gformula_data = match gformula_data
            .and_then(|d| d.with_names(&baseline_names, &tv_names, &treatment_name))
        {
            Ok(d) => d,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Failed to create g-formula data: {}",
                    e
                ))]));
            }
        };

        // Use per-tool seed if provided, otherwise fall back to global seed
        let global_seed = self.global_seed.read().await;
        let seed = request.seed.or(*global_seed);

        // Build config
        let mut config = GFormulaConfig::default();
        config.n_simulations = request.n_simulations.unwrap_or(1000);
        config.time_points = t_max;
        config.intervention = intervention;
        config.outcome_type = outcome_type;
        config.n_bootstrap = request.n_bootstrap.unwrap_or(200);
        config.seed = seed;
        config.confidence_level = request.confidence_level.unwrap_or(0.95);
        config.max_iter = 100;
        config.tolerance = 1e-8;

        // Run g-formula
        let result = match run_gformula(&gformula_data, config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "G-formula estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run causal mediation analysis.
    #[tool(
        description = "Perform causal mediation analysis to decompose treatment effects into direct and indirect (mediated) effects. Uses IPW-based identification following Huber (2014). Returns θ(0) (the natural direct effect, NDE) and δ(1) (the natural indirect effect, NIE), and the reverse decomposition θ(1), δ(0), with the proportion mediated and bootstrap inference. Bootstrap draws are seeded by the session seed (default 42)."
    )]
    pub async fn mediation_analysis(
        &self,
        Parameters(request): Parameters<MediationRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = MediationConfig::default();
        config.bootstrap = request.bootstrap.unwrap_or(999);
        config.trim = request.trim.unwrap_or(0.05);
        config.seed = self.seed_or_global(None).await;

        let result = match run_mediation_analysis(
            dataset,
            &request.outcome,
            &request.treatment,
            &request.mediator,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Mediation analysis failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Natural Effect Models for mediation analysis with treatment-mediator interactions.
    #[tool(
        description = "Natural direct and indirect effects by natural effect models (Vansteelandt, Bekaert & Lange 2012) with the imputation estimator of R's medflex (neImpute + neModel): an outcome working model (gaussian, poisson or binomial, optionally with A x M), imputed nested counterfactuals, and a natural effect model on the difference, ratio or odds-ratio scale; effects at the confounder means, robust sandwich SEs (n_bootstrap = 0) or seeded bootstrap SEs with bias-corrected normal intervals. The treatment must be 0/1."
    )]
    pub async fn natural_effects_mediation(
        &self,
        Parameters(request): Parameters<NaturalEffectsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let scale = tool_try!(parse_option(
            request.scale.as_deref(),
            EffectScale::Difference
        ));
        let family: Option<p2a_core::econometrics::medflex::MedflexFamily> =
            match request.family.as_deref() {
                None => None,
                Some(s) => Some(tool_try!(s.parse().map_err(option_message))),
            };
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let conf_refs: Vec<&str> = request
            .confounders
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect())
            .unwrap_or_default();

        let n_bootstrap = request.n_bootstrap.unwrap_or(1000);
        let mut config = MedflexConfig::default();
        config.allow_interaction = request.allow_interaction.unwrap_or(true);
        config.bootstrap_ci = n_bootstrap > 0;
        config.n_bootstrap = n_bootstrap;
        config.confidence_level = request.confidence_level.unwrap_or(0.95);
        config.scale = scale;
        config.family = family;
        config.seed = self.seed_or_global(None).await;

        let result: MedflexResult = match run_medflex_dataset(
            dataset,
            &request.outcome,
            &request.treatment,
            &request.mediator,
            &conf_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Natural effects mediation analysis failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Synthetic Control Method for comparative case studies.
    #[tool(
        description = "Run Synthetic Control Method for comparative case studies with a single treated unit. \
        Creates a weighted combination of control (donor) units to construct a synthetic counterfactual. \
        Developed by Abadie, Diamond, and Hainmueller (2010). \
        Returns unit weights, predictor balance, treatment effects at each post-treatment period, \
        and optional placebo-based inference (p-values)."
    )]
    pub async fn synthetic_control(
        &self,
        Parameters(request): Parameters<SyntheticControlRequest>,
    ) -> Result<CallToolResult, McpError> {
        let mut predictors: Vec<PredictorSpec> = Vec::with_capacity(request.predictors.len());
        for spec in &request.predictors {
            predictors.push(PredictorSpec {
                column: spec.column.clone(),
                aggregation: tool_try!(parse_option(
                    spec.aggregation.as_deref(),
                    TimeAggregation::Mean
                )),
                time_window: spec.time_window,
            });
        }
        let v_method = tool_try!(
            VOptimization::from_options(
                request.v_method.as_deref(),
                request.custom_v_weights.clone()
            )
            .map_err(option_message)
        );

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let mut config = SynthConfig::default();
        config.treatment_time = request.treatment_time;
        config.treated_unit = request.treated_unit.clone();
        config.optimization_window = request.optimization_window;
        config.v_method = v_method;
        config.tolerance = request.tolerance.unwrap_or(1e-6);
        config.max_iter = request.max_iter.unwrap_or(1000);
        config.run_placebos = request.run_placebos.unwrap_or(false);
        config.weight_threshold = request.weight_threshold.unwrap_or(0.001);

        let result = match run_synthetic_control(
            dataset,
            &request.outcome,
            &request.unit_col,
            &request.time_col,
            &predictors,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Synthetic control failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Generalized Synthetic Control (gsynth) for panel data with multiple treated units.
    #[tool(
        description = "Xu (2017) generalized synthetic control as R's gsynth 1.4: estimator 'ife' (gsynth's default 'gsynth' estimator: interactive fixed effects estimated on the never-treated units) or 'mc' (matrix completion, Athey et al. 2021); force 'unit' (default), 'time', 'two_way' or 'none'; cv chooses the number of factors in [n_factors, r_max] by leave-one-out CV (ife) or lambda by k-fold CV (mc); bootstrap_reps > 0 gives gsynth's parametric bootstrap (ife) or the unit bootstrap (mc), seeded by the session seed. Handles several treated units with staggered adoption; returns the ATT, unit-level effects and the factor structure. Without cv the number of factors is 2 (gsynth defaults to CV over 0..5)."
    )]
    pub async fn gsynth(
        &self,
        Parameters(request): Parameters<GsynthRequest>,
    ) -> Result<CallToolResult, McpError> {
        let estimator = tool_try!(parse_option(
            request.estimator.as_deref(),
            GsynthEstimator::Ife
        ));
        let force = tool_try!(parse_option(request.force.as_deref(), GsynthForce::Unit));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let (bootstrap_se, n_bootstrap) = match (request.bootstrap_reps, request.bootstrap_se) {
            (Some(b), Some(false)) if b > 0 => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "bootstrap_se = false contradicts bootstrap_reps = {b}"
                ))]));
            }
            (Some(0), Some(true)) => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "bootstrap_se = true contradicts bootstrap_reps = 0",
                )]));
            }
            (Some(b), _) => (b > 0, b),
            (None, se) => (se.unwrap_or(false), GSYNTH_DEFAULT_BOOTSTRAP),
        };
        // `max_factors` is the field's former name (a separate field, not a serde alias, so that
        // the request limits see it under both names)
        let r_max = match (request.r_max, request.max_factors) {
            (Some(a), Some(b)) if a != b => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "r_max = {a} and max_factors = {b} disagree; max_factors is the former name of r_max, give one"
                ))]));
            }
            (r, m) => r.or(m).unwrap_or(5),
        };
        let config = GsynthConfig {
            n_factors: request.n_factors.unwrap_or(2),
            cross_validate: request.cv.unwrap_or(false),
            max_factors: r_max,
            estimator,
            force,
            bootstrap_se,
            n_bootstrap,
            seed: self.seed_or_global(None).await,
            ..Default::default()
        };

        let cov_refs: Vec<&str> = request
            .covariates
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect())
            .unwrap_or_default();

        let result = match run_gsynth(
            dataset,
            &request.outcome,
            &request.treatment,
            &request.unit_col,
            &request.time_col,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Generalized synthetic control (gsynth) failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Synthetic Control with Prediction Intervals (SCPI).
    #[tool(
        description = "Run Synthetic Control with Prediction Intervals (SCPI; Cattaneo, Feng & Titiunik 2021, JASA) for causal inference. \
        The intervals follow R's scpi package at scpi's defaults (simplex, HC1, misspecification-robust, all three out-of-sample methods), 200 simulations: \
        simulated in-sample bounds from the weight estimation plus out-of-sample bounds by sub-Gaussian, location-scale and quantile-regression methods, reported per method. \
        Constraint types: simplex (classic SC), lasso (sparse), ridge (shrinkage), or lasso_simplex (same weights as simplex: the L1 norm is 1 on the simplex). \
        Returns donor weights, treatment effects with prediction intervals and pre-treatment fit statistics. \
        Units may be identified by text or integer ids; the panel must be balanced."
    )]
    pub async fn scpi(
        &self,
        Parameters(request): Parameters<ScpiRequest>,
    ) -> Result<CallToolResult, McpError> {
        let constraint = tool_try!(
            SCPIConstraint::from_options(request.constraint.as_deref(), request.lambda)
                .map_err(option_message)
        );
        let e_method = tool_try!(parse_option(
            request.e_method.as_deref(),
            p2a_core::econometrics::scpi::EMethod::All
        ));
        let variance_method = match request.variance_method.as_deref() {
            Some(v) => Some(tool_try!(parse_option(
                Some(v),
                VarianceMethod::Subgaussian
            ))),
            None => None,
        };
        use ndarray::{Array1, Array2};
        use p2a_core::data::columns::{ColumnRequest, NaPolicy};

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        // Units (text or integer ids, as factor levels), whole-number times and the outcome
        // in one extractor request; a missing value is a tool error naming the column.
        let cols = match ColumnRequest::new(dataset.df())
            .factor(&request.unit_col)
            .time_index(&request.time_col)
            .numeric(&request.outcome)
            .na(NaPolicy::Fail)
            .extract()
        {
            Ok(c) => c,
            Err(e) => return Ok(CallToolResult::error(vec![Content::text(e.to_string())])),
        };
        let units = cols.factor(&request.unit_col);
        let time_of_row = cols.time_index(&request.time_col);
        let outcome = cols.numeric(&request.outcome);

        // Units in level order (integer ids numerically, text in byte order), times sorted
        let mut times: Vec<i64> = time_of_row.to_vec();
        times.sort_unstable();
        times.dedup();

        // Validate treated unit exists
        let Some(treated) = units.levels.iter().position(|u| u == &request.treated_unit) else {
            let shown: Vec<&str> = units.levels.iter().take(10).map(String::as_str).collect();
            let n_units = units.levels.len();
            let label = if n_units > 10 {
                format!("Available units (first 10 of {n_units})")
            } else {
                "Available units".to_string()
            };
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Treated unit '{}' not found in '{}'. {}: {}",
                request.treated_unit,
                request.unit_col,
                label,
                shown.join(", ")
            ))]));
        };

        // Find treatment period index
        let treatment_idx = match times.iter().position(|&t| t == request.treatment_time) {
            Some(idx) => idx,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Treatment time {} not found in data. Available times: {:?}",
                    request.treatment_time,
                    times.iter().take(20).collect::<Vec<_>>()
                ))]));
            }
        };

        let n_units = units.n_levels();
        let n_times = times.len();
        let grid_len = match p2a_core::resource::checked_len(&[n_units, n_times], "scpi panel") {
            Ok(len) => len,
            Err(e) => return Ok(CallToolResult::error(vec![Content::text(e.to_string())])),
        };
        // A balanced panel has exactly one row per cell, so the grid never exceeds the rows.
        // With fewer rows than cells, name the first empty cell from the sorted cells of the
        // rows (it is among the first rows + 1 cells), without allocating the grid.
        let rows = units.codes.len();
        if grid_len > rows {
            let mut cells: Vec<usize> =
                match p2a_core::resource::try_with_capacity(rows, "scpi panel") {
                    Ok(v) => v,
                    Err(e) => return Ok(CallToolResult::error(vec![Content::text(e.to_string())])),
                };
            for (&code, &time) in units.codes.iter().zip(time_of_row) {
                if let Ok(t) = times.binary_search(&time) {
                    cells.push(code as usize * n_times + t);
                }
            }
            cells.sort_unstable();
            cells.dedup();
            let first = cells
                .iter()
                .enumerate()
                .position(|(i, &c)| i != c)
                .unwrap_or(cells.len());
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "scpi needs a balanced panel: {n_units} units x {n_times} times = {grid_len} \
                 cells, but the data has {rows} rows (unit {} has no row for time {}; cells \
                 without a row: {})",
                units.levels[first / n_times],
                times[first % n_times],
                grid_len - cells.len()
            ))]));
        }
        // One pass over the rows fills the units x times grid.
        let mut grid: Vec<Option<f64>> =
            match p2a_core::resource::try_vec(grid_len, None, "scpi panel") {
                Ok(g) => g,
                Err(e) => return Ok(CallToolResult::error(vec![Content::text(e.to_string())])),
            };
        for (i, (&code, &time)) in units.codes.iter().zip(time_of_row).enumerate() {
            let u = code as usize;
            let Ok(t) = times.binary_search(&time) else {
                continue; // every time is in `times` by construction
            };
            let cell = &mut grid[u * n_times + t];
            if cell.is_some() {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "scpi needs one row per (unit, time): unit {} appears twice at time {}",
                    units.levels[u], time
                ))]));
            }
            *cell = Some(outcome[i]);
        }
        // A guard: with no second row per cell and no more cells than rows, every cell is set.
        if let Some(first) = grid.iter().position(Option::is_none) {
            let k = grid.iter().filter(|c| c.is_none()).count();
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "scpi needs a balanced panel: unit {} has no row for time {} (cells without a \
                 row: {})",
                units.levels[first / n_times],
                times[first % n_times],
                k
            ))]));
        }
        let value = |u: usize, t: usize| grid[u * n_times + t].unwrap_or(f64::NAN);

        // Treated series and donor matrix; donors are the other units in level order
        let donor_units: Vec<String> = units
            .levels
            .iter()
            .enumerate()
            .filter(|(u, _)| *u != treated)
            .map(|(_, name)| name.clone())
            .collect();
        let donor_codes: Vec<usize> = (0..n_units).filter(|&u| u != treated).collect();
        let n_donors = donor_codes.len();
        let treated_values = Array1::from_iter((0..n_times).map(|t| value(treated, t)));
        let mut donor_matrix = Array2::zeros((n_times, n_donors));
        for (d_idx, &u) in donor_codes.iter().enumerate() {
            for t in 0..n_times {
                donor_matrix[[t, d_idx]] = value(u, t);
            }
        }

        // the core names a donor by its column; name it by its unit here (too few
        // pre-treatment periods are the core's error)
        if treatment_idx >= 2
            && let Some(name) = donor_codes
                .iter()
                .zip(&donor_units)
                .find(|&(&u, _)| {
                    let first = value(u, 0);
                    (1..treatment_idx).all(|t| value(u, t) == first)
                })
                .map(|(_, name)| name)
        {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "SCPI estimation failed: donor unit '{name}' has the same outcome in every \
                 pre-treatment period; scpi needs variation in every donor to choose the \
                 regularisation threshold rho (drop the unit)"
            ))]));
        }

        // the work of the simulations, bounded before they start (`scpi_work`)
        let sims = request.sims.unwrap_or(200);
        if let Err(v) = crate::tools::limits::current().check_scpi(
            "scpi",
            sims,
            n_times - treatment_idx,
            n_donors,
            matches!(constraint, SCPIConstraint::Lasso { .. }),
        ) {
            return Ok(crate::tools::common::limit_refusal(v));
        }

        let config = SCPIConfig {
            constraint,
            alpha: request.alpha,
            e_method,
            sims,
            seed: self.seed_or_global(request.seed).await,
            variance_method,
            weight_threshold: request.weight_threshold.unwrap_or(0.001),
            ..Default::default()
        };

        let mut result = match run_scpi(
            &treated_values.view(),
            &donor_matrix.view(),
            treatment_idx,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "SCPI estimation failed: {}",
                    e
                ))]));
            }
        };

        if request.cv_folds.is_some() {
            result.warnings.push(
                "cv_folds is deprecated and ignored (the cross-validation variances were removed)"
                    .to_string(),
            );
        }

        // Format output with donor unit names
        let mut output = format!("{}\n", result);
        output.push_str("\nDonor Unit Names (for non-zero weights):\n");
        for (idx, weight) in &result.nonzero_weights {
            if let Some(name) = donor_units.get(*idx) {
                output.push_str(&format!("  {}: {:.4}\n", name, weight));
            }
        }

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// Run Sharp Regression Discontinuity estimation.
    #[tool(
        description = "Run Sharp Regression Discontinuity (RD) estimation by local polynomial regression, with the bias-corrected robust inference of Calonico, Cattaneo & Titiunik (2014) as in R's rdrobust: conventional, bias-corrected and robust estimates, standard errors, p-values and confidence intervals. Without h, h and b are selected as rdrobust::rdbwselect (bwselect: mserd by default, msetwo, msesum, msecomb1, msecomb2, cerrd, certwo, cersum, cercomb1, cercomb2); the output names the source of each bandwidth; vce selects the variance estimator (nearest-neighbour by default, as rdrobust). Rows with missing values are dropped and reported."
    )]
    pub async fn rd_estimate(
        &self,
        Parameters(request): Parameters<RdEstimateRequest>,
    ) -> Result<CallToolResult, McpError> {
        // the option names are checked before the dataset lookup, so a bad name never
        // costs a data read
        let vce = match rd_option(request.vce.as_deref(), VceType::Nn, VceType::parse) {
            Ok(v) => v,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };
        let kernel = match rd_option(
            request.kernel.as_deref(),
            KernelType::Triangular,
            KernelType::parse,
        ) {
            Ok(k) => k,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };
        let bwselect = match rd_option(
            request.bwselect.as_deref(),
            BandwidthMethod::MseRd,
            BandwidthMethod::parse,
        ) {
            Ok(b) => b,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cutoff = request.cutoff.unwrap_or(0.0);

        let config = RdConfig {
            p: request.p.unwrap_or(1),
            q: None, // auto = p + 1
            h: request.h,
            b: request.b,
            kernel,
            bwselect,
            vce,
            level: request.level.unwrap_or(0.95),
            scaleregul: request.scaleregul.unwrap_or(1.0),
            ..Default::default()
        };

        let result = match run_rd(
            dataset,
            &request.outcome,
            &request.running_var,
            cutoff,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "RD estimation failed: {}",
                    e
                ))]));
            }
        };

        // Run identification diagnostics
        let mut output = result.to_string();
        let diag_report = rd_diagnostics(&result);
        output.push_str(&format_diagnostic_warnings(&diag_report));

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// RD density (manipulation) test.
    #[tool(
        description = "Manipulation test for a regression discontinuity design, as R's rddensity::rddensity (Cattaneo, Jansson & Ma 2020): estimates the density of the running variable just left and right of the cutoff by local polynomial fits of its empirical CDF and tests whether they differ (T and two-sided p-value; jackknife variance, triangular kernel, bandwidths selected as rdbwdensity with bwselect = 'comb' by default; repeated values treated as mass points). Also reports binomial tests of the counts in ten windows around the cutoff. A small p-value means units may sort around the cutoff, which threatens the RD design. Rows with a missing running variable are dropped and counted."
    )]
    pub async fn rd_density(
        &self,
        Parameters(request): Parameters<RdDensityRequest>,
    ) -> Result<CallToolResult, McpError> {
        let kernel = tool_try!(parse_option(
            request.kernel.as_deref(),
            DensityKernel::Triangular
        ));
        let vce = tool_try!(parse_option(request.vce.as_deref(), DensityVce::Jackknife));
        let bwselect = tool_try!(parse_option(
            request.bwselect.as_deref(),
            DensityBwSelect::Comb
        ));
        let h = match request.h.as_deref() {
            None => None,
            Some([h]) => Some((*h, *h)),
            Some([l, r]) => Some((*l, *r)),
            Some(other) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "h takes one value (both sides) or two (left, right), not {}",
                    other.len()
                ))]));
            }
        };
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();
        let Some(dataset) = dataset else {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Dataset '{}' not found",
                request.dataset
            ))]));
        };
        let mut config = RdDensityConfig::default();
        config.cutoff = request.cutoff.unwrap_or(0.0);
        config.p = request.p.unwrap_or(2);
        config.kernel = kernel;
        config.vce = vce;
        config.bwselect = bwselect;
        config.h = h;
        config.mass_points = request.mass_points.unwrap_or(true);
        match run_rd_density(&dataset, &request.running_var, config) {
            Ok(r) => Ok(CallToolResult::success(vec![Content::text(r.to_string())])),
            Err(e) => Ok(CallToolResult::error(vec![Content::text(format!(
                "RD density test failed: {e}"
            ))])),
        }
    }

    /// RD plot: binned means and a global polynomial on each side of the cutoff.
    #[tool(
        description = "RD plot as R's rdrobust::rdplot: means of the outcome in evenly spaced bins of the running variable on each side of the cutoff (the number of bins mimics the variance of the outcome, binselect = 'esmv', or 'esmvpr' when many values of the running variable repeat; nbins sets them by hand) and a global polynomial of order p (default 4) fitted on each side. Use it to show the discontinuity before estimating it with rd_estimate; the gap between the curves is descriptive, not an estimate. Rows with a missing value are dropped and counted. Returns a PNG image, the bins and the polynomial coefficients."
    )]
    pub async fn rd_plot(
        &self,
        Parameters(request): Parameters<RdPlotRequest>,
    ) -> Result<CallToolResult, McpError> {
        let nbins = match request.nbins.as_deref() {
            None => None,
            Some([n]) => Some((*n, *n)),
            Some([l, r]) => Some((*l, *r)),
            Some(other) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "nbins takes one value (both sides) or two (left, right), not {}",
                    other.len()
                ))]));
            }
        };
        let dataset = self.datasets.read().await.get(&request.dataset).cloned();
        let Some(dataset) = dataset else {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Dataset '{}' not found",
                request.dataset
            ))]));
        };
        let mut config = RdPlotConfig::default();
        config.cutoff = request.cutoff.unwrap_or(0.0);
        config.p = request.p.unwrap_or(4);
        config.nbins = nbins;
        let result = match run_rd_plot(&dataset, &request.outcome, &request.running_var, config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "RD plot failed: {e}"
                ))]));
            }
        };
        let mut chart_config = ChartConfig::default();
        chart_config.title = request.title;
        chart_config.x_label = Some(request.running_var.clone());
        chart_config.y_label = Some(request.outcome.clone());
        let points: Vec<(f64, f64)> = result.bins.iter().map(|b| (b.mid, b.mean_y)).collect();
        let chart = match rd_plot_chart(
            &points,
            &result.curve_left,
            &result.curve_right,
            result.cutoff,
            chart_config,
        ) {
            Ok(c) => c,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "RD plot failed: {e}"
                ))]));
            }
        };
        let mut text = result.to_string();
        text.push_str("\nBins (midpoint: mean of the outcome, n):\n");
        for b in result.bins.iter().take(RD_PLOT_BINS_LISTED) {
            text.push_str(&format!("  {:.4}: {:.4} ({})\n", b.mid, b.mean_y, b.n));
        }
        if result.bins.len() > RD_PLOT_BINS_LISTED {
            text.push_str(&format!(
                "  and {} more\n",
                result.bins.len() - RD_PLOT_BINS_LISTED
            ));
        }
        Ok(CallToolResult::success(vec![
            Content::text(text),
            chart_content(chart.image_base64, chart.svg),
        ]))
    }

    /// Compute RD bandwidth only.
    #[tool(
        description = "Select RD bandwidths h and b as rdrobust::rdbwselect (the ten bwselect methods, kernel, p, scaleregul) without estimating; returns h and b left and right, the observations inside h, the pilot bandwidth and mass-point information."
    )]
    pub async fn rd_bw(
        &self,
        Parameters(request): Parameters<RdBandwidthRequest>,
    ) -> Result<CallToolResult, McpError> {
        // the option names are checked before the dataset lookup
        let kernel = match rd_option(
            request.kernel.as_deref(),
            KernelType::Triangular,
            KernelType::parse,
        ) {
            Ok(k) => k,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };
        let bwselect = match rd_option(
            request.bwselect.as_deref(),
            BandwidthMethod::MseRd,
            BandwidthMethod::parse,
        ) {
            Ok(b) => b,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cutoff = request.cutoff.unwrap_or(0.0);
        let config = RdConfig {
            p: request.p.unwrap_or(1),
            kernel,
            bwselect,
            scaleregul: request.scaleregul.unwrap_or(1.0),
            ..Default::default()
        };

        let result = match rd_bandwidth_with(
            dataset,
            &request.outcome,
            &request.running_var,
            None,
            cutoff,
            &config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "RD bandwidth selection failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Fuzzy Regression Discontinuity estimation.
    #[tool(
        description = "Run Fuzzy Regression Discontinuity estimation, for designs where the treatment probability (not assignment) jumps at the cutoff. Fits the outcome and the treatment on one bandwidth and reports the Wald ratio (LATE) with its joint conventional standard error and the bias-corrected robust estimate and interval, as rdrobust(fuzzy = ), plus the first-stage jump and F statistic (warning below 10). Without h, h and b are selected on the outcome as rdrobust::rdbwselect (bwselect: mserd by default, msetwo, msesum, msecomb1, msecomb2, cerrd, certwo, cersum, cercomb1, cercomb2); the output names the source of each bandwidth."
    )]
    pub async fn rd_fuzzy(
        &self,
        Parameters(request): Parameters<FuzzyRdRequest>,
    ) -> Result<CallToolResult, McpError> {
        // the option names are checked before the dataset lookup, so a bad name never
        // costs a data read
        let vce = match rd_option(request.vce.as_deref(), VceType::Nn, VceType::parse) {
            Ok(v) => v,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };
        let kernel = match rd_option(
            request.kernel.as_deref(),
            KernelType::Triangular,
            KernelType::parse,
        ) {
            Ok(k) => k,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };
        let bwselect = match rd_option(
            request.bwselect.as_deref(),
            BandwidthMethod::MseRd,
            BandwidthMethod::parse,
        ) {
            Ok(b) => b,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cutoff = request.cutoff.unwrap_or(0.0);

        let config = RdConfig {
            p: request.p.unwrap_or(1),
            q: None,
            h: request.h,
            b: request.b,
            kernel,
            bwselect,
            vce,
            level: request.level.unwrap_or(0.95),
            scaleregul: request.scaleregul.unwrap_or(1.0),
            ..Default::default()
        };

        let result = match run_fuzzy_rd(
            dataset,
            &request.outcome,
            &request.running_var,
            &request.treatment,
            cutoff,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Fuzzy RD estimation failed: {}",
                    e
                ))]));
            }
        };

        // Run identification diagnostics on the outcome RD
        let mut output = result.to_string();
        let diag_report = rd_diagnostics(&result.outcome_rd);
        output.push_str(&format_diagnostic_warnings(&diag_report));

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// Run Multi-Cutoff Regression Discontinuity estimation.
    #[tool(
        description = "Run Multi-Cutoff Regression Discontinuity (rdmulti) estimation. Handles RD designs with multiple cutoffs (different thresholds) sharing the same running variable. Estimates cutoff-specific effects and optionally pools them into a single weighted estimate. Includes a heterogeneity test for whether effects differ across cutoffs. Reference: Cattaneo, Titiunik & Vazquez-Bare (2020). Each cutoff-specific estimate is rdrobust's bias-corrected estimate with its robust standard error; vce selects the variance estimator. Without a bandwidth, each cutoff's h and b are selected as rdrobust::rdbwselect (bwselect: mserd by default, msetwo, msesum, msecomb1, msecomb2, cerrd, certwo, cersum, cercomb1, cercomb2)."
    )]
    pub async fn rd_multi(
        &self,
        Parameters(request): Parameters<RdMultiRequest>,
    ) -> Result<CallToolResult, McpError> {
        let pooling_weights = tool_try!(parse_option(
            request.pooling_weights.as_deref(),
            PoolingWeights::SampleSize
        ));
        // the option names are checked before the dataset lookup, so a bad name never
        // costs a data read
        let vce = match rd_option(request.vce.as_deref(), VceType::Nn, VceType::parse) {
            Ok(v) => v,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };
        let kernel = match rd_option(
            request.kernel.as_deref(),
            KernelType::Triangular,
            KernelType::parse,
        ) {
            Ok(k) => k,
            Err(m) => return Ok(CallToolResult::error(vec![Content::text(m)])),
        };
        let bwselect = tool_try!(rd_option(
            request.bwselect.as_deref(),
            BandwidthMethod::MseRd,
            BandwidthMethod::parse
        ));

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        if request.cutoffs.is_empty() {
            return Ok(CallToolResult::error(vec![Content::text(
                "At least one cutoff value must be specified in 'cutoffs'.",
            )]));
        }

        // Determine bandwidth specification
        let bandwidth = if let Some(bws) = &request.bandwidths {
            if bws.len() != request.cutoffs.len() {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Number of bandwidths ({}) must match number of cutoffs ({})",
                    bws.len(),
                    request.cutoffs.len()
                ))]));
            }
            RdMultiBandwidth::PerCutoff(bws.clone())
        } else if let Some(h) = request.bandwidth {
            RdMultiBandwidth::Global(h)
        } else {
            RdMultiBandwidth::PerCutoffOptimal
        };

        let mut config = RdMultiConfig::default();
        config.cutoffs = request.cutoffs.clone();
        config.bandwidth = bandwidth;
        config.kernel = kernel;
        config.p = request.p.unwrap_or(1);
        config.q = None;
        config.pooled = request.pooled.unwrap_or(true);
        config.pooling_weights = pooling_weights;
        config.bwselect = bwselect;
        config.scaleregul = request.scaleregul.unwrap_or(1.0);
        config.vce = vce;
        config.level = request.level.unwrap_or(0.95);
        config.test_heterogeneity = request.test_heterogeneity.unwrap_or(true);

        let result: RdMultiResult = match run_rd_multi_dataset(
            dataset,
            &request.outcome,
            &request.running_var,
            request.cutoff_col.as_deref(),
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Multi-cutoff RD estimation failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Difference-in-Differences estimation.
    #[tool(
        description = "Run Difference-in-Differences (DiD) estimation. Estimates causal treatment effects by comparing treated vs control groups before and after treatment, with optional controls and clustered SEs. For staggered treatment adoption across multiple periods, use staggered_did instead."
    )]
    pub async fn diff_in_diff(
        &self,
        Parameters(request): Parameters<DiDRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let control_refs: Option<Vec<&str>> = request
            .controls
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());
        let result = match run_did(
            dataset,
            &request.dep_var,
            &request.treatment_var,
            &request.post_var,
            control_refs.as_deref(),
            request.cluster_var.as_deref(),
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "DiD estimation failed: {}",
                    e
                ))]));
            }
        };

        // Run identification diagnostics
        let mut output = result.to_string();
        let diag_report = did_diagnostics(&result);
        output.push_str(&format_diagnostic_warnings(&diag_report));

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }

    /// E-value sensitivity analysis for unmeasured confounding.
    #[tool(
        description = "Compute E-values for sensitivity analysis to unmeasured confounding (VanderWeele & Ding 2017). The E-value is the minimum strength of association that an unmeasured confounder would need with both treatment and outcome to fully explain away an observed effect. Supports risk ratios (RR), odds ratios (OR), hazard ratios (HR), standardized mean differences (SMD), and risk differences (RD). A large E-value means considerable confounding would be needed to explain away the effect. Returns E-value for point estimate and confidence interval limit closest to null."
    )]
    pub async fn evalue(
        &self,
        Parameters(request): Parameters<EValueRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::regression::{evalue_hr, evalue_or, evalue_rd, evalue_rr_ci, evalue_smd};

        let effect_type = tool_try!(parse_choice(
            &EFFECT_MEASURE,
            Some(request.effect_type.as_str()),
            EffectMeasure::Rr
        ));

        let result = match effect_type {
            EffectMeasure::Rr => evalue_rr_ci(request.point, request.ci_lower, request.ci_upper),
            EffectMeasure::Or => {
                let rare = request.rare.unwrap_or(true);
                evalue_or(request.point, request.ci_lower, request.ci_upper, rare)
            }
            EffectMeasure::Hr => {
                let rare = request.rare.unwrap_or(true);
                evalue_hr(request.point, request.ci_lower, request.ci_upper, rare)
            }
            EffectMeasure::Smd => evalue_smd(request.point, request.se),
            EffectMeasure::Rd => {
                let Some(baseline) = request.baseline_risk else {
                    return Ok(CallToolResult::error(vec![Content::text(
                        "effect_type 'rd' needs baseline_risk (the outcome risk among the unexposed)",
                    )]));
                };
                evalue_rd(request.point, baseline, request.se)
            }
        };

        match result {
            Ok(r) => Ok(CallToolResult::success(vec![Content::text(r.to_string())])),
            Err(e) => Ok(CallToolResult::error(vec![Content::text(format!(
                "E-value calculation failed: {}",
                e
            ))])),
        }
    }

    /// Run general GMM IV estimation (Hansen 1982).
    #[tool(
        description = "Estimate a linear IV model by GMM as R's gmm::gmm: two-step (default), iterated or continuously updated (CUE) estimation, or one step with a fixed weighting matrix; moment covariance HAC (default: Bartlett weights with floor(4 (n/100)^(2/9)) lags and no prewhitening, as gmm(kernel = 'Bartlett', bw = m + 1, prewhite = 0); gmm's own default, the Quadratic Spectral kernel with Andrews bandwidth and prewhitening, is not implemented), MDS (heteroskedasticity-robust), iid (2SLS) or fixed; z-statistics and Hansen's J test of the over-identifying restrictions (optimal W only)."
    )]
    pub async fn gmm_iv(
        &self,
        Parameters(request): Parameters<GeneralGmmIvRequest>,
    ) -> Result<CallToolResult, McpError> {
        let method = tool_try!(parse_option(request.method.as_deref(), GmmMethod::TwoStep));
        let vcov = tool_try!(parse_option(request.vcov.as_deref(), GmmVcov::HAC));
        let kernel = tool_try!(parse_option(request.kernel.as_deref(), HacKernel::Bartlett));
        let weight_matrix = match &request.weight_matrix {
            None => None,
            Some(w) => {
                let k = request.z.len();
                let q = k + 1;
                if w.len() != q * q {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "weight_matrix has {} entries; with {k} z columns plus the constant it must be a {q} x {q} matrix ({} entries, row-major)",
                        w.len(),
                        q * q
                    ))]));
                }
                Some(tool_try!(
                    ndarray::Array2::from_shape_vec((q, q), w.clone())
                        .map_err(|e| format!("weight_matrix: {e}"))
                ))
            }
        };
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let x_refs: Vec<&str> = request.x.iter().map(|s| s.as_str()).collect();
        let z_refs: Vec<&str> = request.z.iter().map(|s| s.as_str()).collect();

        let config = GeneralGmmConfig {
            method,
            vcov,
            kernel,
            bandwidth: request.bandwidth,
            weight_matrix,
            ..Default::default()
        };

        let result: GeneralGmmResult =
            match run_gmm_iv(dataset, &request.y, &x_refs, &z_refs, Some(config)) {
                Ok(r) => r,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "GMM IV estimation failed: {}",
                        e
                    ))]));
                }
            };
        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Longitudinal Targeted Maximum Likelihood Estimation (LTMLE) for time-varying treatments.
    #[tool(
        description = "Estimate the counterfactual mean of a treatment regime over several time points by longitudinal TMLE as R's ltmle (Lendle et al. 2017): sequential regressions of the outcome and logistic treatment models on the full covariate and treatment history, targeting with the clever covariate I(follows regime)/cumulative g bounded by gbounds, and influence-curve SEs (ltmle variance.method = 'ic'); ltmle's default 'tmle' variance is not implemented. Regimes: always or never treat, or a threshold rule A_t = 1{L_t > c}; the ATE contrasts two regimes. Columns must not contain missing values (p2a has no censoring node); integer and boolean columns are accepted."
    )]
    pub async fn ltmle(
        &self,
        Parameters(request): Parameters<LtmleRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::econometrics::ltmle::{Regime, RegimeKind};
        use p2a_core::econometrics::{LtmleConfig, LtmleData, LtmleQModel, run_ltmle};
        let q_model = tool_try!(parse_option(
            request.q_model.as_deref(),
            LtmleQModel::Logistic
        ));
        let regime_kind = tool_try!(parse_option(request.regime.as_deref(), RegimeKind::Always));
        let contrast_kind = tool_try!(parse_choice(
            &LTMLE_CONTRAST,
            request.contrast.as_deref(),
            ContrastKind::Never
        ));
        let any_dynamic =
            regime_kind == RegimeKind::Dynamic || contrast_kind == ContrastKind::Dynamic;
        if !any_dynamic
            && (request.dynamic_columns.is_some() || request.dynamic_threshold.is_some())
        {
            return Ok(CallToolResult::error(vec![Content::text(
                "dynamic_columns and dynamic_threshold are only used with regime or contrast 'dynamic'",
            )]));
        }
        let contrast_as_regime = match contrast_kind {
            ContrastKind::Never => Some(RegimeKind::Never),
            ContrastKind::Always => Some(RegimeKind::Always),
            ContrastKind::Dynamic => Some(RegimeKind::Dynamic),
            ContrastKind::None => None,
        };
        if contrast_as_regime == Some(regime_kind) {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "regime and contrast are the same ('{}'); choose another contrast or 'none'",
                LTMLE_CONTRAST.canonical(contrast_kind)
            ))]));
        }
        let make = |kind: RegimeKind| {
            let dynamic = kind == RegimeKind::Dynamic;
            Regime::from_kind(
                kind,
                if dynamic {
                    request.dynamic_columns.as_deref()
                } else {
                    None
                },
                if dynamic {
                    request.dynamic_threshold
                } else {
                    None
                },
            )
            .map_err(option_message)
        };
        let intervention = tool_try!(make(regime_kind));
        let contrast = match contrast_as_regime {
            None => None,
            Some(k) => Some(tool_try!(make(k))),
        };

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        // Validate inputs
        let t_max = request.outcomes.len();
        if t_max < 2 {
            return Ok(CallToolResult::error(vec![Content::text(
                "LTMLE requires at least 2 time points. For single time point, use standard TMLE.",
            )]));
        }
        if request.treatments.len() != t_max || request.covariates.len() != t_max {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Number of time points must be consistent: outcomes={}, treatments={}, covariates={}",
                request.outcomes.len(),
                request.treatments.len(),
                request.covariates.len()
            ))]));
        }

        // p2a's LTMLE has no censoring node, so a missing value is a tool error naming the
        // column (NaPolicy::Fail): dropping the row would change the sample of every time point.
        let n = dataset.df().height();
        let cov_lists: Vec<Vec<&str>> = request
            .covariates
            .iter()
            .map(|list| list.split(',').map(str::trim).collect())
            .collect();
        for names_t in &cov_lists {
            let k = names_t.len();
            if n.checked_mul(k)
                .is_none_or(|total| total > MAX_MATRIX_ELEMENTS)
            {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Covariate matrix dimensions too large: {} rows x {} covariates exceeds limit of {} elements.",
                    n, k, MAX_MATRIX_ELEMENTS
                ))]));
            }
        }
        let outcome = request.outcomes[t_max - 1].as_str();
        // LtmleData::from_dataset refuses an outcome or treatment listed as a covariate of the
        // wrong time point
        let treatment_refs: Vec<&str> = request.treatments.iter().map(String::as_str).collect();
        let cov_refs: Vec<&[&str]> = cov_lists.iter().map(Vec::as_slice).collect();
        let data = match LtmleData::from_dataset(dataset, outcome, &treatment_refs, &cov_refs) {
            Ok(d) => d,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "LTMLE: {e}"
                ))]));
            }
        };
        let mut warnings: Vec<String> = Vec::new();
        let unused: Vec<&str> = request.outcomes[..t_max - 1]
            .iter()
            .map(String::as_str)
            .filter(|o| *o != outcome)
            .collect();
        if !unused.is_empty() {
            warnings.push(format!(
                "outcomes {} are not used: p2a's LTMLE models the outcome at the last time point only",
                unused.join(", ")
            ));
        }

        let config = LtmleConfig {
            intervention,
            contrast,
            q_model,
            gbounds: (
                request.ps_lower.unwrap_or(0.01),
                request.ps_upper.unwrap_or(1.0),
            ),
            ..Default::default()
        };

        let result = match run_ltmle(&data, config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "LTMLE estimation failed: {}",
                    e
                ))]));
            }
        };

        let mut text = result.to_string();
        crate::tools::common::append_notes(&mut text, None, &warnings);
        Ok(CallToolResult::success(vec![Content::text(text)]))
    }

    /// Compute average marginal effects from regression models.
    #[tool(
        description = "Compute average marginal effects (AME) from regression models. For OLS, marginal effects equal coefficients. For Logit/Probit, effects are averaged across observations accounting for nonlinearity, and each 0/1 regressor also gets the average change in the probability from 0 to 1 (the AME of a 0/1 regressor is a slope, not that change). Returns effects, standard errors, z-values, p-values, and confidence intervals."
    )]
    pub async fn marginal_effects(
        &self,
        Parameters(request): Parameters<MarginalEffectsRequest>,
    ) -> Result<CallToolResult, McpError> {
        let model_type = tool_try!(parse_choice(
            &MARGINAL_MODEL,
            request.model.as_deref(),
            MarginalModel::Ols
        ));
        use p2a_core::regression::marginal_effects;

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let x_refs: Vec<&str> = request.x.iter().map(|s| s.as_str()).collect();

        let result = match marginal_effects(dataset, &request.y, &x_refs, model_type) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Marginal effects computation failed: {}",
                    e
                ))]));
            }
        };

        let mut text = result.to_string();
        if matches!(model_type, MarginalModel::Logit | MarginalModel::Probit) {
            match binary_changes(dataset, &result, &request.y, &x_refs) {
                Ok(note) => text.push_str(&note),
                Err(e) => text.push_str(&format!(
                    "\nThe 0-to-1 changes of the 0/1 regressors could not be computed: {e}"
                )),
            }
        }
        Ok(CallToolResult::success(vec![Content::text(text)]))
    }

    /// Run Regression Standardization (G-computation) for causal effect estimation.
    #[tool(
        description = "Estimate causal effects using regression standardization (G-computation/parametric g-formula). Fits an outcome model and averages predictions under different treatment values over the covariate distribution. Supports ATE (Average Treatment Effect), ATT (on Treated), ATC (on Controls); bootstrap, delta-method and sandwich SEs over the estimand's units, the bootstrap seeded by the session seed (default 42). Returns effect estimate, potential outcomes E[Y(1)] and E[Y(0)], confidence intervals, and for binary outcomes: risk ratio, odds ratio, and NNT."
    )]
    pub async fn regression_standardization(
        &self,
        Parameters(request): Parameters<StdRegRequest>,
    ) -> Result<CallToolResult, McpError> {
        let model_type = tool_try!(parse_option(
            request.model_type.as_deref(),
            StdRegModel::Linear
        ));
        let estimand = tool_try!(parse_option(
            request.estimand.as_deref(),
            StdRegEstimand::ATE
        ));
        let se_method = tool_try!(parse_option(
            request.se_method.as_deref(),
            SEMethod::Bootstrap
        ));
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let cov_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();

        let mut config = StdRegConfig::default();
        config.model_type = model_type;
        config.estimand = estimand;
        config.se_method = se_method;
        config.n_bootstrap = request.n_bootstrap.unwrap_or(999);
        config.confidence_level = request.confidence_level.unwrap_or(0.95);
        config.include_interactions = request.interactions.unwrap_or(false);
        config.seed = Some(self.seed_for(None).await);
        config.max_iter = 100;
        config.tolerance = 1e-8;

        let result = match run_stdreg(
            dataset,
            &request.outcome,
            &request.treatment,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Regression standardization failed: {}",
                    e
                ))]));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Sensitivity analysis for unmeasured confounding (sensemakr).
    #[tool(
        description = "Run sensitivity analysis for unmeasured confounding (Cinelli & Hazlett 2020). Computes robustness value (RV) - the minimum confounding strength needed to nullify the treatment effect. Key outputs: (1) Partial R²: how much variance treatment explains in outcome, (2) RV_q: confounding needed to reduce effect by q%, (3) RV_alpha: confounding needed to make effect insignificant, (4) Benchmark bounds: adjusted estimates under various confounding scenarios. Essential for causal inference to assess how robust findings are to unmeasured confounding."
    )]
    pub async fn sensemakr(
        &self,
        Parameters(request): Parameters<SensemakrRequest>,
    ) -> Result<CallToolResult, McpError> {
        use p2a_core::regression::{CovarianceType, generate_contour_data, run_ols, run_sensemakr};

        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let covariate_refs: Vec<&str> = request.covariates.iter().map(|s| s.as_str()).collect();
        let benchmark_refs: Option<Vec<&str>> = request
            .benchmark_covariates
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());

        let q = request.q.unwrap_or(1.0);
        let alpha = request.alpha.unwrap_or(0.05);

        let result = match run_sensemakr(
            dataset,
            &request.y,
            &request.treatment,
            &covariate_refs,
            benchmark_refs.as_deref(),
            request.kd,
            request.ky,
            q,
            alpha,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Sensitivity analysis failed: {}",
                    e
                ))]));
            }
        };

        let mut output = result.to_string();
        if request.contour_data.unwrap_or(false) {
            // sensemakr's adjusted estimates come from the classical lm fit
            let mut x_cols: Vec<&str> = vec![request.treatment.as_str()];
            x_cols.extend(covariate_refs.iter());
            let contour = run_ols(dataset, &request.y, &x_cols, true, CovarianceType::Standard)
                .and_then(|ols| {
                    generate_contour_data(&ols, &request.treatment, Some(20), Some(0.5))
                });
            let contour = match contour {
                Ok(c) => c,
                Err(e) => {
                    return Ok(CallToolResult::error(vec![Content::text(format!(
                        "contour data: {e}"
                    ))]));
                }
            };
            let grid = serde_json::json!({
                "r2dz_x": contour.r2_xz_values,
                "r2yz_dx": contour.r2_yd_values,
                "adjusted_estimates": contour.adjusted_estimates,
            });
            output.push_str(&format!(
                "\nContour data (sensemakr adjusted estimates of {}, reduce = TRUE, from the classical-SE OLS fit; rows R²(D~Z|X) = r2dz_x, columns R²(Y~Z|D,X) = r2yz_dx, sensemakr::ovb_contour_plot's sensitivity.of = \"estimate\"):\n{}\n",
                request.treatment, grid
            ));
        }

        Ok(CallToolResult::success(vec![Content::text(output)]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The next step the matching reply names is a regression_ols call the request accepts
    /// once the outcome is filled in: the matched sample, the treatment and the weights.
    #[test]
    fn the_matching_reply_names_a_regression_ols_call() {
        let line = super::effect_call_line("lalonde_matched", "treat");
        let start = line.find("regression_ols(").expect(&line) + "regression_ols(".len();
        let inner = &line[start..start + line[start..].find(')').expect(&line)];
        let mut args = serde_json::Map::new();
        for pair in inner.split(", ").filter(|p| p.contains(" = ")) {
            let (k, v) = pair.split_once(" = ").expect(inner);
            let v = v.trim();
            let value = if let Some(list) = v.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
                serde_json::json!([list.trim_matches('\'')])
            } else if v == "<outcome>" {
                serde_json::json!("re78")
            } else {
                serde_json::json!(v.trim_matches('\''))
            };
            args.insert(k.trim().to_string(), value);
        }
        let req: crate::tools::requests::regression::OlsRequest =
            serde_json::from_value(serde_json::Value::Object(args)).expect(&line);
        assert_eq!(req.dataset, "lalonde_matched");
        assert_eq!(req.x, ["treat"]);
        assert_eq!(req.weights.as_deref(), Some("weights"));
        assert!(line.contains("<outcome>"), "{line}");
    }
    /// The balance line names a call viz_balance accepts.
    #[test]
    fn the_matching_reply_names_a_viz_balance_call() {
        let line = super::balance_call_line("lalonde_matched_balance", 9, true);
        let start = line.find("viz_balance(").expect(&line) + "viz_balance(".len();
        let inner = &line[start..start + line[start..].find(')').expect(&line)];
        let mut args = serde_json::Map::new();
        for pair in inner.split(", ") {
            let (k, v) = pair.split_once(" = ").expect(inner);
            args.insert(
                k.trim().to_string(),
                serde_json::json!(v.trim().trim_matches('\'')),
            );
        }
        let req: crate::tools::requests::viz::BalancePlotRequest =
            serde_json::from_value(serde_json::Value::Object(args)).expect(&line);
        assert_eq!(req.dataset, "lalonde_matched_balance");
    }

    fn lalonde() -> DataFrame {
        p2a_core::data::DataLoader::load_csv(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/examples/lalonde.csv"
        ))
        .unwrap()
    }

    const LALONDE_COVARIATES: [&str; 7] =
        ["age", "educ", "race", "married", "nodegree", "re74", "re75"];

    fn match_lalonde(server: &AnalyticsServer, rt: &tokio::runtime::Runtime) -> CallToolResult {
        rt.block_on(
            server.propensity_matching(Parameters(
                serde_json::from_value(json!({
                    "dataset": "lalonde", "treatment": "treat", "covariates": LALONDE_COVARIATES
                }))
                .unwrap(),
            )),
        )
        .unwrap()
    }

    /// The balance table holds the result's before and after statistics, one row per covariate
    /// (level indicators included), in the printed order.
    #[test]
    fn the_balance_table_holds_the_results_statistics() {
        use p2a_core::econometrics::matching::match_it;
        let ds = p2a_core::Dataset::new(lalonde());
        let result = match_it(
            &ds,
            "treat",
            &LALONDE_COVARIATES,
            MatchMethod::NearestNeighbor {
                ratio: 1,
                caliper: None,
                replace: false,
            },
            None,
        )
        .unwrap();
        let table = super::balance_table(&result).unwrap();
        assert!(super::is_balance_table(&table));
        let df = table.df();
        let col = |c: &str| -> Vec<f64> {
            df.column(c)
                .unwrap()
                .f64()
                .unwrap()
                .into_iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect()
        };
        let names: Vec<String> = df
            .column("covariate")
            .unwrap()
            .str()
            .unwrap()
            .into_iter()
            .map(|v| v.unwrap().to_string())
            .collect();
        let before = &result.balance_before.covariates;
        let after = &result.balance_after.covariates;
        assert_eq!(
            names,
            before.iter().map(|b| b.name.clone()).collect::<Vec<_>>()
        );
        let same = |got: Vec<f64>, want: Vec<f64>| {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!(g == w || (g.is_nan() && w.is_nan()), "{g} vs {w}");
            }
        };
        same(
            col("smd_before"),
            before.iter().map(|b| b.std_diff).collect(),
        );
        same(col("smd_after"), after.iter().map(|b| b.std_diff).collect());
        same(
            col("var_ratio_before"),
            before.iter().map(|b| b.var_ratio).collect(),
        );
        same(
            col("var_ratio_after"),
            after.iter().map(|b| b.var_ratio).collect(),
        );
        same(
            col("ecdf_max_before"),
            before.iter().map(|b| b.ecdf_max).collect(),
        );
        same(
            col("ecdf_max_after"),
            after.iter().map(|b| b.ecdf_max).collect(),
        );
    }

    /// Matching saves its balance table next to the matched sample and names the plot call;
    /// a second run replaces it under the same name.
    #[test]
    fn matching_saves_its_balance_table() {
        let (rt, server) = server_with(vec![("lalonde", lalonde())]);
        for _ in 0..2 {
            let r = match_lalonde(&server, &rt);
            assert_ne!(r.is_error, Some(true), "{}", text(&r));
            assert!(
                text(&r).contains("viz_balance(dataset = 'lalonde_matched_balance')"),
                "{}",
                text(&r)
            );
        }
        let map = rt.block_on(server.datasets.read());
        assert!(super::is_balance_table(&map["lalonde_matched_balance"]));
        assert!(!map.contains_key("lalonde_matched_balance_2"));
    }

    /// The tier1 chat does not offer viz_balance, so there the reply names the call that shows
    /// the balance table instead of one the model cannot make.
    #[cfg(feature = "llm")]
    #[test]
    fn in_tier1_mode_the_matching_reply_shows_the_balance_table() {
        let (rt, server) = server_with(vec![("lalonde", lalonde())]);
        let server = server.with_llm_tool_mode(crate::config::LlmToolMode::Tier1);
        let r = match_lalonde(&server, &rt);
        assert_ne!(r.is_error, Some(true), "{}", text(&r));
        let rows = rt.block_on(server.datasets.read())["lalonde_matched_balance"]
            .df()
            .height();
        let want = format!("head_dataset(dataset = 'lalonde_matched_balance', n = {rows})");
        assert!(text(&r).contains(&want), "{}", text(&r));
        assert!(!text(&r).contains("viz_balance("), "{}", text(&r));
    }

    /// Later turns see only the first 2,000 bytes of an earlier tool result, so the saved
    /// datasets and the calls to run next come first in the matching reply.
    #[cfg(feature = "llm")]
    #[test]
    fn the_matching_reply_names_its_tables_and_next_calls_up_front() {
        let (rt, server) = server_with(vec![("lalonde", lalonde())]);
        let r = match_lalonde(&server, &rt);
        let full = text(&r);
        assert!(full.len() > 2_000, "{}", full.len());
        let seen = crate::llm::truncate_tool_result(&full, 2_000);
        for want in [
            "Matched sample saved as 'lalonde_matched'",
            "viz_balance(dataset = 'lalonde_matched_balance')",
            "regression_ols(dataset = 'lalonde_matched'",
        ] {
            assert!(
                seen.contains(want),
                "{want} not in the first 2,000 bytes:\n{seen}"
            );
        }
    }

    /// A dataset that merely has the balance table's name is kept; the table goes next to it.
    #[test]
    fn matching_never_overwrites_a_dataset_named_like_its_balance_table() {
        let mine = DataFrame::new(vec![Series::new("x".into(), [1.0, 2.0]).into()]).unwrap();
        let (rt, server) = server_with(vec![
            ("lalonde", lalonde()),
            ("lalonde_matched_balance", mine),
        ]);
        let r = match_lalonde(&server, &rt);
        assert!(
            text(&r).contains("viz_balance(dataset = 'lalonde_matched_balance_2')"),
            "{}",
            text(&r)
        );
        let map = rt.block_on(server.datasets.read());
        assert_eq!(
            map["lalonde_matched_balance"].df().get_column_names(),
            ["x"]
        );
        assert!(super::is_balance_table(&map["lalonde_matched_balance_2"]));
    }

    use crate::tools::common::test_support::{server_with, text};
    use p2a_core::polars::prelude::{DataFrame, DataType, NamedFrom, Series};
    use p2a_validation::Case;
    use serde_json::{Value, json};

    /// The case and a server holding its dataset as `rd`.
    fn case_server(id: &str) -> (Case, tokio::runtime::Runtime, AnalyticsServer) {
        let case = Case::load(id);
        let df = p2a_core::data::DataLoader::load_csv(case.dataset_path()).unwrap();
        let (rt, server) = server_with(vec![("rd", df)]);
        (case, rt, server)
    }

    /// `rd_sim.csv` as data only (no R value is compared).
    fn rd_frame() -> DataFrame {
        p2a_core::data::DataLoader::load_csv(p2a_validation::repo_path(
            "validation/datasets/generated/rd_sim.csv",
        ))
        .unwrap()
    }

    /// `col` cast to Float64 with the listed rows set to null.
    fn with_nulls(df: &DataFrame, col: &str, rows: &[usize]) -> DataFrame {
        let mut df = df.clone();
        let cast = df.column(col).unwrap().cast(&DataType::Float64).unwrap();
        let mut vals: Vec<Option<f64>> = cast.f64().unwrap().into_iter().collect();
        for &r in rows {
            vals[r] = None;
        }
        df.with_column(Series::new(col.into(), vals)).unwrap();
        df
    }

    /// One row of the RD estimate table (core's `Display` format).
    fn rd_row(label: &str, est: f64, se: f64, p: f64, ci: &[f64]) -> String {
        format!(
            "{:<20} {:>12.4} {:>12.4} {:>10.2} {:>10.4}  [{:>8.4}, {:>8.4}]",
            label,
            est,
            se,
            est / se,
            p,
            ci[0],
            ci[1]
        )
    }

    /// The Conventional and Robust rows of an rdrobust run `<prefix>_*`.
    fn rows(case: &Case, prefix: &str) -> [String; 2] {
        let v = |k: &str| case.scalar(&format!("{prefix}_{k}"));
        let ci = |k: &str| case.vector(&format!("{prefix}_{k}"));
        [
            rd_row(
                "Conventional",
                v("coef_conv"),
                v("se_conv"),
                v("p_conv"),
                &ci("ci_conv"),
            ),
            rd_row(
                "Robust",
                v("coef_bc"),
                v("se_robust"),
                v("p_robust"),
                &ci("ci_robust"),
            ),
        ]
    }

    /// `base` with the keys of `extra` added or replaced.
    fn merged(base: Value, extra: Value) -> Value {
        let mut v = base;
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    }

    /// A server holding the CSV `path` (repo-relative) as `name`.
    fn csv_server(name: &str, path: &str) -> (tokio::runtime::Runtime, AnalyticsServer) {
        let df = p2a_core::data::DataLoader::load_csv(p2a_validation::repo_path(path)).unwrap();
        server_with(vec![(name, df)])
    }

    #[test]
    fn test_validate_mcp_diff_in_diff_controls() {
        // lm(performance ~ training_group * post_training + tenure) with CR1 SEs clustered on
        // employee_id (case did_2x2_training). Fails before: the request had no controls.
        let (case, rt, server) = case_server("did_2x2_training");
        let req: DiDRequest = serde_json::from_value(json!({
            "dataset": "rd", "dep_var": "performance", "treatment_var": "training_group",
            "post_var": "post_training", "controls": ["tenure"], "cluster_var": "employee_id"
        }))
        .unwrap();
        let r = rt.block_on(server.diff_in_diff(Parameters(req))).unwrap();
        let out = text(&r);
        assert_ne!(r.is_error, Some(true), "{out}");
        let term = "training_group:post_training";
        let att = case.named("tenure_coef", term);
        let se = case.named("tenure_se_cl", term);
        // The text prints both to 4 decimals: parse them and compare within half a unit in
        // the fourth decimal (plus the README tolerance at n = 1200).
        let rest = out
            .split_once("ATT = ")
            .map(|(_, r)| r)
            .unwrap_or_else(|| panic!("no ATT line\n{out}"));
        let (att_txt, rest) = rest.split_once(" (SE: ").expect("ATT (SE: ...)");
        let se_txt = rest.split_once(',').expect("SE: <v>,").0;
        let (got_att, got_se): (f64, f64) = (
            att_txt.trim().parse().unwrap(),
            se_txt.trim().parse().unwrap(),
        );
        assert!(
            (got_att - att).abs() <= 5e-5 + 1e-8 * att.abs(),
            "ATT {got_att} vs R {att}\n{out}"
        );
        assert!(
            (got_se - se).abs() <= 5e-5 + 1e-6 * se.abs(),
            "SE {got_se} vs R {se}\n{out}"
        );
        let nc = case.scalar("n_clusters");
        assert!(
            out.contains(&format!("Clustered SEs: employee_id ({nc} clusters)")),
            "{out}"
        );
    }

    #[test]
    fn test_mcp_stdreg_and_staggered_seeded_without_set_seed() {
        // Fails before: both tools drew OS entropy (stdreg) or thread_rng (staggered DiD)
        // when the session had no seed.
        let (rt, server) = csv_server("s", "validation/datasets/generated/stdreg_sim.csv");
        let run = || {
            let req: StdRegRequest = serde_json::from_value(json!({
                "dataset": "s", "outcome": "yc", "treatment": "a", "covariates": ["x1", "x2"],
                "se_method": "bootstrap", "n_bootstrap": 50
            }))
            .unwrap();
            text(
                &rt.block_on(server.regression_standardization(Parameters(req)))
                    .unwrap(),
            )
        };
        assert_eq!(run(), run());
        let (rt, server) = csv_server("cs", "validation/datasets/generated/cs_panel.csv");
        let run = || {
            let req: StaggeredDiDRequest = serde_json::from_value(json!({
                "dataset": "cs", "outcome": "y", "treatment_time": "first_treat",
                "time_col": "time", "unit_col": "unit", "bootstrap": 50
            }))
            .unwrap();
            let r = rt.block_on(server.staggered_did(Parameters(req))).unwrap();
            assert_ne!(r.is_error, Some(true), "{}", text(&r));
            text(&r)
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn test_mcp_twang_small_n_trees_runs() {
        // The handler no longer forces 100 minimum iterations, which core refuses above
        // n_trees.
        let (rt, server) = csv_server("w", "validation/datasets/generated/weighting_sim.csv");
        let req: TwangRequest = serde_json::from_value(json!({
            "dataset": "w", "treatment": "treat", "covariates": ["x1", "x2", "x3"],
            "n_trees": 50
        }))
        .unwrap();
        let r = rt
            .block_on(server.treatment_twang(Parameters(req)))
            .unwrap();
        assert_ne!(r.is_error, Some(true), "{}", text(&r));
    }

    #[test]
    fn test_mcp_weightit_trim_lower_reaches_core() {
        let (rt, server) = csv_server("w", "validation/datasets/generated/weighting_sim.csv");
        let req: WeightItRequest = serde_json::from_value(json!({
            "dataset": "w", "treatment": "treat", "covariates": ["x1", "x2", "x3"],
            "trim_quantile": 0.9, "trim_lower": true
        }))
        .unwrap();
        let r = rt
            .block_on(server.treatment_weightit(Parameters(req)))
            .unwrap();
        let out = text(&r);
        assert_ne!(r.is_error, Some(true), "{out}");
        let df = p2a_core::data::DataLoader::load_csv(p2a_validation::repo_path(
            "validation/datasets/generated/weighting_sim.csv",
        ))
        .unwrap();
        let ds = p2a_core::data::Dataset::new(df);
        let mut config = WeightItConfig::default();
        config.intercept = true;
        config.trim_quantile = 0.9;
        config.trim_lower = true;
        config.max_iter = 200;
        config.tolerance = 1e-8;
        let core = weightit(&ds, "treat", &["x1", "x2", "x3"], config).unwrap();
        assert_eq!(out, core.to_string());
    }

    #[test]
    fn test_validate_mcp_rd_estimate_vce() {
        let (case, rt, server) = case_server("rd_sharp_fixed_bw");
        let base = json!({"dataset": "rd", "outcome": "y", "running_var": "x", "cutoff": 0.0, "h": 0.3, "b": 0.3});
        for (vce, prefix) in [
            (None, "tri_nn_hb"),
            (Some("nn"), "tri_nn_hb"),
            (Some("hc1"), "tri_hc1_hb"),
            (Some("HC3"), "tri_hc3_hb"),
        ] {
            let args = match vce {
                Some(v) => merged(base.clone(), json!({ "vce": v })),
                None => base.clone(),
            };
            let req: RdEstimateRequest = serde_json::from_value(args).unwrap();
            let r = rt.block_on(server.rd_estimate(Parameters(req))).unwrap();
            let out = text(&r);
            assert_ne!(r.is_error, Some(true), "{out}");
            for row in rows(&case, prefix) {
                assert!(out.contains(&row), "{vce:?}: {row}\n{out}");
            }
        }
        let req: RdEstimateRequest =
            serde_json::from_value(merged(base, json!({"level": 0.9}))).unwrap();
        let r = rt.block_on(server.rd_estimate(Parameters(req))).unwrap();
        let out = text(&r);
        let ci = case.vector("level90_ci_robust");
        assert!(out.contains("[90% CI]"), "{out}");
        assert!(
            out.contains(&format!("[{:>8.4}, {:>8.4}]", ci[0], ci[1])),
            "{out}"
        );
    }

    /// rd_plot through MCP: the bins per side, the coefficients and the first bins as
    /// rdrobust::rdplot reports them, a PNG, and nbins and its length check.
    #[test]
    fn test_validate_mcp_rd_plot_sim() {
        let (case, rt, server) = case_server("rdplot_sim");
        let call = |args: serde_json::Value| {
            let req: RdPlotRequest = serde_json::from_value(args).unwrap();
            rt.block_on(server.rd_plot(Parameters(req))).unwrap()
        };
        let r = call(json!({"dataset": "rd", "outcome": "y", "running_var": "x"}));
        let out = text(&r);
        assert_ne!(r.is_error, Some(true), "{out}");
        let j = case.vector("default_j");
        assert!(
            out.contains(&format!(
                "Bins: {} left, {} right; mimicking variance",
                j[0], j[1]
            )),
            "{out}"
        );
        let coef = case.vector("default_coef_left");
        assert!(out.contains(&format!("{:.6}", coef[0])), "{out}");
        let (mid, mean, n) = (
            case.vector("default_bin_mid"),
            case.vector("default_bin_mean_y"),
            case.vector("default_bin_n"),
        );
        assert!(
            out.contains(&format!("  {:.4}: {:.4} ({})\n", mid[0], mean[0], n[0])),
            "{out}"
        );
        assert!(
            r.content
                .iter()
                .any(|c| matches!(c.raw, rmcp::model::RawContent::Image(_))),
            "no image"
        );

        let r =
            call(json!({"dataset": "rd", "outcome": "y", "running_var": "x", "nbins": [10, 12]}));
        assert!(text(&r).contains("Bins: 10 left, 12 right; evenly spaced, set by hand"));
        let r =
            call(json!({"dataset": "rd", "outcome": "y", "running_var": "x", "nbins": [1, 2, 3]}));
        assert_eq!(r.is_error, Some(true));
        assert!(
            text(&r).contains("one value (both sides) or two"),
            "{}",
            text(&r)
        );
    }

    /// rd_density through MCP: bandwidths, densities, T and p as rddensity reports them,
    /// options parsed, and the h length checked.
    #[test]
    fn test_validate_mcp_rd_density_sim() {
        let (case, rt, server) = case_server("rddensity_sim");
        let call = |args: serde_json::Value| {
            let req: RdDensityRequest = serde_json::from_value(args).unwrap();
            rt.block_on(server.rd_density(Parameters(req))).unwrap()
        };
        for (prefix, extra) in [
            ("default", json!({})),
            ("sorted", json!({"running_var": "s"})),
            ("uniform", json!({"kernel": "Uniform"})),
            ("plugin", json!({"vce": "plugin"})),
            ("h", json!({"h": [0.3, 0.4]})),
        ] {
            let r = call(merged(json!({"dataset": "rd", "running_var": "x"}), extra));
            let out = text(&r);
            assert_ne!(r.is_error, Some(true), "{out}");
            let h = case.vector(&format!("{prefix}_h"));
            let hat = case.vector(&format!("{prefix}_hat"));
            let (t, p) = (
                case.scalar(&format!("{prefix}_t")),
                case.scalar(&format!("{prefix}_p")),
            );
            for want in [
                format!("Bandwidth: {:.4} left, {:.4} right", h[0], h[1]),
                format!("Difference (right - left):   {:.6}", hat[2]),
                format!("T = {t:.4}, p = {p:.4}"),
            ] {
                assert!(out.contains(&want), "{prefix}: {want}\n{out}");
            }
        }
        let r = call(json!({"dataset": "rd", "running_var": "x", "kernel": "gaussian"}));
        assert_eq!(r.is_error, Some(true));
        assert!(
            text(&r).contains("expected one of: triangular"),
            "{}",
            text(&r)
        );
        let r = call(json!({"dataset": "rd", "running_var": "x", "h": [0.1, 0.2, 0.3]}));
        assert_eq!(r.is_error, Some(true));
    }

    #[test]
    fn test_mcp_rd_estimate_rejects_unknown_vce() {
        // vce is checked before the dataset lookup, so no dataset is loaded
        let (rt, server) = server_with(vec![]);
        let base = json!({"dataset": "none", "outcome": "y", "running_var": "x", "vce": "robust"});
        let check = |r: CallToolResult| {
            let out = text(&r);
            assert_eq!(r.is_error, Some(true), "{out}");
            // the core message alone, without a second prefix
            assert!(
                out.starts_with("Unknown vce 'robust'; use \"nn\"") && out.contains("hc1"),
                "{out}"
            );
        };
        let req: RdEstimateRequest = serde_json::from_value(base.clone()).unwrap();
        check(rt.block_on(server.rd_estimate(Parameters(req))).unwrap());
        let req: FuzzyRdRequest =
            serde_json::from_value(merged(base.clone(), json!({"treatment": "d"}))).unwrap();
        check(rt.block_on(server.rd_fuzzy(Parameters(req))).unwrap());
        let req: RdMultiRequest =
            serde_json::from_value(merged(base, json!({"cutoffs": [0.0]}))).unwrap();
        check(rt.block_on(server.rd_multi(Parameters(req))).unwrap());
    }

    #[test]
    fn test_mcp_rd_rejects_unknown_kernel_and_bwselect() {
        // both names are checked before the dataset lookup, so no dataset is loaded
        let (rt, server) = server_with(vec![]);
        let base = json!({"dataset": "none", "outcome": "y", "running_var": "x"});
        let check = |r: CallToolResult, starts: &str, lists: &[&str]| {
            let out = text(&r);
            assert_eq!(r.is_error, Some(true), "{out}");
            // the core message alone, without a second prefix
            assert!(out.starts_with(starts), "{out}");
            for name in lists {
                assert!(out.contains(name), "{name}: {out}");
            }
        };
        let kernel_err = "Unknown kernel 'gaussian'; use \"triangular\"";
        let kernels = ["epanechnikov", "uniform", "\"epa\"", "\"uni\""];
        let k = merged(base.clone(), json!({"kernel": "gaussian"}));
        let req: RdEstimateRequest = serde_json::from_value(k.clone()).unwrap();
        check(
            rt.block_on(server.rd_estimate(Parameters(req))).unwrap(),
            kernel_err,
            &kernels,
        );
        let req: RdBandwidthRequest = serde_json::from_value(k.clone()).unwrap();
        check(
            rt.block_on(server.rd_bw(Parameters(req))).unwrap(),
            kernel_err,
            &kernels,
        );
        let req: FuzzyRdRequest =
            serde_json::from_value(merged(k.clone(), json!({"treatment": "d"}))).unwrap();
        check(
            rt.block_on(server.rd_fuzzy(Parameters(req))).unwrap(),
            kernel_err,
            &kernels,
        );
        let req: RdMultiRequest =
            serde_json::from_value(merged(k, json!({"cutoffs": [0.0]}))).unwrap();
        check(
            rt.block_on(server.rd_multi(Parameters(req))).unwrap(),
            kernel_err,
            &kernels,
        );

        let bw_err = "Unknown bwselect 'ik'; use \"mserd\"";
        let methods = ["msetwo", "cerrd", "certwo"];
        let b = merged(base, json!({"bwselect": "ik"}));
        let req: RdEstimateRequest = serde_json::from_value(b.clone()).unwrap();
        check(
            rt.block_on(server.rd_estimate(Parameters(req))).unwrap(),
            bw_err,
            &methods,
        );
        let req: RdBandwidthRequest = serde_json::from_value(b.clone()).unwrap();
        check(
            rt.block_on(server.rd_bw(Parameters(req))).unwrap(),
            bw_err,
            &methods,
        );
        let req: FuzzyRdRequest =
            serde_json::from_value(merged(b, json!({"treatment": "d"}))).unwrap();
        check(
            rt.block_on(server.rd_fuzzy(Parameters(req))).unwrap(),
            bw_err,
            &methods,
        );
    }

    #[test]
    fn test_mcp_rd_accepts_short_and_cased_names() {
        // the short names and any case select the named kernel and selector, never the
        // triangular / mserd fallback
        let (rt, server) = server_with(vec![("rd", rd_frame())]);
        let base = json!({"dataset": "rd", "outcome": "y", "running_var": "x", "cutoff": 0.0});
        for (kernel, bwselect, kernel_shown, method_shown) in [
            (
                "epa",
                "CERTWO",
                "Kernel: Epanechnikov",
                "certwo (CER-optimal, separate left and right)",
            ),
            (
                "uni",
                "mse_two",
                "Kernel: Uniform",
                "msetwo (MSE-optimal, separate left and right)",
            ),
            (
                "Uniform",
                "CerRd",
                "Kernel: Uniform",
                "cerrd (CER-optimal, one common bandwidth)",
            ),
            (
                "tri",
                "mserd",
                "Kernel: Triangular",
                "mserd (MSE-optimal, one common bandwidth)",
            ),
        ] {
            let args = merged(
                base.clone(),
                json!({"kernel": kernel, "bwselect": bwselect}),
            );
            let req: RdBandwidthRequest = serde_json::from_value(args.clone()).unwrap();
            let r = rt.block_on(server.rd_bw(Parameters(req))).unwrap();
            let out = text(&r);
            assert_ne!(r.is_error, Some(true), "{out}");
            assert!(out.contains(kernel_shown), "{kernel}: {out}");
            assert!(
                out.contains(&format!("Method: {method_shown}")),
                "{bwselect}: {out}"
            );
            let req: RdEstimateRequest = serde_json::from_value(args.clone()).unwrap();
            let r = rt.block_on(server.rd_estimate(Parameters(req))).unwrap();
            let out = text(&r);
            assert_ne!(r.is_error, Some(true), "{out}");
            assert!(out.contains(kernel_shown), "{kernel}: {out}");
            assert!(
                out.contains(&format!(
                    "Bandwidth source: h and b selected by {method_shown}"
                )),
                "{bwselect}: {out}"
            );
            let req: FuzzyRdRequest =
                serde_json::from_value(merged(args.clone(), json!({"treatment": "d"}))).unwrap();
            let r = rt.block_on(server.rd_fuzzy(Parameters(req))).unwrap();
            let out = text(&r);
            assert_ne!(r.is_error, Some(true), "{out}");
            assert!(out.contains(kernel_shown), "{kernel}: {out}");
            // rd_multi takes cutoffs (not cutoff); the selector name is accepted there too
            let mut multi_args = merged(args, json!({"cutoffs": [0.0], "bandwidth": 0.3}));
            let multi = multi_args.as_object_mut().unwrap();
            multi.remove("cutoff");
            let req: RdMultiRequest = serde_json::from_value(multi_args).unwrap();
            let r = rt.block_on(server.rd_multi(Parameters(req))).unwrap();
            let out = text(&r);
            assert_ne!(r.is_error, Some(true), "{out}");
            assert!(out.contains(kernel_shown), "{kernel}: {out}");
        }
    }

    #[test]
    fn test_validate_mcp_rd_fuzzy_b() {
        let (case, rt, server) = case_server("rd_fuzzy_fixed_bw");
        let base = json!({"dataset": "rd", "outcome": "yf", "running_var": "x", "treatment": "d"});
        for (extra, prefix) in [
            (json!({"h": 0.3, "b": 0.5}), "fuzzy_nn_h03_b05"),
            (json!({"h": 0.4, "vce": "hc1"}), "fuzzy_hc1"),
        ] {
            let req: FuzzyRdRequest = serde_json::from_value(merged(base.clone(), extra)).unwrap();
            let r = rt.block_on(server.rd_fuzzy(Parameters(req))).unwrap();
            let out = text(&r);
            assert_ne!(r.is_error, Some(true), "{out}");
            for row in rows(&case, prefix) {
                assert!(out.contains(&row), "{prefix}: {row}\n{out}");
            }
            let f = (case.scalar(&format!("{prefix}_first_stage_conv"))
                / case.scalar(&format!("{prefix}_first_stage_se_conv")))
            .powi(2);
            assert!(
                out.contains(&format!("F = {f:.2}")),
                "{prefix}: F = {f:.2}\n{out}"
            );
        }
    }

    #[test]
    fn test_validate_mcp_rd_multi_vce() {
        let (case, rt, server) = case_server("rd_sharp_fixed_bw");
        let req: RdMultiRequest = serde_json::from_value(json!({
            "dataset": "rd", "outcome": "y", "running_var": "x",
            "cutoffs": [0.0], "bandwidth": 0.3, "vce": "hc1"
        }))
        .unwrap();
        let r = rt.block_on(server.rd_multi(Parameters(req))).unwrap();
        let out = text(&r);
        assert_ne!(r.is_error, Some(true), "{out}");
        let cell = format!(
            "{:>10.4} {:>10.4}",
            case.scalar("tri_hc1_hb_coef_bc"),
            case.scalar("tri_hc1_hb_se_robust")
        );
        assert!(out.contains(&cell), "{cell}\n{out}");
    }

    #[test]
    fn test_mcp_rd_estimate_reports_dropped_rows() {
        let (rt, server) = server_with(vec![("rd", with_nulls(&rd_frame(), "y", &[0]))]);
        let req: RdEstimateRequest = serde_json::from_value(json!({
            "dataset": "rd", "outcome": "y", "running_var": "x", "h": 0.3
        }))
        .unwrap();
        let r = rt.block_on(server.rd_estimate(Parameters(req))).unwrap();
        let out = text(&r);
        assert_ne!(r.is_error, Some(true), "{out}");
        assert!(
            out.contains("Missing values: 1 of 1000 rows dropped because of missing values (y: 1)"),
            "{out}"
        );
    }

    // =========================================================================
    // treatment_double_ml extraction (T2-WP11: TOOL-5 DML site, TOOL-6)
    // =========================================================================

    /// `col` cast to Float64 (same values).
    fn as_f64(df: &DataFrame, col: &str) -> DataFrame {
        with_nulls(df, col, &[])
    }

    fn dml_request() -> DoubleMLRequest {
        serde_json::from_value(json!({
            "dataset": "rd", "outcome": "yf", "treatment": "d",
            "covariates": ["x", "ym"], "seed": 11
        }))
        .unwrap()
    }

    #[test]
    fn test_mcp_treatment_double_ml_accepts_int64_treatment() {
        let df = rd_frame();
        assert_eq!(df.column("d").unwrap().dtype(), &DataType::Int64);
        let run = |df: DataFrame| {
            let (rt, server) = server_with(vec![("rd", df)]);
            rt.block_on(server.treatment_double_ml(Parameters(dml_request())))
                .expect("data problems are tool errors")
        };
        let int = run(df.clone());
        assert_ne!(int.is_error, Some(true), "{}", text(&int));
        let float = run(as_f64(&df, "d"));
        assert_eq!(text(&int), text(&float));
    }

    #[test]
    fn test_mcp_treatment_double_ml_refuses_missing_values() {
        let df = rd_frame();
        let run = |df: DataFrame, req: DoubleMLRequest| {
            let (rt, server) = server_with(vec![("rd", df)]);
            let r = rt
                .block_on(server.treatment_double_ml(Parameters(req)))
                .expect("data problems are tool errors");
            assert_eq!(r.is_error, Some(true), "{}", text(&r));
            text(&r)
        };
        let out = run(with_nulls(&df, "x", &[5]), dml_request());
        assert!(
            out.contains("Column 'x' contains 1 missing value(s)"),
            "{out}"
        );
        let out = run(
            with_nulls(&with_nulls(&df, "yf", &[7]), "d", &[7]),
            dml_request(),
        );
        assert!(out.contains("Column 'yf'"), "{out}");
        let req: DoubleMLRequest = serde_json::from_value(json!({
            "dataset": "rd", "outcome": "yf", "treatment": "d", "covariates": ["x", "nope"]
        }))
        .unwrap();
        let out = run(df, req);
        assert!(out.contains("nope"), "{out}");
    }

    // =========================================================================
    // ltmle extraction (T2-WP11: TOOL-7, CAUS-24 handler sites)
    // =========================================================================

    fn ltmle_request() -> LtmleRequest {
        serde_json::from_value(json!({
            "dataset": "rd", "outcomes": ["y", "yf"], "treatments": ["d", "d"],
            "covariates": ["x", "ym"]
        }))
        .unwrap()
    }

    fn run_ltmle_on(df: DataFrame) -> CallToolResult {
        let (rt, server) = server_with(vec![("rd", df)]);
        rt.block_on(server.ltmle(Parameters(ltmle_request())))
            .expect("data problems are tool errors")
    }

    #[test]
    fn test_mcp_ltmle_accepts_int64_treatment() {
        let df = rd_frame();
        let int = run_ltmle_on(df.clone());
        assert_ne!(int.is_error, Some(true), "{}", text(&int));
        let float = run_ltmle_on(as_f64(&df, "d"));
        assert_eq!(text(&int), text(&float));
    }

    #[test]
    fn test_mcp_ltmle_refuses_missing_values() {
        let df = rd_frame();
        for (col, row, needle) in [
            ("yf", 3, "Column 'yf' contains 1 missing value(s)"),
            ("ym", 4, "Column 'ym'"),
            ("d", 2, "Column 'd'"),
        ] {
            let r = run_ltmle_on(with_nulls(&df, col, &[row]));
            let out = text(&r);
            assert_eq!(r.is_error, Some(true), "{col}: {out}");
            assert!(out.contains(needle), "{col}: {out}");
        }
    }

    // =========================================================================
    // scpi extraction (T2-WP11: TOOL-5 scpi site)
    // =========================================================================

    fn grunfeld() -> DataFrame {
        p2a_core::data::DataLoader::load_csv(p2a_validation::repo_path(
            "validation/datasets/grunfeld.csv",
        ))
        .unwrap()
    }

    fn run_scpi_on(df: DataFrame, extra: Value) -> CallToolResult {
        let req: ScpiRequest = serde_json::from_value(merged(
            json!({
                "dataset": "g", "outcome": "inv", "unit_col": "firm", "time_col": "year",
                "treated_unit": "1", "treatment_time": 1950
            }),
            extra,
        ))
        .unwrap();
        let (rt, server) = server_with(vec![("g", df)]);
        rt.block_on(server.scpi(Parameters(req)))
            .expect("data problems are tool errors")
    }

    #[test]
    fn test_mcp_scpi_accepts_integer_unit_ids() {
        let df = grunfeld();
        assert_eq!(df.column("firm").unwrap().dtype(), &DataType::Int64);
        let r = run_scpi_on(df, json!({}));
        let out = text(&r);
        assert_ne!(r.is_error, Some(true), "{out}");
        for needle in [
            "Pre-treatment periods: 15",
            "Post-treatment periods: 5",
            "Donor pool size: 9",
            "Donor Unit Names",
        ] {
            assert!(out.contains(needle), "{needle}\n{out}");
        }
    }

    /// sims, seed and e_method reach run_scpi; alpha sets both levels to alpha / 2.
    #[test]
    fn test_mcp_scpi_passes_sims_seed_and_e_method() {
        let df = grunfeld();
        let r = run_scpi_on(
            df.clone(),
            json!({"sims": 20, "seed": 7, "e_method": "QREG", "alpha": 0.1}),
        );
        let out = text(&r);
        assert_ne!(r.is_error, Some(true), "{out}");
        for needle in [
            "Simulations: 20 (seed 7)",
            "quantile regression out-of-sample bounds",
            "u_alpha = 0.05, out-of-sample e_alpha = 0.05",
        ] {
            assert!(out.contains(needle), "{needle}\n{out}");
        }
        let r = run_scpi_on(df.clone(), json!({"e_method": "bootstrap"}));
        assert_eq!(r.is_error, Some(true));
        let out = text(&r);
        assert!(
            out.contains("expected one of: all, gaussian, ls, qreg"),
            "{out}"
        );
        let r = run_scpi_on(df, json!({"sims": 5}));
        assert_eq!(r.is_error, Some(true));
        assert!(text(&r).contains("sims"), "{}", text(&r));
    }

    /// A session seed set with set_seed reaches scpi when the request gives none; cv_folds is
    /// reported as ignored.
    #[test]
    fn test_mcp_scpi_uses_the_session_seed_and_flags_cv_folds() {
        let req: ScpiRequest = serde_json::from_value(json!({
            "dataset": "g", "outcome": "inv", "unit_col": "firm", "time_col": "year",
            "treated_unit": "1", "treatment_time": 1950, "sims": 10, "cv_folds": 3
        }))
        .unwrap();
        let (rt, server) = server_with(vec![("g", grunfeld())]);
        rt.block_on(async { *server.global_seed.write().await = Some(123) });
        let r = rt.block_on(server.scpi(Parameters(req))).unwrap();
        let out = text(&r);
        assert_ne!(r.is_error, Some(true), "{out}");
        assert!(out.contains("Simulations: 10 (seed 123)"), "{out}");
        assert!(out.contains("cv_folds is deprecated and ignored"), "{out}");
    }

    /// A donor with no pre-treatment variation is named by its unit id.
    #[test]
    fn test_mcp_scpi_names_a_constant_donor_by_unit() {
        let mut df = grunfeld();
        let firm = df.column("firm").unwrap().i64().unwrap().clone();
        let inv = df.column("inv").unwrap().f64().unwrap().clone();
        let constant: Vec<f64> = firm
            .into_iter()
            .zip(inv.into_iter())
            .map(|(f, v)| if f == Some(4) { 7.5 } else { v.unwrap() })
            .collect();
        df.with_column(Series::new("inv".into(), constant)).unwrap();
        let r = run_scpi_on(df, json!({"sims": 10}));
        assert_eq!(r.is_error, Some(true));
        let out = text(&r);
        assert!(out.contains("donor unit '4'"), "{out}");
    }

    #[test]
    fn test_mcp_scpi_reports_unknown_units_and_missing_cells() {
        let df = grunfeld();
        let err = |df: DataFrame, extra: Value| {
            let r = run_scpi_on(df, extra);
            assert_eq!(r.is_error, Some(true), "{}", text(&r));
            text(&r)
        };
        let out = err(df.clone(), json!({"treated_unit": "11"}));
        assert!(
            out.contains("Available units: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"),
            "{out}"
        );
        let out = err(with_nulls(&df, "inv", &[0]), json!({}));
        assert!(
            out.contains("Column 'inv' contains 1 missing value(s)"),
            "{out}"
        );
        // row 25 (0-based) is firm 2, year 1940
        let keep: p2a_core::polars::prelude::BooleanChunked =
            (0..df.height()).map(|i| i != 25).collect();
        let out = err(df.filter(&keep).unwrap(), json!({}));
        assert!(
            out.contains("10 units x 20 times = 200 cells, but the data has 199 rows")
                && out.contains("unit 2 has no row for time 1940; cells without a row: 1)"),
            "{out}"
        );
        // row 0 (firm 1, 1935) a second time
        let out = err(df.vstack(&df.slice(0, 1)).unwrap(), json!({}));
        assert!(
            out.contains("one row per (unit, time): unit 1 appears twice at time 1935"),
            "{out}"
        );
    }

    #[test]
    fn test_mcp_scpi_says_the_unit_list_is_cut() {
        use polars::prelude::*;
        let df = grunfeld();
        let mut shifted = df.clone();
        let firm = shifted
            .column("firm")
            .unwrap()
            .as_materialized_series()
            .clone()
            + 10;
        shifted.with_column(firm.with_name("firm".into())).unwrap();
        let stacked = df.vstack(&shifted).unwrap();
        let r = run_scpi_on(stacked, json!({"treated_unit": "99"}));
        assert_eq!(r.is_error, Some(true), "{}", text(&r));
        let out = text(&r);
        assert!(
            out.contains("Available units (first 10 of 20): 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"),
            "{out}"
        );
    }

    #[test]
    fn marginal_effects_reports_the_zero_to_one_change_of_binary_regressors() {
        // A logit with a 0/1 regressor d and a continuous x: the reply adds d's average
        // change from 0 to 1, as core's contrasts computes it, and nothing for x.
        let n = 200;
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 37) % 101) as f64 / 25.0 - 2.0)
            .collect();
        let d: Vec<f64> = (0..n).map(|i| ((i * 13) % 7 < 3) as u8 as f64).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let u = ((i * 61 + 17) % 97) as f64 / 97.0;
                let p = 1.0 / (1.0 + (-(-0.3 + 0.8 * x[i] + 1.2 * d[i])).exp());
                (u < p) as u8 as f64
            })
            .collect();
        let df = DataFrame::new(vec![
            Series::new("y".into(), y).into(),
            Series::new("x".into(), x).into(),
            Series::new("d".into(), d).into(),
        ])
        .unwrap();
        let (rt, server) = server_with(vec![("b", df.clone())]);
        let req: MarginalEffectsRequest = serde_json::from_value(
            json!({"dataset": "b", "y": "y", "x": ["x", "d"], "model": "logit"}),
        )
        .unwrap();
        let out = text(
            &rt.block_on(server.marginal_effects(Parameters(req)))
                .unwrap(),
        );

        let ds = p2a_core::data::Dataset::new(df);
        let me =
            p2a_core::regression::marginal_effects(&ds, "y", &["x", "d"], MarginalModel::Logit)
                .unwrap();
        let c = &p2a_core::regression::contrasts(&ds, &me, "d", &[0.0, 1.0])
            .unwrap()
            .contrasts[0];
        assert!(
            out.contains("0/1 regressors: the AME above is the average slope"),
            "{out}"
        );
        let line = format!("\n  d: {:.4} (SE {:.4},", c.estimate, c.std_error);
        assert!(out.contains(&line), "{line} not in {out}");
        assert!(!out.contains("\n  x: "), "{out}");
        // The slope differs from the change here, which is why both are reported.
        let ame = me
            .average_marginal
            .iter()
            .find(|m| m.variable == "d")
            .unwrap();
        assert!(
            (ame.estimate - c.estimate).abs() > 1e-3,
            "{} {}",
            ame.estimate,
            c.estimate
        );

        let req: MarginalEffectsRequest =
            serde_json::from_value(json!({"dataset": "b", "y": "y", "x": ["x", "d"]})).unwrap();
        let ols = text(
            &rt.block_on(server.marginal_effects(Parameters(req)))
                .unwrap(),
        );
        assert!(!ols.contains("0/1 regressors"), "{ols}");
    }

    #[test]
    fn test_local_option_tables_parse_aliases_and_reject_unknown() {
        MARGINAL_MODEL.validate().unwrap();
        EFFECT_MEASURE.validate().unwrap();
        LTMLE_CONTRAST.validate().unwrap();
        assert_eq!(
            parse_option(Some("ES.Mean"), StopMethod::KSMax),
            Ok(StopMethod::ESMean)
        );
        assert_eq!(
            parse_option(Some("iv"), PoolingWeights::SampleSize),
            Ok(PoolingWeights::InverseVariance)
        );
        assert_eq!(
            MARGINAL_MODEL.parse("logistic").unwrap(),
            MarginalModel::Logit
        );
        assert_eq!(
            EFFECT_MEASURE.parse("Risk Ratio").unwrap(),
            EffectMeasure::Rr
        );
        assert_eq!(
            EFFECT_MEASURE.parse("hazard-ratio").unwrap(),
            EffectMeasure::Hr
        );
        assert_eq!(LTMLE_CONTRAST.parse("none").unwrap(), ContrastKind::None);
        match EFFECT_MEASURE.parse("hr2") {
            Err(p2a_core::EconError::InvalidSpecification { message }) => assert_eq!(
                message,
                "unknown effect_type 'hr2'; expected one of: rr, or, hr, smd, rd"
            ),
            other => panic!("{other:?}"),
        }
    }

    /// The matched sample carries the propensity score as `distance`; a score vector whose
    /// length differs from the rows is refused instead of the column being dropped.
    #[test]
    fn test_matched_sample_refuses_misaligned_propensity_scores() {
        use p2a_core::econometrics::matching::{MatchOptions, match_it_with};
        let t: Vec<f64> = (0..24u32)
            .map(|i| f64::from(u8::from(i % 3 == 0)))
            .collect();
        let x: Vec<f64> = (0..24u32)
            .map(|i| f64::from(i) * 0.37 + f64::from(i % 5) * 0.21 + t[i as usize] * 0.8)
            .collect();
        let df = DataFrame::new(vec![
            Series::new("t".into(), t).into(),
            Series::new("x".into(), x).into(),
        ])
        .unwrap();
        let ds = p2a_core::data::Dataset::new(df);
        let mut result = match_it_with(
            &ds,
            "t",
            &["x"],
            MatchMethod::NearestNeighbor {
                ratio: 1,
                caliper: None,
                replace: false,
            },
            None,
            &MatchOptions::default(),
        )
        .unwrap();
        let sample = matched_sample(&ds, &result).unwrap();
        assert!(sample.df().column("distance").is_ok());
        result.propensity_scores.as_mut().unwrap().pop();
        let e = match matched_sample(&ds, &result) {
            Ok(_) => panic!("a misaligned score vector was accepted"),
            Err(e) => e,
        };
        assert!(e.contains("23 propensity scores for 24 rows"), "{e}");
    }
}
