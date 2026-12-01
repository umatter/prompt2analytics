//! Analytics MCP Server implementation.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;

use rmcp::{
    ErrorData as McpError, RoleServer, ServerHandler, handler::server::router::tool::ToolRouter,
    handler::server::tool::ToolCallContext, handler::server::wrapper::Parameters, model::*,
    service::RequestContext, tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::tools::limits::{LimitViolation, Limits, PIVOT_RULES, ROW_RULES};
use crate::tools::requests::*;

use p2a_core::{
    AftConfig,
    AftDistribution,
    ArConfig,
    ArMethod,
    AttEstimationMethod,
    BPBoundsConfig,
    BandwidthMethod,
    CTmleConfig,
    CTmleQModel,
    CausalImpactConfig,
    CbpsConfig,
    CbpsMethod,
    ChartConfig,
    ComparisonGroup,
    ControlGroup as EtwfeControlGroup,
    CostFunction,
    CoxConfig,
    DRMethod,
    DecomposeConfig,
    DecomposeType,
    DistanceMethod,
    DoublyRobustConfig,
    EffectEstimationMethod,
    EffectScale,
    EndRule,
    Estimand,
    EtwfeConfig,
    FeglmConfig,
    FilterMethod,
    FilterSides,
    GFormulaConfig,
    GFormulaData,
    GFormulaIntervention,
    GFormulaOutcomeType,
    GModel,
    GarchConfig,
    GeneralGmmConfig,
    GeneralGmmResult,
    GlmFamily,
    GmmConfig,
    GmmMethod,
    GmmResult,
    GmmStep,
    GmmTransform,
    GmmVcov,
    GsynthConfig,
    GsynthEstimator,
    GsynthForce,
    HdfeConfig,
    HetTestStat,
    HetTxConfig,
    // Reports
    HtmlReport,
    HurdleType,
    IVMTEConfig,
    IpwConfig,
    KernelType,
    // Traits
    LinearEstimator,
    Linkage,
    MatchMethod,
    MatchResult,
    MedflexConfig,
    MedflexResult,
    MediationConfig,
    MixedLogitConfig,
    MoranAlternative,
    // Spatial econometrics
    Neighbors,
    PanelGlsModel,
    // Panel GLS (FGLS)
    PanelGlsResult,
    PanelModel,
    PanelUnitRootConfig,
    PanelUnitRootTest,
    PoolingWeights,
    PprConfig,
    PredictorSpec,
    PropensityModel,
    PvcmType,
    QModel,
    RandomDistribution,
    RdConfig,
    RdMultiBandwidth,
    RdMultiConfig,
    RdMultiResult,
    ReportSection,
    ReportTable,
    SBWConfig,
    SBWEstimand,
    SCPIConfig,
    SCPIConstraint,
    SEMethod,
    SarConfig,
    SeasonalType,
    SelectionOrder,
    SemConfig,
    SmoothingMethod,
    SpatialErrorType,
    SpatialPanelEffect,
    SpatialPanelModel,
    SpatialProbitConfig,
    SpatialWeights,
    SpgmConfig,
    SpgmMethod,
    SphetConfig,
    SphetModel,
    SphetSE,
    SpmlConfig,
    StaggeredDidConfig,
    StdRegConfig,
    StdRegEstimand,
    StdRegModel,
    StopMethod,
    StoppingRule,
    StructTsConfig,
    StructTsType,
    SynthConfig,
    TiesMethod,
    TimeAggregation,
    TmleConfig,
    TwangConfig,
    TwangEstimand,
    VOptimization,
    VarianceMethod,
    VceType,
    WeightEstimand,
    WeightItConfig,
    WeightMethod,
    WeightStyle,
    acf_to_ar,
    ar,
    arima_sim,
    arma_acf,
    arma_to_ma,
    // Goodman-Bacon decomposition
    bacon_decomp,
    box_plot,
    // CausalImpact (maximum-likelihood structural time series)
    causal_impact,
    cmdscale,
    cmdscale_from_data,
    coefficient_plot,
    correlation_heatmap,
    // Cumulative periodogram
    cpgram,
    // C-TMLE (Collaborative TMLE with data-adaptive covariate selection)
    ctmle,
    cutree,
    data::{
        CleaningOperation,
        // Session management
        CleaningSession,
        DataLoader,
        Dataset,
        DatasetInfo,
        SuggestionPriority,
        // Data quality profiling
        generate_quality_profile,
        // Smart suggestions
        generate_suggestions,
        // Data munging
        munging::{
            AggFn,
            AggSpec,
            ArithOp,
            BinStrategy,
            FillStrategy,
            MutateExpr,
            bin,
            concat,
            deduplicate,
            diff,
            drop_columns,
            // Clean operations
            drop_na,
            fill_na,
            // Transform operations
            filter,
            full_join,
            // Aggregate operations
            group_by,
            inner_join,
            // Feature engineering
            lag,
            lead,
            // Join operations
            left_join,
            melt,
            mutate,
            normalize,
            one_hot_encode,
            pct_change,
            // Reshape operations
            pivot,
            regex_count,
            regex_extract,
            // Regex and string operations
            regex_replace,
            rename,
            replace,
            right_join,
            sample,
            select,
            sort,
            standardize,
            str_concat,
            str_length,
            str_split,
            str_substring,
            to_lowercase,
            to_uppercase,
            trim,
            value_counts,
        },
        // Verification and preview
        preview_cleaning,
        verify_cleaning,
    },
    dbscan,
    decompose,
    // Diagnostics
    diagnostics::{
        did_diagnostics, ipw_diagnostics, iv_diagnostics, matching_diagnostics, rd_diagnostics,
        staggered_did_diagnostics,
    },
    diffinv,
    embed,
    entropy_balance,
    event_study_plot,
    filter as ts_filter,
    forecast_arima,
    // GARCH (volatility modeling)
    garch,
    // Granger causality test
    granger_test,
    // Harvey-Collier test for linearity
    harvey_collier_test,
    hierarchical,
    // Visualization
    histogram,
    holt_winters_forecast,
    irf_plot,
    // Machine Learning
    kmeans,
    // Time series utilities (aliased to avoid collision with munging)
    lag as ts_lag,
    line_chart,
    linear_svm,
    log_rank_test,
    // MatchIt (Propensity Score Matching)
    match_it,
    moran_test,
    pca,
    // Projection Pursuit Regression
    ppr,
    random_forest,
    rd_bandwidth,
    regression::{
        BgTestType,
        CorrelationStructure,
        CovarianceType,
        ResetType,
        SmoothSplineConfig,
        // Breusch-Godfrey test for serial correlation
        bg_test,
        // GLS regression
        gls,
        quantreg_multi,
        // Ramsey's RESET test
        reset_test,
        run_diagnostics,
        // Tukey's resistant line
        run_line,
        run_ols,
        run_ols_clustered,
        // Quantile regression
        run_quantreg,
        // Bootstrap covariance estimation
        run_vcov_bootstrap,
        // Driscoll-Kraay panel-robust standard errors
        run_vcov_driscoll_kraay,
        // HAC (Newey-West) standard errors
        run_vcov_hac,
        // Smooth splines
        smooth_spline,
        smooth_spline_predict,
        // SuperSmoother
        supsmu,
        // Wald test for nested model comparison
        wald_test,
    },
    residual_diagnostics,
    run_aft,
    // Forecasting
    run_arima,
    // BART-based Causal Inference (bartCause style)
    run_bart_causal,
    run_binary_segmentation,
    // Balke-Pearl bounds for nonparametric IV
    run_bp_bounds,
    // Causal Forests (Wager & Athey 2018)
    run_causal_forest,
    // CBPS (Covariate Balancing Propensity Score)
    run_cbps,
    run_changepoint,
    run_competing_risks,
    run_cox_ph,
    run_did,
    run_doubly_robust,
    // Extended TWFE (Wooldridge)
    run_etwfe,
    // GLM with HDFE
    run_feglm,
    run_first_stage_diagnostics,
    // Econometrics
    run_fixed_effects,
    run_fuzzy_rd,
    // Parametric G-Formula for time-varying treatments (gfoRmula)
    run_gformula,
    // Arellano-Bond difference GMM
    run_gmm,
    // General GMM (Hansen 1982)
    run_gmm_iv,
    run_gmnl,
    run_granger_test,
    // Generalized synthetic control
    run_gsynth,
    run_hausman_test,
    run_hdfe,
    // Treatment Effect Heterogeneity Testing (hettx)
    run_hettx_dataset,
    run_holt_winters,
    // Hurdle models
    run_hurdle,
    // Treatment effects
    run_ipw_treatment,
    run_iv2sls,
    // Marginal Treatment Effects (MTE) for IV analysis
    run_ivmte,
    // Survival Analysis
    run_kaplan_meier,
    run_logit,
    // Natural Effect Models (medflex)
    run_medflex_dataset,
    // Mediation analysis
    run_mediation_analysis,
    // McFadden conditional logit (mlogit)
    run_mlogit,
    run_mstl,
    // Multinomial and ordered logit/probit
    run_multinom,
    // Negative binomial and zero-inflated models
    run_negbin,
    run_ordered_logit,
    run_ordered_probit,
    run_panel_gls,
    // Panel unit root tests
    run_panel_unit_root,
    run_pmg,
    run_probit,
    // Variable Coefficients Model (pvcm) and Mean Group (pmg)
    run_pvcm,
    run_random_effects,
    // Regression Discontinuity
    run_rd,
    // Multi-cutoff RD (rdmulti)
    run_rd_multi_dataset,
    run_sar,
    // Spatial probit models
    run_sar_probit,
    // Synthetic Control with Prediction Intervals (SCPI)
    run_scpi,
    run_sem,
    run_sem_probit,
    run_spgm,
    // Spatial GMM with heteroscedasticity robustness (sphet)
    run_sphet,
    // Spatial panel data models (splm)
    run_spml,
    run_staggered_did,
    // Regression Standardization / G-computation (stdReg)
    run_stdreg,
    run_step,
    // Synthetic control
    run_synthetic_control,
    // twang (GBM propensity score estimation)
    run_twang,
    // Time series
    run_var,
    run_var_irf,
    run_varma,
    run_vecm,
    run_zinb,
    run_zip,
    runmed,
    sargan_test,
    // SBW (Stable Balancing Weights)
    sbw,
    scatter_plot,
    // Simulation
    simulation::{ColumnSpec, Distribution, generate_random_data},
    spatial_lm_tests,
    stats::{
        AcfType,
        Alternative,
        ApproxMethod,
        ApproxRule,
        BoxTestType,
        CcfType,
        CmhAlternative,
        ContrastType,
        DescriptiveStats,
        PValueAdjustMethod,
        PoissonAlternative,
        SpectrumConfig,
        SplineMethod,
        TableType,
        approx,
        correlation_matrix,
        // Robust statistics
        fivenum,
        generate_contrasts,
        iqr,
        // Isotonic regression
        isoreg,
        // Log-linear models
        loglin,
        // McNemar's test
        mcnemar_test,
        model_tables,
        // Mood test
        mood_test,
        one_sample_t_test,
        paired_t_test,
        // Exact Poisson test
        poisson_test,
        // ACF/PACF/CCF
        run_acf,
        run_bartlett_test,
        // Box-Pierce and Ljung-Box tests
        run_box_test,
        run_ccf,
        // Chi-squared tests
        run_chisq_gof,
        run_chisq_independence,
        run_cov_wt,
        run_density,
        run_ecdf,
        // Friedman test
        run_friedman_test,
        // Kruskal-Wallis test
        run_kruskal_test,
        run_mad,
        run_mahalanobis,
        // MANOVA, Tukey HSD, and Bartlett test
        run_manova,
        // Cochran-Mantel-Haenszel test
        run_mantelhaen_test,
        // Mauchly's sphericity test
        run_mauchly_test,
        // Median polish
        run_medpolish,
        run_one_way_anova,
        // Welch's one-way ANOVA
        run_oneway_test,
        run_pacf,
        // Pairwise t-tests and Wilcoxon tests
        run_pairwise_t_test,
        run_pairwise_wilcox_test,
        // Phillips-Perron unit root test
        run_pp_test,
        // Quade test
        run_quade_test,
        // Spectral density estimation
        run_spectrum,
        run_spectrum_ar,
        run_tukey_hsd,
        run_two_way_anova,
        // Standard errors for contrasts
        se_contrast,
        // Spline interpolation
        spline,
        two_sample_t_test,
        // Weighted statistics
        weighted_mean,
    },
    // Kalman filter and StructTS
    struct_ts,
    tmle,
    // Toeplitz matrix construction
    toeplitz,
    toeplitz_asymmetric,
    toeplitz_to_vec,
    tsne,
    // WeightIt (Flexible inverse probability weighting)
    weightit,
    window as ts_window,
};

/// Tools whose handler takes no parameters (rmcp's default schema
/// `{"type":"object","properties":{}}`). HTTP and stdio refuse any argument for them, as
/// `#[serde(deny_unknown_fields)]` does for the other tools (TOOL-13); `null` and `{}` are
/// accepted.
pub const NO_PARAMS_TOOLS: &[&str] = &["list_datasets"];

/// The first key of a non-empty JSON object of arguments to a [`NO_PARAMS_TOOLS`] tool, cut
/// for the refusal; `None` for an empty object.
fn first_argument_key(arguments: &serde_json::Map<String, serde_json::Value>) -> Option<&str> {
    arguments
        .keys()
        .next()
        .map(|k| crate::tools::limits::echo(k))
}

/// Refuses arguments to a [`NO_PARAMS_TOOLS`] tool on the dispatch path, with serde's wording
/// for a struct without fields. `null` and `{}` pass. Through the governed path only a
/// non-empty object reaches here (`call_tool_with_session` turns `null` into `{}` and refuses
/// a non-object first); the other branch serves direct `dispatch_tool` calls.
#[cfg(feature = "http")]
fn refuse_arguments(
    tool: &str,
    arguments: &serde_json::Value,
) -> Result<(), crate::exec::ToolCallError> {
    use crate::exec::ToolCallError;
    use serde_json::Value;
    let kind = match arguments {
        Value::Null => return Ok(()),
        Value::Object(map) => match first_argument_key(map) {
            None => return Ok(()),
            Some(key) => {
                return Err(ToolCallError::InvalidArguments(format!(
                    "Failed to parse arguments for '{tool}': unknown field `{key}`, there are \
                     no fields"
                )));
            }
        },
        Value::String(_) => "string",
        Value::Number(_) => "number",
        Value::Bool(_) => "boolean",
        Value::Array(_) => "array",
    };
    Err(ToolCallError::InvalidArguments(format!(
        "Failed to parse arguments for '{tool}': invalid type: {kind}, expected no arguments"
    )))
}

/// The main analytics server that handles MCP requests.
#[derive(Clone)]
pub struct AnalyticsServer {
    /// Currently loaded datasets, keyed by a unique ID
    pub(crate) datasets: Arc<RwLock<HashMap<String, Dataset>>>,
    /// Active cleaning sessions, keyed by session ID; a tool changes one
    /// through `Arc::make_mut` (see `Session::cleaning_sessions`)
    pub(crate) cleaning_sessions: Arc<RwLock<HashMap<String, Arc<CleaningSession>>>>,
    /// Spatial weights matrices, keyed by a unique ID
    pub(crate) spatial_weights: Arc<RwLock<HashMap<String, SpatialWeights>>>,
    /// Global random seed for ML reproducibility
    pub(crate) global_seed: Arc<RwLock<Option<u64>>>,
    /// Memory profiler for tracking dataset memory usage
    pub(crate) memory_profiler: Arc<RwLock<p2a_core::MemoryProfiler>>,
    /// Tool router for handling tool calls
    tool_router: ToolRouter<Self>,
    /// Audit log for the stdio transport's tool calls (`None`: not audited
    /// here; governed HTTP-side calls are audited by the governor).
    audit: Option<Arc<crate::audit::AuditLogger>>,
    /// How tools are offered to the chat model (`P2A_LLM_TOOLS`).
    llm_tool_mode: crate::config::LlmToolMode,
}

// ============================================================================
// Tool Router Implementation
// ============================================================================

#[tool_router]
impl AnalyticsServer {
    /// Create a new AnalyticsServer instance.
    pub fn new() -> Self {
        // Compose all routers from handler modules
        let tool_router = Self::tool_router()
            + Self::utils_router()
            + Self::data_router()
            + Self::viz_router()
            + Self::ml_router()
            + Self::stats_router()
            + Self::hypothesis_router()
            + Self::regression_router()
            + Self::panel_router()
            + Self::discrete_router()
            + Self::causal_router()
            + Self::timeseries_router()
            + Self::spatial_router()
            + Self::munging_router()
            + Self::survival_router()
            + Self::cleaning_router()
            + Self::search_router();
        // The SQL tools (feature `database`).
        #[cfg(feature = "database")]
        let tool_router = tool_router + Self::database_router();
        crate::tools::handlers::utils::mark_server_start();

        Self {
            datasets: Arc::new(RwLock::new(HashMap::new())),
            cleaning_sessions: Arc::new(RwLock::new(HashMap::new())),
            spatial_weights: Arc::new(RwLock::new(HashMap::new())),
            global_seed: Arc::new(RwLock::new(None)),
            memory_profiler: Arc::new(RwLock::new(p2a_core::MemoryProfiler::new())),
            tool_router,
            audit: None,
            llm_tool_mode: crate::config::LlmToolMode::default(),
        }
    }

    /// Every routed tool (name, description, input schema), sorted by name. Not
    /// feature-gated: the registry, the HTTP tool list and the LLM tool list all read it, so
    /// their order is stable (the router's own `list_all` is in `HashMap` order).
    pub fn router_tools(&self) -> Vec<Tool> {
        let mut v = self.tool_router.list_all();
        v.sort_by(|a, b| a.name.cmp(&b.name));
        v
    }

    /// The server offering tools to the chat model in `mode`.
    pub fn with_llm_tool_mode(mut self, mode: crate::config::LlmToolMode) -> Self {
        self.llm_tool_mode = mode;
        self
    }

    /// How tools are offered to the chat model.
    pub fn llm_tool_mode(&self) -> crate::config::LlmToolMode {
        self.llm_tool_mode
    }

    /// Whether the chat model can call `tool`: any tool in index mode (`p2a_run` runs every
    /// tool), only the `TIER1_TOOLS` in tier1 mode. A reply naming the call to run next names
    /// one the model can make.
    pub fn chat_offers(&self, tool: &str) -> bool {
        match self.llm_tool_mode {
            crate::config::LlmToolMode::Index => true,
            #[cfg(feature = "llm")]
            crate::config::LlmToolMode::Tier1 => crate::llm::TIER1_TOOLS.contains(&tool),
            #[cfg(not(feature = "llm"))]
            crate::config::LlmToolMode::Tier1 => true,
        }
    }

    /// Audit this server's MCP tool calls (the stdio transport) to `logger`:
    /// one entry per call with origin and session id `stdio`.
    pub fn with_audit_logger(mut self, logger: Arc<crate::audit::AuditLogger>) -> Self {
        self.audit = Some(logger);
        self
    }

    /// The parameters `tool` declares, for the audit log
    /// (`audit::sanitize_arguments`): the top-level names, the `properties`
    /// of its input schema (empty for an unknown tool), which the log takes
    /// ahead of the keys its schema does not declare (a value sent under a
    /// serde alias is among those, though the tool reads it), and the nested
    /// structs its request limits read fields of
    /// ([`crate::tools::limits::struct_paths`]), which the log replaces by
    /// their size when they come as JSON arrays.
    pub fn declared_parameters(&self, tool: &str) -> crate::audit::DeclaredParameters<'_> {
        let names = self
            .tool_router
            .map
            .get(tool)
            .and_then(|route| route.attr.input_schema.get("properties"))
            .and_then(serde_json::Value::as_object)
            .map(|properties| properties.keys().map(String::as_str).collect())
            .unwrap_or_default();
        crate::audit::DeclaredParameters {
            names,
            structs: crate::tools::limits::struct_paths(tool),
        }
    }

    /// The server one HTTP call runs on: scoped to `session`, offering tools to the chat model
    /// as this server does.
    #[cfg(feature = "http")]
    pub(crate) fn session_server(&self, session: &crate::session::Session) -> Self {
        Self::with_session(session).with_llm_tool_mode(self.llm_tool_mode)
    }

    /// Create a server scoped to `session`: it shares the session's
    /// datasets, seed, cleaning sessions, spatial weights and profiler, so
    /// what one call stores there the session's next call sees. Used for the
    /// HTTP transport, which builds one per call.
    #[cfg(feature = "http")]
    pub fn with_session(session: &crate::session::Session) -> Self {
        // Compose all routers from handler modules
        let tool_router = Self::tool_router()
            + Self::utils_router()
            + Self::data_router()
            + Self::viz_router()
            + Self::ml_router()
            + Self::stats_router()
            + Self::hypothesis_router()
            + Self::regression_router()
            + Self::panel_router()
            + Self::discrete_router()
            + Self::causal_router()
            + Self::timeseries_router()
            + Self::spatial_router()
            + Self::munging_router()
            + Self::survival_router()
            + Self::cleaning_router()
            + Self::search_router();
        // The SQL tools (feature `database`).
        #[cfg(feature = "database")]
        let tool_router = tool_router + Self::database_router();
        crate::tools::handlers::utils::mark_server_start();

        Self {
            datasets: session.datasets.clone(),
            cleaning_sessions: session.cleaning_sessions.clone(),
            spatial_weights: session.spatial_weights.clone(),
            global_seed: session.global_seed.clone(),
            memory_profiler: session.memory_profiler.clone(),
            tool_router,
            audit: None,
            llm_tool_mode: crate::config::LlmToolMode::default(),
        }
    }

    /// List available tools for HTTP API discovery.
    /// Dynamically generates the tool list from all registered tool routers.
    #[cfg(feature = "http")]
    pub fn list_tools(&self) -> Vec<crate::transport::http::ToolDefinition> {
        use crate::transport::http::ToolDefinition;

        self.router_tools()
            .into_iter()
            .map(|tool| ToolDefinition {
                name: tool.name.to_string(),
                description: tool.description.unwrap_or_default().to_string(),
                input_schema: serde_json::to_value(&tool.input_schema).unwrap_or_default(),
            })
            .collect()
    }

    /// List tools filtered for LLM function calling (Tier 1 only).
    /// Auto-generates definitions from the router's JsonSchema derives.
    #[cfg(all(feature = "http", feature = "llm"))]
    pub fn list_tools_for_llm(&self) -> Vec<crate::llm::ToolDefinition> {
        /// Convert `prefixItems` (JSON Schema draft 2020-12, used by schemars for tuples)
        /// to `items` (draft 7, required by OpenAI). Recurses through the entire schema.
        fn fix_prefix_items(value: &mut serde_json::Value) {
            if let Some(obj) = value.as_object_mut() {
                // If this object has prefixItems but no items, convert it
                if obj.contains_key("prefixItems") && !obj.contains_key("items") {
                    if let Some(prefix) = obj.remove("prefixItems") {
                        // For tuples like (i64, i64), all items share a type — use first
                        if let Some(first) = prefix.as_array().and_then(|a| a.first()) {
                            obj.insert("items".to_string(), first.clone());
                        }
                        // Set type to array if not already
                        obj.entry("type").or_insert(serde_json::json!("array"));
                    }
                }
                // Recurse into all values
                for v in obj.values_mut() {
                    fix_prefix_items(v);
                }
            } else if let Some(arr) = value.as_array_mut() {
                for v in arr.iter_mut() {
                    fix_prefix_items(v);
                }
            }
        }

        use crate::config::LlmToolMode;
        use crate::llm::{CORE_TOOLS, INTERNAL_TOOLS, TIER1_TOOLS, ToolDefinition};

        let offered: &[&str] = match self.llm_tool_mode {
            LlmToolMode::Index => CORE_TOOLS,
            LlmToolMode::Tier1 => TIER1_TOOLS,
        };
        let mut tools: Vec<ToolDefinition> = self
            .router_tools()
            .into_iter()
            .filter(|t| {
                let name = t.name.as_ref();
                !INTERNAL_TOOLS.contains(&name) && offered.contains(&name)
            })
            .map(|t| {
                let mut params = serde_json::to_value(&t.input_schema).unwrap_or_default();
                // Fix JSON Schema compatibility: convert prefixItems (draft 2020-12)
                // to items (draft 7) for OpenAI API compatibility.
                fix_prefix_items(&mut params);
                ToolDefinition {
                    name: t.name.to_string(),
                    description: t.description.unwrap_or_default().to_string(),
                    parameters: params,
                }
            })
            .collect();
        if self.llm_tool_mode == LlmToolMode::Index {
            tools.extend(crate::llm::meta_tool_definitions());
        }
        tools
    }

    /// Call a tool by name with session context (for HTTP transport).
    /// Dispatches to all registered tool handler methods directly, bypassing the
    /// ToolRouter (which requires a Peer that cannot be constructed outside rmcp).
    ///
    /// Within this crate only `exec::ToolGovernor::call` calls this, so every
    /// HTTP-side tool call runs under the governor. A direct call (integration
    /// tests, embedders) runs on the caller's task and skips everything the
    /// governor adds: memory admission, the session and global permits, the
    /// blocking pool, the deadline and cancellation budget, panic isolation,
    /// the session directory scope (with session directories on, file tools
    /// are refused without it), the in-flight registry (`/health` and the
    /// stuck watchdog do not count it), the session's active-call mark (which
    /// keeps a running session from eviction and expiry), the `touch` on
    /// success, the dataset quotas, the open public process-memory redaction
    /// of `server_stats` and the audit entry. The request limits
    /// below still apply. Unknown names, unparsable arguments and handler
    /// errors come back as `ToolCallError`; a tool's own error result is an
    /// `Ok` with `success == false`.
    ///
    /// Before the arguments are deserialised, the call is checked against
    /// the request limits in force on this thread (`tools::limits::current`,
    /// which the governor sets on its blocking thread): the tool must exist
    /// (an unknown name is echoed cut, as it may be a WebSocket message's
    /// whole payload), its arguments must be a JSON object (`null`, arguments
    /// left out, is the empty object, as over stdio; anything else is
    /// `InvalidArguments` in every profile, because a derived request struct
    /// would also take a top-level JSON array by field position, past the
    /// limit checks, the row-class lookup and the audit redaction, which read
    /// parameters by name), then its cost parameters must be within the
    /// catalogue's caps (outside the off profile this also refuses, as
    /// `LimitExceeded`, a nested struct the catalogue has rules inside given
    /// as a JSON array; the audit entry of such a call is bounded by the
    /// sanitiser's size and depth caps, not redacted by name), then the
    /// dataset a `ROW_RULES` tool names must be within its row class, and the
    /// wide table a `PIVOT_RULES` tool would make of it within the pivot
    /// budgets. After
    /// the handler returns, output above the `response_bytes` budget
    /// replaces the result; below it, a failed result's `error` copy is cut
    /// to the room its content leaves, and a handler or argument error's
    /// message is cut to the budget. A refusal is
    /// `ToolCallError::LimitExceeded` (422 `limit_exceeded`). The response
    /// cap comes after the work, so a call refused by it has made its
    /// changes (a created or modified dataset stays, unless the governor's
    /// dataset quota undoes it and answers with the quota refusal instead),
    /// and its message says so.
    #[cfg(feature = "http")]
    pub async fn call_tool_with_session(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        session: &crate::session::Session,
    ) -> Result<crate::transport::http::ToolResult, crate::exec::ToolCallError> {
        use crate::exec::ToolCallError;

        if !self.tool_router.has_route(tool_name) {
            return Err(ToolCallError::UnknownTool(
                crate::tools::limits::echo(tool_name).to_string(),
            ));
        }
        let arguments = match arguments {
            serde_json::Value::Null => serde_json::Value::Object(serde_json::Map::new()),
            other => other,
        };
        if let Some(kind) = crate::tools::limits::non_object_kind(&arguments) {
            return Err(ToolCallError::InvalidArguments(
                crate::tools::limits::non_object_message(tool_name, kind),
            ));
        }
        let limits = crate::tools::limits::current();
        enforce_request_limits(&limits, tool_name, &arguments, &session.datasets)
            .await
            .map_err(log_and_convert)?;

        // A session-scoped server instance that shares the session's state.
        let session_server = self.session_server(session);
        let mut result = session_server
            .dispatch_tool(tool_name, arguments)
            .await
            .map_err(|e| bound_error_message(e, &limits))?;
        let mut output_bytes = crate::audit::ResultSummary::of_tool_result(&result).output_bytes();
        // The vector versions of the charts are an extra: a result above the
        // cap goes out without them before it is refused.
        if limits
            .response_bytes
            .is_some_and(|max| output_bytes as u64 > max as u64)
        {
            for item in &mut result.content {
                if let crate::transport::http::ContentItem::Image { svg, .. } = item {
                    *svg = None;
                }
            }
            output_bytes = crate::audit::ResultSummary::of_tool_result(&result).output_bytes();
        }
        check_response_size(&limits, tool_name, output_bytes).map_err(log_and_convert)?;
        fit_error_copy(&mut result, &limits);
        Ok(result)
    }

    /// Deserialise `arguments` into the tool's request type and run its
    /// handler on `self` (a session-scoped server). A name without an arm
    /// is `UnknownTool`.
    #[cfg(feature = "http")]
    async fn dispatch_tool(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
    ) -> Result<crate::transport::http::ToolResult, crate::exec::ToolCallError> {
        use crate::exec::ToolCallError;
        use crate::transport::http::{ContentItem, ToolResult};

        let session_server = self;

        // Helper to convert CallToolResult to our ToolResult
        fn convert_result(call_result: CallToolResult) -> ToolResult {
            let is_error = call_result.is_error.unwrap_or(false);
            let content: Vec<ContentItem> = call_result
                .content
                .into_iter()
                .filter_map(|c| match c.raw {
                    RawContent::Text(text_content) => Some(ContentItem::Text {
                        text: text_content.text,
                    }),
                    RawContent::Image(mut img) => Some(ContentItem::Image {
                        svg: crate::tools::common::take_svg(&mut img),
                        data: img.data,
                        mime_type: img.mime_type,
                    }),
                    _ => None,
                })
                .collect();

            let error = if is_error {
                content.first().and_then(|c| {
                    if let ContentItem::Text { text } = c {
                        Some(text.clone())
                    } else {
                        None
                    }
                })
            } else {
                None
            };

            ToolResult {
                success: !is_error,
                content,
                error,
            }
        }

        // Macro to reduce boilerplate for dispatching to tool handler methods.
        // Each arm deserializes the JSON arguments into the correct request type
        // and calls the corresponding async method on the session server.
        // serde's message quotes a mistyped value in full, so the refusal
        // gives it cut (`quote_cut`).
        macro_rules! dispatch {
            ($name:literal => no_params => $method:ident) => {
                if tool_name == $name {
                    refuse_arguments(tool_name, &arguments)?;
                    let result = session_server
                        .$method()
                        .await
                        .map_err(|e| ToolCallError::from_handler_error(tool_name, e))?;
                    return Ok(convert_result(result));
                }
            };
            ($name:literal => $req:ty => $method:ident) => {
                if tool_name == $name {
                    let request: $req = serde_json::from_value(arguments.clone()).map_err(|e| {
                        ToolCallError::InvalidArguments(format!(
                            "Failed to parse arguments for '{}': {}",
                            tool_name,
                            quote_cut(&e)
                        ))
                    })?;
                    let result = session_server
                        .$method(Parameters(request))
                        .await
                        .map_err(|e| ToolCallError::from_handler_error(tool_name, e))?;
                    return Ok(convert_result(result));
                }
            };
        }

        // ===== Data management =====
        dispatch!("list_datasets" => no_params => list_datasets);
        dispatch!("load_dataset" => LoadDatasetRequest => load_dataset);
        dispatch!("export_dataset" => ExportDatasetRequest => export_dataset);
        dispatch!("upload_dataset" => UploadDatasetRequest => upload_dataset);
        dispatch!("create_dataset" => CreateDatasetRequest => create_dataset);
        dispatch!("describe_dataset" => DescribeDatasetRequest => describe_dataset);
        dispatch!("head_dataset" => HeadDatasetRequest => head_dataset);

        // ===== Utils =====
        dispatch!("set_seed" => SetSeedRequest => set_seed);
        dispatch!("get_seed" => GetSeedRequest => get_seed);
        dispatch!("server_stats" => ServerStatsRequest => server_stats);
        dispatch!("generate_random_data" => GenerateRandomDataRequest => generate_random_data);
        dispatch!("generate_report" => GenerateReportRequest => generate_report);
        dispatch!("export_session" => ExportSessionRequest => export_session);
        dispatch!("import_session" => ImportSessionRequest => import_session);

        // ===== Database ===== (feature `database`)
        #[cfg(feature = "database")]
        {
            dispatch!("db_sqlite_query" => SqliteQueryRequest => db_sqlite_query);
            dispatch!("db_sqlite_tables" => SqliteListTablesRequest => db_sqlite_tables);
            dispatch!("db_sqlite_schema" => SqliteSchemaRequest => db_sqlite_schema);
            dispatch!("db_duckdb_query" => DuckDBQueryRequest => db_duckdb_query);
            dispatch!("db_duckdb_tables" => DuckDBListTablesRequest => db_duckdb_tables);
            dispatch!("db_duckdb_schema" => DuckDBSchemaRequest => db_duckdb_schema);
            dispatch!("db_query_file" => DuckDBFileQueryRequest => db_query_file);
        }

        // ===== Visualization =====
        dispatch!("viz_histogram" => HistogramRequest => viz_histogram);
        dispatch!("viz_scatter" => ScatterPlotRequest => viz_scatter);
        dispatch!("viz_line" => LineChartRequest => viz_line);
        dispatch!("viz_boxplot" => BoxPlotRequest => viz_boxplot);
        dispatch!("viz_heatmap" => HeatmapRequest => viz_heatmap);
        dispatch!("viz_scatter_interactive" => ScatterInteractiveRequest => viz_scatter_interactive);
        dispatch!("viz_histogram_interactive" => HistogramInteractiveRequest => viz_histogram_interactive);
        dispatch!("viz_line_interactive" => LineInteractiveRequest => viz_line_interactive);
        dispatch!("viz_event_study" => EventStudyRequest => viz_event_study);
        dispatch!("viz_coefficient" => CoefficientPlotRequest => viz_coefficient);
        dispatch!("viz_balance" => BalancePlotRequest => viz_balance);
        dispatch!("viz_irf" => IrfPlotRequest => viz_irf);
        dispatch!("viz_residual_diagnostics" => ResidualDiagnosticsRequest => viz_residual_diagnostics);
        dispatch!("viz_dendrogram" => DendrogramRequest => viz_dendrogram);

        // ===== Cleaning =====
        dispatch!("data_quality_profile" => DataQualityProfileRequest => data_quality_profile);
        dispatch!("preview_cleaning" => PreviewCleaningRequest => preview_cleaning);
        dispatch!("verify_cleaning" => VerifyCleaningRequest => verify_cleaning);
        dispatch!("cleaning_session_start" => CleaningSessionStartRequest => cleaning_session_start);
        dispatch!("cleaning_session_status" => CleaningSessionStatusRequest => cleaning_session_status);
        dispatch!("list_cleaning_sessions" => ListCleaningSessionsRequest => list_cleaning_sessions);
        dispatch!("cleaning_session_apply" => CleaningSessionApplyRequest => cleaning_session_apply);
        dispatch!("cleaning_rollback" => CleaningRollbackRequest => cleaning_rollback);
        dispatch!("cleaning_session_checkpoints" => CleaningSessionCheckpointsRequest => cleaning_session_checkpoints);
        dispatch!("suggest_cleaning" => SuggestCleaningRequest => suggest_cleaning);

        // ===== Machine Learning =====
        dispatch!("ml_kmeans" => KMeansRequest => ml_kmeans);
        dispatch!("ml_dbscan" => DBSCANRequest => ml_dbscan);
        dispatch!("ml_cluster_validity" => ClusterValidityRequest => ml_cluster_validity);
        dispatch!("ml_hierarchical" => HierarchicalRequest => ml_hierarchical);
        dispatch!("ml_cutree" => CutreeRequest => ml_cutree);
        dispatch!("ml_pca" => PCARequest => ml_pca);
        dispatch!("ml_tsne" => TsneRequest => ml_tsne);
        dispatch!("ml_cmdscale" => CmdscaleRequest => ml_cmdscale);
        dispatch!("ml_random_forest" => RandomForestRequest => ml_random_forest);
        dispatch!("ml_svm" => SvmRequest => ml_svm);
        dispatch!("ml_ppr" => PprRequest => ml_ppr);
        dispatch!("ml_c50" => C50Request => ml_c50);
        dispatch!("ml_causal_forest" => CausalForestRequest => ml_causal_forest);
        dispatch!("ml_bart_causal" => BartCausalRequest => ml_bart_causal);
        dispatch!("heterogeneity_test" => HetTxRequest => heterogeneity_test);
        dispatch!("ml_cubist" => CubistRequest => ml_cubist);
        dispatch!("ml_shap_values" => ShapValuesRequest => ml_shap_values);
        dispatch!("ml_ctree" => CtreeRequest => ml_ctree);
        dispatch!("ml_mboost" => MboostRequest => ml_mboost);

        // ===== Statistics =====
        dispatch!("stats_loglin" => LoglinRequest => stats_loglin);
        dispatch!("stats_model_tables" => ModelTablesRequest => stats_model_tables);
        dispatch!("stats_se_contrast" => SeContrastRequest => stats_se_contrast);
        dispatch!("stats_weighted_mean" => WeightedMeanRequest => stats_weighted_mean);
        dispatch!("stats_cov_wt" => CovWtRequest => stats_cov_wt);
        dispatch!("stats_mauchly_test" => MauchlyTestRequest => stats_mauchly_test);
        dispatch!("stats_fivenum" => FivenumRequest => stats_fivenum);
        dispatch!("stats_iqr" => IqrRequest => stats_iqr);
        dispatch!("stats_mad" => MadRequest => stats_mad);
        dispatch!("stats_ecdf" => EcdfRequest => stats_ecdf);
        dispatch!("stats_density" => DensityRequest => stats_density);
        dispatch!("stats_spline" => SplineRequest => stats_spline);
        dispatch!("stats_approx" => ApproxRequest => stats_approx);
        dispatch!("anova_manova" => ManovaRequest => anova_manova);
        dispatch!("anova_one_way" => OneWayAnovaRequest => anova_one_way);
        dispatch!("anova_tukey_hsd" => TukeyHsdRequest => anova_tukey_hsd);
        dispatch!("anova_two_way" => TwoWayAnovaRequest => anova_two_way);
        dispatch!("compute_correlation" => CorrelationRequest => compute_correlation);
        dispatch!("descriptive_isoreg" => IsoregRequest => descriptive_isoreg);
        dispatch!("descriptive_medpolish" => MedpolishRequest => descriptive_medpolish);
        dispatch!("multivariate_cancor" => CancorRequest => multivariate_cancor);
        dispatch!("multivariate_factanal" => FactorAnalysisRequest => multivariate_factanal);
        dispatch!("multivariate_mahalanobis" => MahalanobisRequest => multivariate_mahalanobis);
        dispatch!("power_anova_test" => PowerAnovaTestRequest => power_anova_test);
        dispatch!("power_prop_test" => PowerPropTestRequest => power_prop_test);
        dispatch!("power_t_test" => PowerTTestRequest => power_t_test);

        // ===== Hypothesis tests =====
        dispatch!("hypothesis_bartlett_test" => BartlettTestRequest => hypothesis_bartlett_test);
        dispatch!("hypothesis_chisq_gof" => ChiSquaredGofRequest => hypothesis_chisq_gof);
        dispatch!("hypothesis_chisq_independence" => ChiSquaredIndependenceRequest => hypothesis_chisq_independence);
        dispatch!("hypothesis_cor_test" => CorTestRequest => hypothesis_cor_test);
        dispatch!("hypothesis_fisher_exact" => FisherExactRequest => hypothesis_fisher_exact);
        dispatch!("hypothesis_friedman" => FriedmanTestRequest => hypothesis_friedman);
        dispatch!("hypothesis_kruskal_wallis" => KruskalWallisRequest => hypothesis_kruskal_wallis);
        dispatch!("hypothesis_ks_test" => KsTestRequest => hypothesis_ks_test);
        dispatch!("hypothesis_mantelhaen" => MantelhaenTestRequest => hypothesis_mantelhaen);
        dispatch!("hypothesis_mcnemar" => McnemarTestRequest => hypothesis_mcnemar);
        dispatch!("hypothesis_mood_test" => MoodTestRequest => hypothesis_mood_test);
        dispatch!("hypothesis_oneway" => OnewayTestRequest => hypothesis_oneway);
        dispatch!("hypothesis_pairwise_t_test" => PairwiseTTestRequest => hypothesis_pairwise_t_test);
        dispatch!("hypothesis_pairwise_wilcox" => PairwiseWilcoxRequest => hypothesis_pairwise_wilcox);
        dispatch!("hypothesis_poisson" => PoissonTestRequest => hypothesis_poisson);
        dispatch!("hypothesis_prop_trend_test" => PropTrendTestRequest => hypothesis_prop_trend_test);
        dispatch!("hypothesis_quade" => QuadeTestRequest => hypothesis_quade);
        dispatch!("hypothesis_shapiro_wilk" => ShapiroWilkRequest => hypothesis_shapiro_wilk);
        dispatch!("hypothesis_t_test" => TTestRequest => hypothesis_t_test);
        dispatch!("hypothesis_wilcoxon" => WilcoxonTestRequest => hypothesis_wilcoxon);

        // ===== Regression =====
        dispatch!("regression_ols" => OlsRequest => regression_ols);
        dispatch!("regression_diagnostics" => DiagnosticsRequest => regression_diagnostics);
        dispatch!("regression_bgtest" => BgTestRequest => regression_bgtest);
        dispatch!("regression_resettest" => ResetTestRequest => regression_resettest);
        dispatch!("regression_waldtest" => WaldTestRequest => regression_waldtest);
        dispatch!("regression_harvtest" => HarveyCollierRequest => regression_harvtest);
        dispatch!("regression_hac" => HacRequest => regression_hac);
        dispatch!("regression_bootstrap_cov" => BootstrapCovRequest => regression_bootstrap_cov);
        dispatch!("regression_driscoll_kraay" => DriscollKraayRequest => regression_driscoll_kraay);
        dispatch!("regression_quantreg" => QuantRegRequest => regression_quantreg);
        dispatch!("regression_clustered" => OlsClusteredRequest => regression_clustered);
        dispatch!("regression_nls" => NlsRequest => regression_nls);
        dispatch!("regression_loess" => LoessRequest => regression_loess);
        dispatch!("regression_supsmu" => SupsmuRequest => regression_supsmu);
        dispatch!("regression_line" => LineRequest => regression_line);
        dispatch!("regression_step" => StepRequest => regression_step);
        dispatch!("regression_gls" => GlsRequest => regression_gls);
        dispatch!("regression_smooth_spline" => SmoothSplineRequest => regression_smooth_spline);
        dispatch!("regression_glmnet" => GlmnetRequest => regression_glmnet);
        dispatch!("regression_cv_glmnet" => CvGlmnetRequest => regression_cv_glmnet);
        dispatch!("regression_ridge" => RidgeRequest => regression_ridge);
        dispatch!("regression_lasso" => LassoRequest => regression_lasso);

        // ===== Panel data =====
        dispatch!("panel_fixed_effects" => PanelFERequest => panel_fixed_effects);
        dispatch!("panel_random_effects" => PanelRERequest => panel_random_effects);
        dispatch!("hausman_test" => HausmanRequest => hausman_test);
        dispatch!("panel_pvcm" => PvcmRequest => panel_pvcm);
        dispatch!("panel_pmg" => PvcmRequest => panel_pmg);
        dispatch!("panel_gmm" => GmmRequest => panel_gmm);
        dispatch!("panel_gls" => PanelGlsRequest => panel_gls);
        dispatch!("panel_unit_root" => PanelUnitRootRequest => panel_unit_root);
        dispatch!("panel_hdfe" => PanelHdfeRequest => panel_hdfe);

        // ===== Discrete choice =====
        dispatch!("logit" => LogitRequest => logit);
        dispatch!("probit" => ProbitRequest => probit);
        dispatch!("multinom" => MultinomRequest => multinom);
        dispatch!("mlogit" => MlogitRequest => mlogit);
        dispatch!("mixed_logit" => MixedLogitRequest => mixed_logit);
        dispatch!("ordered_model" => OrderedRequest => ordered_model);
        dispatch!("negbin" => NegBinRequest => negbin);
        dispatch!("zeroinfl" => ZeroInflRequest => zeroinfl);
        dispatch!("hurdle_model" => HurdleModelRequest => hurdle_model);
        dispatch!("feglm" => FeglmRequest => feglm);

        // ===== Causal inference =====
        dispatch!("iv_2sls" => IV2SLSRequest => iv_2sls);
        dispatch!("iv_first_stage" => FirstStageRequest => iv_first_stage);
        dispatch!("iv_sargan_test" => SarganTestRequest => iv_sargan_test);
        dispatch!("bp_bounds" => BPBoundsRequest => bp_bounds);
        dispatch!("iv_mte" => IVMTERequest => iv_mte);
        dispatch!("staggered_did" => StaggeredDiDRequest => staggered_did);
        dispatch!("bacon_decomp" => BaconDecompRequest => bacon_decomp);
        dispatch!("etwfe" => EtwfeRequest => etwfe);
        dispatch!("treatment_ipw" => IpwRequest => treatment_ipw);
        dispatch!("treatment_doubly_robust" => DoublyRobustRequest => treatment_doubly_robust);
        dispatch!("treatment_double_ml" => DoubleMLRequest => treatment_double_ml);
        dispatch!("treatment_cbps" => CbpsRequest => treatment_cbps);
        dispatch!("treatment_weightit" => WeightItRequest => treatment_weightit);
        dispatch!("treatment_entropy_balance" => EntropyBalanceRequest => treatment_entropy_balance);
        dispatch!("treatment_sbw" => SBWRequest => treatment_sbw);
        dispatch!("treatment_twang" => TwangRequest => treatment_twang);
        dispatch!("propensity_matching" => MatchItRequest => propensity_matching);
        dispatch!("treatment_tmle" => TmleRequest => treatment_tmle);
        dispatch!("collaborative_tmle" => CTmleRequest => collaborative_tmle);
        dispatch!("gformula" => GFormulaRequest => gformula);
        dispatch!("mediation_analysis" => MediationRequest => mediation_analysis);
        dispatch!("natural_effects_mediation" => NaturalEffectsRequest => natural_effects_mediation);
        dispatch!("synthetic_control" => SyntheticControlRequest => synthetic_control);
        dispatch!("gsynth" => GsynthRequest => gsynth);
        dispatch!("scpi" => ScpiRequest => scpi);
        dispatch!("rd_estimate" => RdEstimateRequest => rd_estimate);
        dispatch!("rd_density" => RdDensityRequest => rd_density);
        dispatch!("rd_plot" => RdPlotRequest => rd_plot);
        dispatch!("rd_bw" => RdBandwidthRequest => rd_bw);
        dispatch!("rd_fuzzy" => FuzzyRdRequest => rd_fuzzy);
        dispatch!("rd_multi" => RdMultiRequest => rd_multi);
        dispatch!("diff_in_diff" => DiDRequest => diff_in_diff);
        dispatch!("evalue" => EValueRequest => evalue);
        dispatch!("gmm_iv" => GeneralGmmIvRequest => gmm_iv);
        dispatch!("ltmle" => LtmleRequest => ltmle);
        dispatch!("marginal_effects" => MarginalEffectsRequest => marginal_effects);
        dispatch!("regression_standardization" => StdRegRequest => regression_standardization);
        dispatch!("sensemakr" => SensemakrRequest => sensemakr);

        // ===== Time series =====
        dispatch!("timeseries_acf" => AcfRequest => timeseries_acf);
        dispatch!("timeseries_ccf" => CcfRequest => timeseries_ccf);
        dispatch!("timeseries_spectrum" => SpectrumRequest => timeseries_spectrum);
        dispatch!("timeseries_box_test" => BoxTestRequest => timeseries_box_test);
        dispatch!("timeseries_pp_test" => PPTestRequest => timeseries_pp_test);
        dispatch!("ts_var" => VarRequest => ts_var);
        dispatch!("ts_granger" => GrangerRequest => ts_granger);
        dispatch!("ts_varma" => VarmaRequest => ts_varma);
        dispatch!("ts_vecm" => VecmRequest => ts_vecm);
        dispatch!("ts_var_irf" => VarIrfRequest => ts_var_irf);
        dispatch!("ts_arima_fit" => ArimaRequest => ts_arima_fit);
        dispatch!("ts_arima_forecast" => ArimaForecastRequest => ts_arima_forecast);
        dispatch!("ts_garch_fit" => GarchRequest => ts_garch_fit);
        dispatch!("ts_mstl" => MstlRequest => ts_mstl);
        dispatch!("ts_changepoint" => ChangepointRequest => ts_changepoint);
        dispatch!("ts_holt_winters" => HoltWintersRequest => ts_holt_winters);
        dispatch!("timeseries_ar" => ArModelRequest => timeseries_ar);
        dispatch!("timeseries_decompose" => DecomposeRequest => timeseries_decompose);
        dispatch!("timeseries_structts" => StructTsRequest => timeseries_structts);
        dispatch!("causal_impact_analysis" => CausalImpactRequest => causal_impact_analysis);
        dispatch!("timeseries_cpgram" => CpgramRequest => timeseries_cpgram);
        dispatch!("linalg_toeplitz" => ToeplitzRequest => linalg_toeplitz);
        dispatch!("timeseries_lag" => LagRequest => timeseries_lag);
        dispatch!("timeseries_embed" => EmbedRequest => timeseries_embed);
        dispatch!("timeseries_diffinv" => DiffinvRequest => timeseries_diffinv);
        dispatch!("timeseries_filter" => FilterRequest => timeseries_filter);
        dispatch!("timeseries_window" => WindowRequest => timeseries_window);
        dispatch!("timeseries_arma_acf" => ArmaAcfRequest => timeseries_arma_acf);
        dispatch!("timeseries_arma_to_ma" => ArmaToMaRequest => timeseries_arma_to_ma);
        dispatch!("timeseries_acf_to_ar" => Acf2ArRequest => timeseries_acf_to_ar);
        dispatch!("timeseries_arima_sim" => ArimaSimRequest => timeseries_arima_sim);
        dispatch!("timeseries_runmed" => RunmedRequest => timeseries_runmed);

        // ===== Spatial =====
        dispatch!("spatial_neighbors" => SpatialNeighborsRequest => spatial_neighbors);
        dispatch!("moran_test" => MoranTestRequest => moran_test);
        dispatch!("spatial_lm_tests_tool" => SpatialLmTestRequest => spatial_lm_tests_tool);
        dispatch!("sar_model" => SarModelRequest => sar_model);
        dispatch!("sem_model" => SemModelRequest => sem_model);
        dispatch!("sphet_model" => SphetRequest => sphet_model);
        dispatch!("sar_probit_model" => SarProbitRequest => sar_probit_model);
        dispatch!("sem_probit_model" => SemProbitRequest => sem_probit_model);
        dispatch!("spatial_panel_ml" => SpmlRequest => spatial_panel_ml);
        dispatch!("spatial_panel_gmm" => SpgmRequest => spatial_panel_gmm);

        // ===== Data munging =====
        dispatch!("batch_process" => BatchProcessRequest => batch_process);
        dispatch!("compare_datasets" => CompareDatasetRequest => compare_datasets);
        dispatch!("munge_filter" => FilterDatasetRequest => munge_filter);
        dispatch!("munge_select" => SelectColumnsRequest => munge_select);
        dispatch!("munge_drop_columns" => DropColumnsRequest => munge_drop_columns);
        dispatch!("munge_rename" => RenameColumnsRequest => munge_rename);
        dispatch!("munge_sort" => SortDatasetRequest => munge_sort);
        dispatch!("munge_join" => JoinDatasetsRequest => munge_join);
        dispatch!("munge_concat" => ConcatDatasetsRequest => munge_concat);
        dispatch!("munge_group_by" => GroupByRequest => munge_group_by);
        dispatch!("munge_value_counts" => ValueCountsRequest => munge_value_counts);
        dispatch!("munge_pivot" => PivotDatasetRequest => munge_pivot);
        dispatch!("munge_melt" => MeltDatasetRequest => munge_melt);
        dispatch!("munge_drop_na" => DropNaRequest => munge_drop_na);
        dispatch!("munge_fill_na" => FillNaRequest => munge_fill_na);
        dispatch!("munge_deduplicate" => DeduplicateRequest => munge_deduplicate);
        dispatch!("str_trim" => TrimRequest => str_trim);
        dispatch!("str_to_lowercase" => ToLowercaseRequest => str_to_lowercase);
        dispatch!("str_to_uppercase" => ToUppercaseRequest => str_to_uppercase);
        dispatch!("str_replace_value" => ReplaceValueRequest => str_replace_value);
        dispatch!("str_regex_replace" => RegexReplaceRequest => str_regex_replace);
        dispatch!("str_regex_extract" => RegexExtractRequest => str_regex_extract);
        dispatch!("str_regex_count" => RegexCountRequest => str_regex_count);
        dispatch!("str_split" => StrSplitRequest => str_split);
        dispatch!("str_concat" => StrConcatRequest => str_concat);
        dispatch!("str_length" => StrLengthRequest => str_length);
        dispatch!("str_substring" => StrSubstringRequest => str_substring);
        dispatch!("munge_lag_lead" => LagLeadRequest => munge_lag_lead);
        dispatch!("munge_standardize" => StandardizeRequest => munge_standardize);
        dispatch!("munge_bin" => BinColumnRequest => munge_bin);
        dispatch!("munge_one_hot_encode" => OneHotEncodeRequest => munge_one_hot_encode);
        dispatch!("munge_diff" => DiffRequest => munge_diff);
        dispatch!("munge_sample" => SampleDatasetRequest => munge_sample);
        dispatch!("munge_mutate" => MutateColumnRequest => munge_mutate);
        dispatch!("munge_cast" => CastColumnRequest => munge_cast);

        // ===== Survival =====
        dispatch!("kaplan_meier" => KaplanMeierRequest => kaplan_meier);
        dispatch!("log_rank" => LogRankRequest => log_rank);
        dispatch!("cox_ph" => CoxPhRequest => cox_ph);
        dispatch!("aft" => AftRequest => aft);
        dispatch!("competing_risks" => CompetingRisksRequest => competing_risks);

        // ===== Search/discovery =====
        dispatch!("search_tools" => SearchToolsRequest => search_tools);
        dispatch!("list_tool_categories" => ListToolCategoriesRequest => list_tool_categories);
        dispatch!("tool_info" => crate::tools::handlers::search::ToolInfoRequest => tool_info);

        // If no tool matched, return an error
        Err(ToolCallError::UnknownTool(
            crate::tools::limits::echo(tool_name).to_string(),
        ))
    }

    // ========================================================================
    // Cleaning Session Management Tools
    // ========================================================================

    // ========================================================================
    // ANOVA Tools
    // ========================================================================

    // ========================================================================
    // Chi-Squared Tests
    // ========================================================================

    // ========================================================================
    // Correlation Test
    // ========================================================================

    // ========================================================================
    // Power Analysis Tools
    // ========================================================================

    // ========================================================================
    // Trend Test for Proportions
    // ========================================================================

    // ========================================================================
    // Econometrics Tools
    // ========================================================================

    // ========================================================================
    // Treatment Effect Estimation
    // ========================================================================

    // ========================================================================
    // Causal Mediation Analysis
    // ========================================================================

    // ========================================================================
    // Synthetic Control Method
    // ========================================================================

    // ========================================================================
    // Generalized Synthetic Control
    // ========================================================================

    // ========================================================================
    // Synthetic Control with Prediction Intervals (SCPI)
    // ========================================================================

    // ========================================================================
    // Regression Discontinuity
    // ========================================================================

    // ========================================================================
    // Survival Analysis
    // ========================================================================

    // ========================================================================
    // Discrete Choice Models
    // ========================================================================

    // ========================================================================
    // Spatial Econometrics
    // ========================================================================

    // ========================================================================
    // Time Series Models
    // ========================================================================

    // ========================================================================
    // Forecasting Models
    // ========================================================================

    // ========================================================================
    // Report Generation Tools
    // ========================================================================

    // ========================================================================
    // Machine Learning Tools
    // ========================================================================

    // ========================================================================
    // Database Tools
    // ========================================================================

    // ========================================================================
    // Visualization Tools
    // ========================================================================

    // ========================================================================
    // Data Munging Tools
    // ========================================================================

    // =========================================================================
    // STRING CLEANING TOOLS
    // =========================================================================

    // =========================================================================
    // REGEX TOOLS
    // =========================================================================

    // =========================================================================
    // STRING MANIPULATION TOOLS
    // =========================================================================

    // ========================================================================
    // Robust Statistics Tools
    // ========================================================================

    // ========================================================================
    // Spline/Interpolation Tools
    // ========================================================================

    // ========================================================================
    // GLS and Smooth Spline Tools
    // ========================================================================
}

// ============================================================================
// Request limits (every entry path)
// ============================================================================

/// The request-limit checks that run before a tool call's arguments are
/// deserialised, shared by the governed HTTP-side path
/// (`call_tool_with_session`) and the stdio transport: the cost parameters
/// against the catalogue (`Limits::check_tool_arguments`), then, for the
/// tools in `ROW_RULES`, the height of the dataset the request names
/// (`Limits::check_rows`), and for the tools in `PIVOT_RULES`, the shape of
/// the wide table the request would make of it (`Limits::check_pivot`), both
/// skipped when limits are off. A missing dataset field or an unknown dataset
/// is left to the handler's usual error.
#[allow(
    clippy::result_large_err,
    reason = "LimitViolation is WP02's fixed public shape"
)]
async fn enforce_request_limits(
    limits: &Limits,
    tool: &str,
    args: &serde_json::Value,
    datasets: &RwLock<HashMap<String, Dataset>>,
) -> Result<(), LimitViolation> {
    limits.check_tool_arguments(tool, args)?;
    if limits.is_off() {
        return Ok(());
    }
    for rule in ROW_RULES.iter().filter(|r| r.tool == tool) {
        let Some(name) = args.get(rule.dataset_field).and_then(|v| v.as_str()) else {
            continue;
        };
        // The guard is dropped before any further await.
        let shape = datasets.read().await.get(name).map(|d| {
            let df = d.df();
            (df.height(), df.width())
        });
        if let Some((rows, cols)) = shape {
            limits.check_rows(tool, rows, cols)?;
        }
    }
    for rule in PIVOT_RULES.iter().filter(|r| r.tool == tool) {
        let Some(name) = args.get(rule.dataset_field).and_then(|v| v.as_str()) else {
            continue;
        };
        // An owned copy (the columns are shared), so the guard is dropped before the
        // distinct values are counted.
        let dataset = datasets.read().await.get(name).cloned();
        if let Some(dataset) = dataset {
            limits.check_pivot(rule, args, dataset.df())?;
        }
    }
    Ok(())
}

/// Refuses a tool result whose output (`bytes`, from
/// [`ResultSummary::output_bytes`](crate::audit::ResultSummary::output_bytes),
/// every content kind) is above the `response_bytes` budget (none when
/// limits are off).
#[allow(
    clippy::result_large_err,
    reason = "LimitViolation is WP02's fixed public shape"
)]
fn check_response_size(limits: &Limits, tool: &str, bytes: usize) -> Result<(), LimitViolation> {
    let Some(max) = limits.response_bytes else {
        return Ok(());
    };
    if u64::try_from(bytes).is_ok_and(|b| b <= max) {
        return Ok(());
    }
    Err(LimitViolation {
        tool: tool.to_string(),
        parameter: "response_bytes".to_string(),
        requested: bytes.to_string(),
        limit: max.to_string(),
        override_key: "response_bytes",
        // The handler has run: say so, so a caller does not retry a change
        // that was already made.
        message: format!(
            "`{tool}` ran, but its output is {bytes} bytes, above this server's limit of {max} \
             bytes per response; any change it made, for example to the session's datasets, was \
             kept. Ask for less output, for example fewer rows, columns or grid points."
        ),
    })
}

/// The marker that ends a message cut to `response_bytes`.
#[cfg(feature = "http")]
const ERROR_CUT_MARKER: &str = " [cut: response_bytes]";

/// Cuts a failed result's `error` copy (its first text) to the room its content leaves under
/// `response_bytes`, so that content and copy together stay within the cap. When the content
/// leaves no room for the cut marker, the copy is the marker alone (so a cut copy is never
/// empty without saying why). Nothing changes when the copy fits or no cap is set.
#[cfg(feature = "http")]
fn fit_error_copy(result: &mut crate::transport::http::ToolResult, limits: &Limits) {
    let Some(max) = limits.response_bytes else {
        return;
    };
    let content = crate::audit::ResultSummary::of_tool_result(result).output_bytes();
    let room = usize::try_from(max)
        .unwrap_or(usize::MAX)
        .saturating_sub(content);
    if let Some(error) = result.error.as_mut()
        && error.len() > room
    {
        *error = if room < ERROR_CUT_MARKER.len() {
            ERROR_CUT_MARKER.trim_start().to_string()
        } else {
            p2a_text::ellipsize_bytes(error, room, ERROR_CUT_MARKER).into_owned()
        };
    }
}

/// Cuts the message of a refused call to `response_bytes` where a cap is set: the variants
/// whose message can quote a caller's input or a handler's text (`InvalidArguments`,
/// `QuotaExceeded`, `Internal`). The others carry fixed or already bounded texts and pass
/// unchanged.
#[cfg(feature = "http")]
fn bound_error_message(
    e: crate::exec::ToolCallError,
    limits: &Limits,
) -> crate::exec::ToolCallError {
    use crate::exec::ToolCallError;
    let Some(max) = limits.response_bytes else {
        return e;
    };
    let max = usize::try_from(max).unwrap_or(usize::MAX);
    let cut = |m: String| {
        if m.len() <= max {
            m
        } else {
            p2a_text::ellipsize_bytes(&m, max, ERROR_CUT_MARKER).into_owned()
        }
    };
    match e {
        ToolCallError::InvalidArguments(m) => ToolCallError::InvalidArguments(cut(m)),
        ToolCallError::QuotaExceeded(m) => ToolCallError::QuotaExceeded(cut(m)),
        ToolCallError::Internal(m) => ToolCallError::Internal(cut(m)),
        other => other,
    }
}

/// Logs a refusal with the knob that would raise the limit (`override_key`
/// is for operators; the caller sees only the message).
fn log_violation(v: &LimitViolation) {
    tracing::info!(
        tool = %v.tool,
        parameter = %v.parameter,
        requested = %v.requested,
        limit = %v.limit,
        override_key = v.override_key,
        "request refused by a resource limit"
    );
}

/// Logs a refusal and turns it into the stdio transport's JSON-RPC error:
/// `invalid_params` (-32602) whose data names the code, the parameter, the
/// requested value and the limit.
fn limit_error(v: LimitViolation) -> McpError {
    log_violation(&v);
    McpError::invalid_params(
        v.message,
        Some(serde_json::json!({
            "code": "limit_exceeded",
            "parameter": v.parameter,
            "requested": v.requested,
            "limit": v.limit,
        })),
    )
}

/// Logs a stdio tool call that panicked and turns it into its JSON-RPC
/// error: `internal_error` (-32603) with the governed path's text and data
/// code `internal`. The panic hook has already printed the panic's message
/// to stderr; the caller is not given it.
fn panic_error(tool: &str) -> McpError {
    let tool = crate::tools::limits::echo(tool);
    tracing::error!(tool, "tool call panicked");
    McpError::internal_error(
        format!("tool '{tool}' failed unexpectedly; the session is still usable"),
        Some(serde_json::json!({ "code": "internal" })),
    )
}

/// Runs `fut` to its end, or to a panic while it is polled, which comes
/// back as `Err` with the panic's payload, like
/// `futures::FutureExt::catch_unwind` (`futures` is an optional dependency
/// here, and the stdio transport is always built).
///
/// `AssertUnwindSafe` as on the governed path: a panicking call leaves this
/// server's state as it leaves a session's there. The tokio locks around the
/// datasets do not poison, and a held guard is released as the panic unwinds.
async fn catch_panic<F: std::future::Future>(fut: F) -> std::thread::Result<F::Output> {
    let mut fut = std::pin::pin!(fut);
    std::future::poll_fn(move |cx| {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fut.as_mut().poll(cx))) {
            Ok(std::task::Poll::Ready(output)) => std::task::Poll::Ready(Ok(output)),
            Ok(std::task::Poll::Pending) => std::task::Poll::Pending,
            Err(panic) => std::task::Poll::Ready(Err(panic)),
        }
    })
    .await
}

/// Logs a refusal and turns it into the governed path's 422 error.
#[cfg(feature = "http")]
fn log_and_convert(v: LimitViolation) -> crate::exec::ToolCallError {
    log_violation(&v);
    crate::exec::ToolCallError::from(v)
}

/// The most of a parser's message that an error gives back, in bytes. serde
/// quotes a mistyped string or an unknown variant in full, and that string
/// is the caller's: as long as a request body or a websocket message.
#[cfg(feature = "http")]
pub(crate) const MAX_QUOTE_BYTES: usize = 256;

/// How many of [`MAX_QUOTE_BYTES`] a cut message keeps of its end, where
/// serde says what it expected and, for a parse error, where it stopped.
#[cfg(feature = "http")]
const QUOTE_TAIL_BYTES: usize = 96;

/// How many of [`MAX_QUOTE_BYTES`] a cut message keeps of its start.
#[cfg(feature = "http")]
const QUOTE_HEAD_BYTES: usize = MAX_QUOTE_BYTES - QUOTE_TAIL_BYTES;

/// The text of `message` when it is at most [`MAX_QUOTE_BYTES`] long.
/// A longer one gives its first [`QUOTE_HEAD_BYTES`] and its last
/// [`QUOTE_TAIL_BYTES`] (each cut at a char boundary, so possibly fewer)
/// around a note of how many bytes were left out, so a message only a few
/// bytes over the limit comes out slightly longer than it went in (the note
/// is longer than what it replaces); the result is still bounded. The text
/// is written into a buffer of that size, never built whole.
#[cfg(feature = "http")]
pub(crate) fn quote_cut(message: &dyn std::fmt::Display) -> String {
    let mut ends = QuoteEnds::default();
    // Writing to `QuoteEnds` never fails; a `Display` that fails anyway
    // leaves what it wrote before.
    let _ = std::fmt::write(&mut ends, format_args!("{message}"));
    ends.finish()
}

/// The longest end of `s` of at most `n` bytes that starts at a char
/// boundary.
#[cfg(feature = "http")]
fn last_bytes(s: &str, n: usize) -> &str {
    let mut start = s.len().saturating_sub(n);
    while !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// The `fmt::Write` behind [`quote_cut`]: keeps a message whole while it
/// fits in [`MAX_QUOTE_BYTES`], and then only its start and its end.
#[cfg(feature = "http")]
#[derive(Default)]
struct QuoteEnds {
    /// The message while it fits; its start once it did not.
    head: String,
    /// The last bytes written, once the message did not fit.
    tail: String,
    /// Whether the message did not fit.
    cut: bool,
    /// How many bytes were written in all.
    written: usize,
}

#[cfg(feature = "http")]
impl QuoteEnds {
    /// Append `s` to the tail, which keeps its last [`QUOTE_TAIL_BYTES`].
    fn push_tail(&mut self, s: &str) {
        if s.len() >= QUOTE_TAIL_BYTES {
            self.tail.clear();
            self.tail.push_str(last_bytes(s, QUOTE_TAIL_BYTES));
            return;
        }
        self.tail.push_str(s);
        let keep = last_bytes(&self.tail, QUOTE_TAIL_BYTES).len();
        let drop = self.tail.len() - keep;
        self.tail.drain(..drop);
    }

    fn finish(self) -> String {
        if !self.cut {
            return self.head;
        }
        let left_out = self.written - self.head.len() - self.tail.len();
        let unit = if left_out == 1 { "byte" } else { "bytes" };
        format!("{}[... {left_out} {unit} cut ...]{}", self.head, self.tail)
    }
}

#[cfg(feature = "http")]
impl std::fmt::Write for QuoteEnds {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.written = self.written.saturating_add(s.len());
        if self.cut {
            self.push_tail(s);
            return Ok(());
        }
        if self.head.len() + s.len() <= MAX_QUOTE_BYTES {
            self.head.push_str(s);
            return Ok(());
        }
        // It does not fit: keep the start in `head` and the end in `tail`.
        self.cut = true;
        if self.head.len() > QUOTE_HEAD_BYTES {
            let mut end = QUOTE_HEAD_BYTES;
            while !self.head.is_char_boundary(end) {
                end -= 1;
            }
            self.tail = self.head.split_off(end);
            self.push_tail(s);
        } else {
            let mut end = QUOTE_HEAD_BYTES - self.head.len();
            while !s.is_char_boundary(end) {
                end -= 1;
            }
            self.head.push_str(&s[..end]);
            self.push_tail(&s[end..]);
        }
        Ok(())
    }
}

// ============================================================================
// ServerHandler Implementation
// ============================================================================

/// The stdio server's instructions; the SQL tools are named only in builds that have them.
fn server_instructions() -> String {
    let databases = if cfg!(feature = "database") {
        ", or 'db_sqlite_query'/'db_duckdb_query' to query databases"
    } else {
        ""
    };
    format!(
        "prompt2analytics is a local data analytics engine. \
         Use 'load_dataset' to load a CSV or Parquet file{databases}. \
         Then use 'describe_dataset' for summary statistics, \
         'compute_correlation' for correlations, 'regression_ols' \
         for linear regression, 'regression_diagnostics' for model validation, \
         'panel_fixed_effects' or 'panel_random_effects' for panel data, \
         'hausman_test' to choose between FE/RE, 'iv_2sls' for instrumental \
         variables, 'diff_in_diff' for difference-in-differences, \
         'logit' or 'probit' for binary outcomes, \
         'ts_var' for VAR models, 'ts_varma' for VARMA models, \
         'ts_vecm' for cointegration analysis, 'ts_var_irf' for impulse responses, \
         'ml_kmeans' for K-means clustering, 'ml_dbscan' for DBSCAN clustering, \
         'ml_pca' for principal component analysis, visualization tools: \
         'viz_histogram', 'viz_scatter', 'viz_line', 'viz_boxplot', 'viz_heatmap' (static PNG), \
         or interactive tools: 'viz_scatter_interactive', 'viz_histogram_interactive', \
         'viz_line_interactive' (HTML/Plotly.js output)."
    )
}

/// The MCP handler of the stdio transport. Tool calls run the same request
/// limits as the governed HTTP-side path (arguments, dataset rows and pivot
/// shapes of this server's own datasets, response size) before and after
/// delegating to the tool router, and with `with_audit_logger` each call
/// leaves one audit entry
/// (origin and session id `stdio`). A call that panics is answered with the
/// JSON-RPC error -32603, data code `internal` (the governed path's 500
/// `internal`), and audited as `internal`; the server goes on serving.
/// Deadlines and dataset quotas are HTTP-only.
impl ServerHandler for AnalyticsServer {
    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParam>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(self.router_tools()))
    }

    async fn call_tool(
        &self,
        mut request: CallToolRequestParam,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, McpError> {
        let started = std::time::Instant::now();
        let tool = request.name.to_string();
        let known = self.tool_router.has_route(&tool);
        let limits = crate::tools::limits::current();

        // Look at the arguments as a JSON object without copying them (for
        // the limit check and the audit entry), then hand them back to the
        // request unchanged.
        // A parameterless tool has no request struct to refuse unknown fields, so its
        // arguments are refused here, in rmcp's wording for every other tool (TOOL-13), and
        // answered and audited as `invalid_arguments` below.
        let no_params_refusal = NO_PARAMS_TOOLS
            .contains(&tool.as_str())
            .then(|| request.arguments.as_ref().and_then(first_argument_key))
            .flatten()
            .map(|key| {
                McpError::invalid_params(
                    format!(
                        "failed to deserialize parameters: unknown field `{key}`, there are no \
                         fields"
                    ),
                    None,
                )
            });
        let had_arguments = request.arguments.is_some();
        let args = serde_json::Value::Object(request.arguments.take().unwrap_or_default());
        let audit = self.audit.as_deref().filter(|a| a.is_enabled()).map(|a| {
            let declared = self.declared_parameters(&tool);
            (a, crate::audit::sanitize_arguments(&args, &declared))
        });
        // The error is paired with its audit outcome. A panic in the limit
        // checks, the handler or the size check becomes the `internal`
        // error, so the call is answered and audited like any other (rmcp
        // would drop the request's task without a reply).
        let outcome: Result<CallToolResult, (McpError, &'static str)> = catch_panic(async {
            if let Some(e) = no_params_refusal {
                return Err((e, "invalid_arguments"));
            }
            let checked = if known {
                enforce_request_limits(&limits, &tool, &args, &self.datasets).await
            } else {
                Ok(())
            };
            if let (true, serde_json::Value::Object(map)) = (had_arguments, args) {
                request.arguments = Some(map);
            }
            checked.map_err(|v| (limit_error(v), "limit_exceeded"))?;
            // An unknown name gets the router's own error.
            let mut result = self
                .tool_router
                .call(ToolCallContext::new(self, request, context))
                .await
                .map_err(|e| {
                    let code = if !known {
                        "unknown_tool"
                    } else if e.code == ErrorCode::INVALID_PARAMS
                        || e.code == ErrorCode::INVALID_REQUEST
                    {
                        "invalid_arguments"
                    } else {
                        "internal"
                    };
                    (e, code)
                })?;
            // The vector versions of the charts are for p2a's own frontend.
            for item in &mut result.content {
                if let RawContent::Image(image) = &mut item.raw {
                    crate::tools::common::take_svg(image);
                }
            }
            let output_bytes = crate::audit::ResultSummary::of_call_result(&result).output_bytes();
            check_response_size(&limits, &tool, output_bytes)
                .map_err(|v| (limit_error(v), "limit_exceeded"))?;
            Ok(result)
        })
        .await
        .unwrap_or_else(|_panic| Err((panic_error(&tool), "internal")));

        if let Some((audit, arguments)) = audit {
            let (code, summary) = match &outcome {
                Ok(result) if result.is_error == Some(true) => (
                    "tool_error",
                    crate::audit::ResultSummary::of_call_result(result),
                ),
                Ok(result) => ("ok", crate::audit::ResultSummary::of_call_result(result)),
                Err((_, code)) => (*code, crate::audit::ResultSummary::default()),
            };
            let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            audit
                .log(crate::audit::AuditEntry::new(
                    "stdio",
                    "stdio",
                    &tool,
                    arguments,
                    code,
                    duration_ms,
                    summary,
                ))
                .await;
        }
        outcome.map_err(|(e, _)| e)
    }

    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            protocol_version: ProtocolVersion::V_2024_11_05,
            capabilities: ServerCapabilities::builder().enable_tools().build(),
            server_info: Implementation {
                name: "prompt2analytics".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                ..Default::default()
            },
            instructions: Some(server_instructions()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use p2a_core::data::Dataset;
    use polars::prelude::df;
    use rmcp::model::RawContent;

    /// Helper to create a server with a pre-loaded dataset
    async fn server_with_dataset(name: &str, dataset: Dataset) -> AnalyticsServer {
        let server = AnalyticsServer::new();
        server
            .datasets
            .write()
            .await
            .insert(name.to_string(), dataset);
        server
    }

    /// The quoted names in get_info().instructions are tools of this build (or optional ones).
    #[test]
    fn test_server_instructions_name_routed_tools() {
        let s = AnalyticsServer::new();
        let routed: Vec<String> = s
            .router_tools()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        let text = s.get_info().instructions.unwrap();
        let names: Vec<&str> = text.split('\'').skip(1).step_by(2).collect();
        assert!(names.len() >= 25, "{names:?}");
        for n in names {
            assert!(
                routed.iter().any(|r| r == n)
                    || crate::tools::registry::OPTIONAL_TOOLS.contains(&n),
                "{n}"
            );
        }
    }

    /// NO_PARAMS_TOOLS is exactly the set of routed tools with rmcp's parameterless schema.
    #[test]
    fn test_no_params_tools_match_the_router() {
        let empty = serde_json::json!({"type": "object", "properties": {}});
        let mut found: Vec<String> = AnalyticsServer::new()
            .router_tools()
            .into_iter()
            .filter(|t| serde_json::Value::Object((*t.input_schema).clone()) == empty)
            .map(|t| t.name.to_string())
            .collect();
        found.sort();
        assert_eq!(
            found,
            NO_PARAMS_TOOLS
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn response_cap_counts_embedded_resources() {
        let limits = Limits::hosted()
            .with_overrides(&["response_bytes=200".to_string()])
            .unwrap();
        let result =
            CallToolResult::success(vec![Content::embedded_text("str:///t", "x".repeat(300))]);
        let bytes = crate::audit::ResultSummary::of_call_result(&result).output_bytes();
        let refused = check_response_size(&limits, "t", bytes);
        assert!(
            refused.is_err(),
            "300 bytes of resource text passed a 200-byte cap"
        );
        let v = refused.unwrap_err();
        assert_eq!(
            (v.parameter.as_str(), v.requested.as_str()),
            ("response_bytes", "300")
        );
    }

    #[test]
    fn response_cap_message_says_the_call_ran() {
        // The cap is checked after the handler ran: a state-changing tool
        // must not read as if nothing happened (a retry would then fail with
        // "already exists" or apply the change twice).
        let limits = Limits::hosted()
            .with_overrides(&["response_bytes=10".to_string()])
            .unwrap();
        let v = check_response_size(&limits, "create_dataset", 11).unwrap_err();
        assert!(
            v.message
                .starts_with("`create_dataset` ran, but its output is 11 bytes"),
            "{}",
            v.message
        );
        assert!(v.message.contains("was kept"), "{}", v.message);
        assert!(v.message.contains("Ask for less output"), "{}", v.message);
    }

    #[cfg(feature = "database")]
    #[test]
    fn declared_parameters_are_the_schema_properties() {
        let server = AnalyticsServer::new();
        let mut sqlite = server.declared_parameters("db_sqlite_query");
        sqlite.names.sort_unstable();
        assert_eq!(sqlite.names, ["db_path", "name", "query"]);
        assert!(sqlite.structs.is_empty());
        assert_eq!(
            server.declared_parameters("no_such_tool"),
            crate::audit::DeclaredParameters::default()
        );
        // The structs are the ones the request limits read fields of.
        let report = server.declared_parameters("generate_report");
        assert_eq!(report.structs, ["sections[]", "sections[].content[]"]);
        let random = server.declared_parameters("generate_random_data");
        assert_eq!(random.structs, ["columns[]", "columns[].distribution"]);
        // No tool keeps a top-level parameter outside `properties`, where the
        // audit log would not see it as declared.
        for tool in server.tool_router.list_all() {
            let schema = &tool.input_schema;
            let hidden: Vec<&str> = ["$ref", "allOf", "anyOf", "oneOf"]
                .into_iter()
                .filter(|k| schema.contains_key(*k))
                .collect();
            assert!(hidden.is_empty(), "{}: {hidden:?}", tool.name);
        }
    }

    /// The total bytes of a result's content and its `error` copy.
    #[cfg(feature = "http")]
    fn result_bytes(r: &crate::transport::http::ToolResult) -> usize {
        crate::audit::ResultSummary::of_tool_result(r).output_bytes()
            + r.error.as_ref().map_or(0, String::len)
    }

    #[cfg(feature = "http")]
    fn response_cap(bytes: u64) -> Limits {
        Limits::hosted()
            .with_overrides(&[format!("response_bytes={bytes}")])
            .unwrap()
    }

    /// A failed result's `error` copy is cut to the room its content leaves under
    /// `response_bytes`; with room enough, or no cap, it stays whole.
    #[cfg(feature = "http")]
    #[test]
    fn a_failed_results_error_copy_fits_the_response_cap() {
        use crate::transport::http::{ContentItem, ToolResult};
        let failed = || ToolResult {
            success: false,
            content: vec![ContentItem::Text {
                text: "e".repeat(1_000),
            }],
            error: Some("e".repeat(1_000)),
        };
        let mut r = failed();
        fit_error_copy(&mut r, &response_cap(1_500));
        assert!(
            matches!(&r.content[..], [ContentItem::Text { text }] if *text == "e".repeat(1_000))
        );
        let error = r.error.as_deref().unwrap();
        assert!(error.ends_with(ERROR_CUT_MARKER), "{error}");
        assert!(error.starts_with("eee"), "{error}");
        assert!(result_bytes(&r) <= 1_500, "{}", result_bytes(&r));
        for limits in [response_cap(4_000), Limits::off()] {
            let mut r = failed();
            fit_error_copy(&mut r, &limits);
            assert_eq!(r.error, Some("e".repeat(1_000)));
        }
        // no room for the marker after the content: the copy is the marker alone
        let mut r = failed();
        fit_error_copy(&mut r, &response_cap(1_010));
        assert_eq!(r.error.as_deref(), Some("[cut: response_bytes]"));
    }

    /// Through the governed path: a failed result that quotes a long argument stays within
    /// `response_bytes`, its `error` copy included.
    #[cfg(feature = "http")]
    #[test]
    fn a_failed_call_stays_within_the_response_cap() {
        use crate::session::Session;
        crate::tools::limits::with_limits(response_cap(1_500), || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    let session = Session::new("cap".into(), None);
                    let server = AnalyticsServer::with_session(&session);
                    let r = server
                        .call_tool_with_session(
                            "describe_dataset",
                            serde_json::json!({"dataset": "d".repeat(1_000)}),
                            &session,
                        )
                        .await
                        .unwrap();
                    assert!(!r.success);
                    assert!(r.error.is_some());
                    assert!(result_bytes(&r) <= 1_500, "{}", result_bytes(&r));
                })
        });
    }

    /// A refused call's message is cut to `response_bytes` for the variants that can quote
    /// a caller's input or a handler's text; the others, and every message without a cap,
    /// stay as they are.
    #[cfg(feature = "http")]
    #[test]
    fn a_refused_calls_message_is_cut_to_the_response_cap() {
        use crate::exec::ToolCallError;
        let long = "x".repeat(5_000);
        let check = |e: ToolCallError| match e {
            ToolCallError::InvalidArguments(m)
            | ToolCallError::QuotaExceeded(m)
            | ToolCallError::Internal(m) => {
                assert!(m.len() <= 1_000 && m.ends_with(ERROR_CUT_MARKER), "{m}");
                assert!(m.starts_with("xxx"), "{m}");
            }
            other => panic!("{other:?}"),
        };
        check(bound_error_message(
            ToolCallError::InvalidArguments(long.clone()),
            &response_cap(1_000),
        ));
        check(bound_error_message(
            ToolCallError::QuotaExceeded(long.clone()),
            &response_cap(1_000),
        ));
        check(bound_error_message(
            ToolCallError::Internal(long.clone()),
            &response_cap(1_000),
        ));
        let untouched = || {
            vec![
                ToolCallError::UnknownTool(long.clone()),
                ToolCallError::LimitExceeded {
                    parameter: "p".into(),
                    requested: "1".into(),
                    limit: "0".into(),
                    message: long.clone(),
                },
                ToolCallError::SessionBusy {
                    retry_after_secs: 1,
                },
                ToolCallError::ServerBusy {
                    retry_after_secs: 1,
                },
                ToolCallError::MemoryPressure {
                    retry_after_secs: 1,
                },
                ToolCallError::DeadlineExceeded { limit_secs: 60 },
            ]
        };
        for e in untouched() {
            let before = e.to_string();
            assert_eq!(
                bound_error_message(e, &response_cap(1_000)).to_string(),
                before
            );
        }
        for e in [
            ToolCallError::InvalidArguments(long.clone()),
            ToolCallError::Internal(long.clone()),
        ] {
            let before = e.to_string();
            assert_eq!(bound_error_message(e, &Limits::off()).to_string(), before);
        }
    }

    /// Top-level arguments that are not an object (a derived request struct
    /// would take an array by field position, past the checks that read
    /// parameters by name) are refused on the governed path in both
    /// profiles; `set_seed` must not run.
    #[cfg(feature = "http")]
    #[test]
    fn governed_path_refuses_arguments_that_are_not_an_object() {
        use crate::exec::ToolCallError;
        use crate::session::Session;

        for limits in [Limits::off(), Limits::hosted()] {
            // The limits are this thread's for the whole runtime.
            crate::tools::limits::with_limits(limits, || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(async {
                        let session = Session::new("shape".into(), None);
                        let server = AnalyticsServer::with_session(&session);
                        for (args, kind) in [
                            (serde_json::json!([42]), "an array"),
                            (serde_json::json!("42"), "a string"),
                            (serde_json::json!(42), "a number"),
                            (serde_json::json!(false), "a boolean"),
                        ] {
                            let refused = server
                                .call_tool_with_session("set_seed", args.clone(), &session)
                                .await;
                            match refused {
                                Err(ToolCallError::InvalidArguments(m)) => assert_eq!(
                                    m,
                                    format!(
                                        "The arguments of `set_seed` are {kind}, but tool \
                                         arguments must be a JSON object that names each \
                                         parameter. Send each value under its parameter name, \
                                         as the tool's input schema lists them."
                                    )
                                ),
                                other => panic!("{args}: {other:?}"),
                            }
                        }
                        assert_eq!(*session.global_seed.read().await, None, "set_seed ran");
                        // The object form runs.
                        let ran = server
                            .call_tool_with_session(
                                "set_seed",
                                serde_json::json!({"seed": 42}),
                                &session,
                            )
                            .await
                            .unwrap();
                        assert!(ran.success, "{ran:?}");
                        assert_eq!(*session.global_seed.read().await, Some(42));
                    });
            });
        }
    }

    /// Arguments left out (`null`) are the empty object, as over stdio: a
    /// tool whose parameters are all optional runs.
    #[cfg(feature = "http")]
    #[tokio::test]
    async fn governed_path_takes_absent_arguments_as_the_empty_object() {
        let session = crate::session::Session::new("absent".into(), None);
        let server = AnalyticsServer::with_session(&session);
        for tool in ["get_seed", "list_datasets"] {
            let r = server
                .call_tool_with_session(tool, serde_json::Value::Null, &session)
                .await
                .unwrap_or_else(|e| panic!("{tool}: {e:?}"));
            assert!(r.success, "{tool}: {r:?}");
        }
    }

    /// An unknown tool's name is the caller's string (up to the WebSocket
    /// message cap): the refusal echoes it cut.
    #[cfg(feature = "http")]
    #[tokio::test]
    async fn unknown_tool_refusal_echoes_a_bounded_name() {
        use crate::exec::ToolCallError;
        let session = crate::session::Session::new("unknown".into(), None);
        let server = AnalyticsServer::with_session(&session);
        let name = "x".repeat(1_000_000);
        let e = server
            .call_tool_with_session(&name, serde_json::json!({}), &session)
            .await
            .expect_err("an unknown tool ran");
        assert!(matches!(e, ToolCallError::UnknownTool(_)), "{e:?}");
        assert_eq!(e.to_string(), format!("Unknown tool: {}", "x".repeat(64)));
        let e = server
            .call_tool_with_session("no_such_tool", serde_json::json!({}), &session)
            .await
            .expect_err("an unknown tool ran");
        assert_eq!(e.to_string(), "Unknown tool: no_such_tool");
    }

    /// `dispatch_tool`'s arms are written by hand, apart from the router that
    /// lists the tools, so a tool can be advertised (`tools/list`,
    /// `GET /api/tools`, the LLM's tool list) and still be unknown on the HTTP
    /// route, the LLM tool loop and websocket. Arguments that are not an object
    /// fail every typed arm's parsing before its handler runs, so only a name
    /// without an arm answers `UnknownTool`.
    #[cfg(feature = "http")]
    #[tokio::test]
    async fn every_advertised_tool_has_a_dispatch_arm() {
        use crate::exec::ToolCallError;
        let session = crate::session::Session::new("arms".into(), None);
        let server = AnalyticsServer::with_session(&session);
        let mut missing = Vec::new();
        for tool in server.tool_router.list_all() {
            let r = server
                .dispatch_tool(&tool.name, serde_json::json!("not an object"))
                .await;
            if let Err(ToolCallError::UnknownTool(_)) = r {
                missing.push(tool.name.to_string());
            }
        }
        assert!(
            missing.is_empty(),
            "advertised but not dispatched: {missing:?}"
        );
    }

    /// Splits what `quote_cut` made of a cut message into its start, the
    /// number of bytes it left out and its end.
    #[cfg(feature = "http")]
    fn quote_parts(quoted: &str) -> (&str, usize, &str) {
        let (head, rest) = quoted.split_once("[... ").expect("not cut");
        let (count, tail) = rest.split_once(" cut ...]").expect("not cut");
        let count = count.trim_end_matches(" bytes").trim_end_matches(" byte");
        (head, count.parse().unwrap(), tail)
    }

    /// A message of at most `MAX_QUOTE_BYTES` is given whole; a longer one
    /// gives its start and its end and how many bytes it left out.
    #[cfg(feature = "http")]
    #[test]
    fn quote_cut_keeps_the_two_ends_of_a_long_message() {
        let fits = "a".repeat(MAX_QUOTE_BYTES);
        assert_eq!(quote_cut(&fits), fits);
        let over = format!("{fits}b");
        assert_eq!(
            quote_cut(&over),
            format!(
                "{}[... 1 byte cut ...]{}b",
                "a".repeat(QUOTE_HEAD_BYTES),
                "a".repeat(QUOTE_TAIL_BYTES - 1)
            )
        );
        let long = format!("start{}end", "m".repeat(100_000));
        let quoted = quote_cut(&long);
        let (head, left_out, tail) = quote_parts(&quoted);
        assert_eq!(head.len(), QUOTE_HEAD_BYTES);
        assert_eq!(tail.len(), QUOTE_TAIL_BYTES);
        assert!(
            head.starts_with("start") && tail.ends_with("end"),
            "{quoted}"
        );
        assert_eq!(left_out, long.len() - MAX_QUOTE_BYTES);
    }

    /// Both ends are cut at char boundaries (here inside a three-byte
    /// character), so they may keep fewer bytes; what is left out is
    /// counted exactly.
    #[cfg(feature = "http")]
    #[test]
    fn quote_cut_cuts_at_char_boundaries() {
        let long = format!("xx{}", "€".repeat(200));
        let quoted = quote_cut(&long);
        let (head, left_out, tail) = quote_parts(&quoted);
        assert!(long.starts_with(head) && long.ends_with(tail), "{quoted}");
        assert!(head.len() < QUOTE_HEAD_BYTES, "{} bytes", head.len());
        assert!(tail.len() <= QUOTE_TAIL_BYTES, "{} bytes", tail.len());
        assert_eq!(head.len() + left_out + tail.len(), long.len());
    }

    /// A `Display` that writes its text in pieces of `self.1` characters.
    #[cfg(feature = "http")]
    struct InPieces<'a>(&'a str, usize);

    #[cfg(feature = "http")]
    impl std::fmt::Display for InPieces<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let chars: Vec<char> = self.0.chars().collect();
            for piece in chars.chunks(self.1) {
                f.write_str(&piece.iter().collect::<String>())?;
            }
            Ok(())
        }
    }

    /// The cut does not depend on how the message is written: one piece,
    /// or many that fill the start and then the end.
    #[cfg(feature = "http")]
    #[test]
    fn quote_cut_is_the_same_however_the_message_is_written() {
        for text in [
            "a".repeat(MAX_QUOTE_BYTES),
            format!("é{}", "a".repeat(MAX_QUOTE_BYTES)),
            format!("head {} tail", "€é".repeat(1_000)),
        ] {
            let whole = quote_cut(&text);
            for piece in [1, 2, 7, 50, 97, 300, 10_000] {
                assert_eq!(
                    quote_cut(&InPieces(&text, piece)),
                    whole,
                    "pieces of {piece}"
                );
            }
        }
    }

    /// serde quotes a mistyped string argument in full: the refusal gives it
    /// cut, and keeps the end, where serde says what it expected.
    #[cfg(feature = "http")]
    #[tokio::test]
    async fn an_argument_parse_error_quotes_the_value_cut() {
        use crate::exec::ToolCallError;
        let session = crate::session::Session::new("parse".into(), None);
        let server = AnalyticsServer::with_session(&session);
        let seed = "7".repeat(100_000);
        let e = server
            .call_tool_with_session("set_seed", serde_json::json!({ "seed": seed }), &session)
            .await
            .expect_err("a string seed ran");
        let ToolCallError::InvalidArguments(m) = &e else {
            panic!("{e:?}")
        };
        assert!(
            m.starts_with("Failed to parse arguments for 'set_seed': invalid type: string \"777"),
            "{m}"
        );
        assert!(m.contains(" bytes cut ...]"), "{m}");
        assert!(m.ends_with("777\", expected u64"), "{m}");
        assert!(m.len() < 2 * MAX_QUOTE_BYTES, "{} bytes", m.len());
        assert_eq!(*session.global_seed.read().await, None, "set_seed ran");
        // A short one is given whole.
        let e = server
            .call_tool_with_session("set_seed", serde_json::json!({"seed": "seven"}), &session)
            .await
            .expect_err("a string seed ran");
        assert_eq!(
            e.to_string(),
            "Failed to parse arguments for 'set_seed': invalid type: string \"seven\", \
             expected u64"
        );
    }

    // =========================================================================
    // stdio transport: a tool call that panics
    // =========================================================================

    type StdioLines =
        tokio::io::Lines<tokio::io::BufReader<tokio::io::ReadHalf<tokio::io::DuplexStream>>>;
    type StdioWriter = tokio::io::WriteHalf<tokio::io::DuplexStream>;

    /// The name of the test route whose handler panics.
    const PANICKING_TOOL: &str = "test_handler_panics";

    /// The test route's handler, which panics as a tool with a bug does.
    async fn handler_that_panics() -> Result<CallToolResult, McpError> {
        panic!("a bug in a tool handler")
    }

    fn call_handler_that_panics(
        _context: ToolCallContext<'_, AnalyticsServer>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<CallToolResult, McpError>> + Send + '_>,
    > {
        Box::pin(handler_that_panics())
    }

    /// A route for [`PANICKING_TOOL`], standing in for any handler panic not
    /// fixed yet, so the test does not depend on one.
    fn panicking_route() -> rmcp::handler::server::router::tool::ToolRoute<AnalyticsServer> {
        let mut schema = serde_json::Map::new();
        schema.insert("type".into(), "object".into());
        schema.insert("properties".into(), serde_json::json!({}));
        rmcp::handler::server::router::tool::ToolRoute::new_dyn(
            Tool::new(PANICKING_TOOL, "Panics.", Arc::new(schema)),
            call_handler_that_panics,
        )
    }

    async fn send_line(w: &mut StdioWriter, msg: serde_json::Value) {
        use tokio::io::AsyncWriteExt;
        w.write_all(format!("{msg}\n").as_bytes()).await.unwrap();
        w.flush().await.unwrap();
    }

    async fn next_message(lines: &mut StdioLines) -> serde_json::Value {
        let line = lines
            .next_line()
            .await
            .unwrap()
            .expect("the server closed the stream");
        serde_json::from_str(&line).unwrap()
    }

    /// Serves `server` over an in-memory stream, as the stdio transport does
    /// over stdin/stdout, and initialises the MCP session.
    async fn stdio_client(
        server: AnalyticsServer,
    ) -> (StdioLines, StdioWriter, tokio::task::JoinHandle<()>) {
        use rmcp::ServiceExt;
        use tokio::io::AsyncBufReadExt;
        let (client, server_end) = tokio::io::duplex(1 << 20);
        let service = tokio::spawn(async move {
            let running = server
                .serve(tokio::io::split(server_end))
                .await
                .expect("serve");
            let _ = running.waiting().await;
        });
        let (r, mut w) = tokio::io::split(client);
        let mut lines = tokio::io::BufReader::new(r).lines();
        send_line(
            &mut w,
            serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "server-tests", "version": "0"}}}),
        )
        .await;
        while next_message(&mut lines).await["id"] != 1 {}
        send_line(
            &mut w,
            serde_json::json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        )
        .await;
        (lines, w, service)
    }

    /// How many ping round trips the reply to a request may come after.
    /// A reply that comes at all comes within the first: rmcp runs each
    /// request as a task on the test's current_thread runtime, and the calls
    /// here wait on nothing outside it. Counting round trips, not seconds,
    /// keeps the test independent of the machine's speed.
    const ROUND_TRIPS: u64 = 20;

    /// The reply to request `id`, or `None` when it has not come after
    /// [`ROUND_TRIPS`] pings sent after it were answered.
    async fn reply_to(
        lines: &mut StdioLines,
        w: &mut StdioWriter,
        id: u64,
    ) -> Option<serde_json::Value> {
        let first_ping = 1_000 * id;
        let mut ping = first_ping;
        send_line(
            w,
            serde_json::json!({"jsonrpc": "2.0", "id": ping, "method": "ping"}),
        )
        .await;
        loop {
            let msg = next_message(lines).await;
            if msg["id"] == id {
                return Some(msg);
            }
            if msg["id"] == ping {
                if ping - first_ping + 1 == ROUND_TRIPS {
                    return None;
                }
                ping += 1;
                send_line(
                    w,
                    serde_json::json!({"jsonrpc": "2.0", "id": ping, "method": "ping"}),
                )
                .await;
            }
        }
    }

    /// A tool call whose handler panics gets a JSON-RPC error over stdio, as
    /// the governed path answers 500 `internal`, and leaves one audit entry
    /// with outcome `internal`, in both profiles. The server goes on
    /// answering.
    #[test]
    fn stdio_answers_and_audits_a_tool_call_that_panics() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = crate::config::AuditConfig {
            enabled: true,
            path: dir.path().join("audit.log").to_string_lossy().into_owned(),
        };
        // This handle keeps the writer alive until the log is read.
        let logger = Arc::new(crate::audit::AuditLogger::new(&cfg).unwrap());
        let runtime = || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
        };
        for limits in [Limits::off(), Limits::hosted()] {
            crate::tools::limits::with_limits(limits, || {
                runtime().block_on(async {
                    let mut server = AnalyticsServer::new().with_audit_logger(logger.clone());
                    server.tool_router.add_route(panicking_route());
                    let (mut lines, mut w, service) = stdio_client(server).await;
                    send_line(
                        &mut w,
                        serde_json::json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                            "params": {"name": PANICKING_TOOL, "arguments": {}}}),
                    )
                    .await;
                    let reply = reply_to(&mut lines, &mut w, 2)
                        .await
                        .expect("the call that panicked got no reply");
                    assert_eq!(reply["error"]["code"], -32603, "{reply}");
                    assert_eq!(
                        reply["error"]["message"],
                        format!(
                            "tool '{PANICKING_TOOL}' failed unexpectedly; the session is still \
                             usable"
                        ),
                        "{reply}"
                    );
                    assert_eq!(reply["error"]["data"]["code"], "internal", "{reply}");
                    // The next call is answered.
                    send_line(
                        &mut w,
                        serde_json::json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                            "params": {"name": "list_datasets", "arguments": {}}}),
                    )
                    .await;
                    let next = reply_to(&mut lines, &mut w, 3)
                        .await
                        .expect("the call after the panic got no reply");
                    assert!(next.get("error").is_none(), "{next}");
                    assert_ne!(next["result"]["isError"], true, "{next}");
                    drop(w);
                    service.abort();
                });
            });
        }
        runtime().block_on(logger.flush());
        let text = std::fs::read_to_string(&cfg.path).unwrap();
        let entries: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .filter(|e: &serde_json::Value| e["tool_name"] == PANICKING_TOOL)
            .collect();
        assert_eq!(entries.len(), 2, "{text}");
        for entry in entries {
            assert_eq!(entry["origin"], "stdio", "{entry}");
            assert_eq!(entry["session_id"], "stdio", "{entry}");
            assert_eq!(entry["outcome"], "internal", "{entry}");
            assert_eq!(entry["success"], false, "{entry}");
        }
        drop(logger);
    }

    /// A handler can suspend before it panics or ends (`server_stats` waits
    /// on the datasets lock first): `catch_panic` catches a panic on a later
    /// poll and passes on an output that comes after a suspension.
    /// `yield_now` suspends once, so the second poll is the one that panics
    /// or ends.
    #[tokio::test]
    async fn catch_panic_covers_the_polls_after_a_suspension() {
        let panicked = catch_panic(async {
            tokio::task::yield_now().await;
            panic!("after a suspension")
        })
        .await;
        let payload = panicked.expect_err("a panic after a suspension came back as Ok");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"after a suspension"),
            "the payload is not the panic's"
        );
        let ended = catch_panic(async {
            tokio::task::yield_now().await;
            7
        })
        .await;
        assert_eq!(ended.ok(), Some(7));
    }

    /// Helper to extract text from Content (Annotated<RawContent>)
    fn get_text_content(content: &Content) -> Option<String> {
        match &content.raw {
            RawContent::Text(text_content) => Some(text_content.text.clone()),
            _ => None,
        }
    }

    // =========================================================================
    // Phase 6: LLM-Assisted Data Cleaning Tests
    // =========================================================================
}

/// How tools are offered to the chat model in each `LlmToolMode`.
#[cfg(all(test, feature = "http", feature = "llm"))]
mod llm_tool_list_tests {
    use super::*;
    use crate::config::LlmToolMode;
    use crate::llm::{CORE_TOOLS, INTERNAL_TOOLS, P2A_HELP, P2A_RUN, TIER1_TOOLS, index_text};

    /// The per-call session server offers tools as the shared server does.
    #[tokio::test]
    async fn session_server_keeps_the_llm_tool_mode() {
        use crate::config::SessionConfig;
        use crate::session::SessionManager;
        let sessions = SessionManager::new(SessionConfig {
            ttl_minutes: 60,
            max_sessions: 10,
            evict_idle_minutes: None,
        });
        let id = sessions.create_session(None).await.unwrap();
        let session = sessions.get_session(&id).await.unwrap();
        let server = AnalyticsServer::new().with_llm_tool_mode(LlmToolMode::Tier1);
        assert_eq!(
            server.session_server(&session).llm_tool_mode(),
            LlmToolMode::Tier1
        );
    }

    fn names(mode: LlmToolMode) -> Vec<String> {
        AnalyticsServer::new()
            .with_llm_tool_mode(mode)
            .list_tools_for_llm()
            .into_iter()
            .map(|t| t.name)
            .collect()
    }

    #[test]
    fn index_mode_is_the_default() {
        assert_eq!(AnalyticsServer::new().llm_tool_mode(), LlmToolMode::Index);
    }

    #[test]
    fn index_mode_offers_core_and_meta_tools() {
        let mut want: Vec<String> = CORE_TOOLS.iter().map(|s| s.to_string()).collect();
        want.extend([P2A_HELP.to_string(), P2A_RUN.to_string()]);
        let mut got = names(LlmToolMode::Index);
        want.sort();
        got.sort();
        assert_eq!(got, want);
    }

    #[test]
    fn tier1_mode_offers_todays_list() {
        let registered: Vec<String> = AnalyticsServer::new()
            .router_tools()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        let mut want: Vec<String> = TIER1_TOOLS
            .iter()
            .filter(|t| registered.iter().any(|r| r == *t) && !INTERNAL_TOOLS.contains(t))
            .map(|s| s.to_string())
            .collect();
        let mut got = names(LlmToolMode::Tier1);
        want.sort();
        got.sort();
        assert_eq!(got, want);
    }

    #[test]
    fn index_mode_sends_far_fewer_tool_bytes() {
        let bytes = |mode| {
            serde_json::to_string(
                &AnalyticsServer::new()
                    .with_llm_tool_mode(mode)
                    .list_tools_for_llm()
                    .iter()
                    .map(|t| (&t.name, &t.description, &t.parameters))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
            .len()
        };
        let index = bytes(LlmToolMode::Index) + index_text(&|n| !INTERNAL_TOOLS.contains(&n)).len();
        let tier1 = bytes(LlmToolMode::Tier1);
        assert!(
            index * 10 < tier1 * 4,
            "index {index} bytes, tier1 {tier1} bytes"
        );
    }
}

/// Spatial weights and cleaning sessions live in the `Session` (MCP-4): a
/// session-scoped server is built per HTTP call, so state kept anywhere else
/// was gone by the next call. The Moran figures were computed in R 4.3.3
/// from spdep's formulas written out (see `session::test_fixtures`); they
/// are not an R-pinned case. They show that the stored k = 4 and k = 5
/// weights are the ones a later call uses.
#[cfg(all(test, feature = "http"))]
mod session_state_tests {
    use super::*;
    use crate::session::Session;
    use crate::session::test_fixtures::{cleaning_fixture, session_with, spatial_fixture};
    use crate::transport::http::{ContentItem, ToolResult};
    use p2a_validation::Tol;
    use serde_json::json;

    /// One call as the HTTP side makes it: a fresh session-scoped server.
    async fn call(s: &Session, tool: &str, args: serde_json::Value) -> ToolResult {
        AnalyticsServer::with_session(s)
            .call_tool_with_session(tool, args, s)
            .await
            .unwrap_or_else(|e| panic!("{tool}: {e:?}"))
    }

    fn text(r: &ToolResult) -> String {
        r.content
            .iter()
            .filter_map(|c| match c {
                ContentItem::Text { text } => Some(text.as_str()),
                ContentItem::Image { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn num(r: &ToolResult, label: &str) -> f64 {
        p2a_validation::text::labelled(&text(r), label)
            .unwrap_or_else(|| panic!("no number after {label:?} in:\n{}", text(r)))
    }

    fn neighbors(k: usize, name: &str) -> serde_json::Value {
        json!({"dataset": "sp", "x_coord": "x", "y_coord": "y", "method": "knn", "k": k,
               "weights_name": name})
    }

    fn moran(name: &str) -> serde_json::Value {
        json!({"dataset": "sp", "variable": "v", "weights": name})
    }

    // Moran figures computed in R 4.3.3 from spdep's formulas written out
    // (see `session::test_fixtures`); not an R-pinned case. Each is the f64
    // nearest the script's 17-digit output, written in its shortest form.
    /// k = 4: I (script 0.68715919057620856), variance (script
    /// 0.0095894910636934762), z.
    const MORAN_K4: (f64, f64, f64) =
        (0.6871591905762086, 0.009589491063693476, 7.2789719093779635);
    /// k = 5: I (script 0.65697404814893101), variance (script
    /// 0.0074262267610125639), z (script 7.9212144518526779).
    const MORAN_K5: (f64, f64, f64) = (0.656974048148931, 0.007426226761012564, 7.921214451852678);
    /// E[I] = -1 / (n - 1), n = 40.
    const MORAN_EXPECTED: f64 = -0.02564102564102564;

    #[tokio::test]
    async fn test_mcp_moran_test_finds_weights_from_an_earlier_call() {
        let s = session_with("sp", spatial_fixture()).await;
        for (k, w) in [(4, "w4"), (5, "w5")] {
            let r = call(&s, "spatial_neighbors", neighbors(k, w)).await;
            assert!(r.success, "{}", text(&r));
        }
        for (w, (i, var, z)) in [("w4", MORAN_K4), ("w5", MORAN_K5)] {
            let r = call(&s, "moran_test", moran(w)).await;
            // Pre-fix: "Spatial weights 'w4' not found. Use 'spatial_neighbors' first ..."
            assert!(r.success, "moran_test {w}: {}", text(&r));
            assert!(
                Tol::printed(6).allows(num(&r, "Moran I statistic:"), i),
                "{w}"
            );
            assert!(
                Tol::printed(6).allows(num(&r, "Expected I:"), MORAN_EXPECTED),
                "{w}"
            );
            assert!(Tol::printed(6).allows(num(&r, "Variance:"), var), "{w}");
            assert!(Tol::printed(4).allows(num(&r, "Z-score:"), z), "{w}");
        }
    }

    #[tokio::test]
    async fn test_mcp_cleaning_session_tools_share_state_across_calls() {
        let s = session_with("cl", cleaning_fixture()).await;
        let started = call(&s, "cleaning_session_start", json!({"dataset": "cl"})).await;
        assert!(started.success, "{}", text(&started));
        let shown = text(&started);
        let id = shown
            .lines()
            .find_map(|l| l.strip_prefix("Session ID: "))
            .unwrap_or_else(|| panic!("no session id in:\n{shown}"))
            .trim()
            .to_string();

        let listed = text(&call(&s, "list_cleaning_sessions", json!({})).await);
        // Pre-fix: "No active cleaning sessions."
        assert!(
            listed.contains(&id) && listed.contains("Rows: 10"),
            "{listed}"
        );

        let applied = call(
            &s,
            "cleaning_session_apply",
            json!({"session_id": id, "operation": "drop_na"}),
        )
        .await;
        assert!(applied.success, "{}", text(&applied));
        assert!(
            text(&applied).contains("Operation applied successfully!"),
            "{}",
            text(&applied)
        );

        let status = text(&call(&s, "cleaning_session_status", json!({"session_id": id})).await);
        assert!(status.contains("Checkpoints: 2 (current: #1)"), "{status}");
        // R: nrow(na.omit(cl)) = 7
        assert!(status.contains("Rows: 10 → 7 (-3)"), "{status}");

        let rolled = text(&call(&s, "cleaning_rollback", json!({"session_id": id})).await);
        for part in ["Rollback successful!", "Current checkpoint: 0", "Rows: 10"] {
            assert!(rolled.contains(part), "{part}: {rolled}");
        }

        let checkpoints = text(
            &call(
                &s,
                "cleaning_session_checkpoints",
                json!({"session_id": id}),
            )
            .await,
        );
        for part in ["#0: Initial state <-- current", "#1: drop_na (any)"] {
            assert!(checkpoints.contains(part), "{part}: {checkpoints}");
        }
    }

    #[tokio::test]
    async fn test_mcp_session_state_is_not_shared_between_sessions() {
        let s1 = session_with("sp", spatial_fixture()).await;
        let s2 = session_with("sp", spatial_fixture()).await;
        assert!(
            call(&s1, "spatial_neighbors", neighbors(4, "w4"))
                .await
                .success
        );
        let started = text(&call(&s1, "cleaning_session_start", json!({"dataset": "sp"})).await);
        let id = started
            .lines()
            .find_map(|l| l.strip_prefix("Session ID: "))
            .unwrap_or_else(|| panic!("no session id in:\n{started}"))
            .trim()
            .to_string();

        let theirs = call(&s2, "moran_test", moran("w4")).await;
        assert!(!theirs.success, "{}", text(&theirs));
        let error = theirs.error.clone().unwrap_or_default();
        assert!(error.contains("Spatial weights 'w4' not found"), "{error}");
        let listed = text(&call(&s2, "list_cleaning_sessions", json!({})).await);
        assert!(listed.contains("No active cleaning sessions."), "{listed}");
        let status = call(&s2, "cleaning_session_status", json!({"session_id": id})).await;
        assert!(!status.success, "{}", text(&status));
        assert!(text(&status).contains("not found"), "{}", text(&status));

        // Pre-fix this fails too: the weights were gone after the first call.
        let mine = call(&s1, "moran_test", moran("w4")).await;
        assert!(mine.success, "{}", text(&mine));
        assert!(Tol::printed(6).allows(num(&mine, "Moran I statistic:"), MORAN_K4.0));
    }

    #[tokio::test]
    async fn test_mcp_spatial_neighbors_stores_weights_in_the_session() {
        use crate::session::test_fixtures::spatial_v;
        use p2a_core::{MoranAlternative, WeightStyle};
        let s = session_with("sp", spatial_fixture()).await;
        assert!(
            call(&s, "spatial_neighbors", neighbors(4, "w4"))
                .await
                .success
        );
        let w = s.spatial_weights.read().await.get("w4").cloned().unwrap();
        assert_eq!(w.n(), 40);
        assert_eq!(w.neighbors().n_links(), 160);
        assert_eq!(w.style(), WeightStyle::RowStd);
        let m = p2a_core::moran_test(
            &ndarray::Array1::from(spatial_v()),
            &w,
            MoranAlternative::Greater,
        )
        .unwrap();
        let tol = Tol::stat(40);
        let (i, var, z) = MORAN_K4;
        assert!(tol.allows(m.statistic, i), "{}", m.statistic);
        assert!(tol.allows(m.variance, var), "{}", m.variance);
        assert!(tol.allows(m.z_score, z), "{}", m.z_score);
        assert!(tol.allows(m.expectation, -1.0 / 39.0), "{}", m.expectation);
    }

    /// The profiler behind `server_stats`' memory history is the session's
    /// (process uptime and peak RSS are process-wide since PR-H16), and two
    /// sessions do not share one.
    #[tokio::test]
    async fn test_mcp_server_stats_history_uses_the_session_profiler() {
        let s = session_with("sp", spatial_fixture()).await;
        let other = session_with("sp", spatial_fixture()).await;
        let (a, b) = (
            AnalyticsServer::with_session(&s),
            AnalyticsServer::with_session(&s),
        );
        assert!(Arc::ptr_eq(&a.memory_profiler, &b.memory_profiler));
        assert!(Arc::ptr_eq(&a.memory_profiler, &s.memory_profiler));
        assert!(Arc::ptr_eq(&a.spatial_weights, &s.spatial_weights));
        assert!(Arc::ptr_eq(&a.cleaning_sessions, &s.cleaning_sessions));
        assert!(!Arc::ptr_eq(
            &AnalyticsServer::with_session(&other).memory_profiler,
            &s.memory_profiler
        ));
        let ds = s.datasets.read().await.get("sp").cloned().unwrap();
        s.memory_profiler.write().await.track_dataset("sp", &ds);
        let shown = text(&call(&s, "server_stats", json!({"include_history": true})).await);
        // Pre-fix: no history (a fresh profiler per call).
        assert!(shown.contains("## Recent Memory History"), "{shown}");
        // The history row's last two cells: the tracked bytes and one dataset.
        let row = format!(
            "{:>15} {:>10}",
            crate::session::fmt_bytes(p2a_core::estimate_dataset_memory(&ds) as u64),
            1
        );
        assert!(shown.contains(&row), "{shown}");
        let theirs = text(&call(&other, "server_stats", json!({"include_history": true})).await);
        assert!(!theirs.contains("Recent Memory History"), "{theirs}");
    }
}
