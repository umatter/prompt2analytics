//! Machine learning tool handlers.
//!
//! This module defines ML tool handlers using the `#[tool_router(router = ml_router)]` pattern.

use rmcp::{
    ErrorData as McpError,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, Content},
    tool, tool_router,
};

use crate::server::AnalyticsServer;
use crate::tools::common::parse_choice;
use crate::tools::common::{
    MissingSummary, NaPolicy, append_missing_note, append_notes, error_text, limit_refusal,
    missing_json, notes_json, numeric_columns, numeric_matrix, parse_option,
};
use crate::tools::limits::{EnsembleChange, EnsembleTier};
use crate::tools::requests::causal::{BartCausalRequest, CausalForestRequest, HetTxRequest};
use crate::tools::requests::ml::*;

use p2a_core::Dataset;
use p2a_core::ml::shap::{ShapMethod, shap_values_model_with};
use p2a_core::ml::{
    BartCausalConfig, CausalForestConfig, bart_causal, causal_forest, run_bart_causal_config,
    run_causal_forest_config,
};
use p2a_core::options::Choices;
use p2a_core::polars::prelude::{NamedFrom, Series};
use p2a_core::{
    C50Config,
    CartConfig,
    CartMethod,
    CtreeConfig,
    CtreeTestStat,
    CtreeTestType,
    CubistConfig,
    EffectEstimationMethod,
    FeaturePerturbation,
    GbmConfig,
    GbmFamily,
    HetTestStat,
    HetTxConfig,
    Linkage,
    MboostBaseLearner,
    MboostConfig,
    MboostFamily,
    PprConfig,
    ShapConfig,
    SmoothingMethod,
    cmdscale,
    cmdscale_from_data,
    cutree,
    dbscan,
    hierarchical,
    kmeans,
    linear_svm,
    pca,
    ppr,
    random_forest,
    // SHAP values
    random_forest_with_trees,
    // C5.0 Decision Trees
    run_c50,
    run_cart,
    // Conditional Inference Trees
    run_ctree,
    // Cubist rule-based regression
    run_cubist,
    // GBM and CART
    run_gbm,
    run_hettx_dataset,
    // Model-based Boosting (mboost)
    run_mboost,
    shap_summary,
    tsne,
};

/// Appended to missing-value errors: these ML methods do not drop incomplete rows (R's
/// kmeans, prcomp and randomForest refuse NA too).
const ML_MISSING_HINT: &str =
    "Use munge_drop_na to remove the incomplete rows or munge_fill_na to impute them.";

/// Tool error "<prefix><message>", with [`ML_MISSING_HINT`] appended when the message is a
/// missing-value error.
fn ml_error(prefix: &str, e: impl std::fmt::Display) -> CallToolResult {
    let message = e.to_string();
    let text = if message.contains("missing value(s)") {
        format!("{prefix}{message} {ML_MISSING_HINT}")
    } else {
        format!("{prefix}{message}")
    };
    CallToolResult::error(vec![Content::text(text)])
}

/// Features (an n x k matrix in `features` order, allocated fallibly) and the target,
/// through one row mask under `policy`. The target is requested first, so
/// [`NaPolicy::Fail`] names it first when both have missing values. An empty `features` is
/// "At least one feature column must be specified". The last value is the dataset rows
/// kept, in order (all rows under [`NaPolicy::Fail`]).
fn features_and_target(
    dataset: &Dataset,
    features: &[String],
    target: &str,
    policy: NaPolicy,
) -> Result<
    (
        ndarray::Array2<f64>,
        ndarray::Array1<f64>,
        MissingSummary,
        Vec<usize>,
    ),
    String,
> {
    if features.is_empty() {
        return Err("At least one feature column must be specified".to_string());
    }
    let mut names: Vec<&str> = Vec::with_capacity(features.len() + 1);
    names.push(target);
    names.extend(features.iter().map(String::as_str));
    let cols = numeric_columns(dataset, &names, policy)?;
    let mut x = p2a_core::resource::try_zeros2(cols.n(), features.len(), "feature matrix")
        .map_err(|e| e.to_string())?;
    for (j, name) in features.iter().enumerate() {
        for (cell, &v) in x.column_mut(j).iter_mut().zip(cols.numeric(name)) {
            *cell = v;
        }
    }
    Ok((
        x,
        cols.numeric_array(target),
        cols.missing().clone(),
        cols.rows().to_vec(),
    ))
}

/// The refusal of a tree-ensemble fit on `n_rows` rows whose memory bound (`bound`, for a
/// number of rows at the request's settings) the installed `ensemble_bytes` budget does not
/// allow, checked before anything is fitted: the fit keeps every tree it grows, so the call's
/// deadline would stop it only after its memory had grown. `settings()` names the settings for
/// the refusal and `change()` what the request could change instead; both are called only for
/// a refusal ([`crate::tools::limits::Limits::check_ensemble`]).
fn ensemble_refusal(
    tool: &str,
    n_rows: usize,
    settings: impl FnOnce() -> String,
    change: impl FnOnce() -> EnsembleChange,
    bound: impl Fn(usize) -> u64,
) -> Option<CallToolResult> {
    crate::tools::limits::current()
        .check_ensemble(tool, n_rows, settings, change, bound)
        .err()
        .map(limit_refusal)
}

/// The fewest trees both tree-ensemble fits accept (they refuse 0).
const FEWEST_TREES: usize = 1;
/// The fewest causal-forest trees the refusals offer on `n_rows` rows:
/// `2 * (ceil(log2(max(n_rows, 2))) + 5)`, that many groups of `ci_group_size` (2, the default,
/// which the tool does not expose) trees. Each group draws its own half-sample, so a unit is in
/// all `g` of them with probability `0.5^g`, and `n_rows * 0.5^g` is at most 1/32: with high
/// probability every unit has an out-of-bag tree group, which one group (the least the fit
/// accepts) leaves to half of them.
fn fewest_forest_trees(n_rows: usize) -> usize {
    let groups = usize::BITS - (n_rows.max(2) - 1).leading_zeros();
    2 * (groups as usize + 5)
}
/// The shallowest trees both fits accept: at depth 0 each tree is a single leaf.
const SHALLOWEST_TREES: usize = 0;
/// The fewest bootstrap replications `bart_causal` accepts. Each replication fits
/// `max(1, n_trees / 4)` trees per arm, so two give a standard error at any `n_trees`.
const FEWEST_BART_REPLICATIONS: usize = 2;

/// One numeric setting a refused tree-ensemble request could change: the verb and the
/// parameter that name the change in the refusal (`lower`, `n_trees`), and how to set it, on a
/// dataset of the given rows, to the value of least memory the refusal offers (the least the
/// fit accepts, except the causal forest's trees: [`fewest_forest_trees`]).
type Knob<C> = (&'static str, &'static str, fn(&mut C, usize));

/// The changes among `knobs` that each lower `base`'s memory bound (`bound`) on their own,
/// worded for a refusal (`lower n_trees or max_depth, or raise min_node_size`; empty when none
/// does, because every setting is already at its least memory or has no effect there), the
/// bound once all of them are made, and the parameters chosen. In both fits' bounds each knob at its least memory takes
/// every part of the bound it affects to that part's floor, whatever the other knobs are, so a
/// knob that does not lower the bound alone does not lower it in any combination either, and
/// the bound returned is the least the knobs reach from `base`
/// (`tests::ensemble_changes_reach_the_least_memory_the_fits_accept`).
fn least_changes<C: Clone>(
    base: &C,
    n_rows: usize,
    bound: impl Fn(&C) -> u64,
    knobs: &[Knob<C>],
) -> (String, u64, Vec<&'static str>) {
    let from = bound(base);
    let mut least = base.clone();
    let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
    let mut chosen = Vec::new();
    for &(verb, parameter, set_least) in knobs {
        let mut alone = base.clone();
        set_least(&mut alone, n_rows);
        if bound(&alone) >= from {
            continue;
        }
        set_least(&mut least, n_rows);
        chosen.push(parameter);
        match groups.last_mut() {
            Some((v, parameters)) if *v == verb => parameters.push(parameter),
            _ => groups.push((verb, vec![parameter])),
        }
    }
    let advice = groups
        .iter()
        .map(|(verb, parameters)| match parameters.split_last() {
            Some((last, [])) => format!("{verb} {last}"),
            Some((last, rest)) => format!("{verb} {} or {last}", rest.join(", ")),
            None => String::new(),
        })
        .collect::<Vec<_>>()
        .join(", or ");
    (advice, bound(&least), chosen)
}

/// A later tier: `required`, the change it cannot do without, then the changes still left
/// after it (`least_changes` from the settings with `required` made, with their bound), to
/// make if that is not enough.
fn required_then(required: &str, (left, cheapest, _): (String, u64, Vec<&str>)) -> EnsembleTier {
    let advice = if left.is_empty() {
        required.to_string()
    } else {
        format!("{required} (and, if that is not enough, {left})")
    };
    EnsembleTier { advice, cheapest }
}

/// Appended to a causal-forest refusal's advice that offers `max_depth`: the core's
/// `max_depth` caps the causal trees only, so lowering it leaves the nuisance forests' part
/// of the bound where it is.
const MAX_DEPTH_SCOPE: &str =
    "; max_depth caps only the causal trees, not the Y.hat/W.hat nuisance forests";

/// What a refused `ml_causal_forest` request could change instead of its rows ([`Knob`]s:
/// fewer or shallower trees and larger leaves, each listed only when it lowers the bound from
/// the request's settings). Turning honest splitting off makes both of a tree's parts the
/// whole subsample, which can raise the bound as well as lower it, so it is never offered
/// beside them: when the request asks for honesty it is a second tier of its own, worded as
/// required, which the refusal offers only when the first tier cannot fit the rows.
fn forest_change(
    config: &CausalForestConfig,
    n_rows: usize,
    n_covariates: usize,
) -> EnsembleChange {
    let knobs: [Knob<CausalForestConfig>; 3] = [
        ("lower", "n_trees", |c, n| {
            c.n_trees = c.n_trees.min(fewest_forest_trees(n))
        }),
        ("lower", "max_depth", |c, _| c.max_depth = SHALLOWEST_TREES),
        ("raise", "min_node_size", |c, n| {
            c.min_node_size = c.min_node_size.max(n)
        }),
    ];
    let changes = |base: &CausalForestConfig| {
        let (mut advice, cheapest, chosen) = least_changes(
            base,
            n_rows,
            |c: &CausalForestConfig| c.memory_bound(n_rows, n_covariates),
            &knobs,
        );
        if chosen.contains(&"max_depth") {
            advice.push_str(MAX_DEPTH_SCOPE);
        }
        (advice, cheapest, chosen)
    };
    let mut tiers = Vec::new();
    let (advice, cheapest, _) = changes(config);
    if !advice.is_empty() {
        tiers.push(EnsembleTier { advice, cheapest });
    }
    if config.honesty {
        let without = CausalForestConfig {
            honesty: false,
            ..config.clone()
        };
        tiers.push(required_then("set honesty = false", changes(&without)));
    }
    EnsembleChange {
        tiers,
        parameters: if config.honesty {
            "n_trees, max_depth, min_node_size or honesty"
        } else {
            "n_trees, max_depth or min_node_size"
        },
    }
}

/// What a refused `ml_bart_causal` request could change instead of its rows ([`Knob`]s:
/// fewer or shallower trees and fewer bootstrap replications, each listed only when it lowers
/// the bound from the request's settings). Dropping the propensity score the request asks for
/// lowers the bound (one covariate fewer and no propensity trees), so it is offered beside
/// them as one more way; and, when the request asks for it, as a second tier worded as
/// required, which the refusal offers only when the first tier cannot fit the rows.
fn bart_change(config: &BartCausalConfig, n_rows: usize, n_covariates: usize) -> EnsembleChange {
    let knobs: [Knob<BartCausalConfig>; 3] = [
        ("lower", "n_trees", |c, _| c.n_trees = FEWEST_TREES),
        ("lower", "max_depth", |c, _| c.max_depth = SHALLOWEST_TREES),
        ("lower", "n_bootstrap", |c, _| {
            c.n_bootstrap = FEWEST_BART_REPLICATIONS
        }),
    ];
    let bound = |c: &BartCausalConfig| c.memory_bound(n_rows, n_covariates);
    let changes = |base: &BartCausalConfig| least_changes(base, n_rows, bound, &knobs);
    let without = BartCausalConfig {
        include_propensity: false,
        ..config.clone()
    };
    let mut tiers = Vec::new();
    let (advice, cheapest, _) = changes(config);
    if !advice.is_empty() {
        let advice = if config.include_propensity && bound(&without) < bound(config) {
            format!("{advice}, or set include_propensity = false")
        } else {
            advice
        };
        tiers.push(EnsembleTier { advice, cheapest });
    }
    if config.include_propensity {
        tiers.push(required_then(
            "set include_propensity = false",
            changes(&without),
        ));
    }
    EnsembleChange {
        tiers,
        parameters: if config.include_propensity {
            "n_trees, max_depth, n_bootstrap or include_propensity"
        } else {
            "n_trees, max_depth or n_bootstrap"
        },
    }
}

#[tool_router(router = ml_router, vis = "pub")]
impl AnalyticsServer {
    // ========================================================================
    // Clustering Tools
    // ========================================================================

    /// Run K-means clustering.
    #[tool(
        description = "K-means clustering (k-means++ starts, n_init restarts, Lloyd iterations until no assignment changes, as R's kmeans(algorithm = 'Lloyd')). Returns cluster sizes, centroids, inertia (R's tot.withinss), iterations and convergence, and a JSON block with each row's cluster (1..k, R's numbering; first 100 rows). With output_column, writes every row's cluster into the dataset. The columns are used as given, not standardized: when they are on different scales, standardize them first with munge_standardize. Seed: seed, else set_seed, else 42."
    )]
    pub async fn ml_kmeans(
        &self,
        Parameters(request): Parameters<KMeansRequest>,
    ) -> Result<CallToolResult, McpError> {
        let inputs: Vec<&str> = request.columns.iter().map(String::as_str).collect();
        let out_names: Vec<String> = request.output_column.iter().cloned().collect();
        if let Err(e) = check_output_names(&out_names, &inputs) {
            return error_text(e);
        }
        let Some(dataset) = self.dataset_snapshot(&request.dataset).await else {
            return dataset_not_found(&request.dataset);
        };

        let (data, _missing) = match numeric_matrix(&dataset, &request.columns, NaPolicy::Fail) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };

        // The core draws its starts from entropy without a seed: 42 keeps unseeded runs
        // reproducible.
        let seed = self.seed_for(request.seed).await;
        let result = match kmeans(
            data.view(),
            request.k,
            request.max_iterations,
            None, // tolerance
            request.n_init,
            Some(seed),
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("K-means clustering failed: ", e));
            }
        };

        let k = result.centroids.nrows();
        let n = result.labels.len();
        let mut text = format!(
            "K-Means Clustering Results\n\
             ==========================\n\
             Number of clusters: {k}\n\
             Iterations: {}\n\
             Inertia (WCSS): {:.4}\n\n\
             Cluster sizes (clusters 1..k, as R's kmeans()$cluster):\n",
            result.n_iterations, result.inertia
        );
        for (c, size) in result.cluster_sizes.iter().enumerate() {
            text.push_str(&format!("  Cluster {}: {size} points\n", c + 1));
        }
        text.push_str("Centroids:\n");
        for (c, row) in result.centroids.rows().into_iter().enumerate() {
            let v: Vec<String> = row.iter().map(|x| format!("{x:.4}")).collect();
            text.push_str(&format!("  Cluster {}: [{}]\n", c + 1, v.join(", ")));
        }
        let conv = Some((result.convergence.converged, result.convergence.iterations));
        append_notes(&mut text, conv, &result.warnings);

        let one_based: Vec<i64> = result.labels.iter().map(|&l| l as i64 + 1).collect();
        if let Some(name) = &request.output_column {
            let series = Series::new(name.as_str().into(), one_based.clone());
            match self
                .write_output_columns(&request.dataset, &dataset, &inputs, vec![series])
                .await
            {
                Ok(replaced) => text.push_str(&wrote_lines(
                    &out_names,
                    &replaced,
                    "Int64",
                    n,
                    &request.dataset,
                )),
                Err(e) => return error_text(e),
            }
        }

        let mut json = serde_json::json!({
            "n_observations": n,
            "k": k,
            "inertia": result.inertia,
            "seed": seed,
            "cluster_sizes": cluster_sizes_json(&result.labels, k),
            "cluster_assignments": first(&one_based, LABELS_SHOWN),
            "output_column": request.output_column,
        });
        merge_json(&mut json, notes_json(conv, &result.warnings));
        if n > LABELS_SHOWN {
            json["note"] = format!("Showing the first {LABELS_SHOWN} of {n} assignments").into();
        }
        text.push_str("\n\nJSON Summary:\n");
        text.push_str(&serde_json::to_string_pretty(&json).unwrap_or_default());
        Ok(CallToolResult::success(vec![Content::text(text)]))
    }

    /// Internal validity indices of a clustering.
    #[tool(
        description = "Internal validity indices of a clustering, to compare clusterings or choose the number of clusters: average silhouette width (and per cluster), Calinski-Harabasz, Davies-Bouldin and Dunn, on Euclidean distances of the feature columns (as R's cluster::silhouette and clusterCrit::intCriteria). Higher is better for silhouette, Calinski-Harabasz and Dunn, lower for Davies-Bouldin. Labels come from a column, e.g. ml_kmeans with output_column; to choose k, run the clustering for each k and compare. Missing values are refused."
    )]
    pub async fn ml_cluster_validity(
        &self,
        Parameters(request): Parameters<ClusterValidityRequest>,
    ) -> Result<CallToolResult, McpError> {
        if request.columns.contains(&request.cluster_column) {
            return error_text(format!(
                "cluster_column '{}' must not be one of the feature columns.",
                request.cluster_column
            ));
        }
        let Some(dataset) = self.dataset_snapshot(&request.dataset).await else {
            return dataset_not_found(&request.dataset);
        };
        let (data, _missing) = match numeric_matrix(&dataset, &request.columns, NaPolicy::Fail) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };
        let groups = match p2a_core::data::columns::ColumnRequest::new(dataset.df())
            .factor(&request.cluster_column)
            .na(NaPolicy::Fail)
            .extract()
        {
            Ok(c) => c,
            Err(e) => return Ok(ml_error("", e)),
        };
        let factor = groups.factor(&request.cluster_column);
        let labels: Vec<usize> = factor.codes.iter().map(|&c| c as usize).collect();
        let fail = |e: &dyn std::fmt::Display| Ok(ml_error("Cluster validity failed: ", e));
        let sil = match p2a_core::ml::cluster_validation::silhouette(data.view(), &labels) {
            Ok(r) => r,
            Err(e) => return fail(&e),
        };
        let ch = match p2a_core::ml::cluster_validation::calinski_harabasz(data.view(), &labels) {
            Ok(r) => r,
            Err(e) => return fail(&e),
        };
        let db = match p2a_core::ml::cluster_validation::davies_bouldin(data.view(), &labels) {
            Ok(r) => r,
            Err(e) => return fail(&e),
        };
        let dunn = match p2a_core::ml::cluster_validation::dunn_index(data.view(), &labels) {
            Ok(r) => r,
            Err(e) => return fail(&e),
        };
        let f = crate::tools::handlers::data::format_significant;
        let mut text = format!(
            "Cluster Validity\n\
             ================\n\
             Clusters: {} (n = {}), features: {}\n\
             Average silhouette width: {} (from -1 to 1; higher is better)\n\
             Calinski-Harabasz: {} (higher is better)\n\
             Davies-Bouldin: {} (lower is better)\n\
             Dunn: {} (higher is better)\n\n\
             Average silhouette width by cluster:\n",
            sil.n_clusters,
            sil.n,
            request.columns.join(", "),
            f(sil.average_silhouette),
            f(ch.ch_index),
            f(db.db_index),
            f(dunn.dunn_index),
        );
        let mut by_cluster = serde_json::Map::new();
        for (code, level) in factor.levels.iter().enumerate() {
            if let Some(&w) = sil.cluster_silhouettes.get(code) {
                text.push_str(&format!("  {level}: {}\n", f(w)));
                by_cluster.insert(level.clone(), serde_json::json!(w));
            }
        }
        let json = serde_json::json!({
            "n": sil.n,
            "n_clusters": sil.n_clusters,
            "average_silhouette": sil.average_silhouette,
            "silhouette_by_cluster": by_cluster,
            "calinski_harabasz": ch.ch_index,
            "davies_bouldin": db.db_index,
            "dunn": dunn.dunn_index,
        });
        text.push_str("\nJSON Summary:\n");
        text.push_str(&serde_json::to_string_pretty(&json).unwrap_or_default());
        Ok(CallToolResult::success(vec![Content::text(text)]))
    }

    /// Run DBSCAN clustering.
    #[tool(
        description = "Run DBSCAN (Density-Based Spatial Clustering of Applications with Noise) clustering. Finds clusters of arbitrary shape and identifies outliers as noise points. Does not require specifying number of clusters. Returns the number of clusters, noise points and core samples and the cluster sizes (no per-row labels). min_samples counts the point itself, as dbscan::dbscan's minPts."
    )]
    pub async fn ml_dbscan(
        &self,
        Parameters(request): Parameters<DBSCANRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let (data, _missing) = match numeric_matrix(dataset, &request.columns, NaPolicy::Fail) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };

        let result = match dbscan(data.view(), request.eps, request.min_samples) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("DBSCAN clustering failed: ", e));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Hierarchical (Agglomerative) clustering.
    #[tool(
        description = "Agglomerative clustering as R's hclust() on Euclidean distances (eight linkages, see linkage), cut by n_clusters (cutree(k)) or distance_threshold (cutree(h)). Returns cluster sizes, the top 50 merges and a JSON block with each row's cluster (1..k, R's cutree numbering; first 100 rows). With output_column, writes every row's cluster."
    )]
    pub async fn ml_hierarchical(
        &self,
        Parameters(request): Parameters<HierarchicalRequest>,
    ) -> Result<CallToolResult, McpError> {
        let inputs: Vec<&str> = request.columns.iter().map(String::as_str).collect();
        let out_names: Vec<String> = request.output_column.iter().cloned().collect();
        if let Err(e) = check_output_names(&out_names, &inputs) {
            return error_text(e);
        }
        let linkage_method = match parse_option(request.linkage.as_deref(), Linkage::Ward) {
            Ok(l) => l,
            Err(e) => return error_text(e),
        };
        let Some(dataset) = self.dataset_snapshot(&request.dataset).await else {
            return dataset_not_found(&request.dataset);
        };

        let (data, _missing) = match numeric_matrix(&dataset, &request.columns, NaPolicy::Fail) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };

        let result = match hierarchical(
            data.view(),
            request.n_clusters,
            linkage_method,
            request.distance_threshold,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("Hierarchical clustering failed: ", e));
            }
        };

        let k = result.n_clusters;
        let n = result.labels.len();
        let mut text = format!(
            "Hierarchical Clustering Results\n\
             ================================\n\
             Number of clusters: {k}\n\
             Linkage method: {}\n\n\
             Cluster sizes (clusters 1..k, as R's cutree()):\n",
            linkage_method.r_name()
        );
        let mut sizes = vec![0usize; k];
        for &l in &result.labels {
            if let Some(c) = sizes.get_mut(l) {
                *c += 1;
            }
        }
        for (c, size) in sizes.iter().enumerate() {
            text.push_str(&format!("  Cluster {}: {size} points\n", c + 1));
        }
        let merges = result.linkage_matrix.len();
        let skip = merges.saturating_sub(DENDROGRAM_ROWS);
        if skip > 0 {
            text.push_str(&format!(
                "\nDendrogram (merge history; the last {DENDROGRAM_ROWS} of {merges} merges, the \
                 top of the tree):\n"
            ));
        } else {
            text.push_str("\nDendrogram (merge history):\n");
        }
        text.push_str("  Step  Cluster1  Cluster2  Distance    Size\n");
        for (i, &(c1, c2, dist, size)) in result.linkage_matrix.iter().enumerate().skip(skip) {
            text.push_str(&format!(
                "  {:4}  {:8}  {:8}  {:10.4}  {:4}\n",
                i + 1,
                c1,
                c2,
                dist,
                size
            ));
        }

        let one_based: Vec<i64> = result.labels.iter().map(|&l| l as i64 + 1).collect();
        if let Some(name) = &request.output_column {
            let series = Series::new(name.as_str().into(), one_based.clone());
            match self
                .write_output_columns(&request.dataset, &dataset, &inputs, vec![series])
                .await
            {
                Ok(replaced) => text.push_str(&wrote_lines(
                    &out_names,
                    &replaced,
                    "Int64",
                    n,
                    &request.dataset,
                )),
                Err(e) => return error_text(e),
            }
        }

        let mut json = serde_json::json!({
            "n_observations": n,
            "n_clusters": k,
            "linkage": linkage_method.r_name(),
            "cluster_sizes": cluster_sizes_json(&result.labels, k),
            "cluster_assignments": first(&one_based, LABELS_SHOWN),
            "output_column": request.output_column,
        });
        if n > LABELS_SHOWN {
            json["note"] = format!("Showing the first {LABELS_SHOWN} of {n} assignments").into();
        }
        text.push_str("\n\nJSON Summary:\n");
        text.push_str(&serde_json::to_string_pretty(&json).unwrap_or_default());
        Ok(CallToolResult::success(vec![Content::text(text)]))
    }

    /// Cut a hierarchical clustering tree into groups.
    #[tool(
        description = "Cut a hierarchical clustering dendrogram into groups (cutree). First performs hierarchical clustering as R's hclust() (see linkage), then cuts the resulting tree at a specified number of clusters (k) or height. Returns each observation's cluster (1-based, R's cutree numbering; the first 100 in cluster_assignments) and the cluster sizes."
    )]
    pub async fn ml_cutree(
        &self,
        Parameters(request): Parameters<CutreeRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let (data, _missing) = match numeric_matrix(dataset, &request.columns, NaPolicy::Fail) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };

        let linkage_method = match parse_option(request.linkage.as_deref(), Linkage::Ward) {
            Ok(l) => l,
            Err(e) => return error_text(e),
        };

        // First, perform hierarchical clustering to get full dendrogram
        let hclust = match hierarchical(data.view(), Some(1), linkage_method, None) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("Hierarchical clustering failed: ", e));
            }
        };

        // Then cut the tree
        let result = match cutree(&hclust, request.k, request.cut_height) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("cutree failed: ", e));
            }
        };

        // Format output as JSON
        let mut cluster_counts: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        for &label in &result.labels {
            *cluster_counts.entry(label).or_insert(0) += 1;
        }

        let output = serde_json::json!({
            "n_observations": result.n,
            "n_clusters": result.k,
            "cut_height": result.cut_height,
            "cluster_assignments": first(&result.labels, LABELS_SHOWN),
            "cluster_sizes": cluster_counts,
            "note": if result.n > 100 { Some(format!("Showing first 100 of {} assignments", result.n)) } else { None }
        });

        Ok(CallToolResult::success(vec![Content::text(
            serde_json::to_string_pretty(&output).unwrap_or_else(|_| result.to_string()),
        )]))
    }

    // ========================================================================
    // Dimensionality Reduction Tools
    // ========================================================================

    /// Run PCA (Principal Component Analysis).
    #[tool(
        description = "Principal component analysis of the centred (not scaled) columns, as R's prcomp(). Returns explained variance, ratios and cumulative shares, and the loadings (rotation). With output_column = 'PC', writes the scores (prcomp()$x) as columns PC1..PCm."
    )]
    pub async fn ml_pca(
        &self,
        Parameters(request): Parameters<PCARequest>,
    ) -> Result<CallToolResult, McpError> {
        let inputs: Vec<&str> = request.columns.iter().map(String::as_str).collect();
        if let Some(prefix) = &request.output_column {
            if let Err(e) = check_output_names(std::slice::from_ref(prefix), &[]) {
                return error_text(e);
            }
        }
        let Some(dataset) = self.dataset_snapshot(&request.dataset).await else {
            return dataset_not_found(&request.dataset);
        };

        let (data, _missing) = match numeric_matrix(&dataset, &request.columns, NaPolicy::Fail) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };
        // The generated names depend only on the request and the matrix's shape (the core's
        // rule: n_components, else min(n, p); a larger value is refused by the core), so a
        // collision with an input column is refused before the fit.
        if let Some(prefix) = &request.output_column {
            let most = data.nrows().min(data.ncols());
            let m = request.n_components.unwrap_or(most).min(most);
            let names: Vec<String> = (1..=m).map(|j| format!("{prefix}{j}")).collect();
            if let Err(e) = check_output_names(&names, &inputs) {
                return error_text(e);
            }
        }

        let result = match pca(
            data.view(),
            request.n_components,
            request.output_column.is_some(),
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("PCA failed: ", e));
            }
        };
        let m = result.n_components;
        // A safety net: the names were checked before the fit from the same rule.
        let out_names: Vec<String> = match &request.output_column {
            Some(prefix) => (1..=m).map(|j| format!("{prefix}{j}")).collect(),
            None => Vec::new(),
        };
        if let Err(e) = check_output_names(&out_names, &inputs) {
            return error_text(e);
        }

        let mut text = result.to_string();
        let n = data.nrows();
        if let (Some(scores), false) = (&result.transformed, out_names.is_empty()) {
            let series: Vec<Series> = out_names
                .iter()
                .enumerate()
                .map(|(j, name)| Series::new(name.as_str().into(), scores.column(j).to_vec()))
                .collect();
            match self
                .write_output_columns(&request.dataset, &dataset, &inputs, series)
                .await
            {
                Ok(replaced) => text.push_str(&wrote_lines(
                    &out_names,
                    &replaced,
                    "Float64",
                    n,
                    &request.dataset,
                )),
                Err(e) => return error_text(e),
            }
        }

        let loadings: Vec<Vec<f64>> = result
            .components
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let mut json = serde_json::json!({
            "n_observations": n,
            "n_components": m,
            "explained_variance": result.explained_variance.to_vec(),
            "explained_variance_ratio": result.explained_variance_ratio.to_vec(),
            "loadings": loadings,
            "output_columns": if out_names.is_empty() { serde_json::Value::Null } else { serde_json::json!(out_names) },
        });
        if let Some(scores) = &result.transformed {
            let sample: Vec<Vec<f64>> = scores
                .rows()
                .into_iter()
                .take(5)
                .map(|r| r.to_vec())
                .collect();
            json["scores_sample"] = serde_json::json!(sample);
        }
        text.push_str("\n\nJSON Summary:\n");
        text.push_str(&serde_json::to_string_pretty(&json).unwrap_or_default());
        Ok(CallToolResult::success(vec![Content::text(text)]))
    }

    /// Run t-SNE dimensionality reduction.
    #[tool(
        description = "Run t-SNE (t-distributed Stochastic Neighbor Embedding) for visualizing high-dimensional data in 2D or 3D. Preserves local structure while revealing clusters. Follows Rtsne's defaults with the exact gradient (Rtsne theta = 0): exaggeration 12 for 250 iterations, momentum 0.5 then 0.8, eta (learning_rate) 200, a random N(0, 1e-4) start from the seed; the columns are used as given (no initial PCA, no normalisation). Returns the final KL divergence and the first 5 embedded points (no per-row output). Seed: seed, else set_seed, else 42."
    )]
    pub async fn ml_tsne(
        &self,
        Parameters(request): Parameters<TsneRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let (data, _missing) = match numeric_matrix(dataset, &request.columns, NaPolicy::Fail) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };

        let seed = self.seed_or_global(request.seed).await;

        let result = match tsne(
            data.view(),
            request.n_components,
            request.perplexity,
            request.max_iterations,
            request.learning_rate,
            seed,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("t-SNE failed: ", e));
            }
        };

        Ok(CallToolResult::success(vec![Content::text(
            result.to_string(),
        )]))
    }

    /// Run Classical Multidimensional Scaling (cmdscale).
    #[tool(
        description = "Classical Multidimensional Scaling (cmdscale) for embedding distances into Euclidean space. Takes a data matrix and computes a low-dimensional configuration that preserves pairwise Euclidean distances. Returns point coordinates and R's two goodness-of-fit measures (GOF). Useful for visualizing similarity/dissimilarity data."
    )]
    pub async fn ml_cmdscale(
        &self,
        Parameters(request): Parameters<CmdscaleRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let (data, _missing) = match numeric_matrix(dataset, &request.columns, NaPolicy::Fail) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };

        let k = request.k.unwrap_or(2);
        let is_dist = request.is_distance_matrix.unwrap_or(false);

        let result = if is_dist {
            // Input is already a distance matrix
            let n = data.nrows();
            if data.ncols() != n {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Distance matrix must be square. Got {} rows x {} cols.",
                    n,
                    data.ncols()
                ))]));
            }
            // Convert to nested Vec
            let dist: Vec<Vec<f64>> = (0..n).map(|i| data.row(i).to_vec()).collect();
            cmdscale(&dist, Some(k), Some(true), None)
        } else {
            // Compute Euclidean distances from data
            cmdscale_from_data(data.view(), Some(k))
        };

        match result {
            Ok(r) => {
                let output = serde_json::json!({
                    "n_points": r.n,
                    "k_dimensions": r.k,
                    "gof": {
                        "gof1": r.gof[0],
                        "gof2": r.gof[1],
                        "definition": "R's cmdscale GOF: sum of the k eigenvalues over sum |eigenvalues|, and over the sum of the positive ones"
                    },
                    "eigenvalues": first(&r.eig, r.k.min(10)),
                    "configuration": first(&r.points, 20),
                    "note": if r.n > 20 { Some(format!("Showing first 20 of {} points", r.n)) } else { None }
                });
                Ok(CallToolResult::success(vec![Content::text(
                    serde_json::to_string_pretty(&output).unwrap_or_else(|_| r.to_string()),
                )]))
            }
            Err(e) => Ok(ml_error("Classical MDS (cmdscale) failed: ", e)),
        }
    }

    // ========================================================================
    // Supervised Learning Tools
    // ========================================================================

    /// Run Random Forest regression (a regression forest only; ML-108).
    #[tool(
        description = "Run Random Forest regression: variance-reduction (MSE) splits with leaf means. A class label coded as numbers is averaged, not voted: there is no classification mode. Defaults differ from R's randomForest::randomForest() for regression: n_trees 100 (R ntree 500), features per split ceil(sqrt(p)) (R mtry max(floor(p/3), 1)), max_depth 10 (R unlimited), min_samples_split 2 (R has no split-size minimum; its nodesize 5 bounds terminal node size). Returns the out-of-bag R², feature importances (shares of IncNodePurity, the summed squared-error decrease, as randomForest's importance type 2) and a JSON block with the first 20 in-sample predictions (the mean over all trees, R's predict(rf, newdata = data); not rf$predicted, which is out-of-bag). With output_column, writes every row's prediction."
    )]
    pub async fn ml_random_forest(
        &self,
        Parameters(request): Parameters<RandomForestRequest>,
    ) -> Result<CallToolResult, McpError> {
        let mut inputs: Vec<&str> = request.features.iter().map(String::as_str).collect();
        inputs.push(&request.target);
        let out_names: Vec<String> = request.output_column.iter().cloned().collect();
        if let Err(e) = check_output_names(&out_names, &inputs) {
            return error_text(e);
        }
        let Some(dataset) = self.dataset_snapshot(&request.dataset).await else {
            return dataset_not_found(&request.dataset);
        };

        let (data, target, _missing, _rows) =
            match features_and_target(&dataset, &request.features, &request.target, NaPolicy::Fail)
            {
                Ok(d) => d,
                Err(e) => return Ok(ml_error("", e)),
            };

        let seed = self.seed_or_global(request.seed).await;

        let result = match random_forest(
            data.view(),
            target.view(),
            request.n_trees,
            request.max_depth,
            request.min_samples_split,
            request.max_features.as_deref(),
            seed,
            Some(request.features.clone()),
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("Random Forest failed: ", e));
            }
        };

        let n = result.predictions.len();
        let mut text = result.to_string();
        if let Some(name) = &request.output_column {
            let series = Series::new(name.as_str().into(), result.predictions.clone());
            match self
                .write_output_columns(&request.dataset, &dataset, &inputs, vec![series])
                .await
            {
                Ok(replaced) => text.push_str(&wrote_lines(
                    &out_names,
                    &replaced,
                    "Float64",
                    n,
                    &request.dataset,
                )),
                Err(e) => return error_text(e),
            }
        }
        let importance: Vec<serde_json::Value> = request
            .features
            .iter()
            .enumerate()
            .map(|(i, f)| {
                serde_json::json!({
                    "feature": f,
                    "share": result.feature_importances.get(i),
                    "inc_node_purity": result.inc_node_purity.get(i),
                })
            })
            .collect();
        let mut json = serde_json::json!({
            "n_observations": n,
            "n_trees": result.n_trees,
            "oob_r2": result.oob_score,
            "feature_importance": importance,
            "predictions_sample": first(&result.predictions, PREDICTIONS_SHOWN),
            "output_column": request.output_column,
        });
        if n > PREDICTIONS_SHOWN {
            json["note"] =
                format!("Showing the first {PREDICTIONS_SHOWN} of {n} predictions").into();
        }
        text.push_str("\n\nJSON Summary:\n");
        text.push_str(&serde_json::to_string_pretty(&json).unwrap_or_default());
        Ok(CallToolResult::success(vec![Content::text(text)]))
    }

    /// Run Linear SVM classification.
    #[tool(
        description = "Linear-kernel SVM for two classes: LIBSVM's C-SVC solver with a linear kernel on the raw columns, as e1071::svm(kernel = 'linear', type = 'C-classification', scale = FALSE); the two target values must be whole numbers, and the larger is the positive class. Rows with a missing value in the target or a feature are dropped (as e1071::svm's formula interface) and the count is reported. Returns the weights, bias, support-vector count, convergence and a JSON block with the first 20 predicted labels in the target's own labels. With output_column, writes each row's predicted label (null for dropped rows)."
    )]
    pub async fn ml_svm(
        &self,
        Parameters(request): Parameters<SvmRequest>,
    ) -> Result<CallToolResult, McpError> {
        let mut inputs: Vec<&str> = request.features.iter().map(String::as_str).collect();
        inputs.push(&request.target);
        let out_names: Vec<String> = request.output_column.iter().cloned().collect();
        if let Err(e) = check_output_names(&out_names, &inputs) {
            return error_text(e);
        }
        let Some(dataset) = self.dataset_snapshot(&request.dataset).await else {
            return dataset_not_found(&request.dataset);
        };

        let (data, target, missing, rows) =
            match features_and_target(&dataset, &request.features, &request.target, NaPolicy::Omit)
            {
                Ok(d) => d,
                Err(e) => return Ok(ml_error("", e)),
            };

        let result = match linear_svm(
            data.view(),
            target.view(),
            request.c,
            request.max_iterations,
            request.tolerance,
            Some(request.features.clone()),
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("SVM failed: ", e));
            }
        };

        // Predictions of the kept rows placed at their dataset rows; dropped rows are null.
        let n_rows = dataset.nrows();
        let mut per_row: Vec<Option<i64>> = vec![None; n_rows];
        for (&r, &p) in rows.iter().zip(&result.predictions) {
            if let Some(cell) = per_row.get_mut(r) {
                *cell = Some(i64::from(p));
            }
        }

        let mut out = result.to_string();
        append_missing_note(&mut out, &missing);
        if let Some(name) = &request.output_column {
            let series = Series::new(name.as_str().into(), per_row.clone());
            match self
                .write_output_columns(&request.dataset, &dataset, &inputs, vec![series])
                .await
            {
                Ok(replaced) => out.push_str(&wrote_lines(
                    &out_names,
                    &replaced,
                    "Int64",
                    n_rows,
                    &request.dataset,
                )),
                Err(e) => return error_text(e),
            }
        }
        let json = serde_json::json!({
            "n_observations": rows.len(),
            "class_labels": result.class_labels,
            "converged": result.converged,
            "iterations": result.n_iterations,
            "warnings": notes_json(None, &result.warnings)["warnings"].clone(),
            "predictions_sample": first(&per_row, PREDICTIONS_SHOWN),
            "missing": missing_json(&missing),
            "output_column": request.output_column,
        });
        out.push_str("\n\nJSON Summary:\n");
        out.push_str(&serde_json::to_string_pretty(&json).unwrap_or_default());
        Ok(CallToolResult::success(vec![Content::text(out)]))
    }

    /// Run Projection Pursuit Regression (PPR).
    #[tool(
        description = "Projection Pursuit Regression (PPR) - a dimension reduction regression that fits models of the form y = sum(f_k(alpha_k' * x)). Finds optimal projection directions and ridge functions. Returns projection directions, coefficients, fitted values, and goodness-of-fit metrics. Useful for non-linear regression when relationships are complex. Rows with a missing value in the target or a feature are dropped (as R's ppr formula interface) and reported under \"missing\"."
    )]
    pub async fn ml_ppr(
        &self,
        Parameters(request): Parameters<PprRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let (data, target, missing, _rows) = match features_and_target(
            dataset,
            &request.features,
            &request.target,
            NaPolicy::Omit,
        ) {
            Ok(d) => d,
            Err(e) => return Ok(ml_error("", e)),
        };

        let sm_method = match parse_option(request.sm_method.as_deref(), SmoothingMethod::Supsmu) {
            Ok(m) => m,
            Err(e) => return error_text(e),
        };

        let config = PprConfig {
            nterms: request.nterms.unwrap_or(1),
            max_terms: request.max_terms.unwrap_or(request.nterms.unwrap_or(1)),
            sm_method,
            bass: request.bass.unwrap_or(0.0),
            ..Default::default()
        };

        let target_values = target.to_vec();
        let result = match ppr(data.view(), &target_values, None, config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("PPR failed: ", e));
            }
        };

        // Format output
        let mut output = serde_json::json!({
            "nterms": result.nterms,
            "n_observations": result.n,
            "n_predictors": result.p,
            "projection_directions": result.alpha,
            "ridge_coefficients": result.beta,
            "gof_rss": result.gofn,
            "fitted_values_sample": first(&result.fitted, PREDICTIONS_SHOWN),
            "residuals_sample": first(&result.residuals, PREDICTIONS_SHOWN),
            "note": if result.n > PREDICTIONS_SHOWN { Some(format!("Showing first {PREDICTIONS_SHOWN} of {} fitted values", result.n)) } else { None }
        });
        let notes = crate::tools::common::notes_json(
            result
                .convergence
                .as_ref()
                .map(|c| (c.converged, c.iterations)),
            &result.warnings,
        );
        if let (Some(out), serde_json::Value::Object(notes)) = (output.as_object_mut(), notes) {
            out.extend(notes);
        }
        if let Some(m) = missing_json(&missing) {
            output["missing"] = m;
        }

        Ok(CallToolResult::success(vec![Content::text(
            serde_json::to_string_pretty(&output).unwrap_or_else(|_| format!("{:?}", result)),
        )]))
    }

    /// Run C5.0 Decision Tree classification.
    #[tool(
        description = "C5.0-style decision tree for classification (Quinlan's C4.5 rules): thresholds by information gain with Quinlan's (1996) MDL correction, attributes by gain ratio among those with at least mean gain, pessimistic-error pruning at confidence cf (0 < cf < 1); trials > 1 boosts with AdaBoost.M1 case weights, which enter every count of the next tree. Winnowing keeps the features above the 25th percentile of a first tree's importance. Returns rules by feature and class name, variable importance (gain ratios of the kept splits) and class predictions. Not checked against R's C50 package. The target can be integer class codes or a text, categorical or boolean column; labels are reported as class_names."
    )]
    pub async fn ml_c50(
        &self,
        Parameters(request): Parameters<C50Request>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let seed = self.seed_or_global(request.seed).await;

        // Build C5.0 config
        let config = C50Config {
            trials: request.trials.unwrap_or(1),
            rules: request.rules.unwrap_or(false),
            winnow: request.winnow.unwrap_or(false),
            min_cases: request.min_cases.unwrap_or(2),
            cf: request.cf.unwrap_or(0.25),
            seed,
            ..Default::default()
        };

        // Convert feature names to references
        let feature_refs: Vec<&str> = request.features.iter().map(|s| s.as_str()).collect();

        let result = match run_c50(dataset, &request.target, &feature_refs, &config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("C5.0 failed: ", e));
            }
        };

        // Build variable importance list
        let var_importance: Vec<serde_json::Value> = result
            .variable_importance
            .iter()
            .enumerate()
            .map(|(i, &imp)| {
                let name = result
                    .feature_names
                    .as_ref()
                    .and_then(|names| names.get(i))
                    .map(|s| s.as_str())
                    .unwrap_or("?");
                serde_json::json!({
                    "feature": name,
                    "importance": imp
                })
            })
            .collect();

        // Build rules list if available
        let rules_json: Option<Vec<serde_json::Value>> = result.rules.as_ref().map(|rules| {
            rules
                .iter()
                .take(20) // Limit to first 20 rules
                .map(|rule| {
                    serde_json::json!({
                        "rule_id": rule.id,
                        "conditions": rule.conditions.iter().map(|c| result.condition_text(c)).collect::<Vec<_>>(),
                        "predicted_class": rule.predicted_class,
                        "predicted_class_name": result.class_names.as_ref().map(|_| result.class_text(rule.predicted_class)),
                        "confidence": rule.confidence,
                        "support": rule.support,
                        "lift": rule.lift
                    })
                })
                .collect()
        });

        let n_predictions = result.predictions.len();

        // Create output JSON
        let output = serde_json::json!({
            "n_observations": n_predictions,
            "n_classes": result.n_classes,
            "class_labels": result.class_labels,
            "class_names": result.class_names,
            "actual_trials": result.actual_trials,
            "accuracy": result.accuracy,
            "error_rate": 1.0 - result.accuracy,
            "variable_importance": var_importance,
            "rules": rules_json,
            "n_rules": result.rules.as_ref().map(|r| r.len()).unwrap_or(0),
            "config": {
                "winnow": result.selected_features.is_some(),
                "boosting": result.actual_trials > 1,
                "min_cases": request.min_cases.unwrap_or(2),
                "cf": request.cf.unwrap_or(0.25)
            },
            "predictions_sample": first(&result.predictions, 20),
            "note": if n_predictions > 20 {
                Some(format!("Showing first 20 of {} predictions", n_predictions))
            } else {
                None
            }
        });

        Ok(CallToolResult::success(vec![Content::text(format!(
            "{}\n\nJSON Summary:\n{}",
            result,
            serde_json::to_string_pretty(&output).unwrap_or_default()
        ))]))
    }

    // ========================================================================
    // Causal ML Tools
    // ========================================================================

    /// Run Causal Forest for heterogeneous treatment effects (Wager & Athey 2018).
    #[tool(
        description = "Causal forest as grf::causal_forest: local centering (out-of-bag Y.hat and W.hat regression forests), honest trees with grf's gradient splits, out-of-bag CATEs with little-bags variance estimates, and the AIPW average treatment effect with SE sd(scores)/sqrt(n). Returns the ATE with its CI, CATE summaries, variable importance (split frequency) and oob_error, the out-of-bag R-loss. The default mtry is ceil(sqrt(p)), the mean of the Poisson number of candidate covariates per split (grf: min(ceil(sqrt(p) + 20), p))."
    )]
    pub async fn ml_causal_forest(
        &self,
        Parameters(request): Parameters<CausalForestRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let seed = self.seed_or_global(request.seed).await;

        let config = run_causal_forest_config(
            request.n_trees,
            request.min_node_size,
            request.honesty,
            request.max_depth,
            seed,
        );
        let n_covariates = request.covariates.len();
        let n_rows = dataset.nrows();
        if let Some(refusal) = ensemble_refusal(
            "ml_causal_forest",
            n_rows,
            || {
                format!(
                    "n_trees = {}, max_depth = {}, min_node_size = {} and honesty = {}",
                    config.n_trees, config.max_depth, config.min_node_size, config.honesty
                )
            },
            || forest_change(&config, n_rows, n_covariates),
            |rows| config.memory_bound(rows, n_covariates),
        ) {
            return Ok(refusal);
        }

        // Fit the configuration whose bound was checked.
        let cov_refs: Vec<&str> = request.covariates.iter().map(String::as_str).collect();
        let result = match causal_forest(
            dataset,
            &request.outcome,
            &request.treatment,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Causal Forest failed: {}",
                    e
                ))]));
            }
        };

        // The propensity range (overlap): [min, max] of the out-of-bag W.hat.
        let w_hat_range = (!result.w_hat.is_empty()).then(|| {
            let lo = result.w_hat.iter().copied().min_by(f64::total_cmp);
            let hi = result.w_hat.iter().copied().max_by(f64::total_cmp);
            [lo, hi]
        });
        // Create a summary JSON output
        let output = serde_json::json!({
            "ate": result.ate,
            "ate_se": result.ate_se,
            "ate_t_stat": result.ate_t_stat,
            "ate_p_value": result.ate_p_value,
            "ate_ci_lower": result.ate_ci_lower,
            "ate_ci_upper": result.ate_ci_upper,
            "ate_significance": result.ate_significance.stars(),
            "n_obs": result.n_obs,
            "n_trees": result.n_trees,
            "oob_error": result.oob_error,
            "variable_importance": result.variable_importance,
            "cate_summary": {
                "min": result.predictions.iter().cloned().fold(f64::INFINITY, f64::min),
                "max": result.predictions.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                "mean": result.predictions.iter().sum::<f64>() / result.predictions.len() as f64,
            },
            "se_method": "AIPW scores",
            "warnings": notes_json(None, &result.warnings)["warnings"].clone(),
            "w_hat_range": w_hat_range,
            "config": {
                "honesty": result.config.honesty,
                "min_node_size": result.config.min_node_size,
                "max_depth": result.config.max_depth,
                "ci_group_size": result.config.ci_group_size,
            }
        });

        Ok(CallToolResult::success(vec![Content::text(format!(
            "{}\n\nJSON Summary:\n{}",
            result,
            serde_json::to_string_pretty(&output).unwrap_or_default()
        ))]))
    }

    /// Run BART-based causal inference for heterogeneous treatment effects (bartCause style).
    #[tool(
        description = "BART Causal estimates heterogeneous treatment effects using Bayesian Additive Regression Trees methodology. Fits separate response surfaces for treated and control groups, then computes CATE = E[Y|T=1,X] - E[Y|T=0,X]. Uses bootstrap for uncertainty quantification. Returns: ATE with confidence interval, CATE estimates for each unit, variable importance for treatment effect heterogeneity. Simplified frequentist approximation to R's bartCause package."
    )]
    pub async fn ml_bart_causal(
        &self,
        Parameters(request): Parameters<BartCausalRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let seed = self.seed_or_global(request.seed).await;

        let config = run_bart_causal_config(
            request.n_trees,
            request.max_depth,
            request.n_bootstrap,
            request.include_propensity,
            seed,
        );
        let n_covariates = request.covariates.len();
        let n_rows = dataset.nrows();
        if let Some(refusal) = ensemble_refusal(
            "ml_bart_causal",
            n_rows,
            || {
                format!(
                    "n_trees = {}, max_depth = {}, n_bootstrap = {} and include_propensity = {}",
                    config.n_trees, config.max_depth, config.n_bootstrap, config.include_propensity
                )
            },
            || bart_change(&config, n_rows, n_covariates),
            |rows| config.memory_bound(rows, n_covariates),
        ) {
            return Ok(refusal);
        }

        // Fit the configuration whose bound was checked.
        let cov_refs: Vec<&str> = request.covariates.iter().map(String::as_str).collect();
        let result = match bart_causal(
            dataset,
            &request.outcome,
            &request.treatment,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "BART Causal failed: {}",
                    e
                ))]));
            }
        };

        // Create a summary JSON output
        let output = serde_json::json!({
            "ate": result.ate,
            "ate_se": result.ate_se,
            "ate_t_stat": result.ate_t_stat,
            "ate_p_value": result.ate_p_value,
            "ate_ci_lower": result.ate_ci_lower,
            "ate_ci_upper": result.ate_ci_upper,
            "ate_significance": result.ate_significance.stars(),
            "n_obs": result.n_obs,
            "n_treated": result.n_treated,
            "n_control": result.n_control,
            "n_trees": result.n_trees,
            "n_bootstrap": result.n_bootstrap,
            "variable_importance": result.variable_importance,
            "cate_summary": {
                "min": result.cate.iter().cloned().fold(f64::INFINITY, f64::min),
                "max": result.cate.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                "mean": result.cate.iter().sum::<f64>() / result.cate.len() as f64,
            },
            "config": {
                "include_propensity": result.config.include_propensity,
                "max_depth": result.config.max_depth,
                "min_node_size": result.config.min_node_size,
            }
        });

        Ok(CallToolResult::success(vec![Content::text(format!(
            "{}\n\nJSON Summary:\n{}",
            result,
            serde_json::to_string_pretty(&output).unwrap_or_default()
        ))]))
    }

    /// Run Treatment Effect Heterogeneity Test (hettx).
    #[tool(
        description = "Test for treatment effect heterogeneity by Fisherian randomization inference, as R's hettx (Ding, Feller & Miratrix 2016). H0: a constant treatment effect, tau_i = tau for every unit. The randomization p-value is maximized over a grid of 151 values of tau spanning a 1 - gamma confidence interval for the effect (gamma = 1e-4) and gamma is added, so the test holds whatever the constant effect is. Statistics: the variance (default), range, IQR or mean absolute deviation of the imputed unit effects (matching or regression imputation), or 'sks', the shifted Kolmogorov-Smirnov statistic, which imputes nothing (the default with effect_method 'stratified'). Returns the p-value, the imputed effects' summary and the ATE, and optionally decomposes the heterogeneity into a systematic part (explained by covariates) and an idiosyncratic part."
    )]
    pub async fn heterogeneity_test(
        &self,
        Parameters(request): Parameters<HetTxRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        // hettx's core draws from entropy without a seed: 42 keeps unseeded runs reproducible.
        let seed = self.seed_for(request.seed).await;

        let effect_method = match parse_option(
            request.effect_method.as_deref(),
            EffectEstimationMethod::Matching,
        ) {
            Ok(m) => m,
            Err(e) => return error_text(e),
        };
        // A spread statistic is constant over the assignments under the stratified method
        // (every imputed effect is the difference in means), so its default is SKS.
        let default_statistic = if effect_method == EffectEstimationMethod::Stratified {
            HetTestStat::SKS
        } else {
            HetTestStat::Variance
        };
        let test_statistic =
            match parse_option(request.test_statistic.as_deref(), default_statistic) {
                Ok(t) => t,
                Err(e) => return error_text(e),
            };

        let mut config = HetTxConfig::default();
        config.n_permutations = request.n_permutations.unwrap_or(1000);
        config.test_statistic = test_statistic;
        config.decompose = request.decompose.unwrap_or(true);
        config.effect_method = effect_method;
        config.n_neighbors = request.n_neighbors.unwrap_or(3);
        config.seed = Some(seed);
        config.compute_importance = true;

        let cov_refs: Vec<&str> = request
            .covariates
            .iter()
            .map(|s: &String| s.as_str())
            .collect();

        let result = match run_hettx_dataset(
            dataset,
            &request.outcome,
            &request.treatment,
            &cov_refs,
            config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Heterogeneity test failed: {}",
                    e
                ))]));
            }
        };

        // Create JSON summary
        let mut output = serde_json::json!({
            "test_statistic": result.test_statistic,
            "test_statistic_type": format!("{}", result.test_statistic_type),
            "p_value": result.p_value,
            "significance": result.significance.stars(),
            "ate": result.ate,
            "ate_se": result.ate_se,
            "n_obs": result.n_obs,
            "n_treated": result.n_treated,
            "n_control": result.n_control,
            "n_permutations": result.n_permutations,
            "seed": seed,
            "effect_summary": {
                "min": result.effect_summary.min,
                "p10": result.effect_summary.p10,
                "p25": result.effect_summary.p25,
                "median": result.effect_summary.median,
                "p75": result.effect_summary.p75,
                "p90": result.effect_summary.p90,
                "max": result.effect_summary.max,
                "std_dev": result.effect_summary.std_dev,
            }
        });

        // Add decomposition if available
        if let Some(ref decomp) = result.decomposition {
            output["decomposition"] = serde_json::json!({
                "total_variance": decomp.total_variance,
                "systematic_variance": decomp.systematic_variance,
                "idiosyncratic_variance": decomp.idiosyncratic_variance,
                "r_squared": decomp.r_squared,
                "systematic_p_value": decomp.systematic_p_value,
                "idiosyncratic_p_value": decomp.idiosyncratic_p_value,
                "covariate_importance": decomp.covariate_importance,
            });
        }

        Ok(CallToolResult::success(vec![Content::text(format!(
            "{}\n\nJSON Summary:\n{}",
            result,
            serde_json::to_string_pretty(&output).unwrap_or_default()
        ))]))
    }

    // ========================================================================
    // Cubist Rule-Based Regression
    // ========================================================================

    /// Run Cubist rule-based regression with linear models in terminal nodes.
    #[tool(
        description = "Cubist is a rule-based regression model with linear models in terminal nodes. Based on Quinlan's M5 model tree algorithm. Key features: (1) Rule extraction with linear regression in leaves, (2) Committee models (boosted ensembles) for improved accuracy, (3) Instance-based (k-NN) prediction adjustment. Returns rules, variable importance, and predictions. Based on Quinlan (1992) 'Learning with Continuous Classes' and R's Cubist package. r_squared and rmse are training values (leave-one-out in the neighbour step when neighbors > 0)."
    )]
    pub async fn ml_cubist(
        &self,
        Parameters(request): Parameters<CubistRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let seed = self.seed_or_global(request.seed).await;
        // Build configuration
        let config = CubistConfig {
            committees: request.committees.unwrap_or(1),
            neighbors: request.neighbors.unwrap_or(0),
            max_depth: request.max_depth.unwrap_or(10),
            min_split: request.min_split.unwrap_or(10),
            min_bucket: request.min_bucket.unwrap_or(5),
            seed,
            ..Default::default()
        };

        let feature_refs: Vec<&str> = request.features.iter().map(|s| s.as_str()).collect();

        let result = match run_cubist(dataset, &request.target, &feature_refs, &config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("Cubist regression failed: ", e));
            }
        };

        // Build rules summary for JSON output
        let rules_summary: Vec<serde_json::Value> = result
            .rules
            .iter()
            .take(10)
            .map(|rule| {
                let conditions: Vec<serde_json::Value> = rule
                    .conditions
                    .iter()
                    .map(|c| {
                        serde_json::json!({
                            "feature": c.feature,
                            "feature_name": c.feature_name,
                            "operator": c.operator,
                            "threshold": c.threshold
                        })
                    })
                    .collect();

                // coefficients is Vec<(usize, String, f64)> - (feature_idx, feature_name, coefficient)
                let coefficients: Vec<serde_json::Value> = rule
                    .coefficients
                    .iter()
                    .filter(|(_, _, coef)| coef.abs() > 1e-10)
                    .map(|(idx, name, coef)| {
                        serde_json::json!({
                            "feature_index": idx,
                            "feature": name,
                            "coefficient": coef
                        })
                    })
                    .collect();

                serde_json::json!({
                    "id": rule.id,
                    "coverage": rule.coverage,
                    "conditions": conditions,
                    "intercept": rule.intercept,
                    "coefficients": coefficients,
                    "mean_response": rule.mean_response
                })
            })
            .collect();

        // Variable importance (top 10)
        let var_importance: Vec<(String, f64)> = if let Some(ref names) = result.feature_names {
            names
                .iter()
                .zip(result.variable_importance.iter())
                .map(|(name, &imp)| (name.clone(), imp))
                .collect()
        } else {
            result
                .variable_importance
                .iter()
                .enumerate()
                .map(|(i, &imp)| (format!("X{}", i), imp))
                .collect()
        };
        let mut var_importance_sorted: Vec<(String, f64)> = var_importance
            .into_iter()
            .filter(|(_, v)| v.is_finite())
            .collect();
        var_importance_sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_importance: Vec<serde_json::Value> = var_importance_sorted
            .iter()
            .take(10)
            .map(|(name, imp)| serde_json::json!({"feature": name, "importance": imp}))
            .collect();

        let output = serde_json::json!({
            "n_observations": result.n_obs,
            "n_features": result.n_features,
            "committees": result.committees,
            "neighbors": result.neighbors,
            "n_rules": result.rules.len(),
            "variable_importance": top_importance,
            "rules_sample": rules_summary,
            "r_squared": result.train_r_squared,
            "rmse": result.train_rmse,
            "config": {
                "committees": config.committees,
                "neighbors": config.neighbors,
                "max_depth": config.max_depth,
                "min_split": config.min_split,
                "min_bucket": config.min_bucket
            }
        });

        Ok(CallToolResult::success(vec![Content::text(format!(
            "{}\n\nJSON Summary:\n{}",
            result,
            serde_json::to_string_pretty(&output).unwrap_or_default()
        ))]))
    }

    // ========================================================================
    // Model Interpretation Tools (XAI)
    // ========================================================================

    /// Compute SHAP values for model interpretation.
    #[tool(
        description = "SHAP values for a random-forest regression trained on target and features (n_trees, max_depth, seed). method 'tree' (default): exact TreeSHAP, O(T L D^2) per row, tree path-dependent values. method 'kernel': Kernel SHAP, interventional values over a background of at most 100 training rows; Kernel SHAP costs about max_obs x n_coalitions x background rows forest evaluations, n_coalitions = min(2^M - 2, n_samples). Returns the base value E[f], the SHAP values of the first 5 explained rows, mean |SHAP| importances, the additivity check (base + sum = prediction, tolerance 1e-8 relative to max(1, |f|)), optional TreeSHAP interaction values (for the first 3 explained rows: the main effects and the 10 largest pairwise cells, with the number of pairs not shown) and summary statistics."
    )]
    pub async fn ml_shap_values(
        &self,
        Parameters(request): Parameters<ShapValuesRequest>,
    ) -> Result<CallToolResult, McpError> {
        let method = match parse_option(request.method.as_deref(), ShapMethod::Tree) {
            Ok(m) => m,
            Err(e) => return error_text(e),
        };
        let perturbation = match request
            .feature_perturbation
            .as_deref()
            .map(|v| parse_option(Some(v), FeaturePerturbation::TreePathDependent))
            .transpose()
        {
            Ok(p) => p,
            Err(e) => return error_text(e),
        };
        let interactions = request.compute_interactions.unwrap_or(false);
        if interactions && method == ShapMethod::Kernel {
            return error_text(
                "SHAP interaction values are computed by TreeSHAP only; use method 'tree' or set \
                 compute_interactions = false"
                    .to_string(),
            );
        }
        let Some(dataset) = self.dataset_snapshot(&request.dataset).await else {
            return dataset_not_found(&request.dataset);
        };

        let (data, target, _missing, _rows) =
            match features_and_target(&dataset, &request.features, &request.target, NaPolicy::Fail)
            {
                Ok(d) => d,
                Err(e) => return Ok(ml_error("", e)),
            };

        // Limit observations if requested: all rows for TreeSHAP, at most 100 for Kernel SHAP
        // (each row costs a forest evaluation per coalition and background row).
        let default_rows = match method {
            ShapMethod::Tree => data.nrows(),
            ShapMethod::Kernel => data.nrows().min(KERNEL_BACKGROUND_MAX),
        };
        let max_obs = request.max_obs.unwrap_or(default_rows);
        let n_obs = data.nrows().min(max_obs);
        let data_subset = data.slice(ndarray::s![..n_obs, ..]).to_owned();

        let seed = self.seed_or_global(request.seed).await;

        // Train Random Forest and compute SHAP values
        let n_trees = request.n_trees.unwrap_or(50);
        let max_depth = request.max_depth.unwrap_or(6);

        // Train RF with tree storage for SHAP
        let model = match random_forest_with_trees(
            data.view(),
            target.view(),
            Some(n_trees),
            Some(max_depth),
            Some(2),
            Some("sqrt"),
            seed,
            Some(request.features.clone()),
        ) {
            Ok(m) => m,
            Err(e) => {
                return Ok(ml_error("Random Forest training failed: ", e));
            }
        };

        // Compute SHAP values
        let shap_config = ShapConfig {
            n_samples: request.n_samples,
            feature_perturbation: perturbation,
            compute_interactions: false,
            seed: seed.or(ShapConfig::default().seed),
            check_additivity: true,
        };
        // Kernel SHAP's background: the training rows, all of them up to 100, else 100 evenly
        // spaced in row order (deterministic; shap.sample's size).
        let background = match method {
            ShapMethod::Tree => None,
            ShapMethod::Kernel => {
                let n = data.nrows();
                if n <= KERNEL_BACKGROUND_MAX {
                    Some(data.clone())
                } else {
                    let idx: Vec<usize> = (0..KERNEL_BACKGROUND_MAX)
                        .map(|i| i * n / KERNEL_BACKGROUND_MAX)
                        .collect();
                    Some(data.select(ndarray::Axis(0), &idx))
                }
            }
        };

        let shap_result = match shap_values_model_with(
            &model,
            data_subset.view(),
            background.as_ref().map(|b| b.view()),
            method,
            &shap_config,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("SHAP value computation failed: ", e));
            }
        };

        // Interaction matrices only for the rows the JSON returns: each row costs about 2M + 1
        // TreeSHAP runs.
        let interaction_sample = if interactions {
            let rows = data_subset.nrows().min(3);
            let cfg = ShapConfig {
                n_samples: None,
                compute_interactions: true,
                ..shap_config.clone()
            };
            match shap_values_model_with(
                &model,
                data_subset.slice(ndarray::s![..rows, ..]),
                None,
                ShapMethod::Tree,
                &cfg,
            ) {
                Ok(r) => r
                    .interaction_values
                    .map(|mats| shap_interaction_summary(&mats, &request.features)),
                Err(e) => return Ok(ml_error("SHAP interaction values failed: ", e)),
            }
        } else {
            None
        };

        // Compute summary if requested
        let summary = if request.compute_summary.unwrap_or(true) {
            Some(shap_summary(&shap_result))
        } else {
            None
        };

        // Build SHAP values sample before json! macro
        let n_show = shap_result.n_obs.min(5);
        let shap_values_sample: Vec<serde_json::Value> = (0..n_show)
            .map(|i| {
                let row = shap_result.shap_values.row(i);
                let values: Vec<serde_json::Value> = shap_result
                    .feature_names
                    .as_ref()
                    .map(|names| {
                        names
                            .iter()
                            .zip(row.iter())
                            .map(|(name, &val)| {
                                serde_json::json!({
                                    "feature": name,
                                    "shap_value": val
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        row.iter()
                            .enumerate()
                            .map(|(j, &val)| {
                                serde_json::json!({
                                    "feature": format!("Feature_{}", j),
                                    "shap_value": val
                                })
                            })
                            .collect()
                    });
                serde_json::json!(values)
            })
            .collect();

        // Build feature importance list
        let feature_importance_list: Vec<serde_json::Value> = shap_result
            .feature_names
            .as_ref()
            .map(|names| {
                names
                    .iter()
                    .zip(shap_result.feature_importance.iter())
                    .map(|(name, &imp)| {
                        serde_json::json!({
                            "feature": name,
                            "mean_abs_shap": imp
                        })
                    })
                    .collect()
            })
            .unwrap_or_else(|| {
                shap_result
                    .feature_importance
                    .iter()
                    .enumerate()
                    .map(|(i, &imp)| {
                        serde_json::json!({
                            "feature": format!("Feature_{}", i),
                            "mean_abs_shap": imp
                        })
                    })
                    .collect()
            });

        // Build summary if available
        let summary_json = summary.map(|s| {
            let top_features: Vec<serde_json::Value> = s
                .feature_names
                .iter()
                .zip(s.mean_abs_shap.iter())
                .zip(s.std_shap.iter())
                .zip(s.importance_rank.iter())
                .map(|(((name, &mean_abs), &std), &rank)| {
                    serde_json::json!({
                        "feature": name,
                        "mean_abs_shap": mean_abs,
                        "std_shap": std,
                        "rank": rank
                    })
                })
                .collect();
            serde_json::json!({ "top_features": top_features })
        });

        // Create output
        let mut output = serde_json::json!({
            "method": shap_result.method.to_string(),
            "feature_perturbation": shap_result.feature_perturbation.to_string(),
            "exact": shap_result.exact,
            "n_coalitions": shap_result.n_coalitions,
            "kernel_background_rows": background.as_ref().map(|b| b.nrows()),
            "seed": shap_result.seed,
            "warnings": notes_json(None, &shap_result.warnings)["warnings"].clone(),
            "n_observations": shap_result.n_obs,
            "n_features": shap_result.n_features,
            "base_value": shap_result.base_value,
            "additivity_check": shap_result.additivity_check_passed,
            "max_additivity_error": shap_result.max_additivity_error,
            "model_info": {
                "n_trees": n_trees,
                "max_depth": max_depth,
                "oob_score": model.oob_score
            },
            "feature_importance": feature_importance_list,
            "summary": summary_json,
            "shap_values_sample": shap_values_sample,
            "note": if n_obs < data.nrows() {
                Some(format!("SHAP values computed for {} of {} observations", n_obs, data.nrows()))
            } else {
                None::<String>
            }
        });

        if let Some(sample) = interaction_sample {
            output["interaction_values_sample"] = sample;
        }

        Ok(CallToolResult::success(vec![Content::text(format!(
            "{}\n\nJSON Summary:\n{}",
            shap_result,
            serde_json::to_string_pretty(&output).unwrap_or_default()
        ))]))
    }

    // ========================================================================
    // Statistical Decision Trees
    // ========================================================================

    /// Run Conditional Inference Trees (ctree) for regression or classification.
    #[tool(
        description = "Conditional inference trees as partykit::ctree (Hothorn, Hornik & Zeileis 2006). At each node every input is tested for independence from the response with the conditional linear statistic (numeric inputs untransformed; class indicators for a categorical response; asymptotic chi-squared p-values, Bonferroni-adjusted as partykit does, 1 - (1 - p)^m; or Monte Carlo permutation p-values with testtype 'montecarlo'). The most significant input is split at the cut that maximises the two-sample statistic (x <= the observed break goes left), and growth stops when no adjusted p-value is below 1 - mincriterion. A numeric target fits a regression tree; a text, categorical or boolean target, or classification = true, fits a classification tree (at most max(2, min(1000, n / 2)) classes). Variable importance is the sum of 1 - adjusted p over the splits on each input, not partykit's permutation varimp. root_tests reports every input's statistic and raw and adjusted p-value at the root."
    )]
    pub async fn ml_ctree(
        &self,
        Parameters(request): Parameters<CtreeRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let teststat = match parse_option(request.teststat.as_deref(), CtreeTestStat::Quadratic) {
            Ok(t) => t,
            Err(e) => return error_text(e),
        };
        let testtype = match parse_option(request.testtype.as_deref(), CtreeTestType::Bonferroni) {
            Ok(t) => t,
            Err(e) => return error_text(e),
        };

        // Build configuration. A request giving only minbucket gets the smallest minsplit the
        // fit accepts (splits need minbucket rows on each side), not partykit's fixed 20.
        let minbucket = request.minbucket.unwrap_or(7);
        let mut config = CtreeConfig::default();
        config.mincriterion = request.mincriterion.unwrap_or(0.95);
        config.minbucket = minbucket;
        config.minsplit = request
            .minsplit
            .unwrap_or_else(|| 20.max(minbucket.saturating_mul(2)));
        config.maxdepth = request.maxdepth.unwrap_or(0);
        config.teststat = CtreeTestStat::choices().canonical(teststat).to_string();
        config.testtype = CtreeTestType::choices().canonical(testtype).to_string();
        config.seed = self.seed_or_global(request.seed).await;
        config.classification = request.classification;
        if let Some(b) = request.n_permutations {
            config.nresample = b;
        }

        let feature_refs: Vec<&str> = request.features.iter().map(|s| s.as_str()).collect();

        // the Monte Carlo work, bounded before the fit (`ctree_permutation_work`)
        if testtype == CtreeTestType::MonteCarlo
            && let Err(v) = crate::tools::limits::current().check_ctree_permutations(
                "ml_ctree",
                config.nresample,
                dataset.df().height(),
                feature_refs.len(),
            )
        {
            return Ok(limit_refusal(v));
        }

        let result = match run_ctree(dataset, &request.target, &feature_refs, &config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("Conditional Inference Trees failed: ", e));
            }
        };

        // Build tree structure for JSON output
        fn node_to_json(
            node: &p2a_core::CtreeNode,
            feature_names: &Option<Vec<String>>,
        ) -> serde_json::Value {
            let mut obj = serde_json::json!({
                "id": node.id,
                "n_samples": node.n,
                "prediction": node.prediction
            });

            if let Some(ref split) = node.split {
                let var_name = feature_names
                    .as_ref()
                    .and_then(|names| names.get(split.feature))
                    .cloned()
                    .unwrap_or_else(|| format!("X{}", split.feature));
                obj["split"] = serde_json::json!({
                    "feature_index": split.feature,
                    "feature_name": var_name,
                    "threshold": split.threshold,
                    "p_value": split.p_value,
                    "statistic": split.statistic
                });
            }

            if let (Some(left), Some(right)) = (&node.left, &node.right) {
                obj["left"] = node_to_json(left, feature_names);
                obj["right"] = node_to_json(right, feature_names);
            }

            if let Some(ref probs) = node.class_probs {
                obj["class_probabilities"] = serde_json::json!(probs);
            }

            obj
        }

        let n_features = result.variable_importance.len();
        let finite = |v: Option<&f64>| v.copied().filter(|v| v.is_finite());
        let root_tests: Vec<serde_json::Value> = (0..n_features)
            .map(|j| {
                let name = result
                    .feature_names
                    .as_ref()
                    .and_then(|names| names.get(j))
                    .cloned()
                    .unwrap_or_else(|| format!("X{j}"));
                serde_json::json!({
                    "feature": name,
                    "statistic": finite(result.root_statistics.get(j)),
                    "p_value": finite(result.root_p_values.get(j)),
                    "p_value_adjusted": finite(result.root_p_values_adjusted.get(j)),
                })
            })
            .collect();
        let output = serde_json::json!({
            "n_nodes": result.n_nodes,
            "n_features": n_features,
            "is_classification": result.is_classification,
            "class_names": result.class_names,
            "n_terminal_nodes": result.n_terminal,
            "depth": result.depth,
            "variable_importance": result.variable_importance,
            "feature_names": result.feature_names,
            "tree_structure": node_to_json(&result.root, &result.feature_names),
            "root_tests": root_tests,
            "config": {
                "mincriterion": config.mincriterion,
                "minsplit": config.minsplit,
                "minbucket": config.minbucket,
                "maxdepth": config.maxdepth,
                "teststat": config.teststat,
                "testtype": config.testtype,
                "classification": result.config.classification,
                "n_permutations": (testtype == CtreeTestType::MonteCarlo).then_some(config.nresample)
            }
        });

        Ok(CallToolResult::success(vec![Content::text(format!(
            "{}\n\nJSON Summary:\n{}",
            result,
            serde_json::to_string_pretty(&output).unwrap_or_default()
        ))]))
    }

    // ========================================================================
    // Model-based Boosting (mboost)
    // ========================================================================

    /// Run Model-based Boosting (mboost).
    #[tool(
        description = "Run Model-based Boosting (mboost), a component-wise gradient boosting method that selects one variable per iteration. mboost's componentwise boosting with bols (or tree) base learners. Families: 'gaussian' (Gaussian(), L2 loss), 'binomial' (mboost's default Binomial(): y coded -1/+1, coefficients on the half-log-odds scale), 'binomial_glm' (Binomial(type = 'glm'): coefficients on the log-odds scale, as glm) and 'poisson' (Poisson()). Returns variable importance via selection frequency and automatic variable selection."
    )]
    pub async fn ml_mboost(
        &self,
        Parameters(request): Parameters<MboostRequest>,
    ) -> Result<CallToolResult, McpError> {
        let datasets = self.datasets.read().await;

        let dataset = crate::get_dataset!(datasets, &request.dataset);

        let family = match parse_option(request.family.as_deref(), MboostFamily::Gaussian) {
            Ok(f) => f,
            Err(e) => return error_text(e),
        };
        let base_learner =
            match parse_option(request.base_learner.as_deref(), MboostBaseLearner::Linear) {
                Ok(b) => b,
                Err(e) => return error_text(e),
            };

        // Build config
        let mut config = MboostConfig::default();
        config.mstop = request.mstop.unwrap_or(100);
        config.nu = request.nu.unwrap_or(0.1);
        config.family = family;
        config.base_learner = base_learner;
        config.tree_depth = request.tree_depth.unwrap_or(1);
        config.min_samples_split = request.min_samples_split.unwrap_or(5);
        config.cv_folds = request.cv_folds;
        config.center = request.center.unwrap_or(true);
        // Seeded here, as ml_kmeans is, so the seed reported is the one the fit used.
        let seed = self.seed_for(request.seed).await;
        config.seed = Some(seed);

        // Convert column names to &str
        let x_cols: Vec<&str> = request.x_cols.iter().map(|s| s.as_str()).collect();

        let result = match run_mboost(dataset, &request.y_col, &x_cols, &config) {
            Ok(r) => r,
            Err(e) => {
                return Ok(ml_error("mboost failed: ", e));
            }
        };

        // Build JSON summary
        let output = serde_json::json!({
            "family": result.config.family.to_string(),
            "base_learner": result.config.base_learner.to_string(),
            "iterations": result.iterations,
            "learning_rate": result.config.nu,
            "n_selected": result.n_selected,
            "n_features": result.coefficients.len(),
            "final_loss": result.final_loss,
            "intercept": result.intercept,
            "coefficients": result.coefficients,
            "variable_importance": result.variable_importance,
            "selected_variables": result.selected_variables,
            "selection_frequency": result.selection_frequency,
            "cv_optimal_mstop": result.cv_optimal_mstop,
            // The CV fold seed the fit used.
            "seed": seed,
            "feature_names": result.feature_names,
            "loss_history_summary": {
                "initial": result.loss_history.first(),
                "final": result.loss_history.last(),
                "min": result.loss_history.iter().cloned().fold(f64::INFINITY, f64::min),
            }
        });

        Ok(CallToolResult::success(vec![Content::text(format!(
            "{}\n\nJSON Summary:\n{}",
            result,
            serde_json::to_string_pretty(&output).unwrap_or_default()
        ))]))
    }
}

// ============================================================================
// Helpers shared by the ML and spatial handlers (seeds, option tables, output columns)
// ============================================================================

/// Off-diagonal SHAP interaction cells listed per explained row in the reply; the rest are
/// counted in `pairs_not_shown`, so the reply stays inside the chat loop's budget at any M.
const SHAP_INTERACTION_PAIRS_SHOWN: usize = 10;

/// The interaction matrices of the explained rows as the reply shows them: per row, the main
/// effects (the diagonal, in feature order) and the largest off-diagonal cells by absolute
/// value (`phi_ij = phi_ji`; row i of the matrix sums to feature i's SHAP value), with the
/// number of pairs not shown.
fn shap_interaction_summary(
    mats: &[ndarray::Array2<f64>],
    features: &[String],
) -> serde_json::Value {
    let name = |j: usize| {
        features
            .get(j)
            .cloned()
            .unwrap_or_else(|| format!("Feature_{j}"))
    };
    let rows: Vec<serde_json::Value> = mats
        .iter()
        .enumerate()
        .map(|(row, m)| {
            let k = m.nrows();
            let mut pairs: Vec<(usize, usize, f64)> = (0..k)
                .flat_map(|i| ((i + 1)..k).map(move |j| (i, j)))
                .map(|(i, j)| (i, j, m[[i, j]]))
                .collect();
            pairs.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()).then((a.0, a.1).cmp(&(b.0, b.1))));
            let not_shown = pairs.len().saturating_sub(SHAP_INTERACTION_PAIRS_SHOWN);
            pairs.truncate(SHAP_INTERACTION_PAIRS_SHOWN);
            let top: Vec<serde_json::Value> = pairs
                .iter()
                .map(|&(i, j, v)| serde_json::json!({"features": [name(i), name(j)], "interaction": v}))
                .collect();
            serde_json::json!({
                "row": row,
                "main_effects": m.diag().to_vec(),
                "top_pairs": top,
                "pairs_not_shown": not_shown,
            })
        })
        .collect();
    serde_json::Value::Array(rows)
}

/// Rows of the Kernel SHAP background: all training rows up to this many, else this many rows
/// evenly spaced in row order (shap.sample's size).
pub(crate) const KERNEL_BACKGROUND_MAX: usize = 100;

/// Rows of the hierarchical-clustering merge table shown in the MCP text (the top of the
/// dendrogram).
pub(crate) const DENDROGRAM_ROWS: usize = 50;

/// Per-row values shown in a JSON block: cluster labels.
const LABELS_SHOWN: usize = 100;

/// Per-row values shown in a JSON block: predictions.
const PREDICTIONS_SHOWN: usize = 20;

/// Checks the names a tool would write into its dataset: none blank, none one of the columns
/// the call reads (`inputs`), none twice.
pub(crate) fn check_output_names(names: &[String], inputs: &[&str]) -> Result<(), String> {
    for (i, n) in names.iter().enumerate() {
        if n.trim().is_empty() {
            return Err("output_column must be a non-empty column name".into());
        }
        if inputs.contains(&n.as_str()) {
            return Err(format!(
                "output_column '{n}' is a column this call reads ({}); choose a new name, or \
                 omit output_column",
                inputs.join(", ")
            ));
        }
        if names[..i].contains(n) {
            return Err(format!("output column '{n}' would be written twice"));
        }
    }
    Ok(())
}

/// The "Wrote column" / "Replaced column" lines of a call that wrote `names`.
fn wrote_lines(
    names: &[String],
    replaced: &[String],
    dtype: &str,
    rows: usize,
    dataset: &str,
) -> String {
    names
        .iter()
        .map(|c| {
            let verb = if replaced.contains(c) {
                "Replaced"
            } else {
                "Wrote"
            };
            format!("\n{verb} column '{c}' ({dtype}, {rows} rows) in dataset '{dataset}'.")
        })
        .collect()
}

/// The refusal of a call naming a dataset that does not exist (as `get_dataset!`).
fn dataset_not_found(name: &str) -> Result<CallToolResult, McpError> {
    error_text(format!(
        "Dataset '{name}' not found. Use 'list_datasets' to see available datasets."
    ))
}

/// Adds the keys of the JSON object `extra` to the JSON object `into`.
fn merge_json(into: &mut serde_json::Value, extra: serde_json::Value) {
    if let (Some(a), serde_json::Value::Object(b)) = (into.as_object_mut(), extra) {
        a.extend(b);
    }
}

/// The first `n` values of `v` as JSON (never panics on a short vector).
fn first<T: serde::Serialize + Clone>(v: &[T], n: usize) -> serde_json::Value {
    serde_json::json!(v.iter().take(n).cloned().collect::<Vec<T>>())
}

/// Cluster sizes keyed "1".."k" (R's numbering) from 0-based `labels` of `k` clusters.
fn cluster_sizes_json(labels: &[usize], k: usize) -> serde_json::Value {
    let mut sizes = vec![0usize; k];
    for &l in labels {
        if let Some(s) = sizes.get_mut(l) {
            *s += 1;
        }
    }
    let map: serde_json::Map<String, serde_json::Value> = sizes
        .iter()
        .enumerate()
        .map(|(c, &n)| ((c + 1).to_string(), n.into()))
        .collect();
    serde_json::Value::Object(map)
}

impl AnalyticsServer {
    /// A snapshot (O(1) clone) of dataset `name`; the read lock is released before returning.
    async fn dataset_snapshot(&self, name: &str) -> Option<Dataset> {
        self.datasets.read().await.get(name).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::common::MCP_DEFAULT_SEED;
    use crate::tools::limits::{Limits, with_limits};
    use p2a_core::DataLoader;
    use p2a_core::data::Dataset;
    use p2a_core::polars::prelude::*;
    use p2a_core::resource::{Budget, CancelToken, with_budget};
    use rmcp::model::RawContent;
    use serde::de::DeserializeOwned;
    use serde_json::{Value, json};

    fn text_of(r: &CallToolResult) -> String {
        r.content
            .iter()
            .filter_map(|c| match &c.raw {
                RawContent::Text(t) => Some(t.text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A causal-forest refusal that offers max_depth says it caps only the causal trees.
    #[test]
    fn test_forest_change_scopes_max_depth() {
        let c = run_causal_forest_config(Some(2_000), Some(1), Some(true), Some(100), None);
        let change = forest_change(&c, 400_000, 8);
        let with_depth: Vec<&str> = change
            .tiers
            .iter()
            .map(|t| t.advice.as_str())
            .filter(|a| a.contains("max_depth"))
            .collect();
        assert!(!with_depth.is_empty(), "{:?}", change.tiers);
        for a in with_depth {
            assert!(a.contains(MAX_DEPTH_SCOPE), "{a}");
        }
        // max_depth already at its least: not offered, so no note about it.
        let c = run_causal_forest_config(Some(2_000), Some(1), Some(true), Some(0), None);
        for t in forest_change(&c, 400_000, 8).tiers {
            assert!(!t.advice.contains(MAX_DEPTH_SCOPE), "{}", t.advice);
        }
    }

    #[test]
    fn test_parse_choice_matches_parse_option_conventions() {
        #[derive(Debug, Clone, Copy, PartialEq)]
        enum M {
            Knn,
            Distance,
        }
        static T: Choices<M> = Choices {
            option: "method",
            values: &[
                (&["knn", "k_nearest"], M::Knn),
                (&["distance", "band"], M::Distance),
            ],
        };
        T.validate().unwrap();
        assert_eq!(parse_choice(&T, None, M::Knn), Ok(M::Knn));
        // a blank string is a value, refused as common::parse_option refuses it
        assert!(
            parse_choice(&T, Some("  "), M::Distance)
                .unwrap_err()
                .starts_with("unknown method")
        );
        assert_eq!(parse_choice(&T, Some("K-Nearest"), M::Distance), Ok(M::Knn));
        assert_eq!(parse_choice(&T, Some("BAND"), M::Knn), Ok(M::Distance));
        assert_eq!(
            parse_choice(&T, Some("radius"), M::Knn),
            Err("unknown method 'radius'; expected one of: knn, distance".to_string())
        );
    }

    #[test]
    fn test_check_output_names() {
        assert_eq!(check_output_names(&[], &["a"]), Ok(()));
        assert_eq!(check_output_names(&["cl".into()], &["a", "b"]), Ok(()));
        assert_eq!(
            check_output_names(&["".into()], &["a"]).unwrap_err(),
            "output_column must be a non-empty column name"
        );
        assert_eq!(
            check_output_names(&["b".into()], &["a", "b"]).unwrap_err(),
            "output_column 'b' is a column this call reads (a, b); choose a new name, or omit \
             output_column"
        );
        assert!(
            check_output_names(&["PC1".into(), "PC1".into()], &["a"])
                .unwrap_err()
                .contains("twice")
        );
    }

    #[tokio::test]
    async fn test_seed_helpers_and_output_writes() {
        let s = AnalyticsServer::new();
        assert_eq!(s.seed_or_global(None).await, None);
        assert_eq!(s.seed_for(None).await, MCP_DEFAULT_SEED);
        *s.global_seed.write().await = Some(7);
        assert_eq!(
            (
                s.seed_or_global(None).await,
                s.seed_or_global(Some(3)).await,
                s.seed_for(None).await
            ),
            (Some(7), Some(3), 7)
        );
        assert!(s.global_seed.try_write().is_ok(), "no read guard is kept");
        let snap =
            Dataset::new(df!("a" => [Some(1.1), None, Some(2.9)], "old" => [0i64, 0, 0]).unwrap());
        s.datasets.write().await.insert("d".into(), snap.clone());
        let replaced = s
            .write_output_columns(
                "d",
                &snap,
                &["a"],
                vec![
                    Series::new("cl".into(), vec![1i64, 2, 1]),
                    Series::new("old".into(), vec![5i64, 6, 7]),
                ],
            )
            .await
            .unwrap();
        assert_eq!(replaced, vec!["old".to_string()]);
        let d = s.datasets.read().await["d"].clone();
        let ints = |c: &str| -> Vec<Option<i64>> {
            d.df()
                .column(c)
                .unwrap()
                .i64()
                .unwrap()
                .into_iter()
                .collect()
        };
        assert_eq!(ints("cl"), vec![Some(1), Some(2), Some(1)]);
        assert_eq!(ints("old"), vec![Some(5), Some(6), Some(7)]);
        // a different height
        let taller = Dataset::new(df!("a" => [1.1, 2.0, 2.9, 4.2]).unwrap());
        assert!(
            s.write_output_columns(
                "d",
                &taller,
                &["a"],
                vec![Series::new("x".into(), vec![1i64; 4])]
            )
            .await
            .unwrap_err()
            .contains("changed while the tool ran")
        );
        // the same height, the input column reordered by a concurrent call
        s.datasets.write().await.insert(
            "d".into(),
            Dataset::new(df!("a" => [Some(2.9), None, Some(1.1)], "old" => [0i64, 0, 0]).unwrap()),
        );
        let err = s
            .write_output_columns(
                "d",
                &snap,
                &["a"],
                vec![Series::new("x".into(), vec![1i64; 3])],
            )
            .await
            .unwrap_err();
        assert!(err.contains("column 'a' is no longer"), "{err}");
        assert!(s.datasets.read().await["d"].df().column("x").is_err());
        // the input column dropped
        s.datasets.write().await.insert(
            "d".into(),
            Dataset::new(df!("b" => [1.1, 2.0, 2.9]).unwrap()),
        );
        assert!(
            s.write_output_columns("d", &snap, &["a"], vec![])
                .await
                .unwrap_err()
                .contains("column 'a' is no longer")
        );
        // NaN in an input compares equal to itself
        let nan = Dataset::new(df!("a" => [1.1, f64::NAN, 2.9]).unwrap());
        s.datasets.write().await.insert("d".into(), nan.clone());
        assert!(
            s.write_output_columns(
                "d",
                &nan,
                &["a"],
                vec![Series::new("x".into(), vec![1i64; 3])]
            )
            .await
            .is_ok()
        );
        assert!(
            s.write_output_columns("gone", &snap, &[], vec![])
                .await
                .unwrap_err()
                .contains("not found")
        );
    }

    /// A server holding dataset "d" of `n` rows: a noisy outcome `y`, an alternating
    /// treatment `w` and four covariates.
    async fn server_with_causal_data(n: usize) -> AnalyticsServer {
        let c = |k: usize| -> Vec<f64> {
            (0..n)
                .map(|i| ((i * (31 + 7 * k) + 3 * k) % 97) as f64 / 97.0)
                .collect()
        };
        let (c0, c1) = (c(0), c(1));
        let w: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| c0[i] + w[i] * (1.0 + c1[i]) + ((i * 13) % 11) as f64 / 20.0)
            .collect();
        let df = df!(
            "y" => y, "w" => w, "c0" => c0, "c1" => c1, "c2" => c(2), "c3" => c(3)
        )
        .unwrap();
        let server = AnalyticsServer::new();
        server
            .datasets
            .write()
            .await
            .insert("d".to_string(), Dataset::new(df));
        server
    }

    fn covariates() -> Vec<String> {
        ["c0", "c1", "c2", "c3"].map(String::from).to_vec()
    }

    fn forest(
        n_trees: usize,
        max_depth: usize,
        honesty: bool,
        min_node: usize,
    ) -> CausalForestRequest {
        CausalForestRequest {
            dataset: "d".into(),
            outcome: "y".into(),
            treatment: "w".into(),
            covariates: covariates(),
            n_trees: Some(n_trees),
            min_node_size: Some(min_node),
            max_depth: Some(max_depth),
            honesty: Some(honesty),
            seed: Some(1),
        }
    }

    fn bart(n_trees: usize, max_depth: usize, n_bootstrap: usize) -> BartCausalRequest {
        BartCausalRequest {
            dataset: "d".into(),
            outcome: "y".into(),
            treatment: "w".into(),
            covariates: covariates(),
            n_trees: Some(n_trees),
            max_depth: Some(max_depth),
            n_bootstrap: Some(n_bootstrap),
            include_propensity: None,
            seed: Some(1),
        }
    }

    /// Runs both tools under `limits`; with `cancelled`, inside a cancelled budget, so that a
    /// fit that is not refused stops at its first checkpoint instead of running.
    fn calls(
        rt: &tokio::runtime::Runtime,
        server: &AnalyticsServer,
        limits: &Limits,
        cancelled: bool,
        (f, b): (CausalForestRequest, BartCausalRequest),
    ) -> [(&'static str, CallToolResult); 2] {
        let run = || {
            [
                (
                    "ml_causal_forest",
                    rt.block_on(server.ml_causal_forest(Parameters(f))).unwrap(),
                ),
                (
                    "ml_bart_causal",
                    rt.block_on(server.ml_bart_causal(Parameters(b))).unwrap(),
                ),
            ]
        };
        with_limits(limits.clone(), || {
            if cancelled {
                let token = CancelToken::new();
                token.cancel();
                with_budget(Budget::new(None, token), run)
            } else {
                run()
            }
        })
    }

    /// Both tree-ensemble tools keep every tree they grow, so they check their memory bound
    /// against `ensemble_bytes` before they fit, and refuse a fit over it with the settings
    /// and the rows that fit; the off profile does not refuse it.
    ///
    /// The off-profile calls go over the hosted budget through their trees alone: a BART fit
    /// allocates its `n_bootstrap x n` draw matrix before its first checkpoint, so the large
    /// draw count is sent only where the budget refuses it before anything is allocated.
    #[test]
    fn ensemble_tools_refuse_a_fit_over_the_memory_budget_before_fitting() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let server = rt.block_on(server_with_causal_data(5_000));
        let large_draws = (forest(5_000, 100, false, 1), bart(5_000, 100, 6_000));
        let large_trees = || (forest(5_000, 100, false, 1), bart(5_000, 100, 20));
        let settings = [
            "n_trees = 5000, max_depth = 100, min_node_size = 1 and honesty = false",
            "n_trees = 5000, max_depth = 100, n_bootstrap = 6000 and include_propensity = false",
        ];
        let calls_hosted = calls(&rt, &server, &Limits::hosted(), true, large_draws);
        for ((tool, r), settings) in calls_hosted.iter().zip(settings) {
            let t = text_of(r);
            assert_eq!(r.is_error, Some(true), "{t}");
            assert!(
                t.starts_with(&format!(
                    "`{tool}` with {settings} on 5000 rows could hold up to "
                )) && t.contains("(ensemble_bytes: ")
                    && t.contains("limit of 256.00 MiB")
                    && t.contains("Use a sample of at most "),
                "{t}"
            );
        }
        let [_, (_, b)] = calls(&rt, &server, &Limits::hosted(), true, large_trees());
        assert_eq!(b.is_error, Some(true), "{}", text_of(&b));
        assert!(
            text_of(&b).starts_with(
                "`ml_bart_causal` with n_trees = 5000, max_depth = 100, n_bootstrap = 20 and \
                 include_propensity = false on 5000 rows could hold up to "
            ) && text_of(&b).contains("(ensemble_bytes: "),
            "{}",
            text_of(&b)
        );
        for (_, r) in calls(&rt, &server, &Limits::off(), true, large_trees()) {
            assert_eq!(r.is_error, Some(true));
            assert!(
                text_of(&r).contains("failed") && !text_of(&r).contains("ensemble_bytes"),
                "{}",
                text_of(&r)
            );
        }
    }

    /// A server holding dataset "d" of `n` rows and one noisy column `y`, for calls that the
    /// ensemble budget refuses before they read a column: a call it did not refuse would fail
    /// on its missing columns instead of fitting.
    async fn server_with_rows(n: usize) -> AnalyticsServer {
        let y: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 101.0).collect();
        let server = AnalyticsServer::new();
        server
            .datasets
            .write()
            .await
            .insert("d".to_string(), Dataset::new(df!("y" => y).unwrap()));
        server
    }

    /// A refusal offers other settings only when the least memory they reach fits the
    /// dataset's rows, lists only the changes the request can still make, and names turning
    /// honesty or the propensity score off as required only when the least memory with it
    /// does not fit and the least memory without it does;
    /// `ensemble_changes_reach_the_least_memory_the_fits_accept` checks the tiers over a grid
    /// of inputs. On 1.5 million rows with four covariates no BART setting fits, and no causal
    /// forest setting either: the out-of-bag nuisance forests and the per-row vectors of the
    /// orthogonalised fit take more than the limit at any trees, with or without honesty.
    #[test]
    fn ensemble_refusals_offer_other_settings_only_when_they_fit() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let server = rt.block_on(server_with_rows(1_500_000));
        let hosted = Limits::hosted();
        let limit = hosted.ensemble_bytes.unwrap();
        let refusal_on = |r: &CallToolResult, rows: usize| {
            let t = text_of(r);
            assert_eq!(r.is_error, Some(true), "{t}");
            assert!(
                t.contains("(ensemble_bytes: ") && t.contains(&format!("on {rows} rows")),
                "{t}"
            );
            t
        };
        let refusal = |r: &CallToolResult| refusal_on(r, 1_500_000);

        // BART at the least memory it accepts, and the forest at its defaults without honesty.
        let least_bart = bart(FEWEST_TREES, SHALLOWEST_TREES, FEWEST_BART_REPLICATIONS);
        let [(_, f), (_, b)] = calls(
            &rt,
            &server,
            &hosted,
            true,
            (forest(2_000, 10, false, 5), least_bart),
        );
        let (f, b) = (refusal(&f), refusal(&b));
        assert!(
            f.contains(
                "No values of n_trees, max_depth or min_node_size bring it within this limit on \
                 1500000 rows. Use a sample of at most "
            ) && !f.contains("lower"),
            "{f}"
        );
        assert!(
            b.contains(
                "No values of n_trees, max_depth or n_bootstrap bring it within this limit on \
                 1500000 rows. Use a sample of at most "
            ) && b.ends_with("rows at these settings, for example with munge_sample.")
                && !b.contains("lower"),
            "{b}"
        );

        // The forest's smallest honest trees do not fit, and turning honesty off does not help
        // (it raises the bound). BART with the propensity score names it among the settings
        // that cannot help.
        let with_propensity = |n_trees, max_depth, n_bootstrap| BartCausalRequest {
            include_propensity: Some(true),
            ..bart(n_trees, max_depth, n_bootstrap)
        };
        let [(_, f), (_, b)] = calls(
            &rt,
            &server,
            &hosted,
            true,
            (
                forest(
                    fewest_forest_trees(1_500_000),
                    SHALLOWEST_TREES,
                    true,
                    1_500_000,
                ),
                with_propensity(200, 4, 100),
            ),
        );
        let (f, b) = (refusal(&f), refusal(&b));
        assert!(
            f.contains(
                "No values of n_trees, max_depth, min_node_size or honesty bring it within this \
                 limit on 1500000 rows. Use a sample of at most "
            ) && !f.contains("lower")
                && !f.contains("set honesty = false"),
            "{f}"
        );
        assert!(
            b.contains(
                "No values of n_trees, max_depth, n_bootstrap or include_propensity bring it \
                 within this limit on 1500000 rows."
            ) && !b.contains("lower"),
            "{b}"
        );

        // Eight covariates: no forest setting fits 1.5 million rows.
        let mut wide = forest(
            fewest_forest_trees(1_500_000),
            SHALLOWEST_TREES,
            true,
            1_500_000,
        );
        wide.covariates = (0..8).map(|k| format!("c{k}")).collect();
        let [(_, f), _] = calls(&rt, &server, &hosted, true, (wide, bart(1, 0, 2)));
        let f = refusal(&f);
        assert!(
            f.contains(
                "No values of n_trees, max_depth, min_node_size or honesty bring it within this \
                 limit on 1500000 rows. Use a sample of at most "
            ) && !f.contains("lower"),
            "{f}"
        );
        drop(server);

        // The forest's defaults with honesty on 400,000 rows: without honesty both of a tree's
        // parts are the whole subsample, so turning it off would raise the bound, and the
        // refusal offers only the other changes, whose least memory fits. BART's defaults with
        // the propensity score fit at its least settings with the score, and dropping the
        // score is one more way to lower the bound.
        let rows = 400_000;
        let honest = run_causal_forest_config(Some(2_000), Some(5), Some(true), Some(10), None);
        let without_honesty = CausalForestConfig {
            honesty: false,
            ..honest.clone()
        };
        assert!(
            without_honesty.memory_bound(rows, 4) > honest.memory_bound(rows, 4),
            "{} <= {}",
            without_honesty.memory_bound(rows, 4),
            honest.memory_bound(rows, 4)
        );
        let server = rt.block_on(server_with_rows(rows));
        let [(_, f), (_, b)] = calls(
            &rt,
            &server,
            &hosted,
            true,
            (forest(2_000, 10, true, 5), with_propensity(200, 4, 100)),
        );
        let (f, b) = (refusal_on(&f, rows), refusal_on(&b, rows));
        assert!(
            f.ends_with(&format!(
                "or lower n_trees or max_depth, or raise min_node_size{MAX_DEPTH_SCOPE}."
            )) && !f.contains("honesty = false"),
            "{f}"
        );
        assert!(
            b.ends_with(
                "or lower n_trees, max_depth or n_bootstrap, or set include_propensity = false."
            ),
            "{b}"
        );
        drop(server);

        // BART at its least settings with the propensity score, on rows that only the settings
        // without the score fit: dropping it is the one change left, and it is required.
        let rows = 610_000;
        let least_with = |include_propensity| {
            run_bart_causal_config(
                Some(FEWEST_TREES),
                Some(SHALLOWEST_TREES),
                Some(FEWEST_BART_REPLICATIONS),
                Some(include_propensity),
                None,
            )
            .memory_bound(rows, 4)
        };
        assert!(least_with(true) > limit && least_with(false) <= limit);
        let server = rt.block_on(server_with_rows(rows));
        let [_, (_, b)] = calls(
            &rt,
            &server,
            &hosted,
            true,
            (
                forest(fewest_forest_trees(rows), SHALLOWEST_TREES, false, 1),
                with_propensity(FEWEST_TREES, SHALLOWEST_TREES, FEWEST_BART_REPLICATIONS),
            ),
        );
        let b = refusal_on(&b, rows);
        assert!(
            b.ends_with("for example with munge_sample, or set include_propensity = false.")
                && !b.contains("lower"),
            "{b}"
        );
    }

    /// The parts of a tier's advice: the change it requires, and the changes it offers.
    fn advice_parts(advice: &str) -> (&str, &str) {
        match advice.split_once(" (and, if that is not enough, ") {
            Some((required, rest)) => (required, rest.trim_end_matches(')')),
            None if advice.starts_with("set ") => (advice, ""),
            None => ("", advice),
        }
    }

    /// Checks `change`, the tiers for a request `c` (`case` names it), against `floor(flag)`,
    /// the least memory the fit accepts with its boolean `option` (`flag`, set to `requested`
    /// in `c`) on or off, and against `lowers(base, parameter)`, whether setting that
    /// parameter alone to its least memory lowers `base`'s bound. `without` is `c` with the
    /// option off. `option_beside_others` says whether the first tier may offer turning the
    /// option off beside the other changes (BART's propensity score, which always lowers the
    /// bound) or must never name it (the forest's honesty, which can raise it).
    fn check_tiers<C>(
        case: &str,
        change: &EnsembleChange,
        c: &C,
        without: &C,
        requested: bool,
        option: &str,
        option_beside_others: bool,
        parameters: [&str; 3],
        bound: impl Fn(&C) -> u64,
        floor: impl Fn(bool) -> u64,
        lowers: impl Fn(&C, &str) -> bool,
    ) {
        let drop_option = format!("set {option} = false");
        let mut tiers = change.tiers.iter().peekable();
        match tiers.next_if(|t| !t.advice.starts_with("set ")) {
            Some(t) => {
                assert_eq!(t.cheapest, floor(requested), "{case}");
                for parameter in parameters {
                    assert_eq!(
                        t.advice.contains(parameter),
                        lowers(c, parameter),
                        "{case}: {}",
                        t.advice
                    );
                }
                if option_beside_others {
                    assert!(
                        !t.advice.contains(&drop_option) || bound(without) < bound(c),
                        "{case}: {}",
                        t.advice
                    );
                } else {
                    assert!(!t.advice.contains(option), "{case}: {}", t.advice);
                }
            }
            None => assert_eq!(bound(c), floor(requested), "{case}"),
        }
        if requested {
            let t = tiers.next().unwrap();
            let (required, offered) = advice_parts(&t.advice);
            assert_eq!(required, drop_option.as_str(), "{case}");
            assert_eq!(t.cheapest, floor(false), "{case}");
            for parameter in parameters {
                assert_eq!(
                    offered.contains(parameter),
                    lowers(without, parameter),
                    "{case}: {}",
                    t.advice
                );
            }
        }
        assert!(tiers.next().is_none(), "{case}");
    }

    /// The tiers of changes each refusal offers reach the least memory the fit accepts, with
    /// honesty (or the propensity score) as requested and without it, and each lists a change
    /// exactly when that change alone lowers the bound from the settings the tier starts from.
    /// "No values of these parameters fit" is therefore true whenever no tier fits.
    #[test]
    fn ensemble_changes_reach_the_least_memory_the_fits_accept() {
        for rows in [300, 400_000, 1_500_000] {
            for p in [1, 4, 8] {
                for (n_trees, max_depth) in [1, 2, 2_000]
                    .into_iter()
                    .flat_map(|t| [0, 1, 10, 100].map(|d| (t, d)))
                {
                    for min_node in [1, 5, rows / 2, rows, 2 * rows] {
                        for honesty in [true, false] {
                            let c = run_causal_forest_config(
                                Some(n_trees),
                                Some(min_node),
                                Some(honesty),
                                Some(max_depth),
                                None,
                            );
                            let bound = |c: &CausalForestConfig| c.memory_bound(rows, p);
                            let least =
                                |c: &mut CausalForestConfig, parameter: &str| match parameter {
                                    "n_trees" => {
                                        c.n_trees = c.n_trees.min(fewest_forest_trees(rows))
                                    }
                                    "max_depth" => c.max_depth = SHALLOWEST_TREES,
                                    _ => c.min_node_size = rows.max(min_node),
                                };
                            let without = CausalForestConfig {
                                honesty: false,
                                ..c.clone()
                            };
                            check_tiers(
                                &format!("{rows} {p} {n_trees} {max_depth} {min_node} {honesty}"),
                                &forest_change(&c, rows, p),
                                &c,
                                &without,
                                honesty,
                                "honesty",
                                false,
                                ["n_trees", "max_depth", "min_node_size"],
                                bound,
                                |honesty| {
                                    let mut floor = CausalForestConfig {
                                        honesty,
                                        ..c.clone()
                                    };
                                    for parameter in ["n_trees", "max_depth", "min_node_size"] {
                                        least(&mut floor, parameter);
                                    }
                                    bound(&floor)
                                },
                                |base, parameter| {
                                    let mut alone = base.clone();
                                    least(&mut alone, parameter);
                                    bound(&alone) < bound(base)
                                },
                            );
                        }
                    }
                }
                for (n_trees, max_depth) in [1, 2, 200]
                    .into_iter()
                    .flat_map(|t| [0, 1, 4, 100].map(|d| (t, d)))
                {
                    for n_bootstrap in [2, 3, 100] {
                        for propensity in [true, false] {
                            let c = run_bart_causal_config(
                                Some(n_trees),
                                Some(max_depth),
                                Some(n_bootstrap),
                                Some(propensity),
                                None,
                            );
                            let bound = |c: &BartCausalConfig| c.memory_bound(rows, p);
                            let least = |c: &mut BartCausalConfig, parameter: &str| match parameter
                            {
                                "n_trees" => c.n_trees = FEWEST_TREES,
                                "max_depth" => c.max_depth = SHALLOWEST_TREES,
                                _ => c.n_bootstrap = FEWEST_BART_REPLICATIONS,
                            };
                            let without = BartCausalConfig {
                                include_propensity: false,
                                ..c.clone()
                            };
                            let change = bart_change(&c, rows, p);
                            // Dropping the score always lowers the bound, so the first tier
                            // offers it whenever the request asks for the score.
                            if let Some(t) = change.tiers.first().filter(|_| propensity) {
                                assert!(
                                    t.advice.starts_with("set ")
                                        || t.advice
                                            .ends_with(", or set include_propensity = false"),
                                    "{}",
                                    t.advice
                                );
                            }
                            check_tiers(
                                &format!(
                                    "{rows} {p} {n_trees} {max_depth} {n_bootstrap} {propensity}"
                                ),
                                &change,
                                &c,
                                &without,
                                propensity,
                                "include_propensity",
                                true,
                                ["n_trees", "max_depth", "n_bootstrap"],
                                bound,
                                |include_propensity| {
                                    let mut floor = BartCausalConfig {
                                        include_propensity,
                                        ..c.clone()
                                    };
                                    for parameter in ["n_trees", "max_depth", "n_bootstrap"] {
                                        least(&mut floor, parameter);
                                    }
                                    bound(&floor)
                                },
                                |base, parameter| {
                                    let mut alone = base.clone();
                                    least(&mut alone, parameter);
                                    bound(&alone) < bound(base)
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    /// The least-memory settings the refusals compute from fit: BART's are the smallest it
    /// accepts (one tree or one replication fewer is an error), and the causal forest's trees
    /// are the fewest that leave every unit an out-of-bag tree group with high probability
    /// ([`fewest_forest_trees`]); below one group of trees the forest is an error.
    #[test]
    fn ensemble_least_memory_settings_fit() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let server = rt.block_on(server_with_causal_data(300));
        let least = (
            forest(fewest_forest_trees(300), SHALLOWEST_TREES, true, 300),
            bart(FEWEST_TREES, SHALLOWEST_TREES, FEWEST_BART_REPLICATIONS),
        );
        assert_eq!(fewest_forest_trees(300), 28);
        assert_eq!(fewest_forest_trees(1_500_000), 52);
        for (tool, r) in calls(&rt, &server, &Limits::hosted(), false, least) {
            assert!(r.is_error != Some(true), "{tool}: {}", text_of(&r));
        }
        let fewer = (
            forest(1, SHALLOWEST_TREES, true, 300),
            bart(FEWEST_TREES, SHALLOWEST_TREES, FEWEST_BART_REPLICATIONS - 1),
        );
        let [(_, f), (_, b)] = calls(&rt, &server, &Limits::hosted(), false, fewer);
        assert!(
            f.is_error == Some(true)
                && text_of(&f).contains("n_trees must be at least ci_group_size (2)"),
            "{}",
            text_of(&f)
        );
        assert!(
            b.is_error == Some(true) && text_of(&b).contains("n_bootstrap must be at least 2"),
            "{}",
            text_of(&b)
        );
        let fewer_trees = (
            forest(fewest_forest_trees(300), SHALLOWEST_TREES, true, 300),
            bart(FEWEST_TREES - 1, SHALLOWEST_TREES, FEWEST_BART_REPLICATIONS),
        );
        let [_, (_, b)] = calls(&rt, &server, &Limits::hosted(), false, fewer_trees);
        assert!(
            b.is_error == Some(true) && text_of(&b).contains("n_trees must be at least 1"),
            "{}",
            text_of(&b)
        );
    }

    /// Within the budget, the hosted profile fits as before.
    #[test]
    fn ensemble_tools_fit_within_the_memory_budget() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let server = rt.block_on(server_with_causal_data(300));
        let small = (forest(50, 10, true, 5), bart(20, 4, 4));
        let [(_, f), (_, b)] = calls(&rt, &server, &Limits::hosted(), false, small);
        assert_ne!(f.is_error, Some(true), "{}", text_of(&f));
        assert!(
            text_of(&f).contains("Causal Forest Results"),
            "{}",
            text_of(&f)
        );
        assert_ne!(b.is_error, Some(true), "{}", text_of(&b));
        assert!(
            text_of(&b).contains("\"n_bootstrap\": 4"),
            "{}",
            text_of(&b)
        );
    }

    // ========================================================================
    // T2-WP17: missing values and column types through the ML tools
    // ========================================================================

    /// The 30-row ML fixture, built with the same IEEE operations as the R cross-check (so
    /// R sees the same values bit for bit): y_na and cls_na are missing at row 4, x1_na at
    /// row 7.
    /// Rows listed in `skip` are left out (complete-row comparisons). An empty field is
    /// missing (T2-WP01 loader).
    fn fixture_csv(skip: &[usize]) -> String {
        let mut out =
            String::from("id,x1,x2,xi,xi_f,y,yi,yi_f,cls,cls_f,cls_b,lab,y_na,x1_na,cls_na\n");
        for i in (0..30usize).filter(|i| !skip.contains(i)) {
            let x1 = ((i * 7) % 11) as f64 + 0.5 * ((i * 3) % 5) as f64;
            let x2 = ((i * 5) % 13) as f64 / 2.0;
            let xi = (i * 5) % 13;
            let noise = ((i * 7919) % 101) as f64 / 100.0 - 0.5;
            let y = 2.0 * x1 - x2 + noise;
            let yi = y.floor() as i64;
            let cls = u8::from(x1 - 0.5 * x2 + noise > 3.0);
            let lab = if cls == 1 { "yes" } else { "no" };
            let blank_if = |row: usize, v: String| if i == row { String::new() } else { v };
            out.push_str(&format!(
                "{i},{x1},{x2},{xi},{xi}.0,{y},{yi},{yi}.0,{cls},{cls}.0,{},{lab},{},{},{}\n",
                cls == 1,
                blank_if(4, y.to_string()),
                blank_if(7, x1.to_string()),
                blank_if(4, cls.to_string()),
            ));
        }
        out
    }

    /// "ml" = the fixture; "ml_x1" = without row 7 (x1_na missing); "ml_clean" = without
    /// rows 4 and 7.
    async fn server() -> AnalyticsServer {
        let server = AnalyticsServer::new();
        {
            let mut map = server.datasets.write().await;
            for (name, skip) in [
                ("ml", &[][..]),
                ("ml_x1", &[7][..]),
                ("ml_clean", &[4, 7][..]),
            ] {
                let df = DataLoader::from_csv_string(&fixture_csv(skip)).unwrap();
                map.insert(name.to_string(), Dataset::new(df));
            }
        }
        server
    }

    fn req<T: DeserializeOwned>(v: Value) -> Parameters<T> {
        Parameters(serde_json::from_value(v).unwrap())
    }

    fn json_summary(r: &CallToolResult) -> Value {
        let text = text_of(r);
        let json = text.split("JSON Summary:\n").nth(1).expect("JSON Summary");
        serde_json::from_str(json).unwrap()
    }

    const X1_MISSING: &str = "Column 'x1_na' contains 1 missing value(s) (null or NaN)";

    #[tokio::test]
    async fn test_na_mcp_ml_matrix_tools_name_the_column() {
        // TOOL-3, ML-24, ML-41. Before (legacy helper, nulls -> NaN): ml_kmeans "failed to
        // converge"; ml_hierarchical and ml_cutree succeed with a corrupt tree; ml_pca
        // succeeds with NaN%; ml_dbscan, ml_tsne, ml_cmdscale, ml_random_forest and
        // ml_shap_values fail with Tier 0's "non-finite" message, which names no column.
        let s = server().await;
        let cols = json!(["x1_na", "x2"]);
        let results = vec![
            (
                "ml_kmeans",
                s.ml_kmeans(req(
                    json!({"dataset": "ml", "columns": cols, "k": 2, "seed": 1}),
                ))
                .await
                .unwrap(),
            ),
            (
                "ml_dbscan",
                s.ml_dbscan(req(
                    json!({"dataset": "ml", "columns": cols, "eps": 1.0, "min_samples": 3}),
                ))
                .await
                .unwrap(),
            ),
            (
                "ml_hierarchical",
                s.ml_hierarchical(req(
                    json!({"dataset": "ml", "columns": cols, "n_clusters": 2}),
                ))
                .await
                .unwrap(),
            ),
            (
                "ml_cutree",
                s.ml_cutree(req(json!({"dataset": "ml", "columns": cols, "k": 2})))
                    .await
                    .unwrap(),
            ),
            (
                "ml_pca",
                s.ml_pca(req(json!({"dataset": "ml", "columns": cols})))
                    .await
                    .unwrap(),
            ),
            (
                "ml_tsne",
                s.ml_tsne(req(json!({
                    "dataset": "ml", "columns": cols, "perplexity": 5.0,
                    "max_iterations": 50, "seed": 1
                })))
                .await
                .unwrap(),
            ),
            (
                "ml_cmdscale",
                s.ml_cmdscale(req(json!({"dataset": "ml", "columns": cols})))
                    .await
                    .unwrap(),
            ),
            (
                "ml_random_forest",
                s.ml_random_forest(req(json!({
                    "dataset": "ml", "features": cols, "target": "y", "n_trees": 10, "seed": 1
                })))
                .await
                .unwrap(),
            ),
            (
                "ml_shap_values",
                s.ml_shap_values(req(json!({
                    "dataset": "ml", "features": cols, "target": "y", "n_trees": 5,
                    "max_obs": 5, "seed": 1
                })))
                .await
                .unwrap(),
            ),
        ];
        for (tool, r) in &results {
            let t = text_of(r);
            assert_eq!(r.is_error, Some(true), "{tool}: {t}");
            assert!(
                t.contains(X1_MISSING) && t.contains("munge_drop_na"),
                "{tool}: {t}"
            );
        }
        let rf = s
            .ml_random_forest(req(json!({
                "dataset": "ml", "features": ["x1", "x2"], "target": "y_na", "n_trees": 10,
                "seed": 1
            })))
            .await
            .unwrap();
        let shap = s
            .ml_shap_values(req(json!({
                "dataset": "ml", "features": ["x1", "x2"], "target": "y_na", "n_trees": 5,
                "max_obs": 5, "seed": 1
            })))
            .await
            .unwrap();
        for r in [&rf, &shap] {
            assert_eq!(r.is_error, Some(true), "{}", text_of(r));
            assert!(
                text_of(r).contains("Column 'y_na' contains 1 missing value(s)"),
                "{}",
                text_of(r)
            );
        }
        // a text column is named as such (after T2-WP01 the legacy helper said "is not
        // numeric (type str)")
        let k = s
            .ml_kmeans(req(
                json!({"dataset": "ml", "columns": ["x1", "lab"], "k": 2, "seed": 1}),
            ))
            .await
            .unwrap();
        assert!(
            text_of(&k).contains("Column 'lab' contains non-numeric values"),
            "{}",
            text_of(&k)
        );
    }

    #[tokio::test]
    async fn test_mcp_ml_matrix_tools_int64_equals_float64() {
        // Guard: the legacy helper already cast Int64, so this passes before; it pins that
        // the migration keeps it.
        let s = server().await;
        let k = |c: &str| json!({"dataset": "ml", "columns": ["x1", c], "k": 2, "seed": 1});
        assert_eq!(
            text_of(&s.ml_kmeans(req(k("xi"))).await.unwrap()),
            text_of(&s.ml_kmeans(req(k("xi_f"))).await.unwrap())
        );
        let p = |c: &str| json!({"dataset": "ml", "columns": ["x1", c]});
        assert_eq!(
            text_of(&s.ml_pca(req(p("xi"))).await.unwrap()),
            text_of(&s.ml_pca(req(p("xi_f"))).await.unwrap())
        );
        let h = |c: &str| json!({"dataset": "ml", "columns": ["x1", c], "n_clusters": 3});
        assert_eq!(
            text_of(&s.ml_hierarchical(req(h("xi"))).await.unwrap()),
            text_of(&s.ml_hierarchical(req(h("xi_f"))).await.unwrap())
        );
    }

    #[tokio::test]
    async fn test_na_mcp_svm_omits_incomplete_rows() {
        // ML-33. e1071::svm's formula interface drops incomplete rows (R: 29 rows for (cls,
        // x1_na, x2), 28 for (cls_na, x1_na, x2)). Before: a tool error (the
        // null became NaN and Tier 0's linear_svm refuses it).
        let s = server().await;
        let svm = |ds: &str, target: &str| json!({"dataset": ds, "features": ["x1_na", "x2"], "target": target});
        // The text before the JSON block, and the JSON block.
        let split = |r: &CallToolResult| {
            let t = text_of(r);
            let (head, json) = t.split_once("\n\nJSON Summary:\n").expect("a JSON block");
            (
                head.to_string(),
                serde_json::from_str::<Value>(json).unwrap(),
            )
        };
        let omit = s.ml_svm(req(svm("ml", "cls"))).await.unwrap();
        let clean = s.ml_svm(req(svm("ml_x1", "cls"))).await.unwrap();
        assert_ne!(omit.is_error, Some(true), "{}", text_of(&omit));
        let ((omit_text, omit_json), (clean_text, _)) = (split(&omit), split(&clean));
        assert_eq!(
            omit_text,
            format!(
                "{clean_text}\nMissing values: 1 of 30 rows dropped because of missing values (x1_na: 1)"
            )
        );
        assert_eq!(omit_json["missing"]["n_dropped"], json!(1), "{omit_json}");
        assert_eq!(omit_json["n_observations"], json!(29));
        let omit = s.ml_svm(req(svm("ml", "cls_na"))).await.unwrap();
        let clean = s.ml_svm(req(svm("ml_clean", "cls_na"))).await.unwrap();
        let ((omit_text, omit_json), (clean_text, _)) = (split(&omit), split(&clean));
        assert_eq!(
            omit_text,
            format!(
                "{clean_text}\nMissing values: 2 of 30 rows dropped because of missing values \
                 (cls_na: 1, x1_na: 1)"
            )
        );
        assert_eq!(omit_json["missing"]["n_dropped"], json!(2), "{omit_json}");
    }

    #[tokio::test]
    async fn test_na_mcp_ppr_omits_incomplete_rows() {
        // ML-33. R ppr(y_na ~ x1_na + x2) uses 28 rows (na.omit). Before: a tool error
        // ("non-finite").
        let s = server().await;
        let ppr = |ds: &str| json!({"dataset": ds, "features": ["x1_na", "x2"], "target": "y_na", "nterms": 1});
        let a = s.ml_ppr(req(ppr("ml"))).await.unwrap();
        assert_ne!(a.is_error, Some(true), "{}", text_of(&a));
        let a: Value = serde_json::from_str(&text_of(&a)).unwrap();
        let b = s.ml_ppr(req(ppr("ml_clean"))).await.unwrap();
        let b: Value = serde_json::from_str(&text_of(&b)).unwrap();
        assert_eq!(
            a["missing"],
            json!({"n_total": 30, "n_used": 28, "n_dropped": 2,
                   "by_column": {"y_na": 1, "x1_na": 1}})
        );
        assert_eq!(b.get("missing"), None);
        assert_eq!(a["n_observations"], json!(28));
        for key in [
            "nterms",
            "n_observations",
            "projection_directions",
            "ridge_coefficients",
            "gof_rss",
            "fitted_values_sample",
            "residuals_sample",
            "note",
        ] {
            assert_eq!(a[key], b[key], "{key}");
        }
    }

    #[tokio::test]
    async fn cubist_neighbors_above_nine_are_refused_by_the_core() {
        let s = server().await;
        for n in [10, 150] {
            let r = s
                .ml_cubist(req(json!({"dataset": "ml", "features": ["x1", "x2"],
                                      "target": "yi_f", "neighbors": n, "seed": 1})))
                .await
                .unwrap();
            assert_eq!(r.is_error, Some(true), "{}", text_of(&r));
            assert!(
                text_of(&r).contains(&format!(
                    "neighbors must be 0 to 9 (the limit of R's Cubist), got {n}"
                )),
                "{}",
                text_of(&r)
            );
        }
    }

    #[tokio::test]
    async fn test_na_mcp_tree_tools_integer_and_missing_targets() {
        // WT-2 through MCP. Before: an Int64 target fails with "Column 'yi' is not numeric",
        // and y_na / cls_na are fitted with the null read as 0.0.
        let s = server().await;
        let cub = |t: &str| {
            json!({"dataset": "ml", "features": ["x1", "x2"], "target": t, "min_split": 6,
                   "min_bucket": 3, "seed": 1})
        };
        let ctr = |t: &str| {
            json!({"dataset": "ml", "features": ["x1", "x2"], "target": t, "minsplit": 6,
                   "minbucket": 3, "seed": 1})
        };
        let mbo = |t: &str| {
            json!({"dataset": "ml", "x_cols": ["x1", "x2"], "y_col": t, "mstop": 20,
                   "seed": 1})
        };
        let c50 =
            |t: &str| json!({"dataset": "ml", "features": ["x1", "x2"], "target": t, "seed": 1});
        let pairs = vec![
            (
                s.ml_cubist(req(cub("yi"))).await.unwrap(),
                s.ml_cubist(req(cub("yi_f"))).await.unwrap(),
            ),
            (
                s.ml_ctree(req(ctr("yi"))).await.unwrap(),
                s.ml_ctree(req(ctr("yi_f"))).await.unwrap(),
            ),
            (
                s.ml_mboost(req(mbo("yi"))).await.unwrap(),
                s.ml_mboost(req(mbo("yi_f"))).await.unwrap(),
            ),
            (
                s.ml_c50(req(c50("cls"))).await.unwrap(),
                s.ml_c50(req(c50("cls_f"))).await.unwrap(),
            ),
        ];
        for (int, float) in &pairs {
            assert_ne!(int.is_error, Some(true), "{}", text_of(int));
            assert_eq!(text_of(int), text_of(float));
        }
        let missing = vec![
            s.ml_cubist(req(cub("y_na"))).await.unwrap(),
            s.ml_ctree(req(ctr("y_na"))).await.unwrap(),
            s.ml_mboost(req(mbo("y_na"))).await.unwrap(),
        ];
        for r in &missing {
            assert_eq!(r.is_error, Some(true), "{}", text_of(r));
            assert!(
                text_of(r).contains("Column 'y_na' contains 1 missing value(s)")
                    && text_of(r).contains("munge_drop_na"),
                "{}",
                text_of(r)
            );
        }
        let r = s.ml_c50(req(c50("cls_na"))).await.unwrap();
        assert_eq!(r.is_error, Some(true), "{}", text_of(&r));
        assert!(
            text_of(&r).contains("Column 'cls_na' contains 1 missing value(s)"),
            "{}",
            text_of(&r)
        );
    }

    #[tokio::test]
    async fn test_mcp_ctree_numeric_target_and_classification_flag() {
        // ML-87: a numeric 0/1 target is a regression unless classification = true.
        let s = server().await;
        let ctr = |extra: Value| {
            let mut a = json!({"dataset": "ml", "features": ["x1", "x2"], "target": "cls",
                               "minsplit": 6, "minbucket": 3, "seed": 1});
            for (k, v) in extra.as_object().unwrap() {
                a[k] = v.clone();
            }
            a
        };
        let reg = json_summary(&s.ml_ctree(req(ctr(json!({})))).await.unwrap());
        assert_eq!(reg["is_classification"], json!(false));
        let cls = json_summary(
            &s.ml_ctree(req(ctr(json!({"classification": true}))))
                .await
                .unwrap(),
        );
        assert_eq!(cls["is_classification"], json!(true));
        assert_eq!(cls["config"]["classification"], json!(true));
        let tests = reg["root_tests"].as_array().unwrap();
        assert_eq!(tests.len(), 2);
        assert_eq!(tests[0]["feature"], json!("x1"));
        assert!(tests[0]["p_value"].is_number() && tests[0]["p_value_adjusted"].is_number());
    }

    #[tokio::test]
    async fn test_mcp_ctree_n_permutations_echo_and_error() {
        // n_permutations is echoed only when permutations run, and a zero count is refused by its
        // request name.
        let s = server().await;
        let ctr = |extra: Value| {
            let mut a = json!({"dataset": "ml", "features": ["x1", "x2"], "target": "cls",
                               "minsplit": 6, "minbucket": 3, "seed": 1});
            for (k, v) in extra.as_object().unwrap() {
                a[k] = v.clone();
            }
            a
        };
        let bonf = json_summary(&s.ml_ctree(req(ctr(json!({})))).await.unwrap());
        assert_eq!(bonf["config"]["n_permutations"], Value::Null);
        let mc = json_summary(
            &s.ml_ctree(req(ctr(
                json!({"testtype": "montecarlo", "n_permutations": 99}),
            )))
            .await
            .unwrap(),
        );
        assert_eq!(mc["config"]["n_permutations"], json!(99));
        let r = s
            .ml_ctree(req(ctr(
                json!({"testtype": "montecarlo", "n_permutations": 0}),
            )))
            .await
            .unwrap();
        assert_eq!(r.is_error, Some(true), "{}", text_of(&r));
        assert!(text_of(&r).contains("n_permutations"), "{}", text_of(&r));
    }

    /// A Monte Carlo ctree whose counted work (permutations x rows x (features + 20)) exceeds
    /// `ctree_permutation_work` is refused before the fit, naming the budget and the permutations that fit; the
    /// asymptotic test and the off profile are not checked.
    #[test]
    fn test_mcp_ctree_monte_carlo_work_is_bounded_before_the_fit() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let s = rt.block_on(server());
        let args = |testtype: &str| {
            req::<CtreeRequest>(
                json!({"dataset": "ml", "features": ["x1", "x2"], "target": "cls",
                "minsplit": 6, "minbucket": 3, "seed": 1, "testtype": testtype,
                "n_permutations": 99}),
            )
        };
        let mut tight = Limits::hosted();
        tight.ctree_permutation_work = Some(100);
        let r = with_limits(tight.clone(), || {
            rt.block_on(s.ml_ctree(args("montecarlo")))
        })
        .unwrap();
        assert_eq!(r.is_error, Some(true), "{}", text_of(&r));
        let t = text_of(&r);
        assert!(
            t.contains("ctree_permutation_work") && t.contains("'bonferroni'"),
            "{t}"
        );
        let r = with_limits(tight, || rt.block_on(s.ml_ctree(args("bonferroni")))).unwrap();
        assert_ne!(r.is_error, Some(true), "{}", text_of(&r));
        let r = with_limits(Limits::off(), || {
            rt.block_on(s.ml_ctree(args("montecarlo")))
        })
        .unwrap();
        assert_ne!(r.is_error, Some(true), "{}", text_of(&r));
    }

    /// Points 0, 1, 10, 11 in clusters "a", "a", "b", "b": silhouette widths 1 - 1/10.5 and
    /// 1 - 1/9.5 (mean 0.899749), Calinski-Harabasz (100 / 1) / (1 / 2) = 200, Davies-Bouldin
    /// (0.5 + 0.5) / 10 = 0.1, Dunn 9 / 1 = 9.
    #[tokio::test]
    async fn ml_cluster_validity_reports_the_four_indices_by_hand() {
        let server = AnalyticsServer::new();
        let df = df!("x" => [0.0, 1.0, 10.0, 11.0], "g" => ["a", "a", "b", "b"]).unwrap();
        server
            .datasets
            .write()
            .await
            .insert("d".to_string(), Dataset::new(df));
        let req = |v: Value| Parameters(serde_json::from_value(v).unwrap());
        let r = server
            .ml_cluster_validity(req(
                json!({"dataset": "d", "columns": ["x"], "cluster_column": "g"}),
            ))
            .await
            .unwrap();
        let t = text_of(&r);
        assert_ne!(r.is_error, Some(true), "{t}");
        for want in [
            "Clusters: 2 (n = 4)",
            "Average silhouette width: 0.899749",
            "Calinski-Harabasz: 200",
            "Davies-Bouldin: 0.1",
            "Dunn: 9",
            "a: 0.899749",
        ] {
            assert!(t.contains(want), "missing {want:?} in\n{t}");
        }
        // One cluster has no separation to measure; a missing label is refused.
        let one = df!("x" => [0.0, 1.0, 2.0], "g" => [1i64, 1, 1]).unwrap();
        let gap =
            df!("x" => [0.0, 1.0, 2.0, 3.0], "g" => [Some(1i64), None, Some(2), Some(2)]).unwrap();
        for (name, frame) in [("one", one), ("gap", gap)] {
            server
                .datasets
                .write()
                .await
                .insert(name.to_string(), Dataset::new(frame));
            let r = server
                .ml_cluster_validity(req(
                    json!({"dataset": name, "columns": ["x"], "cluster_column": "g"}),
                ))
                .await
                .unwrap();
            assert_eq!(r.is_error, Some(true), "{name}: {}", text_of(&r));
        }
    }

    #[test]
    fn test_ml_ctree_description_names_the_test_it_runs() {
        let tools = crate::server::AnalyticsServer::new().router_tools();
        let d = tools
            .iter()
            .find(|t| t.name == "ml_ctree")
            .and_then(|t| t.description.clone())
            .unwrap_or_default()
            .to_string();
        assert!(d.contains("partykit") && d.contains("conditional"), "{d}");
        assert!(!d.contains("Equivalent to"), "{d}");
        assert!(
            !d.contains("permutation tests") || d.contains("Monte Carlo"),
            "{d}"
        );
    }

    #[tokio::test]
    async fn test_mcp_c50_rules_name_features_and_classes() {
        // ML-144: conditions named the feature by index ("0 <= 3.2500") and rules had no class name.
        let s = server().await;
        let r = s
            .ml_c50(req(
                json!({"dataset": "ml", "features": ["x1", "x2"], "target": "lab",
                               "rules": true, "min_cases": 1, "seed": 1}),
            ))
            .await
            .unwrap();
        let j = json_summary(&r);
        let rules = j["rules"].as_array().unwrap();
        assert!(!rules.is_empty(), "{j}");
        for rule in rules {
            for c in rule["conditions"].as_array().unwrap() {
                let c = c.as_str().unwrap();
                assert!(c.starts_with("x1 ") || c.starts_with("x2 "), "{c}");
            }
            let name = rule["predicted_class_name"].as_str().unwrap();
            assert!(name == "no" || name == "yes", "{name}");
        }
        let codes = s
            .ml_c50(req(
                json!({"dataset": "ml", "features": ["x1", "x2"], "target": "cls",
                               "rules": true, "min_cases": 1, "seed": 1}),
            ))
            .await
            .unwrap();
        let j = json_summary(&codes);
        for rule in j["rules"].as_array().unwrap() {
            assert!(rule["predicted_class_name"].is_null(), "{rule}");
        }
    }

    #[tokio::test]
    async fn test_mcp_c50_ctree_text_targets() {
        // Before: "Column 'lab' is not numeric" for both tools, although the schemas
        // document categorical targets.
        let s = server().await;
        let c50 =
            |t: &str| json!({"dataset": "ml", "features": ["x1", "x2"], "target": t, "seed": 1});
        let lab = s.ml_c50(req(c50("lab"))).await.unwrap();
        let cls = s.ml_c50(req(c50("cls"))).await.unwrap();
        assert!(
            text_of(&lab).contains("Class labels: 0 = no, 1 = yes"),
            "{}",
            text_of(&lab)
        );
        assert_eq!(json_summary(&lab)["class_names"], json!(["no", "yes"]));
        assert_eq!(json_summary(&cls).get("class_names"), Some(&Value::Null));
        assert_eq!(
            json_summary(&lab)["predictions_sample"],
            json_summary(&cls)["predictions_sample"]
        );
        let ctr = |t: &str| {
            json!({"dataset": "ml", "features": ["x1", "x2"], "target": t, "minsplit": 6,
                   "minbucket": 3, "seed": 1})
        };
        let tree = s.ml_ctree(req(ctr("lab"))).await.unwrap();
        let summary = json_summary(&tree);
        assert_eq!(
            (
                summary["is_classification"].clone(),
                summary["class_names"].clone()
            ),
            (json!(true), json!(["no", "yes"]))
        );
    }
}
