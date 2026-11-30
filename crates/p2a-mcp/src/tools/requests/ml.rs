//! Machine learning tool request types.

use schemars::JsonSchema;
use serde::Deserialize;

/// Request for K-means clustering.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KMeansRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Columns to use as features for clustering
    #[schemars(description = "Names of the numeric columns to use as features for clustering.")]
    pub columns: Vec<String>,

    /// Number of clusters (k)
    #[schemars(description = "Number of clusters to create.")]
    pub k: usize,

    /// Maximum iterations (optional, default: 300)
    #[schemars(description = "Maximum number of iterations. Default is 300.")]
    pub max_iterations: Option<usize>,

    /// Number of initializations (optional, default: 10)
    #[schemars(description = "Number of random initializations to try. Default is 10.")]
    pub n_init: Option<usize>,

    /// Random seed for reproducibility (optional)
    #[schemars(description = "Random seed; when omitted, the value of set_seed, else 42.")]
    pub seed: Option<u64>,

    /// Column to write the per-row result into (optional)
    #[schemars(
        description = "If set, writes each row's cluster (Int64, 1..k as R's kmeans()$cluster / cutree()) into the dataset under this column name. Must not be one of the columns used; an existing column of that name is replaced."
    )]
    #[serde(default)]
    pub output_column: Option<String>,
}

/// Request for DBSCAN clustering.
/// Request for the internal validity indices of a clustering.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClusterValidityRequest {
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    #[schemars(
        description = "Names of the numeric feature columns the clustering used (standardized ones if the clustering used those)."
    )]
    pub columns: Vec<String>,

    #[schemars(
        description = "Column holding each row's cluster label (any type, e.g. the output_column of ml_kmeans or ml_cutree). Every row needs a label; at least 2 clusters and at most n - 1."
    )]
    pub cluster_column: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DBSCANRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Columns to use as features for clustering
    #[schemars(description = "Names of the numeric columns to use as features for clustering.")]
    pub columns: Vec<String>,

    /// Epsilon (neighborhood radius)
    #[schemars(
        description = "Maximum distance between two samples for them to be considered in the same neighborhood."
    )]
    pub eps: f64,

    /// Minimum samples for core point
    #[schemars(
        description = "Minimum number of samples in a neighborhood for a point to be considered a core point."
    )]
    pub min_samples: usize,
}

/// Request for PCA (Principal Component Analysis).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PCARequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Columns to use as features
    #[schemars(description = "Names of the numeric columns to include in PCA.")]
    pub columns: Vec<String>,

    /// Number of principal components to keep (optional)
    #[schemars(
        description = "Number of principal components to keep. If not specified, keeps all components."
    )]
    pub n_components: Option<usize>,

    /// Column to write the per-row result into (optional)
    #[schemars(
        description = "A prefix: writes the principal-component scores (prcomp()$x) as columns <prefix>1 .. <prefix>m (Float64); 'PC' gives PC1, PC2, .... None may be one of the columns used; existing columns of those names are replaced."
    )]
    #[serde(default)]
    pub output_column: Option<String>,
}

/// Request for Hierarchical clustering.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HierarchicalRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Columns to use as features for clustering
    #[schemars(description = "Names of the numeric columns to use as features for clustering.")]
    pub columns: Vec<String>,

    /// Number of clusters to cut the dendrogram into (optional)
    #[schemars(
        description = "Number of clusters to create. If not specified, uses distance_threshold."
    )]
    pub n_clusters: Option<usize>,

    /// Distance threshold for cutting the dendrogram (optional)
    #[schemars(
        description = "Distance threshold for cutting. Used if n_clusters is not specified."
    )]
    pub distance_threshold: Option<f64>,

    /// Linkage method
    #[schemars(
        description = "Agglomeration method as stats::hclust(method =): 'ward.D2' (default; also 'ward'), 'single', 'complete', 'average', 'mcquitty', 'ward.D', 'centroid' or 'median' (centroid and median on squared Euclidean distances, as R documents). Case-insensitive; anything else is an error."
    )]
    pub linkage: Option<String>,

    /// Column to write the per-row result into (optional)
    #[schemars(
        description = "If set, writes each row's cluster (Int64, 1..k as R's kmeans()$cluster / cutree()) into the dataset under this column name. Must not be one of the columns used; an existing column of that name is replaced."
    )]
    #[serde(default)]
    pub output_column: Option<String>,
}

/// Request for t-SNE dimensionality reduction.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TsneRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Columns to use as features
    #[schemars(description = "Names of the numeric columns to include in t-SNE.")]
    pub columns: Vec<String>,

    /// Number of output dimensions (default: 2)
    #[schemars(description = "Number of output dimensions. Default is 2.")]
    pub n_components: Option<usize>,

    /// Perplexity parameter (default: 30.0)
    #[schemars(
        description = "Perplexity parameter, related to number of nearest neighbors. Default is 30."
    )]
    pub perplexity: Option<f64>,

    /// Maximum iterations (default: 1000)
    #[schemars(description = "Maximum number of iterations. Default is 1000.")]
    pub max_iterations: Option<usize>,

    /// Learning rate: Rtsne's eta (default: 200.0)
    #[schemars(
        description = "Learning rate: Rtsne's eta, the step on bhtsne's gradient (sklearn's learning_rate is 4 x eta). Default is 200."
    )]
    pub learning_rate: Option<f64>,

    /// Random seed for reproducibility
    #[schemars(description = "Random seed; when omitted, the value of set_seed, else 42.")]
    pub seed: Option<u64>,
}

/// Request for Classical Multidimensional Scaling (cmdscale).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CmdscaleRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Columns to use for computing distances
    #[schemars(
        description = "Names of the numeric columns to include. Euclidean distances will be computed from these columns."
    )]
    pub columns: Vec<String>,

    /// Number of output dimensions (default: 2)
    #[schemars(description = "Number of dimensions in the output configuration. Default is 2.")]
    pub k: Option<usize>,

    /// Whether input is already a distance matrix
    #[schemars(
        description = "Set to true if the input columns represent a distance matrix. Default is false (data is converted to distances)."
    )]
    pub is_distance_matrix: Option<bool>,
}

/// Request for cutting a hierarchical clustering tree (cutree).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CutreeRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Columns to use for hierarchical clustering
    #[schemars(description = "Names of the numeric columns to cluster.")]
    pub columns: Vec<String>,

    /// Number of clusters to form
    #[schemars(
        description = "Number of clusters to cut the tree into. Takes priority over cut_height."
    )]
    pub k: Option<usize>,

    /// Height at which to cut the tree
    #[schemars(
        description = "Height (distance threshold) at which to cut the dendrogram. Ignored if k is specified."
    )]
    pub cut_height: Option<f64>,

    /// Linkage method for hierarchical clustering
    #[schemars(
        description = "Agglomeration method as stats::hclust(method =): 'ward.D2' (default; also 'ward'), 'single', 'complete', 'average', 'mcquitty', 'ward.D', 'centroid' or 'median' (centroid and median on squared Euclidean distances, as R documents). Case-insensitive; anything else is an error."
    )]
    pub linkage: Option<String>,
}

/// Request for Random Forest regression.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RandomForestRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Feature column names
    #[schemars(description = "Names of the feature columns (X variables).")]
    pub features: Vec<String>,

    /// Target column name
    #[schemars(description = "Name of the target column (Y variable).")]
    pub target: String,

    /// Number of trees (default: 100)
    #[schemars(description = "Number of trees in the forest. Default is 100.")]
    pub n_trees: Option<usize>,

    /// Maximum tree depth (default: 10)
    #[schemars(description = "Maximum depth of each tree. Default is 10.")]
    pub max_depth: Option<usize>,

    /// Minimum samples to split (default: 2)
    #[schemars(description = "Minimum samples required to split a node. Default is 2.")]
    pub min_samples_split: Option<usize>,

    /// Max features per split
    #[schemars(
        description = "Max features to consider per split: 'sqrt', 'log2', 'all', or a whole number of features of at least 1 (more than the number of features means all); anything else is refused. Default 'sqrt'."
    )]
    pub max_features: Option<String>,

    /// Random seed for reproducibility
    #[schemars(description = "Random seed; when omitted, the value of set_seed, else 42.")]
    pub seed: Option<u64>,

    /// Column to write the per-row result into (optional)
    #[schemars(
        description = "If set, writes each row's in-sample prediction (Float64, the mean over all trees) into the dataset under this column name. Must not be one of the columns used; an existing column of that name is replaced."
    )]
    #[serde(default)]
    pub output_column: Option<String>,
}

/// Request for Linear SVM classification.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SvmRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Feature column names
    #[schemars(description = "Names of the feature columns (X variables).")]
    pub features: Vec<String>,

    /// Target column name
    #[schemars(
        description = "Name of the binary target column (Y variable). Must have exactly 2 unique values."
    )]
    pub target: String,

    /// Regularization parameter C (default: 1.0)
    #[schemars(
        description = "Regularization parameter C. Larger values = less regularization. Default is 1.0."
    )]
    pub c: Option<f64>,

    /// Budget of passes (default: 1000)
    #[schemars(
        description = "Budget of passes of n pair updates: LIBSVM runs at most max_iterations x n iterations (n the number of rows used). Default is 1000."
    )]
    pub max_iterations: Option<usize>,

    /// LIBSVM's stopping tolerance (default: 1e-3)
    #[schemars(
        description = "LIBSVM's stopping tolerance on the maximal violating pair (e1071's tolerance). Default is 0.001."
    )]
    pub tolerance: Option<f64>,

    /// Column to write the per-row result into (optional)
    #[schemars(
        description = "If set, writes each row's predicted label (Int64, the target's labels; null for rows dropped for missing values) into the dataset under this column name. Must not be one of the columns used; an existing column of that name is replaced."
    )]
    #[serde(default)]
    pub output_column: Option<String>,
}

/// Request for Projection Pursuit Regression (PPR).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PprRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Feature column names
    #[schemars(description = "Names of the feature columns (X variables).")]
    pub features: Vec<String>,

    /// Target column name
    #[schemars(description = "Name of the target column (Y variable).")]
    pub target: String,

    /// Number of terms (default: 1)
    #[schemars(description = "Number of terms in the PPR model. Default is 1.")]
    pub nterms: Option<usize>,

    /// Maximum terms to consider (default: nterms)
    #[schemars(
        description = "Maximum terms to consider during forward selection. Default is nterms."
    )]
    pub max_terms: Option<usize>,

    /// Smoothing method
    #[schemars(
        description = "Ridge-function smoother as stats::ppr(sm.method =): 'supsmu' (default), 'spline' or 'gcvspline'. span, df, gcvpen and optlevel use R's defaults. The spline smoothers use the exact penalty and the fit at the selected spar, so they agree with R's to about 1e-2 relative, not to digits. Case-insensitive; anything else is an error."
    )]
    pub sm_method: Option<String>,

    /// Bass parameter for supsmu (0-10)
    #[schemars(
        description = "Bass parameter for supsmu smoothing (0-10). Higher = smoother. Default is 0."
    )]
    pub bass: Option<f64>,
}

/// Request for Conditional Inference Trees (ctree).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CtreeRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Feature column names
    #[schemars(description = "Names of the feature columns (X variables).")]
    pub features: Vec<String>,

    /// Target column name
    #[schemars(
        description = "Name of the target column (Y variable). A numeric target fits a regression tree (unless classification = true); a text, categorical or boolean target fits a classification tree."
    )]
    pub target: String,

    /// Whether a numeric target's distinct values are classes
    #[schemars(
        description = "Treat a numeric target's distinct values as classes (R: factor(y)). Default: from the column type; a text, categorical or boolean target is always a classification."
    )]
    pub classification: Option<bool>,

    /// Permutations per Monte Carlo test
    #[schemars(
        description = "Permutations per test for testtype 'montecarlo' (partykit's nresample). Default 9999."
    )]
    pub n_permutations: Option<usize>,

    /// Criterion for splitting (1 - p-value threshold), default: 0.95 meaning p < 0.05
    #[schemars(
        description = "Value of 1 - p-value that must be exceeded to implement a split. Default is 0.95 (p < 0.05)."
    )]
    pub mincriterion: Option<f64>,

    /// Minimum observations in a node to attempt split, default: 20
    #[schemars(
        description = "Minimum number of observations in a node required to attempt a split. Default 20, or 2 x minbucket when only a larger minbucket is given (a split needs minbucket rows on each side; partykit keeps 20 whatever minbucket is, which this fit refuses)."
    )]
    pub minsplit: Option<usize>,

    /// Minimum observations in terminal nodes, default: 7
    #[schemars(description = "Minimum number of observations in a terminal node. Default is 7.")]
    pub minbucket: Option<usize>,

    /// Maximum tree depth (0 = unlimited), default: 0
    #[schemars(description = "Maximum depth of the tree. 0 means unlimited. Default is 0.")]
    pub maxdepth: Option<usize>,

    /// Test statistic type: "quadratic" or "max"
    #[schemars(
        description = "Test statistic: 'quadratic' (default; chi-squared) or 'maximum' (also 'max'; maximum: regression trees only). Case-insensitive; anything else is an error."
    )]
    pub teststat: Option<String>,

    /// P-value adjustment: "bonferroni", "univariate", or "none"
    #[schemars(
        description = "P-values: 'bonferroni' (default; asymptotic p-values adjusted as partykit does, 1 - (1 - p)^m over the m tested inputs), 'univariate' (no multiplicity adjustment; also 'none') or 'montecarlo' (Monte Carlo permutation p-values from n_permutations permutations, unadjusted as in partykit). partykit's 'Teststatistic' is not implemented and is refused. Case-insensitive."
    )]
    pub testtype: Option<String>,

    /// Random seed for reproducibility
    #[schemars(
        description = "Random seed, used by testtype 'montecarlo' (the permutations); the other test types have no random component."
    )]
    pub seed: Option<u64>,
}

/// Request for C5.0 Decision Tree classification.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct C50Request {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Target column name (categorical outcome)
    #[schemars(description = "Name of the target column (categorical Y variable).")]
    pub target: String,

    /// Feature column names
    #[schemars(description = "Names of the feature columns (X variables).")]
    pub features: Vec<String>,

    /// Number of boosting trials (default: 1 = no boosting)
    #[schemars(
        description = "Number of boosting iterations, 1 to 100. Default is 1 (no boosting). Values > 1 boost with AdaBoost.M1 case weights."
    )]
    pub trials: Option<usize>,

    /// Output rules instead of tree (default: false)
    #[schemars(
        description = "If true, extract rule-based model from tree. Default is false (tree output)."
    )]
    pub rules: Option<bool>,

    /// Enable feature winnowing (default: false)
    #[schemars(
        description = "If true, keep the features above the 25th percentile of a first tree's importance (a heuristic, not C5.0's winnowing). Default is false."
    )]
    pub winnow: Option<bool>,

    /// Minimum cases per leaf (default: 2)
    #[schemars(description = "Minimum number of cases required in a leaf node. Default is 2.")]
    pub min_cases: Option<usize>,

    /// Confidence factor for pruning (default: 0.25)
    #[schemars(
        description = "Confidence factor for pessimistic error pruning, in (0, 1), exclusive. Lower = more pruning. Default is 0.25."
    )]
    pub cf: Option<f64>,

    /// Random seed for reproducibility
    #[schemars(description = "Random seed; when omitted, the value of set_seed, else 42.")]
    pub seed: Option<u64>,
}

/// Request for computing SHAP values.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShapValuesRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Feature column names
    #[schemars(description = "Names of the feature columns (X variables).")]
    pub features: Vec<String>,

    /// Target column name
    #[schemars(description = "Name of the target column (Y variable).")]
    pub target: String,

    /// Number of trees for the internal Random Forest model (default: 50)
    #[schemars(description = "Number of trees in the Random Forest. Default is 50.")]
    pub n_trees: Option<usize>,

    /// Maximum tree depth (default: 6)
    #[schemars(description = "Maximum depth of each tree. Default is 6.")]
    pub max_depth: Option<usize>,

    /// Maximum observations to compute SHAP for. Default: all rows for method 'tree', 100 (or all, when fewer) for 'kernel'.
    #[schemars(
        description = "Explain the first max_obs rows. Default: all rows for method 'tree', 100 (or all, when fewer) for 'kernel'."
    )]
    pub max_obs: Option<usize>,

    /// Number of background samples for approximation (default: use all training data)
    #[schemars(
        description = "Coalition budget of Kernel SHAP (method 'kernel'; shap's nsamples, default 2M + 2048). Every coalition is evaluated, and the values are exact, when 2^M - 2 <= n_samples (with the default: M <= 11 features); otherwise shap's sampled design uses exactly n_samples coalitions. TreeSHAP is exact and does not sample: a value given with method 'tree' is reported as a warning."
    )]
    pub n_samples: Option<usize>,

    /// Whether to compute summary statistics (default: true)
    #[schemars(
        description = "Whether to compute global feature importance summary. Default is true."
    )]
    pub compute_summary: Option<bool>,

    /// Random seed for reproducibility
    #[schemars(description = "Random seed; when omitted, the value of set_seed, else 42.")]
    pub seed: Option<u64>,

    /// SHAP algorithm
    #[schemars(
        description = "'tree' (default): exact TreeSHAP (Lundberg, Erion & Lee 2020, Algorithm 2), the tree path-dependent Shapley values of each tree's conditional expectation, as shap's TreeExplainer. 'kernel': Kernel SHAP (Lundberg & Lee 2017, shap's KernelExplainer), the interventional Shapley values of the forest's mean prediction over a background of the training rows (all of them up to 100, else 100 evenly spaced rows); exact when every coalition fits in n_samples, sampled otherwise. Case-insensitive; anything else is an error."
    )]
    #[serde(default)]
    pub method: Option<String>,

    /// The game whose Shapley values are computed
    #[schemars(
        description = "The game: 'tree_path_dependent' (TreeSHAP's; default for 'tree') or 'interventional' (Kernel SHAP's; default for 'kernel'). A perturbation the method does not compute is refused; 'observational' (true conditional expectations) is not implemented and is refused."
    )]
    #[serde(default)]
    pub feature_perturbation: Option<String>,

    /// TreeSHAP interaction values
    #[schemars(
        description = "TreeSHAP interaction values (Lundberg et al. 2020): for the first 3 explained rows the JSON (interaction_values_sample) holds the main effects (the matrix diagonal, in feature order) and the 10 largest off-diagonal cells by absolute value (phi_ij = phi_ji; row i of the M x M matrix sums to feature i's SHAP value), with the number of pairs not shown. Default false; refused with method 'kernel'."
    )]
    #[serde(default)]
    pub compute_interactions: Option<bool>,
}

/// Request for Cubist rule-based regression.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CubistRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Feature column names
    #[schemars(description = "Names of the feature columns (X variables).")]
    pub features: Vec<String>,

    /// Target column name
    #[schemars(description = "Name of the target column (Y variable).")]
    pub target: String,

    /// Number of committees (boosted ensembles, default: 1)
    #[schemars(
        description = "Number of committee models (boosted ensemble). Default is 1 (no boosting). More committees can improve accuracy."
    )]
    pub committees: Option<usize>,

    /// Number of neighbors for instance-based correction (default: 0)
    #[schemars(
        description = "0-9: adjust each prediction by the mean residual of the k nearest training cases (R's Cubist). Default 0 (no adjustment)."
    )]
    pub neighbors: Option<usize>,

    /// Maximum tree depth (default: 10)
    #[schemars(description = "Maximum depth of rule trees. Default is 10.")]
    pub max_depth: Option<usize>,

    /// Minimum samples to attempt a split (default: 10)
    #[schemars(description = "Minimum samples required to attempt a split. Default is 10.")]
    pub min_split: Option<usize>,

    /// Minimum samples in a leaf node (default: 5)
    #[schemars(description = "Minimum samples required in a leaf node. Default is 5.")]
    pub min_bucket: Option<usize>,

    /// Random seed for reproducibility
    #[schemars(
        description = "Accepted for compatibility; Cubist without subsampling is deterministic (R's Cubist uses the seed only with cubistControl(sample > 0), which p2a does not implement)."
    )]
    pub seed: Option<u64>,
}

/// Request for Model-based Boosting (mboost).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MboostRequest {
    /// Name/ID of the dataset
    #[schemars(description = "Name or ID of a previously loaded dataset.")]
    pub dataset: String,

    /// Target column (response variable)
    #[schemars(description = "Name of the target/response column.")]
    pub y_col: String,

    /// Feature columns
    #[schemars(description = "Names of the feature columns to use as predictors.")]
    pub x_cols: Vec<String>,

    /// Number of boosting iterations (default: 100)
    #[schemars(
        description = "Number of boosting iterations (mstop). Default is 100. Larger values may overfit."
    )]
    pub mstop: Option<usize>,

    /// Learning rate, a step size in (0, 1] (default: 0.1)
    #[schemars(
        description = "Learning rate (nu), a step size in (0, 1]; a value outside that range is refused. Default is 0.1. Smaller values require more iterations but often improve generalization."
    )]
    pub nu: Option<f64>,

    /// Loss function family
    #[schemars(
        description = "Loss function family: 'gaussian' (default; mboost Gaussian(), L2 loss), 'binomial' (mboost's default Binomial(): y coded -1/+1, f = half the log-odds), 'binomial_glm' (mboost Binomial(type = 'glm'): f = the log-odds, as glm) or 'poisson' (mboost Poisson()). Case-insensitive; anything else is an error."
    )]
    pub family: Option<String>,

    /// Base learner type
    #[schemars(
        description = "Base learner: 'linear' (default; bols) or 'tree' (regression trees of depth tree_depth). Case-insensitive; anything else is an error."
    )]
    pub base_learner: Option<String>,

    /// Maximum tree depth for tree base learner (default: 1)
    #[schemars(
        description = "Maximum depth for tree base learner. Default is 1 (stumps). Only used when base_learner='tree'."
    )]
    pub tree_depth: Option<usize>,

    /// Minimum samples for tree splits (default: 5)
    #[schemars(
        description = "Minimum samples required for a tree split. Default is 5. Only used when base_learner='tree'."
    )]
    pub min_samples_split: Option<usize>,

    /// Number of cross-validation folds for early stopping
    #[schemars(
        description = "Number of CV folds for finding optimal mstop. If not set, no CV is performed."
    )]
    pub cv_folds: Option<usize>,

    /// Whether to center predictors (default: true)
    #[schemars(description = "Whether to center predictors before fitting. Default is true.")]
    pub center: Option<bool>,

    /// Random seed for reproducibility
    #[schemars(
        description = "Random seed of the cross-validation folds (cv_folds); when omitted, the value of set_seed, else 42."
    )]
    pub seed: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::MboostRequest;

    /// The schema an LLM reads states the step-size range core enforces (`check_step_size` in
    /// p2a-core's mboost: finite, in (0, 1]) next to the default.
    #[test]
    fn mboost_nu_description_states_its_range() {
        let schema = serde_json::to_value(schemars::schema_for!(MboostRequest)).unwrap();
        let description = schema["properties"]["nu"]["description"]
            .as_str()
            .expect("nu has a description");
        assert!(description.contains("(0, 1]"), "{description}");
        assert!(description.contains("Default is 0.1"), "{description}");
    }
}
