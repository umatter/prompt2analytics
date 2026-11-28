//! Cochran-Armitage test for trend in proportions.
//!
//! Tests for a trend in binomial proportions across ordered groups.

use crate::errors::{EconError, EconResult};
use crate::traits::estimator::chi_squared_p_value;
use serde::{Deserialize, Serialize};

/// Result of prop.trend.test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropTrendTestResult {
    /// Chi-squared test statistic
    pub statistic: f64,
    /// Degrees of freedom (always 1)
    pub df: usize,
    /// P-value
    pub p_value: f64,
    /// Score weights used
    pub scores: Vec<f64>,
    /// Number of groups
    pub n_groups: usize,
    /// Method description
    pub method: String,
}

/// Test for trend in proportions (Cochran-Armitage test).
///
/// Tests for a linear trend in binomial proportions across ordered groups.
/// The test is based on the linear-by-linear association test.
///
/// # Arguments
///
/// * `x` - Number of successes in each group
/// * `n` - Number of trials in each group
/// * `scores` - Optional scores for the trend (defaults to 1, 2, 3, ...)
///
/// # Returns
///
/// A `PropTrendTestResult` with chi-squared statistic and p-value.
///
/// # Example
///
/// ```
/// use p2a_core::stats::proptrendtest::prop_trend_test;
///
/// // Test for trend in dose-response
/// let successes = vec![5, 15, 30, 45];
/// let trials = vec![50, 50, 50, 50];
///
/// let result = prop_trend_test(&successes, &trials, None).unwrap();
/// // Should show significant trend
/// ```
pub fn prop_trend_test(
    x: &[usize],
    n: &[usize],
    scores: Option<&[f64]>,
) -> EconResult<PropTrendTestResult> {
    let k = x.len();

    if k < 2 {
        return Err(EconError::InvalidSpecification {
            message: format!("prop.trend.test needs at least 2 groups, got {k}"),
        });
    }

    if n.len() != k {
        return Err(EconError::InvalidSpecification {
            message: "x and n must have the same length".to_string(),
        });
    }

    // Check that x <= n for each group
    for i in 0..k {
        if x[i] > n[i] {
            return Err(EconError::InvalidSpecification {
                message: format!("x[{}] = {} > n[{}] = {}", i, x[i], i, n[i]),
            });
        }
    }

    // Default scores: 1, 2, 3, ...
    let default_scores: Vec<f64> = (1..=k).map(|i| i as f64).collect();
    let scores = scores.unwrap_or(&default_scores);

    if scores.len() != k {
        return Err(EconError::InvalidSpecification {
            message: "scores must have same length as x".to_string(),
        });
    }
    if let Some(i) = scores.iter().position(|s| !s.is_finite()) {
        return Err(EconError::InvalidSpecification {
            message: format!("scores must be finite numbers; scores[{i}] = {}", scores[i]),
        });
    }

    // Total successes and trials
    let x_total: usize = x.iter().sum();
    let n_total: usize = n.iter().sum();

    if n_total == 0 {
        return Err(EconError::InvalidSpecification {
            message: "Total sample size must be positive".to_string(),
        });
    }

    // Overall proportion
    let p_hat = x_total as f64 / n_total as f64;
    let q_hat = 1.0 - p_hat;

    // Weighted mean of scores
    let s_bar: f64 = scores
        .iter()
        .zip(n.iter())
        .map(|(s, &ni)| s * ni as f64)
        .sum::<f64>()
        / n_total as f64;

    // Numerator: sum_i x_i * (s_i - s_bar)
    let numerator: f64 = x
        .iter()
        .zip(scores.iter())
        .map(|(&xi, &si)| xi as f64 * (si - s_bar))
        .sum();

    // Denominator: sqrt(p_hat * q_hat * sum_i n_i * (s_i - s_bar)^2)
    let var_s: f64 = n
        .iter()
        .zip(scores.iter())
        .map(|(&ni, &si)| ni as f64 * (si - s_bar).powi(2))
        .sum();

    let denominator = (p_hat * q_hat * var_s).sqrt();

    if denominator < 1e-15 {
        return Err(EconError::Computation(
            "Degenerate case: variance is zero".to_string(),
        ));
    }

    // Chi-squared statistic (z^2)
    let z = numerator / denominator;
    let chi_sq = z * z;

    // Upper tail of the chi-square with 1 df, computed directly (not 1 - cdf, which is 0 below 1e-16)
    let p_value = chi_squared_p_value(chi_sq, 1.0);

    Ok(PropTrendTestResult {
        statistic: chi_sq,
        df: 1,
        p_value,
        scores: scores.to_vec(),
        n_groups: k,
        method: "Chi-squared Test for Trend in Proportions".to_string(),
    })
}

/// Run prop.trend.test from vectors (MCP wrapper).
pub fn run_prop_trend_test(
    x: &[usize],
    n: &[usize],
    scores: Option<Vec<f64>>,
) -> EconResult<PropTrendTestResult> {
    prop_trend_test(x, n, scores.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::columns::{NaPolicy, numeric_column};
    use p2a_validation::{Check, Tol};

    /// Relative-only tolerance for an upper tail: Tol::p_value's absolute floor would accept
    /// 0 for a tail far below 1e-16.
    fn tail(n: usize) -> Tol {
        Tol::new(Tol::p_value(n).rel, 0.0)
    }

    #[test]
    fn one_group_is_reported_as_a_group_count() {
        let err = prop_trend_test(&[3], &[10], None).unwrap_err().to_string();
        assert!(err.contains("at least 2 groups, got 1"), "{err}");
        assert!(!err.contains("observations"), "{err}");
    }

    #[test]
    fn test_validate_prop_trend_tail_below_1e16() {
        // X-17: 1 - cdf gave exactly 0.
        let (case, ds) = crate::test_support::load_case("tail_prop_trend");
        let col = |c: &str| -> Vec<usize> {
            numeric_column(ds.df(), c, NaPolicy::Fail)
                .unwrap()
                .0
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let r = prop_trend_test(&col("x"), &col("n"), None).unwrap();
        Check::new(&case)
            .scalar("statistic", r.statistic, Tol::stat(1200))
            .scalar("p", r.p_value, tail(1200))
            .finish();
    }

    #[test]
    fn test_prop_trend_basic() {
        // Clear increasing trend
        let x = vec![5, 10, 15, 20];
        let n = vec![50, 50, 50, 50];

        let result = prop_trend_test(&x, &n, None).unwrap();

        // Should be significant
        assert!(result.p_value < 0.05);
        assert_eq!(result.df, 1);
    }

    #[test]
    fn test_prop_trend_no_trend() {
        // No trend (flat)
        let x = vec![10, 10, 10, 10];
        let n = vec![50, 50, 50, 50];

        let result = prop_trend_test(&x, &n, None).unwrap();

        // Chi-squared should be 0
        assert!(result.statistic < 1e-10);
        assert!(result.p_value > 0.99);
    }

    #[test]
    fn test_prop_trend_custom_scores() {
        let x = vec![5, 10, 15];
        let n = vec![50, 50, 50];
        let scores = vec![1.0, 2.0, 4.0]; // Non-linear scores

        let result = prop_trend_test(&x, &n, Some(&scores)).unwrap();

        assert!(result.p_value >= 0.0 && result.p_value <= 1.0);
    }

    #[test]
    fn test_prop_trend_decreasing() {
        // Decreasing trend
        let x = vec![20, 15, 10, 5];
        let n = vec![50, 50, 50, 50];

        let result = prop_trend_test(&x, &n, None).unwrap();

        // Should still be significant (test is for any trend)
        assert!(result.p_value < 0.05);
    }

    #[test]
    fn test_input_validation() {
        // x > n should fail
        let result = prop_trend_test(&[60], &[50], None);
        assert!(result.is_err());

        // Different lengths should fail
        let result = prop_trend_test(&[5, 10], &[50], None);
        assert!(result.is_err());

        // Single group should fail
        let result = prop_trend_test(&[5], &[50], None);
        assert!(result.is_err());
    }

    #[test]
    fn test_prop_trend_refuses_non_finite_scores() {
        let (x, n) = ([5, 11, 14], [50, 49, 52]);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let scores = [1.0, bad, 3.0];
            match prop_trend_test(&x, &n, Some(&scores)) {
                Err(EconError::InvalidSpecification { message }) => assert!(
                    message.contains("scores[1]") && message.contains("finite"),
                    "{bad}: {message}"
                ),
                other => panic!("{bad}: expected InvalidSpecification, got {other:?}"),
            }
        }
        // finite scores still give a finite statistic and p-value
        let r = prop_trend_test(&x, &n, Some(&[0.5, 1.0, 2.5])).unwrap();
        assert!(r.statistic.is_finite() && r.p_value.is_finite(), "{r:?}");
    }
}
