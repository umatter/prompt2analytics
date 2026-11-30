//! Example datasets bundled with the app, offered on the welcome screen.
//!
//! Each example is a small CSV compiled into the binary and loaded into the
//! session through the `upload_dataset` tool, the same path a file chosen in
//! the browser takes, so the backend needs nothing extra.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use dioxus::prelude::*;

use crate::api::ApiClient;
use crate::state::{SessionState, ensure_session};

/// One bundled example: what the welcome screen shows and what it loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Example {
    /// Dataset name in the session (also the file stem).
    pub name: &'static str,
    /// One-line description of the data.
    pub title: &'static str,
    /// The question the starter asks, shown under the title.
    pub question: &'static str,
    /// The prompt sent once the data is loaded (when a provider is set up).
    pub prompt: &'static str,
    /// CSV content.
    pub csv: &'static str,
    /// Rows and columns, for the dataset list.
    pub rows: usize,
    pub cols: usize,
}

/// The examples, in the order the welcome screen lists them.
pub const EXAMPLES: [Example; 3] = [
    Example {
        name: "grunfeld",
        title: "Investment by 10 US firms, 1935 to 1954",
        question: "Estimate a fixed effects model of investment on firm value and capital.",
        prompt: "Estimate a fixed effects (within) panel model of inv on value and capital in grunfeld, with firm as the entity.",
        csv: include_str!("../../p2a-mcp/assets/examples/grunfeld.csv"),
        rows: 200,
        cols: 5,
    },
    Example {
        name: "lalonde",
        title: "Job training and earnings (NSW, LaLonde 1986)",
        question: "Did the training programme raise earnings in 1978?",
        prompt: "In lalonde, match treated and control units by propensity score on age, educ, race, married, nodegree, re74 and re75, then estimate the effect of treat on re78 on the matched sample.",
        csv: include_str!("../../p2a-mcp/assets/examples/lalonde.csv"),
        rows: 614,
        cols: 9,
    },
    Example {
        name: "air_passengers",
        title: "Monthly airline passengers, 1949 to 1960",
        question: "Fit a seasonal ARIMA and forecast the next 12 months.",
        prompt: "Forecast the next 12 months of passengers in air_passengers (monthly data, period 12) with a seasonal ARIMA(0,1,1)(0,1,1)[12] and plot the forecast with its intervals.",
        csv: include_str!("../../p2a-mcp/assets/examples/air_passengers.csv"),
        rows: 144,
        cols: 2,
    },
];

/// The bundled example a dataset the server could not reload was loaded from: the
/// same name, rows and columns. The server keeps no file for an upload, so after a
/// restart the app loads its own copy again; a user's upload that only shares the
/// name differs in size and is left alone.
pub fn example_to_restore(name: &str, rows: i32, cols: i32) -> Option<Example> {
    EXAMPLES.into_iter().find(|ex| {
        ex.name == name
            && usize::try_from(rows).ok() == Some(ex.rows)
            && usize::try_from(cols).ok() == Some(ex.cols)
    })
}

/// Loads an example into the tab's session and adds it to the dataset list.
pub async fn load_example(
    mut session: Signal<SessionState>,
    example: Example,
) -> Result<(), String> {
    let session_id = ensure_session(session).await?;
    let args = serde_json::json!({
        "content": STANDARD.encode(example.csv.as_bytes()),
        "filename": format!("{}.csv", example.name),
        "name": example.name,
        "file_type": "csv",
    });
    let result = ApiClient::new()
        .call_tool(&session_id, "upload_dataset", args)
        .await?;
    if !result.success {
        return Err(result
            .error
            .unwrap_or_else(|| format!("Could not load {}", example.name)));
    }
    session
        .write()
        .add_dataset(example.name.to_string(), example.rows, example.cols);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_example_has_the_rows_and_columns_it_claims() {
        for ex in EXAMPLES {
            let mut lines = ex.csv.lines().filter(|l| !l.trim().is_empty());
            let header = lines.next().expect("header");
            assert_eq!(header.split(',').count(), ex.cols, "{} columns", ex.name);
            assert_eq!(lines.count(), ex.rows, "{} rows", ex.name);
        }
    }

    #[test]
    fn only_a_dataset_of_an_examples_name_and_size_is_restored() {
        let ex = EXAMPLES[2];
        let (rows, cols) = (ex.rows as i32, ex.cols as i32);
        assert_eq!(example_to_restore(ex.name, rows, cols), Some(ex));
        assert_eq!(example_to_restore(ex.name, rows + 1, cols), None);
        assert_eq!(example_to_restore(ex.name, rows, cols + 1), None);
        assert_eq!(example_to_restore("my_data", rows, cols), None);
    }

    #[test]
    fn each_prompt_names_its_dataset() {
        for ex in EXAMPLES {
            assert!(ex.prompt.contains(ex.name), "{}", ex.name);
        }
    }
}
