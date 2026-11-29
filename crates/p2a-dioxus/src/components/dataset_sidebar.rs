//! Dataset sidebar component for displaying loaded datasets and reload functionality

use dioxus::prelude::*;

use crate::api::{DatasetMeta, ReloadResult, api};
use crate::components::DatasetInspectorModal;
use crate::state::{AddDataRequest, DatasetInfo, SessionState};

/// Dataset sidebar component
#[component]
pub fn DatasetSidebar() -> Element {
    let mut session_state = use_context::<Signal<SessionState>>();
    let mut datasets = use_signal(Vec::<DatasetMeta>::new);
    let mut is_loading = use_signal(|| false);
    let mut is_reloading = use_signal(|| false);
    let add_data = use_context::<AddDataRequest>().0;
    let mut error = use_signal(|| None::<String>);
    let mut reload_result = use_signal(|| None::<ReloadResult>);
    let mut selected_dataset = use_signal(|| None::<DatasetMeta>);

    // Load datasets when session changes or refresh is triggered
    use_effect(move || {
        let state = session_state.read();
        let session_id = state.session_id.clone();
        let _refresh_counter = state.datasets_refresh_counter; // Track this to trigger re-runs
        drop(state);

        if let Some(sid) = session_id {
            spawn(async move {
                is_loading.set(true);
                error.set(None);

                let client = api();
                match client.list_session_datasets(&sid).await {
                    Ok(ds) => {
                        // The session's datasets as the server lists them, so
                        // the status bar counts them after a reload too.
                        let known: Vec<DatasetInfo> = ds
                            .iter()
                            .filter(|d| d.in_memory)
                            .map(|d| DatasetInfo {
                                name: d.name.clone(),
                                rows: usize::try_from(d.row_count).unwrap_or(0),
                                cols: usize::try_from(d.column_count).unwrap_or(0),
                            })
                            .collect();
                        if session_state.peek().datasets_differ(&known) {
                            session_state.write().loaded_datasets = known;
                        }
                        datasets.set(ds);
                    }
                    Err(e) => {
                        error.set(Some(e));
                    }
                }
                is_loading.set(false);
            });
        }
    });

    // Reload datasets handler
    let reload_datasets = move |_| {
        let session_id = session_state.read().session_id.clone();
        if let Some(sid) = session_id {
            spawn(async move {
                is_reloading.set(true);
                error.set(None);
                reload_result.set(None);

                let client = api();
                match client.reload_session_datasets(&sid).await {
                    Ok(mut result) => {
                        // Bundled examples have no file on the server: load the
                        // app's own copy of each one the server skipped.
                        let metas = datasets.peek().clone();
                        let mut skipped = Vec::new();
                        for skip in std::mem::take(&mut result.skipped) {
                            let example = metas
                                .iter()
                                .find(|m| m.name == skip.name && m.source_path.is_none())
                                .and_then(|m| {
                                    crate::examples::example_to_restore(
                                        &m.name,
                                        m.row_count,
                                        m.column_count,
                                    )
                                });
                            match example {
                                Some(ex) => match crate::examples::load_example(session_state, ex)
                                    .await
                                {
                                    Ok(()) => result.succeeded.push(skip.name),
                                    Err(e) => result.failed.push(crate::api::ReloadFailure {
                                        name: skip.name,
                                        source_path: format!("{}.csv (bundled example)", ex.name),
                                        error: e,
                                    }),
                                },
                                None => skipped.push(skip),
                            }
                        }
                        result.skipped = skipped;
                        reload_result.set(Some(result.clone()));

                        // Refresh the dataset list, here and in the status bar
                        session_state.write().trigger_datasets_refresh();
                    }
                    Err(e) => {
                        error.set(Some(e));
                    }
                }
                is_reloading.set(false);
            });
        }
    };

    let datasets_list = datasets.read();
    let n_results = datasets_list
        .iter()
        .filter(|d| is_coefficient_table(d))
        .count();
    let loading = *is_loading.read();
    let reloading = *is_reloading.read();
    let err = error.read().clone();
    let result = reload_result.read().clone();

    rsx! {
        div { class: "h-full flex flex-col k-paper",
            // Header, as tall as the chat header
            div { class: "flex-shrink-0 h-[60px] px-[18px] k-rule-b",
                div { class: "h-full w-full flex items-center justify-between",
                    h2 { class: "text-[22px] font-extrabold k-cond", "Datasets" }
                    // Reload button
                    button {
                        class: "k-icon-btn disabled:opacity-30 disabled:cursor-not-allowed",
                        disabled: reloading || datasets_list.is_empty(),
                        title: "Reload all datasets from their source files",
                        "aria-label": "Reload all datasets from their source files",
                        onclick: reload_datasets,
                        if reloading {
                            svg {
                                class: "w-[18px] h-[18px] animate-spin",
                                fill: "none",
                                view_box: "0 0 24 24",
                                circle {
                                    class: "opacity-25",
                                    cx: "12",
                                    cy: "12",
                                    r: "10",
                                    stroke: "currentColor",
                                    stroke_width: "4"
                                }
                                path {
                                    class: "opacity-75",
                                    fill: "currentColor",
                                    d: "M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                                }
                            }
                        } else {
                            svg {
                                class: "w-[18px] h-[18px]",
                                fill: "none",
                                stroke: "currentColor",
                                view_box: "0 0 24 24",
                                path {
                                    stroke_linecap: "round",
                                    stroke_linejoin: "round",
                                    stroke_width: "2",
                                    d: "M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"
                                }
                            }
                        }
                    }
                }
            }

            // Content
            div { class: "flex-1 overflow-y-auto",
                // Error display
                if let Some(ref e) = err {
                    div { class: "m-[18px] mb-0 pl-3 py-1 border-l-4 border-[var(--k-orange)] text-sm", role: "alert",
                        "{e}"
                    }
                }

                // Reload result display
                if let Some(ref res) = result {
                    div { class: "m-[18px] mb-0 pl-3 py-1 border-l-4 border-[var(--k-rule)] text-sm",
                        if !res.succeeded.is_empty() {
                            div { class: "mb-1",
                                "Reloaded: {res.succeeded.join(\", \")}"
                            }
                        }
                        if res.succeeded.is_empty() && res.failed.is_empty() && res.skipped.is_empty() {
                            div { class: "mb-1", "Nothing to reload: every listed dataset is loaded." }
                        }
                        if !res.failed.is_empty() {
                            div { class: "mb-1 k-orange-text",
                                "Failed: {res.failed.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(\", \")}"
                            }
                        }
                        if !res.skipped.is_empty() {
                            for line in skipped_lines(&res.skipped) {
                                div { class: "k-muted mb-1", "{line}" }
                            }
                        }
                    }
                }

                // Loading state
                if loading {
                    div { class: "m-[18px] k-mono text-xs k-muted",
                        span { class: "k-orange k-spin" }
                        " loading datasets"
                    }
                } else if datasets_list.is_empty() {
                    // Empty state
                    div { class: "m-[18px] text-[13px] k-muted",
                        div { class: "k-mono text-[11.5px] k-ink border border-dashed border-[var(--k-rule)] px-4 py-[22px] mb-2.5",
                            "no data yet"
                        }
                        p { "Add a CSV, Excel, Parquet, Stata or SAS file, or load an example from the welcome screen. Data stays in this session." }
                        button {
                            class: "k-btn-pri mt-3",
                            onclick: move |_| {
                                let mut request = add_data;
                                *request.write() += 1;
                            },
                            "Add data"
                        }
                    }
                } else {
                    // Dataset list
                    if let Some(notice) = restart_notice(&datasets_list, result.is_some()) {
                        div { class: "m-[18px] mb-0 pl-3 py-1 border-l-4 border-[var(--k-orange)] text-[13px]", role: "status",
                            "{notice}"
                        }
                    }
                    div {
                        for dataset in datasets_list.iter().filter(|d| !is_coefficient_table(d)) {
                            DatasetCard {
                                key: "{dataset.id}",
                                dataset: dataset.clone(),
                                on_inspect: move |ds: DatasetMeta| {
                                    selected_dataset.set(Some(ds));
                                }
                            }
                        }
                    }
                    // Coefficient tables the regressions save for viz_coefficient, folded
                    // away below the data
                    if n_results > 0 {
                        details { class: "mx-[18px] mt-2 text-[13px]",
                            summary { class: "cursor-pointer k-muted py-1",
                                "Model results ({n_results})"
                            }
                            for dataset in datasets_list.iter().filter(|d| is_coefficient_table(d)) {
                                DatasetCard {
                                    key: "{dataset.id}",
                                    dataset: dataset.clone(),
                                    on_inspect: move |ds: DatasetMeta| {
                                        selected_dataset.set(Some(ds));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Dataset Inspector Modal
            if let Some(ref ds) = *selected_dataset.read() {
                DatasetInspectorModal {
                    dataset: ds.clone(),
                    on_close: move |_| {
                        selected_dataset.set(None);
                    }
                }
            }
        }
    }
}

/// The restart notice while some of the data the reload button can bring back
/// (a file the server read, a bundled example) is unloaded.
const RESTART_NOTICE_RELOAD: &str = "The server restarted, and the data marked below is no longer loaded. Reload it with the button above, or add the file again.";

/// The restart notice when the only unloaded data is data the reload button cannot
/// bring back (an upload, a tool's output).
const RESTART_NOTICE_NO_RELOAD: &str = "The server restarted, and the data marked below is no longer loaded. Add uploaded files again, and run the steps that made the others again.";

/// The notice above the dataset list after a restart, given the listed datasets
/// and whether a reload has run since the list was shown. Coefficient tables are
/// folded away and never count. Data the reload button cannot bring back is said
/// once; after a reload its result lines say what to do, and the notice goes.
fn restart_notice(datasets: &[DatasetMeta], reload_tried: bool) -> Option<&'static str> {
    let unloaded: Vec<&DatasetMeta> = datasets
        .iter()
        .filter(|d| !d.in_memory && !is_coefficient_table(d))
        .collect();
    let reloadable = |d: &&DatasetMeta| {
        d.source_path.is_some()
            || crate::examples::example_to_restore(&d.name, d.row_count, d.column_count).is_some()
    };
    if unloaded.iter().any(reloadable) {
        Some(RESTART_NOTICE_RELOAD)
    } else if !unloaded.is_empty() && !reload_tried {
        Some(RESTART_NOTICE_NO_RELOAD)
    } else {
        None
    }
}

/// The columns of the coefficient table a regression tool saves (the server's
/// `COEFFICIENT_TABLE_COLUMNS`).
const COEFFICIENT_TABLE_COLUMNS: [&str; 7] = [
    "term",
    "estimate",
    "std_error",
    "t_value",
    "p_value",
    "ci_lower",
    "ci_upper",
];

/// Whether `d` is a coefficient table a regression saved: a dataset made in the session
/// with exactly those columns.
fn is_coefficient_table(d: &DatasetMeta) -> bool {
    d.source_path.is_none()
        && d.column_names
            .iter()
            .map(String::as_str)
            .eq(COEFFICIENT_TABLE_COLUMNS)
}

/// "Skipped: name (reason), ...".
/// The reload's skipped datasets, one line per reason in the order the
/// reasons first appear; the two reasons the server gives most often are said
/// with what the user can do.
fn skipped_lines(skipped: &[crate::api::ReloadSkip]) -> Vec<String> {
    let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
    for s in skipped {
        match groups.iter_mut().find(|(reason, _)| *reason == s.reason) {
            Some((_, names)) => names.push(&s.name),
            None => groups.push((&s.reason, vec![&s.name])),
        }
    }
    groups
        .into_iter()
        .map(|(reason, names)| {
            let (n, list) = (names.len(), names.join(", "));
            if reason.starts_with("made in the session by a tool") {
                format!("Made by a tool ({n}): {list}. Run those steps again to rebuild them.")
            } else if reason == "no source path stored" {
                format!("Uploaded or typed in ({n}): {list}. Add the files again.")
            } else {
                format!("Skipped ({reason}): {list}")
            }
        })
        .collect()
}

/// Props for DatasetCard
#[derive(Props, Clone, PartialEq)]
struct DatasetCardProps {
    dataset: DatasetMeta,
    on_inspect: EventHandler<DatasetMeta>,
}

/// Individual dataset card
#[component]
fn DatasetCard(props: DatasetCardProps) -> Element {
    let mut is_expanded = use_signal(|| false);
    let expanded = *is_expanded.read();
    let dataset = &props.dataset;
    let dataset_for_inspect = props.dataset.clone();

    let file_size = dataset
        .file_size_bytes
        .map(super::dataset_inspector::size_label);

    rsx! {
        div { class: "k-line-b",
            // Header
            button {
                class: "w-full px-[18px] pt-3.5 pb-1 flex items-center justify-between text-left hover:bg-[var(--k-fill)]",
                onclick: move |_| {
                    let current = *is_expanded.read();
                    is_expanded.set(!current);
                },
                div { class: "flex items-center gap-2 min-w-0",
                    span { class: "k-orange text-xs", "aria-hidden": "true", "●" }
                    span { class: "k-mono text-[13px] font-bold truncate",
                        "{dataset.name}"
                    }
                    if !dataset.in_memory {
                        span { class: "k-mono text-[11px] k-muted flex-shrink-0", "not loaded" }
                    }
                }
                // Expand icon
                svg {
                    class: "w-4 h-4 k-muted flex-shrink-0",
                    class: if expanded { "rotate-180" } else { "" },
                    fill: "none",
                    stroke: "currentColor",
                    view_box: "0 0 24 24",
                    path {
                        stroke_linecap: "round",
                        stroke_linejoin: "round",
                        stroke_width: "2",
                        d: "M19 9l-7 7-7-7"
                    }
                }
            }

            // Details (expandable)
            if expanded {
                div { class: "px-[18px] pb-3.5 pt-1 text-[12.5px]",
                    // Dimensions
                    div { class: "flex items-center gap-2 mb-1",
                        span { class: "text-gray-500 dark:text-gray-400", "Size:" }
                        span { class: "text-gray-900 dark:text-white",
                            "{dataset.row_count} rows × {dataset.column_count} cols"
                        }
                    }

                    // File type
                    div { class: "flex items-center gap-2 mb-1",
                        span { class: "text-gray-500 dark:text-gray-400", "Type:" }
                        span { class: "k-mono",
                            "{dataset.source_type}"
                        }
                    }

                    // File size
                    if let Some(ref size) = file_size {
                        div { class: "flex items-center gap-2 mb-1",
                            span { class: "text-gray-500 dark:text-gray-400", "File:" }
                            span { class: "text-gray-900 dark:text-white",
                                "{size}"
                            }
                        }
                    }

                    // Source path
                    if let Some(ref path) = dataset.source_path {
                        div { class: "mt-2 pt-2 border-t border-gray-100 dark:border-gray-700",
                            span { class: "text-gray-500 dark:text-gray-400 text-xs block mb-1", "Source:" }
                            span { class: "text-gray-600 dark:text-gray-300 text-xs font-mono break-all",
                                "{path}"
                            }
                        }
                    }

                    // Columns (collapsible list). The count is the dataset's
                    // width: a wide dataset's row keeps its first names only.
                    if dataset.width() > 0 {
                        div { class: "mt-2 pt-2 border-t border-gray-100 dark:border-gray-700",
                            span { class: "text-gray-500 dark:text-gray-400 text-xs block mb-1",
                                "Columns ({dataset.width()}):"
                            }
                            div { class: "flex flex-wrap gap-1",
                                for col in dataset.column_names.iter().take(10) {
                                    span {
                                        key: "{col}",
                                        class: "k-mono text-[11.5px] pr-2",
                                        "{col}"
                                    }
                                }
                                // A row can hold no names (a first name too
                                // long to keep, or no column list).
                                if !dataset.has_column_names() {
                                    span { class: "px-1.5 py-0.5 text-xs text-gray-500 dark:text-gray-400",
                                        "names not stored"
                                    }
                                } else if dataset.columns_beyond(10) > 0 {
                                    span { class: "px-1.5 py-0.5 text-xs text-gray-500 dark:text-gray-400",
                                        "+{dataset.columns_beyond(10)} more"
                                    }
                                }
                            }
                        }
                    }

                    // Inspect button
                    div { class: "mt-3 pt-2 border-t border-gray-100 dark:border-gray-700",
                        button {
                            class: "k-btn w-full justify-center",
                            onclick: {
                                let dataset = dataset_for_inspect.clone();
                                move |evt: Event<MouseData>| {
                                    evt.stop_propagation();
                                    props.on_inspect.call(dataset.clone());
                                }
                            },
                            svg {
                                class: "w-3.5 h-3.5",
                                fill: "none",
                                stroke: "currentColor",
                                view_box: "0 0 24 24",
                                path {
                                    stroke_linecap: "round",
                                    stroke_linejoin: "round",
                                    stroke_width: "2",
                                    d: "M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"
                                }
                            }
                            "Inspect columns"
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skip(name: &str, reason: &str) -> crate::api::ReloadSkip {
        crate::api::ReloadSkip {
            name: name.into(),
            reason: reason.into(),
        }
    }

    #[test]
    fn skipped_datasets_are_grouped_by_reason() {
        let made = "made in the session by a tool, not loaded from a file; run that step again \
                    to rebuild it";
        let lines = skipped_lines(&[
            skip("a_filtered", made),
            skip("survey", "no source path stored"),
            skip("b_binned", made),
            skip("odd", "something else"),
            skip("lung", "no source path stored"),
        ]);
        assert_eq!(
            lines,
            [
                "Made by a tool (2): a_filtered, b_binned. Run those steps again to rebuild them.",
                "Uploaded or typed in (2): survey, lung. Add the files again.",
                "Skipped (something else): odd",
            ]
        );
    }

    fn meta(source_path: Option<&str>, columns: &[&str]) -> DatasetMeta {
        DatasetMeta {
            id: "dataset_meta:x".into(),
            session_id: "s".into(),
            name: "d_ols_y".into(),
            source_path: source_path.map(Into::into),
            source_type: "derived".into(),
            row_count: 2,
            column_count: columns.len() as i32,
            column_names: columns.iter().map(|c| c.to_string()).collect(),
            loaded_at: "2026-11-26T00:00:00Z".into(),
            file_size_bytes: None,
            in_memory: true,
            column_types: Vec::new(),
        }
    }

    /// Only a session-made dataset with exactly the coefficient columns is folded away.
    #[test]
    fn coefficient_tables_are_recognised_by_their_columns() {
        assert!(is_coefficient_table(&meta(
            None,
            &COEFFICIENT_TABLE_COLUMNS
        )));
        assert!(!is_coefficient_table(&meta(
            Some("coef.csv"),
            &COEFFICIENT_TABLE_COLUMNS
        )));
        assert!(!is_coefficient_table(&meta(
            None,
            &COEFFICIENT_TABLE_COLUMNS[..6]
        )));
        assert!(!is_coefficient_table(&meta(None, &["term", "estimate"])));
    }

    fn unloaded(name: &str, source_path: Option<&str>, rows: i32, columns: &[&str]) -> DatasetMeta {
        let mut d = meta(source_path, columns);
        d.name = name.into();
        d.row_count = rows;
        d.in_memory = false;
        d
    }

    /// The restart notice shows while the reload button can still bring something
    /// back; data it cannot reload (an upload, a tool's output, a coefficient table)
    /// keeps its mark on the card but no longer holds the notice up after a reload.
    #[test]
    fn the_restart_notice_goes_once_nothing_left_can_be_reloaded() {
        let cols9 = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
        let from_file = unloaded("sales", Some("sales.csv"), 10, &["x"]);
        let example = unloaded("lalonde", None, 614, &cols9);
        let upload = unloaded("survey", None, 50, &["q1", "q2"]);
        let made = unloaded("sales_filtered", None, 7, &["x"]);
        let coef = unloaded("d_ols_y", None, 2, &COEFFICIENT_TABLE_COLUMNS);
        let mut loaded = meta(Some("other.csv"), &["x"]);
        loaded.name = "other".into();

        // a file or a bundled example can be reloaded: the notice says so, before
        // and after a reload attempt
        for tried in [false, true] {
            assert_eq!(
                restart_notice(&[from_file.clone(), loaded.clone()], tried),
                Some(RESTART_NOTICE_RELOAD)
            );
            assert_eq!(
                restart_notice(&[example.clone(), upload.clone()], tried),
                Some(RESTART_NOTICE_RELOAD)
            );
        }
        // only data the button cannot reload: said once, gone after a reload
        assert_eq!(
            restart_notice(&[upload.clone(), made.clone(), loaded.clone()], false),
            Some(RESTART_NOTICE_NO_RELOAD)
        );
        assert_eq!(restart_notice(&[upload, made, loaded.clone()], true), None);
        // coefficient tables are folded away and never hold the notice up
        assert_eq!(restart_notice(&[coef, loaded.clone()], false), None);
        assert_eq!(restart_notice(&[loaded], false), None);
    }
}
