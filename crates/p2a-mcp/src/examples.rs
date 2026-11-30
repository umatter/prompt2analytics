//! The example datasets bundled with the server: the three the web app's welcome screen
//! offers, compiled in so that `load_dataset` can load one by name ("load the grunfeld
//! example") when no file of that name is in the data directory. The web app compiles in
//! the same files (`p2a-dioxus/src/examples.rs`).

/// One bundled example: its dataset name and CSV text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundledExample {
    pub name: &'static str,
    pub csv: &'static str,
}

/// The bundled examples, in the welcome screen's order.
pub const BUNDLED_EXAMPLES: [BundledExample; 3] = [
    BundledExample {
        name: "grunfeld",
        csv: include_str!("../assets/examples/grunfeld.csv"),
    },
    BundledExample {
        name: "lalonde",
        csv: include_str!("../assets/examples/lalonde.csv"),
    },
    BundledExample {
        name: "air_passengers",
        csv: include_str!("../assets/examples/air_passengers.csv"),
    },
];

/// The bundled example a `load_dataset` path names, if any: the last path segment, with or
/// without `.csv`, is an example's name (any case). Models asked for "the grunfeld example"
/// guess `grunfeld.csv`, `examples/grunfeld.csv` or `example://grunfeld.csv`.
pub fn bundled_example(path: &str) -> Option<BundledExample> {
    let file = path.trim().rsplit(['/', '\\']).next()?;
    let stem = match file.len().checked_sub(4) {
        Some(at) if file.is_char_boundary(at) && file[at..].eq_ignore_ascii_case(".csv") => {
            &file[..at]
        }
        _ => file,
    };
    BUNDLED_EXAMPLES
        .into_iter()
        .find(|e| e.name.eq_ignore_ascii_case(stem))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_names_an_example_by_its_file_stem() {
        for path in [
            "grunfeld",
            "grunfeld.csv",
            "GRUNFELD.CSV",
            "example://grunfeld.csv",
            "examples/grunfeld.csv",
            "/data/examples/grunfeld.csv",
            " grunfeld.csv ",
        ] {
            assert_eq!(
                bundled_example(path).map(|e| e.name),
                Some("grunfeld"),
                "{path}"
            );
        }
        assert_eq!(
            bundled_example("data\\lalonde.csv").map(|e| e.name),
            Some("lalonde")
        );
        assert_eq!(
            bundled_example("air_passengers.csv").map(|e| e.name),
            Some("air_passengers")
        );
        for path in [
            "grunfeld.dta",
            "grunfeld_2.csv",
            "mydata.csv",
            "",
            "examples/",
            "csv",
        ] {
            assert_eq!(bundled_example(path), None, "{path}");
        }
    }

    /// The bundled grunfeld is the validation copy, the data the paper's examples use.
    #[test]
    fn the_bundled_grunfeld_is_the_validation_copy() {
        let validation = include_str!("../../../validation/datasets/grunfeld.csv");
        assert_eq!(BUNDLED_EXAMPLES[0].csv, validation);
    }
}
