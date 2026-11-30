//! The numeric axes of the charts: numbers labelled with as many decimals as their ticks need,
//! or days since 1970-01-01 labelled as dates.

use chrono::{Datelike, NaiveDate, NaiveDateTime, TimeDelta};
use plotters::coord::{
    ranged1d::{KeyPointHint, NoDefaultFormatting, Ranged, ValueFormatter},
    types::RangedCoordf64,
};
use std::ops::Range;

/// Date labels that fit the default image width.
const MAX_DATE_LABELS: usize = 7;

/// Tick labels a chart draws on an axis by default (plotters' `MeshStyle`: `n_x_labels`, `n_y_labels`),
/// so the decimals are taken from the very ticks the mesh labels.
const DEFAULT_LABELS: usize = 11;

/// The most decimals a tick label gets before plotters' own formatting takes over.
const MAX_DECIMALS: usize = 8;

/// An axis of numbers or of days since 1970-01-01.
pub(super) struct Axis {
    coord: RangedCoordf64,
    dates: bool,
    /// Decimals of every number label: the fewest that write each default tick exactly.
    decimals: Option<usize>,
}

impl Axis {
    pub(super) fn new(range: Range<f64>, dates: bool) -> Self {
        let coord: RangedCoordf64 = range.into();
        let decimals = tick_decimals(&coord.key_points(DEFAULT_LABELS));
        Self {
            coord,
            dates,
            decimals,
        }
    }

    /// An axis of numbers.
    pub(super) fn numbers(range: Range<f64>) -> Self {
        Self::new(range, false)
    }
}

/// The fewest decimals that write every tick exactly ("0", "0.5", "0.25"), as R labels an
/// axis; `None` when a tick needs more than `MAX_DECIMALS`. "Exactly" is to a millionth of the
/// spacing of the ticks, so the rounding residue of a computed tick (0.30000000000000004, or
/// 5e-17 for zero) does not ask for more decimals.
fn tick_decimals(ticks: &[f64]) -> Option<usize> {
    let finite: Vec<f64> = ticks.iter().copied().filter(|v| v.is_finite()).collect();
    let spacing = finite
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .filter(|g| *g > 0.0)
        .fold(f64::INFINITY, f64::min);
    let spacing = if spacing.is_finite() {
        spacing
    } else {
        finite
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max)
            .max(f64::MIN_POSITIVE)
    };
    let exact = |v: f64, d: usize| {
        let unit = 10f64.powi(-(d as i32));
        (v / unit - (v / unit).round()).abs() * unit <= 1e-6 * spacing
    };
    finite
        .iter()
        .map(|&v| (0..=MAX_DECIMALS).find(|&d| exact(v, d)))
        .try_fold(0, |most, d| d.map(|d| most.max(d)))
}

/// `value` with `decimals` decimals, never "-0".
fn number_label(value: f64, decimals: usize) -> String {
    let label = format!("{value:.decimals$}");
    match label.strip_prefix('-') {
        Some(rest) if rest.bytes().all(|b| b == b'0' || b == b'.') => rest.to_string(),
        _ => label,
    }
}

/// The time `days` after 1970-01-01, to the second.
fn moment(days: f64) -> Option<NaiveDateTime> {
    let seconds = (days * 86_400.0).round();
    if seconds.abs() > 1e13 {
        return None;
    }
    TimeDelta::try_seconds(seconds as i64)
        .and_then(|d| NaiveDateTime::UNIX_EPOCH.checked_add_signed(d))
}

fn days_of(date: NaiveDate) -> f64 {
    date.signed_duration_since(NaiveDate::default()).num_days() as f64
}

/// At most `max` round dates in `range`: the finest of minutes, hours, days, months or years.
fn date_ticks(range: &Range<f64>, max: usize) -> Vec<f64> {
    let span = range.end - range.start;
    if max == 0 || !span.is_finite() || span <= 0.0 {
        return Vec::new();
    }
    const MINUTE: f64 = 1.0 / 1440.0;
    const HOUR: f64 = 1.0 / 24.0;
    let steps = [
        MINUTE,
        5.0 * MINUTE,
        15.0 * MINUTE,
        30.0 * MINUTE,
        HOUR,
        3.0 * HOUR,
        6.0 * HOUR,
        12.0 * HOUR,
        1.0,
        2.0,
        7.0,
        14.0,
    ];
    if let Some(step) = steps.iter().find(|s| (span / **s) < max as f64) {
        let first = (range.start / step).ceil();
        let count = ((range.end / step).floor() - first) as i64;
        return (0..=count).map(|i| (first + i as f64) * step).collect();
    }
    let (Some(start), Some(end)) = (moment(range.start), moment(range.end)) else {
        return Vec::new();
    };
    let months = |d: NaiveDateTime| i64::from(d.year()) * 12 + i64::from(d.month0());
    let (a, b) = (months(start), months(end));
    let mut step = 1i64;
    for s in [
        1, 3, 6, 12, 24, 60, 120, 240, 600, 1200, 6000, 12_000, 120_000,
    ] {
        step = s;
        // Counted from year 0, so that steps of whole years fall on round years.
        if (b.div_euclid(s) - a.div_euclid(s) + 1) as usize <= max {
            break;
        }
    }
    (a.div_euclid(step)..=b.div_euclid(step))
        .take(max + 1)
        .filter_map(|i| {
            let m = i * step;
            NaiveDate::from_ymd_opt(m.div_euclid(12) as i32, m.rem_euclid(12) as u32 + 1, 1)
        })
        .map(days_of)
        .filter(|d| *d >= range.start && *d <= range.end)
        .collect()
}

/// A tick's label, as short as the span of the axis allows.
fn date_label(days: f64, span: f64) -> String {
    let Some(t) = moment(days) else {
        return String::new();
    };
    let format = if span < 3.0 {
        "%m-%d %H:%M"
    } else if span <= 150.0 {
        "%Y-%m-%d"
    } else if span > 1096.0 && t.month() == 1 {
        "%Y"
    } else {
        "%Y-%m"
    };
    t.format(format).to_string()
}

impl Ranged for Axis {
    type FormatOption = NoDefaultFormatting;
    type ValueType = f64;

    fn map(&self, value: &f64, limit: (i32, i32)) -> i32 {
        self.coord.map(value, limit)
    }

    fn key_points<Hint: KeyPointHint>(&self, hint: Hint) -> Vec<f64> {
        if !self.dates {
            return self.coord.key_points(hint);
        }
        let labels = !hint.weight().allow_light_points();
        let max = hint.max_num_points();
        date_ticks(
            &self.coord.range(),
            if labels {
                max.min(MAX_DATE_LABELS)
            } else {
                max
            },
        )
    }

    fn range(&self) -> Range<f64> {
        self.coord.range()
    }
}

impl ValueFormatter<f64> for Axis {
    fn format_ext(&self, value: &f64) -> String {
        if self.dates {
            let range = self.coord.range();
            date_label(*value, range.end - range.start)
        } else {
            match self.decimals {
                Some(d) => number_label(*value, d),
                None => self.coord.format_ext(value),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(y: i32, m: u32, d: u32) -> f64 {
        days_of(NaiveDate::from_ymd_opt(y, m, d).unwrap())
    }

    fn labels(range: Range<f64>) -> Vec<String> {
        let span = range.end - range.start;
        date_ticks(&range, MAX_DATE_LABELS)
            .iter()
            .map(|d| date_label(*d, span))
            .collect()
    }

    #[test]
    fn date_labels_follow_the_span() {
        assert_eq!(
            labels(day(1948, 6, 1)..day(1962, 5, 1)),
            ["1950", "1955", "1960"]
        );
        assert_eq!(
            labels(day(2020, 1, 10)..day(2020, 12, 1)),
            ["2020-04", "2020-07", "2020-10"]
        );
        assert_eq!(
            labels(day(2020, 1, 1)..day(2020, 1, 6)),
            (1..=6).map(|d| format!("2020-01-0{d}")).collect::<Vec<_>>()
        );
        assert_eq!(labels(0.0..0.25).first().unwrap(), "01-01 00:00");
    }

    #[test]
    fn number_labels_take_the_decimals_their_ticks_need() {
        let label = |range: Range<f64>| {
            let axis = Axis::numbers(range);
            axis.coord
                .key_points(DEFAULT_LABELS)
                .iter()
                .map(|v| axis.format_ext(v))
                .collect::<Vec<_>>()
        };
        assert_eq!(label(0.0..60000.0)[..3], ["0", "10000", "20000"]);
        assert_eq!(label(0.0..1.0)[..3], ["0.0", "0.1", "0.2"]);
        assert_eq!(label(-2.0..2.0)[..3], ["-2.0", "-1.5", "-1.0"]);
        assert_eq!(tick_decimals(&[0.0, 0.25, 0.5]), Some(2));
        assert_eq!(tick_decimals(&[1e-12]), None);
        assert_eq!(tick_decimals(&[5e-17, 0.1, 0.30000000000000004]), Some(1));
        assert_eq!(number_label(-0.0001, 1), "0.0");
        assert_eq!(number_label(-0.5, 1), "-0.5");
    }

    #[test]
    fn ticks_are_bounded_on_any_range() {
        for range in [0.0..1e-9, -1e8..1e8, 0.0..1e300, 5.0..5.0, -5e6..5e6] {
            for max in [0, 1, 7, 110] {
                assert!(date_ticks(&range, max).len() <= max + 1, "{range:?} {max}");
            }
        }
    }
}
