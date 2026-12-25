//! Model-relative time: a signed duration from a model's knowledge cutoff.
//!
//! A model's cutoff is the boundary between what it could have seen in
//! training and what it could not. Representing time as an offset from that
//! epoch rather than an absolute calendar value keeps the arithmetic linear:
//!
//! - the unit is the SI second, an exact defined duration, so differences,
//!   sums and comparisons are exact;
//! - the magnitude is small (decades, not centuries), so a signed 64-bit
//!   second count cannot overflow for any real timestamp - the fixed-width
//!   epoch overflow of absolute timestamps cannot occur;
//! - negative offsets ("before model", BM) and positive ones ("after model",
//!   AM) are first-class, with no unsigned wrap around the epoch.
//!
//! AM is *expected unknown*: it lies after the training data, so the model
//! should not assume it knows it unless the prompt or a retrieval supplies it.
//! BM is the opposite expectation, not a guarantee.

use std::time::{SystemTime, UNIX_EPOCH};

/// Seconds in one day. Exact by definition (the second is the SI unit).
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Which side of the model's cutoff an instant falls on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Era {
    /// Before the cutoff: could have been in training.
    Before,
    /// Exactly at the cutoff.
    At,
    /// After the cutoff: expected unknown.
    After,
}

/// A model's declared knowledge cutoff, used as the epoch of model time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelEpoch {
    cutoff_unix_secs: i64,
}

impl ModelEpoch {
    /// Epoch from a Unix timestamp (seconds, any sign).
    pub fn from_unix_secs(cutoff: i64) -> Self {
        Self {
            cutoff_unix_secs: cutoff,
        }
    }

    /// Midnight UTC on a civil date in the proleptic Gregorian calendar.
    ///
    /// Returns `None` for an invalid month/day or a year outside
    /// `-9999..=9999` (the range in which the day arithmetic cannot
    /// overflow).
    pub fn from_ymd(year: i64, month: u32, day: u32) -> Option<Self> {
        let days = days_from_civil(year, month, day)?;
        let cutoff_unix_secs = days.checked_mul(SECONDS_PER_DAY)?;
        Some(Self { cutoff_unix_secs })
    }

    pub fn cutoff_unix_secs(self) -> i64 {
        self.cutoff_unix_secs
    }

    /// Model time at a Unix timestamp. Saturates at the i64 bounds instead of
    /// wrapping, which is unreachable for real dates but never silently wrong.
    pub fn at(self, unix_secs: i64) -> ModelTime {
        ModelTime {
            offset_secs: unix_secs.saturating_sub(self.cutoff_unix_secs),
        }
    }

    /// Model time at the wall clock.
    pub fn now(self) -> ModelTime {
        self.at(unix_now())
    }
}

/// The current Unix timestamp in seconds (negative before 1970).
pub fn unix_now() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(after) => i64::try_from(after.as_secs()).unwrap_or(i64::MAX),
        Err(before) => -i64::try_from(before.duration().as_secs()).unwrap_or(i64::MAX),
    }
}

/// A duration from the model's cutoff, in seconds. Negative is BM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelTime {
    offset_secs: i64,
}

impl ModelTime {
    pub fn from_offset_secs(offset_secs: i64) -> Self {
        Self { offset_secs }
    }

    pub fn offset_secs(self) -> i64 {
        self.offset_secs
    }

    pub fn era(self) -> Era {
        match self.offset_secs.cmp(&0) {
            std::cmp::Ordering::Less => Era::Before,
            std::cmp::Ordering::Equal => Era::At,
            std::cmp::Ordering::Greater => Era::After,
        }
    }

    /// Whether the model should *expect* to know about this instant.
    /// True for BM (in training range) and false for AM (after it).
    pub fn is_expected_known(self) -> bool {
        self.era() != Era::After
    }

    /// Offset in days as a float, for numerics. Exact for whole days.
    pub fn days_f64(self) -> f64 {
        self.offset_secs as f64 / SECONDS_PER_DAY as f64
    }

    /// Whole calendar days since the epoch, flooring toward the past
    /// (`-1h` is day `-1`, not `0`). Use for bucketing, not for display.
    pub fn whole_days(self) -> i64 {
        self.offset_secs.div_euclid(SECONDS_PER_DAY)
    }

    /// Short label: `M0`, `BM 30d 4h`, `AM 1h 2m`. Magnitudes truncate.
    pub fn label(self) -> String {
        let (prefix, abs) = match self.era() {
            Era::At => return "M0".to_string(),
            Era::Before => ("BM", self.offset_secs.unsigned_abs()),
            Era::After => ("AM", self.offset_secs.unsigned_abs()),
        };
        let days = abs / SECONDS_PER_DAY as u64;
        let hours = (abs % SECONDS_PER_DAY as u64) / 3_600;
        let minutes = (abs % 3_600) / 60;
        let seconds = abs % 60;
        if days > 0 {
            format!("{prefix} {days}d {hours}h")
        } else if hours > 0 {
            format!("{prefix} {hours}h {minutes}m")
        } else if minutes > 0 {
            format!("{prefix} {minutes}m {seconds}s")
        } else {
            format!("{prefix} {seconds}s")
        }
    }
}

/// Days since 1970-01-01 for a civil date (Howard Hinnant's `days_from_civil`,
/// exact for the proleptic Gregorian calendar).
fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    if !(-9999..=9999).contains(&year) || !(1..=12).contains(&month) {
        return None;
    }
    if day == 0 || day > days_in_month(year, month) {
        return None;
    }
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = (i64::from(month) + 9) % 12; // [0, 11], March = 0
    let doy = (153 * mp + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutoff_is_the_zero_and_at_is_neither_era() {
        let epoch = ModelEpoch::from_ymd(2026, 12, 19).expect("valid date");
        let t = epoch.at(epoch.cutoff_unix_secs());
        assert_eq!(t.era(), Era::At);
        assert_eq!(t.label(), "M0");
        assert!(t.is_expected_known());
    }

    #[test]
    fn after_the_cutoff_is_am_and_expected_unknown() {
        let epoch = ModelEpoch::from_ymd(2026, 12, 19).expect("valid date");
        let t = epoch.at(epoch.cutoff_unix_secs() + SECONDS_PER_DAY);
        assert_eq!(t.era(), Era::After);
        assert_eq!(t.label(), "AM 1d 0h");
        assert!(!t.is_expected_known());
    }

    #[test]
    fn before_the_cutoff_is_bm_and_expected_known() {
        let epoch = ModelEpoch::from_ymd(2026, 12, 19).expect("valid date");
        let t = epoch.at(epoch.cutoff_unix_secs() - 3_600);
        assert_eq!(t.era(), Era::Before);
        assert_eq!(t.label(), "BM 1h 0m");
        assert!(t.is_expected_known());
    }

    #[test]
    fn leap_days_are_validated_not_assumed() {
        assert!(ModelEpoch::from_ymd(2024, 2, 29).is_some());
        assert!(ModelEpoch::from_ymd(2023, 2, 29).is_none());
        assert!(ModelEpoch::from_ymd(2000, 2, 29).is_some());
        assert!(ModelEpoch::from_ymd(1900, 2, 29).is_none());
        assert!(ModelEpoch::from_ymd(2026, 13, 1).is_none());
        assert!(ModelEpoch::from_ymd(2026, 4, 31).is_none());
    }

    #[test]
    fn day_arithmetic_matches_calendar_facts() {
        let a = ModelEpoch::from_ymd(2000, 1, 1).expect("valid");
        let b = ModelEpoch::from_ymd(2000, 1, 2).expect("valid");
        assert_eq!(b.cutoff_unix_secs() - a.cutoff_unix_secs(), SECONDS_PER_DAY);
        let y2k = ModelEpoch::from_ymd(2000, 1, 1).expect("valid");
        let epoch = ModelEpoch::from_unix_secs(0);
        assert_eq!(y2k.cutoff_unix_secs(), 946_684_800);
        assert_eq!(epoch.at(946_684_800).whole_days(), 10_957);
    }

    #[test]
    fn dates_before_1970_are_negative_not_wrapped() {
        let epoch = ModelEpoch::from_unix_secs(0);
        let t = epoch.at(-1);
        assert_eq!(t.era(), Era::Before);
        assert_eq!(t.offset_secs(), -1);
        assert_eq!(t.label(), "BM 1s");
        // 1969-12-31 is one day before the Unix epoch.
        let d = ModelEpoch::from_ymd(1969, 12, 31).expect("valid");
        assert_eq!(d.cutoff_unix_secs(), -SECONDS_PER_DAY);
    }

    #[test]
    fn extreme_offsets_do_not_overflow_or_panic() {
        let epoch = ModelEpoch::from_unix_secs(0);
        let min = epoch.at(i64::MIN);
        assert_eq!(min.era(), Era::Before);
        assert!(!min.label().is_empty());
        assert_eq!(min.offset_secs(), i64::MIN);
        let max = epoch.at(i64::MAX);
        assert_eq!(max.era(), Era::After);
        assert!(!max.label().is_empty());
        // Saturation at the bounds, never a wrap.
        let shifted = ModelEpoch::from_unix_secs(i64::MAX).at(0);
        assert_eq!(shifted.offset_secs(), i64::MIN + 1);
    }

    #[test]
    fn flooring_buckets_negative_offsets_into_the_past() {
        let t = ModelTime::from_offset_secs(-3_600);
        assert_eq!(t.whole_days(), -1);
        assert_eq!(t.days_f64(), -1.0 / 24.0);
        let u = ModelTime::from_offset_secs(3_600);
        assert_eq!(u.whole_days(), 0);
    }

    #[test]
    fn labels_cover_each_magnitude_branch() {
        assert_eq!(ModelTime::from_offset_secs(0).label(), "M0");
        assert_eq!(ModelTime::from_offset_secs(45).label(), "AM 45s");
        assert_eq!(ModelTime::from_offset_secs(-125).label(), "BM 2m 5s");
        assert_eq!(ModelTime::from_offset_secs(3_725).label(), "AM 1h 2m");
        assert_eq!(
            ModelTime::from_offset_secs(-SECONDS_PER_DAY * 2 - 7_200).label(),
            "BM 2d 2h"
        );
    }

    #[test]
    fn now_is_after_a_past_cutoff() {
        let epoch = ModelEpoch::from_ymd(2020, 1, 1).expect("valid");
        let now = epoch.now();
        assert_eq!(now.era(), Era::After);
        assert!(now.offset_secs() > 0);
    }
}
