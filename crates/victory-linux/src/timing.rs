//! Frame and fault latencies as percentiles.
//!
//! A title's frame time is the number that decides whether the port is worth
//! playing, and the mean of it is the one number that says nothing: the p99
//! is the hitch. `hdrhistogram` keeps the distribution in log-linear buckets,
//! so a four-hour session costs a few kilobytes and still answers p99.9.
//!
//! Logging is the only consumer, so there is no ring buffer of samples here.

use hdrhistogram::Histogram;

/// One histogram over nanoseconds.
pub struct FrameTimes {
    histogram: Histogram<u64>,
    name: &'static str,
}

impl FrameTimes {
    /// A histogram named for the log line it feeds, covering 1 ns to 100 s at
    /// three significant figures.
    pub fn new(name: &'static str) -> FrameTimes {
        FrameTimes {
            histogram: Histogram::new_with_bounds(1, 100_000_000_000, 3)
                .expect("1 ns..100 s in three figures is a legal histogram"),
            name,
        }
    }

    /// Records one frame, in nanoseconds.
    pub fn record(&mut self, nanos: u64) {
        let _ = self.histogram.record(nanos.max(1));
    }

    /// Records one frame from a `Duration`.
    pub fn record_duration(&mut self, duration: std::time::Duration) {
        self.record(duration.as_nanos().min(u64::MAX as u128) as u64);
    }

    pub fn count(&self) -> u64 {
        self.histogram.len()
    }

    /// The median, p99 and p99.9 frame time, in microseconds.
    pub fn percentiles_us(&self) -> (f64, f64, f64) {
        (
            self.histogram.value_at_quantile(0.5) as f64 / 1000.0,
            self.histogram.value_at_quantile(0.99) as f64 / 1000.0,
            self.histogram.value_at_quantile(0.999) as f64 / 1000.0,
        )
    }

    /// The name this histogram was given.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Forgets every sample, for a new run of the same title.
    pub fn reset(&mut self) {
        self.histogram.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_histogram_reports_its_name_and_no_samples() {
        let times = FrameTimes::new("frame");
        assert_eq!(times.name(), "frame");
        assert_eq!(times.count(), 0);
    }

    #[test]
    fn percentiles_follow_the_distribution_not_the_mean() {
        let mut times = FrameTimes::new("frame");
        for _ in 0..980 {
            times.record(8_000);
        }
        for _ in 0..20 {
            times.record(40_000);
        }
        let (p50, p99, _) = times.percentiles_us();
        assert!((7.9..8.1).contains(&p50), "the median is 8 ms, was {p50}");
        assert!(
            (39.9..40.1).contains(&p99),
            "the p99 is the hitch, was {p99}"
        );
        assert_eq!(times.count(), 1000);
    }

    #[test]
    fn a_duration_is_recorded_and_reset_forgets_it() {
        let mut times = FrameTimes::new("frame");
        times.record_duration(std::time::Duration::from_millis(16));
        assert_eq!(times.count(), 1);
        let (p50, _, _) = times.percentiles_us();
        assert!(
            (15_900.0..16_100.0).contains(&p50),
            "16 ms is 16 000 us, was {p50}"
        );
        times.reset();
        assert_eq!(times.count(), 0);
    }
}
