use std::time::Duration;

pub(super) const VSYNC_INTERVAL_THRESHOLD: Duration = Duration::from_millis(1);

pub(super) fn refresh_interval(
    qpc_period: u64,
    qpc_frequency: u64,
    rate_numerator: u32,
    rate_denominator: u32,
) -> Option<Duration> {
    // Some display drivers report a refresh rate in the QPC-period field.
    // Only use plausible intervals; otherwise try DWM's rational refresh rate.
    duration_from_ratio(qpc_period, qpc_frequency)
        .or_else(|| duration_from_ratio(u64::from(rate_denominator), u64::from(rate_numerator)))
}

fn duration_from_ratio(counts: u64, frequency: u64) -> Option<Duration> {
    let nanoseconds = (u128::from(counts) * 1_000_000_000).checked_div(u128::from(frequency))?;
    let interval = Duration::from_nanos(u64::try_from(nanoseconds).ok()?);
    (VSYNC_INTERVAL_THRESHOLD..=Duration::from_secs(1))
        .contains(&interval)
        .then_some(interval)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_qpc_period_takes_precedence() {
        assert_eq!(
            refresh_interval(166_667, 10_000_000, 30, 1),
            Some(Duration::from_nanos(16_666_700))
        );
    }

    #[test]
    fn refresh_rate_in_qpc_field_falls_back_to_sixty_hertz() {
        assert_eq!(
            refresh_interval(60, 10_000_000, 60, 1),
            Some(Duration::from_nanos(16_666_666))
        );
    }

    #[test]
    fn fractional_refresh_rate_keeps_its_precision() {
        assert_eq!(
            refresh_interval(0, 10_000_000, 60_000, 1_001),
            Some(Duration::from_nanos(16_683_333))
        );
    }

    #[test]
    fn low_qpc_frequency_does_not_divide_by_zero() {
        assert_eq!(
            refresh_interval(1, 60, 0, 0),
            Some(Duration::from_nanos(16_666_666))
        );
    }

    #[test]
    fn non_integral_megahertz_frequency_is_not_truncated() {
        let expected = Duration::from_nanos((59_659u128 * 1_000_000_000 / 3_579_545) as u64);
        assert_eq!(refresh_interval(59_659, 3_579_545, 0, 0), Some(expected));
    }

    #[test]
    fn zero_qpc_frequency_uses_the_refresh_rate() {
        assert_eq!(
            refresh_interval(100, 0, 120, 1),
            Some(Duration::from_nanos(8_333_333))
        );
    }

    #[test]
    fn invalid_timing_requests_the_default_instead_of_zero_sleep() {
        for (period, frequency, numerator, denominator) in [
            (0, 0, 0, 0),
            (0, 10_000_000, 60, 0),
            (0, 10_000_000, 0, 1),
            (1, 10_000_000, 100_000, 1),
            (u64::MAX, 1, 1, u32::MAX),
        ] {
            assert_eq!(
                refresh_interval(period, frequency, numerator, denominator),
                None
            );
        }
    }
}
