//! The `perf queue    ring` line: how many submissions the GPU still held when each one began to
//! record, read from the `ring.*` counters of `counters-*.json` (`victory_gpu::record::inflight`).
//!
//! The anatomy line infers the ring depth a run had from clock residuals (w116 asked 6 and 8 and read
//! 4); this is the direct count, so an A/B of `VICTORY_QUEUE_OVERLAP` says whether the ring reached the
//! depth it was given and how often it still ran the GPU dry.

/// The value of `"<key>":<n>` in a flat JSON object.
fn number(json: &str, key: &str) -> Option<u64> {
    let at = json.find(&format!("\"{key}\":"))? + key.len() + 3;
    let digits: String = json[at..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

/// The line, or `None` for a run without the counters or with no submission.
pub fn line(counters: &str) -> Option<String> {
    let submits = number(counters, "ring.submits").filter(|&n| n > 0)?;
    let hist: Vec<u64> = (0..10)
        .map(|n| number(counters, &format!("ring.in_flight_{n}")).unwrap_or(0))
        .collect();
    let sum = number(counters, "ring.in_flight_sum")?;
    let pct = |n: u64| 100.0 * n as f64 / submits as f64;
    let shown: Vec<String> = hist
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(k, n)| (k, *n))
        .map(|(k, n)| format!("{k}{}:{:.0}%", if k == 9 { "+" } else { "" }, pct(n)))
        .collect();
    let eff = number(counters, "ring.eff_depth").map_or(String::new(), |d| {
        format!(", effective depth {d} at the end")
    });
    Some(format!(
        "perf queue    ring: {submits} graphics submissions (whole run) began to record with {:.1} still in flight on average; none queued before {:.0}% (the GPU ran dry while they recorded) | in flight: {}{eff}",
        sum as f64 / submits as f64,
        pct(hist[0]),
        shown.join(" "),
    ))
}

#[cfg(test)]
mod tests {
    use super::line;

    #[test]
    fn the_line_names_the_depth_the_ring_reached_and_how_often_it_ran_dry() {
        let json = "{\"ring.submits\":100,\"ring.in_flight_sum\":260,\"ring.dry\":10,\"ring.in_flight_0\":10,\"ring.in_flight_1\":20,\
            \"ring.in_flight_3\":60,\"ring.in_flight_9\":10,\"ring.eff_depth\":5}";
        let l = line(json).unwrap();
        assert!(l.contains("2.6 still in flight"), "{l}");
        assert!(l.contains("none queued before 10%"), "{l}");
        assert!(l.contains("0:10% 1:20% 3:60% 9+:10%"), "{l}");
        assert!(l.contains("effective depth 5"), "{l}");
    }

    #[test]
    fn a_run_without_the_counters_has_no_line() {
        assert_eq!(line("{}"), None);
        assert_eq!(line("{\"ring.submits\":0,\"ring.in_flight_sum\":0}"), None);
    }
}
