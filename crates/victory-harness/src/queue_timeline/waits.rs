//! The `perf waits` and `perf publish` lines: which waits of the title cost the most thread time and how
//! quickly the GPU's progress reaches the title, read from `counters-*.json`.
//!
//! - `wait_edge.<waiter>.<site>.<signaller>.<site>.<field>` (`victory-hle` `w32_synch/sites.rs`): every
//!   blocking wait of the title by call site, with the thread that signalled it and the signal-to-wake
//!   latency. Ranked by blocked time per steady frame.
//! - `fence.poll_seen_*`, `fence.site.*` (`fence/latency.rs`): the title's `GetCompletedValue` polls
//!   and how long after a fence was told it looked again.
//! - `fence_async.*` (`fence_async.rs`): the worker that tells fences and writes labels once the GPU
//!   passed them: FIFO delay, GPU wait, telling time.
//! - `xqueue.poll_resolved*`, `release_*`, `present_wait_*`: holds ended by the 1 ms poll, the release
//!   worker's pick-up delay after a hold ended, and time a present waited for its queue's backlog.
//!
//! Counters are whole-run; per-frame figures divide by `uptime_ms` and the steady fps, so a run that
//! spent a long time loading overstates them: read the ranking, not the absolute.

/// Every `"key":<n>` of a flat JSON object whose key starts with `prefix`.
fn entries<'a>(json: &'a str, prefix: &str) -> Vec<(&'a str, u64)> {
    let needle = format!("\"{prefix}");
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = json[from..].find(&needle) {
        let start = from + at + 1;
        let Some(end) = json[start..].find('"').map(|e| start + e) else { break };
        let digits: String = json[end + 2..].chars().take_while(char::is_ascii_digit).collect();
        if let Ok(n) = digits.parse() {
            out.push((&json[start..end], n));
        }
        from = end + 1;
    }
    out
}

fn number(json: &str, key: &str) -> u64 {
    entries(json, key).into_iter().find(|(k, _)| *k == key).map_or(0, |(_, v)| v)
}

#[derive(Default, Clone, Debug)]
struct Edge {
    waiter: String,
    waiter_site: String,
    signaller: String,
    signal_site: String,
    count: u64,
    blocked_us: u64,
    blocked_max_us: u64,
    wake_n: u64,
    wake_us: u64,
    wake_max_us: u64,
    wake_1ms: u64,
}

fn edges(json: &str) -> Vec<Edge> {
    let mut by: std::collections::BTreeMap<String, Edge> = std::collections::BTreeMap::new();
    for (key, v) in entries(json, "wait_edge.") {
        let parts: Vec<&str> = key.split('.').collect();
        let [_, waiter, wsite, signaller, ssite, field] = parts[..] else { continue };
        let e = by.entry(parts[1..5].join(".")).or_insert_with(|| Edge {
            waiter: waiter.to_owned(),
            waiter_site: wsite.to_owned(),
            signaller: signaller.to_owned(),
            signal_site: ssite.to_owned(),
            ..Edge::default()
        });
        match field {
            "count" => e.count = v,
            "blocked_us" => e.blocked_us = v,
            "blocked_max_us" => e.blocked_max_us = v,
            "wake_n" => e.wake_n = v,
            "wake_us" => e.wake_us = v,
            "wake_max_us" => e.wake_max_us = v,
            "wake_1ms" => e.wake_1ms = v,
            _ => {}
        }
    }
    let mut all: Vec<Edge> = by.into_values().collect();
    all.sort_by_key(|e| std::cmp::Reverse(e.blocked_us));
    all
}

fn mean(sum: u64, n: u64) -> f64 {
    if n == 0 { 0.0 } else { sum as f64 / n as f64 }
}

/// `thread +0xINNER (from +0xOUTER)`: the title's call into the hook (often its own small wrapper) and the
/// call into that.
fn site(thread: &str, site: &str) -> String {
    match site.split_once('_') {
        _ if site == "0" => format!("{thread} (unnamed site)"),
        Some((inner, outer)) => format!("{thread} +0x{inner} (from +0x{outer})"),
        None => format!("{thread} +0x{site}"),
    }
}

/// The lines of one run's counters at `fps` steady frames per second (`None` = unknown: per second).
pub fn lines(json: &str, fps: Option<f64>) -> Vec<String> {
    let uptime_s = number(json, "uptime_ms") as f64 / 1000.0;
    let per_frame = |us: u64| match fps.filter(|f| *f > 0.0 && uptime_s > 0.0) {
        Some(f) => format!("{:.1} ms/frame", us as f64 / 1000.0 / (uptime_s * f)),
        None => format!("{:.1} ms/s", us as f64 / 1000.0 / uptime_s.max(1.0)),
    };
    let mut out = Vec::new();
    let all = edges(json);
    if !all.is_empty() {
        let total_us: u64 = all.iter().map(|e| e.blocked_us).sum();
        let (wn, wus, w1) = all.iter().fold((0, 0, 0), |a, e| (a.0 + e.wake_n, a.1 + e.wake_us, a.2 + e.wake_1ms));
        out.push(format!(
            "perf waits    title waits by call site, top {} edges {} blocked in all (whole run, per thread summed) | signal-to-wake over {} identified wakes: mean {:.0} us, {:.1}% took 1 ms or more",
            all.len(),
            per_frame(total_us),
            wn,
            mean(wus, wn),
            100.0 * mean(w1, wn.max(1)),
        ));
        for (rank, e) in all.iter().take(10).enumerate() {
            let woken_by = if e.signaller == "none" {
                "timeout or unknown signaller".to_owned()
            } else {
                format!("woken by {}", site(&e.signaller, &e.signal_site))
            };
            out.push(format!(
                "perf waits    #{} {} {} blocked ({} waits, mean {:.2} ms, max {:.1} ms) {woken_by}: wake mean {:.0} us, max {:.2} ms",
                rank + 1,
                site(&e.waiter, &e.waiter_site),
                per_frame(e.blocked_us),
                e.count,
                mean(e.blocked_us, e.count) / 1000.0,
                e.blocked_max_us as f64 / 1000.0,
                mean(e.wake_us, e.wake_n),
                e.wake_max_us as f64 / 1000.0,
            ));
        }
    }
    let told = number(json, "fence_async.told_n");
    let polls = number(json, "fence.polls");
    if told + polls > 0 {
        let seen = number(json, "fence.poll_seen_n");
        out.push(format!(
            "perf publish  GPU progress to the title: fence-async told {told} (push to complete-and-picked-up mean {:.0} us max {:.1} ms; {} already complete at their first scan, {:.0} us mean; GPU wait {}; telling mean {:.0} us max {:.1} ms; {} told ahead of an unfinished earlier due, {} held behind the same fence/bytes, {} scans) | title polled {polls} (behind {:.0}%), looked again {:.0} us mean ({} samples, max {:.1} ms) after being told | event waits on fences {} (SetEventOnCompletion with an event)",
            mean(number(json, "fence_async.queue_us"), told),
            number(json, "fence_async.queue_max_us") as f64 / 1000.0,
            number(json, "fence_async.late_n"),
            mean(number(json, "fence_async.late_us"), number(json, "fence_async.late_n")),
            per_frame(number(json, "fence_async.wait_us")),
            mean(number(json, "fence_async.told_us"), told),
            number(json, "fence_async.told_max_us") as f64 / 1000.0,
            number(json, "fence_async.ooo_n"),
            number(json, "fence_async.blocked_n"),
            number(json, "fence_async.scans"),
            100.0 * mean(number(json, "fence.polls_behind"), polls),
            mean(number(json, "fence.poll_seen_us"), seen),
            seen,
            number(json, "fence.poll_seen_max_us") as f64 / 1000.0,
            number(json, "fence.event_ready") + number(json, "fence.event_pending"),
        ));
    }
    let holds = number(json, "xqueue.holds");
    if holds + number(json, "xqueue.present_waits") > 0 {
        let rel = number(json, "xqueue.release_n");
        out.push(format!(
            "perf publish  holds: {holds} queue holds, {} ended by the poll (mean age {:.1} ms) | release worker picked up {rel} ended holds, mean {:.0} us max {:.2} ms later | presents that waited for a backlog {}: {} in all, max {:.1} ms (held {} / issuing {} / backlog {}); deferred behind the queue {}, refused {}",
            number(json, "xqueue.poll_resolved"),
            mean(number(json, "xqueue.poll_resolved_age_us"), number(json, "xqueue.poll_resolved")) / 1000.0,
            mean(number(json, "xqueue.release_lag_us"), rel),
            number(json, "xqueue.release_lag_max_us") as f64 / 1000.0,
            number(json, "xqueue.present_waits"),
            per_frame(number(json, "xqueue.present_wait_us")),
            number(json, "xqueue.present_wait_max_us") as f64 / 1000.0,
            number(json, "xqueue.present_wait_hold_n"),
            number(json, "xqueue.present_wait_issue_n"),
            number(json, "xqueue.present_wait_backlog_n"),
            number(json, "xqueue.present_deferred"),
            number(json, "xqueue.present_defer_refused"),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON: &str = "{\"uptime_ms\":10000,\
        \"wait_edge.guest-19.56a0d_43c3d5d.guest-24.4e3b288.count\":100,\"wait_edge.guest-19.56a0d_43c3d5d.guest-24.4e3b288.blocked_us\":4000000,\
        \"wait_edge.guest-19.56a0d_43c3d5d.guest-24.4e3b288.blocked_max_us\":90000,\"wait_edge.guest-19.56a0d_43c3d5d.guest-24.4e3b288.wake_n\":100,\
        \"wait_edge.guest-19.56a0d_43c3d5d.guest-24.4e3b288.wake_us\":5000,\"wait_edge.guest-19.56a0d_43c3d5d.guest-24.4e3b288.wake_max_us\":2500,\
        \"wait_edge.guest-19.56a0d_43c3d5d.guest-24.4e3b288.wake_1ms\":2,\
        \"wait_edge.title-main.56a0d.none.0.count\":10,\"wait_edge.title-main.56a0d.none.0.blocked_us\":9000000,\
        \"fence_async.told_n\":50,\"fence_async.queue_us\":5000,\"fence_async.queue_max_us\":3000,\"fence_async.late_n\":10,\"fence_async.late_us\":1000,\
        \"fence_async.wait_us\":2000000,\"fence_async.told_us\":500,\"fence_async.told_max_us\":80,\"fence.polls\":200,\"fence.polls_behind\":150,\
        \"fence.poll_seen_n\":20,\"fence.poll_seen_us\":40000,\"fence.poll_seen_max_us\":9000,\
        \"xqueue.holds\":30,\"xqueue.poll_resolved\":3,\"xqueue.poll_resolved_age_us\":3000,\"xqueue.release_n\":27,\"xqueue.release_lag_us\":2700,\
        \"xqueue.release_lag_max_us\":400,\"xqueue.present_waits\":5,\"xqueue.present_wait_us\":50000,\"xqueue.present_wait_max_us\":20000}";

    #[test]
    fn edges_are_ranked_by_blocked_time_and_name_the_signaller() {
        let l = lines(JSON, Some(10.0)).join("\n");
        let first = l.find("#1 title-main +0x56a0d").unwrap();
        let second = l.find("#2 guest-19 +0x56a0d (from +0x43c3d5d)").unwrap();
        assert!(first < second, "{l}");
        assert!(l.contains("woken by guest-24 +0x4e3b288"), "{l}");
        assert!(l.contains("timeout or unknown signaller"), "{l}");
        // 4 s of blocked time over 10 s x 10 fps = 100 frames: 40 ms/frame.
        assert!(l.contains("40.0 ms/frame blocked (100 waits"), "{l}");
        assert!(l.contains("wake mean 50 us, max 2.50 ms"), "{l}");
    }

    #[test]
    fn the_publish_lines_read_the_fence_and_hold_counters() {
        let l = lines(JSON, Some(10.0)).join("\n");
        assert!(l.contains("fence-async told 50 (push to complete-and-picked-up mean 100 us max 3.0 ms; 10 already complete at their first scan, 100 us mean"), "{l}");
        assert!(l.contains("title polled 200 (behind 75%), looked again 2000 us mean (20 samples, max 9.0 ms)"), "{l}");
        assert!(l.contains("30 queue holds, 3 ended by the poll (mean age 1.0 ms)"), "{l}");
        assert!(l.contains("picked up 27 ended holds, mean 100 us max 0.40 ms later"), "{l}");
    }

    #[test]
    fn without_a_frame_rate_the_figures_are_per_second_and_an_empty_run_has_no_lines() {
        assert!(lines(JSON, None).join("\n").contains("ms/s"));
        assert!(lines("{}", Some(10.0)).is_empty());
    }
}

