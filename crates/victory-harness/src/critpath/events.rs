//! `victory-soak --critpath DIR --events THREAD --from HH:MM:SS.mmm --to HH:MM:SS.mmm`: the raw events of the threads whose
//! name contains `THREAD` in a UTC window (the run log's clock), decoded, so a stall the analysis names can be read event by event.

use victory_core::critpath::event::{Kind, span_flags, unpack_site};
use victory_core::critpath::file::Trace;

pub(super) fn parse_clock(s: &str) -> Option<u64> {
    let (hms, ms) = s.split_once('.').unwrap_or((s, "0"));
    let mut it = hms.split(':').map(|p| p.parse::<u64>().ok());
    let (h, m, sec) = (it.next()??, it.next()??, it.next()??);
    Some(((h * 3600 + m * 60 + sec) * 1000 + ms.parse::<u64>().ok()?) * 1000)
}

/// The decoded events, one line each, in time order per thread.
pub fn lines(trace: &Trace, thread: &str, from: &str, to: &str) -> Vec<String> {
    let day = trace.origin_unix_us - trace.origin_unix_us % 86_400_000_000;
    let (Some(f), Some(t)) = (parse_clock(from), parse_clock(to)) else { return vec!["bad --from/--to (HH:MM:SS.mmm UTC)".to_owned()] };
    let rel = |us: u64| (day + us).saturating_sub(trace.origin_unix_us) * 1000;
    let (f, t) = (rel(f), rel(t));
    let fam = |id: u64| trace.families.iter().find(|(i, _)| u64::from(*i) == id).map_or(format!("family-{id}"), |(_, n)| n.clone());
    let site = |x: u64| {
        let (img, rva) = unpack_site(x as u32);
        if x == 0 { "-".to_owned() } else { format!("{}+{rva:#x}", if img == 0 { "" } else { trace.images.get(img).map_or("?", |i| i.name.as_str()) }) }
    };
    let mut out = Vec::new();
    for th in trace.threads.iter().filter(|th| th.name.contains(thread)) {
        for e in th.events.iter().filter(|e| e.t >= f && e.t <= t) {
            let Some(k) = e.kind() else { continue };
            let (begin, dur) = match k {
                Kind::Wait | Kind::Span | Kind::Sleep | Kind::Sched | Kind::Spin => (e.a.min(e.t), e.t - e.a.min(e.t)),
                _ => (e.t, 0),
            };
            let what = match k {
                Kind::Span if e.flags & span_flags::APPORTION != 0 => format!("burst {} calls={} busy={:.2}ms", fam(e.b), e.c, e.d as f64 / 1e6),
                Kind::Span => format!("span {} x={} cpu={:.2}ms runnable={:.2}ms", fam(e.b), site(u64::from(e.x)), e.e as f64 / 1e6, e.f as f64 / 1e6),
                Kind::Wait => format!("wait flags={:#x} site={} handle={:#x} signal={} waker={}", e.flags, site(e.d), e.b, e.c, if e.x == u32::MAX { "-".to_owned() } else { e.x.to_string() }),
                Kind::Spin => format!("spin site={} calls={} addr={:#x} target={:#x}", site(u64::from(e.x)), e.d, e.b, e.c),
                other => format!("{other:?} a={:#x} b={:#x} c={:#x} d={:#x}", e.a, e.b, e.c, e.d),
            };
            out.push(format!("{}#{} t={:.3}ms +{:.3}ms {what}", th.name, th.tid, begin as f64 / 1e6, dur as f64 / 1e6));
        }
    }
    out
}
