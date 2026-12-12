//! The `stuck submission` section of `report.txt`: what the queue was inside
//! when a `still waiting for a timeline value` line was logged, from the line
//! `victory_gpu::record::hang` wrote (counts, largest commands, every pipeline
//! bound with its draws and dispatches, likely culprits, last commands).

use crate::report::strip_ansi;

/// The first non-empty `submission=` of a timeline-wait line in `lines`.
pub fn first_in<'a>(lines: impl Iterator<Item = &'a str>) -> Option<String> {
    lines.into_iter().find_map(|raw| {
        if !raw.contains("still waiting for a timeline value") {
            return None;
        }
        let line = strip_ansi(raw);
        let (_, submission) = line.split_once("submission=")?;
        let submission = submission.trim().trim_matches('"');
        (!submission.is_empty()).then(|| submission.to_owned())
    })
}

/// Splits `text` at the first `open`, returning what is before and what is
/// between it and the next `close` (or the rest).
fn between<'a>(text: &'a str, open: &str, close: &str) -> Option<(&'a str, &'a str, &'a str)> {
    let (before, rest) = text.split_once(open)?;
    match rest.split_once(close) {
        Some((inner, after)) => Some((before, inner, after)),
        None => Some((before, rest, "")),
    }
}

/// The report lines for `submission`, empty when there is none. A line that
/// predates the pipeline table (no `largest[`) is shown whole.
pub fn section(submission: &str) -> Vec<String> {
    let mut out = vec!["stuck submission (the GPU never finished it):".to_owned()];
    let Some((counts, largest, rest)) = between(submission, " largest[", "] pipelines=") else {
        out.push(format!("  {submission}"));
        return out;
    };
    let (counts, lists) = counts.rsplit_once(" lists=").unwrap_or((counts, "?"));
    out.push(format!("  commands      {counts}"));
    out.push(format!("  lists         {lists}"));
    out.push(format!("  largest       {largest}"));
    let Some((count, table, rest)) = between(rest, " [", "] culprits=[") else {
        out.push(format!("  {rest}"));
        return out;
    };
    out.push(format!("  pipelines     {count} distinct (#n = first list; sorted by work):"));
    for entry in table.split(" #").filter(|e| !e.trim().is_empty()) {
        let entry = entry.trim_start_matches('#').trim();
        out.push(format!("    #{entry}"));
    }
    let (culprits, tails) = rest.split_once("] tails[").unwrap_or((rest, ""));
    if culprits.trim().is_empty() {
        out.push("  culprits      none named (no heavy loop shader, huge dispatch or huge indirect count)".to_owned());
    } else {
        out.push("  culprits      (likely, loops and sizes):".to_owned());
        for c in culprits.split(" compute:").flat_map(|p| p.split(" mesh:")).filter(|p| !p.trim().is_empty()) {
            out.push(format!("    {}", c.trim()));
        }
    }
    out.push(format!("  last commands {}", tails.strip_suffix(']').unwrap_or(tails)));
    out
}

/// `key="value"` or `key=value` of a log line.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let at = line.find(&format!(" {key}="))? + key.len() + 2;
    let rest = &line[at..];
    match rest.strip_prefix('"') {
        Some(quoted) => quoted.split('"').next(),
        None => rest.split_whitespace().next(),
    }
}

/// The `breadcrumbs` lines (`VICTORY_BREADCRUMBS`, `victory_gpu::record::crumbs`) of each lane's
/// first `breadcrumbs: the GPU is stuck in` warning in `lines`: the commands started and not
/// finished, the last finished, the next not started. Empty when there is none.
pub fn crumbs_in<'a>(lines: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut out = Vec::new();
    let mut lanes: Vec<String> = Vec::new();
    for raw in lines.filter(|l| l.contains("breadcrumbs: the GPU is stuck in")) {
        let line = strip_ansi(raw);
        let lane = field(&line, "lane").unwrap_or("?").to_owned();
        if lanes.contains(&lane) {
            continue;
        }
        let get = |k: &str| field(&line, k).unwrap_or("?").to_owned();
        out.push(format!(
            "  breadcrumbs   lane {lane} value {}: {} in flight, {} never started (hung-submission-<value>.txt has every list)",
            get("wanted"),
            get("in_flight_total"),
            get("never_started")
        ));
        for c in get("in_flight").split(" | ").filter(|c| !c.is_empty()) {
            out.push(format!("    in flight     {c}"));
        }
        out.push(format!("    last finished {}", get("last_finished")));
        out.push(format!("    next          {}", get("next")));
        lanes.push(lane);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: &str = "bind_pipeline=2,dispatch=3 lists=2 largest[dispatch=4x3x2 indirect_count=100000] pipelines=2 [#0 compute:aa(CS_Loop) draws=0 dispatches=2 loops=2 #1 mesh:bb(MS_x)+pixel:cc(PS_y) draws=1 dispatches=0 indirect=1 args=0xb0@0x40*100000] culprits=[mesh:bb(MS_x)+pixel:cc(PS_y): indirect count 100000] tails[list0=[dispatch(2x1x1)] list1=[draw]]";

    #[test]
    fn takes_the_first_nonempty_submission_even_when_coloured() {
        let lines = [
            "WARN still waiting for a timeline value wanted=4 submission=\"\"",
            "\x1b[33mWARN\x1b[0m still waiting for a timeline value wanted=4 submission=\"abc\"",
        ];
        assert_eq!(first_in(lines.into_iter()).as_deref(), Some("abc"));
        assert_eq!(first_in(["nothing"].into_iter()), None);
    }

    #[test]
    fn the_section_lists_pipelines_culprits_and_tails() {
        let text = section(LINE).join("\n");
        assert!(text.starts_with("stuck submission"), "{text}");
        assert!(text.contains("largest       dispatch=4x3x2 indirect_count=100000"), "{text}");
        assert!(text.contains("pipelines     2 distinct"), "{text}");
        assert!(text.contains("    #0 compute:aa(CS_Loop) draws=0 dispatches=2 loops=2"), "{text}");
        assert!(text.contains("    #1 mesh:bb(MS_x)+pixel:cc(PS_y) draws=1"), "{text}");
        assert!(text.contains("indirect count 100000"), "{text}");
        assert!(text.contains("last commands list0=[dispatch(2x1x1)] list1=[draw]"), "{text}");
    }

    #[test]
    fn breadcrumbs_name_the_command_in_flight_once_per_lane() {
        let lines = [
            "\x1b[33mWARN\x1b[0m victory_gpu::record::crumbs: breadcrumbs: the GPU is stuck in wanted=9263 lane=\"graphics\" in_flight=\"list #10 cmd 515 dispatch 8x8x1 compute:aa(CS_X) | list #10 cmd 517 dispatch 1x1x1 compute:bb(CS_Y)\" in_flight_total=2 last_finished=\"list #10 cmd 512 dispatch 4x4x1 compute:cc(CS_Z)\" next=\"list #11 cmd 3 begin_target\" never_started=1500",
            "WARN breadcrumbs: the GPU is stuck in wanted=9263 lane=\"graphics\" in_flight=\"\" in_flight_total=0 last_finished=\"none\" next=\"none\" never_started=0",
        ];
        let text = crumbs_in(lines.into_iter()).join("\n");
        assert!(text.contains("lane graphics value 9263: 2 in flight, 1500 never started"), "{text}");
        assert!(text.contains("    in flight     list #10 cmd 515 dispatch 8x8x1 compute:aa(CS_X)\n    in flight     list #10 cmd 517"), "{text}");
        assert!(text.contains("last finished list #10 cmd 512"), "{text}");
        assert!(text.contains("next          list #11 cmd 3 begin_target"), "{text}");
        assert_eq!(text.matches("breadcrumbs   lane").count(), 1, "{text}");
        assert!(crumbs_in(["nothing"].into_iter()).is_empty());
    }

    #[test]
    fn an_old_style_line_is_shown_whole() {
        let text = section("begin_target=1 list0=[draw] pipelines0=[0x0]").join("\n");
        assert!(text.contains("list0=[draw]"), "{text}");
    }
}
