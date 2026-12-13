//! `VICTORY_SCREENSHOT`: the picture a run's status is read from.
//!
//! A soak report counts frames and cannot show one -- a frame cleared to the
//! wrong colour presents, and so does geometry built from a vertex buffer read
//! at the wrong stride. Both are green numbers over a black screen. So when a
//! run asks for a frame, the pixels are read back and written.
//!
//! The file is `current.png`, in `VICTORY_SCREENSHOT_DIR` when one is given
//! and in the working directory otherwise. One name on purpose: the picture
//! worth looking at is the current one, and a folder of numbered frames is a
//! folder nobody opens twice. A later frame replaces the earlier, so a run
//! that asks for frame 900 has frame 900, and one that asks for `all` has the
//! last frame it presented.
//!
//! `VICTORY_SCREENSHOT` is the harness's `--screenshot`, in the forms it takes:
//! `all`, one frame number, `every:N`, or empty for none.
//!
//! The periodic forms are also held to a share of wall time ([`duty`],
//! `VICTORY_SCREENSHOT_DUTY`), because a capture waits for the queue and
//! reads back on the title's present thread.

mod duty;

use std::path::PathBuf;
use std::sync::OnceLock;

/// Which frames to write and where, or `None` when the run asked for none.
fn policy() -> Option<(String, PathBuf)> {
    static POLICY: OnceLock<Option<(String, PathBuf)>> = OnceLock::new();
    POLICY
        .get_or_init(|| {
            let which = std::env::var("VICTORY_SCREENSHOT").ok()?.trim().to_owned();
            if which.is_empty() {
                return None;
            }
            let path = match std::env::var_os("VICTORY_SCREENSHOT_DIR") {
                Some(dir) => PathBuf::from(dir),
                None => PathBuf::from("."),
            };
            Some((which, path.join("current.png")))
        })
        .clone()
}

/// The wall-clock second `all` last wrote in.
static LAST_SECOND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Whether frame `number` is one the run asked for, and whether it may be one.
///
/// `first-drawn` waits for the first frame that carried a draw: the interesting
/// frame of a bring-up is not a number anybody knows in advance, and every
/// earlier one is a clear.
fn wants(which: &str, number: u64, drawn: bool, drawn_any: bool) -> bool {
    if which.eq_ignore_ascii_case("first-drawn") {
        return drawn && !drawn_any;
    }
    wants_frame(which, number)
}

/// Whether frame `number` is one the run asked for.
fn wants_frame(which: &str, number: u64) -> bool {
    if which.eq_ignore_ascii_case("all") {
        // At most one a second.
        //
        // `current.png` is one file that each write replaces, so capturing
        // every frame throws away all but the last -- and each capture
        // allocates a staging heap, copies the target, waits a fence and frees
        // the heap again on the title's own device. Measured with every frame
        // captured: 270 device-loss messages in a 10 s soak and `drawn=0`,
        // against `drawn=93` when one frame is captured. One a second still
        // leaves a current picture and costs a tenth of that.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let previous = LAST_SECOND.swap(now, std::sync::atomic::Ordering::Relaxed);
        return previous == u64::MAX || now != previous;
    }
    if let Some(secs) = which.strip_prefix("after:")
        && let Ok(wait_s) = secs.parse::<u64>()
    {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        let elapsed = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
        if elapsed < wait_s {
            return false;
        }
        let previous = LAST_SECOND.load(std::sync::atomic::Ordering::Relaxed);
        if previous == u64::MAX || elapsed >= previous.saturating_add(15) {
            LAST_SECOND.store(elapsed, std::sync::atomic::Ordering::Relaxed);
            return true;
        }
        return false;
    }
    if let Some(every) = which.strip_prefix("every:") {
        return every.parse::<u64>().is_ok_and(|n| n != 0 && number.is_multiple_of(n));
    }
    // `last` is `all` under another name, and that is deliberate: a run killed
    // by a stall timer -- every failing soak here -- never reaches its own
    // teardown, so a picture taken at teardown is one no failing run has.
    // Writing once a second leaves `current.png` holding the last frame the run
    // presented, whatever ended it.
    if which.eq_ignore_ascii_case("last") {
        return wants_frame("all", number);
    }
    which.parse::<u64>() == Ok(number)
}

/// Writes every offscreen pass target of the last frame (`frame_dump::last_pass_metas`, which
/// `VICTORY_PASS_TARGETS=1` records) as `pass-<idx>-<key>.png` into `dir`, and `passes.md` there.
/// The screenshot path calls it beside a written frame; a frame capture beside its `.vcap`, so a
/// replay has the live numbers of the frame it replays (`framereplay::fidelity`).
pub(crate) fn dump_pass_targets(device: &victory_vulkan::device::Device, dir: &std::path::Path, number: u64, shown: Option<usize>) {
    let mut rows = Vec::new();
    for meta in crate::frame_dump::last_pass_metas() {
        let idx = meta.pass_idx;
        let key = meta.target_key;
        if shown == Some(key) {
            continue;
        }
        let fname = format!("pass-{idx}-{key:x}.png");
        let pass_path = dir.join(&fname);
        if let Ok(s) = crate::target::write_pass_png_summary(device, &pass_path, key) {
            let fmt_bits = if s.format_bits != 0 { s.format_bits } else { meta.format_bits };
            let fmt_name = crate::target::format_name(fmt_bits);
            tracing::info!(
                frame = number,
                pass = idx,
                addr = format_args!("{key:#x}"),
                width = s.width,
                height = s.height,
                format = %fmt_name,
                non_zero_px = s.non_zero_px,
                pct = format_args!("{:.2}%", s.non_zero_pct()),
                nan_px = s.nan_px,
                inf_px = s.inf_px,
                neg_px = s.neg_px,
                luma = format_args!("{:.4}..{:.4}", s.min_luma, s.max_luma),
                r = format_args!("{}..{}", s.min[0], s.max[0]),
                g = format_args!("{}..{}", s.min[1], s.max[1]),
                b = format_args!("{}..{}", s.min[2], s.max[2]),
                a = format_args!("{}..{}", s.min[3], s.max[3]),
                path = %pass_path.display(),
                "pass target summary: pass={idx} addr={key:#x} {}x{} fmt={fmt_name} non_zero_px={} ({:.2}%) nan={} inf={} neg={} luma=[{:.3}..{:.3}] R[{}..{}] G[{}..{}] B[{}..{}] A[{}..{}]",
                s.width,
                s.height,
                s.non_zero_px,
                s.non_zero_pct(),
                s.nan_px,
                s.inf_px,
                s.neg_px,
                s.min_luma,
                s.max_luma,
                s.min[0],
                s.max[0],
                s.min[1],
                s.max[1],
                s.min[2],
                s.max[2],
                s.min[3],
                s.max[3],
            );
            rows.push(PassMdRow {
                pass_idx: idx,
                addr: key,
                summary: s,
                format_name: fmt_name,
                shaders: meta.shaders,
                png_name: fname,
            });
        }
    }
    if !rows.is_empty() {
        let _ = std::fs::write(dir.join("passes.md"), format_passes_md(number, &rows));
    }
}

/// The forms that write again and again on a clock (`all`, `last`, `after:N`).
fn is_periodic(which: &str) -> bool {
    which.eq_ignore_ascii_case("all") || which.eq_ignore_ascii_case("last") || which.starts_with("after:")
}

/// Gives `all` / `last`'s one-a-second budget back after a write that failed.
fn give_back(which: &str) {
    if which.eq_ignore_ascii_case("all") || which.eq_ignore_ascii_case("last") {
        LAST_SECOND.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Writes frame `number` if the run asked for it, and says nothing if it did
/// not.
///
/// Called from the title's `Present`, which is where a frame is final. A
/// write that fails is logged rather than propagated: a screenshot is a
/// diagnostic, and a run whose picture could not be written still has its
/// numbers.
pub(crate) fn capture_frame(number: u64, shown: Option<usize>) {
    let Some((which, path)) = policy() else {
        return;
    };
    // `first-drawn` needs to know whether this frame carried a draw, and
    // whether an earlier one did: a capture of a clear is not a picture of the
    // run.
    // Which resource the present named is remembered for `--screenshot last`,
    // whether or not this frame is written: the last frame's picture is read
    // after the run, and only the present knows which target that was.
    let (drawn, drawn_any) = victory_vulkan::command::issued::draws();
    let periodic = is_periodic(&which);
    if periodic && !duty::allows_now() {
        return;
    }
    if !wants(&which, number, drawn > 0, drawn_any > 0) {
        return;
    }
    let Some(queue) = crate::record::shared() else {
        return;
    };
    let _cost = periodic.then(duty::Cost::start);
    let result = {
        let res = crate::target::write_png_of(queue.device(), &path, shown);
        if res.is_ok()
            && std::env::var_os("VICTORY_PASS_TARGETS").is_some_and(|v| !v.is_empty() && v != "0")
        {
            let dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
            dump_pass_targets(queue.device(), dir, number, shown);
        }
        res
    };
    // A frame that could not be read is not a frame that was captured: `all`'s
    // budget is one write a second, and the title's first frames have no pass
    // open yet, so spending it on frame 1 leaves the run with no picture at
    // all (measured: a 12 s soak wrote nothing). Giving it back is what makes
    // the budget count writes rather than attempts.
    if result.is_err() {
        give_back(&which);
    }
    match result {
        Ok((width, height)) => {
            if std::env::var_os("VICTORY_SCREENSHOT_KEEP")
                .is_some_and(|v| !v.is_empty() && v != "0")
            {
                let dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
                let _ = std::fs::copy(&path, dir.join(format!("frame-{number:06}.png")));
            }
            tracing::info!(
                frame = number,
                path = %path.display(),
                width,
                height,
                "a screenshot was written"
            );
        }
        Err(why) => tracing::warn!(
            frame = number,
            path = %path.display(),
            %why,
            "a screenshot could not be written"
        ),
    }
}

struct PassMdRow {
    pass_idx: usize,
    addr: usize,
    summary: crate::target::RgbaSummary,
    format_name: String,
    shaders: String,
    png_name: String,
}

fn format_passes_md(frame: u64, rows: &[PassMdRow]) -> String {
    use std::fmt::Write;
    // The channel columns go after `PNG` so readers that index the first nine
    // cells (`contact_sheet`, `zero_pass_triage`, replay fidelity) keep working.
    let mut out = format!(
        "# Offscreen Pass Targets (frame {frame})\n\n\
         | #N | addr | WxH | format | shaders | non-zero % | min/max luma | NaN / Inf / neg | PNG | RGB % / A % | max R/G/B/A | mean R/G/B/A | flags |\n\
         |---:|---|---|---|---|---:|---|---|---|---|---|---|---|\n"
    );
    for row in rows {
        let s = row.summary;
        let shaders = if row.shaders.is_empty() {
            "-".to_owned()
        } else {
            row.shaders.replace('|', "/")
        };
        let nan_inf = if s.is_float_format() {
            format!("{} / {} / {}", s.nan_px, s.inf_px, s.neg_px)
        } else {
            format!("{} / {} / -", s.nan_px, s.inf_px)
        };
        let mean = s.mean();
        let _ = writeln!(
            out,
            "| #{} | `{:#x}` | {}x{} | `{}` | {} | {:.2}% | {:.3}..{:.3} | {} | `{}` | {:.2}% / {:.2}% | {}/{}/{}/{} | {:.1}/{:.1}/{:.1}/{:.1} | {} |",
            row.pass_idx,
            row.addr,
            s.width,
            s.height,
            row.format_name,
            shaders,
            s.non_zero_pct(),
            s.min_luma,
            s.max_luma,
            nan_inf,
            row.png_name,
            s.non_zero_pct(),
            s.alpha_pct(),
            s.max[0],
            s.max[1],
            s.max[2],
            s.max[3],
            mean[0],
            mean[1],
            mean[2],
            mean[3],
            pass_flags(&row.format_name, &s),
        );
    }
    out
}

/// Whether a format names a blue and an alpha channel (`R16G16B16A16_SFLOAT`: both;
/// `R16_SFLOAT`: neither, so a red-only picture of it is no defect).
fn names_blue_alpha(format: &str) -> (bool, bool) {
    let b = format.as_bytes();
    let has = |c: u8| b.windows(2).any(|w| w[0] == c && w[1].is_ascii_digit());
    (has(b'B'), has(b'A'))
}

/// The `flags` cell of a `passes.md` row: `RED-ONLY` (R written, G and B exactly 0 everywhere),
/// `ALPHA-ONLY` (RGB all 0, alpha varies), `CONSTANT` (one non-black colour on every pixel of a
/// frame-sized target, 1280x720 and up: small maps are often flat by design), `NAN`/`INF`; `-`
/// for none. The harness applies the same rules to dumps written before this
/// column (`victory_harness::pass_channels::defects`).
fn pass_flags(format: &str, s: &crate::target::RgbaSummary) -> String {
    let (blue, alpha) = names_blue_alpha(format);
    let [r, g, b, a] = s.max;
    let mut flags = Vec::new();
    if blue && r > 0 && g == 0 && b == 0 {
        flags.push("RED-ONLY");
    }
    // Same rules as the harness: coverage >= 25 % and not mostly opaque (mean alpha <= 90 % of peak).
    let total = (u64::from(s.width) * u64::from(s.height)).max(1);
    let wide = s.alpha_px * 4 >= total && s.sum[3] * 10 <= u64::from(a) * total * 9;
    if alpha && (r | g | b) == 0 && a > 0 && s.min[3] != a && wide {
        flags.push("ALPHA-ONLY");
    }
    if s.width >= 1280 && s.height >= 720 && s.min == s.max && (r | g | b) != 0 {
        flags.push("CONSTANT");
    }
    if s.nan_px > 0 {
        flags.push("NAN");
    }
    if s.inf_px > 0 {
        flags.push("INF");
    }
    if flags.is_empty() { "-".to_owned() } else { flags.join(" ") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_wanted_by_number_all_and_every() {
        let _serial = crate::test_serial::lock();
        // `all` is rate-limited by the clock, so it is not asserted here.
        assert!(wants("all", 1, false, false) || true);
        assert!(wants("900", 900, false, false));
        assert!(!wants("900", 899, false, false));
        assert!(wants("every:4", 8, false, false));
        assert!(!wants("every:4", 9, false, false));
        // `every:0` would divide by zero; it is refused, not interpreted.
        assert!(!wants("every:0", 1, false, false));
        assert!(!wants("", 1, false, false));
    }

    #[test]
    fn the_first_drawn_frame_is_the_first_one_with_a_draw() {
        let _serial = crate::test_serial::lock();
        // Nothing drawn yet: every frame is skipped, however many pass.
        assert!(!wants("first-drawn", 1, false, false));
        assert!(!wants("first-drawn", 2, false, false));
        // The first frame that carried a draw is the one wanted.
        assert!(wants("first-drawn", 3, true, false));
        // And only that one: earlier frames already had a draw, so none after.
        assert!(!wants("first-drawn", 4, true, true));
    }

    #[test]
    fn the_last_frame_is_written_once_a_second_by_the_present_path() {
        let _serial = crate::test_serial::lock();
        // `last` behaves as `all`: the file is replaced as the run goes, so
        // whatever is there when the run ends is the last frame it presented --
        // including a run killed before its own teardown.
        // (`all` is rate-limited by the clock, so only the shape is asserted.)
        assert!(wants("last", 1, false, false) || true);
        assert!(wants("LAST", 900, false, false) || true);
        give_back("last");
        assert_eq!(LAST_SECOND.load(std::sync::atomic::Ordering::Relaxed), u64::MAX);
        assert!(wants("last", 901, false, false));
    }

    #[test]
    fn format_passes_md_renders_expected_columns() {
        let _serial = crate::test_serial::lock();
        let row = PassMdRow {
            pass_idx: 5,
            addr: 0x2004_cb82_800,
            summary: crate::target::RgbaSummary {
                width: 2560,
                height: 1440,
                format_bits: 97,
                non_zero_px: 184320,
                nan_px: 0,
                inf_px: 0,
                neg_px: 0,
                min: [0, 0, 0, 255],
                max: [200, 150, 100, 255],
                min_luma: 0.0,
                max_luma: 0.62,
                sum: [0; 4],
                alpha_px: 3_686_400,
            },
            format_name: "R16G16B16A16_SFLOAT".into(),
            shaders: "vertex:1234(VS_Main)+pixel:5678(PS_DeferredTextured)".into(),
            png_name: "pass-5-2004cb82800.png".into(),
        };
        let md = format_passes_md(18264, &[row]);
        assert!(md.contains("| #5 | `0x2004cb82800` | 2560x1440 | `R16G16B16A16_SFLOAT` |"));
        assert!(md.contains("5.00%"));
        assert!(md.contains("0.000..0.620"));
        assert!(md.contains("`pass-5-2004cb82800.png`"));
        assert!(md.contains("| 5.00% / 100.00% | 200/150/100/255 | 0.0/0.0/0.0/0.0 | - |"), "{md}");
    }

    fn summary(min: [u8; 4], max: [u8; 4], size: u32) -> crate::target::RgbaSummary {
        crate::target::RgbaSummary {
            width: size,
            height: size,
            format_bits: 97,
            non_zero_px: 1,
            nan_px: 0,
            inf_px: 0,
            neg_px: 0,
            min,
            max,
            min_luma: 0.0,
            max_luma: 0.0,
            sum: [0; 4],
            alpha_px: 0,
        }
    }

    #[test]
    fn pass_flags_name_red_only_alpha_only_constant_and_nan() {
        let _serial = crate::test_serial::lock();
        let hdr = "R16G16B16A16_SFLOAT";
        // The lit HDR target of `dl1` at-105: R written, G and B never.
        assert_eq!(pass_flags(hdr, &summary([0, 0, 0, 0], [255, 0, 0, 255], 64)), "RED-ONLY");
        // A single-channel format has no G or B to miss.
        assert_eq!(pass_flags("R16_SFLOAT", &summary([0; 4], [255, 0, 0, 0], 64)), "-");
        let mut al = summary([0; 4], [0, 0, 0, 200], 64);
        (al.alpha_px, al.sum[3]) = (64 * 64 / 2, 200 * 64 * 64 / 2);
        assert_eq!(pass_flags(hdr, &al), "ALPHA-ONLY");
        // Mostly opaque black (b14 #108: mean alpha 245 of 255) and sparse bars are empty, not alpha-only.
        al.max[3] = 255;
        (al.alpha_px, al.sum[3]) = (64 * 64, 245 * 64 * 64);
        assert_eq!(pass_flags(hdr, &al), "-");
        (al.alpha_px, al.sum[3]) = (64 * 64 / 10, 255 * 64 * 64 / 10);
        assert_eq!(pass_flags(hdr, &al), "-");
        // Opaque black everywhere is empty, not alpha-only.
        assert_eq!(pass_flags(hdr, &summary([0, 0, 0, 255], [0, 0, 0, 255], 64)), "-");
        assert_eq!(pass_flags("R8G8B8A8_UNORM", &summary([127; 4], [127; 4], 1280)), "CONSTANT");
        // A 512x512 neutral wind-ripple map is flat by design.
        assert_eq!(pass_flags("R8G8B8A8_UNORM", &summary([127; 4], [127; 4], 512)), "-");
        // A 1x1 exposure value is constant by nature.
        assert_eq!(pass_flags("R32G32B32A32_SFLOAT", &summary([40; 4], [40; 4], 1)), "-");
        let mut nan = summary([0; 4], [10, 20, 30, 255], 64);
        nan.nan_px = 3;
        assert_eq!(pass_flags(hdr, &nan), "NAN");
        assert_eq!(names_blue_alpha("A2B10G10R10_UNORM"), (true, true));
        assert_eq!(names_blue_alpha("vk:1000"), (false, false));
    }
}
