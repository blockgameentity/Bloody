//! Gates, diagnosis and run-derived counts of a report. Moved out of `report.rs`.


use crate::report::{Report, presented_in, strip_ansi};
use crate::report_text::status_name;

impl Report {
    /// The gates `--assert-picture`, `--fail-on-vuid` and `--min-frames` put
    /// on this run, and whether it passed them.
    ///
    /// A measurement a run cannot fail is a measurement nobody acts on: this is
    /// the bring-up goal — a picture that is not one flat colour — as a verdict
    /// rather than a line a reader has to interpret.
    pub fn gates(&self, options: &crate::cli::Options) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(want) = options.assert_picture.as_deref() {
            let (ok, what) = match (want.trim(), &self.picture) {
                ("drawn", Some(p)) => (
                    p.drawn(),
                    format!(
                        "{} colours{}",
                        p.colours,
                        if p.two_colour() {
                            " — excluded: 2-colour placeholder, need >= 3"
                        } else {
                            ""
                        }
                    ),
                ),
                ("not-blank", Some(p)) => (!p.blank(), format!("{} colours", p.colours)),
                (spec, Some(p)) if spec.starts_with("min:") => {
                    match spec["min:".len()..].parse::<usize>() {
                        Ok(min) => (
                            p.colours >= min,
                            format!("{} colours (need >= {min})", p.colours),
                        ),
                        Err(_) => (false, format!("invalid --assert-picture spec {spec:?}")),
                    }
                }
                (_, Some(p)) => (p.drawn(), format!("{want}: {} colours", p.colours)),
                (_, None) => (false, "no picture was captured".to_owned()),
            };
            out.push(format!(
                "gate          --assert-picture {want}: {} ({what})",
                if ok { "PASSED" } else { "FAILED" }
            ));
        }
        if options.fail_on_vuid {
            let vuids = self.validation_errors();
            out.push(format!(
                "gate          --fail-on-vuid: {} ({vuids} validation error line(s))",
                if vuids == 0 { "PASSED" } else { "FAILED" }
            ));
        }
        if let Some(min) = options.min_frames {
            // The presented frames come from the run's own `frame presented`
            // lines, not the timing timeline (which a run stopped by the stall
            // timer never closes).
            let presented = self.presented();
            out.push(format!(
                "gate          --min-frames {min}: {} ({presented} presented)",
                if presented >= min {
                    "PASSED"
                } else {
                    "INCONCLUSIVE"
                }
            ));
        }
        out
    }

    /// Whether every gate this run was given passed.
    pub fn gates_passed(&self, options: &crate::cli::Options) -> bool {
        self.gates(options)
            .iter()
            .all(|line| line.contains("PASSED"))
    }

    /// The milestone's VUID answer, by the same rule as
    /// [`validation_errors`]: a `VUID-` mention is a reference, not an error.
    /// The known-gap warning ("every VUID-... is expected") used to make this
    /// read `yes` on a run with no validation error at all.
    pub(crate) fn first_validation_error(&self) -> String {
        if self.vuids.total_errors > 0
            || self
                .tail
                .iter()
                .any(|line| strip_ansi(line).contains("Validation Error"))
        {
            return "yes".to_owned();
        }
        "never".to_owned()
    }

    /// The first line of the run that contains `needle`, not `without`, and not
    /// `and_not`, as the frame it names or `yes`/`never`.
    ///
    /// The three numbers a bring-up is argued with -- when the first draw
    /// issued, when a picture first landed, when a VUID first appeared -- are
    /// all "the first line matching this", and a reader counting them out of a
    /// 4000-line tail is the person this line exists for.
    pub fn first_of(&self, needle: &str, without: &str, and_not: &str) -> String {
        for line in &self.tail {
            let line = strip_ansi(line);
            if !line.contains(needle)
                || (!without.is_empty() && line.contains(without))
                || (!and_not.is_empty() && line.contains(and_not))
            {
                continue;
            }
            if let Some(at) = line.find("frame=") {
                let digits: String = line[at + 6..]
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                if !digits.is_empty() {
                    return format!("frame {digits}");
                }
            }
            return "yes".to_owned();
        }
        "never".to_owned()
    }
    /// How many frames the run presented, from its own `frame presented`
    /// lines: takes the highest `frame=<N>` reported (since the log line is
    /// throttled to 1/s), falling back to the count of matching lines.
    pub fn presented(&self) -> u64 {
        presented_in(self.tail.iter().map(String::as_str)).max(self.presented_log)
    }
}


impl Report {
    /// Highest `pipelines=<N>` reported by `victory_gpu::pipeline::vulkan`.
    pub fn pipelines_built(&self) -> u64 {
        // The child's own count is exact; the log's is a power of two or less.
        if let Some(pipelines) = &self.pipelines {
            return pipelines.made();
        }
        let mut max_p = 0u64;
        for raw in &self.tail {
            let line = strip_ansi(raw);
            if !line.contains("a title pipeline is now a Vulkan pipeline") {
                continue;
            }
            if let Some((_, rest)) = line.split_once("pipelines=") {
                let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                if let Ok(n) = digits.parse::<u64>() {
                    max_p = max_p.max(n);
                }
            }
        }
        max_p
    }

    /// Count of shader translation refusals (`not translated:` or `no Vulkan pipeline`).
    pub fn shader_refusals(&self) -> u64 {
        self.tail
            .iter()
            .filter(|raw| {
                let line = strip_ansi(raw);
                line.contains("not translated:") || line.contains("no Vulkan pipeline for a title")
            })
            .count() as u64
    }

    /// Count of GPU readback timeouts (`the readback's submission has not finished`).
    pub fn readback_timeouts(&self) -> u64 {
        self.tail
            .iter()
            .filter(|raw| strip_ansi(raw).contains("the readback's submission has not finished"))
            .count() as u64
    }

    /// The validation layer's error lines in this run's output: one per VUID a
    /// run reintroduced, which is what `--fail-on-vuid` is for.
    ///
    /// Only `Validation Error` counts. Every `VUID-` mention is a *reference* --
    /// the driver's own "this adapter does not offer VK_EXT_buffer_device_address
    /// ... every VUID-VkShaderModuleCreateInfo-pCode-08742 is expected" is a
    /// warning about a known gap, and counting it made this gate fail on a run
    /// with no validation error at all. Measured: `--fail-on-vuid` said
    /// `FAILED (1 validation error line(s))` on a clean run before this.
    pub fn validation_errors(&self) -> usize {
        let tail_count = self
            .tail
            .iter()
            .filter(|l| strip_ansi(l).contains("Validation Error"))
            .count();
        self.vuids.total_errors.max(tail_count)
    }

    pub fn diagnosis(&self) -> Vec<String> {
        let all = strip_ansi(&self.tail.iter().cloned().collect::<Vec<_>>().join("\n"));
        let mut out = Vec::new();
        if let Some(site) = all.lines().find_map(|l| {
            l.split_once("unhandled exception ")
                .map(|(_, rest)| rest.to_owned())
        }) {
            out.push(format!("fault at      {site}"));
        }
        if all.contains("0xc00000fd") {
            out.push(
                "hint          stack overflow: an unbounded recursion, not a bad pointer -- \
                 the frames above repeat, or a traced import recursed into itself"
                    .to_owned(),
            );
            out.push(
                "hint          if this build has VICTORY_TRACE_CALLS=1 set, re-run it with \
                 `VICTORY_TRACE_CALLS=0`: the trampoline is in every import's path"
                    .to_owned(),
            );
        }
        if all.contains("(read 0x0)") {
            out.push(
                "hint          a read at address 0: the callee dereferenced a null it was \
                 handed. The trace's argument column names which one"
                    .to_owned(),
            );
        }
        if all.contains("the readback's submission has not finished") {
            out.push(
                "hint          readback timed out: the GPU queue hung on an earlier draw; \
                 check for null PhysicalStorageBuffer dereferences or infinite shader loops"
                    .to_owned(),
            );
        }
        if all.contains("0x80000003") {
            out.push(
                "hint          an int3: the title's own __debugbreak. Its assert condition is \
                 what to find, not the break at this pc"
                    .to_owned(),
            );
        }
        if all.contains("unimplemented import") {
            out.push(
                "hint          an unimplemented import was called: that name is the work to do"
                    .to_owned(),
            );
        }
        if let Some(code) = all.lines().find_map(|l| {
            l.split_once("the title called _exit code=")
                .and_then(|(_, rest)| rest.trim().parse::<i64>().ok())
        }) {
            let status = code as u32;
            out.push(format!(
                "hint          the title exited deliberately with {status:#010x} ({}), \
                 not a fault",
                status_name(status)
            ));
        }
        if all.contains("(in ") {
            out.push(
                "hint          an export was resolved for a frame: that name is where to look"
                    .to_owned(),
            );
        }
        if let Some(signal) = self.signal
            && (signal == 9 || signal == 15)
        {
            out.push(format!(
                "hint          signal {signal}: the harness stopped it (stall or timeout), \
                 so the exit is not the title's own"
            ));
        }
        out
    }
}
