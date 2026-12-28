//! The result table of `victory shader-stats`: one row per executable of a
//! pipeline the tool compiled, as `sass-stats.tsv` (what `victory-soak --tax`
//! reads back) and as a text table. Pure: no device, no files.
//!
//! A row joins three sides of one pipeline: the console program (`native_*`),
//! the SPIR-V we hand the driver (`spirv_*`), and what the driver made of it
//! (the [`Counters`] of its `VK_KHR_pipeline_executable_properties`
//! statistics). NVIDIA reports no instruction count; `sass_insts` is counted
//! from a text internal representation when the driver gave one
//! ([`count_sass_lines`], `sass_src` = `text`) and otherwise estimated as the
//! binary size over 16 bytes (Volta and later encode one instruction in 128
//! bits, padding included; `sass_src` = `est`).

use std::fmt::Write;

use super::summary::Counters;

/// Bytes one SASS instruction takes on Volta and later.
pub const SASS_INST_BYTES: u64 = 16;

/// First line of the file: the format's name and version.
pub const MAGIC: &str = "# victory shader-stats v1";

/// Column names, in file order. A reader finds columns by position and
/// tolerates a short row (missing = none).
pub const COLUMNS: [&str; 24] = [
    "pipeline", "kind", "name", "executable", "index", "stages", "subgroup", "native_insts", "native_bytes",
    "spirv_insts", "spirv_bytes", "regs", "binary_b", "sass_insts", "sass_src", "stack_b", "local_b", "scratch_b",
    "shared_b", "vgprs", "sgprs", "spilled_vgprs", "spilled_sgprs", "status",
];

/// One executable of one pipeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Row {
    /// The stage hashes joined by `+` (`3476ab1802095759`, `0eef6c95...+7638ef47...`):
    /// the key the soak's perf table uses.
    pub pipeline: String,
    /// `compute` or `graphics`.
    pub kind: String,
    /// The title's name for the shader(s), when the names table has one.
    pub name: String,
    /// The driver's name for the executable (`CS`, `FS`, ...); `-` for a row that holds only a status.
    pub executable: String,
    pub index: Option<u64>,
    /// `VkShaderStageFlags` of the executable, `+`-joined.
    pub stages: String,
    pub subgroup: Option<u64>,
    pub native_insts: Option<u64>,
    pub native_bytes: Option<u64>,
    pub spirv_insts: Option<u64>,
    pub spirv_bytes: Option<u64>,
    pub counters: Counters,
    /// Instructions of the compiled code (see the module docs for how).
    pub sass_insts: Option<u64>,
    /// `text` (counted from a representation), `est` (binary size / 16) or empty.
    pub sass_src: String,
    /// `ok`, or why the pipeline gave no statistics.
    pub status: String,
}

fn put(v: Option<u64>) -> String {
    v.map_or_else(|| "-".to_owned(), |v| v.to_string())
}

fn get(f: &[&str], at: usize) -> Option<u64> {
    f.get(at)?.parse().ok()
}

fn text(f: &[&str], at: usize) -> String {
    match f.get(at) {
        Some(&"-") | None => String::new(),
        Some(s) => (*s).to_owned(),
    }
}

/// A field with its separators removed: a name or a reason never splits a row.
fn clean(s: &str) -> String {
    if s.is_empty() {
        return "-".to_owned();
    }
    s.chars().map(|c| if c == '\t' || c == '\n' || c == '\r' { ' ' } else { c }).collect()
}

impl Row {
    /// The estimate or count of instructions, `binary_b / 16` when no text said.
    pub fn with_instruction_estimate(mut self) -> Self {
        if self.sass_insts.is_none()
            && let Some(b) = self.counters.binary
        {
            self.sass_insts = Some(b.div_ceil(SASS_INST_BYTES));
            self.sass_src = "est".to_owned();
        }
        self
    }

    /// Console instructions to SASS instructions (`None` without both).
    pub fn sass_per_native(&self) -> Option<f64> {
        let (s, n) = (self.sass_insts?, self.native_insts?);
        (n > 0).then_some(s as f64 / n as f64)
    }

    /// Whether the driver reports local memory or a stack for this executable
    /// (a spill is not proven by that alone).
    pub fn local_traffic(&self) -> bool {
        self.counters.local.max(self.counters.scratch).max(self.counters.stack) > Some(0)
    }

    pub fn to_line(&self) -> String {
        let c = &self.counters;
        let f = [
            clean(&self.pipeline),
            clean(&self.kind),
            clean(&self.name),
            clean(&self.executable),
            put(self.index),
            clean(&self.stages),
            put(self.subgroup),
            put(self.native_insts),
            put(self.native_bytes),
            put(self.spirv_insts),
            put(self.spirv_bytes),
            put(c.regs),
            put(c.binary),
            put(self.sass_insts),
            clean(&self.sass_src),
            put(c.stack),
            put(c.local),
            put(c.scratch),
            put(c.shared),
            put(c.vgprs),
            put(c.sgprs),
            put(c.spilled_vgprs),
            put(c.spilled_sgprs),
            clean(&self.status),
        ];
        f.join("\t")
    }

    pub fn from_line(line: &str) -> Option<Row> {
        let f: Vec<&str> = line.split('\t').collect();
        let pipeline = text(&f, 0);
        if pipeline.is_empty() || pipeline == COLUMNS[0] {
            return None;
        }
        Some(Row {
            pipeline,
            kind: text(&f, 1),
            name: text(&f, 2),
            executable: text(&f, 3),
            index: get(&f, 4),
            stages: text(&f, 5),
            subgroup: get(&f, 6),
            native_insts: get(&f, 7),
            native_bytes: get(&f, 8),
            spirv_insts: get(&f, 9),
            spirv_bytes: get(&f, 10),
            counters: Counters {
                regs: get(&f, 11),
                binary: get(&f, 12),
                stack: get(&f, 15),
                local: get(&f, 16),
                scratch: get(&f, 17),
                shared: get(&f, 18),
                vgprs: get(&f, 19),
                sgprs: get(&f, 20),
                spilled_vgprs: get(&f, 21),
                spilled_sgprs: get(&f, 22),
            },
            sass_insts: get(&f, 13),
            sass_src: text(&f, 14),
            status: text(&f, 23),
        })
    }
}

/// The whole file: magic, column names, one line per row.
pub fn render_tsv(rows: &[Row]) -> String {
    let mut out = format!("{MAGIC}\n{}\n", COLUMNS.join("\t"));
    for r in rows {
        out.push_str(&r.to_line());
        out.push('\n');
    }
    out
}

/// The rows of a file; comment lines, the column line and unreadable lines are skipped.
pub fn parse_tsv(text: &str) -> Vec<Row> {
    text.lines().filter(|l| !l.starts_with('#')).filter_map(Row::from_line).collect()
}

/// Lines of an nvdisasm-style listing that are instructions (`/*0010*/  MOV R1, ... ;`):
/// the offset comment opens the line and the encoding comments (`/* 0x... */`) do not count.
pub fn count_sass_lines(listing: &str) -> u64 {
    listing
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            let Some(rest) = t.strip_prefix("/*") else { return false };
            let Some((offset, after)) = rest.split_once("*/") else { return false };
            offset.len() == 4 && offset.chars().all(|c| c.is_ascii_hexdigit()) && !after.trim().is_empty()
        })
        .count() as u64
}

/// `3476ab1802095759` as is, a pair as `0eef6c95+7638ef47`.
fn short_key(key: &str) -> String {
    if key.contains('+') {
        key.split('+').map(|h| h.chars().take(8).collect::<String>()).collect::<Vec<_>>().join("+")
    } else {
        key.chars().take(17).collect()
    }
}

fn or_q(v: Option<u64>) -> String {
    v.map_or_else(|| "?".to_owned(), |v| v.to_string())
}

/// The rows as a text table, biggest SASS first, at most `top` of them (0 = all).
pub fn render_text(rows: &[Row], top: usize) -> String {
    let mut ranked: Vec<&Row> = rows.iter().collect();
    ranked.sort_by(|a, b| b.sass_insts.cmp(&a.sass_insts).then(a.pipeline.cmp(&b.pipeline)));
    if top > 0 {
        ranked.truncate(top);
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<18} {:<5} {:>8} {:>8} {:>8} {:>5} {:>6} {:>6} {:>6} {:>6} {:>5}  name",
        "pipeline", "exec", "native", "spirv", "sass", "x/nat", "regs", "binKB", "local", "shared", "stack"
    );
    for r in ranked {
        let c = &r.counters;
        let ratio = r.sass_per_native().map_or_else(|| "?".to_owned(), |x| format!("{x:.1}"));
        let src = if r.sass_src == "est" { "~" } else { "" };
        let status = if r.status == "ok" || r.status.is_empty() { String::new() } else { format!("  [{}]", r.status) };
        let _ = writeln!(
            out,
            "{:<18} {:<5} {:>8} {:>8} {:>8} {:>5} {:>6} {:>6} {:>6} {:>6} {:>5}  {}{status}",
            short_key(&r.pipeline),
            r.executable,
            or_q(r.native_insts),
            or_q(r.spirv_insts),
            format!("{src}{}", or_q(r.sass_insts)),
            ratio,
            or_q(c.regs),
            c.binary.map_or_else(|| "?".to_owned(), |b| b.div_ceil(1024).to_string()),
            or_q(c.local),
            or_q(c.shared),
            or_q(c.stack),
            r.name,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> Row {
        Row {
            pipeline: "3476ab1802095759".into(),
            kind: "compute".into(),
            name: "smh_sim_1:CS_X".into(),
            executable: "CS".into(),
            index: Some(0),
            stages: "COMPUTE".into(),
            subgroup: Some(32),
            native_insts: Some(1234),
            native_bytes: Some(9000),
            spirv_insts: Some(9876),
            spirv_bytes: Some(40000),
            counters: Counters { regs: Some(96), binary: Some(43008), local: Some(0), shared: Some(16), stack: Some(0), ..Counters::default() },
            status: "ok".into(),
            ..Row::default()
        }
        .with_instruction_estimate()
    }

    #[test]
    fn a_row_survives_the_file() {
        let r = row();
        assert_eq!(r.sass_insts, Some(2688));
        assert_eq!(r.sass_src, "est");
        let back = parse_tsv(&render_tsv(&[r.clone(), Row { pipeline: "a+b".into(), status: "refused:\tit\nfailed".into(), executable: String::new(), ..Row::default() }]));
        assert_eq!(back.len(), 2);
        assert_eq!(back[0], r);
        assert_eq!(back[1].pipeline, "a+b");
        assert_eq!(back[1].status, "refused: it failed");
        assert!(back[1].counters.regs.is_none() && back[1].executable.is_empty());
    }

    #[test]
    fn columns_and_lines_agree() {
        assert_eq!(row().to_line().split('\t').count(), COLUMNS.len());
        assert_eq!(render_tsv(&[]).lines().count(), 2);
    }

    #[test]
    fn short_and_foreign_lines_are_tolerated() {
        let text = format!("{MAGIC}\n{}\n# a comment\n\nabc\tcompute\nzzz\n", COLUMNS.join("\t"));
        let rows = parse_tsv(&text);
        assert_eq!(rows.iter().map(|r| r.pipeline.as_str()).collect::<Vec<_>>(), ["abc", "zzz"]);
        assert_eq!(rows[0].kind, "compute");
        assert_eq!(rows[1].counters, Counters::default());
    }

    #[test]
    fn a_written_instruction_count_is_kept_not_estimated() {
        let r = Row { sass_insts: Some(7), sass_src: "text".into(), counters: Counters { binary: Some(1600), ..Counters::default() }, pipeline: "a".into(), ..Row::default() }
            .with_instruction_estimate();
        assert_eq!((r.sass_insts, r.sass_src.as_str()), (Some(7), "text"));
    }

    #[test]
    fn counts_instruction_lines_of_a_listing() {
        let listing = "\
        .headerflags @\"EF_CUDA_SM89\"\n\
        //--------------------- .text.main ---------------------------\n\
        /*0000*/                   MOV R1, c[0x0][0x28] ;           /* 0x00000a0000017a02 */\n\
                                                                    /* 0x000fc40000000f00 */\n\
        /*0010*/                   S2R R0, SR_TID.X ;               /* 0x0000000000007919 */\n\
                                                                    /* 0x000e220000002100 */\n\
        /*0020*/                   EXIT ;                           /* 0x000000000000794d */\n\
        /*0030*/                   BRA 0x30;\n\
        /*zzzz*/ nonsense\n\
        /*0040*/\n";
        assert_eq!(count_sass_lines(listing), 4);
        assert_eq!(count_sass_lines("not sass"), 0);
    }

    #[test]
    fn the_text_table_ranks_by_sass_and_marks_estimates() {
        let small = Row { pipeline: "aaaa".into(), sass_insts: Some(10), sass_src: "text".into(), ..Row::default() };
        let mut bad = Row { pipeline: "bbbb".into(), status: "driver refused".into(), ..Row::default() };
        bad.sass_insts = None;
        let text = render_text(&[small, row(), bad], 2);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "header + top 2: {text}");
        assert!(lines[1].starts_with("3476ab1802095759") && lines[1].contains("~2688"), "{text}");
        assert!(lines[1].contains("2.2"), "ratio sass/native: {text}");
        assert!(lines[2].starts_with("aaaa"));
        assert!(render_text(&[row(), Row { pipeline: "q".into(), status: "no executables".into(), ..Row::default() }], 0).contains("[no executables]"));
    }

    #[test]
    fn local_traffic_needs_a_non_zero_counter() {
        assert!(!row().local_traffic());
        let mut r = row();
        r.counters.stack = Some(8);
        assert!(r.local_traffic());
    }
}
