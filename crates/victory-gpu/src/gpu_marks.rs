//! `VICTORY_GPU_MARKS=1`: every GPU timestamp of the run beside the counters (`gpu-marks-<run>.tsv`), to be joined with
//! hardware counters sampled at the same time (`scripts/gpu-counters`). `M <ns> <label>` is one mark: the GPU finished
//! everything before it at `<ns>` and `<label>` (hex) is what runs next; `L <label> <text>` names a label once. ~1 MB/s.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::OnceLock;

use parking_lot::Mutex;

struct Sink {
    file: std::io::BufWriter<std::fs::File>,
    named: HashSet<u64>,
    line: String,
}

fn sink() -> Option<&'static Mutex<Sink>> {
    static SINK: OnceLock<Option<Mutex<Sink>>> = OnceLock::new();
    SINK.get_or_init(|| {
        std::env::var_os("VICTORY_GPU_MARKS").filter(|v| v == "1" || v == "kinds")?;
        let counters = std::path::PathBuf::from(std::env::var_os("VICTORY_COUNTERS")?);
        let path = crate::gpu_time_all::beside(&counters, "gpu-marks");
        let file = std::fs::File::create(&path).inspect_err(|why| tracing::warn!(%why, ?path, "gpu marks: no file")).ok()?;
        Some(Mutex::new(Sink { file: std::io::BufWriter::with_capacity(1 << 20, file), named: HashSet::new(), line: String::new() }))
    })
    .as_ref()
}

/// Whether marks are written.
pub(crate) fn enabled() -> bool {
    sink().is_some()
}

/// Writes one command buffer's marks: `(GPU nanoseconds, label)`, in order. `name` writes a label's text.
pub(crate) fn write(marks: impl Iterator<Item = (u64, u64)>, name: impl Fn(&mut String, u64)) {
    let Some(sink) = sink() else { return };
    let mut guard = sink.lock();
    let Sink { file, named, line } = &mut *guard;
    line.clear();
    lines(line, named, marks, name);
    let _ = file.write_all(line.as_bytes());
}

fn lines(out: &mut String, named: &mut HashSet<u64>, marks: impl Iterator<Item = (u64, u64)>, name: impl Fn(&mut String, u64)) {
    for (ns, label) in marks {
        if named.insert(label) {
            let mut text = String::new();
            name(&mut text, label);
            let _ = writeln!(out, "L\t{label:x}\t{}", text.replace(['\t', '\n'], " "));
        }
        let _ = writeln!(out, "M\t{ns}\t{label:x}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_label_is_named_once_and_marks_keep_their_order() {
        let (mut out, mut named) = (String::new(), HashSet::new());
        lines(&mut out, &mut named, [(10, 0xab), (12, 0), (15, 0xab)].into_iter(), |s, l| {
            let _ = write!(s, "name\t{l}");
        });
        assert_eq!(out, "L\tab\tname 171\nM\t10\tab\nL\t0\tname 0\nM\t12\t0\nM\t15\tab\n");
    }
}
