//! `victory-soak --rereport DIR [--vs PREV]`: runs today's picture report code
//! (`lit-world` with the lit target's channel balance, `--dump-at` lines,
//! `picture checks`, `srv mapping`) on a previous `--out`, without a run. The
//! `delta lit` line compares with `PREV/report.json`, or with `DIR`'s own
//! `report.json` (what the report said then against what it says now).

use std::path::{Path, PathBuf};

use crate::lit_world::{self, LitWorld};

/// The newest `run-*.log` in `dir`.
pub(crate) fn newest_log(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("run-") && n.ends_with(".log")))
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
}

pub fn lines(dir: &Path, vs: Option<&Path>) -> Vec<String> {
    let mut out = vec![format!("rereport      {}", dir.display())];
    let lit = LitWorld::load(dir);
    match &lit {
        Some(l) => out.extend(l.lines()),
        None => out.push(format!("lit-world     no passes.md in {} (nor capture/, at-*/)", dir.display())),
    }
    let log = newest_log(dir);
    if let Some(times) = log.as_deref().and_then(crate::shader_times::Times::load) {
        out.extend(times.lines(5));
    }
    if let Some(file) = log.as_ref().and_then(|path| std::fs::File::open(path).ok()) {
        use std::io::BufRead;
        let lines = std::io::BufReader::new(file).lines().map_while(Result::ok);
        out.extend(crate::report::Refusals::parse(lines).lines());
    }
    match log.and_then(|log| crate::srv_mapping::SrvMapping::load(&log)) {
        Some(s) => out.extend(s.lines()),
        None => out.push("srv mapping   no `an SRV asks for a component mapping` line in the log".to_owned()),
    }
    let prev = vs.map_or_else(|| dir.join("report.json"), |p| if p.is_dir() { p.join("report.json") } else { p.to_path_buf() });
    // Old reports embedded the whole frame dump (b22d: 1.2 GB of json): never read those whole.
    let prev_text = std::fs::metadata(&prev).ok().filter(|m| m.len() <= 64 << 20).and_then(|_| std::fs::read_to_string(&prev).ok());
    if prev.is_file() && prev_text.is_none() {
        out.push(format!("rereport      {} is over 64 MiB (an old report with the frame dump embedded): not read", prev.display()));
    }
    if let (Some(l), Some(text)) = (&lit, prev_text)
        && let Some(line) = lit_world::vs_line(&text, l)
    {
        out.push(format!("{line}   (vs {})", prev.display()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rereads_a_previous_out_dir() {
        let dir = std::env::temp_dir().join(format!("rereport-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("passes.md"), include_str!("../fixtures/passes-wcap-10.md")).unwrap();
        let prev = format!("{{\"lit_world\":{}}}", LitWorld::parse(include_str!("../fixtures/passes-lw-on.md")).unwrap().json());
        std::fs::write(dir.join("report.json"), prev).unwrap();
        std::fs::write(dir.join("run-1-1.log"), "WARN no Vulkan pipeline for a title pipeline stages=[compute ff50dc44dd404070] why=invalid\nx INFO a: an SRV asks for a component mapping the view does not apply n=3 format=61 swizzle=ComponentMapping { r: R, g: R, b: R, a: ONE }\n").unwrap();
        let text = lines(&dir, None).join("\n");
        std::fs::remove_dir_all(&dir).ok();
        assert!(text.contains("lit-world: gbuffer 36%"), "{text}");
        assert!(text.contains("picture checks  first empty pass after content: #63"), "{text}");
        assert!(text.contains("srv mapping   3 SRVs"), "{text}");
        assert!(text.contains("refused     stages=[compute ff50dc44dd404070] why=invalid"), "{text}");
        assert!(text.contains("delta lit    : gbuffer 31% -> 36%"), "{text}");
    }
}
