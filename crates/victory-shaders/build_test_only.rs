// Shared by the translator fingerprints of `victory-shaders/build.rs` and `victory-gpu/build.rs`
// (`include!`d by both).

/// Files and directories of modules declared `#[cfg(test)]` (with an optional `#[path]`): they
/// never reach a shipped translator, so editing a test or an `archdiff` tool must not change the
/// fingerprint and force a re-warm of every cached translation.
fn test_only(path: &Path, out: &mut Vec<PathBuf>) {
    let Ok(text) = std::fs::read_to_string(path) else { return };
    let dir = path.parent().unwrap_or(Path::new("."));
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let child = if matches!(&*stem, "mod" | "lib" | "main") {
        dir.to_path_buf()
    } else {
        dir.join(&*stem)
    };
    let mut gated = false;
    let mut at = None::<String>;
    for line in text.lines().map(str::trim) {
        if line == "#[cfg(test)]" {
            gated = true;
            at = None;
            continue;
        }
        if !gated {
            continue;
        }
        if let Some(rest) = line.strip_prefix("#[path = \"") {
            at = rest.strip_suffix("\"]").map(str::to_owned);
            continue;
        }
        if line.starts_with("#[") || line.starts_with("//") {
            continue;
        }
        let decl = line.trim_start_matches("pub(crate) ").trim_start_matches("pub ");
        if let Some(name) = decl.strip_prefix("mod ").and_then(|n| n.strip_suffix(';')) {
            match &at {
                Some(p) => out.push(dir.join(p)),
                None => {
                    out.push(child.join(format!("{name}.rs")));
                    out.push(child.join(name));
                }
            }
        }
        gated = false;
        at = None;
    }
}
