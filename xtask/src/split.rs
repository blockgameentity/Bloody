//! The line cap (AGENTS.md): find the `.rs` files over it, and cut a file's
//! top-level items out one at a time until it is under.
//!
//! A *block* is a top-level item: the `#[attr]`/doc-comment run in front of it
//! and the item itself, found by brace depth from a column-0 keyword. `cut`
//! moves one block to `<file>_part<N>.rs` and leaves `mod <part>;` where it
//! was, which is the mechanical half of a split -- the new module still needs
//! its own `use` lines, and that is a human's one-line edit.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Subcommand;
use walkdir::WalkDir;

#[derive(Subcommand)]
pub enum Action {
    /// Every `.rs` file over the cap, largest first.
    List {
        /// The cap in lines (a `.rs` file's is 400; the gate's is 600).
        #[arg(long, default_value_t = 400)]
        cap: usize,
        /// Where to look.
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
    /// The top-level items of one file, with their line spans.
    Plan { file: PathBuf },
    /// Move block `block` of `file` to its own module.
    Cut {
        file: PathBuf,
        /// The block's index, as `plan` printed it.
        block: usize,
    },
}

const KEYWORDS: [&str; 14] = [
    "fn",
    "struct",
    "enum",
    "impl",
    "mod",
    "const",
    "static",
    "use",
    "type",
    "trait",
    "union",
    "macro_rules",
    "extern",
    "pub",
];

/// Whether `line` starts a top-level item: optionally `pub`, then a keyword.
fn starts_item(line: &str) -> bool {
    let mut rest = line.trim_start();
    if let Some(after) = rest.strip_prefix("pub") {
        rest = after.trim_start();
        // `pub(crate)`, `pub(super)`, `pub(in path)`.
        if let Some(after) = rest.strip_prefix('(')
            && let Some(close) = after.find(')')
        {
            rest = after[close + 1..].trim_start();
        }
    }
    for word in ["async", "unsafe", "default"] {
        if let Some(after) = rest.strip_prefix(word)
            && after.starts_with(char::is_whitespace)
        {
            rest = after.trim_start();
        }
    }
    if let Some(after) = rest.strip_prefix("extern")
        && let Some(open) = after.find('"')
        && let Some(close) = after[open + 1..].find('"')
    {
        rest = after[open + close + 2..].trim_start();
    }
    KEYWORDS.iter().any(|k| {
        rest == *k || rest.starts_with(&format!("{k} ")) || rest.starts_with(&format!("{k}("))
    })
}

/// Whether `line` decorates the item after it.
fn is_attribute(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("#[") || t.starts_with("///") || t.starts_with("//!") || t.starts_with("/**")
}

/// `(start, end, header)` per top-level item, 1-based and inclusive.
fn blocks(lines: &[&str]) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if !(is_attribute(lines[i]) || starts_item(lines[i])) {
            i += 1;
            continue;
        }
        let start = i;
        let mut depth = 0i32;
        let mut seen = false;
        let mut j = i;
        loop {
            if j >= lines.len() {
                j = lines.len().saturating_sub(1);
                break;
            }
            for ch in lines[j].chars() {
                match ch {
                    '{' => {
                        depth += 1;
                        seen = true;
                    }
                    '}' => depth -= 1,
                    _ => {}
                }
            }
            if seen && depth <= 0 {
                break;
            }
            if !seen && lines[j].trim_end().ends_with(';') {
                break;
            }
            j += 1;
        }
        let header = lines[start..=j]
            .iter()
            .find(|l| starts_item(l))
            .map(|l| l.trim().chars().take(90).collect())
            .unwrap_or_default();
        out.push((start + 1, j + 1, header));
        i = j + 1;
    }
    out
}

fn run_list(cap: usize, root: &Path) -> Result<()> {
    let mut rows: Vec<(usize, PathBuf)> = Vec::new();
    for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        if path.components().any(|c| {
            let s = c.as_os_str();
            s == ".git" || s == "target" || s == "node_modules"
        }) {
            continue;
        }
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let n = text.lines().count();
        if n > cap {
            rows.push((n, path.to_path_buf()));
        }
    }
    rows.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (n, path) in &rows {
        println!("{n:7}  {}", path.display());
    }
    println!("{} file(s) over {cap}", rows.len());
    Ok(())
}

fn run_plan(file: &Path) -> Result<()> {
    let text = fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    let lines: Vec<&str> = text.lines().collect();
    for (i, (s, e, header)) in blocks(&lines).iter().enumerate() {
        println!("{i:5}  {s:6}..{e:<6} {:6}  {header}", e - s + 1);
    }
    Ok(())
}

/// An inline module at module level: `(the `mod` line, its body, whether the
/// block carried `#[cfg(test)]`)`. `None` for anything else, which is then
/// cut whole.
fn inline_module(block: &[&str]) -> Option<(String, Vec<String>, bool)> {
    let open = block
        .iter()
        .position(|l| l.trim_start().starts_with("mod ") && l.trim_end().ends_with('{'))?;
    // The last line of a block this tool cut is its closing brace.
    let close = block.len() - 1;
    if block[close].trim() != "}" || close <= open {
        return None;
    }
    let gated = block[..open].iter().any(|l| l.trim() == "#[cfg(test)]");
    let body = block[open + 1..close]
        .iter()
        .map(|l| (*l).to_owned())
        .collect();
    Some((block[open].trim().to_owned(), body, gated))
}

fn run_cut(file: &Path, k: usize) -> Result<()> {
    let text = fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    let lines: Vec<&str> = text.lines().collect();
    let found = blocks(&lines);
    let Some(&(s, e, ref header)) = found.get(k) else {
        anyhow::bail!("{file:?} has {} block(s); no {k}", found.len());
    };
    let stem = file.with_extension("");
    // Where the part goes: a sibling for a plain block, and inside the
    // module's own directory for one that was `mod NAME { .. }`, because
    // that is where `mod NAME;` in this file looks.
    let block = &lines[s - 1..e];
    let inner = inline_module(block);
    let part = match &inner {
        // An inline module keeps its own name: `mod tests { .. }` in
        // `watch.rs` becomes `watch/tests.rs`, not `watch/tests/part12.rs`.
        Some((open, _, _)) => {
            let name = open
                .trim_start_matches("mod ")
                .trim_end_matches('{')
                .trim()
                .to_owned();
            stem.join(format!("{name}.rs"))
        }
        None => PathBuf::from(format!("{}_part{k}.rs", stem.display())),
    };
    if let Some(dir) = part.parent() {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    // A block that is an inline module (`mod tests { ... }`) becomes a file
    // at module level: the module's own line goes, its body comes out one
    // level shallower, and the last line -- the module's closing brace --
    // goes with it. Doing this here is what saves the hand edit (and the
    // orphaned brace) at every cut.
    let mut body = String::new();
    if let Some((open, body_lines, _gated)) = &inner {
        // The gate goes on the declaration in the parent, not here: a part
        // that was already `#[cfg(test)] mod tests` keeps its own body as it
        // was, minus one level of indentation.
        let _ = open;
        let mut first = true;
        for line in body_lines {
            let line = line.strip_prefix("    ").unwrap_or(line);
            // The inline module's own `use super::*;`, if it has one, is the
            // header already; a second would be a duplicate diagnostic.
            if first && line.trim() == "use super::*;" {
                first = false;
                body.push_str(line);
                body.push('\n');
                continue;
            }
            if first {
                body.push_str("use super::*;\n\n");
                first = false;
            }
            body.push_str(line);
            body.push('\n');
        }
        if first {
            body.push_str("use super::*;\n");
        }
    } else {
        body.push_str(&block.join("\n"));
        body.push('\n');
    }
    fs::write(&part, body).with_context(|| format!("writing {}", part.display()))?;
    let name = part
        .file_stem()
        .and_then(|n| n.to_str())
        .context("a name")?;
    let mut rest: Vec<&str> = lines[..s - 1].to_vec();
    // The declaration names the module the way this file can see it: the
    // inline module's own name (`mod tests;`, which finds `<name>/partK.rs`
    // under the directory Rust looks in), or the part's file name. An inline
    // module that carried `#[cfg(test)]` keeps that gate.
    let declaration = match &inner {
        Some((_, _, gated)) => {
            // The part sits at `<module>/partK.rs`, which `mod <module>;`
            // finds only through `<module>/mod.rs` or `<module>.rs`. The
            // tool writes the file; the declaration names it directly, and
            // the caller keeps the module's own name as the directory.
            // `#[path]` is relative to this file's directory, so the part's
            // own path below it is what goes in.
            let path = part
                .strip_prefix(file.parent().unwrap_or(Path::new(".")))
                .ok();
            let path = path.and_then(|p| p.to_str()).unwrap_or(name).to_owned();
            if *gated {
                format!("#[cfg(test)]\n#[path = \"{path}\"]\nmod {name};")
            } else {
                format!("#[path = \"{path}\"]\nmod {name};")
            }
        }
        None => format!("mod {name};"),
    };
    rest.extend(declaration.lines());
    rest.push("");
    rest.extend_from_slice(&lines[e..]);
    let mut out = rest.join("\n");
    out.push('\n');
    fs::write(file, out).with_context(|| format!("writing {}", file.display()))?;
    println!(
        "moved {} line(s) to {}: {header}",
        e - s + 1,
        part.display()
    );
    Ok(())
}

pub fn run(action: Action) -> Result<()> {
    match action {
        Action::List { cap, root } => run_list(cap, &root),
        Action::Plan { file } => run_plan(&file),
        Action::Cut { file, block } => run_cut(&file, block),
    }
}
