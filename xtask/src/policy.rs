//! Rule #1, statically: the repository only ever contains small text files
//! that we wrote. See docs/asset-policy.md.
//!
//! This is an allowlist, not a blocklist: a file passes only if its name is
//! on the list, it is not too big, it is text, and it does not smuggle data
//! inside text (long hex/base64 runs).

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};

// (The translator's one file is 570 KiB of source.)
const MAX_FILE_SIZE: usize = 640 * 1024;
/// Status screenshots in `docs/status/` (4K PNG/JPG captures).
const MAX_SCREENSHOT_SIZE: usize = 24 * 1024 * 1024;
const MAX_ENCODED_RUN: usize = 512;

// `luau`: the Renai plugins; `nix`: the dev shell; `cpp`/`c`/`h`: native probes & shims;
// `blood`: in-tree Blood kernels; `comp`/`frag`/`vert`: GLSL Vulkan helper shaders;
// `pl`/`cjs`/`mjs`/`tsv`: tooling, GitHub Actions helpers, and benchmark tables.
const ALLOWED_EXTENSIONS: &[&str] = &[
    "rs", "toml", "md", "txt", "lock", "yml", "yaml", "json", "hlsl", "hlsli", "ps1", "cmd", "sh",
    "py", "luau", "nix", "cpp", "c", "h", "blood", "comp", "frag", "vert", "pl", "cjs", "mjs",
    "tsv",
];
/// Screenshots of the title's frames: the README's status picture and its kin.
/// Allowed by the owner's decision (2026-12-02, docs/asset-policy.md), as
/// PNG/JPG images in this folder only, under the screenshot size limit.
const SCREENSHOTS: &str = "docs/status/";
/// Folders containing repo-owned PNG icons/fixtures (CC0 controller prompts & harness fixtures).
const ALLOWED_PNG_PREFIXES: &[&str] = &[
    "assets/input-prompts/",
    "crates/victory-harness/fixtures/",
];
/// Vendored open-source Blood compiler fork (`blood/fork/`).
const VENDORED_PREFIXES: &[&str] = &["blood/fork/"];
const ALLOWED_NAMES: &[&str] = &[
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    ".victory-root",
    "pre-commit",
    "LICENSE",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    // The scripts run by name, so they have no extension to be allowed by:
    // `shell` is the dev shell's environment, `perf-boot` a profiling wrapper,
    // and `gpu` the lock, guard and STOP file every GPU run goes through.
    "shell",
    "perf-boot",
    "gpu",
];

/// Paths explicitly exempted, with a reason. Keep this empty if at all possible.
const EXCEPTIONS: &[(&str, &str)] = &[(
    "crates/victory-formats/src/bcpack-tables.bin",
    "the BCPack format's constant tables: nothing decodes without them and they cannot be derived (owner's decision, 2026-11-23; docs/asset-policy.md)",
)];

/// In-tree helper SPIR-V word arrays and lookup tables whose `0x` literal runs
/// legitimately exceed `MAX_ENCODED_RUN` (still checked for extension, size, magic, and NULs).
const HEX_TABLE_EXCEPTIONS: &[&str] = &[
    "blood/kernels/bc7_decode.blood",
    "blood/kernels/bcn_decode_v2.blood",
    "blood/kernels/pixel_conv.blood",
    "crates/victory-blood/benches/bc7_decode.rs",
    "crates/victory-shader/src/psv.rs",
    "crates/victory-spirv-emit/src/emitter/tests_tiled_vs.rs",
    "crates/victory-vulkan/src/accel_passes/instances_spv.rs",
    "crates/victory-vulkan/src/accel_passes/packed_index_spv.rs",
    "crates/victory-vulkan/src/accel_passes/quantised_spv.rs",
    "crates/victory-vulkan/src/ambient/spv_a.rs",
    "crates/victory-vulkan/src/ambient/spv_b.rs",
    "crates/victory-vulkan/src/ambient/spv_raise.rs",
    "crates/victory-vulkan/src/depth_copy_spv.rs",
    "crates/victory-vulkan/src/frame_warp/spv.rs",
    "crates/victory-vulkan/src/frame_warp/spv_hdr.rs",
    "crates/victory-vulkan/src/indirect_clamp/big_table_shader.rs",
    "crates/victory-vulkan/src/indirect_clamp/draw.rs",
    "crates/victory-vulkan/src/indirect_clamp/shader.rs",
    "crates/victory-vulkan/src/indirect_clamp/table_shader.rs",
    "crates/victory-vulkan/src/presenter/overlay_spv.rs",
];

/// Signatures of formats that must never be committed.
const FORBIDDEN_MAGIC: &[(&[u8], &str)] = &[
    (b"MZ", "PE executable"),
    (b"DXBC", "shader container"),
    (b"DDS ", "DDS texture"),
    (b"RIFF", "RIFF (audio/video)"),
    (b"BC\xC0\xDE", "LLVM bitcode"),
    (b"Microsoft C/C++ MSF", "PDB"),
    (b"!<arch>", "library archive"),
    (b"PK\x03\x04", "zip"),
    (b"7z\xBC\xAF", "7-zip"),
    (b"MSCF", "cabinet"),
    (b"\xD0\xCF\x11\xE0", "MSI/OLE"),
];

pub fn run(root: &Path, staged: bool) -> Result<()> {
    let files = list_files(root, staged)?;
    let mut violations = Vec::new();
    for path in &files {
        if EXCEPTIONS.iter().any(|(p, _)| p == path)
            || VENDORED_PREFIXES.iter().any(|p| path.starts_with(p))
        {
            continue;
        }
        let content = if staged {
            let out = Command::new("git")
                .args(["show", &format!(":{path}")])
                .current_dir(root)
                .output()?;
            if !out.status.success() {
                continue; // deleted in the index
            }
            out.stdout
        } else {
            match std::fs::read(root.join(path)) {
                Ok(c) => c,
                Err(_) => continue,
            }
        };
        for problem in check(path, &content) {
            violations.push(format!("{path}: {problem}"));
        }
    }
    if violations.is_empty() {
        println!("asset policy: {} files ok", files.len());
        return Ok(());
    }
    for v in &violations {
        eprintln!("POLICY: {v}");
    }
    bail!(
        "{} asset-policy violation(s). Nothing from the game may be committed; \
         see docs/asset-policy.md",
        violations.len()
    )
}

fn list_files(root: &Path, staged: bool) -> Result<Vec<String>> {
    let git = |args: &[&str]| -> Result<Option<Vec<String>>> {
        let out = Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .context("running git")?;
        if !out.status.success() {
            return Ok(None);
        }
        Ok(Some(
            out.stdout
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).replace('\\', "/"))
                .collect(),
        ))
    };
    if staged {
        return git(&[
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACMR",
            "-z",
        ])?
        .context("--staged needs a git repository");
    }
    if let Some(mut tracked) = git(&[
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    ])? {
        tracked.sort();
        tracked.dedup();
        return Ok(tracked);
    }
    // Not a git repository: walk everything except build output.
    Ok(walkdir::WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| !matches!(e.file_name().to_str(), Some("target" | ".git")))
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| {
            e.path()
                .strip_prefix(root)
                .ok()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
        })
        .collect())
}

/// All problems with one file. Pure, for testing.
pub fn check(path: &str, content: &[u8]) -> Vec<String> {
    let mut problems = Vec::new();
    let name = path.rsplit('/').next().unwrap_or(path);
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    // A status screenshot: a PNG or JPEG (by its signature, not only its name).
    // The text checks below do not apply to an image.
    if path.starts_with(SCREENSHOTS) && matches!(ext.as_deref(), Some("png" | "jpg")) {
        let ok_magic = match ext.as_deref() {
            Some("png") => content.starts_with(b"\x89PNG\r\n\x1a\n"),
            Some("jpg") => content.starts_with(b"\xff\xd8\xff"),
            _ => false,
        };
        if !ok_magic {
            problems.push("image extension does not match file signature".to_owned());
        }
        if content.len() > MAX_SCREENSHOT_SIZE {
            problems.push(format!(
                "{} bytes exceeds the {MAX_SCREENSHOT_SIZE}-byte limit",
                content.len()
            ));
        }
        return problems;
    }
    if ALLOWED_PNG_PREFIXES.iter().any(|p| path.starts_with(p)) && ext.as_deref() == Some("png") {
        if !content.starts_with(b"\x89PNG\r\n\x1a\n") {
            problems.push("named .png but is not a PNG".to_owned());
        }
        if content.len() > MAX_FILE_SIZE {
            problems.push(format!(
                "{} bytes exceeds the {MAX_FILE_SIZE}-byte limit",
                content.len()
            ));
        }
        return problems;
    }
    let allowed = path == "bindings.ini"
        || (path.starts_with("scripts/") && ext.is_none())
        || ALLOWED_NAMES.contains(&name)
        || ext
            .as_deref()
            .is_some_and(|e| ALLOWED_EXTENSIONS.contains(&e));
    if !allowed {
        problems.push("file type not on the allowlist".to_owned());
    }
    if content.len() > MAX_FILE_SIZE {
        problems.push(format!(
            "{} bytes exceeds the {MAX_FILE_SIZE}-byte limit",
            content.len()
        ));
    }
    for (magic, what) in FORBIDDEN_MAGIC {
        if content.starts_with(magic) {
            problems.push(format!("looks like a {what}"));
        }
    }
    if content.contains(&0) {
        problems.push("binary content (NUL bytes)".to_owned());
    } else if !HEX_TABLE_EXCEPTIONS.contains(&path) {
        if let Some(run) = longest_encoded_run(content)
            && run > MAX_ENCODED_RUN
        {
            problems.push(format!("{run}-character hex/base64 run (embedded data?)"));
        } else {
            let digits = longest_hex_literal_run(content);
            if digits > MAX_ENCODED_RUN {
                problems.push(format!(
                    "{digits} hex digits in one run of \\x/0x literals (embedded data?)"
                ));
            }
        }
    }
    problems
}

/// Longest run of characters that could be hex or base64 payload.
fn longest_encoded_run(content: &[u8]) -> Option<usize> {
    let is_payload = |b: &u8| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=');
    content.split(|b| !is_payload(b)).map(<[u8]>::len).max()
}

/// Most hex digits in `\xNN` escapes or `0x` literals with only commas,
/// whitespace or backslashes between them: a byte string or `xxd -i` array,
/// which `longest_encoded_run` sees as many 3- or 4-character runs.
/// shortcut: decimal arrays (`[77, 90, ...]`) still pass, add a literal count if one shows up.
fn longest_hex_literal_run(content: &[u8]) -> usize {
    let (mut i, mut run, mut longest) = (0, 0, 0);
    while i < content.len() {
        match &content[i..] {
            [b'\\' | b'0', b'x' | b'X', rest @ ..] => {
                let len = rest
                    .iter()
                    .take_while(|b| b.is_ascii_hexdigit() || **b == b'_')
                    .count();
                run += rest[..len].iter().filter(|b| b.is_ascii_hexdigit()).count();
                longest = longest.max(run);
                // Skip a type suffix such as `u8` or `u32`.
                let suffix = rest[len..]
                    .iter()
                    .take_while(|b| b.is_ascii_alphanumeric())
                    .count();
                i += 2 + len + suffix;
            }
            [b, ..] if matches!(b, b',' | b'\\') || b.is_ascii_whitespace() => i += 1,
            _ => {
                run = 0;
                i += 1;
            }
        }
    }
    longest
}

#[cfg(test)]
mod tests {
    use super::check;

    /// Enforces the policy wherever tests run, even in clones without the hook.
    #[test]
    fn repository_passes_policy() {
        super::run(&crate::workspace_root(), false).unwrap();
    }

    #[test]
    fn accepts_status_screenshots_only_where_they_belong() {
        let png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR";
        let jpg = b"\xff\xd8\xff\xe0\0\x10JFIF";
        assert!(check("docs/status/first-run-settings.png", png).is_empty());
        assert!(check("docs/status/frame.jpg", jpg).is_empty());
        assert!(
            !check("docs/status/fake.png", b"MZ\0\0").is_empty(),
            "a PE named .png"
        );
        assert!(
            !check("docs/status/fake.jpg", b"MZ\0\0").is_empty(),
            "a PE named .jpg"
        );
        assert!(
            !check("crates/x/frame.png", png).is_empty(),
            "outside allowed folders"
        );
        assert!(
            !check("docs/status/frame.bmp", b"BM\0\0").is_empty(),
            "PNG/JPG only"
        );
    }

    #[test]
    fn accepts_source() {
        assert!(check("crates/x/src/lib.rs", b"fn main() {}\n").is_empty());
        assert!(check(".gitignore", b"/target/\n").is_empty());
        assert!(check(".githooks/pre-commit", b"#!/bin/sh\n").is_empty());
    }

    #[test]
    fn accepts_only_the_root_bindings_template_with_content_checks() {
        assert!(check("bindings.ini", b"MoveUp = W\n").is_empty());
        assert!(!check("other/bindings.ini", b"MoveUp = W\n").is_empty());
        assert!(!check("bindings.ini", b"MZ\x90\0").is_empty());
    }

    #[test]
    fn rejects_game_like_files() {
        assert!(!check("assets/tex.dds", b"DDS \x7c\0\0\0").is_empty());
        assert!(
            !check("notes.txt", b"MZ\x90\0").is_empty(),
            "magic wins over extension"
        );
        assert!(
            !check("data.bin", b"hello").is_empty(),
            "extension not allowed"
        );
        assert!(
            !check("a.rs", &vec![b'a'; 600 * 1024]).is_empty(),
            "too big"
        );
    }

    #[test]
    fn rejects_data_smuggled_into_text() {
        let blob = format!("const DATA: &str = \"{}\";", "A1".repeat(400));
        assert!(!check("src/blob.rs", blob.as_bytes()).is_empty());
    }

    /// Synthetic bytes, never game data.
    fn synthetic(n: u32) -> impl Iterator<Item = u32> {
        (0..n).map(|i| (i * 37 + 11) % 256)
    }

    #[test]
    fn rejects_data_smuggled_as_an_escaped_byte_string() {
        // 4096 bytes as one unbroken `\xNN` hex run, the shape a byte-string
        // literal of copied data takes.
        let esc: String = synthetic(4096).map(|b| format!("\\x{b:02x}")).collect();
        let src = format!("pub const DATA: &[u8] = b\"{esc}\";\n");
        assert!(
            !check("src/data.rs", src.as_bytes()).is_empty(),
            "{} bytes of \\x-escaped hex passed",
            src.len()
        );
    }

    #[test]
    fn rejects_data_smuggled_as_a_hex_byte_array() {
        // `xxd -i` style: 4096 bytes as hex literals.
        let lits: Vec<String> = synthetic(4096).map(|b| format!("0x{b:02x}")).collect();
        let src = format!("pub const DATA: [u8; 4096] = [{}];\n", lits.join(", "));
        assert!(
            !check("src/data.rs", src.as_bytes()).is_empty(),
            "{} bytes of hex array passed",
            src.len()
        );
        // A short constant table, like the 16-entry ones in the tree, stays legal.
        let table: Vec<String> = synthetic(16).map(|w| format!("0x{w:08x}_u32")).collect();
        let src = format!(
            "const T: [u32; 16] = [\n    {},\n];\n",
            table.join(",\n    ")
        );
        assert!(check("src/table.rs", src.as_bytes()).is_empty());
    }
}
