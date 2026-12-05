//! `victory shader-names [rpf] [hash...]`: the title's names by hash (`PLAN`
//! §24 R2).
//!
//! A run, a frame dump and a refusal table name a shader by the first 16 hex
//! digits of its container's hash, and the title names the same containers
//! (`PS_IntegrateEnvBRDF_<hash>_Wrapped`). Finding that table means unpacking
//! every record of `shaders.rpf` (26,599 here), which is why it is built here,
//! once, and only read by a run.
//!
//! ```
//! victory shader-names                          # build (or reuse) the table
//! victory shader-names <game>/shaders.rpf       # ... from this archive
//! victory shader-names <rpf> 5983e7a1cb6cacb2   # and answer for a hash
//! ```

use std::path::PathBuf;

use anyhow::{Context, Result};

pub fn run(rpf: Option<PathBuf>, hashes: Vec<String>) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let saved = victory_shaders::names::index_path(&cfg)?;
    let archive = match rpf {
        Some(path) => path,
        None => {
            let roots: Vec<PathBuf> = cfg
                .game_dir
                .iter()
                .chain(&cfg.test_titles)
                .cloned()
                .collect();
            victory_shaders::names::archive_under(&roots)
                .context("no shaders.rpf found; pass one, or configure the game directory")?
        }
    };
    anyhow::ensure!(archive.is_file(), "{} is not a file", archive.display());
    victory_shaders::names::stamp(&archive)
        .with_context(|| format!("{} cannot be read", archive.display()))?;
    let table =
        victory_shaders::names::install(Some(saved.clone()), &archive).with_context(|| {
            format!(
                "{} names nothing this build could read, and the table at {} was stale",
                archive.display(),
                saved.display()
            )
        })?;
    println!("{} shader names in {}", table.len(), archive.display());
    println!("  table: {}", saved.display());
    if hashes.is_empty() {
        return Ok(());
    }
    // A hash is answered whether or not it is in the table: a run's log line
    // names a container the title may not have named, and "no name" is an
    // answer, not an error.
    for hash in hashes {
        let hash = hash.trim().to_ascii_lowercase();
        anyhow::ensure!(
            hash.len() >= 4 && hash.chars().all(|c| c.is_ascii_hexdigit()),
            "{hash}: a shader hash is hex, at least 4 digits (the 16 a log prints)"
        );
        let found = table
            .iter()
            .find(|(h, _)| h.starts_with(hash.as_str()))
            .map(|(h, n)| format!("{h}  {}", victory_shaders::names::short(n)))
            .unwrap_or_else(|| format!("{hash}: no name in {}", archive.display()));
        println!("{found}");
    }
    Ok(())
}

/// The archive's stamp, for a caller that wants to know if the table is current.
#[cfg(test)]
mod tests {
    #[test]
    fn a_stale_table_is_not_used_for_another_archive() {
        // The stamp is what a run checks; a table written for another archive
        // must parse as nothing so the scan happens instead.
        let text =
            victory_shaders::names::render((1, 2), &[("0123456789abcdef".into(), "PS_A".into())]);
        assert!(victory_shaders::names::parse(&text, (1, 3)).is_none());
        assert_eq!(
            victory_shaders::names::parse(&text, (1, 2)).map(|t| t.len()),
            Some(1)
        );
    }
}
