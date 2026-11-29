//! `cargo xtask keys`: the binding file, and the signatures a patch needs.
//!
//! Two jobs, both of them for a person rather than for a run:
//!
//! * `dump` prints the bindings a run uses, as the file the run would read, so
//!   a player has something to edit rather than a format to guess at.
//! * `scan` and `verify` are how a signature gets written in the first place.
//!   A signature is a fact about one build of one title, so this crate cannot
//!   ship a table of them; it ships the tool that produces one, and the check
//!   that the one produced resolves to exactly one address. That check is the
//!   same `victory-remap` performs in a run, so what passes here is what
//!   applies there.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Subcommand;

use victory_remap::{Bindings, Found, Signature, Signatures};

/// What `keys` does.
#[derive(Subcommand)]
pub enum Action {
    /// Print the bindings a run uses, as a file a player can edit.
    Dump,
    /// Print IDA-style bytes at an offset of a title's file, with the
    /// instruction displacements already wildcarded, and whether the result
    /// resolves to one address.
    Scan {
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        offset: usize,
        #[arg(long, default_value_t = 32)]
        len: usize,
    },
    /// Check every signature in a file against a title's file. Fails on one
    /// that matches nowhere or matches twice.
    Verify {
        file: PathBuf,
        signatures: PathBuf,
    },
}

/// Runs one action.
pub fn run(action: Action) -> Result<()> {
    match action {
        Action::Dump => print!("{}", Bindings::default().to_toml()),
        Action::Scan { file, offset, len } => scan(&file, offset, len)?,
        Action::Verify { file, signatures } => verify(&file, &signatures)?,
    }
    Ok(())
}

fn scan(file: &PathBuf, offset: usize, len: usize) -> Result<()> {
    let bytes = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let text = victory_remap::scan::signature_at(&bytes, offset, len);
    println!("at {offset:#x}:");
    println!("{text}");
    // The same scanner a run uses, so a signature that prints here and fails
    // there cannot happen.
    match Signature::parse(&text, "scan", 0) {
        Ok(signature) => match victory_remap::scan::verify(&signature, &bytes) {
            Found::One(at) => println!("one match, at {at:#x}"),
            Found::Ambiguous(all) => {
                println!("{} matches: {all:#x?}, so widen the signature", all.len());
            }
            Found::Missing => println!("no match, which cannot be right"),
        },
        Err(e) => println!("that is not a signature: {e}"),
    }
    Ok(())
}

fn verify(file: &PathBuf, signatures: &PathBuf) -> Result<()> {
    let bytes = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let parsed = Signatures::load(signatures);
    for complaint in &parsed.complaints {
        println!("warning: {complaint}");
    }
    let mut failures = 0;
    for name in parsed.names() {
        let Some(signature) = parsed.get(name) else {
            continue;
        };
        match victory_remap::scan::verify(signature, &bytes) {
            Found::One(at) => println!("{name}: {at:#x}"),
            Found::Ambiguous(all) => {
                failures += 1;
                println!("{name}: AMBIGUOUS, {all:#x?}");
            }
            Found::Missing => {
                failures += 1;
                println!("{name}: MISSING");
            }
        }
    }
    anyhow::ensure!(
        failures == 0,
        "{failures} signature(s) did not resolve to exactly one address"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_signature_that_matches_twice_fails_the_check() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let title = dir.path().join("title.bin");
        std::fs::write(&title, [0xDE, 0xAD, 0xBE, 0xEF, 0, 0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        let signatures = dir.path().join("signatures.txt");
        std::fs::write(
            &signatures,
            "[twice]\npattern = DE AD BE EF\n",
        )
        .unwrap();
        assert!(verify(&title, &signatures).is_err(), "ambiguous is a failure");
    }

    #[test]
    fn a_signature_that_matches_once_passes_and_one_that_is_missing_fails() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let title = dir.path().join("title.bin");
        std::fs::write(&title, [0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0]).unwrap();
        let signatures = dir.path().join("signatures.txt");
        std::fs::write(&signatures, "[one]\npattern = 11 22 33 44\n").unwrap();
        assert!(verify(&title, &signatures).is_ok(), "one match passes");
        std::fs::write(&signatures, "[absent]\npattern = 55 66 77 88\n").unwrap();
        assert!(verify(&title, &signatures).is_err(), "missing fails");
    }
}
