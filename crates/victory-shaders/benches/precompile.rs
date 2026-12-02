//! What a pre-compile run costs, and — the number that matters — what a
//! *repeat* run costs when nothing has changed.
//!
//! The claim this bench exists to prove or disprove: a second run over a title
//! that already has a cache translates nothing, so its cost is the directory
//! walk plus the manifest decode and nothing else. `warm_repeat` is that case.
//!
//! The tree is built once per size and kept for the process (`OnceLock`), so the
//! timing is the run and not the `mkdir` of a thousand files: a fixture built
//! inside the timed closure measured the fixture, which is how the first version
//! of this bench reported a repeat run as slower than a cold one.
//!
//! Run: `cargo bench -p victory-shaders`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use victory_pipeline::Cache;
use victory_shaders::{Precompile, Translator};

/// A translator with no work in it: the point is the walk and the cache, not a
/// real emitter, so the numbers mean the same on any machine.
struct Pass;

impl Translator for Pass {
    fn id(&self) -> &'static str {
        "bench.pass"
    }
    fn version(&self) -> u32 {
        1
    }
    fn key(&self) -> [u8; 16] {
        *victory_core::hash::hash(b"bench.pass v1").as_bytes()
    }
    fn translate(&self, _path: &Path, bytes: &[u8]) -> Result<Vec<Vec<u8>>, String> {
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        Ok(vec![victory_core::hash::hash(bytes).as_bytes().to_vec()])
    }
}

/// A tree of `files` files of 4 KiB each, built once and kept.
struct Tree {
    dir: tempfile::TempDir,
}

impl Tree {
    fn build(files: usize) -> Tree {
        let dir = tempfile::tempdir().expect("a temp dir");
        let data = dir.path().join("title/data");
        std::fs::create_dir_all(&data).expect("a data dir");
        for index in 0..files {
            // A directory per 1000 files, the shape a title's package layout has.
            let shard = data.join(format!("{}", index / 1000));
            std::fs::create_dir_all(&shard).expect("a shard");
            let mut bytes = vec![0u8; 4096];
            bytes[..8].copy_from_slice(&(index as u64).to_le_bytes());
            std::fs::write(shard.join(format!("{index:06}.pak")), bytes).expect("a file");
        }
        Tree { dir }
    }

    fn run(&self) -> Precompile {
        self.run_with(0)
    }

    /// `jobs` 0 means one per logical CPU, which is what the CLI does.
    fn run_with(&self, jobs: usize) -> Precompile {
        let cache = Cache::open(self.dir.path().join("cache")).expect("a cache");
        let mut run = Precompile::new(
            vec![self.dir.path().join("title")],
            cache,
            self.dir.path().join("cache/shaders/manifest"),
            Arc::new(Pass),
        );
        run.jobs = jobs;
        run
    }

    /// Drops the manifest, which is what makes the next run a cold one.
    fn forget(&self) {
        let _ = std::fs::remove_file(self.dir.path().join("cache/shaders/manifest"));
    }
}

fn shared(files: usize) -> &'static Tree {
    static SMALL: OnceLock<Tree> = OnceLock::new();
    static LARGE: OnceLock<Tree> = OnceLock::new();
    match files {
        1000 => LARGE.get_or_init(|| Tree::build(1000)),
        _ => SMALL.get_or_init(|| Tree::build(100)),
    }
}

fn main() {
    divan::main();
}

/// The cold run: every file mapped and translated once. The tree is already on
/// disk, so this measures the walk and the translations.
#[divan::bench(args = [100, 1000])]
fn cold(files: usize) {
    let tree = shared(files);
    tree.forget();
    divan::black_box(tree.run().run().expect("a cold run"));
}

/// The repeat run: the manifest says every file is current, so no file is
/// opened and nothing is translated.
///
/// The cache is primed once, outside the timed closure: priming inside it made
/// this bench measure a cold run plus a repeat and report the repeat as the
/// slower of the two.
#[divan::bench(args = [100, 1000])]
fn warm_repeat(files: usize) {
    static PRIMED_SMALL: OnceLock<()> = OnceLock::new();
    static PRIMED_LARGE: OnceLock<()> = OnceLock::new();
    let tree = shared(files);
    match files {
        1000 => PRIMED_LARGE.get_or_init(|| {
            tree.run().run().expect("prime the cache");
        }),
        _ => PRIMED_SMALL.get_or_init(|| {
            tree.run().run().expect("prime the cache");
        }),
    };
    let stats = tree.run().run().expect("a repeat run");
    assert_eq!(stats.read_bytes, 0, "a repeat run opens no file");
    assert_eq!(stats.translated, 0, "a repeat run translates nothing");
    divan::black_box(stats);
}

/// The cold run on one thread, for the scaling claim: `cold` should be
/// `jobs`-times faster than this on the translate half, and not faster than
/// that on the walk, which is already parallel before it starts.
#[divan::bench(args = [100, 1000])]
fn cold_single_thread(files: usize) {
    let tree = shared(files);
    tree.forget();
    divan::black_box(tree.run_with(1).run().expect("a serial cold run"));
}

/// One file touched out of a thousand: the incremental case a title update
/// produces.
#[divan::bench]
fn one_file_changed() {
    // A tree of its own: sharing one with `warm_repeat` would make the two
    // benches fight over the same manifest.
    static OWN: OnceLock<Tree> = OnceLock::new();
    let tree = OWN.get_or_init(|| Tree::build(1000));
    tree.run().run().expect("prime the cache");
    let touched: PathBuf = tree.dir.path().join("title/data/0/000500.pak");
    std::fs::write(&touched, vec![1u8; 4096]).expect("touch one file");
    let stats = tree.run().run().expect("an incremental run");
    assert_eq!(stats.translated, 1, "only the touched file");
    divan::black_box(stats);
}
