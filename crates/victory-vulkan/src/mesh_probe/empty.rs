//! `VICTORY_MESH_PROBE=empty`: how many workgroups of each mesh program emit nothing.
//!
//! The translated program adds [`FIELDS`] to its bucket (`victory_spirv_emit` `mesh_probe`); the reader
//! thread rewrites `mesh-empty-<suffix>.tsv` beside `VICTORY_COUNTERS` once a second, so the file left
//! by a killed run is at most a second old. Without `VICTORY_COUNTERS` the table is logged by [`close`].
//!
//! `zero_groups` allocated 0 vertices or 0 primitives. `dummy_groups` allocated 1 or 2 vertices, which
//! is no triangle: the title's programs never allocate nothing, they send (1, 1) and a null primitive.
//! `killed_verts` were exported at exactly `(0, 0, 0, 1)`, how they collapse a hidden instance.
//!
//! [`close`]: super::close

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;

use parking_lot::Mutex;

/// Words 0.. of a bucket in this mode, in order (equal to the emitter's list: `victory-gpu` test).
pub const FIELDS: [&str; 6] = ["groups", "zero_groups", "dummy_groups", "verts", "prims", "killed_verts"];
const N: usize = FIELDS.len();

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MESH_PROBE").is_ok_and(|v| v == "empty"))
}

/// 64-bit totals of the GPU's 32-bit counters, which a long run wraps.
#[derive(Default)]
struct Tally {
    last: HashMap<u32, [u32; N]>,
    sum: BTreeMap<u32, [u64; N]>,
}

impl Tally {
    /// Adds what each counter gained since the last sample; whether anything did.
    fn take(&mut self, now: &[(u32, [u32; N])]) -> bool {
        let mut changed = false;
        for (bucket, words) in now {
            let last = self.last.entry(*bucket).or_default();
            if last == words {
                continue;
            }
            changed = true;
            let sum = self.sum.entry(*bucket).or_default();
            for k in 0..N {
                sum[k] += u64::from(words[k].wrapping_sub(last[k]));
            }
            *last = *words;
        }
        changed
    }
}

/// `(hash, name)` of each program noted in a bucket. A label is `hash` or `hash(NAME)`, and one
/// program can have both (noted before and after the name table loaded).
fn programs(labels: &BTreeSet<String>) -> BTreeMap<String, String> {
    let mut out: BTreeMap<String, String> = BTreeMap::new();
    for label in labels {
        let (hash, name) = label.split_once('(').map_or((label.as_str(), ""), |(h, n)| (h, n.trim_end_matches(')')));
        let hash: String = hash.chars().take(16).collect();
        let held = out.entry(hash).or_default();
        if held.is_empty() {
            name.clone_into(held);
        }
    }
    out
}

/// The table, most empty workgroups first. Programs that share a bucket share its counts: each gets
/// the row, and `shares_with` names the others.
fn table(sum: &BTreeMap<u32, [u64; N]>, names: &HashMap<u32, BTreeSet<String>>) -> String {
    let mut out = format!("hash\tname\t{}\tempty_pct\tshares_with\n", FIELDS.join("\t"));
    let mut rows: Vec<_> = sum.iter().collect();
    rows.sort_by_key(|(bucket, w)| (std::cmp::Reverse((w[1] + w[2], w[0])), **bucket));
    for (bucket, w) in rows {
        let mut programs = names.get(bucket).map(programs).unwrap_or_default();
        if programs.is_empty() {
            programs.insert(format!("bucket:{bucket}"), String::new());
        }
        let counts = w.map(|x| x.to_string()).join("\t");
        let empty = 100.0 * (w[1] + w[2]) as f64 / w[0].max(1) as f64;
        for (hash, name) in &programs {
            let others: Vec<&str> = programs.keys().filter(|h| *h != hash).map(String::as_str).collect();
            let _ = writeln!(out, "{hash}\t{name}\t{counts}\t{empty:.2}\t{}", others.join(","));
        }
    }
    out
}

/// `counters-1-1.json` -> `mesh-empty-1-1.tsv` in the same directory.
fn beside(counters: &Path) -> PathBuf {
    let name = counters.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.strip_suffix(".json").unwrap_or(name);
    counters.with_file_name(format!("mesh-empty{}.tsv", stem.strip_prefix("counters").unwrap_or("")))
}

/// This mode's words of every used bucket. Only these: the buffer is uncached for the CPU.
fn sample() -> Vec<(u32, [u32; N])> {
    let _gate = super::READING.lock();
    let host = super::HOST.load(Relaxed);
    if host == 0 {
        return Vec::new();
    }
    let word = |bucket: u32, k: usize| {
        let at = host + (u64::from(bucket * super::WORDS) + k as u64) * 4;
        // SAFETY: inside the mapped counter buffer, which `close` retires under the lock held here.
        unsafe { std::ptr::read_volatile(at as *const u32) }
    };
    (0..super::BUCKETS).map(|b| (b, std::array::from_fn(|k| word(b, k)))).filter(|(_, w)| *w != [0; N]).collect()
}

/// Samples the counters and rewrites the table when they moved; `last`: the run ends here.
pub(super) fn publish(last: bool) {
    static TALLY: OnceLock<Mutex<Tally>> = OnceLock::new();
    let mut tally = TALLY.get_or_init(Mutex::default).lock();
    if !tally.take(&sample()) && !last {
        return;
    }
    let text = table(&tally.sum, &super::names().lock());
    let Some(path) = std::env::var_os("VICTORY_COUNTERS").map(|c| beside(Path::new(&c))) else {
        if last {
            tracing::warn!("mesh probe empty:\n{text}");
        }
        return;
    };
    // Renamed into place, so a run killed while writing leaves the table before it.
    let new = path.with_extension("tsv.new");
    if let Err(e) = std::fs::write(&new, text).and_then(|()| std::fs::rename(&new, &path)) {
        tracing::warn!(path = %path.display(), why = %e, "mesh probe empty: the table was not written");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_survive_a_wrapped_counter() {
        let mut t = Tally::default();
        assert!(t.take(&[(7, [1, 0, 0, u32::MAX - 1, 5, 0])]));
        assert!(!t.take(&[(7, [1, 0, 0, u32::MAX - 1, 5, 0])]), "nothing moved");
        assert!(t.take(&[(7, [2, 1, 0, 2, 5, 0])]));
        assert_eq!(t.sum[&7], [2, 1, 0, u64::from(u32::MAX) + 3, 5, 0]);
        assert!(!t.take(&[]), "a closed buffer reads as no sample");
        assert_eq!(t.sum[&7][0], 2);
    }

    #[test]
    fn the_table_has_a_row_per_program_and_names_a_shared_bucket() {
        let set = |l: &[&str]| l.iter().map(|s| (*s).to_owned()).collect::<BTreeSet<_>>();
        let names = HashMap::from([
            (1, set(&["af41f5f825a9a42f", "af41f5f825a9a42f(MSNC_VS_LinearDepthSkin)"])),
            (2, set(&["00000000000000aa(A)", "00000000000000bb(B)"])),
        ]);
        let sum = BTreeMap::from([(1, [4, 1, 2, 130, 70, 64]), (2, [10, 0, 0, 640, 320, 0]), (3, [1, 0, 0, 3, 1, 0])]);
        let text = table(&sum, &names);
        let rows: Vec<&str> = text.lines().collect();
        assert_eq!(rows, [
            "hash\tname\tgroups\tzero_groups\tdummy_groups\tverts\tprims\tkilled_verts\tempty_pct\tshares_with",
            "af41f5f825a9a42f\tMSNC_VS_LinearDepthSkin\t4\t1\t2\t130\t70\t64\t75.00\t",
            "00000000000000aa\tA\t10\t0\t0\t640\t320\t0\t0.00\t00000000000000bb",
            "00000000000000bb\tB\t10\t0\t0\t640\t320\t0\t0.00\t00000000000000aa",
            "bucket:3\t\t1\t0\t0\t3\t1\t0\t0.00\t",
        ]);
    }

    #[test]
    fn the_table_sits_beside_the_counters() {
        assert_eq!(beside(Path::new("/o/counters-1-1.json")), Path::new("/o/mesh-empty-1-1.tsv"));
    }
}
