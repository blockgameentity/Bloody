//! The pipelines a run asked for, as text, and building them ahead of the
//! next run (`hot-pipelines.txt`, written by the soak from the run's log;
//! `victory translate --warm-pipelines` reads it).
//!
//! `hot-shaders.txt` names shaders, which warms the translation cache only.
//! What stalls a world load is the driver compiling *pipelines*: graphics
//! (the GPL parts and their link, per colour/depth format and topology) and
//! compute (a shader and the one layout). Each pipeline a bind starts a
//! compile for is logged once as a whitespace-free token:
//!
//! ```text
//! hot-pipeline|g|97,97|-|3|34:0:0;51:16:0|vertex:<hash16>,pixel:<hash16>
//! hot-pipeline|c|<hash16>
//! ```
//!
//! `g|<colour formats>|<depth format or ->|<topology class>|<input elements as
//! format:offset:slot>|<stage:hash,...>`, then `|dual` for the
//! dual-source variant only (`dual_source`), then `|quad:<kept pixels, hex>` for
//! a quad-masked twin (`quad_mask`): its pixel hash on the line is the plain
//! shader's, in memory `<hash>@q<bits>` ([`split_quad`]). With
//! `VICTORY_QUAD_MASK_DYNAMIC=1` the one twin of a program is `|quad:dyn`, every
//! `|quad:<hex>` line of an older book reads as it, and with the switch off a
//! `|quad:dyn` line is passed over. Rect-list variants are a
//! topology class and need no field of their own. [`build`] runs the same `make` a
//! bind runs (same device, layout and caches), so what it compiles is what
//! the run's async compile would have, and the driver's cache is hit.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::Shader;
use super::quad_mask::DYNAMIC;
use super::record::STAGES;

/// Marks a log line that carries an entry.
pub const MARK: &str = "hot-pipeline|";

/// One pipeline a run built, with enough state to build it again.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Entry {
    Graphics {
        color: Vec<i32>,
        depth: Option<i32>,
        topology: u32,
        elements: Vec<(u32, u32, u32)>,
        /// `(stage, shader hash)`.
        shaders: Vec<(String, String)>,
        /// The dual-source variant (`super::dual_source`): a trailing `|dual` field, absent
        /// otherwise, so every other line reads as it did.
        dual: bool,
    },
    Compute {
        hash: String,
    },
}

impl Entry {
    /// The line (without the log prefix) that [`parse_line`] reads back.
    pub fn format(&self) -> String {
        match self {
            Entry::Compute { hash } => format!("{MARK}c|{hash}"),
            Entry::Graphics { color, depth, topology, elements, shaders, dual } => {
                let join = |it: Vec<String>, sep: &str| it.join(sep);
                let quad = shaders.iter().find_map(|(_, h)| split_quad(h).1);
                format!(
                    "{MARK}g|{}|{}|{topology}|{}|{}{}{}",
                    join(color.iter().map(i32::to_string).collect(), ","),
                    depth.map_or("-".to_owned(), |d| d.to_string()),
                    if elements.is_empty() {
                        "-".to_owned()
                    } else {
                        join(elements.iter().map(|(f, o, s)| format!("{f}:{o}:{s}")).collect(), ";")
                    },
                    join(shaders.iter().map(|(s, h)| format!("{s}:{}", split_quad(h).0)).collect(), ","),
                    if *dual { "|dual" } else { "" },
                    quad.map_or_else(String::new, |bits| format!("|quad:{}", quad_tag(bits))),
                )
            }
        }
    }

    /// Every shader hash this entry needs a container for: a twin's source, and
    /// not the discard-only stage, whose container is built in.
    pub fn hashes(&self) -> Vec<&str> {
        match self {
            Entry::Compute { hash } => vec![hash.as_str()],
            Entry::Graphics { shaders, .. } => shaders
                .iter()
                .map(|(_, h)| split_quad(h).0)
                .filter(|h| *h != discard_source())
                .collect(),
        }
    }
}

/// `<hash>@q<bits>` (a quad-masked twin) into the hash and the kept pixels.
pub(super) fn split_quad(hash: &str) -> (&str, Option<u8>) {
    match hash.split_once("@q") {
        Some((source, bits)) => (source, quad_bits(bits)),
        None => (hash, None),
    }
}

fn quad_name(source: &str, pixels: u8) -> String {
    format!("{source}@q{}", quad_tag(pixels))
}

/// The twin that reads its mask at run time, as text.
const DYNAMIC_TAG: &str = "dyn";

fn quad_tag(pixels: u8) -> String {
    if pixels == DYNAMIC { DYNAMIC_TAG.to_owned() } else { format!("{pixels:x}") }
}

fn quad_bits(tag: &str) -> Option<u8> {
    if tag == DYNAMIC_TAG {
        return Some(DYNAMIC);
    }
    u8::from_str_radix(tag, 16).ok().filter(|b| *b < 0xf)
}

/// The twin a run builds for a book's `bits`: with run-time masks every twin of a program is the one, with
/// fixed masks that one does not say which mask it was bound under.
fn quad_wanted(bits: u8, dynamic: bool) -> Option<u8> {
    if dynamic { Some(DYNAMIC) } else { (bits != DYNAMIC).then_some(bits) }
}

/// The source hash of `quad_mask`'s discard-only stage.
pub(super) fn discard_source() -> &'static str {
    static HASH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    HASH.get_or_init(|| super::quad_mask::discard_only_twin(0).source_hash().to_owned())
}

fn is_hash(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Whether a two-stage pair is a verified `(pixel, vertex|mesh)` pair in reversed order.
pub(super) fn is_reversed_pair(first: &str, second: &str) -> bool {
    first == "pixel" && matches!(second, "vertex" | "mesh")
}

/// Canonicalizes only verified two-stage `(pixel, vertex|mesh)` pairs to `(vertex|mesh, pixel)`.
/// All other stage counts and stage combinations keep their original order.
pub(super) fn canonicalize_pair<T>(shaders: &mut [T], stage: impl Fn(&T) -> &str) {
    if shaders.len() == 2 && is_reversed_pair(stage(&shaders[0]), stage(&shaders[1])) {
        shaders.swap(0, 1);
    }
}

/// The entry in `line`, wherever the marker sits in it (a log line has a
/// time stamp, a level and a target before it, and maybe colour codes after).
pub fn parse_line(line: &str) -> Option<Entry> {
    parse_line_in(line, super::quad_mask::dynamic())
}

/// [`parse_line`] for a run with run-time quad masks (`dynamic`) or fixed ones.
fn parse_line_in(line: &str, dynamic: bool) -> Option<Entry> {
    let rest = &line[line.find(MARK)? + MARK.len()..];
    let rest = rest.split(|c: char| c.is_whitespace() || c == '\u{1b}').next()?;
    let mut f = rest.split('|');
    match f.next()? {
        "c" => {
            let hash = f.next().filter(|h| is_hash(h))?.to_ascii_lowercase();
            Some(Entry::Compute { hash })
        }
        "g" => {
            let color = f
                .next()?
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().ok())
                .collect::<Option<Vec<i32>>>()?;
            let depth = match f.next()? {
                "-" => None,
                d => Some(d.parse().ok()?),
            };
            let topology = f.next()?.parse().ok()?;
            let elements = match f.next()? {
                "-" => Vec::new(),
                e => e
                    .split(';')
                    .map(|t| {
                        let mut p = t.split(':').map(|n| n.parse::<u32>().ok());
                        Some((p.next()??, p.next()??, p.next()??))
                    })
                    .collect::<Option<Vec<_>>>()?,
            };
            let shaders = f
                .next()?
                .split(',')
                .map(|t| {
                    let (stage, hash) = t.split_once(':')?;
                    (STAGES.contains(&stage) && is_hash(hash))
                        .then(|| (stage.to_owned(), hash.to_ascii_lowercase()))
                })
                .collect::<Option<Vec<_>>>()?;
            let mut tail = f.next();
            let dual = tail == Some("dual");
            if dual {
                tail = f.next();
            }
            let mut shaders = shaders;
            if let Some(tag) = tail {
                let bits = quad_wanted(quad_bits(tag.strip_prefix("quad:")?)?, dynamic)?;
                let (_, hash) = shaders.iter_mut().find(|(stage, _)| stage == "pixel")?;
                *hash = quad_name(hash, bits);
            }
            canonicalize_pair(&mut shaders, |(stage, _)| stage.as_str());
            (!shaders.is_empty() && f.next().is_none()).then_some(Entry::Graphics {
                color,
                depth,
                topology,
                elements,
                shaders,
                dual,
            })
        }
        _ => None,
    }
}

/// Every entry in `text` (a log or a `hot-pipelines.txt`), first-seen order,
/// duplicates dropped: the order a run needed them in is the order to build.
pub fn parse_text(text: &str) -> Vec<Entry> {
    parse_text_in(text, super::quad_mask::dynamic())
}

fn parse_text_in(text: &str, dynamic: bool) -> Vec<Entry> {
    let mut seen = HashSet::new();
    text.lines()
        .filter_map(|line| parse_line_in(line, dynamic))
        .filter(|e| seen.insert(e.clone()))
        .collect()
}

/// The shader hashes a set of entries needs.
pub fn hashes(entries: &[Entry]) -> BTreeSet<String> {
    entries.iter().flat_map(|e| e.hashes()).map(str::to_owned).collect()
}

/// One line per entry with a shader that has no container in `containers`.
pub fn missing_lines(entries: &[Entry], containers: &HashMap<String, Vec<u8>>) -> Vec<String> {
    entries
        .iter()
        .filter_map(|e| {
            let absent: Vec<String> = match e {
                Entry::Compute { hash } => (!containers.contains_key(hash))
                    .then(|| format!("compute:{hash}"))
                    .into_iter()
                    .collect(),
                Entry::Graphics { shaders, .. } => shaders
                    .iter()
                    .map(|(s, h)| (s, split_quad(h).0))
                    .filter(|(_, h)| *h != discard_source() && !containers.contains_key(*h))
                    .map(|(s, h)| format!("{s}:{h}"))
                    .collect(),
            };
            (!absent.is_empty()).then(|| format!("absent [{}] in {}", absent.join(","), e.format()))
        })
        .collect()
}

/// Logs a graphics compile being started (the first bind of a pipeline key).
pub(crate) fn note_graphics(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    dual: bool,
) {
    tracing::info!("{}", Entry::graphics(shaders, color, depth, topology, elements, dual).format());
}

/// Logs a quad-masked twin's line, once. `vulkan.rs` notes only plain binds, and
/// every twin's build makes its [`Entry::graphics`] on the worker that compiles it.
fn note_twin(entry: &Entry) {
    static NOTED: parking_lot::Mutex<Option<HashSet<Entry>>> = parking_lot::Mutex::new(None);
    if NOTED.lock().get_or_insert_with(HashSet::new).insert(entry.clone()) {
        tracing::info!("{}", entry.format());
    }
}

impl Entry {
    /// The graphics entry a bind of `shaders` in this state stands for. A bind
    /// with a quad-masked twin is also logged, for the next run's warm.
    pub(crate) fn graphics(
        shaders: &[Arc<Shader>],
        color: &[i32],
        depth: Option<i32>,
        topology: u32,
        elements: &[(u32, u32, u32)],
        dual: bool,
    ) -> Entry {
        let name = |s: &Shader| {
            s.quad_pixels().map_or_else(|| s.hash().to_owned(), |bits| quad_name(s.source_hash(), bits))
        };
        let mut shaders_named: Vec<(String, String)> = shaders.iter().map(|s| (s.stage.to_owned(), name(s))).collect();
        canonicalize_pair(&mut shaders_named, |(stage, _)| stage.as_str());
        let entry = Entry::Graphics {
            color: color.to_vec(),
            depth,
            topology,
            elements: elements.to_vec(),
            shaders: shaders_named,
            dual,
        };
        if super::quad_mask::any_twin(shaders) {
            note_twin(&entry);
        }
        entry
    }
}

/// Logs a compute compile being started.
pub(crate) fn note_compute(shader: &Shader) {
    tracing::info!("{}", Entry::Compute { hash: shader.hash().to_owned() }.format());
}

pub use super::warm_build::{Report, build};

#[cfg(test)]
mod tests {
    use super::*;

    fn gfx() -> Entry {
        Entry::Graphics {
            color: vec![97, 97],
            depth: Some(40),
            topology: 3,
            elements: vec![(34, 0, 0), (51, 16, 1)],
            shaders: vec![
                ("vertex".into(), "5fdfc8d9993a7b3b".into()),
                ("pixel".into(), "a65d3d1c7388e353".into()),
            ],
            dual: false,
        }
    }

    #[test]
    fn entries_round_trip_through_their_line() {
        let _serial = crate::test_serial::lock();
        let cases = [
            gfx(),
            Entry::Graphics {
                color: vec![],
                depth: None,
                topology: 0,
                elements: vec![],
                shaders: vec![("pixel".into(), "a65d3d1c7388e353".into())],
                dual: false,
            },
            {
                let mut e = gfx();
                if let Entry::Graphics { dual, .. } = &mut e {
                    *dual = true;
                }
                assert!(e.format().ends_with("|dual"), "{}", e.format());
                e
            },
            Entry::Compute { hash: "40e9956a6e4ab26a".into() },
        ];
        for e in cases {
            assert_eq!(parse_line(&e.format()), Some(e.clone()), "{}", e.format());
        }
    }

    #[test]
    fn a_log_line_with_prefix_and_colour_codes_parses_and_garbage_does_not() {
        let _serial = crate::test_serial::lock();
        let line = format!("2026-12-09T01:02:03Z  INFO victory_gpu::pipeline::hot_pipelines: {}\u{1b}[0m", gfx().format());
        assert_eq!(parse_line(&line), Some(gfx()));
        for bad in [
            "hot-pipeline|g|97|-|3|-|vertex:nothex",
            "hot-pipeline|g|97|-|3|-|bogus:5fdfc8d9993a7b3b",
            "hot-pipeline|g|97|-|3|1:2|vertex:5fdfc8d9993a7b3b",
            "hot-pipeline|g|97|-|3|-|vertex:5fdfc8d9993a7b3b|extra",
            "hot-pipeline|c|short",
            "hot-pipeline|x|1",
            "nothing here",
        ] {
            assert_eq!(parse_line(bad), None, "{bad}");
        }
    }

    #[test]
    fn a_quad_twin_is_a_trailing_tag_and_old_lines_read_as_before() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::shader("vertex", b"hot quad vs");
        let ps = super::super::shader("pixel", b"hot quad ps");
        for dual in [false, true] {
            let twin = super::super::quad_mask::twin_of(&ps, 0b0101);
            let e = Entry::graphics(&[vs.clone(), twin], &[97], None, 4, &[], dual);
            let line = e.format();
            let tail = if dual { "|dual|quad:5" } else { "|quad:5" };
            assert!(line.ends_with(&format!("pixel:{}{tail}", ps.hash())), "{line}");
            assert_eq!(parse_line(&line), Some(e.clone()));
            let plain = Entry::graphics(&[vs.clone(), ps.clone()], &[97], None, 4, &[], dual);
            assert_ne!(plain, e);
            assert_eq!(parse_line(&plain.format()), Some(plain.clone()));
            assert!(!plain.format().contains("quad"));
            assert_eq!(e.hashes(), plain.hashes(), "a twin needs its source's container");
        }
        let discard = super::super::quad_mask::discard_only_twin(0b1010);
        let e = Entry::graphics(&[vs.clone(), discard], &[], Some(130), 4, &[], false);
        assert_eq!(parse_line(&e.format()), Some(e.clone()));
        assert_eq!(e.hashes(), vec![vs.hash()]);
        assert!(missing_lines(&[e], &HashMap::from([(vs.hash().to_owned(), vec![])])).is_empty());
        for bad in [
            "hot-pipeline|g|97|-|3|-|pixel:5fdfc8d9993a7b3b|quad:f",
            "hot-pipeline|g|97|-|3|-|pixel:5fdfc8d9993a7b3b|quad:zz",
            "hot-pipeline|g|97|-|3|-|vertex:5fdfc8d9993a7b3b|quad:5",
            "hot-pipeline|g|97|-|3|-|pixel:5fdfc8d9993a7b3b|quad:5|dual",
        ] {
            assert_eq!(parse_line(bad), None, "{bad}");
        }
    }

    /// A book of fixed-mask lines names one twin a program once masks are read at run time.
    #[test]
    fn old_mask_lines_map_to_the_one_dynamic_twin() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::shader("vertex", b"hot dyn vs");
        let ps = super::super::shader("pixel", b"hot dyn ps");
        let entry = |ps: &Arc<Shader>, dual| Entry::graphics(&[vs.clone(), ps.clone()], &[97], None, 4, &[], dual);
        let masks = [1u8, 2, 4, 8, 7, 0xb, 0xd, 0xe, 6, 9];
        let mut book = format!("{}\n", entry(&ps, false).format());
        for dual in [false, true] {
            for m in masks {
                book += &format!("{}\n", entry(&super::super::quad_mask::twin_of(&ps, m), dual).format());
            }
        }
        let twin = super::super::quad_mask::twin_of(&ps, DYNAMIC);
        let want = vec![entry(&ps, false), entry(&twin, false), entry(&twin, true)];
        assert_eq!(parse_text_in(&book, true), want);
        assert_eq!(parse_text_in(&book, false).len(), 21, "fixed masks: a line is a twin");
        // Its own lines read back, and mean nothing to a run with fixed masks.
        assert!(want[1].format().ends_with("|quad:dyn") && want[2].format().ends_with("|dual|quad:dyn"));
        for e in &want[1..] {
            assert_eq!(parse_line_in(&e.format(), true).as_ref(), Some(e));
            assert_eq!(parse_line_in(&e.format(), false), None);
            assert_eq!(e.hashes(), want[0].hashes(), "a twin needs its source's container");
        }
        let discard = entry(&super::super::quad_mask::discard_only_twin(6), false);
        let one = entry(&super::super::quad_mask::discard_only_twin(DYNAMIC), false);
        assert_eq!(parse_line_in(&discard.format(), true), Some(one));
    }

    #[test]
    fn missing_lines_name_each_absent_stage_and_hash() {
        let _serial = crate::test_serial::lock();
        let a = Entry::Compute { hash: "aaaaaaaaaaaaaaaa".into() };
        let have: HashMap<String, Vec<u8>> =
            [("5fdfc8d9993a7b3b".to_owned(), vec![1u8])].into_iter().collect();
        let lines = missing_lines(&[a, gfx()], &have);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("absent [compute:aaaaaaaaaaaaaaaa]"));
        assert!(lines[1].starts_with("absent [pixel:a65d3d1c7388e353]"));
        assert!(missing_lines(&[gfx()], &HashMap::from([
            ("5fdfc8d9993a7b3b".to_owned(), vec![]),
            ("a65d3d1c7388e353".to_owned(), vec![]),
        ])).is_empty());
    }

    #[test]
    fn text_keeps_first_seen_order_and_drops_duplicates() {
        let _serial = crate::test_serial::lock();
        let a = Entry::Compute { hash: "aaaaaaaaaaaaaaaa".into() };
        let text = format!("{}\nnoise\n{}\n{}\n{}\n", a.format(), gfx().format(), a.format(), gfx().format());
        assert_eq!(parse_text(&text), vec![a.clone(), gfx()]);
        let h = hashes(&parse_text(&text));
        assert_eq!(h.len(), 3);
        assert!(h.contains("aaaaaaaaaaaaaaaa"));
    }

    #[test]
    fn parse_text_canonicalizes_and_dedups_only_two_stage_mesh_or_vertex_pixel_pairs() {
        let _serial = crate::test_serial::lock();
        let ms_fwd = "hot-pipeline|g|43,37,37,37,83,37|130|4|-|mesh:fcdf658700000000,pixel:39d834b100000000";
        let ms_rev = "hot-pipeline|g|43,37,37,37,83,37|130|4|-|pixel:39d834b100000000,mesh:fcdf658700000000";
        let vs_fwd = "hot-pipeline|g||124|4|-|vertex:6346548b5a3ac1a9,pixel:3e5e04aa56f3ceac";
        let vs_rev = "hot-pipeline|g||124|4|-|pixel:3e5e04aa56f3ceac,vertex:6346548b5a3ac1a9";
        let ms_dual = format!("{ms_rev}|dual");
        let ms_quad = format!("{ms_rev}|quad:5");
        let ms_dual_quad = format!("{ms_rev}|dual|quad:5");
        let ms_dual_quad_fwd = format!("{ms_fwd}|dual|quad:5");
        let three_rev = "hot-pipeline|g|97|130|4|-|pixel:39d834b100000000,mesh:fcdf658700000000,amplification:aaaaaaaaaaaaaaaa";
        let hull_rev = "hot-pipeline|g|97|130|4|-|pixel:39d834b100000000,hull:fcdf658700000000";
        let text = [
            ms_rev,
            ms_fwd,
            vs_rev,
            vs_fwd,
            &ms_dual,
            &ms_quad,
            &ms_dual_quad,
            &ms_dual_quad_fwd,
            three_rev,
            hull_rev,
        ]
        .join("\n");
        let parsed: Vec<String> = parse_text(&text).into_iter().map(|e| e.format()).collect();
        assert_eq!(
            parsed,
            vec![
                ms_fwd.to_owned(),
                vs_fwd.to_owned(),
                format!("{ms_fwd}|dual"),
                format!("{ms_fwd}|quad:5"),
                format!("{ms_fwd}|dual|quad:5"),
                three_rev.to_owned(),
                hull_rev.to_owned(),
            ]
        );
        let vs = super::super::shader("vertex", b"hot canon vs");
        let ps = super::super::shader("pixel", b"hot canon ps");
        let ms = super::super::shader("mesh", b"hot canon ms");
        assert_eq!(
            Entry::graphics(&[ps.clone(), vs.clone()], &[97], None, 4, &[], false),
            Entry::graphics(&[vs, ps.clone()], &[97], None, 4, &[], false),
        );
        assert_eq!(
            Entry::graphics(&[ps.clone(), ms.clone()], &[97], None, 4, &[], true),
            Entry::graphics(&[ms, ps], &[97], None, 4, &[], true),
        );
    }
}
