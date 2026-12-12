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
//! dual-source variant only (`dual_source`). Rect-list variants are a topology
//! class and need no field of their own. [`build`] runs the same `make` a
//! bind runs (same device, layout and caches), so what it compiles is what
//! the run's async compile would have, and the driver's cache is hit.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::Shader;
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
                format!(
                    "{MARK}g|{}|{}|{topology}|{}|{}{}",
                    join(color.iter().map(i32::to_string).collect(), ","),
                    depth.map_or("-".to_owned(), |d| d.to_string()),
                    if elements.is_empty() {
                        "-".to_owned()
                    } else {
                        join(elements.iter().map(|(f, o, s)| format!("{f}:{o}:{s}")).collect(), ";")
                    },
                    join(shaders.iter().map(|(s, h)| format!("{s}:{h}")).collect(), ","),
                    if *dual { "|dual" } else { "" },
                )
            }
        }
    }

    /// Every shader hash this entry is built from.
    pub fn hashes(&self) -> Vec<&str> {
        match self {
            Entry::Compute { hash } => vec![hash.as_str()],
            Entry::Graphics { shaders, .. } => shaders.iter().map(|(_, h)| h.as_str()).collect(),
        }
    }
}

fn is_hash(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The entry in `line`, wherever the marker sits in it (a log line has a
/// time stamp, a level and a target before it, and maybe colour codes after).
pub fn parse_line(line: &str) -> Option<Entry> {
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
            let dual = match f.next() {
                None => false,
                Some("dual") => true,
                Some(_) => return None,
            };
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
    let mut seen = HashSet::new();
    text.lines()
        .filter_map(parse_line)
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
                    .filter(|(_, h)| !containers.contains_key(h))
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

impl Entry {
    /// The graphics entry a bind of `shaders` in this state stands for.
    pub(crate) fn graphics(
        shaders: &[Arc<Shader>],
        color: &[i32],
        depth: Option<i32>,
        topology: u32,
        elements: &[(u32, u32, u32)],
        dual: bool,
    ) -> Entry {
        Entry::Graphics {
            color: color.to_vec(),
            depth,
            topology,
            elements: elements.to_vec(),
            shaders: shaders.iter().map(|s| (s.stage.to_owned(), s.hash().to_owned())).collect(),
            dual,
        }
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
}
