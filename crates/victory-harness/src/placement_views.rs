//! The `[VIEWS]` blocks of a `--frame-dump` (`VICTORY_DUMP_VIEWS`, `crates/victory-gpu/src/frame_dump/views.rs`),
//! parsed: one block per dispatch or draw, each view slot of the root tables with its placement.
//!
//! ```text
//!     [VIEWS] compute:<hash>(<name>) (block #149)
//!       table0+0xe0 slot 7: len=5990400 stride=4 dev=0x.. full=5990400 room=.. host=0x.. pool=false tiled=false shadow=false
//!       table0+0x100 slot 8: IMAGE srv ...
//!     [VIEWS] compute:<hash>(<name>): same views as block #149
//! ```
//!
//! A repeat names the block it repeats; it is another dispatch with the same tables (and the same bytes
//! over PCIe), so [`Dump::instances`] has one entry per dispatch and [`Dump::blocks`] one per distinct
//! table set. Older dumps have no `(block #k)` marker: every header is its own block.

use std::collections::HashMap;

/// Where a view's bytes are, as the dump flags say.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// A host import: the GPU reads and writes it over PCIe (no flag is true). Dumps from before 2026-12-27 have no
    /// `shadow=`: a view served by a shadow reads as `Host` there, and `pool=true` said only that the address is in the pool.
    Host,
    /// VRAM: a tile (`tiled=true`) or a shadow (`shadow=true`).
    Tile,
    /// A VRAM pool chunk (`pool=true`, not tiled).
    Pool,
    /// A Vulkan image (always VRAM).
    Image,
    /// `len=0`: nothing bound.
    Unbound,
}

impl Place {
    pub fn tag(self) -> &'static str {
        match self {
            Place::Host => "HOST",
            Place::Tile => "TILE",
            Place::Pool => "POOL",
            Place::Image => "IMAGE",
            Place::Unbound => "-",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    /// Root table (`table<N>`).
    pub table: u32,
    /// Byte offset of the slot in the table.
    pub offset: u32,
    pub place: Place,
    /// The stamped length (`len=`): what a shader's range check reads.
    pub bytes: u64,
    pub stride: u64,
    /// A slot past the table's own length (`LIKELY_NEIGHBOR`): not this draw's.
    pub neighbor: bool,
}

/// One dispatch or draw that had a `[VIEWS]` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    /// The pipeline label (`compute:<hash>(<name>)`, `vertex:..+pixel:..`).
    pub label: String,
    /// Index in [`Dump::blocks`] (`None`: the block was left out of the dump's budget).
    pub block: Option<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dump {
    pub blocks: Vec<Vec<View>>,
    pub instances: Vec<Instance>,
}

fn field<'a>(rest: &'a str, key: &str) -> Option<&'a str> {
    rest.split_whitespace().find_map(|t| t.strip_prefix(key)?.strip_prefix('='))
}

fn number(rest: &str, key: &str) -> Option<u64> {
    field(rest, key)?.parse().ok()
}

/// `table0+0xe0 slot 7: <rest>` -> the view.
fn parse_view(line: &str) -> Option<View> {
    let line = line.trim_start().strip_prefix("table")?;
    let (table, line) = line.split_once("+0x")?;
    let (offset, line) = line.split_once(' ')?;
    let (_, rest) = line.split_once(": ")?;
    let (table, offset) = (table.parse().ok()?, u32::from_str_radix(offset, 16).ok()?);
    let neighbor = rest.contains("LIKELY_NEIGHBOR");
    if rest.starts_with("IMAGE") {
        return Some(View { table, offset, place: Place::Image, bytes: 0, stride: 0, neighbor });
    }
    let bytes = number(rest, "len")?;
    let place = if bytes == 0 {
        Place::Unbound
    } else if field(rest, "tiled") == Some("true") || field(rest, "shadow") == Some("true") {
        Place::Tile
    } else if field(rest, "pool") == Some("true") {
        Place::Pool
    } else {
        Place::Host
    };
    Some(View { table, offset, place, bytes, stride: number(rest, "stride").unwrap_or(0), neighbor })
}

/// `label (block #k)` -> `(label, Some(k))`.
fn split_block(header: &str) -> (&str, Option<u32>) {
    if let Some(i) = header.rfind(" (block #")
        && let Some(k) = header[i + 9..].strip_suffix(')').and_then(|k| k.parse().ok())
    {
        return (&header[..i], Some(k));
    }
    (header, None)
}

pub fn parse(text: &str) -> Dump {
    let mut dump = Dump::default();
    // Ordinal in the dump's own numbering -> index in `blocks`.
    let mut ordinal: HashMap<u32, usize> = HashMap::new();
    let mut open = false;
    for line in text.lines() {
        let Some(at) = line.find("[VIEWS] ") else {
            if open && let Some(v) = parse_view(line) {
                if let Some(b) = dump.blocks.last_mut() {
                    b.push(v);
                }
            } else if !line.starts_with("      ") {
                open = false;
            }
            continue;
        };
        open = false;
        let header = line[at + 8..].trim_end();
        if let Some((label, k)) = header.split_once(": same views as block #") {
            let block = k.trim().parse().ok().and_then(|k: u32| ordinal.get(&k).copied());
            dump.instances.push(Instance { label: label.to_owned(), block });
        } else if header.contains(": left out (") || header.contains(": no root tables recorded") {
            let label = header.split_once(": ").map_or(header, |p| p.0);
            dump.instances.push(Instance { label: label.to_owned(), block: None });
        } else {
            let (label, k) = split_block(header);
            dump.blocks.push(Vec::new());
            let index = dump.blocks.len() - 1;
            if let Some(k) = k {
                ordinal.insert(k, index);
            }
            dump.instances.push(Instance { label: label.to_owned(), block: Some(index) });
            open = true;
        }
    }
    dump
}
