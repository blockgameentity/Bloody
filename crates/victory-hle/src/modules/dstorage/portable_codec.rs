//! The two decoders a DirectStorage read can need: zlib inflate and BCPack
//! unpack (split out of `portable_exec` for the line cap).

use std::sync::OnceLock;

use victory_blood::bcpack::{LaneTables, supported};
use victory_blood::bcpack_blocks::BlockTables;
use victory_formats::bcpack::{self, Tables};

use super::{E_NOTIMPL, INVALID_DATA};

thread_local! {
    /// Reusable per-worker zlib inflater (~40 KiB window + Huffman tables):
    /// `reset(true)` avoids allocating/zeroing/freeing it on every 64 KiB read.
    static INFLATER: std::cell::RefCell<zlib_rs::Inflate> =
        std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
}

pub(in crate::modules::dstorage) fn inflate_zlib(source: &[u8], out: &mut [u8]) -> Result<usize, i32> {
    INFLATER.with(|cell| {
        let mut state = cell.borrow_mut();
        state.reset(true);
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            _ => Err(INVALID_DATA),
        }
    })
}

pub(super) fn bcpack_tables() -> Result<&'static Tables, i32> {
    #[cfg(test)]
    if let Some(tables) = TEST_TABLES.get() {
        return Ok(tables);
    }
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    TABLES
        .get_or_init(|| Tables::builtin().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|_| E_NOTIMPL)
}

#[cfg(test)]
pub(super) static TEST_TABLES: OnceLock<Tables> = OnceLock::new();

/// The same models as the Blood lane decoder reads them; `None` where Rust decodes: `VICTORY_BLOOD_BCPACK=0`, or a
/// processor without AVX2.
fn bcpack_lanes(tables: &Tables) -> Option<&'static LaneTables> {
    static LANES: OnceLock<Option<Box<LaneTables>>> = OnceLock::new();
    #[cfg(test)]
    static TEST_LANES: OnceLock<Option<Box<LaneTables>>> = OnceLock::new();
    #[cfg(test)]
    let lanes = if TEST_TABLES.get().is_some_and(|t| std::ptr::eq(t, tables)) { &TEST_LANES } else { &LANES };
    #[cfg(not(test))]
    let lanes = &LANES;
    lanes
        .get_or_init(|| {
            let on = std::env::var_os("VICTORY_BLOOD_BCPACK").is_none_or(|v| v != "0") && supported();
            on.then(|| LaneTables::new(tables))
        })
        .as_deref()
}

/// Precomputed tables for the Blood BC1-BC7 block assemblers; `None` where Rust assembles blocks:
/// `VICTORY_BLOOD_BCPACK_BLOCKS=0`, or a processor without AVX2.
fn bcpack_blocks(tables: &Tables) -> Option<&'static BlockTables> {
    static BLOCKS: OnceLock<Option<Box<BlockTables>>> = OnceLock::new();
    #[cfg(test)]
    static TEST_BLOCKS: OnceLock<Option<Box<BlockTables>>> = OnceLock::new();
    #[cfg(test)]
    let blocks = if TEST_TABLES.get().is_some_and(|t| std::ptr::eq(t, tables)) { &TEST_BLOCKS } else { &BLOCKS };
    #[cfg(not(test))]
    let blocks = &BLOCKS;
    blocks
        .get_or_init(|| {
            let on = std::env::var_os("VICTORY_BLOOD_BCPACK_BLOCKS").is_none_or(|v| v != "0") && supported();
            on.then(|| BlockTables::new(tables))
        })
        .as_deref()
}

pub(super) fn unpack_bcpack(source: &[u8], fmt: u8, out: &mut [u8]) -> Result<(), i32> {
    unpack_bcpack_with(bcpack_tables()?, source, fmt, out)
}

fn unpack_bcpack_with(tables: &Tables, source: &[u8], fmt: u8, out: &mut [u8]) -> Result<(), i32> {
    match (bcpack_lanes(tables), bcpack_blocks(tables)) {
        (Some(lanes), Some(blocks)) => {
            if victory_blood::dstorage_fast::enabled() {
                victory_blood::dstorage_fast::decode_bcpack_v2(fmt, source, out, lanes, blocks)
            } else {
                victory_blood::bcpack_blocks::decode_with_blocks(fmt, source, out, lanes, blocks)
            }
        }
        (Some(lanes), None) => victory_blood::bcpack::decode(fmt, source, out, tables, lanes),
        (None, Some(blocks)) => {
            let layout = bcpack::Layout::of(fmt, out.len()).map_err(|_| INVALID_DATA)?;
            let stride = layout.widths.len() * layout.per;
            let mut records = vec![0u8; (out.len() / layout.block) * stride];
            let mut next = source.iter().copied();
            bcpack::schedule(tables, layout.widths, layout.per, out.len() / layout.block, |_| next.next(), &mut records)
                .map_err(|_| INVALID_DATA)?;
            return victory_blood::bcpack_blocks::unpack_records(fmt, &records, stride, out, blocks)
                .map_err(|_| INVALID_DATA);
        }
        (None, None) => bcpack::decode(fmt, source, out, tables),
    }
    .map_err(|_| INVALID_DATA)
}

#[cfg(test)]
#[test]
fn the_switch_decides_who_decodes_and_not_what_comes_out() {
    let tables = bcpack_tables().unwrap();
    let off = std::env::var_os("VICTORY_BLOOD_BCPACK").is_some_and(|v| v == "0");
    let blocks_off = std::env::var_os("VICTORY_BLOOD_BCPACK_BLOCKS").is_some_and(|v| v == "0");
    assert_eq!(bcpack_lanes(tables).is_some(), !off && supported());
    assert_eq!(bcpack_blocks(tables).is_some(), !blocks_off && supported());
    let mut word = 0x9e37_79b9_7f4a_7c15u64;
    let mut decoded = 0;
    for round in 0..2000usize {
        let source: Vec<u8> = (0..round % 700)
            .map(|_| {
                word ^= word << 13;
                word ^= word >> 7;
                word ^= word << 17;
                (word >> 24) as u8
            })
            .collect();
        for bc in [1u8, 3, 4, 5, 6, 7] {
            let len = if matches!(bc, 1 | 4) { 8 } else { 16 } * (1 + round % 5);
            let (mut want, mut got) = (vec![0; len], vec![0; len]);
            let live = bcpack::decode(bc, &source, &mut want, tables).map_err(|_| INVALID_DATA);
            assert_eq!(unpack_bcpack_with(tables, &source, bc, &mut got), live, "BC{bc} round {round}");
            assert!(want == got, "BC{bc} round {round}");
            decoded += usize::from(live.is_ok());
        }
    }
    assert!(decoded > 100, "{decoded}");
}
