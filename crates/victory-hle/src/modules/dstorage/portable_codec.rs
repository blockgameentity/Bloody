//! The two decoders a DirectStorage read can need: zlib inflate and BCPack
//! unpack (split out of `portable_exec` for the line cap).

use std::sync::OnceLock;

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

pub(super) fn unpack_bcpack(source: &[u8], fmt: u8, out: &mut [u8]) -> Result<(), i32> {
    let tables = bcpack_tables()?;
    bcpack::decode(fmt, source, out, tables).map_err(|_| INVALID_DATA)
}
