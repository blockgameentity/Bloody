//! `image_store`s in the whole-workgroup diff (`ARCHDIFF_IMAGES=1`). Without it a program whose
//! output is a storage image matches whatever it writes: nothing of it is compared.
//!
//! 2D, 3D and 2D-array stores, by coordinate (which image is not told apart; a 3D one needs its
//! descriptor named in `ARCHDIFF_SLOT3D`, or the translation skips the store). The reference keeps the dmask
//! channels of each store, the translation's `OpImageWrite` its whole texel.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use victory_shader::gfx10::{Fields, Operand};

use super::native::Native;
use super::run::{near, same};
use super::wg::Tally;

pub(super) type Texels = BTreeMap<[u32; 3], Vec<[Option<u32>; 4]>>;

thread_local! {
    static NATIVE: RefCell<Option<Texels>> = const { RefCell::new(None) };
    static TRANSLATED: RefCell<Texels> = const { RefCell::new(BTreeMap::new()) };
    /// The translation's stores of the last [`compare`], for a test that knows what they must be.
    pub(super) static LAST: RefCell<Texels> = const { RefCell::new(BTreeMap::new()) };
    static SKIPPED: RefCell<BTreeSet<&'static str>> = const { RefCell::new(BTreeSet::new()) };
}

/// Starts recording both sides, if asked for.
pub(super) fn start() {
    let on = std::env::var_os("ARCHDIFF_IMAGES").is_some();
    NATIVE.with(|n| *n.borrow_mut() = on.then(Texels::new));
    TRANSLATED.with(|t| t.borrow_mut().clear());
    SKIPPED.with(|s| s.borrow_mut().clear());
}

/// The reference's current lane runs `image_store`.
pub(super) fn native(n: &Native, f: &Fields) -> Result<(), String> {
    if NATIVE.with(|m| m.borrow().is_none()) || n.wave.exec >> n.lane & 1 == 0 {
        return Ok(());
    }
    let Fields::Image { data: Operand::Vector { reg, .. }, addr, dmask, dim, a16, d16, .. } = f else { return Ok(()) };
    let deep = matches!(*dim & 7, 2 | 5);
    if !(deep || *dim & 7 == 1) || *d16 {
        SKIPPED.with(|s| s.borrow_mut().insert(if *d16 { "d16" } else { "1D, cube or MSAA" }));
        return Ok(());
    }
    let word = |k: usize| match addr.as_slice() {
        [Operand::Vector { reg, .. }] => n.read(&Operand::Vector { reg: reg.wrapping_add(k as u8), dwords: 1 }),
        many => n.read(&many[k.min(many.len() - 1)]),
    };
    let at = if *a16 {
        let w = word(0)?;
        [w & 0xffff, w >> 16, if deep { word(1)? & 0xffff } else { 0 }]
    } else {
        [word(0)?, word(1)?, if deep { word(2)? } else { 0 }]
    };
    let mut texel = [None; 4];
    let mut packed = 0;
    for (channel, slot) in texel.iter_mut().enumerate() {
        if dmask >> channel & 1 == 0 {
            continue;
        }
        *slot = Some(n.read(&Operand::Vector { reg: reg + packed, dwords: 1 })?);
        packed += 1;
    }
    NATIVE.with(|m| m.borrow_mut().get_or_insert_default().entry(at).or_default().push(texel));
    Ok(())
}

/// The translation's `OpImageWrite`.
pub(super) fn translated(coord: [u32; 3], texel: [u32; 4]) {
    TRANSLATED.with(|t| t.borrow_mut().entry(coord).or_default().push(texel.map(Some)));
}

/// Adds a mismatch class per kind of difference, and says how many stores were compared.
pub(super) fn compare(out: &mut Tally) {
    let Some(native) = NATIVE.with(|n| n.borrow_mut().take()) else { return };
    let translated = TRANSLATED.with(|t| std::mem::take(&mut *t.borrow_mut()));
    LAST.with(|l| l.borrow_mut().clone_from(&translated));
    let near_ok = std::env::var_os("ARCHDIFF_NEAR").is_some();
    let count = |m: &Texels| m.values().map(Vec::len).sum::<usize>();
    // A picture of zeros agrees whatever the program did: say how much there was to disagree on.
    let words = || native.values().flatten().flatten().flatten().filter(|w| **w != 0);
    println!(
        "  images: {} native stores ({} words not 0, {} distinct), {} translated, skipped {:?}",
        count(&native),
        words().count(),
        words().collect::<BTreeSet<_>>().len(),
        count(&translated),
        SKIPPED.with(|s| s.borrow().clone())
    );
    for at in native.keys().chain(translated.keys()).collect::<BTreeSet<_>>() {
        let (x, y) = (native.get(at), translated.get(at));
        let (Some(x), Some(y)) = (x, y) else {
            let kind = if x.is_some() { "missing" } else { "extra" };
            out.add(format!("image:{kind}"), format!("{at:?}"), 0);
            continue;
        };
        if x.len() != y.len() {
            out.add("image:count".into(), format!("{at:?} native {} translated {}", x.len(), y.len()), 0);
            continue;
        }
        let agree = |a: &[Option<u32>; 4], b: &[Option<u32>; 4]| {
            a.iter().zip(b).all(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => same(*a, *b) || near_ok && near(*a, *b),
                _ => true,
            })
        };
        if !x.iter().zip(y).all(|(a, b)| agree(a, b)) {
            out.add("image:value".into(), format!("{at:?} native {:x?} translated {:x?}", x[0], y[0]), 0);
        }
    }
}
