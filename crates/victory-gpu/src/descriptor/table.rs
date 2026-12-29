//! The table of views and the two words that name an entry of it.

use super::*;
use super::numbers::{self, Numbers};

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
pub(super) struct Views {
    /// Each entry's view and generation.
    pub(super) list: Vec<(View, u32)>,
    /// Where each live view is in `list` ([`numbers`]).
    pub(super) index: Numbers<View>,
    /// Entries naming each resource.
    pub(super) by_resource: rustc_hash::FxHashMap<usize, Vec<u32>>,
    pub(super) free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    pub(super) shapes: Vec<Shape>,
    pub(super) shape_index: Numbers<Shape>,
    /// Entries of views that no resource releases (constant buffer views
    /// and views of placed memory that did not fit a record), oldest first,
    /// with the generation each was made at: past [`ownerless_cap`] the
    /// oldest is freed, so they cannot grow for the whole run.
    pub(super) ownerless: std::collections::VecDeque<(u32, u32)>,
}

impl Views {
    pub(super) fn new() -> Self {
        Self::with_index(numbers::slim())
    }

    pub(super) fn with_index(slim: bool) -> Self {
        Self {
            list: Vec::new(),
            index: Numbers::new(slim),
            by_resource: rustc_hash::FxHashMap::default(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: Numbers::new(slim),
            ownerless: std::collections::VecDeque::new(),
        }
    }
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
pub(super) static VIEWS: std::sync::OnceLock<parking_lot::RwLock<Views>> = std::sync::OnceLock::new();

/// How many table entries of views without a resource are kept
/// ([`Views::ownerless`]). Once the shapes of placed views are full (the
/// title makes far more of them than it has kinds of textures: 4,194,304
/// after half an hour of play), every placed view it writes becomes such an
/// entry, some 15,000 a second: kept for the run they took 16.7 GB after 70
/// minutes and the frame rate fell by half. A descriptor names the view it
/// was written with for a frame or a few, so the oldest of a million are
/// long out of use; one naming a freed entry reads as stale (no view).
/// `VICTORY_OWNERLESS_VIEWS=<n>` keeps `n` (0: all, as before).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_OWNERLESS_VIEWS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1 << 20)
    })
}
pub(super) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
pub(super) const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
pub(super) const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
pub(super) const CONSTANT: u32 = 1;
pub(super) const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
pub(super) const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
pub(super) const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
pub(super) type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
#[inline]
pub(super) fn inline() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
pub(super) static NAMED_WHOLE: [crate::sharded::Sharded; 2] = [const { crate::sharded::Sharded::new() }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
pub(super) fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
pub(super) fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
pub(super) fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// What a record names: its bytes whole, a shape at an address, or an entry of the table of views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordKind {
    Entry,
    Constant,
    Placed,
}

/// The kind of the record `words` (`None`: no record of ours, or of no view). No table, no lock.
#[inline]
pub(crate) fn record_kind(words: [u32; 3]) -> Option<RecordKind> {
    match (words[0] == VIEW_TAG, words[2] >> KIND_SHIFT) {
        (true, 0) => Some(RecordKind::Entry),
        (true, CONSTANT) => Some(RecordKind::Constant),
        (true, PLACED) => Some(RecordKind::Placed),
        _ => None,
    }
}

/// The address and size of the constant buffer view record `words` names whole (`None`: another kind of
/// record). Pure arithmetic on the words: no table, no lock (`list::stamp_cbv`).
pub(crate) fn constant_view(words: [u32; 3]) -> Option<(u64, u32)> {
    if words[0] != VIEW_TAG || words[2] >> KIND_SHIFT != CONSTANT {
        return None;
    }
    match constant_of(words[1], words[2]) {
        View::Constant(address, size) => Some((address, size)),
        _ => None,
    }
}

/// The shape number and the address of the placed view record `words` names whole (`None`: another kind of
/// record). Pure arithmetic on the words: no table, no lock (`list::stamp_cbv_placed`).
pub(crate) fn placed_record(words: [u32; 3]) -> Option<(u32, u64)> {
    if words[0] != VIEW_TAG || words[2] >> KIND_SHIFT != PLACED {
        return None;
    }
    let payload = payload(words[1], words[2]);
    Some(((payload >> PLACED_ADDRESS_BITS) as u32, payload & ((1 << PLACED_ADDRESS_BITS) - 1)))
}

#[path = "placed_shape_cache.rs"]
pub(super) mod placed_shape_cache;

/// A placed view shape as [`placed_of`](Views::placed_of) builds its view with address 0: whether it is
/// unordered access, the resource description words and the view words. Shapes are only ever appended and
/// never change, so a caller may keep the answer for good (one read lock of the table, on a first sight).
#[inline]
pub(crate) fn placed_shape(shape: u32) -> Option<(bool, [u32; 14], [u32; 16])> {
    if victory_vulkan::command::record_slim_v2::enabled() {
        if let Some(hit) = placed_shape_cache::get(shape) {
            return Some(hit);
        }
        let data = views_read().placed_of_shape(shape, 0).and_then(|v| match v {
            View::Placed(unordered, res, desc) => Some((unordered, res, desc)),
            _ => None,
        })?;
        placed_shape_cache::put(shape, data);
        return Some(data);
    }
    match views_read().placed_of_shape(shape, 0)? {
        View::Placed(unordered, res, desc) => Some((unordered, res, desc)),
        _ => None,
    }
}

/// A placed view's shape and its address.
pub(super) fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
pub(super) fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    pub(super) fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(at) = self.shape_number(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(&shape, at);
        Some(at)
    }

    /// The number of `shape`, if it has one.
    pub(super) fn shape_number(&self, shape: &Shape) -> Option<u32> {
        self.shape_index.get(shape, |n| &self.shapes[n as usize])
    }

    /// The entry of `view`, if it has one.
    pub(super) fn number_of(&self, view: &View) -> Option<u32> {
        self.index.get(view, |i| &self.list[i as usize].0)
    }

    /// The view of placed memory [`placed_words`] named.
    pub(super) fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        self.placed_of_shape((payload >> PLACED_ADDRESS_BITS) as u32, payload & ((1 << PLACED_ADDRESS_BITS) - 1))
    }

    /// The view of shape number `shape` at `address`.
    pub(super) fn placed_of_shape(&self, shape: u32, address: u64) -> Option<View> {
        let &(unordered, resource, rest) = self.shapes.get(shape as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    pub(super) fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let i = self.number_of(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    pub(super) fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept(view, ownerless_cap())
    }

    /// [`entry`](Self::entry), keeping at most `cap` entries of views
    /// without a resource (0: all).
    pub(super) fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        let ownerless = view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let (words, fresh) = self.entry_made(view);
        if ownerless && fresh {
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                let (i, generation) = self.ownerless.pop_front().expect("longer than cap");
                self.free_ownerless(i, generation);
            }
        }
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since).
    pub(super) fn free_ownerless(&mut self, i: u32, generation: u32) {
        let Views { list, index, free, .. } = self;
        let Some((view, current)) = list.get_mut(i as usize) else {
            return;
        };
        if *current != generation || !index.remove(view, i) {
            return;
        }
        *current = ((generation + 1) & GENERATIONS).max(1);
        note_freed(i);
        free.push(i);
    }

    pub(super) fn entry_made(&mut self, view: View) -> ([u32; 2], bool) {
        if let Some(i) = self.number_of(&view) {
            return ([i, self.list[i as usize].1], false);
        }
        let i = match self.free.pop() {
            Some(i) => {
                self.list[i as usize].0 = view.clone();
                i
            }
            None => {
                self.list.push((view.clone(), 1));
                self.list.len() as u32 - 1
            }
        };
        for r in view.resources().into_iter().filter(|&r| r != 0) {
            self.by_resource.entry(r).or_default().push(i);
        }
        self.index.insert(&view, i);
        ([i, self.list[i as usize].1], true)
    }
}

/// Returns the shape number for `shape`, consulting the thread-local cache
/// before taking `VIEWS`.
#[inline]
pub(super) fn shape_id(shape: Shape) -> Option<u32> {
    if shape_cache::enabled() {
        if let Some(n) = shape_cache::get(&shape) {
            return Some(n);
        }
        let known = views_read().shape_number(&shape);
        let n = known.or_else(|| views_write().shape(shape))?;
        shape_cache::put(&shape, n);
        Some(n)
    } else {
        let known = views_read().shape_number(&shape);
        known.or_else(|| views_write().shape(shape))
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
pub(super) fn words_for(view: View) -> [u32; 2] {
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].add(1);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0
                    && let Some(shape) = shape_id(shape)
                {
                    NAMED_WHOLE[1].add(1);
                    return placed_words(shape, address);
                }
            }
            _ => {}
        }
    }
    if entry_cache::enabled() && entry_cache::eligible(&view) {
        if let Some(words) = entry_cache::get(&view) {
            return words;
        }
        // The count of frees is read under the lock that frees take alone, so it matches the words.
        let (words, frees) = {
            let views = views_read();
            match views.entry_of(&view) {
                Some(words) => (words, entry_frees(words[0])),
                None => {
                    drop(views);
                    let mut views = views_write();
                    let words = views.entry(view.clone());
                    (words, entry_frees(words[0]))
                }
            }
        };
        entry_cache::put(view, words, frees);
        return words;
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

#[inline]
fn views_lock() -> &'static parking_lot::RwLock<Views> {
    VIEWS.get_or_init(|| parking_lot::RwLock::new(Views::new()))
}

#[inline]
pub(super) fn views_read() -> parking_lot::MappedRwLockReadGuard<'static, Views> {
    let lock = views_lock();
    let guard = match lock.try_read() {
        Some(views) => views,
        None => {
            let started = std::time::Instant::now();
            let views = lock.read();
            waited(1, started);
            views
        }
    };
    parking_lot::RwLockReadGuard::map(guard, |v| v)
}

#[inline]
pub(super) fn views_write() -> parking_lot::RwLockWriteGuard<'static, Views> {
    let lock = views_lock();
    match lock.try_write() {
        Some(views) => views,
        None => {
            let started = std::time::Instant::now();
            let views = lock.write();
            waited(1, started);
            views
        }
    }
}

/// `views.*`: what the table holds, for the counters file.
pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    let Some(views) = VIEWS.get().map(|v| v.read()) else { return };
    let list = views.list.capacity() * size_of::<(View, u32)>();
    let shapes = views.shapes.capacity() * size_of::<Shape>();
    for (name, n) in [
        ("slim", usize::from(matches!(views.index, Numbers::Slim(_)))),
        ("entries", views.index.len()),
        ("shapes", views.shapes.len()),
        ("list_bytes", list + shapes),
        ("index_bytes", views.index.bytes() + views.shape_index.bytes()),
    ] {
        out.push((format!("views.{name}"), n as u64));
    }
}
