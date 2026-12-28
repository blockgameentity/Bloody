//! Which compute pipelines may write memory ([`Barriers::Exact`](super::Barriers::Exact)).
//!
//! A span of indirect dispatches shares one clamp batch that reads every record at the span's
//! first dispatch. That is only the same as reading each record when its dispatch is reached if
//! no earlier dispatch of the span wrote it. The CPU cannot see the addresses a dispatch writes
//! (they come from root tables at run time), so the rule is by *pipeline*: a pipeline whose
//! module has no store, atomic or image write can be ignored; any other may have written the
//! record, and the span ends in front of the next indirect dispatch.
//!
//! The scan reads the module's instructions: stores and atomics through a pointer whose type is
//! `Uniform`, `StorageBuffer` or `PhysicalStorageBuffer`, `OpImageWrite` / image texel pointers
//! (a typed buffer UAV is an image), and anything it cannot classify counts as a write.

use std::collections::HashMap;

use parking_lot::RwLock;

const MAGIC: u32 = 0x0723_0203;

/// What a module may write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Writes {
    /// A store or atomic through a buffer pointer (or something unclassified).
    pub pointer: bool,
    /// An image write or image atomic (typed UAVs, buffer texels included).
    pub image: bool,
}

impl Writes {
    /// Whether the module may write memory a later indirect record lives in.
    pub fn any(self) -> bool {
        self.pointer || self.image
    }
}

fn buffer_class(class: u32) -> bool {
    // Uniform, CrossWorkgroup, StorageBuffer, PhysicalStorageBuffer.
    matches!(class, 2 | 5 | 12 | 5349)
}

/// What the module's instructions can write. A malformed module may write everything.
pub fn scan(words: &[u32]) -> Writes {
    if super::blood::enabled()
        && let Some((pointer, image)) = super::blood::spirv_writes(words)
    {
        return Writes { pointer, image };
    }
    scan_rust(words)
}

fn scan_rust(words: &[u32]) -> Writes {
    let all = Writes { pointer: true, image: true };
    if words.len() < 5 || words[0] != MAGIC {
        return all;
    }
    // Pass 1: pointer types, and the capability that hides pointer types from us.
    let mut ptr_class: HashMap<u32, u32> = HashMap::new();
    let mut texel_buffers = false;
    let mut i = 5;
    while i < words.len() {
        let (count, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        if count == 0 || i + count > words.len() {
            return all;
        }
        match op {
            // OpTypePointer: id, storage class, type.
            32 if count >= 4 => {
                ptr_class.insert(words[i + 1], words[i + 2]);
            }
            // OpTypeImage: id, sampled type, Dim. Dim 5 is a texel buffer, memory a record can live in.
            25 if count >= 4 && words[i + 3] == 5 => {
                texel_buffers = true;
            }
            // OpCapability TransformFeedback (53) or UntypedPointersKHR (4473): unclassified writes.
            17 if count >= 2 && matches!(words[i + 1], 53 | 4473) => return all,
            _ => {}
        }
        i += count;
    }
    // Pass 2: ids whose result type is a pointer type.
    let mut class_of: HashMap<u32, u32> = HashMap::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        if count >= 3
            && let Some(c) = ptr_class.get(&words[i + 1])
        {
            class_of.insert(words[i + 2], *c);
        }
        i += count;
    }
    // Pass 3: the writes.
    let mut out = Writes::default();
    let through = |ptr: u32, out: &mut Writes| match class_of.get(&ptr) {
        Some(c) => out.pointer |= buffer_class(*c),
        None => out.pointer = true,
    };
    let mut i = 5;
    while i < words.len() {
        let (count, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        match op {
            // OpStore, OpCopyMemory(Sized), OpAtomicStore: the target is the first operand.
            62..=64 | 228 if count >= 2 => through(words[i + 1], &mut out),
            // Atomics with a result (exchange .. xor): type, id, pointer.
            229..=242 if count >= 4 => through(words[i + 3], &mut out),
            // OpImageTexelPointer, OpImageWrite.
            60 | 99 if texel_buffers => out.image = true,
            // Float atomics and other extension atomics: unclassified.
            6032..=6040 | 5334..=5350 => out.pointer = true,
            _ => {}
        }
        i += count;
    }
    out
}

static BOOK: RwLock<Option<HashMap<u64, Writes>>> = RwLock::new(None);

/// Records what compute or single-stage pipeline `handle` (raw `VkPipeline`) may write.
pub fn register(handle: u64, words: &[u32]) {
    if handle == 0 {
        return;
    }
    BOOK.write().get_or_insert_with(HashMap::new).insert(handle, scan(words));
}

/// Records that `handle` (e.g. a vertex-input or fragment-output library with no shaders)
/// writes no buffer memory.
pub fn register_none(handle: u64) {
    if handle == 0 {
        return;
    }
    BOOK.write().get_or_insert_with(HashMap::new).insert(handle, Writes::default());
}

/// Records the union of what all shader modules of graphics pipeline `handle` may write.
pub fn register_many<'a>(handle: u64, modules: impl IntoIterator<Item = &'a [u32]>) {
    if handle == 0 {
        return;
    }
    let mut combined = Writes::default();
    let mut any = false;
    for words in modules {
        any = true;
        let w = scan(words);
        combined.pointer |= w.pointer;
        combined.image |= w.image;
        if combined.pointer && combined.image {
            break;
        }
    }
    if any {
        BOOK.write().get_or_insert_with(HashMap::new).insert(handle, combined);
    }
}

/// Records the union of what linked pipeline library `parts` may write for `handle`.
pub fn register_merged(handle: u64, parts: &[u64]) {
    if handle == 0 {
        return;
    }
    let mut book = BOOK.write();
    let map = book.get_or_insert_with(HashMap::new);
    let mut combined = Writes::default();
    for &part in parts {
        let w = map.get(&part).copied().unwrap_or(Writes { pointer: true, image: true });
        combined.pointer |= w.pointer;
        combined.image |= w.image;
        if combined.pointer && combined.image {
            break;
        }
    }
    map.insert(handle, combined);
}

/// What the pipeline may write; an unknown pipeline may write everything.
pub fn of(handle: u64) -> Writes {
    BOOK.read().as_ref().and_then(|b| b.get(&handle).copied()).unwrap_or(Writes { pointer: true, image: true })
}

/// `VICTORY_DISPATCH_EXACT_SELF=1` (off): an earlier dispatch of the *same* pipeline does not end
/// a span in [`Barriers::Exact`](super::Barriers::Exact). Many indirect dispatches of one kernel
/// in a row (a light list, a particle batch) each take their records from an array an earlier
/// kernel made; a record written by the kernel that reads it would be a chain of dependent
/// dispatches that the title must have separated by a barrier. Unproven on a picture: opt-in.
pub(super) fn same_pipeline_ok() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DISPATCH_EXACT_SELF").is_ok_and(|v| v == "1"))
}

/// Adds `pipeline` to the span's writers when `writes`.
pub(super) fn note_writer(writers: &mut Vec<u64>, writes: bool, pipeline: u64) {
    if writes && !writers.contains(&pipeline) {
        writers.push(pipeline);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(body: &[u32]) -> Vec<u32> {
        let mut m = vec![MAGIC, 0x0001_0500, 0, 100, 0];
        m.extend_from_slice(body);
        m
    }

    #[test]
    fn stores_are_classified_by_the_pointer_storage_class() {
        // ids: 2 = pointer to StorageBuffer, 3 = pointer to Private, 4 / 5 = variables of them.
        let with_store = |target: u32| {
            module(&[
                0x0004_0020, 2, 12, 1, // OpTypePointer StorageBuffer
                0x0004_0020, 3, 6, 1, // OpTypePointer Private
                0x0004_003b, 2, 4, 12, // OpVariable (type 2, id 4)
                0x0004_003b, 3, 5, 6, // OpVariable (type 3, id 5)
                0x0003_003e, target, 9, // OpStore
            ])
        };
        assert!(scan(&with_store(4)).pointer);
        assert!(!scan(&with_store(5)).pointer);
        assert!(scan(&with_store(77)).pointer, "an unclassified pointer is a write");
    }

    #[test]
    fn image_writes_are_found_and_a_bare_module_writes_nothing() {
        let write = [0x0004_0063, 1, 2, 3];
        let buffer_image = [0x0009_0019, 7, 1, 5, 0, 0, 0, 2, 0];
        let plane_image = [0x0009_0019, 7, 1, 1, 0, 0, 0, 2, 0];
        assert!(scan(&module(&[&buffer_image[..], &write[..]].concat())).image);
        assert!(!scan(&module(&[&plane_image[..], &write[..]].concat())).any(), "a texture is not a record memory");
        assert!(!scan(&module(&[0x0001_00fd])).any());
        assert!(scan(&[1, 2, 3]).any());
    }

    #[test]
    fn the_book_defaults_to_may_write() {
        assert!(of(0xdead_beef_0001).any());
        register(0xdead_beef_0002, &module(&[0x0001_00fd]));
        assert!(!of(0xdead_beef_0002).any());
    }

    #[test]
    fn graphics_stage_union_and_library_merge_track_writes() {
        let bare = module(&[0x0001_00fd]);
        let ssbo_store = module(&[
            0x0004_0020, 2, 12, 1, // OpTypePointer StorageBuffer
            0x0004_003b, 2, 4, 12, // OpVariable
            0x0003_003e, 4, 9, // OpStore
        ]);
        let tf_cap = module(&[0x0002_0011, 53]); // OpCapability TransformFeedback
        assert!(scan(&tf_cap).any());

        // Read-only VS + FS graphics pipeline.
        register_many(0xdead_beef_0101, [bare.as_slice(), bare.as_slice()]);
        assert!(!of(0xdead_beef_0101).any());
        // Read-only VS + writing FS graphics pipeline.
        register_many(0xdead_beef_0102, [bare.as_slice(), ssbo_store.as_slice()]);
        assert!(of(0xdead_beef_0102).pointer);

        // Library parts merged into linked pipelines.
        register_none(0xdead_beef_0201); // VI
        register_none(0xdead_beef_0202); // FO
        register(0xdead_beef_0203, &bare); // PreRaster (read-only)
        register(0xdead_beef_0204, &bare); // Fragment (read-only)
        register(0xdead_beef_0205, &ssbo_store); // Fragment (writes)
        register_merged(0xdead_beef_0301, &[0xdead_beef_0201, 0xdead_beef_0202, 0xdead_beef_0203, 0xdead_beef_0204]);
        assert!(!of(0xdead_beef_0301).any());
        register_merged(0xdead_beef_0302, &[0xdead_beef_0201, 0xdead_beef_0202, 0xdead_beef_0203, 0xdead_beef_0205]);
        assert!(of(0xdead_beef_0302).any());
        register_merged(0xdead_beef_0303, &[0xdead_beef_0201, 0xdead_beef_9999]);
        assert!(of(0xdead_beef_0303).any(), "an unknown part keeps may_write");
    }
}
