use super::*;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

type CbLogEntry = (u8, u64, u64, u64, u64);

static TEST_LOCK: Mutex<()> = Mutex::new(());
static CB_RET_POOL: AtomicUsize = AtomicUsize::new(0);
static CB_LOG: Mutex<Vec<CbLogEntry>> = Mutex::new(Vec::new());

extern "win64" fn fake_cb_l1(ctx: u64, slot: u64, old_obj: u64, bytes: u64) -> u64 {
    CB_LOG.lock().push((1, ctx, slot, old_obj, bytes));
    let pool = CB_RET_POOL.load(SeqCst) as *const u64;
    // Alternate returning NULL and returning a valid object from the pool.
    if slot & 3 == 0 {
        0
    } else {
        unsafe { *pool.add((slot as usize) & 63) }
    }
}

extern "win64" fn fake_cb_l3(ctx: u64, slot: u64, old_obj: u64, bytes: u64) -> u64 {
    CB_LOG.lock().push((3, ctx, slot, old_obj, bytes));
    let pool = CB_RET_POOL.load(SeqCst) as *const u64;
    if slot & 5 == 0 {
        0
    } else {
        unsafe { *pool.add((slot as usize) & 63) }
    }
}

/// A dirty word: 0, or the size a refresh copies (any `u16`).
fn dirty(rng: &mut Rng) -> u16 {
    if rng.next() & 15 == 0 { (rng.next() as u16).max(1) } else { 0 }
}

struct Fixture {
    block_mem: Vec<u64>,
    block: u64,
    objs: Vec<u64>,
    obj_mem: Vec<[u64; 10]>,
    descs: Vec<[u8; 32]>,
    def_l1: Box<[u64; 5]>,
    def_l2: Box<[u64; 5]>,
    def_l3: Box<[u64; 1]>,
    spec: Spec,
}

impl Fixture {
    fn new(rng: &mut Rng, template: &Spec) -> Self {
        let mut descs = vec![[0u8; 32]; 128];
        for d in &mut descs {
            for b in d.iter_mut() {
                *b = rng.next() as u8;
            }
        }
        let mut obj_mem = vec![[0u64; 10]; 64];
        for (i, o) in obj_mem.iter_mut().enumerate() {
            // `+0x18` is word 3; `+0x38` is word 7.
            o[3] = descs[i % descs.len()].as_ptr() as u64;
            o[7] = descs[(i * 3 + 17) % descs.len()].as_ptr() as u64;
        }
        let objs: Vec<u64> = obj_mem.iter().map(|o| o.as_ptr() as u64).collect();

        let mut def_l1 = Box::new([0u64; 5]);
        let mut def_l2 = Box::new([0u64; 5]);
        for i in 0..5 {
            def_l1[i] = descs[80 + i].as_ptr() as u64;
            def_l2[i] = descs[90 + i].as_ptr() as u64;
        }
        let def_l3 = Box::new([descs[100].as_ptr() as u64]);

        // Allocate enough room for `block - 0x12780 .. block + 64`.
        let block_mem = vec![0u64; 0x13000 / 8];
        let block = unsafe { block_mem.as_ptr().add(0x12800 / 8) } as u64;

        let base = 0usize;
        let spec = Spec {
            name: template.name,
            rva: template.rva,
            ctx_sub: template.ctx_sub,
            l1_dirty_sub: template.l1_dirty_sub,
            l1_obj_sub: template.l1_obj_sub,
            l1_cb_rva: (fake_cb_l1 as *const () as usize).wrapping_sub(base),
            l2_obj_sub: template.l2_obj_sub,
            l3_dirty_sub: template.l3_dirty_sub,
            l3_obj_sub: template.l3_obj_sub,
            l3_cb_rva: (fake_cb_l3 as *const () as usize).wrapping_sub(base),
            l1_default_rva: (def_l1.as_ptr() as usize).wrapping_sub(base),
            l2_default_rva: (def_l2.as_ptr() as usize).wrapping_sub(base),
            l3_default_rva: (def_l3.as_ptr() as usize).wrapping_sub(base),
        };

        Self { block_mem, block, objs, obj_mem, descs, def_l1, def_l2, def_l3, spec }
    }

    fn seed(&mut self, rng: &mut Rng) {
        // Real non-overlapping binding-block capacities:
        // l1_obj: 0x3980 B (1840 u64), l2_obj: 0x1b80 B (880 u64), l3_obj: 0x0cc0 B (408 u64),
        // l1_dirty: 0x0ec0 B (1888 u16), l3_dirty: >= 408 u16.
        self.block_mem.fill(0);
        let b = self.block as usize;
        for slot in 0..1840usize {
            let p1 = if rng.next() & 7 == 0 { 0 } else { self.objs[(rng.next() as usize) & 63] };
            unsafe {
                *((b - self.spec.l1_obj_sub) as *mut u64).add(slot) = p1;
                *((b - self.spec.l1_dirty_sub) as *mut u16).add(slot) = dirty(rng);
            }
        }
        for slot in 0..880usize {
            let p2 = if rng.next() & 7 == 0 { 0 } else { self.objs[(rng.next() as usize) & 63] };
            unsafe { *((b - self.spec.l2_obj_sub) as *mut u64).add(slot) = p2 };
        }
        for slot in 0..408usize {
            let p3 = if rng.next() & 7 == 0 { 0 } else { self.objs[(rng.next() as usize) & 63] };
            unsafe {
                *((b - self.spec.l3_obj_sub) as *mut u64).add(slot) = p3;
                *((b - self.spec.l3_dirty_sub) as *mut u16).add(slot) = dirty(rng);
            }
        }
    }
}

fn check_spec(template: &Spec, seed: u64, native: Option<&Native>) {
    let _guard = TEST_LOCK.lock();
    assert!(cpu_supported(), "test host must support AVX2+BMI1");
    let mut rng = Rng(seed);
    let mut f_ref = Fixture::new(&mut rng, template);

    if let Some(native) = native {
        native.place(&f_ref);
    }

    // Run 300 randomized layouts against the exact same fixture cloned per iteration.
    for round in 0..300usize {
        let mut r_iter = Rng(seed ^ ((round as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        f_ref.seed(&mut r_iter);
        let snap = f_ref.block_mem.clone();

        let (n1, n2, n3) = (
            (r_iter.next() % 48) as u8,
            (r_iter.next() % 32) as u8,
            (r_iter.next() % 32) as u8,
        );
        let total = n1 as usize + n2 as usize + n3 as usize;
        let mut layout = vec![0u8; 0x18 + total * 4];
        layout[0xb] = n1;
        layout[0xd] = n2;
        layout[0xf] = n3;
        for i in 0..total {
            let (base_i, cap) = if i < n1 as usize {
                (0usize, 1840u64)
            } else if i < n1 as usize + n2 as usize {
                (n1 as usize, 880u64)
            } else {
                (n1 as usize + n2 as usize, 408u64)
            };
            // Mix slot aliasing, dest aliasing, bit-15 cmovs, and bextr(0x20c) default indices.
            let slot = if i > base_i && r_iter.next() & 7 == 0 {
                // Deliberate slot alias within the same loop to verify dirty-clearing + callback ordering.
                let prev = u32::from_le_bytes(layout[0x18 + (i - 1) * 4..0x18 + i * 4].try_into().unwrap());
                prev & 0x7ff
            } else {
                (r_iter.next() % cap) as u32
            };
            let def_bits = ((r_iter.next() & 0xf) as u32) << 12;
            let dst_slot = ((r_iter.next() & 0x3ff) as u32) << 16;
            let cmd = slot | def_bits | dst_slot;
            layout[0x18 + i * 4..0x18 + (i + 1) * 4].copy_from_slice(&cmd.to_le_bytes());
        }

        let mut dst_ref = vec![0xa5u8; 0x8000];
        let mut dst_fast = vec![0xa5u8; 0x8000];
        CB_RET_POOL.store(f_ref.objs.as_ptr() as usize, SeqCst);

        // Reference scalar run.
        CB_LOG.lock().clear();
        let (at, table) = (layout.as_ptr() as u64, dst_ref.as_mut_ptr() as u64);
        match native {
            Some(native) => native.fill()(f_ref.block, at, table),
            None => unsafe { fill_scalar(0, &f_ref.spec, f_ref.block, at, table) },
        }
        let after_ref_block = f_ref.block_mem.clone();
        let ref_cb = CB_LOG.lock().clone();

        // Restore exact initial block state and run AVX2 pipelined version.
        f_ref.block_mem.copy_from_slice(&snap);
        CB_LOG.lock().clear();
        unsafe { fill_avx2(0, &f_ref.spec, f_ref.block, layout.as_ptr() as u64, dst_fast.as_mut_ptr() as u64, false) };
        let fast_cb = CB_LOG.lock().clone();

        assert_eq!(dst_fast, dst_ref, "{} round {round}: dest buffer mismatch", template.name);
        assert_eq!(f_ref.block_mem, after_ref_block, "{} round {round}: block state mismatch", template.name);
        assert_eq!(fast_cb, ref_cb, "{} round {round}: callback sequence mismatch", template.name);
    }
    let _ = (&f_ref.obj_mem, &f_ref.def_l1, &f_ref.def_l2, &f_ref.def_l3, &f_ref.descs);
}

#[test]
fn gfx_avx2_matches_scalar_on_randomized_layouts() {
    check_spec(&GFX_SPEC, 0x1234_5678_9abc_def0, None);
}

#[test]
fn cctx_avx2_matches_scalar_on_randomized_layouts() {
    check_spec(&CCTX_SPEC, 0xfedc_ba98_7654_3210, None);
}

/// The title's own fill function in a sparse stand-in for its image: the machine code at its
/// RVA, its two refresh functions replaced by a jump to the fakes, its default tables filled.
struct Native {
    base: usize,
    spec: Spec,
}

/// Past the last default table.
const IMAGE: usize = 0x760_0000;

impl Native {
    /// `None` without `VICTORY_TITLE_EXE` (the title is not part of this repository).
    fn load(spec: &Spec) -> Option<Self> {
        let exe = std::fs::read(std::env::var_os("VICTORY_TITLE_EXE")?).expect("VICTORY_TITLE_EXE is readable");
        let image = victory_pe::ImageInfo::parse(&exe).expect("VICTORY_TITLE_EXE is a PE image");
        let from = image.rva_to_file_offset(spec.rva as u32).expect("the fill lies in the file") as usize;
        // SAFETY: a fresh private mapping, never unmapped.
        let base = unsafe {
            let prot = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
            let at = libc::mmap(std::ptr::null_mut(), IMAGE, prot, flags, -1, 0);
            assert_ne!(at, libc::MAP_FAILED);
            std::ptr::copy_nonoverlapping(exe.as_ptr().add(from), at.cast::<u8>().add(spec.rva), 0x240);
            at as usize
        };
        Some(Self { base, spec: *spec })
    }

    fn place(&self, f: &Fixture) {
        for (rva, to) in [(self.spec.l1_cb_rva, f.spec.l1_cb_rva), (self.spec.l3_cb_rva, f.spec.l3_cb_rva)] {
            let mut jump = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            jump[6..].copy_from_slice(&(to as u64).to_le_bytes());
            // SAFETY: inside the mapping `load` made.
            unsafe { ((self.base + rva) as *mut [u8; 14]).write_unaligned(jump) };
        }
        // SAFETY: as above; the three tables do not overlap (5, 5 and 1 words).
        unsafe {
            ((self.base + self.spec.l1_default_rva) as *mut [u64; 5]).write_unaligned(*f.def_l1);
            ((self.base + self.spec.l2_default_rva) as *mut [u64; 5]).write_unaligned(*f.def_l2);
            ((self.base + self.spec.l3_default_rva) as *mut [u64; 1]).write_unaligned(*f.def_l3);
        }
    }

    fn fill(&self) -> Note {
        // SAFETY: the title's function, `(block, layout, table)` in the Win64 convention.
        unsafe { std::mem::transmute::<usize, Note>(self.base + self.spec.rva) }
    }
}

/// Against the title's machine code, not our reading of it.
#[test]
fn both_match_the_titles_own_code() {
    for (spec, seed) in [(&GFX_SPEC, 0x0bad_cafe_1234_5678), (&CCTX_SPEC, 0x5ca1_ab1e_8765_4321)] {
        let Some(native) = Native::load(spec) else {
            eprintln!("skipped: VICTORY_TITLE_EXE is not set");
            return;
        };
        check_spec(spec, seed, Some(&native));
    }
}
