use super::*;
use crate::object::{S_OK, slot};

/// What newer titles pass; tests use it throughout, so that reading the
/// placement stays inside the value.
#[repr(C)]
struct Extended(HeapDesc, Placement);

fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
    let extended = Extended(desc, placement);
    create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
}


#[test]
fn a_placed_sampler_heap_names_the_titles_memory() {
    let _serial = crate::test_serial::lock();
    let mut mem = vec![0u64; 2 * 100];
    let at = mem.as_mut_ptr() as u64;
    let desc = HeapDesc { kind: SAMPLERS, count: 100, flags: SHADER_VISIBLE, nodes: 0 };
    let mut h = std::ptr::null();
    assert_eq!(create(desc, Placement { address: at, size: 1600 }, &mut h), S_OK);
    assert_eq!(sampler_heap_of(h), Some(SamplerHeap::Placed { start: at, bytes: 1600 }));
    release(h);
    assert_eq!(create(HeapDesc { flags: 0, ..desc }, Placement { address: at, size: 1600 }, &mut h), S_OK);
    assert_eq!(sampler_heap_of(h), None, "not shader visible");
    release(h);
    assert_eq!(sampler_heap_of(std::ptr::null()), None);
}

#[test]
fn heaps_hold_count_descriptors_from_their_start() {
    let _serial = crate::test_serial::lock();
    let null = std::ptr::null();
    let desc = HeapDesc {
        kind: 0,
        count: 1000,
        flags: 1,
        nodes: 0,
    };
    let none = Placement {
        address: 0,
        size: 0,
    };
    let mut h = null;
    assert_eq!(create(desc, none, &mut h), S_OK);
    let cpu = slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h);
    assert_eq!(cpu % 64, 0);
    assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x50)(h), cpu);
    assert_eq!(increment_size(null, 0), 32);
    // SAFETY: the heap holds 1000 descriptors of 32 bytes.
    unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
    assert_eq!(increment_size(null, 9), 0);
    let bad = HeapDesc { kind: 9, ..desc };
    assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
}


/// Two placed views alike but for the words their kind does not use
/// (the padding after the component mapping, the union's unused tail)
/// are one record; a used word still tells them apart.
#[test]
fn placed_views_ignore_unused_view_words() {
    let _serial = crate::test_serial::lock();
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let null = std::ptr::null();
    let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
    // A structured buffer view: words 4-5 first element, 6 count, 7
    // stride, 8 flags; 3 and 9 are not used.
    let srv = [0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
    // An unordered buffer view: words 2-3 first element, 4 count, 5
    // stride, 6-7 counter offset, 8 flags; 9 is not used.
    let uav = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
    for (unordered, create, desc, unused, used) in [
        (false, create_placed_srv as extern "win64" fn(_, _, _, _), srv, [3usize, 9], 6usize),
        (true, create_placed_uav, uav, [9, 9], 4),
    ] {
        create(null, &resource, &desc, handle);
        let first = slot;
        // Kept as `normal_placed` makes it (a buffer view's first element folded into its address).
        let (r, d) = normal_placed(unordered, resource, desc);
        assert_eq!(view(handle), Some(View::Placed(unordered, r, d)));
        let mut noisy = desc;
        for w in unused {
            noisy[w] = 0xdead_beef;
        }
        create(null, &resource, &noisy, handle);
        assert_eq!(slot, first, "unused words left out");
        let mut other = desc;
        other[used] += 1;
        create(null, &resource, &other, handle);
        assert_ne!(slot, first, "a used word counts");
    }
    // A 2D texture view uses four words of the union (4-7): 8 and 9 go.
    let mut tex = [28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x2000, 0x6, 0, 0, 0, 0];
    create_placed_srv(null, &resource, &tex, handle);
    tex[3] = 0;
    (tex[8], tex[9]) = (0, 0);
    assert_eq!(view(handle), Some(View::Placed(false, resource, tex)));
}

#[test]
fn placed_views_share_resources_across_description_padding() {
    let _serial = crate::test_serial::lock();
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let view_desc = [0u32; 16];
    let null = std::ptr::null();
    let mut resource = [3, 0, 0, 0, 8, 0, 8, 0x10001, 28, 1, 0, 0, 0, 0];
    let expected = resource;
    for (unordered, create) in [
        (false, create_placed_srv as extern "win64" fn(_, _, _, _)),
        (true, create_placed_uav),
    ] {
        create(null, &expected, &view_desc, handle);
        let first = slot;
        resource[1] = 0xaaaa_aaaa;
        resource[13] = 0xbbbb_bbbb;
        create(null, &resource, &view_desc, handle);
        assert_eq!(slot, first);
        assert_eq!(
            view(handle),
            Some(View::Placed(unordered, expected, view_desc))
        );
        let mut other = resource;
        other[12] = 4;
        create(null, &other, &view_desc, handle);
        assert_ne!(slot, first);
    }
}

#[test]
fn views_survive_copies() {
    let _serial = crate::test_serial::lock();
    let null = std::ptr::null();
    let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
    let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
    let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
    create_cbv(null, &[0x1000, 1, 256, 0], s0);
    assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
    create_srv(null, null, std::ptr::null(), s1);
    assert_eq!(view(s1), Some(View::Shader(0, None)));
    // The same view twice is one entry.
    create_srv(null, null, std::ptr::null(), s2);
    // SAFETY: both slots are in `heap`.
    assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
        *(s2 as *const [u32; 3])
    });
    // Two ranges of one into one range of two.
    let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
    copy(
        null,
        1,
        dst.as_ptr(),
        dst_n.as_ptr(),
        2,
        src.as_ptr(),
        src_n.as_ptr(),
        0,
    );
    assert_eq!(view(s2), view(s0));
    assert_eq!(view(s3), view(s1));
    assert_eq!(view(at(0) + 8), None);
    heap[0] = 0;
}

/// Constant buffer views are named whole in their records: any address
/// a program can have, any size below 16 KiB, multiples of 256 bytes
/// up to 4 MiB; what does not fit says so.
#[test]
fn constant_views_fit_their_records() {
    let _serial = crate::test_serial::lock();
    let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
    for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
        for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
            let [i, generation] = constant_words(address, size).expect("fits");
            assert_eq!(generation >> KIND_SHIFT, CONSTANT);
            assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
        }
    }
    assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
    assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
    assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
    // Different views never share their words.
    assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
    assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
    assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
}

/// Entries of views no resource releases stay under their cap: the
/// oldest go stale, the newest still name their views, entries are
/// reused rather than added, and views of resources are never dropped.
#[test]
fn ownerless_entries_are_capped() {
    let _serial = crate::test_serial::lock();
    let mut views = Views {
        list: Vec::new(),
        index: rustc_hash::FxHashMap::default(),
        by_resource: rustc_hash::FxHashMap::default(),
        free: Vec::new(),
        shapes: Vec::new(),
        shape_index: rustc_hash::FxHashMap::default(),
        ownerless: std::collections::VecDeque::new(),
    };
    let placed = |n: u32| View::Placed(false, [n; 14], [n; 16]);
    let named = |views: &Views, words: [u32; 2], view: &View| {
        views.list.get(words[0] as usize).is_some_and(|(v, g)| *g == words[1] && v == view)
    };
    let words: Vec<[u32; 2]> = (0..10).map(|n| views.entry_kept(placed(n), 4)).collect();
    assert_eq!(views.index.len(), 4, "four kept");
    assert!(views.list.len() <= 5, "entries reused, not added: {}", views.list.len());
    for n in 0..6 {
        assert!(!named(&views, words[n], &placed(n as u32)), "entry {n} stale");
    }
    for n in 6..10 {
        assert!(named(&views, words[n], &placed(n as u32)), "entry {n} kept");
    }
    // The same view written again keeps its words.
    assert_eq!(views.entry_kept(placed(9), 4), words[9]);
    // A view of a resource is freed with the resource only.
    let shader = View::Shader(0x1234, None);
    let kept = views.entry_kept(shader.clone(), 4);
    for n in 10..40 {
        views.entry_kept(placed(n), 4);
    }
    assert!(named(&views, kept, &shader));
    assert!(views.list.len() <= 6);
    // 0 keeps them all.
    for n in 40..60 {
        views.entry_kept(placed(n), 0);
    }
    assert_eq!(views.index.len(), 1 + 4 + 20);
}

/// The leak of run 65: a title that writes constant buffer views and
/// views of placed memory at ever new addresses adds nothing to the
/// table; one shape stands for all the placed views alike.
#[test]
fn buffer_views_differing_in_padding_are_one_shape_and_offsets_stay_apart() {
    let _serial = crate::test_serial::lock();
    if !inline() {
        return;
    }
    let null = std::ptr::null();
    let slots = [0u64; 4];
    let at = slots.as_ptr() as u64;
    // A raw buffer view of 17 dwords (format 0x27, raw flag), its
    // resource 0x1_0000 bytes wide; padding as a stack might leave it.
    let resource = |junk: u32, width: u32| -> [u32; 14] {
        [1, junk, 0, 0, width, 0, 1, 0x10001, 0, 1, 0, 1, 0, junk ^ 0x5a5a]
    };
    let view_desc = |junk: u32, first: u32, address: u64| -> [u32; 16] {
        let mut d = [0u32; 16];
        d[..10].copy_from_slice(&[0x27, 1, 0x1688, junk, first, 0, 17, 0, 1, junk.rotate_left(7)]);
        (d[10], d[11]) = (address as u32, (address >> 32) as u32);
        d[12] = 0x16;
        d
    };
    let base = 0xd_7771_0000u64;
    let kept: [u32; 14] = [1, 0, 0, 0, 0x1_0000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
    let mut seen = Vec::new();
    for n in 0..500u32 {
        // Other padding every time, seven offsets into one ring.
        create_placed_srv(null, &resource(n.wrapping_mul(0x9e37_79b9), 0x1_0000), &view_desc(n.wrapping_mul(0x85eb_ca6b), n % 7, base), at);
        let Some(View::Placed(false, r, d)) = view(at) else { panic!("a placed view") };
        // Padding cleared; the first element and the address kept as given
        // (folding them is VICTORY_PLACED_FOLD=1, off: it swapped clothing).
        assert_eq!(u64::from(d[10]) | u64::from(d[11]) << 32, base);
        assert_eq!((d[4], d[5], d[6], r), (n % 7, 0, 17, kept));
        assert_eq!((r[1], r[13], d[3], d[9]), (0, 0, 0, 0));
        seen.push((r, d[..10].to_vec()));
    }
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 7, "one shape for each offset, whatever the padding");
}

#[test]
fn views_at_new_addresses_add_no_entries() {
    let _serial = crate::test_serial::lock();
    if !inline() {
        return;
    }
    let null = std::ptr::null();
    let slots = [0u64; 4];
    let at = slots.as_ptr() as u64;
    // A resource description and a view no other test uses; words 1 and
    // 13 are the description's padding, which placed views keep as zero.
    let resource: [u32; 14] = std::array::from_fn(|k| if k == 1 || k == 13 { 0 } else { 0x5ee0_0000 + k as u32 });
    let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
    // (As views are kept: their padding cleared, `normal_placed`.)
    let kept = normal_placed(false, resource, desc).0;
    let mine = |v: &View| match v {
        View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
        View::Placed(_, r, _) => *r == kept,
        _ => false,
    };
    let entries = || views_read().list.iter().filter(|(v, _)| mine(v)).count();
    let shapes = || views_read().shapes.iter().filter(|s| s.1 == kept).count();
    for n in 0..20_000u64 {
        let address = 0x6_0000_0000 + n * 0x100;
        create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
        assert_eq!(view(at), Some(View::Constant(address, 512)));
        let placed = 0xd_4940_0000 + n * 0x1_0000;
        (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
        create_placed_srv(null, &resource, &desc, at);
        let (r, d) = normal_placed(false, resource, desc);
        assert_eq!(view(at), Some(View::Placed(false, r, d)));
    }
    assert_eq!(entries(), 0, "no table entries");
    assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
    // The same shape, unordered: another shape.
    create_placed_uav(null, &resource, &desc, at);
    let (r, d) = normal_placed(true, resource, desc);
    assert_eq!(view(at), Some(View::Placed(true, r, d)));
    assert_eq!(shapes(), 2);
    // Placed memory past 1 TiB (not title memory) is a table entry.
    (desc[10], desc[11]) = (0, 0x100);
    create_placed_srv(null, &resource, &desc, at);
    let (r, d) = normal_placed(false, resource, desc);
    assert_eq!(view(at), Some(View::Placed(false, r, d)));
    assert_eq!(entries(), 1);
    // A record's words are the same for the same view (the host knows
    // a slot's view by them), and differ with the address.
    // SAFETY: both handles are slots of 32 bytes above.
    let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
    let other = [0u64; 4];
    create_cbv(null, &[0x40, 6, 512, 0], at);
    create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
    assert_eq!(words(at), words(other.as_ptr() as u64));
    create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
    assert_ne!(words(at), words(other.as_ptr() as u64));
}

/// A released resource's views go stale; the same view of a new
/// resource at the same address is a new record.
#[test]
fn views_die_with_their_resource() {
    let _serial = crate::test_serial::lock();
    let null = std::ptr::null();
    let slots = [0u64; 2 * 4];
    let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
    let resource = 0x7777_0000usize as This;
    create_srv(null, resource, std::ptr::null(), a);
    assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
    forget(0x7777_0000);
    assert_eq!(view(a), None, "stale after release");
    create_srv(null, resource, std::ptr::null(), b);
    assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
    // SAFETY: both slots are in `slots`.
    let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
    assert_ne!(old, new, "a new generation");
}

/// The title places its shader-visible heap in its own memory
/// and checks that the heap starts there.
#[test]
fn placed_heaps_start_at_the_title_memory() {
    let _serial = crate::test_serial::lock();
    let mut memory = vec![0u8; 64 * 32];
    let address = memory.as_mut_ptr() as u64;
    let desc = HeapDesc {
        kind: 0,
        count: 64,
        flags: 1,
        nodes: 1,
    };
    let mut h = std::ptr::null();
    assert_eq!(
        create(
            desc,
            Placement {
                address,
                size: 64 * 32
            },
            &mut h
        ),
        S_OK
    );
    assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h), address);
    assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x50)(h), address);
    // A size that does not match the count is not a placement.
    assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
    assert_ne!(slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h), address);
}

#[test]
fn copy_gather_scatter_edge_cases() {
    let _serial = crate::test_serial::lock();
    let null = std::ptr::null();
    let mut src = vec![0u64; 4 * 5];
    let mut dst = vec![0u64; 4 * 5];
    let base_s = src.as_mut_ptr() as u64;
    let base_d = dst.as_mut_ptr() as u64;
    // Write 5 distinct CBVs into src slots 0..5.
    for i in 0..5u64 {
        let addr = 0x7000_0000 + i * 0x100;
        create_cbv(null, &[addr as u32, (addr >> 32) as u32, 256, 0], base_s + i * 32);
    }
    // Multi-range gather/scatter with zero-sized ranges and dst shorter than src.
    let src_starts = [base_s, base_s + 32, base_s + 2 * 32];
    let src_sizes = [1u32, 0, 3];
    let dst_starts = [base_d, base_d + 32, base_d + 3 * 32];
    let dst_sizes = [0u32, 2, 1];
    copy(
        null,
        dst_starts.len() as u32,
        dst_starts.as_ptr(),
        dst_sizes.as_ptr(),
        src_starts.len() as u32,
        src_starts.as_ptr(),
        src_sizes.as_ptr(),
        VIEWS_KIND,
    );
    // dst[0] skipped (size 0), dst[1] <= src[0], dst[2] <= src[2], dst[3] <= src[3], dst[4] untouched.
    assert_eq!(view(base_d), None);
    assert_eq!(view(base_d + 32), Some(View::Constant(0x7000_0000, 256)));
    assert_eq!(view(base_d + 2 * 32), Some(View::Constant(0x7000_0200, 256)));
    assert_eq!(view(base_d + 3 * 32), Some(View::Constant(0x7000_0300, 256)));
    assert_eq!(view(base_d + 4 * 32), None);

    // Null sizes copy exactly 1 descriptor per range.
    let mut dst2 = vec![0u64; 4 * 2];
    let base_d2 = dst2.as_mut_ptr() as u64;
    let s2 = [base_s + 32, base_s + 4 * 32];
    let d2 = [base_d2, base_d2 + 32];
    copy(null, 2, d2.as_ptr(), std::ptr::null(), 2, s2.as_ptr(), std::ptr::null(), VIEWS_KIND);
    assert_eq!(view(base_d2), Some(View::Constant(0x7000_0100, 256)));
    assert_eq!(view(base_d2 + 32), Some(View::Constant(0x7000_0400, 256)));
}

#[test]
fn views_shape_and_forget_reuse_entries() {
    let mut views = Views::new();
    let s: Shape = (false, [3; 14], [4; 14]);
    let id = views.shape(s).expect("shape id");
    assert_eq!(views.shape(s), Some(id));
    match views.placed_of_shape(id, 0x1000) {
        Some(View::Placed(false, res, _)) => assert_eq!(res, [3; 14]),
        other => panic!("unexpected view: {other:?}"),
    }

    let res = 0xfeed_0001usize;
    let words = views_write().entry(View::Shader(res, None));
    assert_eq!(views_read().entry_of(&View::Shader(res, None)), Some(words));
    forget(res);
    assert_eq!(views_read().entry_of(&View::Shader(res, None)), None);
}

#[test]
fn entry_kept_and_free_ownerless_reuse_slots() {
    let mut views = Views::new();
    let v0 = View::Constant(0x1000, 64);
    let v1 = View::Constant(0x2000, 64);
    let v2 = View::Constant(0x3000, 64);

    let w0 = views.entry_kept(v0.clone(), 2);
    assert_eq!(views.entry_kept(v0.clone(), 2), w0);
    let w1 = views.entry_kept(v1.clone(), 2);
    assert_ne!(w0[0], w1[0]);
    let w2 = views.entry_kept(v2.clone(), 2);
    // Cap of 2 evicted v0.
    assert_eq!(views.entry_of(&v0), None);
    assert_eq!(views.entry_of(&v1), Some(w1));
    assert_eq!(views.entry_of(&v2), Some(w2));
    // Re-inserting v0 reuses the freed slot with a bumped generation.
    let w0_new = views.entry_kept(v0, 2);
    assert_eq!(w0_new[0], w0[0]);
    assert!(w0_new[1] > w0[1]);
}
