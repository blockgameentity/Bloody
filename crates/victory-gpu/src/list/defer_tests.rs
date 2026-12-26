//! Direct-against-queued tests and bench for `VICTORY_DEFER_RECORD=1`.

use super::*;
use crate::list::roots::tests::{RECORDING, WRITTEN};
use crate::list::{self, List};
use victory_vulkan::command::Barrier as VkBarrier;
use victory_vulkan::stream::Command;

fn new_list() -> This {
    Box::into_raw(list::boxed(1, std::ptr::null(), false)) as This
}

fn free(l: This) {
    crate::fence_serial::forget(l);
    list::VALUE_WAITS.lock().retain(|&(id, _)| id != l as usize);
    // SAFETY: made by `Box::into_raw` in `new_list`; nothing uses it any more.
    drop(unsafe { Box::from_raw(l.cast_mut().cast::<List>()) });
}

fn line(c: &Command) -> String {
    match c {
        Command::Barrier(bs) => bs
            .iter()
            .map(|b| match b {
                VkBarrier::Memory { src_access, dst_access } => format!("mem {src_access:?} {dst_access:?}"),
                VkBarrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                    format!("scoped {src_stage:?} {dst_stage:?} {src_access:?} {dst_access:?}")
                }
                _ => "barrier".into(),
            })
            .collect::<Vec<_>>()
            .join("+"),
        Command::BindPipeline { point, pipeline, .. } => format!("bind {point:?} {pipeline:?}"),
        Command::SetViewport(v) => format!("viewport {v:?}"),
        Command::SetScissor(v) => format!("scissor {v:?}"),
        Command::SetStencilReference(r) => format!("stencil {r}"),
        Command::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
            format!("draw {vertex_count} {instance_count} {first_vertex} {first_instance}")
        }
        Command::DrawIndexed { index_count, instance_count, first_index, vertex_offset, first_instance } => {
            format!("drawi {index_count} {instance_count} {first_index} {vertex_offset} {first_instance}")
        }
        Command::DrawMeshTasks { x, y, z } => format!("mesh {x} {y} {z}"),
        Command::Dispatch { x, y, z } => format!("dispatch {x} {y} {z}"),
        Command::BindVertexBuffers { first, buffers } => format!("vertex {first} {buffers:?}"),
        Command::BindIndexBuffer { buffer, offset, index_type, size } => format!("index {buffer:?} {offset} {index_type:?} {size}"),
        Command::DispatchIndirect { buffer, offset } => format!("dispatchi {buffer:?} {offset}"),
        Command::DrawIndirect { buffer, offset, count } => format!("drawind {buffer:?} {offset} {count}"),
        Command::DrawIndexedIndirect { buffer, offset, count } => format!("drawiind {buffer:?} {offset} {count}"),
        Command::DrawMeshTasksIndirect { buffer, offset, count } => format!("meshind {buffer:?} {offset} {count}"),
        Command::DrawIndirectCount { offset, count_offset, max_count, .. } => format!("drawcnt {offset} {count_offset} {max_count}"),
        Command::DrawIndexedIndirectCount { offset, count_offset, max_count, .. } => format!("drawicnt {offset} {count_offset} {max_count}"),
        Command::DrawMeshTasksIndirectCount { offset, count_offset, max_count, .. } => format!("meshcnt {offset} {count_offset} {max_count}"),
        Command::CopyBuffer { dst, src, .. } => format!("copybuf {dst:?} {src:?}"),
        other => format!("{:?}", std::mem::discriminant(other)),
    }
}

fn recorded(l: This) -> Vec<String> {
    list::vulkan(l).unwrap().stream().commands().iter().map(line).collect()
}

/// Title memory the calls name by pointer: written before a call, scribbled right after it.
struct Title {
    words: Box<[u64; 64]>,
    scribbles: u64,
}

impl Title {
    fn put<T: Copy>(&mut self, values: &[T]) -> *const T {
        assert!(std::mem::size_of_val(values) <= std::mem::size_of_val(&*self.words));
        let at = self.words.as_mut_ptr().cast::<T>();
        // SAFETY: in bounds (checked), and `u64` is aligned for every type used.
        unsafe { at.copy_from_nonoverlapping(values.as_ptr(), values.len()) };
        at
    }

    fn scribble(&mut self) {
        self.scribbles += 1;
        self.words.fill(0x1111_1111_1111_1111u64.wrapping_mul(self.scribbles % 7 + 1));
    }
}

struct World {
    tables: u64,
    vertices: u64,
    arguments: This,
    arguments2: This,
    signatures: [This; 4],
}

// SAFETY: title objects, used by serialized tests.
unsafe impl Send for World {}
// SAFETY: as above.
unsafe impl Sync for World {}

const SPAN: u64 = 1 << 16;

fn world() -> &'static World {
    static WORLD: std::sync::OnceLock<World> = std::sync::OnceLock::new();
    WORLD.get_or_init(|| {
        let arguments = crate::resource::test_buffer(SPAN);
        let arguments2 = crate::resource::test_buffer(SPAN);
        let (bytes, _) = crate::resource::buffer_bytes(arguments).expect("a buffer has bytes");
        let (bytes2, _) = crate::resource::buffer_bytes(arguments2).expect("a buffer has bytes");
        let vertices = Box::leak(vec![0u8; SPAN as usize].into_boxed_slice()).as_ptr() as u64;
        crate::resource::hold_import_at(bytes as u64, SPAN, 41, 0xd100_0000_0000, 0);
        crate::resource::hold_import_at(bytes2 as u64, SPAN, 43, 0xd300_0000_0000, 0);
        crate::resource::hold_import_at(vertices, SPAN, 42, 0xd200_0000_0000, 0);
        World {
            tables: Box::leak(vec![0u8; 1 << 16].into_boxed_slice()).as_ptr() as u64,
            vertices,
            arguments,
            arguments2,
            signatures: [(16, 0), (20, 1), (12, 2), (12, 10)].map(|(stride, kind)| crate::signature::test_signature(stride, kind)),
        }
    })
}

fn script(l: This, seed: u64, n: usize) {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let world = world();
    let tables = world.tables;
    let mut title = Title { words: Box::new([0; 64]), scribbles: seed };
    for _ in 0..n {
        let r = next();
        let (a, b) = ((r >> 8) as u32 % 97, (r >> 24) as u32 % 13);
        match r % 24 {
            0 => state::draw(l, a + 1, b + 1, a, b),
            1 => state::draw_indexed(l, a + 1, b + 1, a, -(b as i32), 0),
            2 => state::dispatch(l, a + 1, b + 1, 1),
            3 => state::dispatch_mesh(l, a + 1, b + 1, 1),
            4 => state::compute_constant(l, b % 4, a, 0),
            5 => {
                let v = title.put(&[a, b, a ^ b]);
                if a % 2 == 0 {
                    state::graphics_constants(l, b % 4, 3, v, a % 3);
                } else {
                    state::compute_constants(l, b % 4, 3, v, a % 3);
                }
            }
            6 => state::root_table_c(l, b % 4, tables + u64::from(a % 4) * 0x1000),
            7 => state::root_cbv(l, b % 4, tables + u64::from(a) * 16),
            8 => {
                let v = title.put(&[[a as f32, 0.0, b as f32, 1.0, 0.0, 1.0]]);
                state::viewports(l, 1, v);
            }
            9 => {
                let v = title.put(&[[a as i32, b as i32, 100, 100]]);
                state::scissors(l, 1, v);
            }
            10 => state::stencil_ref(l, a),
            11 => list::sync(l, 0, 0, 0, 0),
            12 => {
                let at = title.put(&[0u64; 4]).cast::<u8>().cast_mut();
                // SAFETY: 32 bytes of `title.words`: group (16), then barrier (16).
                unsafe {
                    at.add(16).cast::<[u32; 4]>().write([0x80, 0x800 << (b % 2), 0x10, 0x200]);
                    at.cast::<list::Group>().write(list::Group { kind: 0, count: 1, barriers: at.add(16) });
                }
                list::barrier_groups(l, 1, at);
            }
            13 => {
                let v = title.put(&[list::UAV_BARRIER]);
                list::barrier(l, 1, v);
            }
            14 => {
                let v = title.put(&[[a as f32, b as f32, 0.5, 1.0]]);
                state::blend_factor(l, v);
            }
            15 => {
                let base = world.vertices + u64::from(a) * 64;
                let v = title.put(&[[base, 256 | (16 << 32)], [base + 0x1000, 512 | (32 << 32)]]);
                state::vertex_buffers(l, b % 2, 1 + a % 2, v.cast());
            }
            16 => {
                let v = title.put(&[[world.vertices + u64::from(a) * 64, 128 | (57 << 32)]]);
                state::index_buffer(l, v.cast());
            }
            17 | 18 => {
                let signature = world.signatures[(b % 4) as usize];
                let count = if a % 3 == 0 { world.arguments } else { std::ptr::null() };
                list::execute_indirect(l, signature, 1 + a % 3, world.arguments, u64::from(a) * 20, count, u64::from(b) * 4);
            }
            19 => list::copy_buffer_region(l, world.arguments2, u64::from(a) * 16, world.arguments, u64::from(b) * 16, 64),
            20 => list::copy_memory(l, world.vertices + 0x2000 + u64::from(a) * 16, world.vertices + u64::from(b) * 16, 32, 0),
            21 => list::copy_resource(l, world.arguments2, world.arguments),
            22 => {
                // `targets` / `clear_rtv` / `clear_dsv` with CPU descriptor slot overwritten right after.
                let slot = title.put(&[0u64; 16]) as u64;
                crate::descriptor::create_rtv(std::ptr::null(), world.arguments, std::ptr::null(), slot);
                if a % 3 == 0 {
                    let color = [1.0f32, 0.25, 0.5, 1.0];
                    let rect = list::Rect { left: 0, top: 0, right: 4, bottom: 4 };
                    list::clear_rtv(l, slot, &color, 1, &rect);
                } else {
                    let hs = [slot];
                    state::targets(l, 1, hs.as_ptr(), 0, std::ptr::null());
                }
            }
            _ => state::topology(l, 4 + b % 2),
        }
        title.scribble();
    }
}

type Run = (Vec<String>, Vec<(u32, u64)>, Vec<(u32, u64)>, String);

struct Mode;
impl Mode {
    fn set(on: bool, no_wake: bool) -> Mode {
        TEST_ON.set(Some(on));
        NO_WAKE.set(no_wake);
        Mode
    }
}
impl Drop for Mode {
    fn drop(&mut self) {
        TEST_ON.set(None);
        NO_WAKE.set(false);
    }
}

fn run(seed: u64, n: usize, on: bool, no_wake: bool) -> Run {
    let _mode = Mode::set(on, no_wake);
    let l = new_list();
    WRITTEN.with(|w| w.borrow_mut().clear());
    RECORDING.set(true);
    script(l, seed, n);
    list::close(l);
    if on {
        // `Close` returns immediately now; drain before reading thread-local `WRITTEN` or `recorded`.
        drain(l, DrainReason::Test);
    }
    RECORDING.set(false);
    let words = WRITTEN.with(|w| format!("{:?}", w.borrow()));
    let words = if no_wake { words } else { String::new() };
    let out = (recorded(l), super::super::roots::parameters_in(l, true), super::super::roots::parameters_in(l, false), words);
    free(l);
    out
}

#[test]
fn the_queue_records_what_the_calls_record() {
    let _serial = crate::test_serial::lock();
    for seed in 1..200u64 {
        let inline = run(seed, 600, false, true);
        let queued = run(seed, 600, true, true);
        assert!(inline.0.len() > 150, "the script records: {}", inline.0.len());
        for kind in ["vertex ", "index ", "dispatchi ", "meshind ", "drawind ", "viewport", "scissor", "copybuf "] {
            assert!(inline.0.iter().any(|c| c.starts_with(kind)), "seed {seed} records no {kind}");
        }
        assert!(inline.3.len() > 1000, "root words are noted");
        assert_eq!(inline, queued, "seed {seed}");
    }
}

#[test]
fn workers_keep_a_lists_order_and_close_finishes_it() {
    let _serial = crate::test_serial::lock();
    let want: Vec<_> = (0..24u64).map(|seed| run(seed, 800, false, true)).collect();
    let threads: Vec<_> = (0..4u64)
        .map(|t| {
            std::thread::spawn(move || (0..24u64).filter(|s| s % 4 == t).map(|s| (s, run(s, 800, true, false))).collect::<Vec<_>>())
        })
        .collect();
    for thread in threads {
        for (seed, got) in thread.join().unwrap() {
            let want = &want[seed as usize];
            assert_eq!((&want.0, &want.1, &want.2), (&got.0, &got.1, &got.2), "seed {seed}");
        }
    }
}

#[test]
fn close_returns_immediately_and_submit_finishes_lists_in_parallel() {
    let _serial = crate::test_serial::lock();
    {
        let expected = {
            let _mode = Mode::set(false, true);
            let l = new_list();
            state::stencil_ref(l, 11);
            state::dispatch(l, 2, 3, 4);
            let out = recorded(l);
            free(l);
            out
        };
        assert!(expected.iter().any(|c| c == "stencil 11"));
        assert!(expected.iter().any(|c| c == "dispatch 2 3 4"));
        let _mode = Mode::set(true, true);
        let l = new_list();
        state::stencil_ref(l, 11);
        state::dispatch(l, 2, 3, 4);
        assert_eq!(list::close(l), 0);
        // With `NO_WAKE`, `Close` did not drain: recording is still empty and list is unclosed.
        let raw = unsafe { &*l.cast::<List>() }.vulkan.lock().len();
        assert_eq!(raw, 0, "Close must not drain synchronously");
        assert_eq!(list::stamp_ticket_of(l), list::stamp_defer::UNCLOSED);
        list::finish_deferred(&[l]);
        assert_ne!(list::stamp_ticket_of(l), list::stamp_defer::UNCLOSED);
        assert_eq!(recorded(l), expected);
        free(l);
    }

    let want: Vec<_> = (1..=4u64).map(|s| run(s, 500, false, true).0).collect();
    let _mode = Mode::set(true, false);
    let lists: Vec<This> = (0..4).map(|_| new_list()).collect();
    for (i, &l) in lists.iter().enumerate() {
        script(l, i as u64 + 1, 500);
        list::close(l);
    }
    let streams = list::vulkan_streams(&lists).expect("streams");
    assert_eq!(streams.len(), 4);
    for (i, stream) in streams.iter().enumerate() {
        let got: Vec<String> = stream.commands().iter().map(line).collect();
        assert_eq!(want[i], got, "list {i}");
    }
    for l in lists {
        free(l);
    }
}

#[test]
fn buf_to_tex_snapshots_source_rows_before_overwrite() {
    let _serial = crate::test_serial::lock();
    let _mode = Mode::set(true, true);
    let tex = crate::resource::test_texture_2d(16, 8, 65); // A8_UNORM: 1 byte per pixel, 1x1 block
    let buf = crate::resource::test_buffer(1024);
    let (tex_ptr, desc) = crate::resource::texture_memory(tex).expect("texture memory");
    // The console pads a linear row, so the texture says where its elements lie.
    let texture = crate::resource::texture_layout(&desc).expect("a layout");
    let layout = &texture.planes[0].layout;
    let at = |x: usize, y: usize| layout.offset(0, x as u32, y as u32, 0).expect("an element") as usize;
    let (buf_ptr, _) = crate::resource::buffer_bytes(buf).expect("buffer bytes");
    // SAFETY: newly allocated test buffers.
    unsafe { std::ptr::write_bytes(tex_ptr.cast_mut(), 0, layout.size as usize) };
    let mut expected = [0u8; 6 * 4];
    for r in 0..4usize {
        for c in 0..6usize {
            let b = (0x20 + r * 16 + c) as u8;
            expected[r * 6 + c] = b;
            // SAFETY: row pitch is 64, buffer is 1024 bytes.
            unsafe { buf_ptr.add(r * 64 + c).write(b) };
        }
    }
    let l = new_list();
    let dst = list::CopyLocation {
        resource: tex,
        kind: 0,
        footprint: crate::resource::PlacedFootprint::test_new(0, 0, 0, 0, 0, 0),
    };
    let src = list::CopyLocation {
        resource: buf,
        kind: 1,
        footprint: crate::resource::PlacedFootprint::test_new(0, 65, 16, 8, 1, 64),
    };
    let src_box = [0u32, 0, 0, 6, 4, 1];
    list::copy_texture_region(l, &dst, 2, 1, 0, &src, &src_box);
    // Overwrite the upload buffer immediately after `CopyTextureRegion` returns.
    // SAFETY: buffer is 1024 bytes.
    unsafe { std::ptr::write_bytes(buf_ptr, 0xEE, 1024) };
    // Verify the copy has not run yet.
    // SAFETY: an element of the texture.
    assert_eq!(unsafe { *tex_ptr.add(at(2, 1)) }, 0);
    drain(l, DrainReason::Test);
    for r in 0..4usize {
        for c in 0..6usize {
            // SAFETY: an element of the texture.
            let got = unsafe { *tex_ptr.add(at(2 + c, 1 + r)) };
            assert_eq!(got, expected[r * 6 + c], "row {r} col {c}");
        }
    }
    free(l);
}

#[test]
fn writes_waits_queries_and_targets_keep_order_and_capture_inputs() {
    let _serial = crate::test_serial::lock();
    let _mode = Mode::set(true, true);
    let l = new_list();
    let mut mem = Box::new([0u64; 4]);
    let a0 = mem.as_mut_ptr() as u64;
    let a1 = unsafe { mem.as_mut_ptr().add(1) } as u64;
    let qbuf = crate::resource::test_buffer(64);
    let (qptr, _) = crate::resource::buffer_bytes(qbuf).expect("qbuf bytes");

    list::write32(l, a0, 0x1234, 0, 0);
    list::wait_value(l, a0, 7, 0x1234);
    list::write64(l, a1, 0xDEAD_BEEF_CAFE_BABE, 0, 0);
    list::wait_value64(l, a1, 7, 0xDEAD_BEEF_CAFE_BABE);
    list::resolve_queries(l, std::ptr::null(), 1, 0, 2, qbuf, 0);

    // Nothing ran yet.
    assert_eq!(mem[0], 0);
    assert_eq!(mem[1], 0);
    assert!(list::VALUE_WAITS.lock().iter().all(|&(id, _)| id != l as usize));

    drain(l, DrainReason::Test);
    let waits: Vec<_> = list::VALUE_WAITS.lock().iter().filter(|&&(id, _)| id == l as usize).map(|&(_, w)| w).collect();
    assert_eq!(waits.len(), 2);
    if crate::fence_serial::on() || crate::overlap::policy().hold_writes || list::value_wait_hold() {
        let held = crate::fence_serial::take_ordered(l);
        assert_eq!(held.len(), 4);
        assert_eq!((held[0].0, held[0].2), (a0, 4));
        assert!(matches!(held[0].1, crate::queue::Written::Value(0x1234)));
        assert_eq!((held[1].0, held[1].2), (a1, 8));
        assert!(matches!(held[1].1, crate::queue::Written::Value(0xDEAD_BEEF_CAFE_BABE)));
        assert_eq!((held[2].0, held[2].2), (qptr as u64, 8));
        assert!(matches!(held[2].1, crate::queue::Written::Value(1)));
        assert_eq!((held[3].0, held[3].2), (qptr as u64 + 8, 8));
        assert!(matches!(held[3].1, crate::queue::Written::Value(1)));
        assert!(
            held[0].3 < waits[0].seq
                && waits[0].seq < held[1].3
                && held[1].3 < waits[1].seq
                && waits[1].seq < held[2].3
                && held[2].3 < held[3].3,
            "call-time seq order preserved across writes, waits, and query resolves"
        );
    } else {
        assert_eq!(mem[0], 0x1234);
        assert_eq!(mem[1], 0xDEAD_BEEF_CAFE_BABE);
        // SAFETY: 2 * 8 bytes inside 64-byte `qbuf`.
        assert_eq!(unsafe { qptr.cast::<u64>().read() }, 1);
        assert_eq!(unsafe { qptr.cast::<u64>().add(1).read() }, 1);
        assert!(waits[0].seq < waits[1].seq, "call-time seq order preserved");
    }

    // `targets` captures `RtvRecord` before the slot is overwritten and queues without draining.
    let mut slot = [0u64; 16];
    let slot_addr = slot.as_mut_ptr() as u64;
    crate::descriptor::create_rtv(std::ptr::null(), qbuf, std::ptr::null(), slot_addr);
    let hs = [slot_addr];
    state::targets(l, 1, hs.as_ptr(), 0, std::ptr::null());
    slot.fill(0x5555_5555_5555_5555);
    assert!(is_busy(l));
    drain(l, DrainReason::Test);
    assert!(!is_busy(l));
    free(l);
}

#[test]
fn a_call_is_deferred_and_a_reader_finishes_it() {
    let _serial = crate::test_serial::lock();
    let _mode = Mode::set(true, true);
    let l = new_list();
    state::stencil_ref(l, 7);
    state::dispatch(l, 1, 2, 3);
    // SAFETY: the list is ours; the lock is taken without the draining reader.
    let raw = unsafe { &*l.cast::<List>() }.vulkan.lock().len();
    assert_eq!(raw, 0, "nothing is recorded at the call");
    assert!(recorded(l).iter().any(|c| c == "stencil 7"), "a reader sees it");
    free(l);
}

#[test]
fn a_reset_list_drops_nothing_it_was_told_and_a_freed_one_runs_nothing() {
    let _serial = crate::test_serial::lock();
    let _mode = Mode::set(true, true);
    let l = new_list();
    let allocator = 1usize as This;
    state::stencil_ref(l, 1);
    list::reset(l, allocator, std::ptr::null());
    assert!(recorded(l).is_empty());
    state::stencil_ref(l, 2);
    free(l);
}

fn release(resource: This) -> u32 {
    crate::object::slot::<extern "win64" fn(This) -> u32>(resource, 0x10)(resource)
}

fn release_another() {
    assert_eq!(release(crate::resource::test_buffer(0x100)), 0);
}

fn freed(textures: [This; 3]) -> [usize; 3] {
    textures.map(|t| crate::resource::pin::test_freed(t as usize))
}

/// Queues `OMSetRenderTargets` (one colour, one depth) and a clear on `l`; the three textures they name.
fn queue_targets(l: This) -> [This; 3] {
    let textures = [(); 3].map(|()| crate::resource::test_texture_2d(64, 64, 28));
    let mut slots = Box::new([[0u64; 16]; 3]);
    let [color, depth, cleared] = slots.each_mut().map(|s| s.as_mut_ptr() as u64);
    crate::descriptor::create_rtv(std::ptr::null(), textures[0], std::ptr::null(), color);
    crate::descriptor::create_dsv(std::ptr::null(), textures[1], std::ptr::null(), depth);
    crate::descriptor::create_rtv(std::ptr::null(), textures[2], std::ptr::null(), cleared);
    state::targets(l, 1, &color, 0, &depth);
    list::clear_rtv(l, cleared, &[0.0; 4], 0, std::ptr::null());
    assert!(is_busy(l), "queued");
    textures
}

/// A list the title gives up may lose its targets before our replay: `Reset` (which replays) and a dropped list
/// (which does not) find them whole, and both let go of them.
#[test]
fn targets_released_before_the_replay_are_whole_until_it_ran() {
    let _serial = crate::test_serial::lock();
    let _mode = Mode::set(true, true);
    for replayed in [true, false] {
        let l = new_list();
        let textures = queue_targets(l);
        list::close(l);
        let before = freed(textures);
        for t in textures {
            assert_eq!(release(t), 0, "the title sees its last reference go");
        }
        release_another();
        assert_eq!(freed(textures), before, "freed while a queued call names them");
        if replayed {
            list::reset(l, 1usize as This, std::ptr::null());
            assert!(!is_busy(l));
        } else {
            free(l);
        }
        release_another();
        assert_eq!(freed(textures), before.map(|n| n + 1), "replayed: {replayed}");
        if replayed {
            free(l);
        }
    }
}

/// A submission finishes its lists first, so from there a release frees at once.
#[test]
fn a_submitted_list_holds_no_target() {
    let _serial = crate::test_serial::lock();
    let _mode = Mode::set(true, true);
    let l = new_list();
    let textures = queue_targets(l);
    list::close(l);
    list::finish_deferred(&[l]);
    let before = freed(textures);
    for t in textures {
        assert_eq!(release(t), 0);
    }
    assert_eq!(freed(textures), before.map(|n| n + 1));
    free(l);
}

/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_defer --no-capture`
#[test]
#[ignore]
fn bench_defer() {
    let _serial = crate::test_serial::lock();
    const CALLS: usize = 600;
    const LISTS: u64 = 200;
    for round in 0..4 {
        for on in [round % 2 == 0, round % 2 != 0] {
            let _mode = Mode::set(on, false);
            let l = new_list();
            let (mut calls, mut close, mut finish1) = (0u128, 0u128, 0u128);
            for i in 0..LISTS {
                let t = std::time::Instant::now();
                script(l, i + 1, CALLS);
                calls += t.elapsed().as_nanos();
                let t = std::time::Instant::now();
                list::close(l);
                close += t.elapsed().as_nanos();
                let t = std::time::Instant::now();
                list::finish_deferred(&[l]);
                finish1 += t.elapsed().as_nanos();
                list::reset(l, 1usize as This, std::ptr::null());
            }
            free(l);

            let group = [new_list(), new_list(), new_list(), new_list()];
            let mut finish4 = 0u128;
            for i in 0..(LISTS / 4) {
                for (j, &g) in group.iter().enumerate() {
                    script(g, i * 4 + j as u64 + 1, CALLS);
                    list::close(g);
                }
                let t = std::time::Instant::now();
                list::finish_deferred(&group);
                finish4 += t.elapsed().as_nanos();
                for &g in &group {
                    list::reset(g, 1usize as This, std::ptr::null());
                }
            }
            for g in group {
                free(g);
            }
            let n = u128::from(LISTS) * CALLS as u128;
            println!(
                "defer {}: {} ns/call, close {} us/list, finish1 {} us/list, finish4 {} us/4-lists",
                if on { "on " } else { "off" },
                calls / n,
                close / u128::from(LISTS) / 1000,
                finish1 / u128::from(LISTS) / 1000,
                finish4 / u128::from(LISTS / 4) / 1000,
            );
        }
    }
}
