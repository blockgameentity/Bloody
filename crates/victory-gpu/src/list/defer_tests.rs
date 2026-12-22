//! A scripted run of title list calls, recorded inline and recorded through the queue: the same
//! commands and the same root arguments, whoever runs the queue.

use super::*;
use crate::list::roots::tests::{RECORDING, WRITTEN};
use crate::list::{self, List};
use victory_vulkan::command::Barrier as VkBarrier;
use victory_vulkan::stream::Command;

fn new_list() -> This {
    Box::into_raw(list::boxed(1, std::ptr::null(), false)) as This
}

fn free(l: This) {
    // SAFETY: made by `Box::into_raw` in `new_list`; nothing uses it any more.
    drop(unsafe { Box::from_raw(l.cast_mut().cast::<List>()) });
}

/// One command as text; handles and the values the calls carry, not ring offsets.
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
        other => format!("{:?}", std::mem::discriminant(other)),
    }
}

fn recorded(l: This) -> Vec<String> {
    list::vulkan(l).unwrap().stream().commands().iter().map(line).collect()
}

/// Title memory the calls name by pointer: written before a call, overwritten right after it. The
/// console copies what these hold into its command buffer at the call, so a queued run must too.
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

/// What the calls name: the same for every run, so two runs record the same addresses.
struct World {
    /// Root tables (readable, stamped into).
    tables: u64,
    /// Address range with a fake import: vertex and index buffers.
    vertices: u64,
    /// The indirect argument and count buffer, imported too.
    arguments: This,
    signatures: [This; 4],
}

// SAFETY: title objects, used by one test at a time.
unsafe impl Send for World {}
// SAFETY: as above.
unsafe impl Sync for World {}

const SPAN: u64 = 1 << 16;

fn world() -> &'static World {
    static WORLD: std::sync::OnceLock<World> = std::sync::OnceLock::new();
    WORLD.get_or_init(|| {
        let arguments = crate::resource::test_buffer(SPAN);
        let (bytes, _) = crate::resource::buffer_bytes(arguments).expect("a buffer has bytes");
        // Real memory: `vertex_buffers` looks at the bytes of a new stride.
        let vertices = Box::leak(vec![0u8; SPAN as usize].into_boxed_slice()).as_ptr() as u64;
        crate::resource::hold_import_at(bytes as u64, SPAN, 41, 0xd100_0000_0000, 0);
        crate::resource::hold_import_at(vertices, SPAN, 42, 0xd200_0000_0000, 0);
        World {
            tables: Box::leak(vec![0u8; 1 << 16].into_boxed_slice()).as_ptr() as u64,
            vertices,
            arguments,
            signatures: [(16, 0), (20, 1), (12, 2), (12, 10)].map(|(stride, kind)| crate::signature::test_signature(stride, kind)),
        }
    })
}

/// `n` pseudo-random calls on `l` through the same entry points the title uses.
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
        match r % 20 {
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
                // An enhanced global barrier: one group of one 16-byte barrier (sync and access, before and after).
                let at = title.put(&[0u64; 4]).cast::<u8>().cast_mut();
                // SAFETY: 32 bytes of the title's words: the group (16), then its barrier (16).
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
    // The root words are noted by the thread that publishes them: this one when no worker is woken.
    WRITTEN.with(|w| w.borrow_mut().clear());
    RECORDING.set(true);
    script(l, seed, n);
    list::close(l);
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
    for seed in 1.. 200u64 {
        let inline = run(seed, 600, false, true);
        let queued = run(seed, 600, true, true);
        assert!(inline.0.len() > 150, "the script records: {}", inline.0.len());
        for kind in ["vertex ", "index ", "dispatchi ", "meshind ", "drawind ", "viewport", "scissor"] {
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
    // `Reset` runs what is queued, then empties the recording.
    list::reset(l, allocator, std::ptr::null());
    assert!(recorded(l).is_empty());
    state::stencil_ref(l, 2);
    free(l);
}

/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_defer --no-capture`: what a call
/// costs the thread that makes it, inline and queued with a worker running (lists of 600 calls, as
/// the title's job threads record them one after another), and what `Close` then adds.
#[test]
#[ignore]
fn bench_defer() {
    let _serial = crate::test_serial::lock();
    const CALLS: usize = 600;
    const LISTS: u64 = 400;
    for round in 0..5 {
        for on in [round % 2 == 0, round % 2 != 0] {
            let _mode = Mode::set(on, false);
            let l = new_list();
            let (mut calls, mut close) = (0u128, 0u128);
            for i in 0..LISTS {
                let t = std::time::Instant::now();
                script(l, i + 1, CALLS);
                calls += t.elapsed().as_nanos();
                let t = std::time::Instant::now();
                list::close(l);
                close += t.elapsed().as_nanos();
                list::reset(l, 1usize as This, std::ptr::null());
            }
            free(l);
            let n = u128::from(LISTS) * CALLS as u128;
            println!(
                "defer {}: {} ns a call on the recording thread, close {} us a list",
                if on { "on " } else { "off" },
                calls / n,
                close / u128::from(LISTS) / 1000
            );
        }
    }
}
