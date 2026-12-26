//! The Vulkan memory model pass: what each kind of native program gets, on hand-made modules and on whole translations.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use victory_shader::spv_features::{support, with_features};
use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};

use super::*;

/// An `OpLoad` or `OpStore`: whether it loads, its storage class, its operand mask and the value of its scope.
#[derive(Debug)]
struct Access {
    load: bool,
    class: u32,
    mask: u32,
    scope: Option<u32>,
}

fn module(bytes: &[u8]) -> Module {
    Module::read(bytes).expect("a module")
}

fn each(m: &Module) -> impl Iterator<Item = &[u32]> {
    m.at.iter().map(move |&s| &m.w[s..s + (m.w[s] >> 16) as usize])
}

fn accesses(bytes: &[u8], class: u32) -> Vec<Access> {
    let m = module(bytes);
    let mut out = Vec::new();
    for i in each(&m) {
        let (load, pointer, mask_at) = match i[0] & 0xFFFF {
            OP_LOAD => (true, i[3], 4),
            OP_STORE => (false, i[1], 3),
            _ => continue,
        };
        let mask = i.get(mask_at).copied().unwrap_or(0);
        let scoped = mask & (MAKE_AVAILABLE | MAKE_VISIBLE) != 0;
        let scope = if scoped { m.value.get(&i[i.len() - 1]).copied() } else { None };
        out.push(Access { load, class: m.class.get(&pointer).copied().unwrap_or(u32::MAX), mask, scope });
    }
    out.retain(|a| a.class == class);
    out
}

fn memory_model(bytes: &[u8]) -> u32 {
    let m = module(bytes);
    each(&m).find(|i| i[0] & 0xFFFF == OP_MEMORY_MODEL).expect("a memory model")[2]
}

fn assert_valid(bytes: &[u8]) {
    let verdict = crate::validate::validate(bytes);
    assert_eq!(verdict.reason(), None);
}

/// A pixel shader that adds what it reads through the address in slot 3 to what it reads 16 bytes behind the pointer
/// guard's header.
fn two_reads(extra: impl FnOnce(&mut Builder, victory_spirv::Id)) -> Vec<u8> {
    let mut module = crate::module::Module::new(crate::module::Stage::Pixel);
    let block = module.parameters(64);
    let f32_ = module.builder().float(32);
    let output = module.output_at(0, f32_);
    extra(module.builder(), block.id);
    module.finish("main", |b, function| {
        let u64_ = b.int(64, false);
        let slot_ptr = b.pointer(StorageClass::StorageBuffer, u64_);
        let data_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, f32_);
        let zero = b.constant_u32(0);
        let read = |b: &mut Builder, slot: u32, offset: u64| {
            let slot = b.constant_u32(slot);
            let chain = b.access_chain(slot_ptr, block.id, &[zero, slot]);
            let mut address = b.load(u64_, chain);
            if offset != 0 {
                let offset = b.constant_u64(offset);
                address = b.iadd(u64_, address, offset);
            }
            let pointer = b.convert_u_to_ptr(data_ptr, address);
            b.load_aligned(f32_, pointer, 4)
        };
        let title = read(b, 3, 0);
        let guard = read(b, victory_shader::emit::POINTER_CHECK_SLOT, 16);
        let sum = b.fadd(f32_, title, guard);
        b.store(output.id, sum);
        b.return_void();
        b.end_function(function);
    })
}

#[test]
fn vk_memory_without_an_order_every_access_is_private() {
    let old = two_reads(|_, _| {});
    let new = run(&old, Order::None).expect("a module this pass knows");
    assert_eq!((memory_model(&old), memory_model(&new)), (1, 3));
    let reads = accesses(&new, SC_PHYSICAL);
    assert_eq!(reads.len(), 2);
    assert!(reads.iter().all(|a| a.mask == ALIGNED), "{reads:?}");
    assert_valid(&new);
}

#[test]
fn vk_memory_guard_and_root_reads_stay_private_in_an_ordered_program() {
    let old = two_reads(|_, _| {});
    // A pixel shader has no workgroup, so its group order is `NonPrivate` alone.
    for (order, mask, scope) in [
        (Order::Group, ALIGNED | NON_PRIVATE, None),
        (Order::Device, ALIGNED | NON_PRIVATE | MAKE_VISIBLE, Some(SCOPE_DEVICE)),
    ] {
        let new = run(&old, order).expect("a module this pass knows");
        let reads = accesses(&new, SC_PHYSICAL);
        assert_eq!(reads.len(), 2);
        let title: Vec<_> = reads.iter().filter(|a| a.mask & NON_PRIVATE != 0).collect();
        assert_eq!(title.len(), 1, "one title read, one guard read: {reads:?}");
        assert_eq!((title[0].mask, title[0].scope), (mask, scope));
        assert!(accesses(&new, SC_STORAGE_BUFFER).iter().all(|a| a.mask & NON_PRIVATE == 0));
        assert_valid(&new);
    }
}

#[test]
fn vk_memory_turns_forbidden_decorations_into_device_accesses() {
    for decoration in [Decoration::Coherent, Decoration::Volatile] {
        let old = two_reads(|b, block| b.decorate(block, decoration, &[]));
        let new = run(&old, Order::None).expect("a module this pass knows");
        let m = module(&new);
        assert!(each(&m).all(|i| forbidden(i[0] & 0xFFFF, i).is_none()));
        // The decorated block itself, which is private otherwise.
        for a in accesses(&new, SC_STORAGE_BUFFER) {
            assert_eq!((a.mask & (NON_PRIVATE | MAKE_VISIBLE), a.scope), (NON_PRIVATE | MAKE_VISIBLE, Some(SCOPE_DEVICE)));
            assert_eq!(a.mask & VOLATILE != 0, matches!(decoration, Decoration::Volatile));
        }
        assert_valid(&new);
    }
}

const LOAD: [u32; 2] = [0xE030_1000, 0x8002_0400]; // buffer_load_dword v4, v0, s[8:11], 0 offen
const LOAD_GLC: [u32; 2] = [0xE030_5000, 0x8002_0400];
const STORE: [u32; 2] = [0xE070_1000, 0x8002_0400]; // buffer_store_dword v4, v0, s[8:11], 0 offen
const ATOMIC_ADD: [u32; 2] = [0xE0C8_1000, 0x8002_0400]; // buffer_atomic_add v4, v0, s[8:11], 0 offen
const BARRIER: u32 = 0xBF8A_0000;
const ON: u32 = support::STATED | support::VULKAN_MEMORY_MODEL;

/// Two waves of 64: `v0 = 0`, the descriptor of table slot 0 in `s[8:11]`, then `body`.
fn program(body: &[&[u32]]) -> NativeProgram {
    let mut words = vec![
        0x7E00_0280, // v_mov_b32 v0, 0
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    words.extend(body.iter().copied().flatten());
    words.push(0xBF81_0000); // s_endpgm
    compute(&words, true)
}

fn compute(words: &[u32], table: bool) -> NativeProgram {
    let root = RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 };
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 24,
        layout: if table { vec![root] } else { vec![] },
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [128, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The module the driver makes of `program` with the switch set and the device's `bits`.
fn translated(program: &NativeProgram, switch: &str, bits: u32) -> Vec<u8> {
    // SAFETY: nextest gives every test a process of its own.
    unsafe { std::env::set_var("VICTORY_VK_MEMORY_MODEL", switch) };
    with_features(bits, || crate::driver::translate_program(program).expect("translates").spirv)
}

/// The title's store, and at least one load, are ordered to `scope`.
fn assert_ordered(spirv: &[u8], scope: u32) {
    let all = accesses(spirv, SC_PHYSICAL);
    assert_eq!(memory_model(spirv), 3);
    assert!(all.iter().any(|a| a.load && a.mask & NON_PRIVATE != 0), "{all:?}");
    assert!(all.iter().any(|a| !a.load), "{all:?}");
    for a in all.iter().filter(|a| !a.load || a.mask & NON_PRIVATE != 0) {
        let want = NON_PRIVATE | if a.load { MAKE_VISIBLE } else { MAKE_AVAILABLE };
        assert_eq!((a.mask & want, a.scope), (want, Some(scope)), "{a:?}");
    }
    assert_valid(spirv);
}

#[test]
fn vk_memory_a_program_without_order_is_private() {
    let spirv = translated(&program(&[&LOAD, &STORE]), "1", ON);
    let all = accesses(&spirv, SC_PHYSICAL);
    assert_eq!(memory_model(&spirv), 3);
    assert!(all.iter().any(|a| a.load) && all.iter().any(|a| !a.load), "{all:?}");
    assert!(all.iter().all(|a| a.mask & NON_PRIVATE == 0), "{all:?}");
    assert_valid(&spirv);
}

#[test]
fn vk_memory_a_barrier_orders_to_the_workgroup() {
    assert_ordered(&translated(&program(&[&LOAD, &STORE, &[BARRIER], &LOAD, &STORE]), "1", ON), SCOPE_WORKGROUP);
}

#[test]
fn vk_memory_an_atomic_orders_to_the_workgroup() {
    assert_ordered(&translated(&program(&[&LOAD, &ATOMIC_ADD, &STORE]), "1", ON), SCOPE_WORKGROUP);
}

#[test]
fn vk_memory_a_glc_load_orders_to_the_device() {
    assert_ordered(&translated(&program(&[&LOAD_GLC, &STORE]), "1", ON), SCOPE_DEVICE);
}

#[test]
fn vk_memory_lds_is_always_shared_with_the_workgroup() {
    let words = [
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0281, // v_mov_b32 v1, 1
        0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
        BARRIER,
        0xD8D8_0000, 0x0400_0000, // ds_read_b32 v4, v0
        0xD834_0004, 0x0000_0400, // ds_write_b32 v0, v4 offset:4
        0xBF81_0000, // s_endpgm
    ];
    let spirv = translated(&compute(&words, false), "1", ON);
    let all = accesses(&spirv, SC_WORKGROUP);
    assert_eq!(memory_model(&spirv), 3);
    assert!(all.iter().any(|a| a.load) && all.iter().any(|a| !a.load), "{all:?}");
    for a in &all {
        let want = NON_PRIVATE | if a.load { MAKE_VISIBLE } else { MAKE_AVAILABLE };
        assert_eq!((a.mask, a.scope), (want, Some(SCOPE_WORKGROUP)));
    }
    let m = module(&spirv);
    let semantics: Vec<u32> = each(&m).filter(|i| i[0] & 0xFFFF == OP_CONTROL_BARRIER).map(|i| m.value[&i[3]]).collect();
    assert!(!semantics.is_empty() && semantics.iter().all(|s| s & 0x6000 == 0x6000), "{semantics:x?}");
    assert_valid(&spirv);
}

#[test]
fn vk_memory_needs_both_the_switch_and_the_device() {
    let p = program(&[&LOAD, &STORE]);
    let today = translated(&p, "0", support::STATED);
    assert_eq!(memory_model(&today), 1);
    assert!(translated(&p, "0", ON) == today, "the switch is off");
    assert!(translated(&p, "1", support::STATED) == today, "the device has no vulkanMemoryModel");
    assert!(translated(&p, "1", ON) != today);
}
