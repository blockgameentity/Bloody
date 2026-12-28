//! `VICTORY_VK_MEMORY_MODEL=1` (off, keyed; needs the device's `vulkanMemoryModel` and `vulkanMemoryModelDeviceScope`):
//! the finished module is moved from the GLSL450 memory model to Vulkan's.
//!
//! Under GLSL450 every access to storage may be ordered against another invocation's, so NVIDIA compiles nearly every
//! global load as `LDG...STRONG.SM`; the emitter itself writes no `Coherent`, no `Volatile` and no memory operand but
//! `Aligned`. Vulkan's model makes an access private unless it says otherwise. What the native program orders
//! ([`order_of`]) decides, for the whole module:
//!
//! | native program | its buffer and storage image accesses |
//! |---|---|
//! | none of the below | private |
//! | a barrier, a buffer or image atomic, a wait for its own stores | `NonPrivate`, available/visible to the workgroup |
//! | a `glc`/`slc`/`dlc` access, a cache invalidate or write-back, GDS | `NonPrivate`, available/visible to the device |
//!
//! Always `NonPrivate` to the workgroup: LDS, which the translation's own barriers order too. Always private: reads of the
//! root parameter block and of the pointer guard's memory, which no shader invocation writes and another reads.
//! Barriers and ordered atomics get the `MakeAvailable`/`MakeVisible` semantics GLSL450 implies. `Coherent` and `Volatile`,
//! which this model forbids, become device-visible accesses. A module with anything this pass does not know stays as it was.

use std::collections::HashMap;

use victory_shader::gfx10::{self, Fields};
use victory_shader::ir;
use victory_shader::native::NativeProgram;
use victory_shader::spv_features::{features, support};
use victory_spirv::module::literal_string;

/// What the native program orders between its invocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Order {
    None,
    Group,
    Device,
}

/// `spirv` under the Vulkan memory model when the switch and the device allow it.
pub(crate) fn apply(program: &NativeProgram, p: &ir::Program, spirv: Vec<u8>) -> Vec<u8> {
    if features() & support::VULKAN_MEMORY_MODEL == 0 {
        return spirv;
    }
    match run(&spirv, order_of(program, p)) {
        Some(out) => out,
        None => {
            tracing::debug!("a module keeps the GLSL450 memory model: it holds an access the Vulkan one is not written for");
            spirv
        }
    }
}

/// The strongest order any instruction of the program asks for.
pub(crate) fn order_of(program: &NativeProgram, p: &ir::Program) -> Order {
    // The IR drops the wait counts, so the names come from the machine code. Code that does not decode orders all.
    let Ok(code) = gfx10::decode(&program.patched_code()) else { return Order::Device };
    let named = code.iter().map(|i| name_order(i.name().unwrap_or("")));
    let cached = p.blocks.iter().flat_map(|b| &b.insts).map(|i| fields_order(i.name(), &i.fields));
    named.chain(cached).max().unwrap_or(Order::None)
}

fn name_order(name: &str) -> Order {
    let cache_op = name != "s_icache_inv"
        && (name.ends_with("_inv") || name.starts_with("s_dcache_") || name.starts_with("s_gcr"));
    if cache_op || name.starts_with("ds_gws") || name.starts_with("ds_ordered") {
        Order::Device
    } else if name == "s_barrier" || name == "s_waitcnt_vscnt" || name.contains("_atomic_") {
        Order::Group
    } else {
        Order::None
    }
}

fn fields_order(name: &str, fields: &Fields) -> Order {
    let cache = match fields {
        Fields::Ds { gds: true, .. } => return Order::Device,
        Fields::Smem { cache, .. } | Fields::Buffer { cache, .. } | Fields::Image { cache, .. } | Fields::Flat { cache, .. } => cache,
        _ => return Order::None,
    };
    // On an atomic `glc` only asks for the old value.
    let glc = cache.glc && !name.contains("_atomic_");
    if glc || cache.slc || cache.dlc { Order::Device } else { Order::None }
}

const OP_CAPABILITY: u32 = 17;
const OP_EXTENSION: u32 = 10;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_IMAGE_READ: u32 = 98;
const OP_IMAGE_WRITE: u32 = 99;
const OP_BITCAST: u32 = 124;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_IADD: u32 = 128;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_MEMORY_BARRIER: u32 = 225;
const OP_TYPE_UNTYPED_POINTER: u32 = 4417;

const DEC_VOLATILE: u32 = 21;
const DEC_COHERENT: u32 = 23;
const DEC_BINDING: u32 = 33;
const DEC_SET: u32 = 34;

const SC_UNIFORM: u32 = 2;
const SC_WORKGROUP: u32 = 4;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_PHYSICAL: u32 = 5349;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;

/// `MemoryAccess` bits.
const VOLATILE: u32 = 0x1;
const ALIGNED: u32 = 0x2;
const NONTEMPORAL: u32 = 0x4;
const MAKE_AVAILABLE: u32 = 0x8;
const MAKE_VISIBLE: u32 = 0x10;
const NON_PRIVATE: u32 = 0x20;

/// `ImageOperands` bits.
const TEXEL_AVAILABLE: u32 = 0x100;
const TEXEL_VISIBLE: u32 = 0x200;
const TEXEL_NON_PRIVATE: u32 = 0x400;
const TEXEL_VOLATILE: u32 = 0x800;

/// The module's words, and what of it the accesses need to know.
struct Module {
    w: Vec<u32>,
    /// Start of every instruction.
    at: Vec<usize>,
    /// Storage class of every pointer.
    class: HashMap<u32, u32>,
    /// Where each id used in an address is defined.
    def: HashMap<u32, usize>,
    /// Values of the `u32` constants.
    value: HashMap<u32, u32>,
    /// The parameter block: set 0, binding 0.
    root: Option<u32>,
    /// Per variable, whether everything stored to it is the guard header's address.
    header_vars: HashMap<u32, bool>,
}

impl Module {
    fn read(bytes: &[u8]) -> Option<Module> {
        if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
            return None;
        }
        let w: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let mut at = Vec::new();
        let mut i = 5;
        while i < w.len() {
            let n = (w[i] >> 16) as usize;
            if n == 0 || i + n > w.len() {
                return None;
            }
            at.push(i);
            i += n;
        }
        let mut m = Module {
            w,
            at,
            class: HashMap::new(),
            def: HashMap::new(),
            value: HashMap::new(),
            root: None,
            header_vars: HashMap::new(),
        };
        m.index();
        Some(m)
    }

    fn index(&mut self) {
        let mut pointer_types: HashMap<u32, u32> = HashMap::new();
        let mut u32_ty = 0;
        let (mut set0, mut binding0) = (Vec::new(), Vec::new());
        let mut stores = Vec::new();
        for &s in &self.at {
            let i = &self.w[s..s + (self.w[s] >> 16) as usize];
            match i[0] & 0xFFFF {
                OP_TYPE_INT if i.len() == 4 && i[2..] == [32, 0] => u32_ty = i[1],
                OP_TYPE_POINTER | OP_TYPE_UNTYPED_POINTER if i.len() >= 3 => {
                    pointer_types.insert(i[1], i[2]);
                }
                OP_CONSTANT if i.len() == 4 && i[1] == u32_ty => {
                    self.value.insert(i[2], i[3]);
                }
                OP_DECORATE if i.len() == 4 && i[2..] == [DEC_SET, 0] => set0.push(i[1]),
                OP_DECORATE if i.len() == 4 && i[2..] == [DEC_BINDING, 0] => binding0.push(i[1]),
                OP_STORE if i.len() >= 3 => stores.push((i[1], i[2])),
                op => {
                    if matches!(op, OP_VARIABLE | OP_LOAD | 65..=67 | OP_BITCAST | OP_CONVERT_U_TO_PTR | OP_IADD) && i.len() >= 4 {
                        self.def.insert(i[2], s);
                    }
                    // No instruction without a result has a pointer type as its first operand past the declarations.
                    if i.len() >= 3 && let Some(&class) = pointer_types.get(&i[1]) {
                        self.class.insert(i[2], class);
                    }
                }
            }
        }
        self.root = set0
            .into_iter()
            .find(|v| binding0.contains(v) && self.class.get(v) == Some(&SC_STORAGE_BUFFER));
        for (to, value) in stores {
            let header = self.header_read(value);
            *self.header_vars.entry(to).or_insert(true) &= header;
        }
    }

    /// The instruction that defines `id`, if it is one an address is made of.
    fn def(&self, id: u32) -> Option<&[u32]> {
        let s = *self.def.get(&id)?;
        Some(&self.w[s..s + (self.w[s] >> 16) as usize])
    }

    /// The variable an access chain starts at.
    fn base(&self, mut id: u32) -> u32 {
        while let Some(i) = self.def(id)
            && matches!(i[0] & 0xFFFF, 65..=67)
        {
            id = i[3];
        }
        id
    }

    fn in_root(&self, pointer: u32) -> bool {
        self.root.is_some_and(|r| self.base(pointer) == r)
    }

    /// Whether `id` is the guard header's address as read from its slot of the parameter block.
    fn header_read(&self, id: u32) -> bool {
        let Some(load) = self.def(id).filter(|i| i[0] & 0xFFFF == OP_LOAD) else { return false };
        self.in_root(load[3])
            && self.def(load[3]).is_some_and(|chain| {
                chain.len() > 4
                    && chain.last().and_then(|k| self.value.get(k)) == Some(&victory_shader::emit::POINTER_CHECK_SLOT)
            })
    }

    /// Whether `id` is an address made by adding to the guard header's.
    #[allow(clippy::wrong_self_convention)]
fn from_header(&self, id: u32, depth: u32) -> bool {
        let Some(i) = self.def(id) else { return false };
        match i[0] & 0xFFFF {
            OP_LOAD => self.header_read(id) || self.header_vars.get(&i[3]) == Some(&true),
            OP_IADD if depth > 0 && i.len() == 5 => self.from_header(i[3], depth - 1) || self.from_header(i[4], depth - 1),
            _ => false,
        }
    }

    /// Whether a pointer points into the guard's memory (the header and the tables behind it).
    fn in_guard(&self, mut pointer: u32) -> bool {
        while let Some(i) = self.def(pointer) {
            match i[0] & 0xFFFF {
                65..=67 | OP_BITCAST => pointer = i[3],
                OP_CONVERT_U_TO_PTR => return self.from_header(i[3], 6),
                _ => return false,
            }
        }
        false
    }
}

/// The `u32` constants of the new module: those there, and those added.
struct Constants {
    ids: HashMap<u32, u32>,
    ty: u32,
    bound: u32,
    added: Vec<u32>,
}

impl Constants {
    fn id(&mut self, value: u32) -> u32 {
        if let Some(&id) = self.ids.get(&value) {
            return id;
        }
        let id = self.bound;
        self.bound += 1;
        self.added.extend([4 << 16 | OP_CONSTANT, self.ty, id, value]);
        self.ids.insert(value, id);
        id
    }

    /// Semantics with what GLSL450 implies written out: a release makes available, an acquire makes visible.
    fn semantics(&mut self, m: &Module, id: u32) -> Option<u32> {
        let old = *m.value.get(&id)?;
        let mut new = old;
        if new & 0x10 != 0 {
            new = new & !0x10 | 0x8; // the model has no SequentiallyConsistent
        }
        if new & 0x1FC0 != 0 {
            new |= if new & (0x4 | 0x8) != 0 { 0x2000 } else { 0 };
            new |= if new & (0x2 | 0x8) != 0 { 0x4000 } else { 0 };
        }
        Some(if new == old { id } else { self.id(new) })
    }
}

/// How the module's accesses are to be written.
struct Rules {
    order: Order,
    /// The entry point has a workgroup; elsewhere the scope is not allowed.
    group: bool,
    coherent: bool,
    volatile: bool,
}

impl Rules {
    /// The scope an access is made available or visible to, `Some(None)` for `NonPrivate` alone and `None` for private.
    fn shared(&self) -> Option<Option<u32>> {
        match self.order {
            Order::None => None,
            Order::Group => Some(self.group.then_some(SCOPE_WORKGROUP)),
            Order::Device => Some(Some(SCOPE_DEVICE)),
        }
    }

    fn of(&self, m: &Module, pointer: u32, load: bool) -> Option<Option<Option<u32>>> {
        Some(match *m.class.get(&pointer)? {
            SC_WORKGROUP => Some(Some(SCOPE_WORKGROUP)),
            SC_STORAGE_BUFFER if load && !self.coherent && m.in_root(pointer) => None,
            SC_PHYSICAL if load && m.in_guard(pointer) => None,
            SC_UNIFORM | SC_STORAGE_BUFFER | SC_PHYSICAL => self.shared(),
            _ => None,
        })
    }
}

/// The module under the Vulkan memory model; `None` when it holds something this is not written for.
pub(crate) fn run(bytes: &[u8], order: Order) -> Option<Vec<u8>> {
    let m = Module::read(bytes)?;
    let mut rules = Rules { order, group: false, coherent: false, volatile: false };
    let mut u32_ty = None;
    for &s in &m.at {
        let i = &m.w[s..s + (m.w[s] >> 16) as usize];
        match i[0] & 0xFFFF {
            OP_MEMORY_MODEL if i[2] != 1 => return None,
            // GLCompute and MeshEXT.
            OP_ENTRY_POINT => rules.group = matches!(i[1], 5 | 5365),
            OP_TYPE_INT if i[2..] == [32, 0] => u32_ty = Some(i[1]),
            op => {
                if let Some(d) = forbidden(op, i) {
                    rules.order = Order::Device;
                    rules.coherent = true;
                    rules.volatile |= d == DEC_VOLATILE;
                }
            }
        }
    }
    let mut c = Constants { ids: HashMap::new(), ty: u32_ty?, bound: m.w[3], added: Vec::new() };
    for (&id, &value) in &m.value {
        // The lowest id, so that the output does not depend on the map's order.
        let known = c.ids.entry(value).or_insert(id);
        *known = id.min(*known);
    }
    let (mut head, mut body) = (m.w[..5].to_vec(), Vec::with_capacity(m.w.len() + m.w.len() / 8));
    for capability in [5345, 5346] {
        head.extend([2 << 16 | OP_CAPABILITY, capability]); // VulkanMemoryModel, VulkanMemoryModelDeviceScope
    }
    let mut in_functions = false;
    let mut extension = false;
    for &s in &m.at {
        let i = &m.w[s..s + (m.w[s] >> 16) as usize];
        let op = i[0] & 0xFFFF;
        if op != OP_CAPABILITY && !extension {
            extension = true;
            let name = literal_string("SPV_KHR_vulkan_memory_model");
            head.push((name.len() as u32 + 1) << 16 | OP_EXTENSION);
            head.extend(name);
        }
        in_functions |= op == OP_FUNCTION;
        let out = if in_functions { &mut body } else { &mut head };
        match op {
            OP_MEMORY_MODEL => out.extend([i[0], i[1], 3]),
            _ if forbidden(op, i).is_some() => {}
            OP_LOAD => access(out, &m, &rules, &mut c, i, 4, i[3], true)?,
            OP_STORE => access(out, &m, &rules, &mut c, i, 3, i[1], false)?,
            OP_IMAGE_READ => texel(out, &rules, &mut c, i, 5, true)?,
            OP_IMAGE_WRITE => texel(out, &rules, &mut c, i, 4, false)?,
            OP_CONTROL_BARRIER => ordered(out, &m, &mut c, i, &[3])?,
            OP_MEMORY_BARRIER => ordered(out, &m, &mut c, i, &[2])?,
            228 => ordered(out, &m, &mut c, i, &[3])?,
            230 | 231 => ordered(out, &m, &mut c, i, &[5, 6])?,
            227 | 229 | 232..=242 | 5614 | 5615 | 6035 => ordered(out, &m, &mut c, i, &[5])?,
            // OpCopyMemory(Sized), the atomic flags, a sparse read.
            63 | 64 | 318 | 319 | 320 => return None,
            _ => out.extend_from_slice(i),
        }
    }
    head.extend(c.added);
    head[3] = c.bound;
    head.extend(body);
    Some(head.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// The decoration of an `OpDecorate` or `OpMemberDecorate` this memory model does not have.
fn forbidden(op: u32, i: &[u32]) -> Option<u32> {
    let decoration = match op {
        OP_DECORATE => *i.get(2)?,
        OP_MEMBER_DECORATE => *i.get(3)?,
        _ => return None,
    };
    matches!(decoration, DEC_VOLATILE | DEC_COHERENT).then_some(decoration)
}

/// An `OpLoad` or `OpStore` whose memory operands, if any, start at `mask_at`.
#[allow(clippy::too_many_arguments)]
fn access(
    out: &mut Vec<u32>,
    m: &Module,
    rules: &Rules,
    c: &mut Constants,
    i: &[u32],
    mask_at: usize,
    pointer: u32,
    load: bool,
) -> Option<()> {
    let Some(scope) = rules.of(m, pointer, load)? else {
        out.extend_from_slice(i);
        return Some(());
    };
    let mut mask = i.get(mask_at).copied().unwrap_or(0);
    if mask & !(VOLATILE | ALIGNED | NONTEMPORAL) != 0 {
        return None;
    }
    mask |= NON_PRIVATE | if rules.volatile { VOLATILE } else { 0 };
    if scope.is_some() {
        mask |= if load { MAKE_VISIBLE } else { MAKE_AVAILABLE };
    }
    let start = out.len();
    out.extend_from_slice(&i[..mask_at]);
    out.push(mask);
    out.extend_from_slice(i.get(mask_at + 1..).unwrap_or(&[]));
    out.extend(scope.map(|s| c.id(s)));
    out[start] = ((out.len() - start) as u32) << 16 | i[0] & 0xFFFF;
    Some(())
}

/// An `OpImageRead` or `OpImageWrite` whose image operands, if any, start at `mask_at`.
fn texel(out: &mut Vec<u32>, rules: &Rules, c: &mut Constants, i: &[u32], mask_at: usize, load: bool) -> Option<()> {
    let Some(scope) = rules.shared() else {
        out.extend_from_slice(i);
        return Some(());
    };
    let mut mask = i.get(mask_at).copied().unwrap_or(0);
    // Operands follow in bit order: nothing at or past the texel bits may be there already.
    if mask >= TEXEL_AVAILABLE {
        return None;
    }
    mask |= TEXEL_NON_PRIVATE | if rules.volatile { TEXEL_VOLATILE } else { 0 };
    if scope.is_some() {
        mask |= if load { TEXEL_VISIBLE } else { TEXEL_AVAILABLE };
    }
    let start = out.len();
    out.extend_from_slice(&i[..mask_at]);
    out.push(mask);
    out.extend_from_slice(i.get(mask_at + 1..).unwrap_or(&[]));
    out.extend(scope.map(|s| c.id(s)));
    out[start] = ((out.len() - start) as u32) << 16 | i[0] & 0xFFFF;
    Some(())
}

/// A barrier or an atomic, with its semantics operands at `at`.
fn ordered(out: &mut Vec<u32>, m: &Module, c: &mut Constants, i: &[u32], at: &[usize]) -> Option<()> {
    let start = out.len();
    out.extend_from_slice(i);
    for &k in at {
        out[start + k] = c.semantics(m, *i.get(k)?)?;
    }
    Some(())
}

#[cfg(test)]
#[path = "vk_memory_tests.rs"]
mod tests;
