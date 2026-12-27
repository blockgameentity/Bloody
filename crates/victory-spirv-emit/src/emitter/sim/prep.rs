//! What the interpreter reads from a module before any invocation runs:
//! types, constants, module-scope variables and their storage classes, the
//! functions and their blocks. One [`Prep`] serves every invocation of a
//! workgroup (`group.rs`).

use std::collections::HashMap;

use victory_spirv::parse::{Instruction, parse};

use super::{Ty, Val, mem::Hooks, zero_of};

/// `StorageClass` numbers the scheduler cares about.
pub(crate) const INPUT: u32 = 1;
pub(crate) const OUTPUT: u32 = 3;
pub(crate) const WORKGROUP: u32 = 4;
pub(crate) const STORAGE_BUFFER: u32 = 12;
pub(crate) const PUSH_CONSTANT: u32 = 9;

pub(crate) struct Prep<'m> {
    pub insts: Vec<Instruction<'m>>,
    pub types: HashMap<u32, Ty>,
    /// Constants, and a pointer value per module-scope variable.
    pub vals: HashMap<u32, Val>,
    /// Module-scope variables' initial values.
    pub vars: HashMap<u32, Val>,
    /// Each module-scope variable's storage class.
    pub class: HashMap<u32, u32>,
    /// `(variable, BuiltIn number)` of every decorated built-in.
    pub builtins: Vec<(u32, u32)>,
    pub glsl_sets: Vec<u32>,
    pub funcs: HashMap<u32, usize>,
    /// The entry function's first instruction.
    pub body: usize,
    /// Byte widths of narrow UConvert results used by physical stores.
    pub narrow: HashMap<u32, u32>,
    pub labels: HashMap<u32, usize>,
    /// Module-scope variables with a value before any store: an initialiser,
    /// a host-supplied buffer, or an input.
    pub defined: std::collections::HashSet<u32>,
    /// What each module-scope variable points to.
    pub var_types: HashMap<u32, u32>,
    /// `OpExecutionMode DenormFlushToZero 32`: `f32` denormal operands and
    /// results of float arithmetic and compares are read and written as zero
    /// (what a device with a hardware denormal mode does; `ops::ftz`).
    pub ftz32: bool,
    /// `OpDecorate %arr ArrayStride bytes`.
    pub array_strides: HashMap<u32, u32>,
    /// `OpMemberDecorate %struct member Offset bytes`.
    pub member_offsets: HashMap<(u32, u32), u32>,
    /// Pointee type ID of pointer-producing instructions (`OpAccessChain`,
    /// `OpInBoundsAccessChain`, `OpConvertUToPtr`, `OpBitcast`).
    pub ptr_pointee: HashMap<u32, u32>,
    /// A `Fragment` entry point: every invocation has outputs of its own.
    pub fragment: bool,
}

impl Prep<'_> {
    /// Whether every invocation of the workgroup sees one copy of `var`.
    pub fn shared(&self, var: u32) -> bool {
        match self.class.get(&var) {
            Some(&OUTPUT) => !self.fragment,
            class => matches!(class, Some(&(WORKGROUP | STORAGE_BUFFER))),
        }
    }
}

pub(crate) fn prepare<'m>(module: &'m [u8], hooks: &mut dyn Hooks) -> Prep<'m> {
    let insts = parse(module).expect("a module");
    let mut funcs: HashMap<u32, usize> = HashMap::new();
    let mut slots: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut types: HashMap<u32, Ty> = HashMap::new();
    let mut vals: HashMap<u32, Val> = HashMap::new();
    let mut vars: HashMap<u32, Val> = HashMap::new();
    let mut class: HashMap<u32, u32> = HashMap::new();
    let mut glsl_sets: Vec<u32> = Vec::new();
    let mut builtins: Vec<(u32, u32)> = Vec::new();
    let mut defined = std::collections::HashSet::new();
    let mut var_types = HashMap::new();
    let mut body = None;
    let mut ftz32 = false;
    let mut fragment = false;
    let mut array_strides: HashMap<u32, u32> = HashMap::new();
    let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
    for (at, i) in insts.iter().enumerate() {
        let o = &i.operands;
        match i.op {
            11 => glsl_sets.push(o[0]),
            15 => fragment = o[0] == 4,
            // `OpExecutionMode %main DenormFlushToZero 32`.
            16 if o.get(1) == Some(&4460) && o.get(2) == Some(&32) => ftz32 = true,
            71 if o.get(1) == Some(&6) => {
                array_strides.insert(o[0], o[2]);
            }
            72 if o.get(2) == Some(&35) => {
                member_offsets.insert((o[0], o[1]), o[3]);
            }
            71 if o.get(1) == Some(&34) => slots.entry(o[0]).or_default().0 = o[2],
            71 if o.get(1) == Some(&33) => slots.entry(o[0]).or_default().1 = o[2],
            // `OpDecorate %id BuiltIn n`: a built-in a caller may preset.
            71 if o.get(1) == Some(&11) => builtins.push((o[0], o[2])),
            // `OpDecorate %id Location n`: an interpolant a caller may preset, named `0x10000 + n`.
            71 if o.get(1) == Some(&30) => builtins.push((o[0], 0x1_0000 + o[2])),
            19 => {
                types.insert(o[0], Ty::Void);
            }
            20 => {
                types.insert(o[0], Ty::Bool);
            }
            21 => {
                types.insert(o[0], Ty::Int(o[1]));
            }
            22 => {
                let t = match o[1] {
                    16 => Ty::Half,
                    64 => Ty::Double,
                    _ => Ty::Float,
                };
                types.insert(o[0], t);
            }
            23 => {
                types.insert(o[0], Ty::Vector(o[1], o[2]));
            }
            28 => {
                let length = vals.get(&o[2]).map_or(0, Val::u);
                types.insert(o[0], Ty::Array(o[1], length));
            }
            29 => {
                types.insert(o[0], Ty::Array(o[1], 0));
            }
            30 => {
                types.insert(o[0], Ty::Struct(o[1..].to_vec()));
            }
            32 => {
                types.insert(o[0], Ty::Pointer(o[2]));
            }
            // Also the ray query and acceleration structure types.
            33 | 24 | 25 | 26 | 27 | 4472 | 5341 => {
                types.insert(o[0], Ty::Other);
            }
            41 => {
                vals.insert(o[1], Val::Bool(true));
            }
            42 => {
                vals.insert(o[1], Val::Bool(false));
            }
            // A specialization constant (a literal S#'s sampler index): its default.
            43 | 50 => {
                let v = match &types[&o[0]] {
                    Ty::Int(64) => Val::Long(u64::from(o[2]) | u64::from(*o.get(3).unwrap_or(&0)) << 32),
                    Ty::Half => Val::Half(o[2] as u16),
                    Ty::Float => Val::Float(f32::from_bits(o[2])),
                    Ty::Double => {
                        Val::Double(f64::from_bits(u64::from(o[2]) | u64::from(*o.get(3).unwrap_or(&0)) << 32))
                    }
                    _ => Val::Int(o[2]),
                };
                vals.insert(o[1], v);
            }
            44 => {
                vals.insert(o[1], Val::Comp(o[2..].iter().map(|p| vals[p].clone()).collect()));
            }
            // A module-scope `OpUndef` (an export's disabled channel): zero.
            1 | 46 => {
                let zero = zero_of(&types, o[0]);
                vals.insert(o[1], zero);
            }
            // Images and samplers (`UniformConstant`): an opaque handle; image
            // instructions answer zero (`step.rs`).
            59 | 4418 if body.is_none() && o[2] == 0 => {
                vals.insert(o[1], Val::Ptr(o[1], vec![]));
                vars.insert(o[1], Val::Int(0));
                class.insert(o[1], 0);
                defined.insert(o[1]);
            }
            59 if body.is_none() => {
                let Ty::Pointer(pointee) = types[&o[0]].clone() else { panic!("variable of a non-pointer") };
                var_types.insert(o[1], pointee);
                if o.get(3).is_some() || o[2] == INPUT || o[2] == OUTPUT || o[2] == PUSH_CONSTANT || slots.contains_key(&o[1]) {
                    defined.insert(o[1]);
                }
                let init = match o.get(3) {
                    Some(c) => vals[c].clone(),
                    None if o[2] == PUSH_CONSTANT => hooks.push_constants().unwrap_or_else(|| zero_of(&types, pointee)),
                    None => zero_of(&types, pointee),
                };
                // A `StorageBuffer` the fake memory serves (the root block).
                let init = match slots.get(&o[1]).filter(|_| o[2] == STORAGE_BUFFER) {
                    Some(&(set, binding)) => match hooks.storage(set, binding) {
                        Some(words) => Val::Comp(vec![Val::Comp(words.into_iter().map(Val::Long).collect())]),
                        None => init,
                    },
                    None => init,
                };
                let init = match (&init, o[2]) {
                    (Val::Comp(w), WORKGROUP) if w.len() == 5 && w.iter().all(|x| matches!(x, Val::Int(_))) => {
                        match hooks.mesh_sync() {
                            Some(words) => {
                                defined.insert(o[1]);
                                Val::Comp(words.into_iter().map(Val::Int).collect())
                            }
                            None => init,
                        }
                    }
                    _ => init,
                };
                vars.insert(o[1], init);
                vals.insert(o[1], Val::Ptr(o[1], vec![]));
                class.insert(o[1], o[2]);
            }
            54 if body.is_none() => {
                body = Some(at + 1);
                funcs.insert(o[1], at + 1);
            }
            54 => {
                funcs.insert(o[1], at + 1);
            }
            _ => {}
        }
    }
    let body = body.expect("a function");
    let mut narrow = HashMap::new();
    let mut labels: HashMap<u32, usize> = HashMap::new();
    let mut ptr_pointee: HashMap<u32, u32> = HashMap::new();
    for (at, i) in insts.iter().enumerate().skip(body) {
        if i.op == 113 && let Ty::Int(bits @ (8 | 16)) = types[&i.operands[0]] {
            narrow.insert(i.operands[1], bits / 8);
        }
        if matches!(i.op, 65 | 66 | 120 | 124)
            && let Some(Ty::Pointer(pt)) = i.operands.first().and_then(|t| types.get(t))
        {
            ptr_pointee.insert(i.operands[1], *pt);
        }
        if i.op == 248 {
            labels.insert(i.operands[0], at);
        }
    }
    Prep {
        insts,
        narrow,
        types,
        vals,
        vars,
        class,
        builtins,
        glsl_sets,
        funcs,
        body,
        labels,
        defined,
        var_types,
        ftz32,
        array_strides,
        member_offsets,
        ptr_pointee,
        fragment,
    }
}
