//! Whether the stages of a graphics pipeline still fit when an in-run A/B swaps some of their modules.
//!
//! What a pixel program reads must be written, at the same location and channel and with the same type, by the
//! vertex or mesh program before it. A switch that moves locations changes both programs, so a pipeline with
//! one of them swapped would read garbage and be timed as if it drew. Only what the swap *breaks* is refused:
//! an input the base pipeline leaves unwritten too is the title's. What the list and the pass were set up for
//! (vertex attributes, colour outputs) must not move at all.

use std::collections::{BTreeMap, HashMap};

use victory_shaders::fast_cache::CachedSpirv;

/// One stage of a pipeline and the module it is made of.
pub(crate) struct Stage<'a> {
    pub(crate) stage: &'a str,
    pub(crate) hash: &'a str,
    pub(crate) module: &'a CachedSpirv,
}

/// `(index, location, channel)` -> scalar type.
type Channels = BTreeMap<(u32, u32, u32), String>;

#[derive(Default)]
struct Io {
    inputs: Channels,
    outputs: Channels,
}

const INPUT: u32 = 1;
const OUTPUT: u32 = 3;
const LOCATION: u32 = 30;
const COMPONENT: u32 = 31;
const INDEX: u32 = 32;
const PER_PRIMITIVE: u32 = 5271;
const PER_VERTEX: u32 = 5285;

enum Type {
    Scalar(String),
    Vector(u32, u32),
    /// Element and the id of the length.
    Array(u32, u32),
    Struct(Vec<u32>),
}

/// The part of a module that says what its interface variables are.
#[derive(Default)]
struct Module {
    types: HashMap<u32, Type>,
    pointers: HashMap<u32, u32>,
    constants: HashMap<u32, u32>,
    /// `(id, member or MAX, decoration)` -> its operand.
    decorations: HashMap<(u32, u32, u32), u32>,
    /// `(id, pointer type, storage class)`.
    variables: Vec<(u32, u32, u32)>,
}

const WHOLE: u32 = u32::MAX;

impl Module {
    fn parse(spirv: &[u8]) -> Option<Self> {
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if words.len() < 5 || words[0] != 0x0723_0203 {
            return None;
        }
        let mut m = Self::default();
        let mut at = 5;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            let w = words.get(at..at + len).filter(|w| !w.is_empty())?;
            match (w[0] & 0xffff, &w[1..]) {
                (21, [id, width, signed]) => drop(m.types.insert(*id, Type::Scalar(format!("{}{width}", if *signed == 0 { 'u' } else { 'i' })))),
                (22, [id, width, ..]) => drop(m.types.insert(*id, Type::Scalar(format!("f{width}")))),
                (23, [id, of, n]) => drop(m.types.insert(*id, Type::Vector(*of, *n))),
                (28, [id, of, len]) => drop(m.types.insert(*id, Type::Array(*of, *len))),
                (30, [id, members @ ..]) => drop(m.types.insert(*id, Type::Struct(members.to_vec()))),
                (32, [id, _, to]) => drop(m.pointers.insert(*id, *to)),
                (43, [_, id, value, ..]) => drop(m.constants.insert(*id, *value)),
                (59, [ty, id, class @ (INPUT | OUTPUT), ..]) => m.variables.push((*id, *ty, *class)),
                (71, [id, what, rest @ ..]) => drop(m.decorations.insert((*id, WHOLE, *what), rest.first().copied().unwrap_or(1))),
                (72, [id, member, what, rest @ ..]) => drop(m.decorations.insert((*id, *member, *what), rest.first().copied().unwrap_or(1))),
                // The first function: the interface is behind us.
                (54, _) => break,
                _ => {}
            }
            at += len;
        }
        Some(m)
    }

    /// Lays `ty` out from `(index, location, channel)` and answers the location behind it.
    fn lay(&self, ty: u32, index: u32, location: u32, channel: u32, mark: &str, out: &mut Channels) -> u32 {
        match self.types.get(&ty) {
            Some(Type::Scalar(name)) => {
                out.insert((index, location, channel), format!("{name}{mark}"));
                location + 1
            }
            Some(Type::Vector(of, n)) => {
                for i in 0..*n {
                    self.lay(*of, index, location, channel + i, mark, out);
                }
                location + 1
            }
            Some(Type::Array(of, len)) => {
                let n = self.constants.get(len).copied().unwrap_or(1);
                (0..n).fold(location, |at, _| self.lay(*of, index, at, channel, mark, out))
            }
            _ => location,
        }
    }

    fn io(&self, stage: &str) -> Io {
        let mut io = Io::default();
        for &(id, pointer, class) in &self.variables {
            let Some(&pointee) = self.pointers.get(&pointer) else { continue };
            let decorated = |on: u32, member: u32, what: u32| self.decorations.get(&(on, member, what)).copied();
            let per_vertex = decorated(id, WHOLE, PER_VERTEX).is_some();
            // A mesh program writes an array over its vertices or primitives, a pixel program may read one over the
            // triangle's corners: the interface is the element.
            let arrayed = (stage == "mesh" && class == OUTPUT) || (class == INPUT && per_vertex);
            let element = match self.types.get(&pointee) {
                Some(Type::Array(of, _)) if arrayed => *of,
                _ => pointee,
            };
            let out = if class == INPUT { &mut io.inputs } else { &mut io.outputs };
            let mark = |primitive: bool| if primitive { " per primitive" } else { "" };
            let primitive = decorated(id, WHOLE, PER_PRIMITIVE).is_some();
            let index = decorated(id, WHOLE, INDEX).unwrap_or(0);
            if let Some(location) = decorated(id, WHOLE, LOCATION) {
                let channel = decorated(id, WHOLE, COMPONENT).unwrap_or(0);
                if let Some(Type::Struct(members)) = self.types.get(&element) {
                    members.iter().fold(location, |at, m| self.lay(*m, index, at, 0, mark(primitive), out));
                } else {
                    self.lay(element, index, location, channel, mark(primitive), out);
                }
            } else if let Some(Type::Struct(members)) = self.types.get(&element) {
                for (i, ty) in members.iter().enumerate() {
                    let i = i as u32;
                    // Built-in members have none.
                    let Some(location) = decorated(element, i, LOCATION) else { continue };
                    let channel = decorated(element, i, COMPONENT).unwrap_or(0);
                    let primitive = primitive || decorated(element, i, PER_PRIMITIVE).is_some();
                    self.lay(*ty, index, location, channel, mark(primitive), out);
                }
            }
        }
        io
    }
}

struct Pipeline {
    /// The vertex or mesh stage.
    before: Option<Io>,
    pixel: Option<Io>,
}

impl Pipeline {
    fn of(stages: &[Stage<'_>]) -> Result<Self, String> {
        let io = |s: &Stage<'_>| {
            Module::parse(&s.module.spirv).map(|m| m.io(s.stage)).ok_or_else(|| format!("{} {}: its module does not parse", s.stage, s.hash))
        };
        let find = |pixel: bool| stages.iter().find(|s| (s.stage == "pixel") == pixel).map(io).transpose();
        Ok(Self { before: find(false)?, pixel: find(true)? })
    }

    /// The pixel program's inputs nothing writes as it reads them.
    fn unwritten(&self) -> Channels {
        let (Some(before), Some(pixel)) = (&self.before, &self.pixel) else {
            return Channels::default();
        };
        pixel.inputs.iter().filter(|(at, ty)| before.outputs.get(at) != Some(ty)).map(|(at, ty)| (*at, ty.clone())).collect()
    }
}

/// `Err` with the reason when `arm`, the stages of `base` with some modules swapped, is no pipeline that can
/// stand in for it. The stages come in the same order in both.
pub(crate) fn fits(base: &[Stage<'_>], arm: &[Stage<'_>]) -> Result<(), String> {
    for (b, a) in base.iter().zip(arm) {
        if b.module.vertex_inputs != a.module.vertex_inputs {
            return Err(format!("{} {}: the variant reads other vertex attributes", b.stage, b.hash));
        }
    }
    let (was, is) = (Pipeline::of(base)?, Pipeline::of(arm)?);
    if let (Some(b), Some(a)) = (&was.pixel, &is.pixel)
        && b.outputs != a.outputs
    {
        let hash = base.iter().find(|s| s.stage == "pixel").map_or("", |s| s.hash);
        return Err(format!("pixel {hash}: the variant's colour outputs differ from the base's"));
    }
    let known = was.unwritten();
    if let Some(((_, location, channel), ty)) = is.unwritten().into_iter().find(|(at, _)| !known.contains_key(at)) {
        let names: Vec<String> = base.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect();
        return Err(format!(
            "{}: the variant's pixel input at location {location} channel {channel} ({ty}) is not written by the stage before it (list both hashes)",
            names.join(" + ")
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "interface_tests.rs"]
pub(crate) mod tests;
