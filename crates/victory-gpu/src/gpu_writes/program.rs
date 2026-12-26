//! What a shader's programs may write through its root arguments, by the resource list the console compiler made.

use std::sync::OnceLock;

use victory_shader::native::{HwStage, NativeProgram, ResourceType, RootType};

pub(crate) use crate::dispatch_hint::deep::stores::How;

#[derive(Debug, Default)]
pub(crate) struct Program {
    /// `(root slot, table slot)` of every unordered view in a table.
    pub tables: Vec<(u32, u32)>,
    /// Root slots that hold the address of memory it writes.
    pub roots: Vec<u32>,
    /// It takes a view from the resource heap by index, or its list is not known: it may write through any view.
    pub open: bool,
    /// [`How`] it writes through each of `tables`; found when one of them first reaches the heap.
    pub(super) how: OnceLock<Vec<How>>,
}

impl Program {
    pub(crate) fn open() -> Self {
        Self { open: true, ..Self::default() }
    }

    /// Of a shader container: all its programs together.
    pub(crate) fn of(container: &[u8]) -> Self {
        programs(container).map_or_else(Self::open, |p| Self::of_programs(&p))
    }

    pub(super) fn of_programs(programs: &[NativeProgram]) -> Self {
        let mut out = Self { open: programs.is_empty(), ..Self::default() };
        for p in programs {
            for u in p.used.iter().filter(|u| u.kind == ResourceType::Uav) {
                let slot = p.layout.iter().find(|l| l.root == u.root && l.user_data == u.user_data).map(|l| u32::from(l.slot));
                match (u.root, slot) {
                    (RootType::Table, Some(root)) if u.table_offset_dwords % 8 == 0 => push(&mut out.tables, (root, u.table_offset_dwords / 8)),
                    (RootType::Descriptor, Some(root)) => push(&mut out.roots, root),
                    _ => out.open = true,
                }
            }
        }
        out
    }

    pub(crate) fn writes_nothing(&self) -> bool {
        self.tables.is_empty() && self.roots.is_empty() && !self.open
    }

    /// How the programs of `container` (this one's) write through `tables[i]`.
    pub(crate) fn how(&self, i: usize, container: &[u8]) -> How {
        let all = self.how.get_or_init(|| {
            let mut out = vec![How::Never; self.tables.len()];
            for p in programs(container).unwrap_or_default() {
                for (o, h) in out.iter_mut().zip(crate::dispatch_hint::deep::stores::how(&p, &self.tables)) {
                    *o = (*o).max(h);
                }
            }
            out
        });
        all[i]
    }
}

fn push<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}

fn programs(container: &[u8]) -> Option<Vec<NativeProgram>> {
    let c = victory_shader::Container::parse(container).ok()?;
    let p = victory_shader::native::native_programs(c.part(victory_shader::FourCC::DXIL)?.data).ok()?;
    p.iter().any(|p| matches!(p.stage, HwStage::Cs) || !p.code.is_empty()).then_some(p)
}
