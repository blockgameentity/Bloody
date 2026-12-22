//! A walk as another table says it (`rt_tables::walks`), flat and in values:
//! the shared input of the cut. [`of_inputs`] takes what the matcher proves,
//! which is the counted shadow shape, and refuses the rest by name; nothing is
//! approximated.

use super::{Cut, Flags, Walk, of_walks};
use crate::native::NativeProgram;
use crate::rt_sites::{Form, Meaning, Site, SiteFlags};

/// A float the query is given: constant bits, or what a VGPR holds at E.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    Const(u32),
    Reg(u8),
}

/// Which values of the body's decision register commit the candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Commit {
    Eq(u32),
    Ne(u32),
}

/// A field of the console's structure a load reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    InstanceId,
    Contribution,
    /// Only a base for further loads.
    Base,
    InstanceIndex,
    Geometry,
    Primitive,
}

/// The pass counter and its stop compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count {
    pub reg: u8,
    pub stop: u32,
}

/// One walk. Offsets are console byte offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    pub entry: u32,
    pub exit: u32,
    /// The candidate body's first instruction, and the compare of its decision.
    pub body: (u32, u32),
    pub commit: Commit,
    pub tmin: Bound,
    pub tmax: Bound,
    pub flags: Flags,
    pub mask: u32,
    /// The structure view: its byte offset in root parameter 1's table, and
    /// the SGPR pair the walk's own load of it is based on, where known.
    pub view_offset: u32,
    pub view_base: Option<u8>,
    pub count: Option<Count>,
    /// VGPRs read after X, by meaning.
    pub outputs: &'static [(u8, Meaning)],
    /// The body's candidate registers and every listed field load. The matcher
    /// finds these itself, so a list that has any is refused.
    pub candidates: &'static [(u8, Meaning)],
    pub loads: &'static [(usize, Field)],
}

impl Input {
    /// The walk the matcher takes, with its view at index `view`.
    fn walk(&self, view: u8) -> Result<Walk, String> {
        let Some(count) = self.count else {
            return Err("no pass count: only the counted walk is proven".into());
        };
        let Bound::Reg(tmin) = self.tmin else {
            return Err("a constant t min".into());
        };
        let Bound::Const(tmax) = self.tmax else {
            return Err("t max from a register".into());
        };
        if self.commit != Commit::Eq(u32::MAX) {
            return Err(format!("a commit compare other than == -1 ({:?})", self.commit));
        }
        if let Some((reg, m)) = self.outputs.iter().find(|o| matches!(o.1, Meaning::Zero | Meaning::T)) {
            return Err(format!("output v{reg} means {m:?}"));
        }
        if !self.candidates.is_empty() || !self.loads.is_empty() {
            return Err("listed candidate registers or field loads".into());
        }
        let flags = match self.flags {
            Flags::Fixed(_) => SiteFlags::Const,
            Flags::Reg(r) => SiteFlags::Reg(r),
        };
        let site = Site {
            // Neither the form nor the fields is read by the cut.
            form: Form::Near,
            fields: 0,
            entry: self.entry,
            exit: self.exit,
            view,
            flags,
            tmin,
            tmax,
            count: count.reg,
            stop: count.stop,
            outputs: self.outputs,
        };
        Ok(Walk { site, body: self.body, flags: self.flags, mask: self.mask, view_base: self.view_base })
    }
}

/// The walks and view dwords [`of_walks`] takes, or why one cannot be.
pub fn walks(inputs: &[Input]) -> Result<(Vec<u8>, Vec<Walk>), String> {
    let mut views = Vec::new();
    let mut out = Vec::new();
    for (n, input) in inputs.iter().enumerate() {
        let at = |why| format!("walk {n}: {why}");
        let dword = u8::try_from(input.view_offset / 4)
            .ok()
            .filter(|_| input.view_offset % 4 == 0)
            .ok_or_else(|| at(format!("a view at byte offset {:#x}", input.view_offset)))?;
        let view = views.iter().position(|&v| v == dword).unwrap_or_else(|| {
            views.push(dword);
            views.len() - 1
        });
        let view = u8::try_from(view).map_err(|_| at("too many views".into()))?;
        out.push(input.walk(view).map_err(at)?);
    }
    Ok((views, out))
}

/// The cut of `inputs`, which must be every walk of the program.
pub fn of_inputs(native: &NativeProgram, inputs: &[Input]) -> Result<Cut, String> {
    let (views, walks) = walks(inputs)?;
    of_walks(native, &views, &walks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shadow() -> Input {
        Input {
            entry: 0x100,
            exit: 0x900,
            body: (0x400, 0x500),
            commit: Commit::Eq(u32::MAX),
            tmin: Bound::Reg(38),
            tmax: Bound::Const(0x4580_0000),
            flags: Flags::Fixed(Site::NEAR_FLAGS),
            mask: Site::NEAR_MASK,
            view_offset: 32,
            view_base: Some(4),
            count: Some(Count { reg: 33, stop: 0x800 }),
            outputs: &[(18, Meaning::BaryJ)],
            candidates: &[],
            loads: &[],
        }
    }

    #[test]
    fn a_shadow_walk_converts_and_shares_its_view() {
        let (views, walks) = walks(&[shadow(), Input { view_offset: 64, ..shadow() }, shadow()]).unwrap();
        assert_eq!(views, [8, 16]);
        assert_eq!(walks.iter().map(|w| w.site.view).collect::<Vec<_>>(), [0, 1, 0]);
        assert_eq!((walks[0].site.tmin, walks[0].site.count, walks[0].mask), (38, 33, Site::NEAR_MASK));
    }

    #[test]
    fn what_the_matcher_cannot_prove_is_refused_by_name() {
        let cases: [(Input, &str); 8] = [
            (Input { count: None, ..shadow() }, "no pass count"),
            (Input { tmin: Bound::Const(0), ..shadow() }, "constant t min"),
            (Input { tmax: Bound::Reg(1), ..shadow() }, "t max from a register"),
            (Input { commit: Commit::Ne(u32::MAX), ..shadow() }, "commit compare"),
            (Input { outputs: &[(1, Meaning::Zero)], ..shadow() }, "means Zero"),
            (Input { outputs: &[(1, Meaning::T)], ..shadow() }, "means T"),
            (Input { loads: &[(0x20, Field::InstanceIndex)], ..shadow() }, "field loads"),
            (Input { view_offset: 6, ..shadow() }, "view at byte offset"),
        ];
        for (input, why) in cases {
            let got = walks(&[input]).unwrap_err();
            assert!(got.starts_with("walk 0: ") && got.contains(why), "{got}");
        }
    }
}
