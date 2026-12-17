//! Driver counters are optional and vendor-specific. Keep register counts and
//! memory units separate. Local/scratch allocation alone does not prove spills.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Executable {
    pub name: String,
    pub index: Option<u64>,
    pub subgroup: Option<u64>,
    pub regs: Option<u64>,
    pub vgprs: Option<u64>,
    pub sgprs: Option<u64>,
    pub spilled_vgprs: Option<u64>,
    pub spilled_sgprs: Option<u64>,
    pub local: Option<u64>,
    pub scratch: Option<u64>,
    pub binary: Option<u64>,
}

impl Executable {
    pub fn parse(line: &str) -> Option<(&str, Self)> {
        let (_, tail) = line.split_once("shader stats pipeline=\"")?;
        let (label, rest) = tail.split_once("\" executable=")?;
        let (name, stats) = rest.split_once(" stats=")?;
        let (stats, meta) = stats.split_once(" exec_index=").unwrap_or((stats, ""));
        let mut e = Self {
            name: name.into(),
            ..Self::default()
        };
        if let Some((index, subgroup)) = meta.split_once(" subgroup=") {
            e.index = index.parse().ok();
            e.subgroup = subgroup
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok());
        }
        for item in stats.split(',') {
            let Some((key, raw)) = item.trim().split_once('=') else {
                continue;
            };
            let Ok(v) = raw.parse::<u64>() else { continue };
            match key {
                "Register Count" => e.regs = Some(v),
                "Binary Size" => e.binary = Some(v),
                "Local Memory Size" => {
                    // NVIDIA logs a 2^36 bias on some driver versions.
                    e.local = Some(v.checked_sub(1 << 36).unwrap_or(v));
                }
                "VGPRs" | "VGPR count" => e.vgprs = Some(v),
                "SGPRs" | "SGPR count" => e.sgprs = Some(v),
                "Spilled VGPRs" => e.spilled_vgprs = Some(v),
                "Spilled SGPRs" => e.spilled_sgprs = Some(v),
                "Scratch size" | "Scratch Size" => e.scratch = Some(v),
                _ => {}
            }
        }
        Some((label, e))
    }

    /// The timing key combines pipeline variants. Report peak counters for
    /// each executable slot, never a sum over compilation events.
    pub fn record(self, entries: &mut Vec<Self>) {
        let Some(old) = entries
            .iter_mut()
            .find(|e| (e.index, &e.name, e.subgroup) == (self.index, &self.name, self.subgroup))
        else {
            entries.push(self);
            return;
        };
        old.regs = old.regs.max(self.regs);
        old.vgprs = old.vgprs.max(self.vgprs);
        old.sgprs = old.sgprs.max(self.sgprs);
        old.spilled_vgprs = old.spilled_vgprs.max(self.spilled_vgprs);
        old.spilled_sgprs = old.spilled_sgprs.max(self.spilled_sgprs);
        old.local = old.local.max(self.local);
        old.scratch = old.scratch.max(self.scratch);
        old.binary = old.binary.max(self.binary);
    }

    pub fn summary(&self) -> String {
        let mut fields = Vec::new();
        for (key, value) in [
            ("wave", self.subgroup),
            ("regs", self.regs),
            ("VGPR", self.vgprs),
            ("SGPR", self.sgprs),
            ("spilled VGPR", self.spilled_vgprs),
            ("spilled SGPR", self.spilled_sgprs),
            ("local B", self.local),
            ("scratch B", self.scratch),
        ] {
            if let Some(n) = value {
                fields.push(format!("{key}={n}"));
            }
        }
        if self.spilled_vgprs.max(self.spilled_sgprs) > Some(0) {
            fields.push("inspect spills".into());
        } else if self.local.max(self.scratch) > Some(0) {
            fields.push("check spills vs stack".into());
        }
        format!("{} {}", self.name, fields.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn peaks_do_not_count_recompiles() {
        let mut entries = Vec::new();
        for local in [68719476800u64, 68719476736, 32] {
            let line = format!(
                "shader stats pipeline=\"compute:abcdefff\" executable=CS stats=Register Count=88, Local Memory Size={local} exec_index=0 subgroup=32"
            );
            Executable::parse(&line).unwrap().1.record(&mut entries);
        }
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].local, Some(64));
        assert_eq!(entries[0].binary, None);
        assert!(entries[0].summary().contains("wave=32 regs=88 local B=64"));
    }

    #[test]
    fn separate_register_classes() {
        let (_, e) = Executable::parse("shader stats pipeline=\"compute:abcdefff\" executable=Compute Shader stats=VGPRs=64, SGPRs=8, Spilled VGPRs=2, Scratch size=128").unwrap();
        assert_eq!((e.vgprs, e.sgprs, e.local), (Some(64), Some(8), None));
        assert!(e.summary().contains("inspect spills"));
    }
}
