//! Driver counters are optional and vendor-specific. Keep register counts and
//! memory units separate. Local/scratch allocation alone does not prove spills.

/// NVIDIA's `Local Memory Size` carries this offset even when nothing spilled
/// (`68719476736` = 2^36 = zero bytes); the bytes are the part above it.
pub const NVIDIA_LOCAL_BIAS: u64 = 1 << 36;

/// Removes the NVIDIA 2^36 bias from a raw `Local Memory Size` when present.
pub fn local_bytes(raw: u64) -> u64 {
    raw.checked_sub(NVIDIA_LOCAL_BIAS).unwrap_or(raw)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Executable {
    pub name: String,
    pub index: Option<u64>,
    pub subgroup: Option<u64>,
    /// Exact `VkShaderStageFlags` string from `shader_stats` (`COMPUTE`,
    /// `VERTEX+FRAGMENT`, `none`, ...), if logged.
    pub stages: Option<String>,
    pub regs: Option<u64>,
    pub vgprs: Option<u64>,
    pub sgprs: Option<u64>,
    pub spilled_vgprs: Option<u64>,
    pub spilled_sgprs: Option<u64>,
    pub stack: Option<u64>,
    pub local: Option<u64>,
    pub scratch: Option<u64>,
    pub shared: Option<u64>,
    pub binary: Option<u64>,
    /// Instructions of the code: `victory shader-stats` (counted, or binary size / 16), never a log line.
    pub insts: Option<u64>,
}

fn peak(slot: &mut Option<u64>, v: u64) {
    *slot = Some(slot.map_or(v, |old| old.max(v)));
}

fn find_meta_key(s: &str, needle: &str, allow_after_comma: bool) -> Option<usize> {
    let mut offset = 0;
    while let Some(pos) = s[offset..].find(needle) {
        let abs = offset + pos;
        if allow_after_comma || !s[..abs].ends_with(',') {
            return Some(abs);
        }
        offset = abs + needle.len();
    }
    None
}

fn meta_boundary(s: &str) -> Option<usize> {
    const EXACT_KEYS: &[&str] = &[
        " exec_index=",
        " subgroup=",
        " stages=",
        " regs=",
        " binary_b=",
        " stack_b=",
        " local_b=",
        " scratch_b=",
        " shared_b=",
        " spilled_vgprs=",
        " spilled_sgprs=",
    ];
    const COMMA_GUARDED_KEYS: &[&str] = &[" vgprs=", " sgprs="];
    EXACT_KEYS
        .iter()
        .filter_map(|k| find_meta_key(s, k, true))
        .chain(
            COMMA_GUARDED_KEYS
                .iter()
                .filter_map(|k| find_meta_key(s, k, false)),
        )
        .min()
}

fn split_exec_fields(rest: &str) -> Option<(&str, &str, &str)> {
    if let Some((name, after_stats)) = rest.split_once(" stats=") {
        match meta_boundary(after_stats) {
            Some(pos) => Some((name, &after_stats[..pos], &after_stats[pos..])),
            None => Some((name, after_stats, "")),
        }
    } else {
        let pos = meta_boundary(rest)?;
        Some((&rest[..pos], "", &rest[pos..]))
    }
}

impl Executable {
    /// Individual stage names when `stages=` was logged (`["VERTEX", "FRAGMENT"]`).
    pub fn stage_names(&self) -> Vec<&str> {
        match self.stages.as_deref() {
            None | Some("") | Some("none") => Vec::new(),
            Some(s) => s.split('+').filter(|part| !part.is_empty()).collect(),
        }
    }

    pub fn parse(line: &str) -> Option<(&str, Self)> {
        let (_, tail) = line.split_once("shader stats pipeline=\"")?;
        let (label, rest) = tail.split_once("\" executable=")?;
        let (name, stats, meta) = split_exec_fields(rest)?;
        let mut e = Self {
            name: name.into(),
            ..Self::default()
        };
        for item in stats.split(',') {
            let Some((key, raw)) = item.trim().split_once('=') else {
                continue;
            };
            let key = key.trim();
            let Ok(v) = raw.trim().parse::<u64>() else {
                continue;
            };
            let is = |names: &[&str]| names.iter().any(|n| key.eq_ignore_ascii_case(n));
            if is(&["Register Count"]) {
                peak(&mut e.regs, v);
            } else if is(&["VGPRs", "VGPR count"]) {
                peak(&mut e.vgprs, v);
            } else if is(&["SGPRs", "SGPR count"]) {
                peak(&mut e.sgprs, v);
            } else if is(&["Spilled VGPRs"]) {
                peak(&mut e.spilled_vgprs, v);
            } else if is(&["Spilled SGPRs"]) {
                peak(&mut e.spilled_sgprs, v);
            } else if is(&["Binary Size", "Code size"]) {
                peak(&mut e.binary, v);
            } else if is(&["Stack Size"]) {
                peak(&mut e.stack, v);
            } else if is(&["Local Memory Size"]) {
                peak(&mut e.local, local_bytes(v));
            } else if is(&["Scratch size"]) {
                peak(&mut e.scratch, v);
            } else if is(&["Shared Memory Size", "LDS size"]) {
                peak(&mut e.shared, v);
            }
        }
        for token in meta.split_whitespace() {
            let Some((key, raw)) = token.split_once('=') else {
                continue;
            };
            if key == "stages" {
                let stages = raw.trim_matches('"');
                if !stages.is_empty() {
                    e.stages = Some(stages.to_owned());
                }
                continue;
            }
            let Ok(v) = raw.parse::<u64>() else { continue };
            match key {
                "exec_index" => e.index = Some(v),
                "subgroup" => e.subgroup = Some(v),
                // `c0f34f25` normalized fields: `local_b` already had 2^36
                // removed, so never subtract `NVIDIA_LOCAL_BIAS` again.
                "regs" => e.regs = Some(v),
                "binary_b" => e.binary = Some(v),
                "stack_b" => e.stack = Some(v),
                "local_b" => e.local = Some(v),
                "scratch_b" => e.scratch = Some(v),
                "shared_b" => e.shared = Some(v),
                "vgprs" => e.vgprs = Some(v),
                "sgprs" => e.sgprs = Some(v),
                "spilled_vgprs" => e.spilled_vgprs = Some(v),
                "spilled_sgprs" => e.spilled_sgprs = Some(v),
                _ => {}
            }
        }
        Some((label, e))
    }

    /// The timing key combines pipeline variants. Report peak counters for
    /// each executable slot, never a sum over compilation events.
    pub fn record(self, entries: &mut Vec<Self>) {
        let Some(old) = entries.iter_mut().find(|e| {
            (e.index, &e.name, e.subgroup) == (self.index, &self.name, self.subgroup)
                && (e.stages.is_none() || self.stages.is_none() || e.stages == self.stages)
        }) else {
            entries.push(self);
            return;
        };
        if old.stages.is_none() {
            old.stages = self.stages;
        }
        old.regs = old.regs.max(self.regs);
        old.vgprs = old.vgprs.max(self.vgprs);
        old.sgprs = old.sgprs.max(self.sgprs);
        old.spilled_vgprs = old.spilled_vgprs.max(self.spilled_vgprs);
        old.spilled_sgprs = old.spilled_sgprs.max(self.spilled_sgprs);
        old.stack = old.stack.max(self.stack);
        old.local = old.local.max(self.local);
        old.scratch = old.scratch.max(self.scratch);
        old.shared = old.shared.max(self.shared);
        old.binary = old.binary.max(self.binary);
        old.insts = old.insts.max(self.insts);
    }

    pub fn summary(&self) -> String {
        let mut fields = Vec::new();
        if let Some(stages) = &self.stages {
            fields.push(format!("stages={stages}"));
        }
        for (key, value) in [
            ("wave", self.subgroup),
            ("regs", self.regs),
            ("VGPR", self.vgprs),
            ("SGPR", self.sgprs),
            ("spilled VGPR", self.spilled_vgprs),
            ("spilled SGPR", self.spilled_sgprs),
            ("local B", self.local),
            ("scratch B", self.scratch),
            ("stack B", self.stack),
            ("shared B", self.shared),
            ("insts", self.insts),
        ] {
            if let Some(n) = value {
                fields.push(format!("{key}={n}"));
            }
        }
        if self.spilled_vgprs.max(self.spilled_sgprs) > Some(0) {
            fields.push("inspect spills".into());
        } else if self.local.max(self.scratch).max(self.stack) > Some(0) {
            fields.push("check spills vs stack".into());
        }
        if fields.is_empty() {
            self.name.clone()
        } else {
            format!("{} {}", self.name, fields.join(" "))
        }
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
        assert_eq!(entries[0].stages, None);
        assert!(entries[0].summary().contains("wave=32 regs=88 local B=64"));
    }

    #[test]
    fn separate_register_classes() {
        let (_, e) = Executable::parse("shader stats pipeline=\"compute:abcdefff\" executable=Compute Shader stats=VGPRs=64, SGPRs=8, Spilled VGPRs=2, Scratch size=128").unwrap();
        assert_eq!((e.vgprs, e.sgprs, e.local), (Some(64), Some(8), None));
        assert!(e.summary().contains("inspect spills"));
    }

    #[test]
    fn realistic_nvidia_c0f34f25_line_and_no_double_bias_subtraction() {
        let line = concat!(
            r#"2026-12-18T02:20:00.000000Z  INFO victory_vulkan::shader_stats: shader stats pipeline="compute:3476ab1802095759(smh_sim_1:CS_X)" "#,
            "executable=CS stats=Register Count=96, Binary Size=43008, Stack Size=0, Local Memory Size=68719476800, Shared Memory Size=16 ",
            "exec_index=0 subgroup=32 stages=COMPUTE regs=96 binary_b=43008 stack_b=0 local_b=64 shared_b=16"
        );
        let (label, e) = Executable::parse(line).unwrap();
        assert_eq!(label, "compute:3476ab1802095759(smh_sim_1:CS_X)");
        assert_eq!(e.name, "CS");
        assert_eq!(e.index, Some(0));
        assert_eq!(e.subgroup, Some(32));
        assert_eq!(e.stages.as_deref(), Some("COMPUTE"));
        assert_eq!(e.stage_names(), vec!["COMPUTE"]);
        assert_eq!(e.regs, Some(96));
        assert_eq!(e.binary, Some(43008));
        assert_eq!(e.stack, Some(0));
        assert_eq!(e.local, Some(64));
        assert_eq!(e.shared, Some(16));
        assert_eq!((e.vgprs, e.sgprs, e.scratch), (None, None, None));

        // Normalized `local_b` >= 2^36 must not have 2^36 subtracted a second time.
        let huge_normalized = concat!(
            r#"shader stats pipeline="compute:deadbeef12345678(CS_Big)" executable=CS "#,
            "stats=Register Count=128, Local Memory Size=137438953472 ",
            "exec_index=0 subgroup=32 stages=COMPUTE regs=128 local_b=68719476736"
        );
        let (_, big) = Executable::parse(huge_normalized).unwrap();
        assert_eq!(big.local, Some(NVIDIA_LOCAL_BIAS));

        let normalized_only = r#"shader stats pipeline="compute:deadbeef12345678(CS_Big)" executable=CS stats= exec_index=0 subgroup=32 stages=COMPUTE regs=64 stack_b=32 local_b=68719476800"#;
        let (_, norm) = Executable::parse(normalized_only).unwrap();
        assert_eq!(norm.local, Some(NVIDIA_LOCAL_BIAS + 64));
        assert_eq!(norm.stack, Some(32));
        assert!(norm.summary().contains("stack B=32"));
        assert!(norm.summary().contains("check spills vs stack"));
    }

    #[test]
    fn realistic_radv_amd_c0f34f25_and_legacy_lines() {
        let line = concat!(
            r#"2026-12-18T02:21:00.123456Z  INFO victory_vulkan::shader_stats: shader stats pipeline="compute:bcf8b3f11c1c4990(alphaResolve:CS_A_Wrapped)" "#,
            "executable=Compute Shader stats=VGPRs=64, SGPR count=16, Spilled VGPRs=2, Spilled SGPRs=1, Scratch Size=256, LDS size=4096, Code size=900 ",
            "exec_index=0 subgroup=64 stages=COMPUTE binary_b=900 scratch_b=256 shared_b=4096 vgprs=64 sgprs=16 spilled_vgprs=2 spilled_sgprs=1"
        );
        let (_, e) = Executable::parse(line).unwrap();
        assert_eq!(
            (e.name.as_str(), e.subgroup, e.stages.as_deref()),
            ("Compute Shader", Some(64), Some("COMPUTE"))
        );
        assert_eq!(
            (e.vgprs, e.sgprs, e.spilled_vgprs, e.spilled_sgprs),
            (Some(64), Some(16), Some(2), Some(1))
        );
        assert_eq!(
            (e.scratch, e.shared, e.binary),
            (Some(256), Some(4096), Some(900))
        );
        assert_eq!((e.regs, e.local, e.stack), (None, None, None));
        assert!(
            e.summary()
                .contains("stages=COMPUTE wave=64 VGPR=64 SGPR=16")
        );
        assert!(e.summary().contains("inspect spills"));

        // Legacy lowercase RADV stats without exec_index/stages must not confuse `, sgprs=` for trailing meta.
        let legacy_radv = r#"shader stats pipeline="compute:0000000000000001" executable=CS stats=vgprs=48, sgprs=12, scratch size=64"#;
        let (_, leg) = Executable::parse(legacy_radv).unwrap();
        assert_eq!(
            (leg.vgprs, leg.sgprs, leg.scratch),
            (Some(48), Some(12), Some(64))
        );
        assert_eq!(leg.stages, None);
    }

    #[test]
    fn combined_graphics_stages_separate_and_merged_executables() {
        let ms_line = concat!(
            r#"2026-12-18T02:22:00.000000Z  INFO victory_vulkan::shader_stats: shader stats pipeline="mesh:0eef6c957b18b114(MS_A)+pixel:7638ef47ca974229(PS_B)" "#,
            "executable=MS stats=Register Count=40, Binary Size=1000, Stack Size=0, Local Memory Size=68719476992, Shared Memory Size=2048 ",
            "exec_index=0 subgroup=32 stages=MESH regs=40 binary_b=1000 stack_b=0 local_b=256 shared_b=2048"
        );
        let fs_line = concat!(
            r#"2026-12-18T02:22:00.000000Z  INFO victory_vulkan::shader_stats: shader stats pipeline="mesh:0eef6c957b18b114(MS_A)+pixel:7638ef47ca974229(PS_B)" "#,
            "executable=FS stats=Register Count=64, Binary Size=2000, Stack Size=16, Local Memory Size=68719476736, Shared Memory Size=0 ",
            "exec_index=1 subgroup=32 stages=FRAGMENT regs=64 binary_b=2000 stack_b=16 local_b=0 shared_b=0"
        );
        let mut entries = Vec::new();
        Executable::parse(ms_line).unwrap().1.record(&mut entries);
        Executable::parse(fs_line).unwrap().1.record(&mut entries);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].stage_names(), vec!["MESH"]);
        assert_eq!(entries[1].stage_names(), vec!["FRAGMENT"]);
        assert_eq!((entries[0].local, entries[1].stack), (Some(256), Some(16)));

        let merged = concat!(
            r#"2026-12-18T02:22:01.000000Z  INFO victory_vulkan::shader_stats: shader stats pipeline="vertex:1111222233334444(VS_A)+pixel:5555666677778888(PS_B)" "#,
            "executable=(Vertex, Fragment) stats=Register Count=52, Binary Size=3500, Stack Size=24, Local Memory Size=68719476736 ",
            "exec_index=0 subgroup=32 stages=VERTEX+FRAGMENT regs=52 binary_b=3500 stack_b=24 local_b=0"
        );
        let (_, m) = Executable::parse(merged).unwrap();
        assert_eq!(m.name, "(Vertex, Fragment)");
        assert_eq!(m.stages.as_deref(), Some("VERTEX+FRAGMENT"));
        assert_eq!(m.stage_names(), vec!["VERTEX", "FRAGMENT"]);
        assert_eq!((m.stack, m.local), (Some(24), Some(0)));
        assert!(m.summary().contains("stages=VERTEX+FRAGMENT"));
        assert!(m.summary().contains("check spills vs stack"));

        let mut same_name = Vec::new();
        for l in [
            r#"shader stats pipeline="vertex:1(V)+pixel:2(P)" executable=Shader stats=Register Count=20 stages=VERTEX regs=20"#,
            r#"shader stats pipeline="vertex:1(V)+pixel:2(P)" executable=Shader stats=Register Count=44 stages=FRAGMENT regs=44"#,
        ] {
            Executable::parse(l).unwrap().1.record(&mut same_name);
        }
        assert_eq!(same_name.len(), 2);
    }

    #[test]
    fn missing_fields_and_stage_edge_cases() {
        let partial = r#"shader stats pipeline="compute:000000000000000c(test)" executable=CS stats=Register Count=128, Local Memory Size=64 exec_index=0 subgroup=32"#;
        let (_, p) = Executable::parse(partial).unwrap();
        assert_eq!(p.stages, None);
        assert!(p.stage_names().is_empty());
        assert_eq!(
            (p.regs, p.local, p.binary, p.stack, p.shared),
            (Some(128), Some(64), None, None, None)
        );

        let no_stage_bits = r#"shader stats pipeline="compute:000000000000000c(test)" executable=CS stats= exec_index=0 subgroup=32 stages=none"#;
        let (_, n) = Executable::parse(no_stage_bits).unwrap();
        assert_eq!(n.stages.as_deref(), Some("none"));
        assert!(n.stage_names().is_empty());

        let meta_only = r#"shader stats pipeline="compute:000000000000000c(test)" executable=CS exec_index=0 subgroup=32 stages=COMPUTE regs=42 binary_b=1024"#;
        let (_, mo) = Executable::parse(meta_only).unwrap();
        assert_eq!((mo.regs, mo.binary), (Some(42), Some(1024)));

        assert!(
            Executable::parse(r#"shader stats pipeline="mesh:1(MS_VS_Transform_X_Wrapped)""#)
                .is_none()
        );
        assert!(Executable::parse(r#"shader stats pipeline="compute:1" executable=CS"#).is_none());
    }
}
