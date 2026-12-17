//! Optional post-translation driver hints. Decide from the entry point's
//! instruction mix, independent of title, shader name and archive revision.
//! The binary store and frame capture both see the resulting module.

use std::borrow::Cow;
use victory_spirv::{
    Op,
    function_control::{DONT_INLINE, INLINE},
};
use victory_vulkan::device::Device;

#[derive(Default)]
struct Cost {
    instructions: usize,
    calls: usize,
    barriers: usize,
    reads_image: bool,
}

impl Cost {
    // Limit code growth from duplicated helper bodies. Small leaf kernels
    // benefit from eliminating calls. In image kernels with group sync,
    // exposing independent loads lets the driver schedule them together.
    // Barrier-heavy kernels showed no consistent gain in the live comparison.
    fn worth_inlining(&self) -> bool {
        self.calls > 0
            && ((self.instructions <= 512 && self.calls <= 8)
                || (self.reads_image && (1..=16).contains(&self.barriers) && self.calls <= 128))
    }
}

pub(super) fn tune<'a>(device: &Device, module: Cow<'a, [u8]>) -> Cow<'a, [u8]> {
    // An override or explicit translator policy takes precedence. Keep
    // opt-in until the wider set has picture and cold build coverage.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| {
        std::env::var_os("VICTORY_COMPUTE_TUNING").is_some_and(|v| v == "1")
            && std::env::var_os("VICTORY_GUARD_INLINE").is_none()
            && std::env::var_os("VICTORY_GUARD_SPLIT_SEARCH").is_none()
    }) || device.vendor_id() != 0x10de
        || !matches!(module, Cow::Borrowed(_))
        || module.len() > 512 * 1024
    {
        return module;
    }
    inline(&module).map_or(module, Cow::Owned)
}

fn inline(module: &[u8]) -> Option<Vec<u8>> {
    if !module.len().is_multiple_of(4) {
        return None;
    }
    let mut entry = None;
    let mut inside = false;
    let mut cost = Cost::default();
    let mut hints = Vec::new();
    let mut offset = 20;
    for inst in victory_spirv::parse(module)? {
        let op = inst.opcode();
        if op == Op::EntryPoint as u32 {
            if entry.is_some()
                || inst.operands().first()
                    != Some(&(victory_spirv::ExecutionModel::GlCompute as u32))
            {
                return None;
            }
            entry = Some(*inst.operands().get(1)?);
        } else if op == Op::Function as u32 {
            inside = *inst.operands().get(1)? == entry?;
            if !inside && inst.operands().get(2) == Some(&DONT_INLINE) {
                hints.push(offset + 12);
            }
        } else if op == Op::FunctionEnd as u32 {
            inside = false;
        } else if inside {
            cost.instructions += 1;
            cost.calls += usize::from(op == Op::FunctionCall as u32);
            cost.barriers += usize::from(op == Op::ControlBarrier as u32);
            cost.reads_image |=
                (Op::ImageSampleImplicitLod as u32..=Op::ImageRead as u32).contains(&op);
        }
        offset += inst.word_count() as usize * 4;
    }
    if hints.is_empty() || !cost.worth_inlining() {
        return None;
    }
    let mut out = module.to_vec();
    for at in hints {
        out[at..at + 4].copy_from_slice(&INLINE.to_le_bytes());
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn costs_bound_helper_expansion() {
        let mut c = Cost {
            calls: 8,
            instructions: 512,
            ..Default::default()
        };
        assert!(c.worth_inlining());
        c.instructions += 1;
        assert!(!c.worth_inlining());
        c.reads_image = true;
        c.barriers = 4;
        assert!(c.worth_inlining());
        c.barriers = 27;
        assert!(!c.worth_inlining());
        c.barriers = 2;
        c.calls = 129;
        assert!(!c.worth_inlining());
    }

    #[test]
    fn only_helper_control_words_change() {
        let words = [
            victory_spirv::MAGIC,
            victory_spirv::VERSION,
            0,
            10,
            0,
            4 << 16 | Op::EntryPoint as u32,
            5,
            2,
            0,
            5 << 16 | Op::Function as u32,
            1,
            2,
            DONT_INLINE,
            3,
            4 << 16 | Op::FunctionCall as u32,
            1,
            5,
            4,
            1 << 16 | Op::FunctionEnd as u32,
            5 << 16 | Op::Function as u32,
            1,
            4,
            DONT_INLINE,
            3,
            1 << 16 | Op::FunctionEnd as u32,
        ];
        let mut bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let tuned = inline(&bytes).unwrap();
        bytes[88..92].copy_from_slice(&INLINE.to_le_bytes());
        assert_eq!(tuned, bytes);
        assert!(inline(&tuned).is_none());
        assert!(inline(&tuned[..tuned.len() - 8]).is_none());
    }
}
