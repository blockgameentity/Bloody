//! Which of the console's robustness rules the driver carries, and which the
//! emitter has to.
//!
//! The console's rule is one sentence: an unbound descriptor reads zero, and
//! a read past the end of a resource is zero while a write past it is
//! dropped. A shader compiled for the console can rely on it. Vulkan says
//! nothing until something does:
//!
//! - `VK_EXT_robustness2`'s `nullDescriptor` is the first half — a
//!   descriptor that was never written reads zero.
//! - Its `robustBufferAccess2` is the second — a `bufferDeviceAddress` read
//!   or write outside a buffer returns zero or is dropped, with no fault.
//!
//! When a device has both, the emitter need not spell either rule out and
//! the console's behaviour is the driver's job. When it has neither — or one,
//! which is worse because it reads like the whole thing — the emitter's own
//! clamps have to stay, and this module is how the shader path knows which
//! world it is in.
//!
//! What no Vulkan feature bounds, and what therefore always stays:
//!
//! - **iteration count.** A shader loop over data the host has not mirrored
//!   is a hang, not a fault; `LOOP_LIMIT` is unrelated to robustness.
//! - **draw counts.** An indirect draw's count is clamped by the caller, not
//!   by the memory model: `vkCmdDrawIndirectCount`'s count buffer is the
//!   bound, and a console count larger than the argument buffer is still the
//!   caller's bug.
//! - **lane and structural rules.** A wave's mask semantics are not an
//!   access rule and no extension subsumes them.

use ash::vk;

use crate::device::Device;

/// What the shader path has to keep doing by hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clamps {
    /// A null or unwritten descriptor may be read and answers zero. When
    /// false, the emitter guards every descriptor fetch itself.
    pub null_descriptor: bool,
    /// An access outside a buffer answers zero, or is dropped. When false,
    /// the emitter clamps a raw access chain's offset (`RAW_OFFSET_MAX`).
    pub buffer_access: bool,
    /// The loop limit, which is **always** true: a hang is a hang whatever
    /// the memory model says.
    pub loop_limit: bool,
    /// Indirect argument clamping, which is **always** true: an access rule
    /// bounds a read, not a draw count.
    pub indirect_arguments: bool,
}

impl Clamps {
    /// What a device gives us: the two extension rules if it has them, and
    /// the two that never go away.
    pub fn of(device: &Device) -> Clamps {
        let robustness = device.extensions.robustness2;
        Clamps {
            null_descriptor: robustness,
            buffer_access: robustness,
            loop_limit: true,
            indirect_arguments: true,
        }
    }

    /// Every clamp kept: what a device with no `VK_EXT_robustness2` gets.
    pub fn emulated() -> Clamps {
        Clamps {
            null_descriptor: false,
            buffer_access: false,
            loop_limit: true,
            indirect_arguments: true,
        }
    }

    /// The clamps the emitter must emit, named: a run reports this so the
    /// shader path's behaviour can be checked against the device that ran it.
    pub fn kept(&self) -> Vec<&'static str> {
        let mut kept = Vec::new();
        if !self.null_descriptor {
            kept.push("null descriptor");
        }
        if !self.buffer_access {
            kept.push("raw offset ≤ RAW_OFFSET_MAX");
        }
        if self.loop_limit {
            kept.push("loop limit");
        }
        if self.indirect_arguments {
            kept.push("indirect argument clamp");
        }
        kept
    }

    /// Whether the emitter is doing both halves of the console's memory
    /// rule, which is the only configuration a device can claim is
    /// equivalent to the console.
    pub fn complete(&self) -> bool {
        self.null_descriptor && self.buffer_access
    }
}

/// The `VK_EXT_robustness2` features a device would have to expose, spelled
/// out for the adapter report: what a bug report needs is which rule the
/// device *lacks*, not that "robustness" is false.
pub fn wanted_features() -> vk::PhysicalDeviceRobustness2FeaturesEXT<'static> {
    vk::PhysicalDeviceRobustness2FeaturesEXT::default()
        .null_descriptor(true)
        .robust_buffer_access2(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device with both rules is claimed as the console's, and only the
    /// two clamps no feature subsumes are kept.
    #[test]
    fn a_device_with_both_rules_keeps_only_what_no_feature_covers() {
        let clamps = Clamps {
            null_descriptor: true,
            buffer_access: true,
            loop_limit: true,
            indirect_arguments: true,
        };
        assert!(clamps.complete());
        assert_eq!(clamps.kept(), vec!["loop limit", "indirect argument clamp"]);
    }

    /// Without the extension every access rule is the emitter's, and the
    /// list says which — that list is what a run prints.
    #[test]
    fn a_device_without_the_extension_keeps_the_emitters_clamps() {
        let clamps = Clamps::emulated();
        assert!(!clamps.complete());
        assert_eq!(
            clamps.kept(),
            vec![
                "null descriptor",
                "raw offset ≤ RAW_OFFSET_MAX",
                "loop limit",
                "indirect argument clamp",
            ]
        );
    }

    /// The two that never go away stay in every configuration, including the
    /// full one: a hang and a runaway draw count are not access rules.
    #[test]
    fn the_loop_limit_and_the_argument_clamp_are_always_kept() {
        for null in [false, true] {
            for access in [false, true] {
                let clamps = Clamps {
                    null_descriptor: null,
                    buffer_access: access,
                    loop_limit: true,
                    indirect_arguments: true,
                };
                let kept = clamps.kept();
                assert!(kept.contains(&"loop limit"), "{clamps:?}");
                assert!(kept.contains(&"indirect argument clamp"), "{clamps:?}");
                assert_eq!(clamps.complete(), null && access);
            }
        }
    }

    /// The features asked for are exactly the two rules, both on: asking for
    /// one and then claiming both is the bug this type exists to prevent.
    #[test]
    fn the_features_asked_for_are_both_rules() {
        let features = wanted_features();
        assert_eq!(features.null_descriptor, vk::TRUE);
        assert_eq!(features.robust_buffer_access2, vk::TRUE);
    }
}
