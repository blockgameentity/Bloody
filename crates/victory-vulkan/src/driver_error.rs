//! Which driver refusals are about the driver's state at the moment rather
//! than about what was asked.
//!
//! A world load's first seconds bring a burst of `vkCreateGraphicsPipelines`
//! answers of `VK_ERROR_UNKNOWN` (18-48 per load in `target/loop/b7`..`b11`,
//! 2026-12-12): parts and pipelines the same cache built in 6-26 ms in the run
//! before, refused 0.4-7 s after they were asked, several returning within the
//! same millisecond. The request is the same one that succeeds later, so a
//! caller may ask again instead of remembering the refusal for the run.
//!
//! Callers here see errors as text (`format!("vkCreateGraphicsPipelines: {e}")`
//! with `e` a [`ash::vk::Result`]), so the test is on that text, against the
//! very `Display` of the code.

/// Whether `text` (a refusal as this crate formats them) carries `VK_ERROR_UNKNOWN`.
pub fn is_unknown(text: &str) -> bool {
    static NEEDLE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let needle = NEEDLE.get_or_init(|| ash::vk::Result::ERROR_UNKNOWN.to_string());
    text.contains(needle.as_str()) || text.contains("ERROR_UNKNOWN")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_formatted_unknown_error_is_recognised_and_others_are_not() {
        let unknown = format!(
            "vkCreateGraphicsPipelines (fragment): vkCreateGraphicsPipelines: {}",
            ash::vk::Result::ERROR_UNKNOWN
        );
        assert!(is_unknown(&unknown), "{unknown}");
        assert!(is_unknown("vkCreateGraphicsPipelines: ERROR_UNKNOWN"));
        for other in [
            ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            ash::vk::Result::ERROR_INITIALIZATION_FAILED,
        ] {
            assert!(
                !is_unknown(&format!("vkCreateGraphicsPipelines: {other}")),
                "{other}"
            );
        }
        assert!(!is_unknown("fragment 0123 is not a module: invalid SPIR-V"));
    }
}
