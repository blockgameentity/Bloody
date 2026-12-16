use victory_shader::ShaderError;
use victory_spirv_emit::Error;

/// A refusal's reason without its offset and without the sentence after it,
/// the rule the gate's own tally uses (`victory_shaders::gaps::head`): 22,000
/// refusals for one missing instruction are one line, not 22,000.
pub fn head(reason: &str) -> &str {
    let reason = reason.split(" at ").next().unwrap_or(reason);
    reason.split(':').next().unwrap_or(reason).trim()
}

/// Whether the survey also runs `spirv-val` over each module it translated
/// (`VICTORY_RT_VALIDATE=1`). Off unless asked for: one process per container.
pub(super) fn check_modules() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_VALIDATE").is_some_and(|v| v == "1"))
}

/// `spirv-val`'s first finding, or `None` when it accepts the module (or is
/// not installed, which is not the same thing and says so).
pub(super) fn validate_spirv(spirv: &[u8]) -> Option<String> {
    match victory_spirv_emit::validate::validate(spirv) {
        victory_spirv_emit::validate::Validity::Valid => None,
        victory_spirv_emit::validate::Validity::Invalid(why) => {
            Some(why.lines().next().unwrap_or("invalid").to_owned())
        }
        victory_spirv_emit::validate::Validity::Unavailable => {
            Some("spirv-val is not installed, so nothing was checked".to_owned())
        }
    }
}

/// Why one container was refused, and where in its code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub reason: String,
    /// The machine-code offset, when the refusal names one.
    pub offset: Option<usize>,
}

/// The emitter's failure as a reason a reader can act on.
pub fn refusal_of(error: &Error) -> Refusal {
    match error {
        Error::Unsupported { offset, what } => Refusal {
            reason: (*what).to_owned(),
            offset: Some(*offset),
        },
        Error::Invalid(why) => Refusal {
            reason: format!("spirv-val: {why}"),
            offset: None,
        },
        Error::Panicked(_) => Refusal {
            reason: error.to_string(),
            offset: None,
        },
        Error::Shader(ShaderError::Unsupported { offset, what }) => Refusal {
            reason: (*what).to_owned(),
            offset: Some(*offset),
        },
        // A malformed container, an XBCH stream that does not inflate, a branch
        // outside the code: one line each, not one line per offset.
        Error::Shader(other) => Refusal {
            reason: head(&other.to_string()).to_owned(),
            offset: None,
        },
    }
}
