//! Which vertex attributes of a pipeline the title fetches as integers.

/// The locations of `inputs` (`(location, components)`, in the order the
/// vertex shader declares them) whose element in the title's input layout
/// `elements` is an integer format, or `None` when there is none or the layout
/// does not describe the same attributes (the pipeline then guesses a layout of
/// its own, in floats).
pub(super) fn locations(elements: &[(u32, u32, u32)], inputs: &[(u32, u8)]) -> Option<Vec<u32>> {
    if elements.len() != inputs.len() {
        return None;
    }
    let at: Vec<u32> = elements
        .iter()
        .zip(inputs)
        .filter(|((format, _, _), _)| {
            victory_vulkan::format::from_console(*format).is_some_and(victory_vulkan::format::is_integer)
        })
        .map(|(_, &(location, _))| location)
        .collect();
    (!at.is_empty()).then_some(at)
}

/// A vertex shader's module under the layout `elements`, when it differs from
/// the translation `spirv`: the attributes the title fetches as integers (the
/// batch index of its glyph quads) retyped as `uint`, since the translation,
/// cached by shader, types every attribute as floats
/// (`victory_spirv_emit::integer_inputs`). `VICTORY_INTEGER_INPUTS=0` turns it
/// off. Returns the locations retyped with the module.
pub(super) fn retyped(
    elements: &[(u32, u32, u32)],
    inputs: &[(u32, u8)],
    spirv: &[u8],
) -> Option<(Vec<u32>, Vec<u8>)> {
    if std::env::var_os("VICTORY_INTEGER_INPUTS").is_some_and(|v| v == "0") {
        return None;
    }
    let at = locations(elements, inputs)?;
    let module = victory_spirv_emit::integer_inputs::retype_as_uint(spirv, &at)?;
    Some((at, module))
}
