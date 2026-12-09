#version 450
// Overlay fragment shader (source of FRAG_SPV in overlay_spv.rs; build with
// `glslangValidator -V overlay.frag -o overlay.frag.spv`).
//
// set 0, binding 0: R8 glyph atlas (coverage), binding 1: RGBA8 sprite sheet.
// A quad whose u is >= 2.0 samples the sprite sheet at (u - 2, v); every
// other quad is text / solid colour and uses the atlas coverage.
layout(set = 0, binding = 0) uniform sampler2D atlas;
layout(set = 0, binding = 1) uniform sampler2D sheet;
layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec4 in_color;
layout(location = 0) out vec4 out_color;

void main() {
    float cov = texture(atlas, in_uv).r;
    vec4 s = texture(sheet, in_uv - vec2(2.0, 0.0));
    vec4 text = vec4(in_color.rgb, in_color.a * cov);
    vec4 sprite = vec4(s.rgb * in_color.rgb, s.a * in_color.a);
    out_color = mix(text, sprite, step(2.0, in_uv.x));
}
