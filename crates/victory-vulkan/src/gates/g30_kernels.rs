//! The kernels of G30 ([`super::g30_load_spelling`]): one body, six ways to write its loads.

/// Rows of 16 bytes in the data: 16 KiB, which the first-level cache holds and a uniform buffer may show whole.
pub const ROWS: u32 = 1024;
/// One warp a group.
pub const LANES: u32 = 32;
/// Loads in one trip of a kernel's loop.
pub const CHAIN: u32 = 8;
pub const FREE: u32 = 32;
/// Rows between two neighbouring loads of a `free` trip.
const APART: u32 = 15;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pattern {
    /// Each load's result is the next one's row.
    Chain,
    /// 32 loads a trip that depend on the trip counter only; their sum is kept.
    Free,
}

impl Pattern {
    pub fn name(self) -> &'static str {
        match self {
            Pattern::Chain => "chain",
            Pattern::Free => "free",
        }
    }

    pub fn loads_a_trip(self) -> u32 {
        match self {
            Pattern::Chain => CHAIN,
            Pattern::Free => FREE,
        }
    }
}

pub struct Spelling {
    pub name: &'static str,
    decl: &'static str,
    /// The lvalue of row `i`.
    row: &'static str,
    /// What a `free` trip computes once, and from it the lvalue of the row `(k)` rows on.
    base: &'static str,
    near: &'static str,
}

macro_rules! row_type {
    ($qualifier:literal) => {
        concat!("layout(buffer_reference, std430, buffer_reference_align = 16) ", $qualifier, " buffer Row { uvec4 v; };\n")
    };
}

const PHYSICAL_ROW: &str = "Row(p.data + uint64_t((i) << 4)).v";
const PHYSICAL_BASE: &str = "uint64_t at = p.data + uint64_t(b << 4);";
const PHYSICAL_NEAR: &str = "Row(at + uint64_t((k) * 16u)).v";

/// The first is the emitter's (`OpConvertUToPtr` of a computed address, no decoration); the others are compared with it.
pub const SPELLINGS: [Spelling; 6] = [
    Spelling { name: "psb", decl: row_type!(""), row: PHYSICAL_ROW, base: PHYSICAL_BASE, near: PHYSICAL_NEAR },
    Spelling { name: "psb-ro", decl: row_type!("readonly"), row: PHYSICAL_ROW, base: PHYSICAL_BASE, near: PHYSICAL_NEAR },
    // `RestrictPointer` decorates a variable that holds the pointer, so there has to be one.
    Spelling {
        name: "psb-ro-restrict",
        decl: row_type!("readonly"),
        row: "q.v",
        base: PHYSICAL_BASE,
        near: "q.v",
    },
    Spelling {
        name: "ssbo",
        decl: "layout(std430, set = 0, binding = 0) buffer B { uvec4 v[]; } d;\n",
        row: "d.v[i]",
        base: "",
        near: "d.v[b + (k)]",
    },
    Spelling {
        name: "ssbo-ro",
        decl: "layout(std430, set = 0, binding = 0) readonly buffer B { uvec4 v[]; } d;\n",
        row: "d.v[i]",
        base: "",
        near: "d.v[b + (k)]",
    },
    Spelling {
        name: "ubo",
        decl: "layout(std140, set = 0, binding = 1) uniform B { uvec4 v[1024]; } d;\n",
        row: "d.v[i]",
        base: "",
        near: "d.v[b + (k)]",
    },
];

/// The GLSL of one kernel. The result goes to an image, so the module writes no buffer, as `390928c0ae771245` does not.
pub fn source(spelling: &Spelling, pattern: Pattern, bits: u32) -> String {
    let Spelling { name, decl, row, base, near } = *spelling;
    let restrict = name == "psb-ro-restrict";
    // Every component is used, or the compiler narrows the load.
    let pick = |v: &str| if bits == 32 { format!("{v}.x") } else { format!("fold({v})") };
    let load = |address: &str, lvalue: &str| {
        if restrict { format!("{{ restrict Row q = Row({address}); s_ = {}; }}", pick(lvalue)) } else { format!("s_ = {};", pick(lvalue)) }
    };
    let body = match pattern {
        Pattern::Chain => {
            let one = load("p.data + uint64_t(i << 4)", row);
            format!("{}\n s = s * 3u + i;", format!("{one} i = s_;\n").repeat(CHAIN as usize))
        }
        Pattern::Free => {
            let loads: String = (0..FREE)
                .map(|k| {
                    let k = k * APART;
                    let one = load(&format!("at + uint64_t({k}u * 16u)"), &near.replace("(k)", &format!("{k}u")));
                    format!("{one} s += s_;\n")
                })
                .collect();
            format!("uint b = (i + n * 97u) & 511u; {base}\n{loads} s *= 3u;")
        }
    };
    format!(
        "#version 460\n#extension GL_EXT_buffer_reference : require\n#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n\
         layout(local_size_x = {LANES}) in;\n\
         layout(push_constant) uniform P {{ uint64_t data; uint trips; }} p;\n\
         layout(set = 0, binding = 2, r32ui) uniform writeonly uimage2D result;\n\
         {decl}uint fold(uvec4 v) {{ return v.x ^ v.y ^ v.z ^ v.w; }}\n\
         void main() {{ uint i = gl_LocalInvocationIndex + {LANES}u * (gl_WorkGroupID.x & 7u); uint s = 0u; uint s_ = 0u;\n\
         for (uint n = 0u; n < p.trips; n++) {{\n{body}\n}}\n\
         imageStore(result, ivec2(gl_LocalInvocationIndex, gl_WorkGroupID.x), uvec4(s ^ i)); }}\n"
    )
}

/// The row after `row`: a walk through all 32 blocks of 32 rows that keeps the place in the block, so that a warp reads
/// 512 bytes in a row at every step.
pub fn next(row: u32) -> u32 {
    let block = row / LANES;
    (block * 5 + 7) % (ROWS / LANES) * LANES + row % LANES
}

/// Row `row` of the data: `x` is the next row and so is the exclusive or of all four, so both widths have one answer.
pub fn row(row: u32) -> [u32; 4] {
    let (y, z) = (row.wrapping_mul(0x9E37_79B9), row.wrapping_mul(0x85EB_CA6B) ^ 0x5bd1_e995);
    [next(row), y, z, y ^ z]
}

/// What a lane that starts at row `start` stores after `trips`.
pub fn expected(pattern: Pattern, trips: u32, start: u32) -> u32 {
    let (mut i, mut s) = (start, 0u32);
    for n in 0..trips {
        match pattern {
            Pattern::Chain => {
                for _ in 0..CHAIN {
                    i = next(i);
                }
                s = s.wrapping_mul(3).wrapping_add(i);
            }
            Pattern::Free => {
                let b = i.wrapping_add(n.wrapping_mul(97)) & 511;
                s = (0..FREE).fold(s, |s, k| s.wrapping_add(next(b + k * APART))).wrapping_mul(3);
            }
        }
    }
    s ^ i
}

#[cfg(test)]
mod tests {
    use super::super::glsl;
    use super::*;

    #[test]
    fn g30_cpu_walk_visits_every_block_and_both_widths_agree() {
        let mut at = 5;
        let mut seen = std::collections::HashSet::new();
        while seen.insert(at) {
            at = next(at);
        }
        assert_eq!(seen.len() as u32, ROWS / LANES);
        for r in 0..ROWS {
            let v = row(r);
            assert_eq!(v[0], v[0] ^ v[1] ^ v[2] ^ v[3]);
            assert!(v[0] < ROWS);
        }
        // The furthest row of a free trip is inside the data.
        const { assert!(511 + (FREE - 1) * APART < ROWS) };
    }

    /// Each spelling says in SPIR-V what its name says, and loads as many bits as asked.
    #[test]
    fn g30_cpu_spellings_reach_the_module() {
        for spelling in &SPELLINGS {
            for pattern in [Pattern::Chain, Pattern::Free] {
                for bits in [32, 128] {
                    let Some(words) = glsl(&source(spelling, pattern, bits), "comp") else { return };
                    let insts = instructions(&words);
                    let what = format!("{} {} {bits}", spelling.name, pattern.name());
                    let has = |op: u32, at: usize, value: u32| insts.iter().any(|i| i[0] & 0xffff == op && i.get(at) == Some(&value));
                    // OpMemberDecorate .. NonWritable, OpDecorate .. RestrictPointer, OpConvertUToPtr.
                    assert_eq!(has(72, 3, 24), spelling.name.contains("-ro"), "{what}: NonWritable");
                    assert_eq!(has(71, 2, 5355), spelling.name.contains("restrict"), "{what}: RestrictPointer");
                    assert_eq!(insts.iter().any(|i| i[0] & 0xffff == 120), spelling.name.starts_with("psb"), "{what}: physical");
                    // The type a pointer to the data's component or row points at (OpTypePointer Uniform/StorageBuffer/Physical).
                    let class = if spelling.name.starts_with("psb") { 5349 } else if spelling.name == "ubo" { 2 } else { 12 };
                    let int = insts.iter().find(|i| i[0] & 0xffff == 21 && i[2] == 32 && i[3] == 0).expect("uint")[1];
                    let scalar = insts.iter().any(|i| i[0] & 0xffff == 32 && i[2] == class && i[3] == int);
                    assert_eq!(scalar, bits == 32, "{what}: loads one component");
                }
            }
        }
    }

    fn instructions(words: &[u32]) -> Vec<&[u32]> {
        let (mut out, mut at) = (Vec::new(), 5);
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            assert!(len > 0);
            out.push(&words[at..at + len]);
            at += len;
        }
        out
    }
}
