//! G36: does a mesh workgroup of 128 invocations run as one warp that loops, and what would 4 x 32 save?
//!
//! Every translated mesh program is `LocalSize 128` with room for 128 vertices, as the console's groups are. The
//! driver's machine code of three of them runs the vertex body in a loop of up to four trips over one warp of 32
//! lanes. Here one body (a uniform walk, then a walk and arithmetic a vertex) is drawn as the console groups it and
//! as four times as many groups of 32. The primitives are the same; a split group shades its own copies of shared
//! vertices, so it is priced at 32 (one trip) and at 64 (two trips) vertices a group.
//!
//! Read `lone` (a draw's latency, what a pass's first draw and a chain pay) and `each of N` (throughput) together:
//! a split that wins the first and loses the second moves the cost.
//!
//! `scripts/gpu env VICTORY_GATES=G36 cargo nextest run -p victory-vulkan g36_ --no-capture` (a few seconds)

use ash::vk;

use super::g13_dispatch_cost::timed;
use super::g30_load_spelling::keep_binaries;
use super::g33_fixture::{CHASE, Rig, STAGES, pipeline};
use super::{Gate, glsl, say};

const N: u32 = 64;
const ROUNDS: usize = 5;
/// Console groups a draw: the shadow draws of `af41f5f8` and the foliage of `8c964b1c` (5 and 25 in w337).
const GROUPS: [u32; 2] = [6, 24];

#[derive(Clone, Copy, Debug, PartialEq)]
struct Case {
    name: &'static str,
    /// Invocations a group, vertices and primitives a group, groups for one of the console's.
    size: u32,
    vertices: u32,
    primitives: u32,
    split: u32,
    how: How,
}

/// How the vertices a group really has reach the shader, and which lanes run the vertex body.
#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    /// A constant; only lanes with a vertex run the body.
    Constant,
    /// A constant; every lane runs the body (on the last vertex past the end), only real vertices are stored.
    ConstantFilled,
    /// Known only when the group runs, sent through workgroup memory as our programs do; body as `Constant`.
    Run,
    /// The same; body as `ConstantFilled`.
    RunFilled,
}

const fn case(name: &'static str, size: u32, vertices: u32, primitives: u32, split: u32, how: How) -> Case {
    Case { name, size, vertices, primitives, split, how }
}

const CASES: [Case; 13] = [
    case("128 wide,  32 vertices", 128, 32, 128, 1, How::Constant),
    case("128 wide,  64 vertices", 128, 64, 128, 1, How::Constant),
    case("128 wide,  96 vertices", 128, 96, 128, 1, How::Constant),
    case("128 wide, 128 vertices", 128, 128, 128, 1, How::Constant),
    case("4 x 32,  32 vertices each", 32, 32, 32, 4, How::Constant),
    case("4 x 32,  64 vertices each", 32, 64, 32, 4, How::Constant),
    case("constant  96, filled", 128, 96, 128, 1, How::ConstantFilled),
    case("run-time  64", 128, 64, 128, 1, How::Run),
    case("run-time  96", 128, 96, 128, 1, How::Run),
    case("run-time 128", 128, 128, 128, 1, How::Run),
    case("run-time  64, filled", 128, 64, 128, 1, How::RunFilled),
    case("run-time  96, filled", 128, 96, 128, 1, How::RunFilled),
    case("run-time 128, filled", 128, 128, 128, 1, How::RunFilled),
];

impl Case {
    /// Trips the source itself makes: a group of 32 with more vertices has to loop.
    const fn trips(self) -> u32 {
        self.vertices.div_ceil(self.size)
    }

    fn source(self) -> String {
        let Self { size, vertices, primitives, .. } = self;
        let trips = self.trips();
        let run = matches!(self.how, How::Run | How::RunFilled);
        let filled = matches!(self.how, How::ConstantFilled | How::RunFilled);
        // The rig pushes CHASE as `count`: a number the compiler cannot know.
        let (room, counts) = if run {
            let more = vertices - CHASE;
            (128, format!("if (me == 0) sent = p.count + {more}u;\nbarrier();\nuint n = sent;\n"))
        } else {
            (vertices, format!("const uint n = {vertices}u;\n"))
        };
        let (all, one) = if filled { ("true", "v < n") } else { ("v < n", "true") };
        format!(
            "#version 460\n#extension GL_EXT_mesh_shader : require\n#extension GL_EXT_buffer_reference : require\n\
            layout(buffer_reference, std430) readonly buffer B {{ uint next[]; }};\n\
            layout(push_constant) uniform P {{ B b; uint start; uint count; }} p;\n\
            shared uint sent;\n\
            layout(local_size_x = {size}) in;\n\
            layout(triangles, max_vertices = {room}, max_primitives = {primitives}) out;\n\
            uint walk(uint x, uint n) {{ for (uint i = 0; i < n; ++i) x = p.b.next[x & 0x7fffffu]; return x; }}\n\
            void main() {{\n\
            uint group = gl_WorkGroupID.x, me = gl_LocalInvocationIndex;\n\
            uint shared_word = walk(p.start + group * 4099u, p.count / 4u);\n\
            {counts}\
            SetMeshOutputsEXT(n, {primitives});\n\
            for (uint t = 0; t < {trips}; ++t) {{\n\
            uint v = me + t * {size}u;\n\
            if ({all}) {{\n\
            uint x = walk(shared_word + min(v, n - 1u) * 64u, p.count);\n\
            float f = float(x & 255u);\n\
            for (uint i = 0; i < 1000u; ++i) f = f * 0.999 + float(i ^ v);\n\
            if ({one}) gl_MeshVerticesEXT[v].gl_Position = vec4(-1.0 + 0.001 * float(v % 3u), -1.0 + 0.001 * float(v % 2u),\n\
            f == 0.123 ? 0.9 : 0.5, 1); }} }}\n\
            if (me < {primitives}u) gl_PrimitiveTriangleIndicesEXT[me] = (uvec3(0, 1, 2) + me) % n; }}\n"
        )
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn g36_mesh_width() {
    let Some(g) = Gate::open("G36", &[vk::EXT_MESH_SHADER_NAME]) else { return };
    let Some(words) = CASES.iter().map(|c| glsl(&c.source(), "mesh")).collect::<Option<Vec<_>>>() else {
        return say("G36", "SKIP", "no glslangValidator");
    };
    let Some(rig) = Rig::new(&g, N) else { return say("G36", "SKIP", "no glslangValidator") };
    let mut mesh = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
    let mut all = vk::PhysicalDeviceProperties2 { p_next: (&raw mut mesh).cast(), ..Default::default() };
    // SAFETY: a properties query on the gate's adapter; the chained struct is a local alive for the call.
    unsafe { g.instance.get_physical_device_properties2(g.physical, &mut all) };
    let period = f64::from(all.properties.limits.timestamp_period);
    let (wide, preferred) = (mesh.max_mesh_work_group_invocations, mesh.max_preferred_mesh_work_group_invocations);
    say("G36", "INFO", &format!("mesh groups: at most {wide} invocations, {preferred} preferred"));
    let pipelines: Vec<_> = words.iter().map(|w| pipeline(&g, rig.layout, w, vk::ShaderStageFlags::MESH_EXT, None)).collect();
    let us = |at: usize, groups: u32, draws: u32| {
        let ns = timed(&g, period, &|cb| {
            rig.begin(cb, 0, 0);
            // SAFETY: live handles, inside the pass begun above; the draws read the rig's chain only.
            unsafe { g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipelines[at]) };
            rig.window(cb, 0);
            for i in 0..draws {
                rig.push(cb, i);
                // SAFETY: as above, a group count far under every device's limit.
                unsafe { rig.ext.cmd_draw_mesh_tasks(cb, groups * CASES[at].split, 1, 1) };
            }
            // SAFETY: ends the pass begun above.
            unsafe { g.device.cmd_end_rendering(cb) };
        });
        ns / 1000.0 / f64::from(draws)
    };
    // Not counted: the first use of each pipeline and the clocks coming up.
    (0..CASES.len()).for_each(|at| _ = us(at, GROUPS[0], N));
    for groups in GROUPS {
        let mut times = vec![[const { Vec::new() }; 2]; CASES.len()];
        for round in 0..ROUNDS {
            for k in 0..CASES.len() {
                let at = (if round % 2 == 0 { k } else { CASES.len() - 1 - k } + round * 2) % CASES.len();
                times[at][0].push(us(at, groups, 1));
                times[at][1].push(us(at, groups, N));
            }
        }
        for (case, [lone, many]) in CASES.iter().zip(&mut times) {
            let (a, b) = (median(lone), median(many));
            let spread = format!("[{:.2}..{:.2}] [{:.2}..{:.2}]", lone[0], lone[ROUNDS - 1], many[0], many[ROUNDS - 1]);
            say("G36", "INFO", &format!("{groups:>2} console groups  {:<26} lone {a:7.2} us  each of {N} {b:7.2} us  {spread}", case.name));
        }
    }
    // SAFETY: every submission was waited for.
    pipelines.iter().for_each(|p| unsafe { g.device.destroy_pipeline(*p, None) });
    rig.destroy();
    say("G36", "PASS", "compare 128 wide at 64..128 vertices with 4 x 32");
}

/// The machine code of every case: makes the pipelines and keeps the driver's binaries. It submits nothing.
/// Every `*.mesh` file of the directory (GLSL, only this gate's push constants) is made too.
///
/// `scripts/gpu env VICTORY_GATES=G36-code VICTORY_GATE_SASS=<dir> cargo nextest run -p victory-vulkan g36_code --no-capture`
#[test]
fn g36_code() {
    let Some(dir) = std::env::var_os("VICTORY_GATE_SASS").map(std::path::PathBuf::from) else { return };
    let Some(g) = Gate::open("G36-code", &[vk::EXT_MESH_SHADER_NAME, vk::KHR_PIPELINE_BINARY_NAME]) else { return };
    let push = [vk::PushConstantRange::default().stage_flags(STAGES).size(16)];
    // SAFETY: a plain create info on the gate's live device.
    let layout = unsafe { g.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None) }.expect("layout");
    let mut sources: Vec<_> = CASES.iter().map(|c| (format!("g36-{}-{}-{:?}", c.size, c.vertices, c.how), c.source())).collect();
    for file in std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "mesh")) {
        let name = file.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        sources.push((name, std::fs::read_to_string(&file).expect("a source")));
    }
    for (name, source) in sources {
        let Some(words) = glsl(&source, "mesh") else { return say("G36-code", "SKIP", "no glslangValidator") };
        let pipe = pipeline(&g, layout, &words, vk::ShaderStageFlags::MESH_EXT, Some(vk::PipelineCreateFlags2::CAPTURE_DATA_KHR));
        match keep_binaries(&g, pipe, &dir, &name) {
            Ok(()) => say("G36-code", "INFO", &name),
            Err(why) => say("G36-code", "FAIL", &format!("{name}: {why}")),
        }
        // SAFETY: never used by a submission.
        unsafe { g.device.destroy_pipeline(pipe, None) };
    }
    // SAFETY: as above.
    unsafe { g.device.destroy_pipeline_layout(layout, None) };
}

#[test]
fn g36_cpu_cases_draw_the_same_primitives_and_compile() {
    for c in CASES {
        assert_eq!(c.primitives * c.split, 128, "{}", c.name);
        assert!(c.vertices <= c.trips() * c.size, "{}: a vertex nobody writes", c.name);
        if let Some(words) = glsl(&c.source(), "mesh") {
            assert_eq!(words[0], 0x0723_0203, "{}", c.name);
        }
    }
}
