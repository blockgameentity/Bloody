//! The ray-tracing survey: `cargo xtask shaders --rt`.
//!
//! The title's ray-tracing work is done by compute programs that call the
//! console GPU's BVH node test, `image_bvh_intersect_ray` (`0x0e6`) and
//! `image_bvh64_intersect_ray` (`0x0e7`), both `MIMG`
//! (`crates/victory-shader/src/gfx10/opcodes/memory.rs`). This subcommand
//! measures what happens to every one of them: it decodes the pack once, picks
//! each program whose decoded code contains either opcode, translates its
//! container **through the gate's own cache** (`fast_cache`, so a second run
//! reads no translation again), and prints the name, the hash, whether it
//! translated or was refused, and the first refusal with its offset and
//! message. Then the whole pack's refusals by reason, with the reasons that
//! occur inside an RT program marked.
//!
//! The pure halves — the opcode scan over a decoded program, the refusal
//! histogram — are tested here; nothing in this file's tests reads the pack.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result};

use victory_shader::gfx10::{Encoding, Instruction, decode};
use victory_shader::{Container, FourCC, NativeProgram, ShaderError, native_programs};
use victory_spirv_emit::Error;

use victory_shaders::fast_cache::translate_or_cached;
use victory_shaders::names::{archive_under, hash16, index_path, install, name_of, short};
use victory_shaders::sources::{Source, sources};

/// The `MIMG` opcodes that name the console GPU's BVH node test.
pub const BVH_OPCODES: [u16; 2] = [0x0e6, 0x0e7];

/// How many histogram rows the summary prints before it says "N more".
const SHOWN_REASONS: usize = 40;

/// Whether one decoded instruction is a BVH node test. The opcode numbers are
/// `MIMG` only: the same number in another encoding is another instruction.
pub fn is_bvh(encoding: Encoding, opcode: u16) -> bool {
    encoding == Encoding::Mimg && BVH_OPCODES.contains(&opcode)
}

/// Byte offsets of every BVH instruction in a decoded program.
pub fn bvh_offsets(code: &[Instruction]) -> Vec<usize> {
    code.iter()
        .filter(|i| is_bvh(i.encoding, i.opcode))
        .map(|i| i.offset)
        .collect()
}

/// A refusal's reason without its offset and without the sentence after it,
/// the rule the gate's own tally uses (`victory_shaders::gaps::head`): 22,000
/// refusals for one missing instruction are one line, not 22,000.
pub fn head(reason: &str) -> &str {
    let reason = reason.split(" at ").next().unwrap_or(reason);
    reason.split(':').next().unwrap_or(reason).trim()
}

/// Whether the survey also runs `spirv-val` over each module it translated
/// (`VICTORY_RT_VALIDATE=1`). Off unless asked for: one process per container.
fn check_modules() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_VALIDATE").is_some_and(|v| v == "1"))
}

/// `spirv-val`'s first finding, or `None` when it accepts the module (or is
/// not installed, which is not the same thing and says so).
fn validate_spirv(spirv: &[u8]) -> Option<String> {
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

/// One container's answer: which of its programs use a BVH opcode, and what
/// the translation made of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Survey {
    pub hash: String,
    /// `(program, of)` for each program whose code holds a BVH opcode.
    pub programs: Vec<(usize, usize)>,
    pub refusal: Option<Refusal>,
    /// The instruction at the refusal's offset (`VICTORY_RT_DISASM=1`).
    pub at_refusal: Option<String>,
    /// The stages of the programs the container holds, e.g. `Ps` or `Es Vs`.
    /// Carried so a refusal can be read beside the stages that produced it:
    /// `a container without a vertex, pixel, compute or mesh program` and the
    /// stage census have to agree, and they did not.
    pub stages: String,
}

/// Surveys one container; `None` when it holds no console program at all (not
/// a container, or the PC layout), which is not a refusal.
///
/// The order mirrors `victory_shaders::Emitter::cache_container`, so the
/// histogram counts exactly what the gate counts.
pub fn survey(container: &[u8]) -> Option<Survey> {
    if !container.starts_with(b"DXBC") {
        return None;
    }
    let hash = hash16(container);
    let refused = |reason: String, offset: Option<usize>| {
        Some(Survey {
            hash: hash.clone(),
            programs: Vec::new(),
            refusal: Some(Refusal { reason, offset }),
            at_refusal: None,
            stages: String::new(),
        })
    };
    let parsed = match Container::parse(container) {
        Ok(parsed) => parsed,
        Err(e) => return refused(format!("malformed container: {e}"), None),
    };
    let Some(part) = parsed.parts.iter().find(|p| p.fourcc == FourCC::DXIL) else {
        return refused("a container with no DXIL part".to_owned(), None);
    };
    let programs = match native_programs(part.data) {
        Ok(programs) => programs,
        Err(e) => {
            if stages() {
                println!("  no-native {hash}: {e}");
            }
            return refused(format!("native programs: {e}"), None);
        }
    };
    if programs.is_empty() {
        return None;
    }
    // `VICTORY_RT_DISASM=1`: what the instruction at the refusal's offset is.
    // Filled in below, once the refusal (and its offset) is known.
    let mut at_refusal: Option<String> = None;
    // `VICTORY_RT_STAGES=1`: the stage of every program a container holds, so
    // "no vertex, pixel, compute or mesh program" can be told apart from a
    // container that really is empty.
    if stages() {
        let list: Vec<String> = programs
            .iter()
            .map(|p| {
                format!(
                    "{:?}{}",
                    p.stage,
                    if p.code.is_empty() { "-empty" } else { "" }
                )
            })
            .collect();
        // A container with no native program at all prints `none`, so the
        // count of `stages` lines is every container surveyed and the two
        // populations can be compared instead of assumed.
        let list = if list.is_empty() {
            "none".to_owned()
        } else {
            list.join(" ")
        };
        println!("  stages {hash}: {list}");
    }
    let refusal = match translate_or_cached(&hash, container) {
        // Translating is not the same as translating *validly*: a module the
        // emitter builds and Khronos's validator refuses is not a translation,
        // and counting it as one would make this survey's number a lie. The
        // check runs only when `VICTORY_RT_VALIDATE=1`, because it spawns
        // `spirv-val` once per container.
        Ok((translation, _)) if check_modules() => match validate_spirv(&translation.spirv) {
            Some(reason) => Some(Refusal {
                reason: format!("spirv-val: {reason}"),
                offset: None,
            }),
            None => None,
        },
        Ok(_) => None,
        Err(error) => Some(refusal_of(&error)),
    };
    if disasm() > 0 {
        if let Some(offset) = refusal.as_ref().and_then(|r| r.offset) {
            let wave64 = programs.iter().any(|p| p.wave64);
            // The program that holds the refusal, and its own instructions
            // only: flattening every program's code together printed another
            // program's neighbours and made the chain look impossible.
            let mut owner = None;
            for p in programs.iter() {
                let code = decode(&p.code).unwrap_or_default();
                if code.iter().any(|i| i.offset == offset) {
                    owner = Some((p, code));
                    break;
                }
            }
            let all = owner.as_ref().map(|(_, c)| c.clone()).unwrap_or_default();
            // `VICTORY_RT_DISASM=2` also prints the instructions the decoder's
            // far-jump resolution looks back over. An `s_setpc_b64` that follows
            // `s_getpc_b64` plus an add is a jump the resolver should have
            // followed; one that does not is a handover to code this container
            // does not hold, which is a different problem entirely.
            at_refusal = all.iter().find(|i| i.offset == offset).map(|i| {
                let mut text = i.text(wave64);
                if disasm() >= 2 {
                    let before: Vec<String> = all
                        .iter()
                        .filter(|b| b.offset < i.offset)
                        .rev()
                        .take(4)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .map(|b| {
                            format!(
                                "\n      {:#06x} {}",
                                b.offset,
                                b.words
                                    .iter()
                                    .map(|w| format!("{w:08x}"))
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            )
                        })
                        .chain(std::iter::once(format!(
                            "\n      program[0] {}",
                            owner
                                .as_ref()
                                .map(|(p, _)| p
                                    .code
                                    .chunks(4)
                                    .take(4)
                                    .map(|c| format!(
                                        "{:08x}",
                                        u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                                    ))
                                    .collect::<Vec<_>>()
                                    .join(" "))
                                .unwrap_or_default()
                        )))
                        .collect();
                    text.push_str(&before.concat());
                    // How far the code this container holds runs, so a far
                    // target can be compared with it: a target inside the
                    // payload is another stage's code, one past it is code the
                    // container does not hold at all.
                    let len = owner.as_ref().map(|(p, _)| p.code.len()).unwrap_or(0);
                    text.push_str(&format!("\n      code bytes: {len}"));
                }
                text
            });
        }
    }
    Some(Survey {
        hash,
        programs: bvh_programs(&programs),
        refusal,
        at_refusal,
        stages: stage_list(&programs),
    })
}

/// Whether the survey also prints the instruction each refusal stops at
/// (`VICTORY_RT_DISASM=1`). Off unless asked for: it decodes every program
/// twice.
/// The stages of a container's programs, e.g. `Ps` or `Es Vs`.
fn stage_list(programs: &[NativeProgram]) -> String {
    let list: Vec<String> = programs.iter().map(|p| format!("{:?}", p.stage)).collect();
    list.join(" ")
}

/// Whether the survey prints every container's program stages
/// (`VICTORY_RT_STAGES=1`).
fn stages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_STAGES").is_some_and(|v| v == "1"))
}

fn disasm() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_RT_DISASM")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// `(program, of)` for every program of a container whose decoded code calls a
/// BVH opcode. A program that does not decode has no instructions, and its
/// container's refusal names that instead.
pub fn bvh_programs(programs: &[NativeProgram]) -> Vec<(usize, usize)> {
    let of = programs.len();
    programs
        .iter()
        .enumerate()
        .filter_map(|(index, program)| {
            let code = decode(&program.code).unwrap_or_default();
            (!bvh_offsets(&code).is_empty()).then_some((index + 1, of))
        })
        .collect()
}

/// Refusals by reason, and how many of each came from an RT program.
#[derive(Debug, Default)]
pub struct Histogram {
    rows: BTreeMap<String, (usize, usize)>,
}

impl Histogram {
    /// Counts one refusal: under its reason, and — when it came from a program
    /// that calls a BVH opcode — under the RT mark as well.
    pub fn note(&mut self, reason: &str, in_rt: bool) {
        let row = self.rows.entry(reason.to_owned()).or_default();
        row.0 += 1;
        if in_rt {
            row.1 += 1;
        }
    }

    /// `(reason, count, of which in an RT program)`, most frequent first.
    /// Equal counts break by name, so two runs over the same pack print the
    /// same order.
    pub fn ranked(&self) -> Vec<(String, usize, usize)> {
        let mut all: Vec<(String, usize, usize)> = self
            .rows
            .iter()
            .map(|(reason, (count, rt))| (reason.clone(), *count, *rt))
            .collect();
        all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all
    }
}

/// One RT program, as the table prints it.
pub struct Row {
    name: Option<String>,
    hash: String,
    program: (usize, usize),
    refusal: Option<Refusal>,
    /// What the instruction at the refusal's offset decodes to, when the row
    /// was given the program's code (`VICTORY_RT_DISASM=1`). A refusal names
    /// an offset; which instruction that is decides what to do about it.
    at_refusal: Option<String>,
    /// The stages of the container's programs, so a refusal reads beside them.
    stages: String,
}

impl Row {
    /// The title's name for the program, short form, or the hash alone.
    fn label(&self) -> String {
        let base = self
            .name
            .clone()
            .or_else(|| name_of(&self.hash))
            .map(|n| short(&n).to_owned())
            .unwrap_or_else(|| "-".to_owned());
        match self.program {
            (index, of) if of > 1 => format!("{base}#{index}/{of}"),
            _ => base,
        }
    }

    fn status(&self) -> &'static str {
        if self.refusal.is_some() {
            "refused"
        } else {
            "translated"
        }
    }

    fn reason(&self) -> String {
        match &self.refusal {
            None => String::new(),
            Some(r) => match r.offset {
                Some(offset) => match &self.at_refusal {
                    Some(text) => {
                        format!("@{offset:#x} {} [{}]\n      {text}", r.reason, self.stages)
                    }
                    None => format!("@{offset:#x} {} [{}]", r.reason, self.stages),
                },
                None => format!("{} [{}]", r.reason, self.stages),
            },
        }
    }
}

/// Runs the survey. `strict` fails when any RT program is refused, and when
/// the pack holds none: a gate that checked nothing has not passed.
pub fn run(roots: &[PathBuf], jobs: usize, strict: bool, report: Option<PathBuf>) -> Result<()> {
    let began = std::time::Instant::now();
    let archive = archive_under(roots).ok_or_else(|| {
        anyhow::anyhow!(
            "--rt needs the title's shaders.rpf; searched {}",
            roots
                .iter()
                .map(|root| root.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    // The same name table the gate installs, from the same cache: the survey
    // prints effects rather than bare digits.
    if let Ok(cfg) = victory_core::Config::load()
        && let Some(table) = install(index_path(&cfg).ok(), &archive)
    {
        println!("  {} shader names from {}", table.len(), archive.display());
    }
    // The pack is read once and every record is unpacked from this one copy.
    let data = std::fs::read(&archive).with_context(|| format!("reading {}", archive.display()))?;
    let found = sources(&data);
    // The two populations, counted rather than assumed: a record that does not
    // unpack never becomes a container at all, and it is 97% of the pack.
    if stages() {
        let unpacked = found.iter().filter(|s| s.bytes().is_some()).count();
        let dxbc = found
            .iter()
            .filter(|s| s.bytes().is_some_and(|b| b.starts_with(b"DXBC")))
            .count();
        println!(
            "  sources: {} record(s), {unpacked} unpack, {dxbc} start with DXBC, {} do not",
            found.len(),
            found.len() - dxbc
        );
    }
    let threads = match jobs {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n.max(1),
    };
    // Counted where the decision is made, not inferred from what was printed.
    static TRANSLATED: AtomicUsize = AtomicUsize::new(0);
    static REFUSED: AtomicUsize = AtomicUsize::new(0);
    static RETURNED_NONE: AtomicUsize = AtomicUsize::new(0);
    let next = AtomicUsize::new(0);
    let mut surveys = std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for _ in 0..threads.min(found.len().max(1)) {
            workers.push(scope.spawn(|| {
                let mut local: Vec<(usize, Option<String>, Survey)> = Vec::new();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(source) = found.get(index) else {
                        break;
                    };
                    let name = source_name(source);
                    let survey = match source.bytes() {
                        Some(bytes) => {
                            let out = survey(&bytes);
                            match &out {
                                Some(s) if s.refusal.is_none() => {
                                    TRANSLATED.fetch_add(1, Ordering::Relaxed);
                                }
                                Some(_) => {
                                    REFUSED.fetch_add(1, Ordering::Relaxed);
                                }
                                None => {
                                    RETURNED_NONE.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            out
                        }
                        None => Some(Survey {
                            hash: "-".to_owned(),
                            programs: Vec::new(),
                            refusal: Some(Refusal {
                                reason: "a packed shader record does not unpack".to_owned(),
                                offset: None,
                            }),
                            at_refusal: None,
                            stages: String::new(),
                        }),
                    };
                    if let Some(survey) = survey {
                        local.push((index, name, survey));
                    }
                }
                local
            }));
        }
        let mut all = Vec::new();
        for worker in workers {
            all.extend(worker.join().expect("a survey worker"));
        }
        all
    });
    surveys.sort_by_key(|(index, _, _)| *index);

    println!(
        "  accounted: {} translated, {} refused, {} not a container -- of {} record(s)",
        TRANSLATED.load(Ordering::Relaxed),
        REFUSED.load(Ordering::Relaxed),
        RETURNED_NONE.load(Ordering::Relaxed),
        found.len()
    );
    let mut histogram = Histogram::default();
    let mut rows = Vec::new();
    for (_index, name, survey) in surveys {
        let in_rt = !survey.programs.is_empty();
        if let Some(refusal) = &survey.refusal {
            histogram.note(head(&refusal.reason), in_rt);
        }
        for program in survey.programs {
            rows.push(Row {
                name: name.clone(),
                hash: survey.hash.clone(),
                program,
                refusal: survey.refusal.clone(),
                at_refusal: survey.at_refusal.clone(),
                stages: survey.stages.clone(),
            });
        }
    }
    rows.sort_by(|a, b| a.label().cmp(&b.label()).then_with(|| a.hash.cmp(&b.hash)));

    let refused = rows.iter().filter(|row| row.refusal.is_some()).count();
    println!(
        "rt: {}, {} container(s) decoded in {:.2}s",
        archive.display(),
        found.len(),
        began.elapsed().as_secs_f64()
    );
    println!(
        "  {} program(s) call image_bvh_intersect_ray / image_bvh64_intersect_ray",
        rows.len()
    );
    if !rows.is_empty() {
        let width = rows
            .iter()
            .map(|row| row.label().len())
            .max()
            .unwrap_or(4)
            .max(4);
        println!(
            "  {:<width$}  {:<16}  {:<10}  FIRST REFUSAL",
            "NAME", "HASH", "STATUS"
        );
        for row in &rows {
            println!(
                "  {:<width$}  {:<16}  {:<10}  {}",
                row.label(),
                row.hash,
                row.status(),
                row.reason()
            );
        }
    }
    let ranked = histogram.ranked();
    println!(
        "  {} refusal reason(s) in the whole pack ([*] = also inside an RT program):",
        ranked.len()
    );
    for (reason, count, rt) in ranked.iter().take(SHOWN_REASONS) {
        let mark = if *rt > 0 {
            format!("   * {rt}")
        } else {
            String::new()
        };
        println!("    {count:>7}  {reason}{mark}");
    }
    if ranked.len() > SHOWN_REASONS {
        println!("    {} more", ranked.len() - SHOWN_REASONS);
    }
    println!(
        "  {refused} of {} RT program(s) refused, {:.2}s",
        rows.len(),
        began.elapsed().as_secs_f64()
    );

    if let Some(path) = report {
        let out = serde_json::json!({
            "archive": archive.display().to_string(),
            "containers": found.len(),
            "programs": rows
                .iter()
                .map(|row| serde_json::json!({
                    "name": row.label(),
                    "hash": row.hash,
                    "status": row.status(),
                    "reason": row.refusal.as_ref().map(|r| r.reason.clone()),
                    "offset": row.refusal.as_ref().and_then(|r| r.offset),
                }))
                .collect::<Vec<_>>(),
            "histogram": ranked
                .iter()
                .map(|(reason, count, rt)| serde_json::json!({
                    "reason": reason,
                    "count": count,
                    "in_rt": rt,
                }))
                .collect::<Vec<_>>(),
        });
        std::fs::write(&path, serde_json::to_vec_pretty(&out)?)
            .with_context(|| format!("writing {}", path.display()))?;
        println!("  report: {}", path.display());
    }

    anyhow::ensure!(
        !strict || refused == 0,
        "{refused} of {} ray-tracing program(s) refused; see the table above",
        rows.len()
    );
    anyhow::ensure!(
        !strict || !rows.is_empty(),
        "no program in {} calls image_bvh_intersect_ray: the survey checked nothing",
        archive.display()
    );
    Ok(())
}

/// The title's name for a packed record, when it gave one.
fn source_name(source: &Source<'_>) -> Option<String> {
    match source {
        Source::Packed(record) => record.name.map(str::to_owned),
        Source::Raw { .. } => None,
    }
}

#[cfg(test)]
#[path = "rt/tests.rs"]
mod tests;
