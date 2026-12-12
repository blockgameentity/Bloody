//! Census of the numeric kind of every pixel program's colour outputs
//! (`color_kind_census <shaders.rpf> [name-filter|-] [frame-dump.txt...]`).
//!
//! 1. What the translator declares (`psv_rows::color_kind`, from the `PSV0`
//!    part) against the output signature (`OSG1`, `D3D_REGISTER_COMPONENT_TYPE`
//!    per `SV_Target`), and how many programs have no usable `PSV0` part. Every
//!    program whose signature types a target as an integer the translator
//!    declares as a float (or the reverse) is listed with its hash and name.
//! 2. With frame dumps (`--frame-dump`'s `frame-dump.txt`): every pass's
//!    attachment formats (`fmts=[..]`, Vulkan numbers) against the declared kind
//!    of each pixel program that wrote it (`written by <hash>`), Location n against
//!    attachment n. A float output into a `*_UINT`/`*_SINT` attachment (or the
//!    reverse) is undefined in Vulkan; each such pair is listed.
//!
//! Static, no device.
use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::psv::{Psv, PsvComponent};
use victory_shader::signature::{SigType, Signature};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::{Source, sources};

/// `D3D_NAME_TARGET` in a signature, `DXIL::SemanticKind::Target` in `PSV0`.
const SIG_TARGET: u32 = 64;
const PSV_TARGET: u8 = 16;

#[derive(Default)]
struct Out {
    tally: BTreeMap<String, usize>,
    differ: Vec<String>,
    /// hash16 -> (name, declared kind of each `SV_Target` index).
    kinds: HashMap<String, (String, BTreeMap<u32, &'static str>)>,
}

fn bump(o: &mut Out, k: impl Into<String>) {
    *o.tally.entry(k.into()).or_default() += 1;
}

fn kind_psv(c: PsvComponent) -> &'static str {
    match c {
        PsvComponent::U32 => "uint",
        PsvComponent::I32 => "sint",
        PsvComponent::U16 | PsvComponent::I16 | PsvComponent::U64 | PsvComponent::I64 => "int-other",
        _ => "float",
    }
}

fn kind_sig(t: SigType) -> &'static str {
    match t {
        SigType::Uint => "uint",
        SigType::Sint => "sint",
        SigType::Float => "float",
        SigType::Unknown => "unknown",
    }
}

/// The numeric class of a Vulkan colour format number: `uint`, `sint` or `float`
/// (UNORM/SNORM/SFLOAT/SRGB/UFLOAT/scaled all take a float output).
fn class_of(format: u32) -> &'static str {
    const UINT: [u32; 19] = [13, 20, 27, 34, 41, 48, 55, 62, 68, 74, 81, 88, 95, 98, 101, 104, 107, 110, 113];
    const MORE_UINT: [u32; 2] = [116, 119];
    if UINT.contains(&format) || MORE_UINT.contains(&format) {
        "uint"
    } else if UINT.iter().chain(&MORE_UINT).any(|u| u + 1 == format) {
        "sint"
    } else {
        "float"
    }
}

fn one(bytes: &[u8], hash: &str, label: &str, filter: Option<&str>) -> Out {
    let mut o = Out::default();
    if filter.is_some_and(|f| !label.contains(f)) {
        return o;
    }
    let Ok(c) = Container::parse(bytes) else { return o };
    let Some(dxil) = c.part(FourCC::DXIL).or_else(|| c.part(FourCC::ACCC)) else { return o };
    let Ok(progs) = native_programs(dxil.data) else { return o };
    // The program a run translates: the first VS/PS/CS/MS/GS one (`driver::translate`).
    let Some(p) = progs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs))
    else {
        return o;
    };
    if p.stage != HwStage::Ps {
        return o;
    }
    bump(&mut o, "pixel programs");
    let psv = match c.part(FourCC::PSV0).map(|x| Psv::parse(x.data)) {
        None => {
            bump(&mut o, "psv: no PSV0 part");
            None
        }
        Some(Err(_)) => {
            bump(&mut o, "psv: PSV0 refused by the parser");
            None
        }
        Some(Ok(x)) if !x.is_stage(p.stage) => {
            bump(&mut o, "psv: PSV0 of another stage");
            None
        }
        Some(Ok(x)) => Some(x),
    };
    let sig = c.part(FourCC::OSG1).and_then(|x| Signature::parse(x.data, true).ok());
    if sig.is_none() {
        bump(&mut o, "osg1: missing or refused");
    }
    let mut targets: BTreeMap<u32, (&str, &str)> = BTreeMap::new();
    for e in sig.iter().flat_map(|s| &s.elements).filter(|e| e.system_value == SIG_TARGET) {
        targets.entry(e.index).or_insert(("none", "?")).1 = kind_sig(e.ty);
    }
    for e in psv.iter().flat_map(|x| &x.outputs).filter(|e| e.semantic_kind == PSV_TARGET) {
        targets.entry(e.semantic_index).or_insert(("?", "none")).0 = kind_psv(e.component);
    }
    let mut changes = Vec::new();
    let mut declared_kinds = BTreeMap::new();
    for (n, (from_psv, from_sig)) in &targets {
        // What the translator declares today: an integer only for a U32/I32 PSV row.
        let declared: &'static str = match *from_psv {
            "uint" => "uint",
            "sint" => "sint",
            _ => "float",
        };
        declared_kinds.insert(*n, declared);
        bump(&mut o, format!("target: psv {from_psv:<9} osg1 {from_sig:<7} -> declared {declared}"));
        let wanted = match *from_sig {
            "uint" | "sint" => *from_sig,
            "float" => "float",
            _ => declared,
        };
        if wanted != declared {
            changes.push(format!("SV_Target{n} {declared}->{wanted}"));
        }
    }
    if targets.values().any(|(_, s)| matches!(*s, "uint" | "sint")) {
        bump(&mut o, "programs with an integer SV_Target (OSG1)");
    }
    if !changes.is_empty() {
        bump(&mut o, "programs whose declared kind differs from OSG1");
        o.differ.push(format!("{label}  {}", changes.join(", ")));
    }
    o.kinds.insert(hash.to_owned(), (label.to_owned(), declared_kinds));
    o
}

/// Every pass's formats against the declared kinds of the pixel programs that wrote it.
fn check_dump(path: &str, kinds: &HashMap<String, (String, BTreeMap<u32, &'static str>)>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        println!("{path}: not readable");
        return;
    };
    let mut fmts: Vec<u32> = Vec::new();
    let (mut pairs, mut outputs, mut unknown) = (0usize, 0usize, 0usize);
    let mut bad: BTreeMap<String, usize> = BTreeMap::new();
    let mut foreign: BTreeMap<String, usize> = BTreeMap::new();
    let mut int_attachments = 0usize;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("pass #") {
            fmts = rest
                .split_once("fmts=[")
                .and_then(|(_, r)| r.split_once(']'))
                .map(|(list, _)| list.split(',').filter_map(|f| f.trim().parse().ok()).collect())
                .unwrap_or_default();
            continue;
        }
        let Some((_, after)) = line.split_once(" written by ") else { continue };
        let hash = &after[..after.len().min(16)];
        if hash.starts_with("none") {
            continue;
        }
        pairs += 1;
        let Some((label, declared)) = kinds.get(hash) else {
            unknown += 1;
            let shown = after.split_once(' ').map_or(after, |(h, _)| h);
            *foreign.entry(format!("{shown}: not a pixel program of the archive, formats {fmts:?}")).or_default() += 1;
            continue;
        };
        int_attachments += fmts.iter().filter(|&&f| class_of(f) != "float").count();
        for (n, &f) in fmts.iter().enumerate() {
            let class = class_of(f);
            let Some(&kind) = declared.get(&(n as u32)) else { continue };
            outputs += 1;
            if kind != class {
                *bad.entry(format!("{label} Location {n}: {kind} output into format {f} ({class})")).or_default() += 1;
            }
        }
    }
    println!(
        "{path}: {pairs} (pass, pixel program) pairs, {unknown} programs not in the archive, \
         {outputs} outputs checked against their attachment ({int_attachments} integer attachments), {} kind mismatches",
        bad.len()
    );
    for (k, v) in bad.iter().chain(&foreign) {
        println!("  x{v}  {k}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = std::fs::read(args.first().expect("archive path")).expect("read");
    let filter = args.get(1).filter(|f| f.as_str() != "-").cloned();
    let out = sources(&data)
        .par_iter()
        .map(|s| {
            let Some(b) = s.bytes() else { return Out::default() };
            let name = match s {
                Source::Packed(r) => r.name.unwrap_or("?"),
                _ => "?",
            };
            let hash = victory_shaders::names::hash16(&b);
            let label = format!("{hash}({name})");
            one(&b, &hash, &label, filter.as_deref())
        })
        .reduce(Out::default, |mut a, b| {
            for (k, v) in b.tally {
                *a.tally.entry(k).or_default() += v;
            }
            a.differ.extend(b.differ);
            a.kinds.extend(b.kinds);
            a
        });
    for (k, v) in &out.tally {
        println!("{v:>8}  {k}");
    }
    let mut differ = out.differ;
    differ.sort();
    println!("\n{} programs whose declared colour kind differs from OSG1:", differ.len());
    for d in differ {
        println!("  {d}");
    }
    for dump in args.iter().skip(2) {
        check_dump(dump, &out.kinds);
    }
}
