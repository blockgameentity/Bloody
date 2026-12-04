//! A pass's counted numbers, and the summary and the table they render
//! (PLAN §24 R4). What a count *means* for a format is the parent module's.

use std::fmt::Write as _;

use super::{Numeric, Reduction, Unit};

/// What one pass's reduction counted.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// Counting units scanned: texels, or BC blocks.
    pub units: u64,
    /// Units holding a NaN in a float channel.
    pub nan: u64,
    /// Units holding an infinity.
    pub inf: u64,
    /// The smallest and largest value over the units that held finite ones,
    /// across every channel and every texel of the unit.
    pub min: f32,
    pub max: f32,
}

/// One pass a reduction covers, and what it found.
#[derive(Clone, Debug, PartialEq)]
pub struct Pass {
    /// The pass's index in the frame, as a dump numbers them (`22`).
    pub index: u32,
    /// The pass's name, as the shader table names it (`CS_Bloom_Down`).
    pub name: String,
    /// The image the reduction covers, in texels.
    pub width: u32,
    pub height: u32,
    /// DXGI format number of that image.
    pub dxgi: u32,
    /// Which way this pass's projection puts Z, for a depth image.
    pub reversed_z: bool,
    /// What the reduction counted; `None` when no device ran one, which is
    /// every pass today (`VICTORY_RANGE_PROBE` has no device half yet).
    pub stats: Option<Stats>,
}

/// A frame's reduce-able passes, in pass order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    passes: Vec<Pass>,
}

impl Report {
    pub fn new() -> Report {
        Report { passes: Vec::new() }
    }

    pub fn push(&mut self, pass: Pass) {
        self.passes.push(pass);
    }

    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }

    /// The one-line summary: the first pass whose reduction counted a NaN,
    /// `first NaN: pass 22 CS_Bloom_Down (R11G11B10, 4211 px)`.
    ///
    /// A pass whose format cannot hold a NaN is skipped whatever its row says:
    /// an integer or UNORM format's "count" would be an artefact of how the
    /// device read it, not a NaN the pass produced.
    pub fn first_nan(&self) -> Option<String> {
        let pass = self.passes.iter().find(|pass| {
            pass.stats.is_some_and(|stats| stats.nan > 0)
                && Reduction::of(pass.dxgi).is_some_and(|r| r.counts_nan())
        })?;
        let stats = pass.stats?;
        let class = Reduction::of(pass.dxgi)?;
        Some(format!(
            "first NaN: pass {} {} ({}, {} {})",
            pass.index,
            pass.name,
            class.label(),
            stats.nan,
            class.unit().word()
        ))
    }

    /// The per-pass table a report prints, one row per pass.
    pub fn table(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "{:>4}  {:<20} {:<18} {:<6} {:>6} {:>6} {:>9} {:>9}  note",
            "pass", "name", "format", "unit", "nan", "inf", "min", "max"
        );
        for pass in &self.passes {
            let class = Reduction::of(pass.dxgi);
            let unit = class.map_or("-", |c| c.unit().word());
            let (nan, inf, min, max) = match (class, pass.stats) {
                (Some(c), Some(s)) if c.ranges() || c.counts_nan() => (
                    s.nan.to_string(),
                    s.inf.to_string(),
                    format!("{:.3}", s.min),
                    format!("{:.3}", s.max),
                ),
                _ => ("-".into(), "-".into(), "-".into(), "-".into()),
            };
            let note = note_of(class, pass);
            let _ = writeln!(
                out,
                "{:>4}  {:<20} {:<18} {:<6} {:>6} {:>6} {:>9} {:>9}  {}",
                pass.index,
                pass.name,
                class.map_or_else(|| Reduction::name_of(pass.dxgi), |c| c.label().to_owned()),
                unit,
                nan,
                inf,
                min,
                max,
                note
            );
        }
        out
    }
}

/// Why a row reads the way it does: which class of format it is, and whether
/// anything was probed at all.
fn note_of(class: Option<Reduction>, pass: &Pass) -> String {
    let mut parts: Vec<String> = Vec::new();
    match class {
        None => parts.push("not a format a reduction reads".into()),
        Some(c) => {
            match c.numeric {
                Numeric::Uint | Numeric::Sint => parts.push("integer, skipped".into()),
                Numeric::Unorm if !c.is_srgb() => parts.push("UNORM".into()),
                Numeric::Snorm => parts.push("SNORM".into()),
                Numeric::SharedExponent => parts.push("shared exponent".into()),
                Numeric::Depth { float } => {
                    parts.push(if float { "depth, float" } else { "depth" }.into());
                    if pass.reversed_z {
                        parts.push("reversed-Z".into());
                    }
                }
                _ => {}
            }
            if c.is_srgb() {
                parts.push("sRGB".into());
            }
            if c.unit() == Unit::Block {
                parts.push(format!("{} B/block", c.geometry.bytes));
            }
            if pass.stats.is_some() && !c.ranges() {
                parts.push("counts only".into());
            }
        }
    }
    if pass.stats.is_none() {
        parts.push("not probed".into());
    }
    parts.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packed_format_reports_its_channel_widths() {
        let r = Reduction::of(67).expect("R9G9B9E5_SHAREDEXP");
        assert_eq!(r.geometry.bits, &[9, 9, 9, 5]);
        assert_eq!(r.geometry.bytes, 4);
        assert_eq!(r.channels, 3);
        assert_eq!(
            Reduction::of(26).expect("R11G11B10").geometry.bits,
            &[11, 11, 10]
        );
    }

    fn pass(index: u32, name: &str, dxgi: u32, nan: u64) -> Pass {
        let class = Reduction::of(dxgi).expect("classifiable");
        Pass {
            index,
            name: name.to_owned(),
            width: 8,
            height: 8,
            dxgi,
            reversed_z: false,
            stats: Some(Stats {
                units: class.units(8, 8),
                nan,
                inf: 3,
                min: -2.5,
                max: 9.75,
            }),
        }
    }

    #[test]
    fn a_float_format_reports_its_nan_count() {
        let r = Reduction::of(26).expect("R11G11B10_FLOAT");
        assert_eq!(r.name, "R11G11B10_FLOAT");
        assert_eq!(r.label(), "R11G11B10");
        assert_eq!(r.numeric, Numeric::Float);
        assert!(r.counts_nan() && r.counts_inf() && r.ranges());
        assert_eq!(r.geometry.bits, &[11, 11, 10]);
        assert_eq!(r.unit(), Unit::Texel);
        assert_eq!(r.units(8, 8), 64);
        let mut report = Report::new();
        report.push(pass(22, "CS_Bloom_Down", 26, 4211));
        assert_eq!(
            report.first_nan().as_deref(),
            Some("first NaN: pass 22 CS_Bloom_Down (R11G11B10, 4211 px)")
        );
    }

    #[test]
    fn an_integer_format_skips_nan_entirely() {
        let r = Reduction::of(42).expect("R32_UINT");
        assert_eq!(r.numeric, Numeric::Uint);
        assert!(!r.counts_nan() && !r.counts_inf() && !r.ranges());
        let mut report = Report::new();
        // A row that claims NaNs from an integer format must not be believed.
        report.push(pass(7, "CS_Clear", 42, 99));
        assert_eq!(report.first_nan(), None);
        let table = report.table();
        let row = table.lines().nth(1).expect("one row");
        assert!(row.contains("R32_UINT"), "{row}");
        assert!(row.contains("integer, skipped"), "{row}");
        assert!(row.contains("counts only"), "{row}");
        assert!(!row.contains("99"), "{row}");
    }

    #[test]
    fn srgb_is_an_encoding_and_unorm_is_not_a_float() {
        let srgb = Reduction::of(29).expect("R8G8B8A8_UNORM_SRGB");
        assert_eq!(srgb.numeric, Numeric::Unorm);
        assert!(srgb.is_srgb() && !srgb.counts_nan());
        assert_eq!(Reduction::name_of(29), "R8G8B8A8_UNORM_SRGB");
        let unorm = Reduction::of(28).expect("R8G8B8A8_UNORM");
        assert_eq!(unorm.numeric, Numeric::Unorm);
        assert!(!unorm.is_srgb() && !unorm.counts_nan());
        assert!(unorm.ranges());
        let mut report = Report::new();
        report.push(pass(9, "CS_Tonemap", 29, 0));
        let row = report.table().lines().nth(1).expect("one row").to_owned();
        assert!(
            row.contains("R8G8B8A8_UNORM_SRGB") && row.contains("sRGB"),
            "{row}"
        );
        assert!(row.contains("-2.500") && !row.contains("NaN"), "{row}");
    }

    #[test]
    fn a_bc_format_counts_blocks_not_pixels() {
        let r = Reduction::of(71).expect("BC1_UNORM");
        assert_eq!(r.unit(), Unit::Block);
        assert_eq!(r.geometry.bytes, 8);
        assert_eq!(r.geometry.texels, 4);
        assert_eq!(r.units(8, 8), 4);
        assert_eq!(r.units(1, 1), 1);
        assert_eq!(r.units(9, 8), 6);
        assert_eq!(Reduction::of(98).expect("BC7").geometry.bytes, 16);
        // BC1 is UNORM, so a NaN count from it is not a fact about the pass;
        // BC6H_UF16 is a float BC format, so its count is, per block.
        let mut blocks = Report::new();
        blocks.push(pass(31, "CS_Bloom_Prefilter", 71, 330));
        blocks.push(pass(32, "CS_Light_Probe", 95, 171));
        assert_eq!(
            blocks.first_nan().as_deref(),
            Some("first NaN: pass 32 CS_Light_Probe (BC6H_UF16, 171 blocks)")
        );
        let row = blocks.table().lines().nth(1).expect("one row").to_owned();
        assert!(row.contains("blocks") && row.contains("8 B/block"), "{row}");
    }

    #[test]
    fn shared_exponent_and_depth_are_their_own_classes() {
        let hdr = Reduction::of(67).expect("R9G9B9E5_SHAREDEXP");
        assert_eq!(hdr.numeric, Numeric::SharedExponent);
        assert!(hdr.counts_nan());
        assert_eq!(hdr.geometry.bits, &[9, 9, 9, 5]);

        let depth = Reduction::of(40).expect("D32_FLOAT");
        assert!(depth.is_depth() && depth.counts_nan());
        assert_eq!(depth.depth_ends(false), Some(("nearest", "farthest")));
        assert_eq!(depth.depth_ends(true), Some(("farthest", "nearest")));
        assert_eq!(Reduction::of(26).expect("float").depth_ends(true), None);

        let d24 = Reduction::of(45).expect("D24_UNORM_S8_UINT");
        assert!(d24.is_depth() && !d24.counts_nan() && d24.ranges());

        let mut p = pass(4, "CS_SSAO", 40, 0);
        p.reversed_z = true;
        let mut report = Report::new();
        report.push(p);
        let row = report.table().lines().nth(1).expect("one row").to_owned();
        assert!(
            row.contains("depth, float") && row.contains("reversed-Z"),
            "{row}"
        );
    }

    #[test]
    fn typeless_and_odd_formats_are_unclassified() {
        for dxgi in [0, 1, 27, 39, 60, 70, 76, 94, 97, 100, 189, u32::MAX] {
            assert!(Reduction::of(dxgi).is_none(), "{dxgi}");
        }
        assert_eq!(Reduction::name_of(1), "DXGI_FORMAT_1");
        let mut report = Report::new();
        report.push(Pass {
            index: 1,
            name: "CS_Opaque".into(),
            width: 1,
            height: 1,
            dxgi: 1,
            reversed_z: false,
            stats: None,
        });
        assert_eq!(report.first_nan(), None);
        let row = report.table().lines().nth(1).expect("one row").to_owned();
        assert!(
            row.contains("DXGI_FORMAT_1") && row.contains("not probed"),
            "{row}"
        );
    }

    #[test]
    fn the_table_has_a_row_per_pass_and_a_header() {
        let mut report = Report::new();
        report.push(pass(20, "CS_Cull", 42, 0));
        report.push(pass(22, "CS_Bloom_Down", 26, 4211));
        report.push(pass(23, "CS_Tonemap", 29, 0));
        report.push(Pass {
            index: 24,
            name: "CS_Unprobed".into(),
            width: 4,
            height: 4,
            dxgi: 26,
            reversed_z: false,
            stats: None,
        });
        let table = report.table();
        let rows: Vec<&str> = table.lines().collect();
        assert_eq!(rows.len(), 5, "{table}");
        assert!(
            rows[0].contains("format") && rows[0].contains("nan"),
            "{}",
            rows[0]
        );
        assert!(
            rows[2].contains("CS_Bloom_Down") && rows[2].contains("4211"),
            "{}",
            rows[2]
        );
        assert!(rows[4].contains("not probed"), "{}", rows[4]);
        assert_eq!(report.passes().len(), 4);
        assert_eq!(
            report.first_nan().as_deref(),
            Some("first NaN: pass 22 CS_Bloom_Down (R11G11B10, 4211 px)")
        );
        // An empty report is a header and nothing else.
        assert_eq!(Report::new().table().lines().count(), 1);
        assert_eq!(Report::new().first_nan(), None);
    }
}
