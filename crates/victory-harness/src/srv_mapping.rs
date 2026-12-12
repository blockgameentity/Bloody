//! `srv mapping`: the SRVs that ask for a `Shader4ComponentMapping` other than
//! the identity, counted from the run log so the report shows them without `rg`.
//!
//! `victory_vulkan::component_mapping::note_srv` logs `an SRV asks for a component
//! mapping the view does not apply n=N format=F dimension=D mapping=0x.. swizzle=
//! ComponentMapping { r: R, g: R, b: R, a: ONE }` for the first 16 and every power
//! of two after, so the total is the largest `n=` and the top formats/mappings are
//! of the logged lines. Lines that say `applied` (`VICTORY_SRV_SWIZZLE=1`) are
//! counted apart.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::Path;

const NEEDLE: &str = "an SRV asks for a component mapping";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SrvMapping {
    /// SRVs whose mapping is not applied: the largest `n=`, else the line count.
    pub not_applied: u64,
    /// SRVs whose mapping was applied (`VICTORY_SRV_SWIZZLE=1`).
    pub applied: u64,
    /// Logged lines read.
    pub lines: u64,
    /// `(format, count)` and `(swizzle, count)` of the logged lines, most first.
    pub formats: Vec<(u32, u64)>,
    pub swizzles: Vec<(String, u64)>,
}

/// `ComponentMapping { r: R, g: R, b: R, a: ONE }` -> `RRR1`.
fn compact(swizzle: &str) -> String {
    ["r: ", "g: ", "b: ", "a: "]
        .iter()
        .zip(['R', 'G', 'B', 'A'])
        .map(|(key, own)| {
            let v = swizzle.find(key).map(|at| &swizzle[at + key.len()..]).unwrap_or("?");
            let v = &v[..v.find([',', ' ', '}']).unwrap_or(v.len())];
            match v {
                "ONE" => '1',
                "ZERO" => '0',
                "IDENTITY" => own,
                s if s.len() == 1 => s.chars().next().unwrap_or('?'),
                _ => '?',
            }
        })
        .collect()
}

/// A short name for the DXGI formats an SRV most often swizzles.
fn dxgi_name(f: u32) -> &'static str {
    match f {
        2 => "R32G32B32A32_FLOAT",
        10 => "R16G16B16A16_FLOAT",
        24 => "R10G10B10A2_UNORM",
        26 => "R11G11B10_FLOAT",
        28 => "R8G8B8A8_UNORM",
        29 => "R8G8B8A8_SRGB",
        34 => "R16G16_FLOAT",
        41 => "R32_FLOAT",
        46 => "R24_UNORM_X8",
        47 => "X24_G8_UINT",
        49 => "R8G8_UNORM",
        54 => "R16_FLOAT",
        56 => "R16_UNORM",
        61 => "R8_UNORM",
        65 => "A8_UNORM",
        71 => "BC1_UNORM",
        72 => "BC1_SRGB",
        77 => "BC3_UNORM",
        78 => "BC3_SRGB",
        80 => "BC4_UNORM",
        83 => "BC5_UNORM",
        87 => "B8G8R8A8_UNORM",
        91 => "B8G8R8A8_SRGB",
        95 => "BC6H_UF16",
        98 => "BC7_UNORM",
        99 => "BC7_SRGB",
        _ => "",
    }
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let at = line.find(key)? + key.len();
    let v = &line[at..];
    Some(&v[..v.find(' ').unwrap_or(v.len())])
}

fn top<K: Ord + Clone>(m: BTreeMap<K, u64>) -> Vec<(K, u64)> {
    let mut v: Vec<(K, u64)> = m.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

impl SrvMapping {
    /// Scans log lines; `None` when no line names a component mapping.
    pub fn scan<'a>(lines: impl Iterator<Item = &'a str>) -> Option<SrvMapping> {
        let (mut s, mut max_n, mut not_applied_lines) = (SrvMapping::default(), 0u64, 0u64);
        let (mut formats, mut swizzles) = (BTreeMap::new(), BTreeMap::new());
        for line in lines.filter(|l| l.contains(NEEDLE)) {
            s.lines += 1;
            if line.contains("applied (") || line.contains(": applied") {
                s.applied += 1;
            } else {
                not_applied_lines += 1;
                max_n = max_n.max(field(line, " n=").and_then(|v| v.parse().ok()).unwrap_or(0));
            }
            if let Some(f) = field(line, " format=").and_then(|v| v.parse::<u32>().ok()) {
                *formats.entry(f).or_insert(0) += 1;
            }
            if let Some(at) = line.find("swizzle=") {
                *swizzles.entry(compact(&line[at..])).or_insert(0) += 1;
            }
        }
        if s.lines == 0 {
            return None;
        }
        s.not_applied = max_n.max(not_applied_lines);
        s.formats = top(formats);
        s.swizzles = top(swizzles);
        Some(s)
    }

    pub fn load(log: &Path) -> Option<SrvMapping> {
        let file = std::fs::File::open(log).ok()?;
        let lines: Vec<String> = std::io::BufReader::new(file).lines().map_while(Result::ok).filter(|l| l.contains(NEEDLE)).collect();
        SrvMapping::scan(lines.iter().map(String::as_str))
    }

    /// `srv mapping   1234 SRVs ask for a component mapping not applied (0 applied); top formats ...`
    pub fn lines(&self) -> Vec<String> {
        let fmts: Vec<String> = self
            .formats
            .iter()
            .take(5)
            .map(|(f, n)| match dxgi_name(*f) {
                "" => format!("{f} x{n}"),
                name => format!("{name} x{n}"),
            })
            .collect();
        let swz: Vec<String> = self.swizzles.iter().take(5).map(|(s, n)| format!("{s} x{n}")).collect();
        vec![
            format!("srv mapping   {} SRVs ask for a component mapping the view does not apply ({} applied)", self.not_applied, self.applied),
            format!("srv mapping   of {} logged lines: formats {} | swizzles {}", self.lines, fmts.join(", "), swz.join(", ")),
        ]
    }

    pub fn json(&self) -> String {
        let fmts: Vec<String> = self.formats.iter().map(|(f, n)| format!("[{f},{n}]")).collect();
        let swz: Vec<String> = self.swizzles.iter().map(|(s, n)| format!("[\"{s}\",{n}]")).collect();
        format!(
            "{{\"not_applied\":{},\"applied\":{},\"lines\":{},\"formats\":[{}],\"swizzles\":[{}]}}",
            self.not_applied,
            self.applied,
            self.lines,
            fmts.join(","),
            swz.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "\
2026-12-12T07:00:00Z  INFO victory_vulkan::component_mapping: an SRV asks for a component mapping the view does not apply n=1 format=61 dimension=4 mapping=0x1000 swizzle=ComponentMapping { r: R, g: R, b: R, a: ONE }
2026-12-12T07:00:01Z  INFO victory_gpu::other: unrelated n=999
2026-12-12T07:00:02Z  INFO victory_vulkan::component_mapping: an SRV asks for a component mapping the view does not apply n=2 format=61 dimension=4 mapping=0x1000 swizzle=ComponentMapping { r: R, g: R, b: R, a: ONE }
2026-12-12T07:00:03Z  INFO victory_vulkan::component_mapping: an SRV asks for a component mapping the view does not apply n=64 format=83 dimension=4 mapping=0x1a08 swizzle=ComponentMapping { r: G, g: R, b: ZERO, a: IDENTITY }
2026-12-12T07:00:04Z  INFO victory_vulkan::component_mapping: an SRV asks for a component mapping: applied (VICTORY_SRV_SWIZZLE=1) n=1 format=98 mapping=0x1688 swizzle=ComponentMapping { r: B, g: G, b: R, a: A }
";

    #[test]
    fn counts_the_largest_n_and_ranks_formats_and_swizzles() {
        let s = SrvMapping::scan(LOG.lines()).unwrap();
        assert_eq!((s.not_applied, s.applied, s.lines), (64, 1, 4));
        assert_eq!(s.formats[0], (61, 2));
        assert_eq!(s.swizzles[0], ("RRR1".to_owned(), 2));
        assert!(s.swizzles.contains(&("GR0A".to_owned(), 1)), "{:?}", s.swizzles);
        let lines = s.lines();
        assert!(lines[0].starts_with("srv mapping   64 SRVs ask"), "{lines:?}");
        assert!(lines[1].contains("R8_UNORM x2") && lines[1].contains("RRR1 x2"), "{lines:?}");
        assert!(s.json().contains("\"formats\":[[61,2],"), "{}", s.json());
        assert!(SrvMapping::scan("nothing here".lines()).is_none());
    }
}
