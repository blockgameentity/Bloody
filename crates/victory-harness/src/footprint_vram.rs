//! The `VRAM by allocation` lines of the `footprint` section: every live `vkAllocateMemory` by the source
//! file that made it (`victory_vulkan::vram_ledger`), and what the driver holds beyond them.

const GIB: f64 = (1u64 << 30) as f64;
/// Owners under this are summed in one row.
const SMALL: u64 = 16 << 20;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Allocations {
    /// `(owner, bytes, allocations)` in VRAM, the largest first.
    pub owners: Vec<(String, u64, u64)>,
    /// The same in host memory the driver allocated for us.
    pub host: Vec<(String, u64, u64)>,
    /// Host pages imported: the title's own, held once.
    pub imported: u64,
}

fn owners(fields: &[(String, u64)], prefix: &str) -> Vec<(String, u64, u64)> {
    let value = |name: &str| fields.iter().find(|(n, _)| n == name).map_or(0, |(_, v)| *v);
    let mut out: Vec<_> = fields
        .iter()
        .filter_map(|(n, bytes)| {
            let owner = n.strip_prefix(prefix)?.strip_suffix(".bytes")?;
            (owner != "total").then(|| (owner.to_owned(), *bytes, value(&format!("{prefix}{owner}.n"))))
        })
        .collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

fn sum(owners: &[(String, u64, u64)]) -> (u64, u64) {
    owners.iter().fold((0, 0), |(b, n), o| (b + o.1, n + o.2))
}

fn rows(owners: &[(String, u64, u64)]) -> Vec<String> {
    let (large, small): (Vec<_>, Vec<_>) = owners.iter().cloned().partition(|o| o.1 >= SMALL);
    let mut out: Vec<String> =
        large.iter().map(|(name, b, n)| format!("  {:5.2} GiB {name} ({n})", *b as f64 / GIB)).collect();
    if !small.is_empty() {
        let (bytes, n) = sum(&small);
        out.push(format!("  {:5.2} GiB {} owners under 16 MiB ({n})", bytes as f64 / GIB, small.len()));
    }
    out
}

impl Allocations {
    /// From the counters whose names start with `sample` (`smaps.t<N>.`).
    pub fn from_fields(fields: &[(String, u64)], sample: &str) -> Option<Allocations> {
        let vram = owners(fields, &format!("{sample}vram_alloc."));
        let host = owners(fields, &format!("{sample}vk_host."));
        let imported = sum(&owners(fields, &format!("{sample}vk_import."))).0;
        (!vram.is_empty() || !host.is_empty()).then_some(Allocations { owners: vram, host, imported })
    }

    /// `usage` is the driver's own VRAM figure at the same sample, 0 when it gave none.
    pub fn lines(&self, at_s: u64, usage: u64) -> Vec<String> {
        let (bytes, n) = sum(&self.owners);
        let beyond = if usage == 0 {
            "no driver figure to compare".to_owned()
        } else {
            format!(
                "driver figure {:.2} GiB, so {:+.2} GiB is not ours by name (pipeline code, driver scratch)",
                usage as f64 / GIB,
                (usage as f64 - bytes as f64) / GIB
            )
        };
        let mut out =
            vec![format!("footprint     VRAM by allocation at {at_s} s: {:.2} GiB in {n}; {beyond}", bytes as f64 / GIB)];
        out.extend(rows(&self.owners));
        let (bytes, n) = sum(&self.host);
        out.push(format!(
            "footprint     Vulkan memory in host RAM: {:.2} GiB in {n}, beside {:.2} GiB of imported pages (not added)",
            bytes as f64 / GIB,
            self.imported as f64 / GIB
        ));
        out.extend(rows(&self.host));
        out
    }

    pub fn json(&self) -> String {
        let list = |owners: &[(String, u64, u64)]| {
            let cells: Vec<String> = owners
                .iter()
                .map(|(name, b, n)| format!("{}:[{b},{n}]", crate::report::json_quoted(name)))
                .collect();
            format!("{{{}}}", cells.join(","))
        };
        format!("{{\"vram\":{},\"host\":{},\"imported\":{}}}", list(&self.owners), list(&self.host), self.imported)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields() -> Vec<(String, u64)> {
        [
            ("smaps.t60.vram_alloc.image_block.bytes", 1),
            ("smaps.t90.vram_alloc.image_block.bytes", 6 << 30),
            ("smaps.t90.vram_alloc.image_block.n", 24),
            ("smaps.t90.vram_alloc.sparse_window_slabs_copy.bytes", 2 << 30),
            ("smaps.t90.vram_alloc.sparse_window_slabs_copy.n", 256),
            ("smaps.t90.vram_alloc.pipeline.bytes", 1 << 20),
            ("smaps.t90.vram_alloc.pipeline.n", 1),
            ("smaps.t90.vram_alloc.total.bytes", (8 << 30) + (1 << 20)),
            ("smaps.t90.vram_alloc.total.n", 281),
            ("smaps.t90.vk_host.staging.bytes", 128 << 20),
            ("smaps.t90.vk_host.staging.n", 1),
            ("smaps.t90.vk_import.mirror.bytes", 10 << 30),
            ("smaps.t90.vk_import.mirror.n", 40),
            ("smaps.t90.usage_device_bytes", 9 << 30),
            ("smaps.t90.pss_kb", 1024),
        ]
        .into_iter()
        .map(|(n, v)| (n.to_owned(), v))
        .collect()
    }

    #[test]
    fn the_owners_of_the_latest_sample_and_the_rest_are_named() {
        let f = crate::footprint::Footprint::from_fields(&fields()).unwrap();
        let a = f.allocations.as_ref().unwrap();
        assert_eq!(a.owners[0], ("image_block".to_owned(), 6 << 30, 24));
        assert_eq!(a.owners.len(), 3, "the total is no owner");
        let text = f.lines().join("\n");
        for want in [
            "VRAM by allocation at 90 s: 8.00 GiB in 281; driver figure 9.00 GiB, so +1.00 GiB is not ours",
            " 6.00 GiB image_block (24)",
            " 2.00 GiB sparse_window_slabs_copy (256)",
            "1 owners under 16 MiB (1)",
            "Vulkan memory in host RAM: 0.12 GiB in 1, beside 10.00 GiB of imported pages",
        ] {
            assert!(text.contains(want), "{want}\n{text}");
        }
        assert!(f.json().contains("\"vram_alloc\":{\"vram\":{\"image_block\":[6442450944,24],"), "{}", f.json());
    }

    #[test]
    fn a_run_from_before_the_ledger_prints_nothing_new() {
        let old: Vec<_> = fields().into_iter().filter(|(n, _)| !n.contains("vram_alloc") && !n.contains("vk_")).collect();
        let f = crate::footprint::Footprint::from_fields(&old).unwrap();
        assert!(f.allocations.is_none() && f.json().contains("\"vram_alloc\":null"));
        assert!(!f.lines().join("\n").contains("by allocation"));
    }
}
