//! GPU clocks during a run (`footprint     GPU clocks ...` in `report.txt`).
//!
//! w131 compared per-bind GPU times between sides of a live A/B on a loaded, CPU-bound machine: `SLOT_WITNESS=0`
//! (a CPU stamping switch) moved GPU ms/frame by +27 %, as far as the VRAM-tiles side did. Nothing in a report said
//! whether the card ran at the same clock in both. The 1 Hz VRAM sampler (`vram_proc`) now asks `nvidia-smi
//! --query-gpu=clocks.sm,clocks.max.sm,clocks.mem,pstate,utilization.gpu` every other tick (same guarded helper,
//! same halt on card trouble; `SOAK_GPU_CLOCKS=0` = off) and this module turns the samples into one line: the SM
//! clock's median, minimum and share of samples below 80 % of the maximum, the same for samples taken while the card
//! was busy (>= 30 % utilisation), and the pstates seen. Two sides whose busy-sample medians differ by more than
//! ~10 % measured the clock, not the change.

/// One `nvidia-smi` row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub sm: u32,
    pub max_sm: u32,
    pub mem: u32,
    pub pstate: String,
    pub util: u32,
}

/// Whether the sampling is on (default on; `SOAK_GPU_CLOCKS=0` off).
pub fn enabled() -> bool {
    !std::env::var_os("SOAK_GPU_CLOCKS").is_some_and(|v| v == "0")
}

/// The query's arguments.
pub const ARGS: [&str; 2] = [
    "--query-gpu=clocks.sm,clocks.max.sm,clocks.mem,pstate,utilization.gpu",
    "--format=csv,noheader,nounits",
];

/// Parses one csv row (`2520, 3105, 10501, P0, 45`); `None` for `[N/A]` or a short row.
pub fn parse(line: &str) -> Option<Sample> {
    let mut f = line.split(',').map(str::trim);
    let (sm, max_sm, mem) = (f.next()?.parse().ok()?, f.next()?.parse().ok()?, f.next()?.parse().ok()?);
    let pstate = f.next()?.to_owned();
    let util = f.next()?.parse().ok()?;
    Some(Sample { sm, max_sm, mem, pstate, util })
}

/// The first card's row of `nvidia-smi`'s answer.
pub fn first(text: &str) -> Option<Sample> {
    text.lines().find_map(parse)
}

fn median(v: &mut [u32]) -> u32 {
    v.sort_unstable();
    v.get(v.len() / 2).copied().unwrap_or(0)
}

/// SM clock summary of a set of samples: `median / min MHz, N % of M below 80 % of max`.
fn clock_of(samples: &[&Sample]) -> Option<String> {
    let first = samples.first()?;
    let mut sm: Vec<u32> = samples.iter().map(|s| s.sm).collect();
    let min = *sm.iter().min()?;
    let low = samples.iter().filter(|s| u64::from(s.sm) * 5 < u64::from(s.max_sm.max(first.max_sm)) * 4).count();
    Some(format!("{} MHz median, {} min, {} of {} samples below 80 % of max {}", median(&mut sm), min, low, samples.len(), first.max_sm))
}

/// The report line, or `None` without samples.
pub fn line(samples: &[Sample]) -> Option<String> {
    let all: Vec<&Sample> = samples.iter().collect();
    let busy: Vec<&Sample> = samples.iter().filter(|s| s.util >= 30).collect();
    let mut pstates: Vec<(&str, usize)> = Vec::new();
    for s in samples {
        match pstates.iter_mut().find(|p| p.0 == s.pstate) {
            Some(p) => p.1 += 1,
            None => pstates.push((&s.pstate, 1)),
        }
    }
    let mem = {
        let mut m: Vec<u32> = samples.iter().map(|s| s.mem).collect();
        median(&mut m)
    };
    Some(format!(
        "footprint     GPU clocks (nvidia-smi, every 2 s): SM {} · busy samples (>= 30 % util): {} · mem {} MHz median · pstates {}",
        clock_of(&all)?,
        clock_of(&busy).unwrap_or_else(|| "none".to_owned()),
        mem,
        pstates.iter().map(|(p, n)| format!("{p} x{n}")).collect::<Vec<_>>().join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(sm: u32, util: u32, pstate: &str) -> Sample {
        Sample { sm, max_sm: 3105, mem: 10501, pstate: pstate.to_owned(), util }
    }

    #[test]
    fn a_csv_row_parses_and_a_na_row_does_not() {
        assert_eq!(parse("2520, 3105, 10501, P0, 45"), Some(s(2520, 45, "P0")));
        assert_eq!(first("[N/A], [N/A], [N/A], P8, 0\n2100, 3105, 10501, P2, 3\n"), Some(s(2100, 3, "P2")));
        assert_eq!(parse("2520, 3105"), None);
    }

    #[test]
    fn the_line_separates_busy_samples_from_idle_ones_and_counts_low_clocks() {
        let samples = [s(3000, 90, "P0"), s(3000, 80, "P0"), s(2000, 50, "P2"), s(210, 0, "P8"), s(210, 0, "P8")];
        let line = line(&samples).unwrap();
        assert!(line.contains("SM 2000 MHz median, 210 min, 3 of 5 samples below 80 % of max 3105"), "{line}");
        assert!(line.contains("busy samples (>= 30 % util): 3000 MHz median, 2000 min, 1 of 3"), "{line}");
        assert!(line.contains("P0 x2, P2 x1, P8 x2"), "{line}");
        assert_eq!(super::line(&[]), None);
    }

    #[test]
    fn sampling_is_on_unless_switched_off() {
        // The default (variable unset in the test environment) is on.
        if std::env::var_os("SOAK_GPU_CLOCKS").is_none() {
            assert!(enabled());
        }
    }
}
