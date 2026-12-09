//! A/B of two runs over the pipelines both have, and the regression gate.

use serde::Serialize;

use super::board::{Row, Totals, index, totals};

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Delta {
    pub pipeline: String,
    pub exec: String,
    pub name: String,
    pub sass_a: u64,
    pub sass_b: u64,
    pub spill_a: u64,
    pub spill_b: u64,
    pub regs_a: u32,
    pub regs_b: u32,
}

impl Delta {
    pub fn sass_delta(&self) -> i64 {
        self.sass_b as i64 - self.sass_a as i64
    }
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Diff {
    pub shared: Vec<Delta>,
    pub only_a: usize,
    pub only_b: usize,
    pub totals_a: Totals,
    pub totals_b: Totals,
}

pub fn diff(a: &[Row], b: &[Row]) -> Diff {
    let (ia, ib) = (index(a), index(b));
    let mut shared = Vec::new();
    for (k, ra) in &ia {
        if let Some(rb) = ib.get(k) {
            shared.push(Delta {
                pipeline: ra.pipeline.clone(),
                exec: ra.exec.clone(),
                name: ra.name.clone(),
                sass_a: ra.sass_bytes,
                sass_b: rb.sass_bytes,
                spill_a: ra.spill_bytes,
                spill_b: rb.spill_bytes,
                regs_a: ra.regs,
                regs_b: rb.regs,
            });
        }
    }
    shared.sort_by(|x, y| (&x.pipeline, &x.exec).cmp(&(&y.pipeline, &y.exec)));
    let by_key = |rows: &[Row], other: &std::collections::HashMap<_, &Row>| {
        rows.iter().filter(|r| !other.contains_key(&r.key())).count()
    };
    let in_shared = |rows: &[Row], other: &std::collections::HashMap<_, &Row>| {
        totals(rows.iter().filter(|r| other.contains_key(&r.key())))
    };
    Diff {
        only_a: by_key(a, &ib),
        only_b: by_key(b, &ia),
        totals_a: in_shared(a, &ib),
        totals_b: in_shared(b, &ia),
        shared,
    }
}

fn pct(a: u64, b: u64) -> f64 {
    match (a, b) {
        (0, 0) => 0.0,
        (0, _) => f64::INFINITY,
        _ => (b as f64 - a as f64) * 100.0 / a as f64,
    }
}

fn pct_s(p: f64) -> String {
    if p.is_infinite() { "new".into() } else { format!("{p:+.1}%") }
}

pub fn render(d: &Diff, top: usize) -> String {
    let (a, b) = (&d.totals_a, &d.totals_b);
    let mut s = format!(
        "{} shared executables ({} only in A, {} only in B)\n\
         SASS   {} -> {} B ({})\n\
         spills {} -> {} B ({}); spilling {} -> {}\n\n",
        d.shared.len(),
        d.only_a,
        d.only_b,
        a.sass_bytes,
        b.sass_bytes,
        pct_s(pct(a.sass_bytes, b.sass_bytes)),
        a.spill_bytes,
        b.spill_bytes,
        pct_s(pct(a.spill_bytes, b.spill_bytes)),
        a.spilling,
        b.spilling,
    );
    let mut v: Vec<&Delta> = d.shared.iter().filter(|x| x.sass_delta() != 0 || x.spill_a != x.spill_b).collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.sass_delta()));
    let line = |x: &Delta| {
        format!(
            "  {:>+8} B  {:>8} -> {:<8} spill {} -> {}  regs {} -> {}  {:<2} {}\n",
            x.sass_delta(),
            x.sass_a,
            x.sass_b,
            x.spill_a,
            x.spill_b,
            x.regs_a,
            x.regs_b,
            x.exec,
            x.pipeline
        )
    };
    s.push_str("biggest regressions:\n");
    v.iter().take(top).filter(|x| x.sass_delta() > 0).for_each(|x| s.push_str(&line(x)));
    s.push_str("biggest improvements:\n");
    v.iter().rev().take(top).filter(|x| x.sass_delta() < 0).for_each(|x| s.push_str(&line(x)));
    s
}

/// Gate failures (empty = pass): total SASS, total spills, and any of the
/// `top_n` largest shared shaders (by new SASS) past `max_regress` percent.
pub fn gate(d: &Diff, max_regress: f64, top_n: usize) -> Vec<String> {
    let mut f = Vec::new();
    let p = pct(d.totals_a.sass_bytes, d.totals_b.sass_bytes);
    if p > max_regress {
        f.push(format!("total SASS {} -> {} B ({})", d.totals_a.sass_bytes, d.totals_b.sass_bytes, pct_s(p)));
    }
    let p = pct(d.totals_a.spill_bytes, d.totals_b.spill_bytes);
    if p > max_regress {
        f.push(format!("total spills {} -> {} B ({})", d.totals_a.spill_bytes, d.totals_b.spill_bytes, pct_s(p)));
    }
    let mut big: Vec<&Delta> = d.shared.iter().collect();
    big.sort_by_key(|x| std::cmp::Reverse(x.sass_b));
    for x in big.into_iter().take(top_n) {
        let ps = pct(x.sass_a, x.sass_b);
        let pp = pct(x.spill_a, x.spill_b);
        if ps > max_regress || pp > max_regress {
            f.push(format!(
                "{} {}: SASS {} -> {} ({}), spill {} -> {}",
                x.exec, x.pipeline, x.sass_a, x.sass_b, pct_s(ps), x.spill_a, x.spill_b
            ));
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(h: &str, sass: u64, spill: u64) -> Row {
        Row {
            pipeline: format!("compute:{h}"),
            exec: "CS".into(),
            hash: h.into(),
            name: String::new(),
            stage: "compute".into(),
            regs: 1,
            sass_bytes: sass,
            spill_bytes: spill,
            spirv_bytes: None,
            compile_ms: None,
            console_bytes: None,
            console_insts: None,
            ratio: None,
            variants: 1,
            reason: String::new(),
        }
    }

    #[test]
    fn diff_covers_the_shared_set_only() {
        let a = [r("x", 100, 0), r("y", 200, 0), r("gone", 5000, 0)];
        let b = [r("x", 150, 0), r("y", 100, 0), r("new", 9000, 0)];
        let d = diff(&a, &b);
        assert_eq!((d.shared.len(), d.only_a, d.only_b), (2, 1, 1));
        assert_eq!((d.totals_a.sass_bytes, d.totals_b.sass_bytes), (300, 250));
        assert!(gate(&d, 5.0, 50).iter().any(|m| m.contains("compute:x")));
        assert!(!gate(&d, 5.0, 50).iter().any(|m| m.contains("total SASS")));
        assert!(gate(&d, 60.0, 50).is_empty());
    }

    #[test]
    fn new_spills_fail_any_threshold_and_equal_runs_pass() {
        let a = [r("x", 100, 0)];
        let b = [r("x", 100, 64)];
        let g = gate(&diff(&a, &b), 1000.0, 50);
        assert_eq!(g.len(), 2); // total spills and the shader itself
        assert!(gate(&diff(&a, &a), 0.0, 50).is_empty());
    }

    #[test]
    fn top_n_limits_the_per_shader_check() {
        let a = [r("big", 1000, 0), r("small", 10, 0)];
        let b = [r("big", 1000, 0), r("small", 100, 0)];
        let d = diff(&a, &b);
        assert!(gate(&d, 50.0, 1).iter().all(|m| !m.contains("small")));
        assert!(gate(&d, 50.0, 2).iter().any(|m| m.contains("small")));
    }
}
