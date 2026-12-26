//! The list-record hooks on the path, one row a hook and one a part: `perf crit     job hook ...`.
//!
//! A hook family's name is `list_record.<hook>`, and a part of it (or, under `other`, a method) is
//! `list_record.<hook>.<name>` (`victory_core::critpath::event::OWN_FAMILIES`). A recording from before the
//! names had parts gives the same rows without them. `table_stamp`, `table_fill` and
//! `descriptor.*` have rows of their own beside them.

use std::collections::{BTreeMap, HashMap};

use super::Analysis;
use super::walk::Cat;

fn ms(ns: f64) -> f64 {
    ns / 1e6
}

/// `list_record.<hook>` of a hook family's name, `descriptor` of the descriptor calls (any other name is its own group).
pub(super) fn hook_group(name: &str) -> &str {
    if name.starts_with("descriptor.") {
        return "descriptor";
    }
    if !name.starts_with("list_record.") {
        return name;
    }
    match name.match_indices('.').nth(1) {
        Some((at, _)) => &name[..at],
        None => name,
    }
}

#[derive(Default, Clone, Copy)]
struct Row {
    ns: f64,
    calls: f64,
}

impl Row {
    fn text(self, n: f64) -> String {
        let calls = self.calls / n;
        let ns = ms(self.ns / n);
        if calls < 0.5 { format!("{ns:.2}") } else { format!("{ns:.2} ({calls:.0} calls, {:.2} us each)", self.ns / self.calls / 1e3) }
    }
}

impl Analysis {
    /// Per role with record hooks on the path: each hook's ms/frame there, then its parts (`rest` = what no
    /// part names) or, for `other`, its methods. Calls are the calls that fell on the path.
    pub(super) fn hook_lines(&self, n: usize) -> Vec<String> {
        let n = n.max(1) as f64;
        // role -> group -> family -> row.
        let mut roles: HashMap<&str, BTreeMap<String, BTreeMap<String, Row>>> = HashMap::new();
        for f in &self.frames {
            let ns = f.by.iter().filter_map(|(&(th, cat), &ns)| if let Cat::Hook(fam) = cat { Some((th, fam, ns as f64, 0.0)) } else { None });
            let calls = f.hook_calls.iter().map(|(&(th, fam), &c)| (th, fam, 0.0, c));
            for (th, fam, ns, calls) in ns.chain(calls) {
                let name = self.family(fam);
                if !name.starts_with("list_record") && !name.starts_with("descriptor.") && !matches!(name.as_str(), "table_stamp" | "table_fill") {
                    continue;
                }
                let group = hook_group(&name).to_owned();
                let row = roles.entry(self.role(th)).or_default().entry(group).or_default().entry(name).or_default();
                row.ns += ns;
                row.calls += calls;
            }
        }
        let total = |m: &BTreeMap<String, Row>| m.values().map(|r| r.ns).sum::<f64>();
        let role_total = |g: &BTreeMap<String, BTreeMap<String, Row>>| g.values().map(total).sum::<f64>();
        let mut roles: Vec<_> = roles.into_iter().filter(|(_, g)| ms(role_total(g) / n) >= 0.05).collect();
        roles.sort_by(|a, b| role_total(&b.1).total_cmp(&role_total(&a.1)).then_with(|| a.0.cmp(b.0)));
        let mut out = Vec::new();
        for (role, groups) in roles {
            let mut groups: Vec<_> = groups.into_iter().collect();
            groups.sort_by(|a, b| total(&b.1).total_cmp(&total(&a.1)).then_with(|| a.0.cmp(&b.0)));
            for (group, mut members) in groups {
                let own = members.remove(&group);
                // The hook's own family counts its calls; `other` has one family a method, so theirs add up.
                let calls = own.map_or_else(|| members.values().map(|r| r.calls).sum(), |r| r.calls);
                let ns = total(&members) + own.map_or(0.0, |r| r.ns);
                out.push(format!("perf crit     {role} hook {group} {}", Row { ns, calls }.text(n)));
                if members.is_empty() {
                    continue;
                }
                let mut members: Vec<_> = members.into_iter().collect();
                members.extend(own.map(|r| (format!("{group} (rest)"), Row { ns: r.ns, calls: 0.0 })));
                members.sort_by(|a, b| b.1.ns.total_cmp(&a.1.ns).then_with(|| a.0.cmp(&b.0)));
                out.extend(members.iter().filter(|(_, r)| ms(r.ns / n) >= 0.005).map(|(name, r)| format!("perf crit     {role} hook   {name} {}", r.text(n))));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::hook_group;

    #[test]
    fn a_family_goes_to_the_row_of_its_hook() {
        for (name, group) in [
            ("list_record.barrier", "list_record.barrier"),
            ("list_record.other.dynamic_state", "list_record.other"),
            ("descriptor.create", "descriptor"),
            ("descriptor.copy", "descriptor"),
            ("table_fill", "table_fill"),
            ("table_stamp", "table_stamp"),
        ] {
            assert_eq!(hook_group(name), group);
        }
    }
}
