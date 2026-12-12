//! A pipeline as the perf table names it: `compute:<hash>(<name>)` or
//! `mesh:<hash>(<name>)+pixel:<hash>(<name>)`, split into its stages and
//! shortened for one-line scoreboards.

/// One stage of a pipeline label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Comp {
    pub kind: String,
    pub hash: String,
    pub name: String,
}

/// `a:h(n)+b:h2(n2)` -> its stages; a name may hold `+`, `:` or parentheses.
pub fn components(label: &str) -> Vec<Comp> {
    let (mut parts, mut depth, mut cur) = (Vec::new(), 0i32, String::new());
    for c in label.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            '+' if depth == 0 => {
                parts.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    parts.push(cur);
    parts
        .iter()
        .filter_map(|p| {
            let (kind, rest) = p.split_once(':')?;
            let (hash, name) = match rest.split_once('(') {
                Some((h, n)) => (h, n.strip_suffix(')').unwrap_or(n)),
                None => (rest, ""),
            };
            let hash = hash.trim();
            (hash.len() >= 8 && hash.chars().all(|c| c.is_ascii_hexdigit()))
                .then(|| Comp { kind: kind.trim().into(), hash: hash.into(), name: name.into() })
        })
        .collect()
}

/// `3476ab18 smh_sim_1:CS_X`, `0eef6c95+7638ef47 MS_A+PS_B`; the label itself
/// when it names no stage (`(no pipeline bound)`).
pub fn short(label: &str) -> String {
    let comps = components(label);
    if comps.is_empty() {
        return label.to_owned();
    }
    let hashes: Vec<&str> = comps.iter().map(|c| &c.hash[..8]).collect();
    let names: Vec<&str> = comps.iter().map(|c| c.name.as_str()).filter(|n| !n.is_empty()).collect();
    if names.is_empty() { hashes.join("+") } else { format!("{} {}", hashes.join("+"), names.join("+")) }
}

/// The hashes of a label, joined by `+` (how two tables name one pipeline).
pub fn hash_key(label: &str) -> String {
    components(label).iter().map(|c| c.hash.as_str()).collect::<Vec<_>>().join("+")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_and_shortens() {
        let l = "mesh:0eef6c957b18b114(MSNC_VS_BakeDecorations)+pixel:7638ef47ca974229(PS_BakeDecorations_0000)";
        let c = components(l);
        assert_eq!(c.len(), 2);
        assert_eq!((c[0].kind.as_str(), c[1].hash.as_str()), ("mesh", "7638ef47ca974229"));
        assert_eq!(short(l), "0eef6c95+7638ef47 MSNC_VS_BakeDecorations+PS_BakeDecorations_0000");
        assert_eq!(short("compute:3476ab1802095759(smh_sim_1:CS_SolvePerSplineConstraint)"), "3476ab18 smh_sim_1:CS_SolvePerSplineConstraint");
        assert_eq!(short("compute:3476ab1802095759"), "3476ab18");
        assert_eq!(short("(no pipeline bound)"), "(no pipeline bound)");
        assert_eq!(hash_key(l), "0eef6c957b18b114+7638ef47ca974229");
    }
}
