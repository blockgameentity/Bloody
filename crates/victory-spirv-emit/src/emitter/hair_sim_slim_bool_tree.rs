//! Dominance-checked boolean mask emission and chain-matching helpers for
//! [`super::bool_opt`].

use std::collections::HashMap;

use super::bool_opt::BExpr;
use super::ir::{Cfg, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_SELECT, enc};

#[inline]
pub(super) fn ord2(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

pub(super) fn place_mask_blk(
    cfg: &Cfg,
    def_blk: &HashMap<u32, usize>,
    use_blk: usize,
    args: &[u32],
) -> usize {
    let mut best: Option<usize> = None;
    for &a in args {
        if let Some(&db) = def_blk.get(&a) {
            best = Some(match best {
                None => db,
                Some(b) => {
                    if cfg.dominates(db, b) {
                        b
                    } else if cfg.dominates(b, db) {
                        db
                    } else {
                        cfg.common_dom(b, db).unwrap_or(use_blk)
                    }
                }
            });
        }
    }
    match best {
        Some(b) if cfg.dominates(b, use_blk) => b,
        _ => use_blk,
    }
}

pub(super) fn find_dom_id<K: Eq + std::hash::Hash>(
    map: &HashMap<K, Vec<u32>>,
    key: &K,
    cfg: &Cfg,
    def_blk: &HashMap<u32, usize>,
    use_blk: usize,
    use_ii: usize,
    def_pos: &HashMap<u32, (usize, usize)>,
) -> Option<u32> {
    let ids = map.get(key)?;
    for &id in ids {
        let Some(&db) = def_blk.get(&id) else {
            return Some(id);
        };
        if db != use_blk {
            if cfg.dominates(db, use_blk) {
                return Some(id);
            }
        } else if let Some(&(pb, pi)) = def_pos.get(&id)
            && pb == use_blk
            && pi < use_ii
        {
            return Some(id);
        }
    }
    None
}

pub(super) struct EmitCtx<'a> {
    pub(super) bool_ty: u32,
    pub(super) defs: &'a HashMap<u32, BExpr>,
    pub(super) cfg: &'a Cfg,
    pub(super) next_id: &'a mut u32,
    pub(super) existing_not: HashMap<u32, Vec<u32>>,
    pub(super) existing_and: HashMap<(u32, u32), Vec<u32>>,
    pub(super) existing_or: HashMap<(u32, u32), Vec<u32>>,
    pub(super) existing_sel: HashMap<(u32, u32, u32), Vec<u32>>,
    pub(super) def_blk: HashMap<u32, usize>,
    pub(super) def_pos: HashMap<u32, (usize, usize)>,
}

impl EmitCtx<'_> {
    fn record(
        def_blk: &mut HashMap<u32, usize>,
        def_pos: &mut HashMap<u32, (usize, usize)>,
        id: u32,
        place_blk: usize,
        use_blk: usize,
        use_ii: usize,
    ) {
        def_blk.insert(id, place_blk);
        if place_blk == use_blk {
            def_pos.insert(id, (use_blk, use_ii.saturating_sub(1)));
        }
    }

    pub(super) fn emit_not(
        &mut self,
        a: u32,
        place_blk: usize,
        use_blk: usize,
        use_ii: usize,
        out: &mut Vec<Vec<u32>>,
    ) -> u32 {
        if let Some(BExpr::Not(inner)) = self.defs.get(&a).copied()
            && self.def_blk.get(&inner).is_none_or(|&db| {
                (db != use_blk && self.cfg.dominates(db, use_blk))
                    || (db == use_blk
                        && self.def_pos.get(&inner).is_some_and(|&(_, pi)| pi < use_ii))
            })
        {
            return inner;
        }
        if let Some(id) = find_dom_id(
            &self.existing_not,
            &a,
            self.cfg,
            &self.def_blk,
            use_blk,
            use_ii,
            &self.def_pos,
        ) {
            return id;
        }
        let id = *self.next_id;
        *self.next_id += 1;
        out.push(enc(OP_LOGICAL_NOT, &[self.bool_ty, id, a]));
        self.existing_not.entry(a).or_default().push(id);
        Self::record(&mut self.def_blk, &mut self.def_pos, id, place_blk, use_blk, use_ii);
        id
    }

    pub(super) fn emit_and(
        &mut self,
        a: u32,
        b: u32,
        place_blk: usize,
        use_blk: usize,
        use_ii: usize,
        out: &mut Vec<Vec<u32>>,
    ) -> u32 {
        if a == b {
            return a;
        }
        let key = ord2(a, b);
        if let Some(id) = find_dom_id(
            &self.existing_and,
            &key,
            self.cfg,
            &self.def_blk,
            use_blk,
            use_ii,
            &self.def_pos,
        ) {
            return id;
        }
        let id = *self.next_id;
        *self.next_id += 1;
        out.push(enc(OP_LOGICAL_AND, &[self.bool_ty, id, a, b]));
        self.existing_and.entry(key).or_default().push(id);
        Self::record(&mut self.def_blk, &mut self.def_pos, id, place_blk, use_blk, use_ii);
        id
    }

    pub(super) fn emit_or(
        &mut self,
        a: u32,
        b: u32,
        place_blk: usize,
        use_blk: usize,
        use_ii: usize,
        out: &mut Vec<Vec<u32>>,
    ) -> u32 {
        if a == b {
            return a;
        }
        let key = ord2(a, b);
        if let Some(id) = find_dom_id(
            &self.existing_or,
            &key,
            self.cfg,
            &self.def_blk,
            use_blk,
            use_ii,
            &self.def_pos,
        ) {
            return id;
        }
        let id = *self.next_id;
        *self.next_id += 1;
        out.push(enc(OP_LOGICAL_OR, &[self.bool_ty, id, a, b]));
        self.existing_or.entry(key).or_default().push(id);
        Self::record(&mut self.def_blk, &mut self.def_pos, id, place_blk, use_blk, use_ii);
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_sel(
        &mut self,
        c: u32,
        t: u32,
        f: u32,
        place_blk: usize,
        use_blk: usize,
        use_ii: usize,
        out: &mut Vec<Vec<u32>>,
    ) -> u32 {
        if t == f {
            return t;
        }
        let key = (c, t, f);
        if let Some(id) = find_dom_id(
            &self.existing_sel,
            &key,
            self.cfg,
            &self.def_blk,
            use_blk,
            use_ii,
            &self.def_pos,
        ) {
            return id;
        }
        let id = *self.next_id;
        *self.next_id += 1;
        out.push(enc(OP_SELECT, &[self.bool_ty, id, c, t, f]));
        self.existing_sel.entry(key).or_default().push(id);
        Self::record(&mut self.def_blk, &mut self.def_pos, id, place_blk, use_blk, use_ii);
        id
    }
}

/// Matches a chain of layers of the form:
/// - `Select(c, x, Or(m, x))` -> `(true, x, (c, m, 0))`
/// - `Select(c, Or(m2, x), Or(m1, x))` -> `(true, x, (c, m1, m2))`
/// - `Select(c, x, And(m, x))` -> `(false, x, (c, m, u32::MAX))`
/// - `Select(c, And(m2, x), And(m1, x))` -> `(false, x, (c, m1, m2))`
///
/// Returns `(kind_or, innermost_leaf, layers_inner_to_outer)`.
pub(super) type MaskChain = (bool, u32, Vec<(u32, u32, u32)>);

pub(super) fn match_mask_chain(
    root: u32,
    defs: &HashMap<u32, BExpr>,
) -> Option<MaskChain> {
    let mut cur = root;
    let mut kind_or: Option<bool> = None;
    let mut layers: Vec<(u32, u32, u32)> = Vec::new();
    for _ in 0..8 {
        let Some(BExpr::Sel(c, t, fv)) = defs.get(&cur).copied() else {
            break;
        };
        let Some((is_or, next_x, layer)) = match_one_layer(defs, c, t, fv) else {
            break;
        };
        if let Some(k) = kind_or
            && k != is_or
        {
            break;
        }
        kind_or = Some(is_or);
        layers.push(layer);
        cur = next_x;
    }
    let is_or = kind_or?;
    if layers.is_empty() {
        return None;
    }
    layers.reverse();
    Some((is_or, cur, layers))
}

fn match_one_layer(
    defs: &HashMap<u32, BExpr>,
    c: u32,
    t: u32,
    fv: u32,
) -> Option<(bool, u32, (u32, u32, u32))> {
    let or_other = |id: u32, x: u32| -> Option<u32> {
        match defs.get(&id).copied()? {
            BExpr::Or(a, b) if a == x => Some(b),
            BExpr::Or(a, b) if b == x => Some(a),
            _ => None,
        }
    };
    let and_other = |id: u32, x: u32| -> Option<u32> {
        match defs.get(&id).copied()? {
            BExpr::And(a, b) if a == x => Some(b),
            BExpr::And(a, b) if b == x => Some(a),
            _ => None,
        }
    };
    if let (Some(BExpr::Or(ta, tb)), Some(BExpr::Or(fa, fb))) =
        (defs.get(&t).copied(), defs.get(&fv).copied())
    {
        for x in [ta, tb] {
            if x == fa || x == fb {
                let m2 = if ta == x { tb } else { ta };
                let m1 = if fa == x { fb } else { fa };
                return Some((true, x, (c, m1, m2)));
            }
        }
    }
    if let (Some(BExpr::And(ta, tb)), Some(BExpr::And(fa, fb))) =
        (defs.get(&t).copied(), defs.get(&fv).copied())
    {
        for x in [ta, tb] {
            if x == fa || x == fb {
                let m2 = if ta == x { tb } else { ta };
                let m1 = if fa == x { fb } else { fa };
                return Some((false, x, (c, m1, m2)));
            }
        }
    }
    if let Some(m1) = or_other(fv, t) {
        return Some((true, t, (c, m1, 0)));
    }
    if let Some(m2) = or_other(t, fv) {
        return Some((true, fv, (c, 0, m2)));
    }
    if let Some(m1) = and_other(fv, t) {
        return Some((false, t, (c, m1, u32::MAX)));
    }
    if let Some(m2) = and_other(t, fv) {
        return Some((false, fv, (c, u32::MAX, m2)));
    }
    None
}
