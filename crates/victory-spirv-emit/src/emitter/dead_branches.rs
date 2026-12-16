//! Removing unused guarded reads can leave thousands of empty selections.
//! Fold only direct arms and private, unconditional jumps to the same merge.
//! Inline a private join only when no other instruction needs its label.
use victory_spirv::parse::parse;

pub(super) fn fold(bytes: &[u8]) -> Option<Vec<u8>> {
    let code = parse(bytes)?;
    let bound = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let mut label = vec![usize::MAX; bound];
    let mut refs = vec![0u8; bound];
    let mut block = 0;
    for (k, i) in code.iter().enumerate() {
        let o = i.operands();
        // Never move a loop header into the preceding block.
        if i.op == 246 {
            refs[block] = u8::MAX;
        }
        let targets = match i.op {
            245 => &o[2..], // Phi incoming pairs include predecessor labels
            248 => {
                block = o[0] as usize;
                label[block] = k;
                continue;
            }
            249 => &o[..1],          // Branch
            250 => &o[1..3],         // BranchConditional
            251 => &o[1..],          // Switch: overcount literal words conservatively
            246 => &o[..2],          // LoopMerge and continue
            247 | 5 | 71 => &o[..1], // SelectionMerge, Name, Decorate
            _ => continue,
        };
        for &id in targets {
            if let Some(count) = refs.get_mut(id as usize) {
                *count = count.saturating_add(1);
            }
        }
    }
    let mut skip = vec![false; code.len()];
    let mut changed = false;
    for (k, i) in code.iter().enumerate() {
        if i.op != 247 || code[k + 1].op != 250 {
            continue;
        }
        let merge = i.operands()[0];
        let dest = *label.get(merge as usize)?;
        // A phi can distinguish the incoming edges even when neither arm
        // computes anything. Only accept the emitter's plain block prologue.
        if dest == usize::MAX || matches!(code[dest + 1].op, 245 | 8 | 317) {
            continue;
        }
        let arms = &code[k + 1].operands()[1..3];
        let empty = |id: u32| {
            let at = label[id as usize];
            id == merge
                || (refs[id as usize] == 1
                    && at != usize::MAX
                    && code[at + 1].op == 249
                    && code[at + 1].operands()[0] == merge)
        };
        if !arms.iter().copied().all(empty) {
            continue;
        }
        for &id in arms {
            if id != merge {
                let at = label[id as usize];
                skip[at..at + 2].fill(true);
            }
        }
        // The selection and its two paths account for three references.
        // After deleting at most two private arms, the join must be next.
        if refs[merge as usize] == 3
            && (k + 2..=k + 6).contains(&dest)
            && skip[k + 2..dest].iter().all(|&removed| removed)
        {
            skip[k] = true;
            skip[dest] = true;
        }
        skip[k + 1] = true;
        changed = true;
    }
    let mut redirects = Vec::new();
    for (k, i) in code.iter().enumerate() {
        if skip[k] {
            continue;
        }
        // Bypass a private empty arm. Keep a distinct predecessor for
        // Phi nodes and never collapse the conditional to two equal edges.
        if i.op != 250 || k == 0 || code[k - 1].op != 247 {
            continue;
        }
        let arms = &i.operands()[1..3];
        let mut targets = [arms[0], arms[1]];
        for n in 0..2 {
            let id = arms[n] as usize;
            let at = label[id];
            if refs[id] != 1 || at == usize::MAX || code[at + 1].op != 249 {
                continue;
            }
            let to = code[at + 1].operands()[0];
            let dest = label[to as usize];
            if dest == usize::MAX || to == targets[1 - n]
                || matches!(code[dest + 1].op, 245 | 8 | 317)
            {
                continue;
            }
            targets[n] = to;
            skip[at..at + 2].fill(true);
        }
        if targets != arms {
            redirects.push((k, targets));
            changed = true;
        }
    }
    // Fuse a branch to the following block when the label belongs to
    // this edge alone. LoopMerge must stay paired with its terminator.
    // A Phi anywhere naming the block also counts as a reference above.
    for (k, i) in code.iter().enumerate() {
        if skip[k] {
            continue;
        }
        if i.op == 249 && k > 0 && code[k - 1].op != 246 {
            let id = i.operands()[0] as usize;
            if refs[id] == 1 && label[id] == k + 1
                && !matches!(code[k + 2].op, 245 | 8 | 317)
            {
                skip[k..k + 2].fill(true);
                changed = true;
            }
        }
    }
    if !changed {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&bytes[..20]);
    let mut redirects = redirects.into_iter().peekable();
    let mut offset = 20;
    for (k, i) in code.iter().enumerate() {
        let end = offset + i.word_count() as usize * 4;
        if i.op == 247 && !skip[k] && skip[k + 1] {
            out.extend_from_slice(&((2u32 << 16) | 249).to_le_bytes());
            out.extend_from_slice(&i.operands()[0].to_le_bytes());
        } else if redirects.peek().is_some_and(|&(at, _)| at == k) {
            let (_, [yes, no]) = redirects.next().unwrap();
            out.extend_from_slice(&bytes[offset..offset + 8]);
            out.extend_from_slice(&yes.to_le_bytes());
            out.extend_from_slice(&no.to_le_bytes());
            out.extend_from_slice(&bytes[offset + 16..end]);
        } else if !skip[k] {
            out.extend_from_slice(&bytes[offset..end]);
        }
        offset = end;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal instruction streams for the local rewrite, with a header,
    // a conditional arm and a join. Structural validation of the complete
    // module still runs in the translation driver.
    fn fragment(arm: &[u32], join: &[u32], prefix: &[u32]) -> Vec<u8> {
        let mut words = vec![victory_spirv::MAGIC, victory_spirv::VERSION, 0, 20, 0];
        words.extend_from_slice(prefix);
        words.extend([0x200f8, 1, 0x300f7, 3, 0, 0x400fa, 4, 2, 3, 0x200f8, 2]);
        words.extend_from_slice(arm);
        words.extend([0x200f9, 3, 0x200f8, 3]);
        words.extend_from_slice(join);
        words.push(0x100fd);
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn folds_only_empty_private_arms() {
        let out = fold(&fragment(&[], &[], &[])).unwrap();
        let code = parse(&out).unwrap();
        assert_eq!(
            code.iter().map(|i| i.op).collect::<Vec<_>>(),
            [248, 253]
        );
        for extra in [
            &[0x200f9, 3][..],          // Another predecessor
            &[0x500f5, 6, 7, 8, 3][..], // Phi parent
            &[0x400f6, 8, 3, 0][..],    // Continue target
        ] {
            let out = fold(&fragment(&[], &[], extra)).unwrap();
            let code = parse(&out).unwrap();
            assert_eq!(code[2].op, 249);
            assert_eq!(code[2].operands(), &[3]);
            assert_eq!(code[3].op, 248);
        }
        assert!(fold(&fragment(&[0x3003e, 6, 7], &[], &[])).is_none()); // Store
        assert!(fold(&fragment(&[], &[0x700f5, 6, 7, 8, 1, 9, 2], &[])).is_none()); // Phi
        assert!(fold(&fragment(&[], &[], &[0x200f9, 2])).is_none()); // Shared
        assert!(fold(&fragment(&[], &[], &[0x400f6, 8, 2, 0])).is_none()); // Continue
    }

    fn module(body: &[u32]) -> Vec<u8> {
        [victory_spirv::MAGIC, victory_spirv::VERSION, 0, 20, 0]
            .into_iter()
            .chain(body.iter().copied())
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    #[test]
    fn fuses_private_fallthrough_only() {
        let start = [0x200f8, 1, 0x200f9, 2, 0x200f8, 2];
        let simple = module(&[&start[..], &[0x3003e, 6, 7, 0x100fd]].concat());
        assert_eq!(fold(&simple).unwrap(), module(&[0x200f8, 1, 0x3003e, 6, 7, 0x100fd]));
        for tail in [
            &[0x500f5, 6, 7, 8, 1, 0x100fd][..], // Starts with Phi
            &[0x400f6, 8, 9, 0, 0x200f9, 4][..], // Loop header
            &[0x200f9, 4, 0x200f8, 4, 0x500f5, 6, 7, 8, 2, 0x100fd][..], // Phi parent
        ] {
            assert!(fold(&module(&[&start[..], tail].concat())).is_none());
        }
    }

    #[test]
    fn bypasses_only_the_empty_arm_and_keeps_weights() {
        let mut words = vec![
            0x200f8, 1, 0x300f7, 5, 0, 0x600fa, 6, 2, 3, 10, 20,
            0x200f8, 2, 0x200f9, 5,
            0x200f8, 3, 0x3003e, 7, 8, 0x200f9, 5, 0x200f8, 5, 0x100fd,
        ];
        let out = fold(&module(&words)).unwrap();
        let code = parse(&out).unwrap();
        assert_eq!(code[2].operands(), &[6, 5, 3, 10, 20]);
        assert_eq!(code[3].operands(), &[3]);
        assert_eq!(code[4].op, 62);
        words.pop();
        words.extend([0x700f5, 6, 7, 8, 2, 9, 3, 0x100fd]);
        assert!(fold(&module(&words)).is_none());
    }
}
