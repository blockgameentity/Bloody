//! The barriers around one the elision plan ([`super::elide`]) relies on: entries of one batch do not chain.

use ash::vk::PipelineStageFlags2 as S;

use super::elide::Event;
use super::stages::{ALL_MODELLED, Scope};

/// Plan flag: the entry is left out.
pub(super) const LEFT_OUT: u8 = 1;

/// An entry of the batch around a barrier `k` another one may rely on: its scope if modelled, and its
/// execution scopes; `None` when `e` ends the batch. The recorder's own transitions count for nothing: the
/// title does not rely on them.
fn neighbour(e: &Event) -> Option<(Option<Scope>, S, S)> {
    match *e {
        Event::Dep { src_exec, dst_exec, title: true } => Some((None, src_exec, dst_exec)),
        Event::Global { scope, exec: Some((src, dst)), .. } => Some((scope, src, dst)),
        Event::SameLayoutImage { scope, exec: (src, dst), .. } => Some((Some(scope), src, dst)),
        Event::Global { .. } | Event::Forget(true) => Some((None, ALL_MODELLED, ALL_MODELLED)),
        Event::Edge(_) | Event::Dep { title: false, .. } => Some((None, S::empty(), S::empty())),
        Event::Work(_) | Event::Forget(false) => None,
    }
}

/// The stages in which entries before `k` in its own batch hand earlier work on: a later barrier chains
/// from them and not from `k`, since the entries of one batch do not chain. An entry `k` covers hands
/// on nothing `k` does not.
pub(super) fn batch_before(ev: &[Event], flags: &[u8], k: usize, scope: &Scope) -> S {
    let kept = |i: usize| flags[i] & LEFT_OUT == 0;
    let list = ev[..k].iter().enumerate().rev().map_while(|(i, e)| Some((i, neighbour(e)?)));
    list.filter(|(i, (s, ..))| kept(*i) && !s.is_some_and(|s| scope.covers(&s))).fold(S::empty(), |all, (_, (_, _, dst))| all | dst)
}

/// The stages from which entries after `k` in its own batch take work on: an earlier barrier chains
/// into them and `k` does not.
pub(super) fn batch_after(ev: &[Event], flags: &[u8], k: usize, scope: &Scope) -> S {
    let kept = |i: usize| flags[i] & LEFT_OUT == 0;
    let list = ev.iter().enumerate().skip(k + 1).map_while(|(i, e)| Some((i, neighbour(e)?)));
    list.filter(|(i, (s, ..))| kept(*i) && !s.is_some_and(|s| scope.covers(&s))).fold(S::empty(), |all, (_, (_, src, _))| all | src)
}
