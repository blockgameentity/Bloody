//! Texture-backed release (`VICTORY_DEVMEM_RELEASE_TEX=1`): the VRAM image already holds a texture's
//! texels, so its title pages need no arena slot. The pages are protected, excluded from imports,
//! unpinned and punched like a buffer's; a CPU touch makes the host rebuild the console-tiled bytes
//! from the image (`Host::restore_texture`: a retile) into the fresh pages. The whole texture comes
//! home on one fault (a retile walks whole mips). The caller proves before offering a texture that its
//! pages are reproducible (`devmem::retile::TexPlan::verify_exact`).

use super::*;

pub(super) enum TexState {
    /// Protected and excluded; waiting for the GPU mark and the unpin.
    Pending { mark: Mark, tick: u64, tries: u32 },
    /// Pages punched: the image is the only copy.
    Released,
    /// The image could not be read: stays PROT_NONE, every touch is a real fault.
    Lost,
}

pub(super) struct Tex {
    pub va: u64,
    pub len: u64,
    pub views: Vec<(u64, u64)>,
    pub state: TexState,
}

impl<H: Host> Executor<H> {
    fn tex_granules(va: u64, len: u64) -> std::ops::Range<u64> {
        va / GRANULE..(va + len).div_ceil(GRANULE)
    }

    /// Every granule of every view (the canonical range and its aliases).
    fn view_granules(views: &[(u64, u64)]) -> Vec<u64> {
        views.iter().flat_map(|&(a, l)| Self::tex_granules(a, l)).collect()
    }

    /// Offers texture `id` whose title pages are `va..va+len` (granule aligned, in `Host` state).
    /// `true`: protected and queued. The release happens in a later [`Executor::tick`].
    pub fn release_texture(&mut self, id: u64, va: u64, len: u64) -> bool {
        if !self.rel.enabled || !self.rel.tex || self.coh.disabled() || len == 0 || !va.is_multiple_of(GRANULE) || !len.is_multiple_of(GRANULE) {
            return false;
        }
        if self.texs.contains_key(&id) || self.stats.released_bytes + len > self.rel.max_bytes {
            return false;
        }
        let gs = Self::tex_granules(va, len);
        if gs.clone().any(|g| self.coh.state(g) != State::Host || self.tex_of.contains_key(&g) || self.released.contains(&g)) {
            self.stats.tex_refused_state += 1;
            return false;
        }
        let views = self.host.views(va, len);
        if self.host.prepare_texture(va, len).is_err() {
            self.stats.tex_refused_other += 1;
            return false;
        }
        if self.host.protect_none(&views).is_err() {
            self.stats.tex_refused_other += 1;
            let _ = self.host.unprotect(&views);
            return false;
        }
        self.host.exclude(va, len);
        let mark = self.host.mark();
        for g in Self::view_granules(&views) {
            if self.tex_of.contains_key(&g) || self.released.contains(&g) {
                self.stats.tex_refused_alias += 1;
                for g in Self::view_granules(&views) {
                    if self.tex_of.get(&g) == Some(&id) {
                        self.tex_of.remove(&g);
                    }
                }
                let _ = self.host.unprotect(&views);
                self.host.include(va, len);
                return false;
            }
            self.tex_of.insert(g, id);
            self.tex_served.remove(&g);
        }
        self.texs.insert(id, Tex { va, len, views, state: TexState::Pending { mark, tick: self.ticks, tries: 0 } });
        true
    }

    /// A touch of granule `g`: `None` when it is not a texture granule.
    pub(super) fn tex_fault(&mut self, g: u64) -> Option<bool> {
        let Some(&id) = self.tex_of.get(&g) else {
            return self.tex_served.contains(&g).then_some(true);
        };
        Some(match self.texs.get(&id).map(|t| matches!(t.state, TexState::Pending { .. })) {
            // Not punched yet: the pages are intact; let the access through.
            Some(true) => {
                self.tex_cancel(id);
                true
            }
            Some(false) => self.tex_restore(id),
            None => false,
        })
    }

    fn tex_cancel(&mut self, id: u64) {
        let Some(t) = self.texs.remove(&id) else { return };
        self.host.forget_texture(id);
        let _ = self.host.unprotect(&t.views);
        self.host.include(t.va, t.len);
        for g in Self::view_granules(&t.views) {
            self.tex_of.remove(&g);
            self.tex_served.insert(g);
        }
    }

    fn tex_restore(&mut self, id: u64) -> bool {
        let Some(t) = self.texs.get_mut(&id) else { return false };
        if matches!(t.state, TexState::Lost) {
            return false;
        }
        let (va, len) = (t.va, t.len);
        if self.host.restore_texture(id, va, len).is_err() {
            t.state = TexState::Lost;
            self.stats.lost_granules += len / GRANULE;
            return false;
        }
        let t = self.texs.remove(&id).expect("present");
        self.host.forget_texture(id);
        let _ = self.host.unprotect(&t.views);
        self.host.include(va, len);
        let n = len / GRANULE;
        for g in Self::view_granules(&t.views) {
            self.tex_of.remove(&g);
            self.released.remove(&g);
            self.tex_served.insert(g);
        }
        self.stats.released_bytes = self.stats.released_bytes.saturating_sub(len);
        self.stats.tex_faultback_granules += n;
        self.stats.faultback_granules += n;
        true
    }

    pub(super) fn tex_tick(&mut self) {
        if !self.rel.enabled || self.coh.disabled() {
            return;
        }
        let ids: Vec<u64> = self.texs.keys().copied().collect();
        for id in ids {
            let Some(t) = self.texs.get_mut(&id) else { continue };
            let TexState::Pending { mut mark, tick, tries } = std::mem::replace(&mut t.state, TexState::Released) else {
                continue;
            };
            let (va, len) = (t.va, t.len);
            t.state = TexState::Pending { mark, tick, tries };
            if self.ticks < tick + self.rel.quiet_ticks || !self.host.reached(&mut mark) {
                if let Some(t) = self.texs.get_mut(&id) {
                    t.state = TexState::Pending { mark, tick, tries };
                }
                continue;
            }
            let unpinned = self.host.unpin(va, len);
            let punched = unpinned && self.host.punch(va, len).is_ok();
            if punched {
                if let Some(t) = self.texs.get_mut(&id) {
                    t.state = TexState::Released;
                }
                let views = self.texs.get(&id).map(|t| t.views.clone()).unwrap_or_default();
                for g in Self::view_granules(&views) {
                    self.released.insert(g);
                }
                self.stats.released_granules += len / GRANULE;
                self.stats.tex_released_granules += len / GRANULE;
                self.stats.released_bytes += len;
                continue;
            }
            if unpinned {
                self.stats.release_failed += 1;
            }
            if tries + 1 >= self.rel.retries || unpinned {
                if !unpinned {
                    self.stats.release_blocked += 1;
                }
                self.tex_cancel(id);
            } else if let Some(t) = self.texs.get_mut(&id) {
                t.state = TexState::Pending { mark, tick, tries: tries + 1 };
            }
        }
    }

    /// The title remaps `start..end`: textures there are dead, nothing to restore.
    pub(super) fn tex_forget_range(&mut self, start: u64, end: u64) {
        let ids: Vec<u64> = self.texs.iter().filter(|(_, t)| t.views.iter().any(|&(a, l)| a < end && start < a + l)).map(|(i, _)| *i).collect();
        for id in ids {
            if let Some(t) = self.texs.remove(&id) {
                self.host.forget_texture(id);
                let _ = self.host.unprotect(&t.views);
                self.host.include(t.va, t.len);
                let was = matches!(t.state, TexState::Released);
                for g in Self::view_granules(&t.views) {
                    self.tex_of.remove(&g);
                    self.released.remove(&g);
                }
                if was {
                    self.stats.released_bytes = self.stats.released_bytes.saturating_sub(t.len);
                }
            }
        }
    }

    /// Brings every released texture overlapping `start..end` home (the image is about to be evicted).
    pub fn unrelease_range(&mut self, start: u64, end: u64) -> bool {
        let ids: Vec<u64> = self.texs.iter().filter(|(_, t)| t.views.iter().any(|&(a, l)| a < end && start < a + l)).map(|(i, _)| *i).collect();
        let mut ok = true;
        for id in ids {
            let pending = matches!(self.texs.get(&id).map(|t| &t.state), Some(TexState::Pending { .. }));
            ok &= if pending {
                self.tex_cancel(id);
                true
            } else {
                self.tex_restore(id)
            };
        }
        ok
    }

    pub fn textures_released(&self) -> usize {
        self.texs.values().filter(|t| matches!(t.state, TexState::Released)).count()
    }
}
