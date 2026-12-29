//! Per-layout descriptor-buffer state and per-command-buffer bind cache.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::RwLock;

use super::SetBufferPlan;
use crate::command::CommandBuffer;
use crate::descriptor::fx::FxHashMap;
use crate::pipeline::PARAMETERS_SLICE_BYTES;

/// Shared immutable command-buffer binding metadata registered per `VkPipelineLayout`.
pub struct BindingState {
    device_handle: vk::Device,
    loader: ash::ext::descriptor_buffer::Device,
    plan: SetBufferPlan,
    bindings: [(u64, vk::BufferUsageFlags); 2],
    binding_count: usize,
    alive: AtomicBool,
}

impl BindingState {
    pub(super) fn new(
        device_handle: vk::Device,
        loader: ash::ext::descriptor_buffer::Device,
        plan: SetBufferPlan,
        bindings: [(u64, vk::BufferUsageFlags); 2],
        binding_count: usize,
    ) -> Self {
        Self {
            device_handle,
            loader,
            plan,
            bindings,
            binding_count,
            alive: AtomicBool::new(true),
        }
    }

    pub(crate) fn device_handle(&self) -> vk::Device {
        self.device_handle
    }

    pub(crate) fn loader(&self) -> &ash::ext::descriptor_buffer::Device {
        &self.loader
    }

    /// Emits `vkCmdBindDescriptorBuffersEXT` for this layout's descriptor buffer(s).
    pub fn bind_buffers(&self, commands: &CommandBuffer<'_>) {
        let mut infos = [vk::DescriptorBufferBindingInfoEXT::default(); 2];
        for (dst, &(addr, usage)) in infos.iter_mut().zip(&self.bindings[..self.binding_count]) {
            *dst = vk::DescriptorBufferBindingInfoEXT::default()
                .address(addr)
                .usage(usage);
        }
        // SAFETY: recording is open, descriptor buffers outlive the command buffer,
        // and `address`/`usage` satisfy `VUID-VkDescriptorBufferBindingInfoEXT-*`.
        unsafe {
            self.loader
                .cmd_bind_descriptor_buffers(commands.raw(), &infos[..self.binding_count]);
        }
    }

    /// Emits `vkCmdSetDescriptorBufferOffsetsEXT` for all three sets (0, 1, 2).
    pub fn set_all_offsets(
        &self,
        commands: &CommandBuffer<'_>,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set0_offset: u64,
    ) {
        let indices = self.plan.set_buffer_indices();
        let offsets = [
            set0_offset,
            self.plan.set1_base_offset,
            self.plan.set2_base_offset,
        ];
        // Setting descriptor-buffer offsets displaces conventional descriptor
        // sets at this bind point, even when no pipeline barrier intervenes.
        commands.state.borrow_mut().invalidate_desc_sets(point);
        // SAFETY: recording is open, buffers were bound via `bind_buffers`, and
        // all offsets are aligned to `descriptorBufferOffsetAlignment`.
        unsafe {
            self.loader.cmd_set_descriptor_buffer_offsets(
                commands.raw(),
                point,
                layout,
                0,
                &indices,
                &offsets,
            );
        }
    }

    /// Emits `vkCmdSetDescriptorBufferOffsetsEXT` for Set 0 only (Set 1 & 2 stay bound).
    pub fn set_param_offset(
        &self,
        commands: &CommandBuffer<'_>,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set0_offset: u64,
    ) {
        let indices = [self.plan.set0_buffer_index];
        let offsets = [set0_offset];
        commands.state.borrow_mut().invalidate_desc_sets(point);
        // SAFETY: as in `set_all_offsets`; Set 1 and Set 2 remain intact for `layout`.
        unsafe {
            self.loader.cmd_set_descriptor_buffer_offsets(
                commands.raw(),
                point,
                layout,
                0,
                &indices,
                &offsets,
            );
        }
    }

    pub fn set0_offset_for_param_bytes(&self, param_byte_offset: u64) -> u64 {
        self.plan
            .set0_offset_for_param_bytes(param_byte_offset, PARAMETERS_SLICE_BYTES)
    }
}

fn registry() -> &'static RwLock<FxHashMap<u64, Arc<BindingState>>> {
    static MAP: OnceLock<RwLock<FxHashMap<u64, Arc<BindingState>>>> = OnceLock::new();
    MAP.get_or_init(|| RwLock::new(FxHashMap::default()))
}

pub(super) fn register(layout_raw: u64, state: Arc<BindingState>) {
    if let Some(prev) = registry().write().insert(layout_raw, state) {
        prev.alive.store(false, Ordering::Release);
    }
}

pub(super) fn should_shrink_registry(len: usize, capacity: usize) -> bool {
    capacity > 64 && capacity > len.saturating_mul(4)
}

pub(super) fn unregister(layout_raw: u64) {
    let mut map = registry().write();
    if let Some(state) = map.remove(&layout_raw) {
        state.alive.store(false, Ordering::Release);
    }
    if victory_core::pagecache::reclaim_zero() && should_shrink_registry(map.len(), map.capacity()) {
        map.shrink_to_fit();
    }
}

pub fn lookup_layout(layout: vk::PipelineLayout) -> Option<Arc<BindingState>> {
    let raw = layout.as_raw();
    if raw == 0 {
        return None;
    }
    registry()
        .read()
        .get(&raw)
        .filter(|state| state.alive.load(Ordering::Acquire))
        .cloned()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BindAction {
    BindAndSetAll { set0_offset: u64 },
    SetAll { set0_offset: u64 },
    SetParam { set0_offset: u64 },
    Noop,
}

#[derive(Default)]
struct OffsetState {
    graphics_all_bound: bool,
    graphics_set0: Option<(u64, u64)>,
    compute_all_bound: bool,
    compute_set0: Option<(u64, u64)>,
}

impl OffsetState {
    fn invalidate(&mut self) {
        self.graphics_all_bound = false;
        self.graphics_set0 = None;
        self.compute_all_bound = false;
        self.compute_set0 = None;
    }

    fn next_action(
        &mut self,
        point: vk::PipelineBindPoint,
        layout_raw: u64,
        set0_off: u64,
        rebound_layout: bool,
    ) -> BindAction {
        if rebound_layout {
            self.invalidate();
        }
        let (all_bound, last_set0) = match point {
            vk::PipelineBindPoint::COMPUTE => {
                (&mut self.compute_all_bound, &mut self.compute_set0)
            }
            _ => (&mut self.graphics_all_bound, &mut self.graphics_set0),
        };
        if !*all_bound {
            *all_bound = true;
            *last_set0 = Some((layout_raw, set0_off));
            if rebound_layout {
                BindAction::BindAndSetAll {
                    set0_offset: set0_off,
                }
            } else {
                BindAction::SetAll {
                    set0_offset: set0_off,
                }
            }
        } else if *last_set0 != Some((layout_raw, set0_off)) {
            *last_set0 = Some((layout_raw, set0_off));
            BindAction::SetParam {
                set0_offset: set0_off,
            }
        } else {
            BindAction::Noop
        }
    }
}

pub(super) struct CachedBindTracker<T> {
    bound_layout: u64,
    cached_state: Option<(u64, Arc<T>)>,
    offsets: OffsetState,
}

impl<T> Default for CachedBindTracker<T> {
    fn default() -> Self {
        Self {
            bound_layout: 0,
            cached_state: None,
            offsets: OffsetState::default(),
        }
    }
}

impl<T> CachedBindTracker<T> {
    pub(super) fn invalidate_offsets(&mut self) {
        self.offsets.invalidate();
    }

    pub(super) fn invalidate_all(&mut self) {
        self.bound_layout = 0;
        self.offsets.invalidate();
    }

    #[inline]
    pub(super) fn resolve_and_plan(
        &mut self,
        point: vk::PipelineBindPoint,
        layout_raw: u64,
        is_alive: impl Fn(&T) -> bool,
        lookup: impl FnOnce() -> Option<Arc<T>>,
        set0_offset_of: impl FnOnce(&T) -> u64,
    ) -> Option<(&T, BindAction)> {
        if layout_raw == 0 {
            return None;
        }
        let cache_hit = match &self.cached_state {
            Some((raw, state)) if is_alive(state) => *raw == layout_raw,
            Some(_) => {
                self.bound_layout = 0;
                self.offsets.invalidate();
                self.cached_state = None;
                false
            }
            None => false,
        };
        if !cache_hit {
            let state = lookup()?;
            if !is_alive(&state) {
                return None;
            }
            self.cached_state = Some((layout_raw, state));
        }
        let (_, state) = self.cached_state.as_ref()?;
        let set0_off = set0_offset_of(state);
        let rebound_layout = self.bound_layout != layout_raw;
        if rebound_layout {
            self.bound_layout = layout_raw;
        }
        let action = self
            .offsets
            .next_action(point, layout_raw, set0_off, rebound_layout);
        Some((state, action))
    }
}

/// Per-command-buffer descriptor-buffer state tracked during [`crate::stream::Stream::record_with`].
///
/// Caches the looked-up [`BindingState`] per command buffer so repeated binds
/// on the same layout avoid global `RwLock` + `HashMap` + `Arc` traffic, binds
/// the descriptor buffers once per command buffer, binds Set 0/1/2 on the first
/// draw/dispatch for each bind point, and updates only Set 0's offset when the
/// parameter-ring slice changes (skipping identical redundant binds).
#[derive(Default)]
pub struct CommandBindState {
    tracker: CachedBindTracker<BindingState>,
}

impl CommandBindState {
    /// Invalidates cached per-bind-point offsets (e.g. after an explicit
    /// `Command::SetDescriptorOffsets`).
    pub fn invalidate_offsets(&mut self) {
        self.tracker.invalidate_offsets();
    }

    /// Resets GPU descriptor-buffer and offset bindings (e.g. after an internal
    /// pass that uses `vkCmdPushDescriptorSet` on a non-descriptor-buffer layout)
    /// while preserving any still-live [`BindingState`] cache entry.
    pub fn invalidate_all(&mut self) {
        self.tracker.invalidate_all();
    }

    /// Attempts to record a `Command::BindDescriptorSets` through
    /// `VK_EXT_descriptor_buffer`. Returns `true` if handled, `false` to fall
    /// through to `vkCmdBindDescriptorSets`.
    pub fn try_record_bind_descriptor_sets(
        &mut self,
        commands: &CommandBuffer<'_>,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> bool {
        if !sets.is_empty() {
            // The conventional bind below replaces at least one set. The
            // buffers remain bound, but the next offset bind must restore
            // every set, even if its parameter-ring offset hasn't changed.
            self.invalidate_offsets();
            return false;
        }
        let layout_raw = layout.as_raw();
        let param_bytes = u64::from(dynamic_offsets.first().copied().unwrap_or(0));
        let Some((state, action)) = self.tracker.resolve_and_plan(
            point,
            layout_raw,
            |s| s.alive.load(Ordering::Acquire),
            || lookup_layout(layout),
            |s| s.set0_offset_for_param_bytes(param_bytes),
        ) else {
            return false;
        };
        match action {
            BindAction::BindAndSetAll { set0_offset } => {
                state.bind_buffers(commands);
                state.set_all_offsets(commands, point, layout, set0_offset);
            }
            BindAction::SetAll { set0_offset } => {
                state.set_all_offsets(commands, point, layout, set0_offset);
            }
            BindAction::SetParam { set0_offset } => {
                state.set_param_offset(commands, point, layout, set0_offset);
            }
            BindAction::Noop => {}
        }
        true
    }
}
