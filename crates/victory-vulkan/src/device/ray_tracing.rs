//! Ray tracing: `VK_KHR_acceleration_structure`, `VK_KHR_ray_tracing_pipeline`
//! and `VK_KHR_ray_query`, asked of the adapter once.
//!
//! Same shape as `extras.rs`: a group is enabled only when the extension is
//! listed *and* its feature bit is true, and `VICTORY_CAPS_MASK` can hide it so
//! the fallback runs on the card that offers it. Nothing here traces a ray;
//! this is what a build has to know before it tries.

use std::ffi::{CStr, c_void};

use ash::vk;

use super::caps::{CapsMask, Feature};

/// What came back, on [`super::Extensions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayTracing {
    /// `VK_KHR_acceleration_structure` with `accelerationStructure`: a
    /// `VkAccelerationStructureKHR` can be built and a shader can traverse it.
    pub acceleration_structure: bool,
    /// `accelerationStructureCaptureReplay`: a captured structure keeps its
    /// device address across runs.
    pub acceleration_structure_capture_replay: bool,
    /// `accelerationStructureIndirectBuild`: the build's arguments come from a
    /// buffer rather than a host call.
    pub acceleration_structure_indirect_build: bool,
    /// `accelerationStructureHostCommands`: a structure is built on the host.
    pub acceleration_structure_host_commands: bool,
    /// `descriptorBindingAccelerationStructureUpdateAfterBind`: a structure may
    /// be written into a set that is already bound (asked for only when
    /// `descriptorIndexing`'s update-after-bind rules are: `features.rs`).
    pub descriptor_binding_acceleration_structure_update_after_bind: bool,
    /// `VK_KHR_ray_query` with `rayQuery`: a shader traces a ray inline.
    pub ray_query: bool,
    /// `VK_KHR_ray_tracing_pipeline` with `rayTracingPipeline`: ray generation,
    /// intersection, any-hit and the rest as pipeline stages.
    pub ray_tracing_pipeline: bool,
    /// `VK_KHR_ray_tracing_position_fetch` with `rayTracingPositionFetch`: a
    /// ray query reads the hit triangle's three vertices from a bottom level
    /// built with `ALLOW_DATA_ACCESS` (`docs/rt-plan.md` 2.4: no copy of the
    /// positions beside the structures). Only with `ray_query`.
    pub position_fetch: bool,
}

impl RayTracing {
    /// The device extensions to enable: one per group that came back whole.
    ///
    /// `VK_KHR_deferred_host_operations` goes with the acceleration structure
    /// because it is that extension's own dependency: a build takes a
    /// `VkDeferredOperationKHR`, so it is enabled with the group that uses it
    /// rather than on its own.
    pub(super) fn extensions(&self) -> Vec<&'static CStr> {
        let mut names = Vec::new();
        if self.acceleration_structure {
            names.push(vk::KHR_DEFERRED_HOST_OPERATIONS_NAME);
            names.push(vk::KHR_ACCELERATION_STRUCTURE_NAME);
        }
        if self.ray_tracing_pipeline {
            names.push(vk::KHR_RAY_TRACING_PIPELINE_NAME);
        }
        if self.ray_query {
            names.push(vk::KHR_RAY_QUERY_NAME);
        }
        if self.position_fetch {
            names.push(vk::KHR_RAY_TRACING_POSITION_FETCH_NAME);
        }
        names
    }

    /// The line the device logs, and the one a report quotes.
    pub fn describe(&self) -> String {
        let f = |on: bool| if on { "yes" } else { "NO" };
        format!(
            "acceleration_structure={} (capture_replay={}, indirect_build={}, host_commands={}, \
             descriptor_update_after_bind={}, position_fetch={}) ray_query={} ray_tracing_pipeline={}",
            f(self.acceleration_structure),
            f(self.acceleration_structure_capture_replay),
            f(self.acceleration_structure_indirect_build),
            f(self.acceleration_structure_host_commands),
            f(self.descriptor_binding_acceleration_structure_update_after_bind),
            f(self.position_fetch),
            f(self.ray_query),
            f(self.ray_tracing_pipeline),
        )
    }

    /// Hides what `mask` names, and what depends on it (`caps.rs`).
    pub(super) fn hide(self, mask: CapsMask) -> Self {
        let tracing = !mask.hides(Feature::RayTracing);
        let structure = self.acceleration_structure && tracing;
        let query = self.ray_query && tracing && !mask.hides(Feature::RayQuery) && structure;
        Self {
            acceleration_structure: structure,
            ray_tracing_pipeline: self.ray_tracing_pipeline && tracing && structure,
            // A ray query traverses an acceleration structure, so it goes
            // with it: `ray_query` alone cannot survive a hidden structure.
            ray_query: query,
            // Position fetch is a ray query's op here: it goes with the query.
            position_fetch: self.position_fetch && query,
            ..self
        }
    }
}

/// Asks the adapter, once. `available` is what `available_extensions` listed;
/// `descriptor_indexing` is the group the update-after-bind bit rides on. What
/// comes back is *offered*, not granted: `available_features` hides what
/// `VICTORY_CAPS_MASK` names (`hide`).
pub(super) fn query(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    available: &[String],
    descriptor_indexing: bool,
) -> RayTracing {
    let has = |name: &CStr| available.iter().any(|a| name.to_string_lossy() == *a);
    // An acceleration structure needs its own extension and the deferred-host
    // operations one it depends on.
    let as_ok =
        has(vk::KHR_ACCELERATION_STRUCTURE_NAME) && has(vk::KHR_DEFERRED_HOST_OPERATIONS_NAME);
    if !as_ok {
        return RayTracing::default();
    }
    let pipeline_ok = has(vk::KHR_RAY_TRACING_PIPELINE_NAME);
    let query_ok = has(vk::KHR_RAY_QUERY_NAME);
    let fetch_ok = query_ok && has(vk::KHR_RAY_TRACING_POSITION_FETCH_NAME);
    let mut fetch = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default();
    let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut pipeline = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
    let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut tail: *mut c_void = std::ptr::null_mut();
    if fetch_ok {
        fetch.p_next = tail;
        tail = std::ptr::from_mut(&mut fetch).cast::<c_void>();
    }
    if query_ok {
        ray_query.p_next = tail;
        tail = std::ptr::from_mut(&mut ray_query).cast::<c_void>();
    }
    if pipeline_ok {
        pipeline.p_next = tail;
        tail = std::ptr::from_mut(&mut pipeline).cast::<c_void>();
    }
    accel.p_next = tail;
    tail = std::ptr::from_mut(&mut accel).cast::<c_void>();
    let mut chain = vk::PhysicalDeviceFeatures2 {
        p_next: tail,
        ..Default::default()
    };
    // SAFETY: a physical device the caller's instance listed; every chain node
    // is a local that outlives the call.
    unsafe { instance.get_physical_device_features2(physical, &mut chain) };
    let on = |b: vk::Bool32| b == vk::TRUE;
    RayTracing {
        acceleration_structure: on(accel.acceleration_structure),
        acceleration_structure_capture_replay: on(accel.acceleration_structure_capture_replay),
        acceleration_structure_indirect_build: on(accel.acceleration_structure_indirect_build),
        acceleration_structure_host_commands: on(accel.acceleration_structure_host_commands),
        descriptor_binding_acceleration_structure_update_after_bind: descriptor_indexing
            && on(accel.descriptor_binding_acceleration_structure_update_after_bind),
        ray_query: query_ok && on(ray_query.ray_query),
        ray_tracing_pipeline: pipeline_ok && on(pipeline.ray_tracing_pipeline),
        position_fetch: fetch_ok
            && on(ray_query.ray_query)
            && on(fetch.ray_tracing_position_fetch),
    }
}

/// The enabling structs, owned in one place so the `p_next` pointers into them
/// stay valid while this value is neither moved nor dropped.
#[derive(Default)]
pub(super) struct Chain {
    acceleration: vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static>,
    pipeline: vk::PhysicalDeviceRayTracingPipelineFeaturesKHR<'static>,
    query: vk::PhysicalDeviceRayQueryFeaturesKHR<'static>,
    fetch: vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'static>,
}

impl Chain {
    /// Puts the groups on `tail` and returns the new head.
    pub(super) fn link(&mut self, r: &RayTracing, mut tail: *mut c_void) -> *mut c_void {
        macro_rules! link {
            ($on:expr, $node:ident) => {
                if $on {
                    self.$node.p_next = tail;
                    tail = std::ptr::from_mut(&mut self.$node).cast::<c_void>();
                }
            };
        }
        self.acceleration.acceleration_structure = vk::Bool32::from(r.acceleration_structure);
        self.acceleration.acceleration_structure_capture_replay =
            vk::Bool32::from(r.acceleration_structure_capture_replay);
        self.acceleration.acceleration_structure_indirect_build =
            vk::Bool32::from(r.acceleration_structure_indirect_build);
        self.acceleration.acceleration_structure_host_commands =
            vk::Bool32::from(r.acceleration_structure_host_commands);
        self.acceleration
            .descriptor_binding_acceleration_structure_update_after_bind =
            vk::Bool32::from(r.descriptor_binding_acceleration_structure_update_after_bind);
        self.pipeline.ray_tracing_pipeline = vk::Bool32::from(r.ray_tracing_pipeline);
        self.query.ray_query = vk::Bool32::from(r.ray_query);
        self.fetch.ray_tracing_position_fetch = vk::Bool32::from(r.position_fetch);
        link!(r.acceleration_structure, acceleration);
        link!(r.ray_tracing_pipeline, pipeline);
        link!(r.ray_query, query);
        link!(r.position_fetch, fetch);
        tail
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An adapter that offers nothing offers nothing: no extension is named and
    /// the chain has no node to link.
    #[test]
    fn nothing_offered_enables_nothing() {
        let none = RayTracing::default();
        assert!(none.extensions().is_empty());
        assert!(none.describe().starts_with("acceleration_structure=NO"));
        assert!(
            none.describe()
                .ends_with("ray_query=NO ray_tracing_pipeline=NO")
        );
        let mut chain = Chain::default();
        assert!(chain.link(&none, std::ptr::null_mut()).is_null());
    }

    /// A bool per feature, and each one is its own field: switching one on moves
    /// exactly one `yes` in the line.
    #[test]
    fn every_bit_has_its_own_field() {
        let bits: [(&str, RayTracing); 7] = [
            (
                "acceleration_structure",
                RayTracing {
                    acceleration_structure: true,
                    ..Default::default()
                },
            ),
            (
                "capture_replay",
                RayTracing {
                    acceleration_structure_capture_replay: true,
                    ..Default::default()
                },
            ),
            (
                "indirect_build",
                RayTracing {
                    acceleration_structure_indirect_build: true,
                    ..Default::default()
                },
            ),
            (
                "host_commands",
                RayTracing {
                    acceleration_structure_host_commands: true,
                    ..Default::default()
                },
            ),
            (
                "descriptor_update_after_bind",
                RayTracing {
                    descriptor_binding_acceleration_structure_update_after_bind: true,
                    ..Default::default()
                },
            ),
            (
                "ray_query",
                RayTracing {
                    ray_query: true,
                    ..Default::default()
                },
            ),
            (
                "ray_tracing_pipeline",
                RayTracing {
                    ray_tracing_pipeline: true,
                    ..Default::default()
                },
            ),
        ];
        for (name, value) in bits {
            let text = value.describe();
            assert!(
                text.contains(&format!("{name}=yes")),
                "{name} missing from {text}"
            );
            assert_eq!(text.matches("yes").count(), 1, "{name} in {text}");
        }
    }

    /// `VICTORY_CAPS_MASK` hides what it names, and the extension list shrinks
    /// with it, which is what makes the fallback testable. The mask itself, and
    /// why a name is refused, is `caps.rs`.
    #[test]
    fn the_mask_hides_what_it_names() {
        let all = RayTracing {
            acceleration_structure: true,
            acceleration_structure_capture_replay: true,
            acceleration_structure_indirect_build: true,
            acceleration_structure_host_commands: true,
            descriptor_binding_acceleration_structure_update_after_bind: true,
            ray_query: true,
            ray_tracing_pipeline: true,
            position_fetch: true,
        };
        let mask = |text| CapsMask::parse(text).expect("a valid mask");
        // No mask: the whole group survives.
        assert_eq!(all.hide(CapsMask::none()), all);
        assert_eq!(all.extensions().len(), 5);
        // `ray_tracing` takes the pipeline and the query with it.
        let hidden = all.hide(mask("ray_tracing"));
        assert!(!hidden.acceleration_structure);
        assert!(!hidden.ray_tracing_pipeline);
        assert!(!hidden.ray_query);
        assert!(hidden.extensions().is_empty());
        // `ray_query` alone: the structure and its pipeline stay.
        let hidden = all.hide(mask("RAY_QUERY"));
        assert!(!hidden.ray_query);
        assert!(!hidden.position_fetch, "position fetch goes with the query");
        assert!(hidden.acceleration_structure);
        assert!(hidden.ray_tracing_pipeline);
        assert_eq!(hidden.extensions().len(), 3);
        // The `pascal` preset takes the whole group, and no token at all
        // hides nothing.
        assert_eq!(all.hide(mask("pascal")).extensions().len(), 0);
        assert_eq!(all.hide(CapsMask::none()), all);
        // A structure alone names its own two extensions, never the query's.
        assert_eq!(
            RayTracing {
                acceleration_structure: true,
                ..Default::default()
            }
            .extensions(),
            vec![
                vk::KHR_DEFERRED_HOST_OPERATIONS_NAME,
                vk::KHR_ACCELERATION_STRUCTURE_NAME
            ]
        );
    }

    /// The enabling chain carries the bits the query returned.
    #[test]
    fn a_chain_links_every_enabled_group() {
        let some = RayTracing {
            acceleration_structure: true,
            ray_query: true,
            ray_tracing_pipeline: true,
            ..Default::default()
        };
        let mut chain = Chain::default();
        assert!(!chain.link(&some, std::ptr::null_mut()).is_null());
        assert_eq!(chain.acceleration.acceleration_structure, vk::TRUE);
        assert_eq!(chain.query.ray_query, vk::TRUE);
        assert_eq!(chain.pipeline.ray_tracing_pipeline, vk::TRUE);
    }
}
