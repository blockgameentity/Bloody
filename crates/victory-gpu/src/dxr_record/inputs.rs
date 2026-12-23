//! Translate only complete input spans. A short import cannot safely back a
//! Vulkan build, even if its first byte has a plausible device address.
use super::storage::{Kind, Pool, Range};
use super::tally::{self, Tally};
use super::{BuildPlan, Geometry, GeometryPlan, Job};
use crate::dxr_vk::{IndexSource, VertexSource};
use ash::vk;
use std::sync::Arc;
use victory_vulkan::{accel_passes::*, device::Device, mirror::Held};

pub(super) struct Request {
    pub job: Job,
    pub transforms: Vec<[u8; 48]>,
    pub sizes: victory_vulkan::accel::Sizes,
}

impl Request {
    pub fn capture(job: Job, sizes: victory_vulkan::accel::Sizes) -> Option<Self> {
        let mut transforms = Vec::new();
        for geometry in &job.plan.geometries {
            if let GeometryPlan::Triangles(t) = geometry
                && let Some(at) = t.transform
            {
                transforms.push(crate::dxr::title_bytes(at, 48)?.try_into().ok()?);
            }
        }
        Some(Self { job, transforms, sizes })
    }
}

#[derive(Default)]
pub(super) struct Resources {
    pub ranges: Vec<Range>,
    pins: Vec<Arc<Held>>,
}
impl Resources {
    pub fn reserve(&mut self, pool: &mut Pool, d: &'static Device, size: u64, align: u64) -> Option<u64> {
        let range = pool.take(d, Kind::Temporary, size, align)?;
        let address = range.address();
        self.ranges.push(range);
        Some(address)
    }
    pub fn upload(&mut self, pool: &mut Pool, d: &'static Device, data: &[u8]) -> Option<u64> {
        let mut range = pool.take(d, Kind::Upload, data.len() as u64, 16)?;
        range.write(data)?;
        let address = range.address();
        self.ranges.push(range);
        Some(address)
    }
    fn resolve(&mut self, at: u64, bytes: u64, align: u64) -> Option<u64> {
        if at == 0 || bytes == 0 {
            return None;
        }
        at.checked_add(bytes)?;
        let (addr, pin) = crate::resource::device_address_covered(at, bytes).or_else(|| {
            crate::resource::import_span(at, bytes)?;
            crate::resource::device_address_covered(at, bytes)
        })?;
        if addr == 0 || !addr.is_multiple_of(align) {
            return None;
        }
        if let Some(p) = pin {
            self.pins.push(p)
        }
        Some(addr)
    }
}

pub(super) struct Inputs<'a> {
    pub device: &'static Device,
    pub pool: &'a mut Pool,
    pub resources: &'a mut Resources,
    pub decode: Vec<Decode>,
    /// The instance pass's counts, for a top level.
    pub tally: Option<Arc<Tally<Range>>>,
}

impl Inputs<'_> {
    pub fn top(&mut self, plan: &BuildPlan, table: u64, entries: u32) -> Option<Vec<Geometry>> {
        let size = u64::from(plan.instances) * 64;
        let src = self.resources.resolve(plan.instance_descs, size, 16)?;
        let dst = self.resources.reserve(self.pool, self.device, size, 16)?;
        let block = self.pool.take(self.device, Kind::Upload, tally::BYTES as u64, 16)?;
        let stats = block.address();
        self.tally = Some(Arc::new(Tally::new(block, plan.instances, crate::frame::current())?));
        self.decode.push(Decode::Instances(InstancesArgs {
            src,
            dst,
            table,
            count: plan.instances,
            stats,
            entries,
        }));
        Some(vec![Geometry::Instances {
            flags: vk::GeometryFlagsKHR::empty(),
            data: dst,
        }])
    }

    pub fn bottom(&mut self, request: &Request) -> Option<Vec<Geometry>> {
        let mut transforms = request.transforms.iter();
        let mut out = Vec::with_capacity(request.job.plan.geometries.len());
        for geometry in &request.job.plan.geometries {
            match geometry {
                GeometryPlan::Triangles(t) => {
                    let vertices = t.max_vertex.checked_add(1)?;
                    if t.vertex_bytes == 0 || t.primitives == 0 {
                        return None;
                    }
                    let vertex_data = match t.vertex_source {
                        VertexSource::Direct => {
                            if !crate::dxr_vk::vertex_format_required(t.vertex_format) {
                                // SAFETY: this adapter belongs to the backend instance.
                                let properties = unsafe {
                                    self.device
                                        .instance()
                                        .get_physical_device_format_properties(self.device.physical(), t.vertex_format)
                                };
                                if !properties
                                    .buffer_features
                                    .contains(vk::FormatFeatureFlags::ACCELERATION_STRUCTURE_VERTEX_BUFFER_KHR)
                                {
                                    return None;
                                }
                            }
                            let align = match t.vertex_format {
                                vk::Format::R32G32B32_SFLOAT | vk::Format::A2B10G10R10_UNORM_PACK32 => 4,
                                vk::Format::R8G8_UNORM
                                | vk::Format::R8G8_SNORM
                                | vk::Format::R8G8B8A8_UNORM
                                | vk::Format::R8G8B8A8_SNORM => 1,
                                _ => 2,
                            };
                            self.resources.resolve(t.vertex_buffer, t.vertex_bytes, align)?
                        }
                        VertexSource::Quantised { stride } => {
                            if t.vertex_bytes < 40 || t.vertex_bytes > u64::from(u32::MAX) {
                                return None;
                            }
                            let header = self
                                .resources
                                .resolve(t.vertex_buffer.checked_sub(32)?, t.vertex_bytes, 4)?;
                            let dst = self
                                .resources
                                .reserve(self.pool, self.device, u64::from(vertices) * 12, 16)?;
                            self.decode.push(Decode::Positions(QuantisedArgs {
                                header,
                                src: header + 32,
                                dst,
                                vertices,
                                stride: stride.try_into().ok()?,
                            }));
                            dst
                        }
                    };
                    let index_data = match t.index_source {
                        IndexSource::None => 0,
                        IndexSource::Direct => {
                            let width = if t.index_type == vk::IndexType::UINT16 { 2 } else { 4 };
                            self.resources
                                .resolve(t.index_buffer, u64::from(t.primitives) * 3 * width, width)?
                        }
                        IndexSource::Packed { swap } => {
                            // Limit the shader to the contiguous imported range. It
                            // reads whole dwords even for the final 16-bit index.
                            let _ = self
                                .resources
                                .resolve(t.index_buffer, 12 + 4 * u64::from(t.primitives), 4)?;
                            let bytes = crate::resource::device_span(t.index_buffer)?.2.min(u32::MAX as u64) & !3;
                            let src = self.resources.resolve(t.index_buffer, bytes, 4)?;
                            let dst = self.resources.reserve(
                                self.pool,
                                self.device,
                                packed_index_out_bytes(t.primitives),
                                16,
                            )?;
                            self.decode.push(Decode::Indices(PackedIndexArgs {
                                src,
                                dst,
                                bytes: bytes as u32,
                                triangles: t.primitives,
                                vertices,
                                swap: u32::from(swap),
                            }));
                            dst
                        }
                    };
                    let transform_data = if t.transform.is_some() {
                        self.resources.upload(self.pool, self.device, transforms.next()?)?
                    } else {
                        0
                    };
                    out.push(Geometry::Triangles {
                        flags: t.flags,
                        vertex_format: t.vertex_format,
                        vertex_data,
                        vertex_stride: t.vertex_stride,
                        max_vertex: t.max_vertex,
                        index_type: t.index_type,
                        index_data,
                        transform_data,
                    });
                }
                GeometryPlan::Aabbs(a) => {
                    let size = u64::from(a.primitives.checked_sub(1)?)
                        .checked_mul(a.stride)?
                        .checked_add(24)?;
                    if a.stride > u32::MAX as u64 {
                        return None;
                    }
                    let data = self.resources.resolve(a.data, size, 8)?;
                    out.push(Geometry::Aabbs {
                        flags: a.flags,
                        data,
                        stride: a.stride,
                    });
                }
            }
        }
        (!out.is_empty()).then_some(out)
    }
}
