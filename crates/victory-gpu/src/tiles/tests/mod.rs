use super::*;
use crate::host::{compile, transition, warp_adapter};
use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};

const SIDE: u32 = 1024;
const LEVELS: u16 = 11;

/// Two views of one texture read at the same place and level: the
/// first as the layer makes it for a texture whose level 0 has no
/// memory, the second as the title asked.
const LOOK: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors = 2)), UAV(u0), StaticSampler(s0, filter = FILTER_MIN_MAG_MIP_POINT)"
Texture2D<float4> clamped : register(t0);

SamplerState nearest : register(s0);
RWByteAddressBuffer words : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void look() {
float4 a = clamped.SampleLevel(nearest, float2(0.3, 0.3), 0);
float4 b = whole.SampleLevel(nearest, float2(0.3, 0.3), 0);
words.Store(0, (uint)(a.x * 255.0 + 0.5));
words.Store(4, (uint)(b.x * 255.0 + 0.5));
}
"#;

/// Where each level of a texture lies in a buffer of all of them: its
/// place, its rows, the bytes of a row that are the level's own, and
/// the buffer's bytes.
struct Laid {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    wide: Vec<u64>,
    total: u64,
}

struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    event: HANDLE,
    submitted: u64,
    /// The debug layer's messages, if Windows has the layer.
    messages: Option<ID3D12InfoQueue>,
    /// What the test is doing, for the message when it stops.
    step: &'static str,
    /// On the card, not on the software adapter.
    card: bool,
}

fn sub(texture: &ID3D12Resource, index: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    }
}

fn placed(
    buffer: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    }
}

fn all(bytes: &[Vec<u8>; 2], want: u8) -> bool {
    bytes.iter().all(|part| part.iter().all(|&b| b == want))
}

/// The levels from `first` on, a bit a level.
fn from_level(first: u32) -> u32 {
    (u32::MAX << first) & ((1 << u32::from(LEVELS)) - 1)
}

/// (i) Levels arrive one by one: after each step every level with
/// tiles reads back its own bytes and every level without reads zeros.
fn levels_arrive(rig: &mut Rig, format: DXGI_FORMAT) {
    rig.step = if format == DXGI_FORMAT_BC7_UNORM {
        "step 1, levels arrive (BC7)"
    } else {
        "step 1, levels arrive (BC3)"
    };
    let desc = Rig::desc(format, SIDE, LEVELS, true);
    let (texture, tiled) = rig.reserved(&desc);
    // (The card packs the levels smaller than a tile into shared
    // tiles; the software adapter may give each its own.)
    eprintln!(
        "format {}: {} levels with tiles of their own ({:?} tiles), {} tiles for the packed ones",
        format.0,
        tiled.standard.len(),
        tiled.standard,
        tiled.packed
    );
    assert!(
        !rig.card || tiled.packed > 0,
        "on the card a 1024 texture has levels smaller than a tile"
    );
    let layout = rig.footprints(&desc);
    let upload = rig.filled(&layout, |level| level as u8 + 1);
    for first in [3u32, 1, 0] {
        // Ahead of the list on the queue, as at a submission.
        rig.give(&tiled, &texture, from_level(first));
        let read = rig.round_trip(&texture, &layout, Some(&upload));
        for (level, bytes) in read.iter().enumerate() {
            let want = if tiled.has_tiles(level as u32) {
                level as u8 + 1
            } else {
                0
            };
            assert!(
                all(bytes, want),
                "format {} from level {first}: level {level} reads {bytes:?}, wanted {want}",
                format.0
            );
        }
    }
    assert!(tiled.whole());
    assert_eq!(tiled.first_shown(), Some(0));
}

/// (v) Sample LOD 0 through the adjusted and original views. Level 0
/// has no tiles. A minimum LOD inside the resident range should select
/// the same resource level through either view.
fn sample_resident_views(rig: &mut Rig, min_lod: f32) -> Option<[u32; 2]> {
    rig.step = "step 5, the view from the first level with tiles";
    let cs = compile(LOOK, s!("look"), s!("cs_5_1")).ok()?;
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let desc = Rig::desc(format, SIDE, LEVELS, true);
    let layout = rig.footprints(&desc);
    let (texture, tiled) = rig.reserved(&desc);
    // Every level but the largest; each level's bytes are sixteen
    // times its number plus one.
    rig.give(&tiled, &texture, from_level(1));
    assert_eq!(tiled.first_shown(), Some(1));
    let upload = rig.filled(&layout, |level| (level as u8 + 1) * 16);
    rig.round_trip(&texture, &layout, Some(&upload));
    // SAFETY: plain object creation; the views are made in a heap
    // that lives to the end of the function, of a live texture.
    let (root, pipeline, views, words, back) = unsafe {
        let root: ID3D12RootSignature = rig.device.CreateRootSignature(0, &cs[..]).ok()?;
        let pipeline: ID3D12PipelineState = rig
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs.as_ptr().cast(),
                    BytecodeLength: cs.len(),
                },
                ..Default::default()
            })
            .ok()?;
        let views: ID3D12DescriptorHeap = rig
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .ok()?;
        let as_asked = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: min_lod,
                },
            },
        };
        let mut shown = as_asked;
        show_from(&mut shown, tiled.first_shown()?, u32::from(LEVELS));
        assert_eq!(shown.Anonymous.Texture2D.MostDetailedMip, 1);
        let step = rig
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let mut at = views.GetCPUDescriptorHandleForHeapStart();
        rig.device
            .CreateShaderResourceView(&texture, Some(&raw const shown), at);
        at.ptr += step;
        rig.device
            .CreateShaderResourceView(&texture, Some(&raw const as_asked), at);
        let words = rig.buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            256,
        );
        let back = rig.buffer(
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            256,
        );
        (root, pipeline, views, words, back)
    };
    // Before the one dispatch: the pipeline and both views are sound.
    rig.check("the pipeline and the views made");
    rig.run(|list| {
        // SAFETY: an open list and live objects.
        unsafe {
            list.ResourceBarrier(&[transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            list.SetDescriptorHeaps(&[Some(views.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pipeline);
            list.SetComputeRootDescriptorTable(0, views.GetGPUDescriptorHandleForHeapStart());
            list.SetComputeRootUnorderedAccessView(1, words.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(
                &words,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&back, 0, &words, 0, 16);
        }
    });
    // SAFETY: a read-back buffer the finished list copied sixteen bytes into.
    let read = unsafe {
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: 16 };
        back.Map(0, Some(&range), Some(&mut data)).unwrap();
        let read = data.cast::<[u32; 2]>().read();
        back.Unmap(0, None);
        read
    };
    eprintln!("sample at LOD 0, minimum {min_lod}: adjusted and original {read:?}");
    Some(read)
}

mod levels;
mod rig;
