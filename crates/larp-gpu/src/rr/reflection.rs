//! Optional spatial outlier rejection between the reflection spatial filter
//! and the opaque temporal resolve. Never sample the composite or albedo.
//! See larp-shader/src/emit/by_hash/code.rs for the producer/consumer pair.
use super::convert;
use crate::{barriers, host::HostList, resource::HostTexture};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static TEMPORAL: AtomicU64 = AtomicU64::new(0);
static RECORDED: AtomicU64 = AtomicU64::new(0);
static PRODUCERS: AtomicU64 = AtomicU64::new(0);
static PAIRS: AtomicU64 = AtomicU64::new(0);

pub fn ask(mode: u8) {
    if MODE.swap(mode, Relaxed) != mode {
        reset_history();
        TEMPORAL.store(0, Relaxed);
        for counter in [&RECORDED, &PRODUCERS, &PAIRS] {
            counter.store(0, Relaxed);
        }
    }
}

pub fn status() -> String {
    if !enabled() {
        return "Off".into();
    }
    if MODE.load(Relaxed) == 2 {
        return format!(
            "Temporal - {} pairs, {} recorded, {} history attempts",
            PAIRS.load(Relaxed),
            RECORDED.load(Relaxed),
            TEMPORAL.load(Relaxed)
        );
    }
    format!(
        "On - {} spatial, {} pairs, {} recorded (GPU conditional)",
        PRODUCERS.load(Relaxed),
        PAIRS.load(Relaxed),
        RECORDED.load(Relaxed)
    )
}

pub(crate) fn enabled() -> bool {
    MODE.load(Relaxed) != 0
}

const COLOR: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const PACKED: DXGI_FORMAT = DXGI_FORMAT_R11G11B10_FLOAT;
const HIT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;

fn eligible(d: &D3D12_RESOURCE_DESC, size: [u32; 2], format: DXGI_FORMAT) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.Format == format
        && d.Width == u64::from(size[0])
        && d.Height == size[1]
        && d.SampleDesc.Count == 1
        && d.MipLevels == 1
        && d.DepthOrArraySize == 1
        && d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        && !d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Spatial,
    Resolve,
}

#[derive(Clone, Copy)]
pub(crate) enum Work<'a> {
    Direct([u32; 3]),
    Indirect(Args<'a>),
}

impl<'a> Work<'a> {
    pub(crate) fn indirect(
        buffer: &'a ID3D12Resource,
        offset: u64,
        max: u32,
        count: Option<u64>,
        stride: u32,
    ) -> Option<Self> {
        (max == 1 && count.is_none() && stride >= 12 && stride.is_multiple_of(4))
            .then_some(Self::Indirect(Args(buffer, offset)))
    }

    pub(crate) fn args(self) -> Option<Args<'a>> {
        match self {
            Self::Direct(_) => None,
            Self::Indirect(args) => Some(args),
        }
    }

    pub(crate) fn role(self, hash: &str, same_list: bool) -> Option<Role> {
        if let Self::Direct(groups) = self
            && groups.contains(&0)
        {
            return None;
        }
        // The second spatial variant has no verified hit-distance binding.
        match hash {
            "63381c3250b287fa" => Some(Role::Spatial),
            "71883e40620a567a" if same_list => Some(Role::Resolve),
            _ => None,
        }
    }
}

// Single-record ExecuteIndirect. Read the bounded record the host executes,
// including the first split record (later parts can only have smaller x).
// No count-buffer or multi-record inference from a CPU-side maximum.
#[derive(Clone, Copy)]
pub(crate) struct Args<'a>(&'a ID3D12Resource, u64);

struct Gate {
    buffer: Arc<ID3D12Resource>,
    mask: u32,
}

impl Gate {
    fn new(list: &HostList) -> Option<Self> {
        static POOL: Mutex<Vec<Arc<ID3D12Resource>>> = Mutex::new(Vec::new());
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let buffer = if let Some(b) = pool.iter().find(|b| Arc::strong_count(b) == 1) {
            b.clone()
        } else {
            if pool.len() >= 8 {
                return None;
            }
            let b = Arc::new(crate::host::host()?.uav_buffer(crate::hostmem::Pool::Bind, 32)?);
            pool.push(b.clone());
            b
        };
        // Even a dropped pair may have a pending snapshot on the GPU.
        list.hold(Box::new(buffer.clone()));
        Some(Self { buffer, mask: 0 })
    }

    fn snapshot(&mut self, list: &HostList, Args(src, at): Args<'_>, second: bool) -> bool {
        // SAFETY: the source belongs to this recording and is retained below.
        let d = unsafe { src.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || at % 4 != 0
            || at.checked_add(12).is_none_or(|end| end > d.Width)
        {
            return false;
        }
        let offset = if second { 12 } else { 0 };
        self.mask |= if second { 2 } else { 1 };
        list.keep(src);
        list.note_gpu_work();
        // The title and clamp barriers order indirect fetches, not copy reads.
        barriers::buffer_wait(
            list,
            src,
            [
                barriers::SYNC_ALL,
                barriers::SYNC_COPY | barriers::SYNC_EXECUTE_INDIRECT,
            ],
            [barriers::ACCESS_COMMON, barriers::ACCESS_COMMON],
        );

        // SAFETY: disjoint 12-byte regions in our private 32-byte buffer.
        unsafe {
            list.list
                .CopyBufferRegion(self.buffer.as_ref(), offset, src, at, 12);
        }
        // The source may be reused by an argument writer after ExecuteIndirect.
        barriers::buffer_wait(
            list,
            src,
            [barriers::SYNC_COPY, barriers::SYNC_ALL],
            [barriers::ACCESS_COPY_SOURCE, barriers::ACCESS_COMMON],
        );
        true
    }

    fn begin(&self, list: &HostList, pass: &Pass) {
        let b = self.buffer.as_ref();
        barriers::buffer_wait(
            list,
            b,
            [barriers::SYNC_COPY, barriers::SYNC_COMPUTE_SHADING],
            [
                barriers::ACCESS_COPY_DEST,
                barriers::ACCESS_UNORDERED_ACCESS,
            ],
        );
        // SAFETY: the list holds this unique slot through retirement.
        unsafe {
            list.list.SetComputeRootSignature(&pass.root);
            list.list.SetPipelineState(&pass.pso);
            list.list
                .SetComputeRootUnorderedAccessView(0, b.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstant(1, self.mask, 0);
            list.list.Dispatch(1, 1, 1);
            // PREDICATION and INDIRECT_ARGUMENT share the same sync/access bits.
            barriers::buffer_wait(
                list,
                b,
                [
                    barriers::SYNC_COMPUTE_SHADING,
                    barriers::SYNC_EXECUTE_INDIRECT,
                ],
                [
                    barriers::ACCESS_UNORDERED_ACCESS,
                    barriers::ACCESS_INDIRECT_ARGUMENT,
                ],
            );
            list.list
                .SetPredication(b, 24, D3D12_PREDICATION_OP_EQUAL_ZERO);
        }
    }

    fn end(&self, list: &HostList) {
        // SAFETY: no other pass on the list installs predication. Restore
        // unconditional execution before the original temporal resolve.
        unsafe {
            list.list
                .SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO)
        };
    }
}

const CHECK: &str = r#"
RWByteAddressBuffer args : register(u0);
cbuffer Mode : register(b0) { uint mask; };
[RootSignature("UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(1,1,1)]
void main() {
    bool spatial = (mask & 1) == 0 || all(args.Load3(0) != 0);
    bool resolve = (mask & 2) == 0 || all(args.Load3(12) != 0);
    args.Store2(24, uint2(spatial && resolve ? 1u : 0u, 0u));
}
"#;

pub(crate) fn table_texture(table: u64, word: u32, producer: bool) -> Option<Arc<HostTexture>> {
    use crate::descriptor::View;
    if table == 0 {
        return None;
    }
    let view = crate::descriptor::view(table.checked_add(u64::from(word) * 4)?)?;
    let (resource, desc) = match (producer, view) {
        (true, View::Unordered(r, 0, d)) | (false, View::Shader(r, d)) => (r, d),
        _ => return None,
    };
    let held = crate::resource::held_texture(resource)?;
    let copy = crate::resource::host_copy_made(held.get())?;
    // A typeless reinterpretation or packed integer view is not radiance.
    if let Some(words) = desc {
        // SAFETY: the live host copy owns the D3D12 resource.
        let format = unsafe { copy.texture.GetDesc() }.Format.0 as u32;
        if crate::resource::pc_format(words[0]) != format {
            return None;
        }
    }
    Some(copy)
}

pub(crate) struct Pair {
    gate: Option<Gate>,
    outputs: [Weak<HostTexture>; 2],
    size: [u32; 2],
}

impl Pair {
    // SpatialFilter_Std has u31 and u32 at words 72 and 80. Word 56 is
    // an input (t331). Defer role assignment until the temporal SRVs bind.
    pub(crate) fn from_outputs(
        outputs: impl Iterator<Item = (u8, u32, Arc<HostTexture>)>,
    ) -> Option<Self> {
        PRODUCERS.fetch_add(1, Relaxed);
        let [w, h, ..] = crate::dlss::dispatch_sizes()?;
        Self::select([w, h], outputs)
    }

    fn select(
        size: [u32; 2],
        outputs: impl Iterator<Item = (u8, u32, Arc<HostTexture>)>,
    ) -> Option<Self> {
        let mut found = [None, None];
        for (slot, word, tex) in outputs {
            let index = match (slot, word) {
                (1, 72) => 0,
                (1, 80) => 1,
                _ => continue,
            };
            if found[index].replace(Arc::downgrade(&tex)).is_some() {
                return None;
            }
        }
        let [Some(a), Some(b)] = found else {
            return None;
        };
        if Weak::ptr_eq(&a, &b) {
            return None;
        }
        PAIRS.fetch_add(1, Relaxed);
        Some(Self {
            gate: None,
            outputs: [a, b],
            size,
        })
    }

    pub(crate) fn snapshot(
        mut self,
        list: &HostList,
        args: Option<Args<'_>>,
        second: bool,
    ) -> Option<Self> {
        if let Some(args) = args {
            if self.gate.is_none() {
                self.gate = Some(Gate::new(list)?);
            }
            if !self.gate.as_mut()?.snapshot(list, args, second) {
                return None;
            }
        }
        Some(self)
    }

    pub(crate) fn resolve(
        self,
        list: &HostList,
        inputs: impl Iterator<Item = (u8, u32, Arc<HostTexture>)>,
    ) -> bool {
        let [a, b] = &self.outputs;
        let (Some(a), Some(b)) = (a.upgrade(), b.upgrade()) else {
            return false;
        };
        let mut read = [false; 2];
        let mut edge = None;
        let mut color_input = false;
        for (slot, word, tex) in inputs {
            let index = if Arc::ptr_eq(&tex, &a) {
                0
            } else if Arc::ptr_eq(&tex, &b) {
                1
            } else {
                continue;
            };
            read[index] = true;
            color_input |= (slot, word, index) == (1, 104, 0);
            if (slot, word) == (1, 16) && edge.replace(index).is_some() {
                return false;
            }
        }
        if list.compute || read != [true, true] {
            return false;
        }
        // t388.x is only an edge cue. Never convert this signed signal to
        // metres, overwrite it, or pass it to NGX as the t331 distance.
        let (hit, color) = match edge {
            // Only u32 (store at 0x14d4) can supply the edge signal.
            Some(1) => (b, a),
            _ => return false,
        };
        // SAFETY: the two strong references pin both textures.
        let (hd, cd) = unsafe { (hit.texture.GetDesc(), color.texture.GetDesc()) };
        let grid = [hd.Width as u32, hd.Height];
        if (cd.Format == PACKED && !color_input)
            || !matches!(convert::hit_shift(self.size, grid), Some(0 | 1))
            || ![
                HIT,
                DXGI_FORMAT_R32_FLOAT,
                DXGI_FORMAT_R16G16_FLOAT,
                COLOR,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            ]
            .iter()
            .any(|&fmt| eligible(&hd, grid, fmt))
            || !(eligible(&cd, self.size, COLOR) || eligible(&cd, self.size, PACKED))
            || color.rest().is_some()
            || hit.rest().is_some()
        {
            return false;
        }
        let (Some(layout), Some(hit_layout)) =
            (list.layout_of_now(&color, 0), list.layout_of_now(&hit, 0))
        else {
            return false;
        };
        // Require an explicit read layout. A common layout alone is not
        // evidence of a transition from the preceding UAV writes.
        if ![layout, hit_layout].into_iter().all(|l| {
            l != barriers::LAYOUT_COMMON && barriers::holds(l, barriers::ACCESS_SHADER_RESOURCE)
        }) {
            return false;
        }
        let frame = crate::queue::presented() + 1;
        let temporal = (MODE.load(Relaxed) == 2
            && color_input
            && super::ready()
            && grid == self.size
            && hd.Format == COLOR
            && cd.Format == PACKED)
            .then(|| super::view_at(&(frame..=frame)))
            .flatten()
            .map(|(view, _)| (frame, view));
        match record(
            list,
            &color.texture,
            &hit.texture,
            self.size,
            cd.Format,
            layout,
            self.gate.as_ref(),
            temporal,
        ) {
            Ok(()) => {
                RECORDED.fetch_add(1, Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(
                    || tracing::info!(size = ?self.size, "R25.37 reflection filter recorded"),
                );
                true
            }
            Err(why) => {
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(|| tracing::warn!(%why, "R25.37 reflection filter skipped"));
                false
            }
        }
    }
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn build(device: &ID3D12Device, source: &str) -> Result<Pass, String> {
    let code = crate::host::compile(
        source,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .map_err(|e| e.to_string())?;
    // SAFETY: the shader carries its root signature. The descriptor borrows
    // the root and bytecode until creation returns.
    unsafe {
        let root: ID3D12RootSignature = device
            .CreateRootSignature(0, &code)
            .map_err(|e| e.to_string())?;
        let pso = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .map_err(|e| e.to_string())?;
        Ok(Pass { root, pso })
    }
}

// One scratch texture per in-flight list. Never alias across queues.
// A size change releases idle old textures and lists retain busy ones.
fn scratch(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Result<Arc<ID3D12Resource>, String> {
    type Pool = (([u32; 2], DXGI_FORMAT), Vec<Arc<ID3D12Resource>>);
    static POOL: Mutex<Pool> = Mutex::new((([0, 0], COLOR), Vec::new()));
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.0 != (size, format) {
        *pool = ((size, format), Vec::new());
    }
    if let Some(t) = pool.1.iter().find(|t| Arc::strong_count(t) == 1) {
        return Ok(t.clone());
    }
    // Bound the retained scratch allocation to 96 MiB across slots.
    let bytes = u64::from(size[0]) * u64::from(size[1]) * if format == PACKED { 4 } else { 8 };
    if pool.1.len() >= 3 || bytes * (pool.1.len() as u64 + 1) > 96 << 20 {
        return Err("all scratch textures busy".into());
    }
    let tex = Arc::new(convert::create_texture(device, size, format).map_err(|e| e.to_string())?);
    pool.1.push(tex.clone());
    Ok(tex)
}

// Direct graphics queue only. Both private textures return to SRV state.
// Each pixel carries a dispatch stamp so a zero-work indirect dispatch
// cannot resurrect older history. Retain both resources on the GPU list.
struct History {
    size: [u32; 2],
    textures: [ID3D12Resource; 2],
    index: usize,
    last: Option<(u64, super::View, u32, usize, usize)>,
}
static HISTORY: Mutex<Option<History>> = Mutex::new(None);

pub(super) fn reset_history() {
    *HISTORY.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn stable(old: &super::View, new: &super::View) -> bool {
    old.position
        .iter()
        .zip(new.position)
        .all(|(a, b)| (a - b).abs() < 0.002)
        && old
            .scale
            .iter()
            .zip(new.scale)
            .all(|(a, b)| (a - b).abs() < 0.0001)
        && old.world_to_view[..3]
            .iter()
            .flatten()
            .zip(new.world_to_view[..3].iter().flatten())
            .all(|(a, b)| (a - b).abs() < 0.0001)
}

struct Step {
    previous: ID3D12Resource,
    output: ID3D12Resource,
    constants: [u32; 2],
}

fn history(
    device: &ID3D12Device,
    size: [u32; 2],
    frame: u64,
    view: super::View,
    color: &ID3D12Resource,
    edge: &ID3D12Resource,
) -> Option<Step> {
    use windows::core::Interface;
    static STAMP: AtomicU64 = AtomicU64::new(1);
    if u64::from(size[0]) * u64::from(size[1]) > (96 << 20) / 32 {
        return None;
    }
    let mut guard = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_none_or(|h| h.size != size) {
        let make = || convert::create_texture(device, size, DXGI_FORMAT_R32G32B32A32_UINT).ok();
        *guard = Some(History {
            size,
            textures: [make()?, make()?],
            index: 0,
            last: None,
        });
    }
    let state = guard.as_mut()?;
    let stamp = STAMP.fetch_add(1, Relaxed) as u32;
    let ids = (color.as_raw() as usize, edge.as_raw() as usize);
    let prior = match state.last {
        Some((f, prev, tag, c, e))
            if f.checked_add(1) == Some(frame) && (c, e) == ids && stable(&prev, &view) =>
        {
            tag
        }
        _ => 0,
    };
    state.last = Some((frame, view, stamp, ids.0, ids.1));
    let i = state.index;
    state.index ^= 1;
    Some(Step {
        previous: state.textures[i].clone(),
        output: state.textures[i ^ 1].clone(),
        constants: [prior, stamp],
    })
}

fn record(
    list: &HostList,
    color: &ID3D12Resource,
    hit: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    layout: u32,
    gate: Option<&Gate>,
    temporal: Option<(u64, super::View)>,
) -> Result<(), String> {
    static PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    let device = &crate::host::host().ok_or("no device")?.device;
    let pass = PASS
        .get_or_init(|| build(device, include_str!("reflection.hlsl")))
        .as_ref()
        .map_err(Clone::clone)?;
    static CHECK_PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    let check = gate
        .map(|g| {
            CHECK_PASS
                .get_or_init(|| build(device, CHECK))
                .as_ref()
                .map(|p| (g, p))
                .map_err(Clone::clone)
        })
        .transpose()?;
    let temp = scratch(device, size, format)?;
    let (heap, slot) = convert::views_slot(list, device).map_err(|e| e.to_string())?;
    static ACCUMULATE: OnceLock<Result<Pass, String>> = OnceLock::new();
    let blend = temporal.and_then(|(frame, view)| {
        let p = ACCUMULATE.get_or_init(|| {
            build(
                device,
                concat!("#define TEMPORAL 1\n", include_str!("reflection.hlsl")),
            )
        });
        let Ok(p) = p else {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(
                || tracing::warn!(why=?p.as_ref().err(), "R25.37 temporal shader unavailable"),
            );
            return None;
        };
        let step = history(device, size, frame, view, color, hit)?;
        list.keep(&step.previous);
        list.keep(&step.output);
        if step.constants[0] != 0 {
            let n = TEMPORAL.fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    frame,
                    n,
                    "R25.37 u32 temporal history recorded (conditional)"
                );
            }
        }
        Some((p, step))
    });
    let pass = blend.as_ref().map_or(pass, |(p, _)| *p);
    list.keep(&heap);
    list.keep(color);
    list.keep(hit);
    list.hold(Box::new(temp.clone()));
    let [write, read] = barriers::srv_to_uav_around(&temp);
    let all = [u32::MAX, 0, 0, 0, 0, 0];
    let [to_src, from_src] =
        barriers::around(&temp, all, read.layout[1], barriers::ACCESS_COPY_SOURCE);
    let [to_dst, from_dst] = barriers::around(color, all, layout, barriers::ACCESS_COPY_DEST);
    list.note_gpu_work();
    // SAFETY: one unique ring slot pinned through completion. Same-size,
    // single-mip typed resources. All temporary layouts are restored.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let offset = convert::slot_offset(slot, step);
        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr + offset;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i * step,
        };
        device.CreateShaderResourceView(color, None, at(0));
        device.CreateShaderResourceView(hit, None, at(1));
        let target = if let Some((_, step)) = &blend {
            device.CreateShaderResourceView(&step.previous, None, at(2));
            device.CreateUnorderedAccessView(&step.output, None, None, at(4));
            3
        } else {
            2
        };
        device.CreateUnorderedAccessView(temp.as_ref(), None, None, at(target));
        let table = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64,
        };
        if let Some((g, p)) = check {
            g.begin(list, p);
        }
        let extra = blend
            .as_ref()
            .map(|(_, step)| barriers::srv_to_uav_around(&step.output));
        if let Some([begin, _]) = &extra {
            barriers::record_textures(&list.list, std::slice::from_ref(begin));
        }
        barriers::record_textures(&list.list, &[write]);
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&pass.root);
        list.list.SetPipelineState(&pass.pso);
        list.list.SetComputeRootDescriptorTable(0, table);
        if let Some((_, step)) = &blend {
            list.list
                .SetComputeRoot32BitConstants(1, 2, step.constants.as_ptr().cast(), 0);
        }
        list.list
            .Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        barriers::record_textures(&list.list, &[read]);
        if let Some([_, end]) = &extra {
            barriers::record_textures(&list.list, std::slice::from_ref(end));
        }
        barriers::record_textures(&list.list, &[to_src, to_dst]);
        list.list.CopyResource(color, temp.as_ref());
        barriers::record_textures(&list.list, &[from_src, from_dst]);
        if let Some((g, _)) = check {
            g.end(list);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_nonempty_spatial_and_same_list_resolve_qualify() {
        let spatial = "63381c3250b287fa";
        let resolve = "71883e40620a567a";
        for groups in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
            assert_eq!(Work::Direct(groups).role(spatial, false), None);
            assert_eq!(Work::Direct(groups).role(resolve, true), None);
        }
        let groups = [30, 17, 1];
        assert_eq!(
            Work::Direct(groups).role(spatial, false),
            Some(Role::Spatial)
        );
        assert_eq!(
            Work::Direct(groups).role(resolve, true),
            Some(Role::Resolve)
        );
        assert_eq!(Work::Direct(groups).role(resolve, false), None);
        assert_eq!(Work::Direct(groups).role("ff6fdf23ce0b9048", true), None);
        assert_eq!(Work::Direct(groups).role("other", true), None);
    }

    #[test]
    fn rejects_wrong_size_format_and_multisampling() {
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 17,
            Height: 9,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: COLOR,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert!(eligible(&d, [17, 9], COLOR));
        assert!(!eligible(&d, [16, 9], COLOR));
        assert!(!eligible(&d, [17, 9], HIT));
        d.SampleDesc.Count = 2;
        assert!(!eligible(&d, [17, 9], COLOR));
    }

    #[test]
    #[ignore = "requires D3D12 enhanced barriers"]
    fn reflection_outliers_and_edges() {
        for (spatial, resolve, expected) in [
            (None, None, true),
            (Some([1, 1, 1]), Some([65536, 1, 1]), true),
            (Some([1, 1, 1]), Some([4096, 4096, 1]), false),
            (Some([3, 2, 1]), Some([1, 1, 1]), true),
            (Some([0, 2, 1]), Some([1, 1, 1]), false),
            (Some([3, 2, 1]), Some([1, 0, 1]), false),
            (None, Some([1, 1, 0]), false),
            (Some([0, 2, 1]), None, false),
            (Some([1, 1, 1]), None, true),
            (None, Some([1, 1, 1]), true),
        ] {
            check_pixels(spatial, resolve, expected, false, HIT);
        }
    }

    #[test]
    #[ignore = "requires D3D12 enhanced barriers"]
    fn half_resolution_hit_outliers_and_edges() {
        check_pixels(None, None, true, true, DXGI_FORMAT_R32_FLOAT);
        check_pixels(None, None, true, true, COLOR);
        check_pixels(None, None, true, false, COLOR);
        check_pixels(Some([1, 0, 1]), None, false, true, COLOR);
    }

    fn check_pixels(
        spatial: Option<[u32; 3]>,
        resolve: Option<[u32; 3]>,
        filtered: bool,
        half: bool,
        edge_format: DXGI_FORMAT,
    ) {
        use windows::Win32::Foundation::RECT;
        let host = crate::host::host().unwrap();
        // This test exercises the pass directly, independently of F10.
        let device = &host.device;
        let size = if half { [18, 10] } else { [17, 9] };
        let grid = if half { [9, 5] } else { size };
        let packed = !half && edge_format == COLOR;
        let format = if packed { PACKED } else { COLOR };
        let list = host.new_list().unwrap();
        let layout = barriers::state_layout(D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32);
        // SAFETY: all resources remain live through the direct queue fence.
        unsafe {
            let color_owner = crate::resource::reflection_fixture(format.0 as u32, layout, size);
            let hit_owner = crate::resource::reflection_fixture(edge_format.0 as u32, layout, grid);
            let mut table = [0u64; 56];
            let base = table.as_mut_ptr() as u64;
            let null = std::ptr::null_mut();
            let default = std::ptr::null();
            crate::descriptor::create_uav(null, color_owner.get(), null, default, base + 72 * 4);
            crate::descriptor::create_uav(null, hit_owner.get(), null, default, base + 80 * 4);
            crate::descriptor::create_srv(null, color_owner.get(), default, base);
            crate::descriptor::create_srv(null, hit_owner.get(), default, base + 16 * 4);
            assert!(table_texture(0, 56, true).is_none());
            assert!(table_texture(u64::MAX - 3, 56, true).is_none());
            assert!(table_texture(base, 48, false).is_none());
            assert!(table_texture(base, 0, true).is_none());
            let color = crate::resource::host_side(color_owner.get()).unwrap().0;
            let hit = crate::resource::host_side(hit_owner.get()).unwrap().0;
            let mut cast = [0u32; 10];
            cast[0] = DXGI_FORMAT_R32_UINT.0 as u32;
            cast[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
            crate::descriptor::create_srv(null, color_owner.get(), &cast, base + 32 * 4);
            assert!(table_texture(base, 32, false).is_none());
            list.list.ResourceBarrier(&[&color, &hit].map(|tex| {
                crate::host::transition(
                    &tex.texture,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )
            }));
            let c = host.rtv(0, Some(&color.texture), None);
            let h = host.rtv(1, Some(&hit.texture), None);
            let rect = |x| RECT {
                left: x,
                top: 4,
                right: x + 1,
                bottom: 5,
            };
            list.list
                .ClearRenderTargetView(c, &[1.0, 0.5, 0.25, 0.5], None);
            list.list.ClearRenderTargetView(
                c,
                &[16.0, 8.0, 4.0, 0.5],
                Some(&[rect(0), rect(4), rect(8), rect(12)]),
            );
            let hit_rect = |x| {
                if half {
                    RECT {
                        left: x / 2,
                        top: 2,
                        right: x / 2 + 1,
                        bottom: 3,
                    }
                } else {
                    rect(x)
                }
            };
            list.list
                .ClearRenderTargetView(h, &[2.0, 0.25, 0.5, -0.5], None);
            list.list.ClearRenderTargetView(
                h,
                &[5.0; 4],
                Some(&[hit_rect(if half { 10 } else { 9 })]),
            );
            list.list
                .ClearRenderTargetView(h, &[0.0; 4], Some(&[hit_rect(12)]));
            for tex in [&color, &hit] {
                list.list.ResourceBarrier(&[crate::host::transition(
                    &tex.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                )]);
            }
            let pair = || {
                Pair::select(
                    size,
                    [72, 80]
                        .into_iter()
                        .map(|word| (1, word, table_texture(base, word, true).unwrap())),
                )
                .unwrap()
            };
            assert!(
                Pair::select(
                    size,
                    [
                        (1, 48, color.clone()),
                        (1, 64, color.clone()),
                        (1, 56, hit.clone())
                    ]
                    .into_iter()
                )
                .is_none()
            );
            crate::draw::State::check_dropped_reflections(&list, pair);
            assert!(!pair().resolve(&list, [(1, 48, color.clone())].into_iter()));
            assert!(!pair().resolve(
                &list,
                [(1, 48, color.clone()), (1, 56, hit.clone())].into_iter()
            ));
            // Reversing u31 and u32 must not redirect the write.
            assert!(!pair().resolve(
                &list,
                [(1, 16, color.clone()), (1, 48, hit.clone())].into_iter()
            ));
            let other = crate::resource::reflection_fixture(edge_format.0 as u32, layout, grid);
            let wrong_hit = crate::resource::host_side(other.get()).unwrap().0;
            crate::descriptor::create_srv(null, other.get(), default, base + 24 * 4);
            assert!(table_texture(base, 24, false).is_some());
            drop(other);
            assert!(table_texture(base, 24, false).is_none());
            assert!(!pair().resolve(
                &list,
                [(1, 48, color.clone()), (1, 16, wrong_hit)].into_iter()
            ));
            let a = scratch(device, size, format).unwrap();
            let b = scratch(device, size, format).unwrap();
            let c = scratch(device, size, format).unwrap();
            assert!(scratch(device, size, format).is_err());
            assert!(!Arc::ptr_eq(&a, &b) && !Arc::ptr_eq(&b, &c));
            drop((a, b, c));
            let (src, data) = host.upload_buffer(crate::hostmem::Pool::Bind, 32).unwrap();
            data.add(4)
                .cast::<[u32; 3]>()
                .write_unaligned(spatial.unwrap_or_default());
            data.add(20)
                .cast::<[u32; 3]>()
                .write_unaligned(resolve.unwrap_or_default());
            assert!(
                pair()
                    .snapshot(&list, Some(Args(&src, u64::MAX - 3)), false)
                    .is_none()
            );
            assert!(pair().snapshot(&list, Some(Args(&src, 1)), false).is_none());
            for (max, count, stride) in [
                (0, None, 12),
                (2, None, 12),
                (1, Some(0), 12),
                (1, None, 8),
                (1, None, 13),
            ] {
                assert!(Work::indirect(&src, 4, max, count, stride).is_none());
            }
            let spatial_work = spatial
                .map(|_| Work::indirect(&src, 4, 1, None, 12).unwrap())
                .unwrap_or(Work::Direct([1; 3]));
            assert_eq!(
                spatial_work.role("63381c3250b287fa", false),
                Some(Role::Spatial)
            );
            let pending = pair().snapshot(&list, spatial_work.args(), false).unwrap();
            let counter = host.uav_buffer(crate::hostmem::Pool::Bind, 8).unwrap();
            let (zero, zeros) = host.upload_buffer(crate::hostmem::Pool::Bind, 8).unwrap();
            zeros.cast::<u64>().write_unaligned(0);
            list.list.CopyBufferRegion(&counter, 0, &zero, 0, 8);
            list.list.ResourceBarrier(&[crate::host::transition(
                &counter,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            let probe = build(
                device,
                r#"
                RWByteAddressBuffer count : register(u0);
                cbuffer Index : register(b0) { uint offset; };
                [RootSignature("UAV(u0), RootConstants(num32BitConstants=1,b0)")]
                [numthreads(1,1,1)]
                void main() { uint old; count.InterlockedAdd(offset, 1, old); }
            "#,
            )
            .unwrap();
            let sig = crate::draw::host_signature_made(2, 12).unwrap();
            let run = |arg: Option<Args<'_>>, offset: u32| {
                list.list.SetComputeRootSignature(&probe.root);
                list.list.SetPipelineState(&probe.pso);
                list.list
                    .SetComputeRootUnorderedAccessView(0, counter.GetGPUVirtualAddress());
                list.list.SetComputeRoot32BitConstant(1, offset, 0);
                if let Some(Args(b, at)) = arg {
                    list.list.ExecuteIndirect(&sig, 1, b, at, None, 0);
                } else {
                    list.list.Dispatch(1, 1, 1);
                }
            };
            run(spatial.map(|_| Args(&src, 4)), 0);
            let split = resolve.map(|_| {
                crate::indirect::bound_split(&list, (&src, 20), "71883e40620a567a").unwrap()
            });
            let resolve_work = split
                .as_ref()
                .map(|(b, at)| Work::indirect(b, *at, 1, None, 12).unwrap())
                .unwrap_or(Work::Direct([1; 3]));
            assert_eq!(
                resolve_work.role("71883e40620a567a", true),
                Some(Role::Resolve)
            );
            let pending = pending.snapshot(&list, resolve_work.args(), true).unwrap();
            assert!(pending.resolve(
                &list,
                [0, 16].into_iter().map(|word| (
                    1,
                    if word == 0 { 104 } else { word },
                    table_texture(base, word, false).unwrap()
                ))
            ));
            if packed {
                reset_history();
                let mut view = super::super::View {
                    world_to_view: [[0.; 4]; 4],
                    view_to_world: [[0.; 4]; 4],
                    position: [0.; 3],
                    scale: [1.; 2],
                };
                let run_temporal = |frame, v| {
                    record(
                        &list,
                        &color.texture,
                        &hit.texture,
                        size,
                        format,
                        layout,
                        None,
                        Some((frame, v)),
                    )
                    .unwrap();
                };
                run_temporal(7, view);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color.texture,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                list.list.ClearRenderTargetView(
                    host.rtv(0, Some(&color.texture), None),
                    &[1.25, 0.5, 0.25, 1.0],
                    Some(&[rect(6)]),
                );
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                )]);
                run_temporal(8, view);
                let original = view;
                view.position[0] = 1.;
                assert!(!stable(&original, &view));
                reset_history();
            }
            if let Some((b, at)) = &split {
                for part in 0..crate::indirect::SPLIT {
                    run(
                        Some(Args(b, *at + u64::from(part) * crate::indirect::PART_BYTES)),
                        4,
                    );
                }
            } else {
                run(None, 4);
            }
            list.list.ResourceBarrier(&[crate::host::transition(
                &counter,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let counts = host
                .read_back_buffer(crate::hostmem::Pool::ReadBack, 8)
                .unwrap();
            list.list.CopyBufferRegion(&counts, 0, &counter, 0, 8);
            list.list.ResourceBarrier(&[crate::host::transition(
                &color.texture,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let (buffer, footprint) =
                crate::capture::read_back(device, &list.list, &color.texture).unwrap();
            list.close();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.run_own(&list.list, &fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while fence.GetCompletedValue() == 0 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(fence.GetCompletedValue(), 1);
            let mut ptr = std::ptr::null_mut();
            counts.Map(0, None, Some(&mut ptr)).unwrap();
            let actual = ptr.cast::<[u32; 2]>().read_unaligned();
            counts.Unmap(0, None);
            let groups = |v: Option<[u32; 3]>| v.unwrap_or([1; 3]).iter().product::<u32>();
            let expected = [
                groups(spatial),
                if groups(resolve) > 1 << 20 {
                    0
                } else {
                    groups(resolve)
                },
            ];
            assert_eq!(actual, expected);
            eprintln!("executed {actual:?}, filter {filtered}");
            buffer.Map(0, None, Some(&mut ptr)).unwrap();
            let mut values = Vec::new();
            let width = size[0] as usize;
            for y in 0..size[1] as usize {
                let offset = footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize;
                let row = ptr.cast::<u8>().add(offset);
                if packed {
                    for &v in std::slice::from_raw_parts(row.cast::<u32>(), width) {
                        // R11G11B10 has the same exponent bias as f16.
                        values.push([
                            ((v & 2047) << 4) as u16,
                            (((v >> 11) & 2047) << 4) as u16,
                            ((v >> 22) << 5) as u16,
                            0x3800,
                        ]);
                    }
                } else {
                    values.extend_from_slice(std::slice::from_raw_parts(
                        row.cast::<[u16; 4]>(),
                        width,
                    ));
                }
            }
            buffer.Unmap(0, None);
            list.release();
            device.GetDeviceRemovedReason().unwrap();
            for (i, pixel) in values.iter().enumerate() {
                let expected = match (i % width, i / width) {
                    (6, 4) if packed => [0x3cc0, 0x3800, 0x3400, 0x3800],
                    (4, 4) if filtered => [0x4000, 0x3c00, 0x3800, 0x3800],
                    (0 | 4 | 8 | 12, 4) => [0x4c00, 0x4800, 0x4400, 0x3800],
                    _ => [0x3c00, 0x3800, 0x3400, 0x3800],
                };
                assert_eq!(
                    *pixel, expected,
                    "pixel {i}, spatial={spatial:?}, resolve={resolve:?}"
                );
            }
        }
    }
}
