//! CUDA Graphs & Stream Capture (§13).
//!
//! Implements explicit DAG construction (`cudaGraphCreate`, `cudaGraphAdd*Node`,
//! `cudaGraphAddDependencies`), stream capture (`cudaStreamBeginCapture`,
//! `cudaStreamEndCapture`, `cudaStreamIsCapturing`, `cudaStreamGetCaptureInfo`)
//! with multi-stream event fork/join tracking, Kahn cycle detection & topological
//! instantiation (`cudaGraphInstantiate*`), executable updates (`cudaGraphExecUpdate`),
//! and real GPU execution on the RX 590 GME via `cudaGraphLaunch`.

use crate::abi::*;
use crate::driver_bridge::*;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};
use std::thread::ThreadId;

#[derive(Clone, Debug)]
struct KernelNodePayload {
    raw_func: usize,
    resolved_func: usize,
    grid_dim: dim3,
    block_dim: dim3,
    shared_mem_bytes: c_uint,
    param_bytes: Vec<Vec<u8>>,
    cooperative: c_int,
    cluster_dim: [c_uint; 3],
    priority: c_int,
    access_policy_window: [u8; 64],
}

#[derive(Clone, Debug)]
struct MemcpyNodePayload {
    kind: cudaMemcpyKind,
    src_ptr: usize,
    dst_ptr: usize,
    spitch: usize,
    dpitch: usize,
    src_x_bytes: usize,
    src_y: usize,
    src_z: usize,
    dst_x_bytes: usize,
    dst_y: usize,
    dst_z: usize,
    width: usize,
    height: usize,
    depth: usize,
    src_slice_stride: usize,
    dst_slice_stride: usize,
    is_1d: bool,
}

#[derive(Clone, Debug)]
struct MemsetNodePayload {
    dst: usize,
    pitch: usize,
    value: c_uint,
    element_size: c_uint,
    width: usize,
    height: usize,
}

#[derive(Clone, Debug)]
enum GraphNodeKind {
    Kernel(KernelNodePayload),
    Memcpy(MemcpyNodePayload),
    Memset(MemsetNodePayload),
    Empty,
}

impl GraphNodeKind {
    fn node_type(&self) -> cudaGraphNodeType {
        match self {
            Self::Kernel(_) => cudaGraphNodeType::cudaGraphNodeTypeKernel,
            Self::Memcpy(_) => cudaGraphNodeType::cudaGraphNodeTypeMemcpy,
            Self::Memset(_) => cudaGraphNodeType::cudaGraphNodeTypeMemset,
            Self::Empty => cudaGraphNodeType::cudaGraphNodeTypeEmpty,
        }
    }
}

#[derive(Clone, Debug)]
struct GraphNode {
    id: u64,
    kind: GraphNodeKind,
    deps: Vec<u64>,
    dependents: Vec<u64>,
}

#[derive(Clone, Debug)]
struct GraphState {
    nodes: BTreeMap<u64, GraphNode>,
    node_order: Vec<u64>,
}

impl GraphState {
    fn new() -> Self {
        Self {
            nodes: BTreeMap::new(),
            node_order: Vec::new(),
        }
    }

    fn insert_node(
        &mut self,
        id: u64,
        kind: GraphNodeKind,
        deps: &[u64],
    ) -> Result<(), cudaError_t> {
        for &d in deps {
            if !self.nodes.contains_key(&d) {
                return Err(cudaError_t::cudaErrorInvalidValue);
            }
        }
        let mut unique_deps = Vec::with_capacity(deps.len());
        for &d in deps {
            if !unique_deps.contains(&d) {
                unique_deps.push(d);
            }
        }
        self.nodes.insert(
            id,
            GraphNode {
                id,
                kind,
                deps: unique_deps.clone(),
                dependents: Vec::new(),
            },
        );
        self.node_order.push(id);
        for d in unique_deps {
            if let Some(parent) = self.nodes.get_mut(&d) {
                parent.dependents.push(id);
            }
        }
        Ok(())
    }

    fn has_path(&self, start: u64, target: u64) -> bool {
        if start == target {
            return true;
        }
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            if let Some(node) = self.nodes.get(&cur) {
                for &next in &node.dependents {
                    if next == target {
                        return true;
                    }
                    if visited.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
        false
    }

    fn add_dependency(&mut self, from: u64, to: u64) -> Result<(), cudaError_t> {
        if from == to || !self.nodes.contains_key(&from) || !self.nodes.contains_key(&to) {
            return Err(cudaError_t::cudaErrorInvalidValue);
        }
        if self.has_path(to, from) {
            return Err(cudaError_t::cudaErrorInvalidValue);
        }
        let already = self.nodes.get(&to).is_some_and(|n| n.deps.contains(&from));
        if !already {
            if let Some(n) = self.nodes.get_mut(&to) {
                n.deps.push(from);
            }
            if let Some(p) = self.nodes.get_mut(&from) {
                p.dependents.push(to);
            }
        }
        Ok(())
    }

    fn topological_sort(&self) -> Result<Vec<u64>, cudaError_t> {
        let mut in_deg: HashMap<u64, usize> = HashMap::with_capacity(self.node_order.len());
        let mut queue = VecDeque::new();
        for &id in &self.node_order {
            let deg = self.nodes.get(&id).map_or(0, |n| n.deps.len());
            in_deg.insert(id, deg);
            if deg == 0 {
                queue.push_back(id);
            }
        }
        let mut order = Vec::with_capacity(self.node_order.len());
        while let Some(id) = queue.pop_front() {
            order.push(id);
            if let Some(node) = self.nodes.get(&id) {
                for &succ in &node.dependents {
                    if let Some(d) = in_deg.get_mut(&succ) {
                        *d -= 1;
                        if *d == 0 {
                            queue.push_back(succ);
                        }
                    }
                }
            }
        }
        if order.len() != self.node_order.len() {
            return Err(cudaError_t::cudaErrorInvalidValue);
        }
        Ok(order)
    }
}

#[derive(Clone, Debug)]
struct ExecNodeSnapshot {
    id: u64,
    deps: Vec<u64>,
    kind: GraphNodeKind,
}

#[derive(Clone, Debug)]
struct GraphExecState {
    topo_nodes: Vec<ExecNodeSnapshot>,
}

struct CaptureSession {
    id: u64,
    origin_stream: usize,
    mode: cudaStreamCaptureMode,
    status: cudaStreamCaptureStatus,
    thread_id: ThreadId,
    graph: GraphState,
    stream_frontiers: HashMap<usize, Vec<u64>>,
    forked_streams: HashSet<usize>,
    recorded_events: Vec<usize>,
}

struct GraphRegistry {
    next_id: u64,
    graphs: BTreeMap<u64, GraphState>,
    node_to_graph: BTreeMap<u64, u64>,
    execs: BTreeMap<u64, GraphExecState>,
    captures: BTreeMap<u64, CaptureSession>,
    stream_to_capture: HashMap<usize, u64>,
    event_to_frontier: HashMap<usize, (u64, usize, Vec<u64>)>,
}

impl GraphRegistry {
    fn new() -> Self {
        Self {
            next_id: 1,
            graphs: BTreeMap::new(),
            node_to_graph: BTreeMap::new(),
            execs: BTreeMap::new(),
            captures: BTreeMap::new(),
            stream_to_capture: HashMap::new(),
            event_to_frontier: HashMap::new(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn cleanup_capture_session(&mut self, cap_id: u64) {
        if let Some(sess) = self.captures.remove(&cap_id) {
            for s in sess.stream_frontiers.keys() {
                if self.stream_to_capture.get(s).copied() == Some(cap_id) {
                    self.stream_to_capture.remove(s);
                }
            }
            for ev in sess.recorded_events {
                if self
                    .event_to_frontier
                    .get(&ev)
                    .is_some_and(|(cid, _, _)| *cid == cap_id)
                {
                    self.event_to_frontier.remove(&ev);
                }
            }
        }
    }

    fn invalidate_global_captures(&mut self, cur_tid: ThreadId) {
        let to_invalidate: Vec<u64> = self
            .captures
            .iter()
            .filter_map(|(&id, s)| {
                let global = s.mode == cudaStreamCaptureMode::cudaStreamCaptureModeGlobal;
                let local_same_thread = s.mode
                    == cudaStreamCaptureMode::cudaStreamCaptureModeThreadLocal
                    && s.thread_id == cur_tid;
                (global || local_same_thread).then_some(id)
            })
            .collect();
        for id in to_invalidate {
            if let Some(s) = self.captures.get_mut(&id) {
                s.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
            }
        }
    }
}

static GRAPHS: OnceLock<Mutex<GraphRegistry>> = OnceLock::new();

fn graphs() -> &'static Mutex<GraphRegistry> {
    GRAPHS.get_or_init(|| Mutex::new(GraphRegistry::new()))
}

#[inline]
fn is_builtin_default_stream(stream: cudaStream_t) -> bool {
    stream.is_null() || matches!(stream as usize, 1 | 2)
}

#[inline]
fn is_legacy_or_null_stream(stream: cudaStream_t) -> bool {
    stream.is_null() || (stream as usize) == 1
}

fn validate_stream_exists(stream: cudaStream_t) -> Result<(), cudaError_t> {
    if is_builtin_default_stream(stream) {
        return Ok(());
    }
    let rc = cuStreamQuery(stream);
    if rc == CUresult::CUDA_SUCCESS || rc == CUresult::CUDA_ERROR_NOT_READY {
        Ok(())
    } else {
        Err(crate::map_cu(rc))
    }
}

fn snapshot_kernel_params(
    resolved_func: CUfunction,
    kernel_params: *mut *mut c_void,
) -> Result<Vec<Vec<u8>>, cudaError_t> {
    let mut param_sizes = Vec::new();
    for idx in 0..256usize {
        let mut off: usize = 0;
        let mut sz: usize = 0;
        // SAFETY: `off` and `sz` are valid stack slots.
        let rc = unsafe { cuFuncGetParamInfo(resolved_func, idx, &mut off, &mut sz) };
        if rc == CUresult::CUDA_ERROR_INVALID_VALUE {
            break;
        }
        if rc != CUresult::CUDA_SUCCESS {
            return Err(crate::map_func_cu(rc));
        }
        param_sizes.push(sz);
    }

    if !param_sizes.is_empty() && kernel_params.is_null() {
        return Err(cudaError_t::cudaErrorInvalidValue);
    }

    let mut out = Vec::with_capacity(param_sizes.len());
    for (idx, sz) in param_sizes.into_iter().enumerate() {
        // SAFETY: Caller provides `kernel_params` array with at least `param_sizes.len()` entries.
        let arg_ptr = unsafe { *kernel_params.add(idx) };
        if arg_ptr.is_null() {
            return Err(cudaError_t::cudaErrorInvalidValue);
        }
        // SAFETY: Caller guarantees each `arg_ptr` points to `sz` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(arg_ptr.cast::<u8>(), sz) }.to_vec();
        out.push(bytes);
    }
    Ok(out)
}

fn build_kernel_payload(params: &cudaKernelNodeParams) -> Result<KernelNodePayload, cudaError_t> {
    if params.func.is_null()
        || params.gridDim.x == 0
        || params.gridDim.y == 0
        || params.gridDim.z == 0
        || params.blockDim.x == 0
        || params.blockDim.y == 0
        || params.blockDim.z == 0
    {
        return Err(cudaError_t::cudaErrorInvalidValue);
    }
    if !params.extra.is_null() {
        return Err(cudaError_t::cudaErrorNotSupported);
    }
    let resolved = crate::resolve_function_handle(params.func)?;
    let param_bytes = snapshot_kernel_params(resolved, params.kernelParams)?;
    Ok(KernelNodePayload {
        raw_func: params.func as usize,
        resolved_func: resolved as usize,
        grid_dim: params.gridDim,
        block_dim: params.blockDim,
        shared_mem_bytes: params.sharedMemBytes,
        param_bytes,
        cooperative: 0,
        cluster_dim: [1, 1, 1],
        priority: 0,
        access_policy_window: [0u8; 64],
    })
}

fn build_memcpy3d_payload(p: &cudaMemcpy3DParms) -> Result<MemcpyNodePayload, cudaError_t> {
    if !p.srcArray.is_null() || !p.dstArray.is_null() {
        return Err(cudaError_t::cudaErrorNotSupported);
    }
    if p.kind == cudaMemcpyKind::cudaMemcpyDefault {
        return Err(cudaError_t::cudaErrorInvalidMemcpyDirection);
    }
    let w = p.extent.width;
    let h = p.extent.height.max(1);
    let d = p.extent.depth.max(1);
    if w > 0 && (p.srcPtr.ptr.is_null() || p.dstPtr.ptr.is_null()) {
        return Err(cudaError_t::cudaErrorInvalidValue);
    }
    let spitch = if p.srcPtr.pitch == 0 {
        w
    } else {
        p.srcPtr.pitch
    };
    let dpitch = if p.dstPtr.pitch == 0 {
        w
    } else {
        p.dstPtr.pitch
    };
    if w > 0 && (w > spitch || w > dpitch) {
        return Err(cudaError_t::cudaErrorInvalidPitchValue);
    }
    let src_ysize = p.srcPtr.ysize.max(h);
    let dst_ysize = p.dstPtr.ysize.max(h);
    let is_1d = h == 1
        && d == 1
        && p.srcPos.x == 0
        && p.srcPos.y == 0
        && p.srcPos.z == 0
        && p.dstPos.x == 0
        && p.dstPos.y == 0
        && p.dstPos.z == 0;
    Ok(MemcpyNodePayload {
        kind: p.kind,
        src_ptr: p.srcPtr.ptr as usize,
        dst_ptr: p.dstPtr.ptr as usize,
        spitch,
        dpitch,
        src_x_bytes: p.srcPos.x,
        src_y: p.srcPos.y,
        src_z: p.srcPos.z,
        dst_x_bytes: p.dstPos.x,
        dst_y: p.dstPos.y,
        dst_z: p.dstPos.z,
        width: w,
        height: h,
        depth: d,
        src_slice_stride: spitch.saturating_mul(src_ysize),
        dst_slice_stride: dpitch.saturating_mul(dst_ysize),
        is_1d,
    })
}

fn build_memset_payload(p: &cudaMemsetParams) -> Result<MemsetNodePayload, cudaError_t> {
    if p.dst.is_null() {
        return Err(cudaError_t::cudaErrorInvalidValue);
    }
    if p.elementSize != 1 && p.elementSize != 2 && p.elementSize != 4 {
        return Err(cudaError_t::cudaErrorInvalidValue);
    }
    if p.width == 0 || p.height == 0 {
        return Err(cudaError_t::cudaErrorInvalidValue);
    }
    let row_bytes = p
        .width
        .checked_mul(p.elementSize as usize)
        .ok_or(cudaError_t::cudaErrorInvalidValue)?;
    if p.height > 1 && p.pitch != 0 && row_bytes > p.pitch {
        return Err(cudaError_t::cudaErrorInvalidPitchValue);
    }
    if !(p.dst as usize).is_multiple_of(p.elementSize as usize) {
        return Err(cudaError_t::cudaErrorInvalidValue);
    }
    Ok(MemsetNodePayload {
        dst: p.dst as usize,
        pitch: p.pitch,
        value: p.value,
        element_size: p.elementSize,
        width: p.width,
        height: p.height,
    })
}

fn validate_deps_slice<'a>(
    deps: *const cudaGraphNode_t,
    num_deps: usize,
) -> Result<&'a [cudaGraphNode_t], cudaError_t> {
    if num_deps == 0 {
        return Ok(&[]);
    }
    if deps.is_null() {
        return Err(cudaError_t::cudaErrorInvalidValue);
    }
    // SAFETY: Caller guarantees `deps` has `num_deps` readable elements.
    Ok(unsafe { std::slice::from_raw_parts(deps, num_deps) })
}

// ============================================================================
// Stream Capture Hooks (Invoked by `amdrive-cudart` Stream/Async APIs)
// ============================================================================

pub(crate) fn invalidate_capture_if_active(stream: cudaStream_t) -> bool {
    let cur_tid = std::thread::current().id();
    let Ok(mut reg) = graphs().lock() else {
        return false;
    };
    if is_legacy_or_null_stream(stream) {
        reg.invalidate_global_captures(cur_tid);
        return false;
    }
    let skey = stream as usize;
    if let Some(&cap_id) = reg.stream_to_capture.get(&skey) {
        if let Some(sess) = reg.captures.get_mut(&cap_id) {
            sess.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
        }
        return true;
    }
    false
}

pub(crate) fn on_stream_destroy(stream: cudaStream_t) {
    if is_builtin_default_stream(stream) {
        return;
    }
    let Ok(mut reg) = graphs().lock() else {
        return;
    };
    if let Some(cap_id) = reg.stream_to_capture.remove(&(stream as usize))
        && let Some(sess) = reg.captures.get_mut(&cap_id)
    {
        if sess.origin_stream == stream as usize {
            reg.cleanup_capture_session(cap_id);
        } else {
            sess.stream_frontiers.remove(&(stream as usize));
            sess.forked_streams.remove(&(stream as usize));
        }
    }
}

pub(crate) fn on_device_reset() {
    if let Ok(mut reg) = graphs().lock() {
        reg.captures.clear();
        reg.stream_to_capture.clear();
        reg.event_to_frontier.clear();
    }
}

fn push_captured_node(
    stream: cudaStream_t,
    build: impl FnOnce() -> Result<GraphNodeKind, cudaError_t>,
) -> Option<cudaError_t> {
    if is_legacy_or_null_stream(stream) {
        let cur_tid = std::thread::current().id();
        if let Ok(mut reg) = graphs().lock() {
            reg.invalidate_global_captures(cur_tid);
        }
        return None;
    }
    let skey = stream as usize;
    let is_capturing = graphs()
        .lock()
        .ok()
        .is_some_and(|reg| reg.stream_to_capture.contains_key(&skey));
    if !is_capturing {
        return None;
    }

    let kind_res = build();
    let Ok(mut reg) = graphs().lock() else {
        return Some(crate::record_error(cudaError_t::cudaErrorUnknown));
    };
    let &cap_id = reg.stream_to_capture.get(&skey)?;
    let nid = reg.alloc_id();
    let sess = reg.captures.get_mut(&cap_id)?;
    if sess.status == cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated {
        return Some(crate::record_error(
            cudaError_t::cudaErrorStreamCaptureInvalidated,
        ));
    }
    let kind = match kind_res {
        Ok(k) => k,
        Err(e) => {
            sess.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
            return Some(crate::record_error(e));
        }
    };
    let deps = sess
        .stream_frontiers
        .get(&skey)
        .cloned()
        .unwrap_or_default();
    if let Err(e) = sess.graph.insert_node(nid, kind, &deps) {
        sess.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
        return Some(crate::record_error(e));
    }
    sess.stream_frontiers.insert(skey, vec![nid]);
    if skey != sess.origin_stream {
        sess.forked_streams.insert(skey);
    }
    Some(cudaError_t::cudaSuccess)
}

pub(crate) fn try_capture_kernel(
    func: *const c_void,
    grid_dim: dim3,
    block_dim: dim3,
    args: *mut *mut c_void,
    shared_mem: usize,
    stream: cudaStream_t,
) -> Option<cudaError_t> {
    push_captured_node(stream, || {
        let params = cudaKernelNodeParams {
            func: func.cast_mut(),
            gridDim: grid_dim,
            blockDim: block_dim,
            sharedMemBytes: shared_mem as c_uint,
            kernelParams: args,
            extra: ptr::null_mut(),
        };
        Ok(GraphNodeKind::Kernel(build_kernel_payload(&params)?))
    })
}

pub(crate) fn try_capture_memcpy_1d(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> Option<cudaError_t> {
    push_captured_node(stream, || {
        if kind == cudaMemcpyKind::cudaMemcpyDefault {
            return Err(cudaError_t::cudaErrorInvalidMemcpyDirection);
        }
        if count > 0 && (dst.is_null() || src.is_null()) {
            return Err(cudaError_t::cudaErrorInvalidValue);
        }
        Ok(GraphNodeKind::Memcpy(MemcpyNodePayload {
            kind,
            src_ptr: src as usize,
            dst_ptr: dst as usize,
            spitch: count,
            dpitch: count,
            src_x_bytes: 0,
            src_y: 0,
            src_z: 0,
            dst_x_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            width: count,
            height: 1,
            depth: 1,
            src_slice_stride: count,
            dst_slice_stride: count,
            is_1d: true,
        }))
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_capture_memcpy_2d(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> Option<cudaError_t> {
    push_captured_node(stream, || {
        if kind == cudaMemcpyKind::cudaMemcpyDefault {
            return Err(cudaError_t::cudaErrorInvalidMemcpyDirection);
        }
        if width > dpitch || width > spitch {
            return Err(cudaError_t::cudaErrorInvalidPitchValue);
        }
        if width > 0 && height > 0 && (dst.is_null() || src.is_null()) {
            return Err(cudaError_t::cudaErrorInvalidValue);
        }
        let is_1d = height <= 1 && dpitch == width && spitch == width;
        Ok(GraphNodeKind::Memcpy(MemcpyNodePayload {
            kind,
            src_ptr: src as usize,
            dst_ptr: dst as usize,
            spitch,
            dpitch,
            src_x_bytes: 0,
            src_y: 0,
            src_z: 0,
            dst_x_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            width,
            height: height.max(1),
            depth: 1,
            src_slice_stride: spitch.saturating_mul(height.max(1)),
            dst_slice_stride: dpitch.saturating_mul(height.max(1)),
            is_1d,
        }))
    })
}

pub(crate) fn try_capture_memset(
    dev_ptr: *mut c_void,
    value: c_int,
    count: usize,
    stream: cudaStream_t,
) -> Option<cudaError_t> {
    push_captured_node(stream, || {
        if count > 0 && dev_ptr.is_null() {
            return Err(cudaError_t::cudaErrorInvalidValue);
        }
        if count == 0 {
            return Ok(GraphNodeKind::Empty);
        }
        Ok(GraphNodeKind::Memset(MemsetNodePayload {
            dst: dev_ptr as usize,
            pitch: count,
            value: value as u8 as c_uint,
            element_size: 1,
            width: count,
            height: 1,
        }))
    })
}

pub(crate) fn try_capture_event_record(
    event: cudaEvent_t,
    stream: cudaStream_t,
) -> Option<cudaError_t> {
    if event.is_null() || is_legacy_or_null_stream(stream) {
        return None;
    }
    let skey = stream as usize;
    let ekey = event as usize;
    let Ok(mut reg) = graphs().lock() else {
        return Some(crate::record_error(cudaError_t::cudaErrorUnknown));
    };
    let &cap_id = reg.stream_to_capture.get(&skey)?;
    let frontier = {
        let sess = reg.captures.get_mut(&cap_id)?;
        if sess.status == cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated {
            return Some(crate::record_error(
                cudaError_t::cudaErrorStreamCaptureInvalidated,
            ));
        }
        if !sess.recorded_events.contains(&ekey) {
            sess.recorded_events.push(ekey);
        }
        sess.stream_frontiers
            .get(&skey)
            .cloned()
            .unwrap_or_default()
    };
    reg.event_to_frontier.insert(ekey, (cap_id, skey, frontier));
    Some(cudaError_t::cudaSuccess)
}

pub(crate) fn try_capture_stream_wait_event(
    stream: cudaStream_t,
    event: cudaEvent_t,
    flags: c_uint,
) -> Option<cudaError_t> {
    if event.is_null() || flags != 0 {
        return None;
    }
    let skey = stream as usize;
    let ekey = event as usize;
    let Ok(mut reg) = graphs().lock() else {
        return Some(crate::record_error(cudaError_t::cudaErrorUnknown));
    };
    let ev_entry = reg.event_to_frontier.get(&ekey).cloned();
    let stream_cap = reg.stream_to_capture.get(&skey).copied();

    match (stream_cap, ev_entry) {
        (None, None) => None,
        (Some(cap_id), None) => {
            if let Some(sess) = reg.captures.get(&cap_id)
                && sess.mode == cudaStreamCaptureMode::cudaStreamCaptureModeRelaxed
            {
                Some(cudaError_t::cudaSuccess)
            } else {
                if let Some(sess) = reg.captures.get_mut(&cap_id) {
                    sess.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
                }
                Some(crate::record_error(
                    cudaError_t::cudaErrorStreamCaptureImplicit,
                ))
            }
        }
        (None, Some((cap_id, _src_stream, frontier))) => {
            if is_legacy_or_null_stream(stream) {
                if let Some(sess) = reg.captures.get_mut(&cap_id) {
                    sess.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
                }
                return Some(crate::record_error(
                    cudaError_t::cudaErrorStreamCaptureUnsupported,
                ));
            }
            if let Some(sess) = reg.captures.get_mut(&cap_id) {
                sess.stream_frontiers.insert(skey, frontier);
            }
            reg.stream_to_capture.insert(skey, cap_id);
            Some(cudaError_t::cudaSuccess)
        }
        (Some(s_cap), Some((e_cap, src_stream, frontier))) => {
            if s_cap != e_cap {
                if let Some(sess) = reg.captures.get_mut(&s_cap) {
                    sess.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
                }
                if let Some(sess) = reg.captures.get_mut(&e_cap) {
                    sess.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
                }
                return Some(crate::record_error(
                    cudaError_t::cudaErrorStreamCaptureMerge,
                ));
            }
            if let Some(sess) = reg.captures.get_mut(&s_cap) {
                let target = sess.stream_frontiers.entry(skey).or_default();
                for nid in frontier {
                    if !target.contains(&nid) {
                        target.push(nid);
                    }
                }
                if src_stream != sess.origin_stream {
                    sess.forked_streams.remove(&src_stream);
                }
            }
            Some(cudaError_t::cudaSuccess)
        }
    }
}

// ============================================================================
// Stream Capture Public Runtime API
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn cudaStreamBeginCapture(
    stream: cudaStream_t,
    mode: cudaStreamCaptureMode,
) -> cudaError_t {
    if is_legacy_or_null_stream(stream) {
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureUnsupported);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    if let Err(e) = validate_stream_exists(stream) {
        return e;
    }
    let skey = stream as usize;
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    if reg.stream_to_capture.contains_key(&skey) {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let cap_id = reg.alloc_id();
    let mut frontiers = HashMap::new();
    frontiers.insert(skey, Vec::new());
    reg.captures.insert(
        cap_id,
        CaptureSession {
            id: cap_id,
            origin_stream: skey,
            mode,
            status: cudaStreamCaptureStatus::cudaStreamCaptureStatusActive,
            thread_id: std::thread::current().id(),
            graph: GraphState::new(),
            stream_frontiers: frontiers,
            forked_streams: HashSet::new(),
            recorded_events: Vec::new(),
        },
    );
    reg.stream_to_capture.insert(skey, cap_id);
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaStreamEndCapture(
    stream: cudaStream_t,
    p_graph: *mut cudaGraph_t,
) -> cudaError_t {
    if p_graph.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if is_legacy_or_null_stream(stream) {
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureUnsupported);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    if let Err(e) = validate_stream_exists(stream) {
        return e;
    }

    let skey = stream as usize;
    let cur_tid = std::thread::current().id();
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(&cap_id) = reg.stream_to_capture.get(&skey) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    };
    let (origin_stream, mode, status, thread_id, has_unjoined) = {
        let Some(sess) = reg.captures.get(&cap_id) else {
            return crate::record_error(cudaError_t::cudaErrorInvalidValue);
        };
        (
            sess.origin_stream,
            sess.mode,
            sess.status,
            sess.thread_id,
            !sess.forked_streams.is_empty(),
        )
    };

    if skey != origin_stream {
        if let Some(s) = reg.captures.get_mut(&cap_id) {
            s.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
        }
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureUnmatched);
    }
    if mode != cudaStreamCaptureMode::cudaStreamCaptureModeRelaxed && thread_id != cur_tid {
        if let Some(s) = reg.captures.get_mut(&cap_id) {
            s.status = cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated;
        }
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureWrongThread);
    }
    if status == cudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated {
        reg.cleanup_capture_session(cap_id);
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureInvalidated);
    }
    if has_unjoined {
        reg.cleanup_capture_session(cap_id);
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureUnjoined);
    }

    let sess = reg.captures.remove(&cap_id).expect("session checked above");
    for s in sess.stream_frontiers.keys() {
        if reg.stream_to_capture.get(s).copied() == Some(cap_id) {
            reg.stream_to_capture.remove(s);
        }
    }
    for ev in sess.recorded_events {
        if reg
            .event_to_frontier
            .get(&ev)
            .is_some_and(|(cid, _, _)| *cid == cap_id)
        {
            reg.event_to_frontier.remove(&ev);
        }
    }

    let graph_id = reg.alloc_id();
    for &nid in &sess.graph.node_order {
        reg.node_to_graph.insert(nid, graph_id);
    }
    reg.graphs.insert(graph_id, sess.graph);
    // SAFETY: `p_graph` was checked non-null.
    unsafe { *p_graph = graph_id as cudaGraph_t };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaStreamIsCapturing(
    stream: cudaStream_t,
    p_capture_status: *mut cudaStreamCaptureStatus,
) -> cudaError_t {
    if p_capture_status.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    if let Err(e) = validate_stream_exists(stream) {
        return e;
    }
    if is_legacy_or_null_stream(stream) {
        // SAFETY: `p_capture_status` was checked non-null.
        unsafe { *p_capture_status = cudaStreamCaptureStatus::cudaStreamCaptureStatusNone };
        return cudaError_t::cudaSuccess;
    }
    let Ok(reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let status = reg
        .stream_to_capture
        .get(&(stream as usize))
        .and_then(|cid| reg.captures.get(cid))
        .map_or(cudaStreamCaptureStatus::cudaStreamCaptureStatusNone, |s| {
            s.status
        });
    // SAFETY: `p_capture_status` was checked non-null.
    unsafe { *p_capture_status = status };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaStreamGetCaptureInfo(
    stream: cudaStream_t,
    capture_status_out: *mut cudaStreamCaptureStatus,
    id_out: *mut u64,
) -> cudaError_t {
    if capture_status_out.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    if let Err(e) = validate_stream_exists(stream) {
        return e;
    }
    if is_legacy_or_null_stream(stream) {
        // SAFETY: Checked non-null.
        unsafe { *capture_status_out = cudaStreamCaptureStatus::cudaStreamCaptureStatusNone };
        if !id_out.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *id_out = 0 };
        }
        return cudaError_t::cudaSuccess;
    }
    let Ok(reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let info = reg
        .stream_to_capture
        .get(&(stream as usize))
        .and_then(|cid| reg.captures.get(cid))
        .map(|s| (s.status, s.id));
    let (status, cap_id) =
        info.unwrap_or((cudaStreamCaptureStatus::cudaStreamCaptureStatusNone, 0));
    // SAFETY: `capture_status_out` was checked non-null.
    unsafe { *capture_status_out = status };
    if !id_out.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *id_out = cap_id };
    }
    cudaError_t::cudaSuccess
}

// ============================================================================
// Explicit Graph Construction & Inspection API
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphCreate(p_graph: *mut cudaGraph_t, flags: c_uint) -> cudaError_t {
    if p_graph.is_null() || flags != 0 {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let id = reg.alloc_id();
    reg.graphs.insert(id, GraphState::new());
    // SAFETY: `p_graph` was checked non-null.
    unsafe { *p_graph = id as cudaGraph_t };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaGraphDestroy(graph: cudaGraph_t) -> cudaError_t {
    if graph.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let gid = graph as u64;
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(removed) = reg.graphs.remove(&gid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    for nid in removed.node_order {
        reg.node_to_graph.remove(&nid);
    }
    cudaError_t::cudaSuccess
}

fn add_node_common(
    p_graph_node: *mut cudaGraphNode_t,
    graph: cudaGraph_t,
    p_dependencies: *const cudaGraphNode_t,
    num_dependencies: usize,
    kind: GraphNodeKind,
) -> cudaError_t {
    if p_graph_node.is_null() || graph.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let dep_slice = match validate_deps_slice(p_dependencies, num_dependencies) {
        Ok(s) => s,
        Err(e) => return crate::record_error(e),
    };
    let dep_ids: Vec<u64> = dep_slice.iter().map(|&p| p as u64).collect();
    let gid = graph as u64;
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    if !reg.graphs.contains_key(&gid) {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    }
    let nid = reg.alloc_id();
    let g = reg.graphs.get_mut(&gid).expect("graph checked above");
    if let Err(e) = g.insert_node(nid, kind, &dep_ids) {
        return crate::record_error(e);
    }
    reg.node_to_graph.insert(nid, gid);
    // SAFETY: `p_graph_node` was checked non-null.
    unsafe { *p_graph_node = nid as cudaGraphNode_t };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphAddKernelNode(
    p_graph_node: *mut cudaGraphNode_t,
    graph: cudaGraph_t,
    p_dependencies: *const cudaGraphNode_t,
    num_dependencies: usize,
    p_node_params: *const cudaKernelNodeParams,
) -> cudaError_t {
    if p_node_params.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    // SAFETY: `p_node_params` was checked non-null.
    let params = unsafe { *p_node_params };
    let payload = match build_kernel_payload(&params) {
        Ok(p) => p,
        Err(e) => return crate::record_error(e),
    };
    add_node_common(
        p_graph_node,
        graph,
        p_dependencies,
        num_dependencies,
        GraphNodeKind::Kernel(payload),
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphAddMemcpyNode(
    p_graph_node: *mut cudaGraphNode_t,
    graph: cudaGraph_t,
    p_dependencies: *const cudaGraphNode_t,
    num_dependencies: usize,
    p_copy_params: *const cudaMemcpy3DParms,
) -> cudaError_t {
    if p_copy_params.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    // SAFETY: `p_copy_params` was checked non-null.
    let copy_params = unsafe { *p_copy_params };
    let payload = match build_memcpy3d_payload(&copy_params) {
        Ok(p) => p,
        Err(e) => return crate::record_error(e),
    };
    add_node_common(
        p_graph_node,
        graph,
        p_dependencies,
        num_dependencies,
        GraphNodeKind::Memcpy(payload),
    )
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphAddMemcpyNode1D(
    p_graph_node: *mut cudaGraphNode_t,
    graph: cudaGraph_t,
    p_dependencies: *const cudaGraphNode_t,
    num_dependencies: usize,
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    if kind == cudaMemcpyKind::cudaMemcpyDefault {
        return crate::record_error(cudaError_t::cudaErrorInvalidMemcpyDirection);
    }
    if count > 0 && (dst.is_null() || src.is_null()) {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    add_node_common(
        p_graph_node,
        graph,
        p_dependencies,
        num_dependencies,
        GraphNodeKind::Memcpy(MemcpyNodePayload {
            kind,
            src_ptr: src as usize,
            dst_ptr: dst as usize,
            spitch: count,
            dpitch: count,
            src_x_bytes: 0,
            src_y: 0,
            src_z: 0,
            dst_x_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            width: count,
            height: 1,
            depth: 1,
            src_slice_stride: count,
            dst_slice_stride: count,
            is_1d: true,
        }),
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphAddMemsetNode(
    p_graph_node: *mut cudaGraphNode_t,
    graph: cudaGraph_t,
    p_dependencies: *const cudaGraphNode_t,
    num_dependencies: usize,
    p_memset_params: *const cudaMemsetParams,
) -> cudaError_t {
    if p_memset_params.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    // SAFETY: `p_memset_params` was checked non-null.
    let params = unsafe { *p_memset_params };
    let payload = match build_memset_payload(&params) {
        Ok(p) => p,
        Err(e) => return crate::record_error(e),
    };
    add_node_common(
        p_graph_node,
        graph,
        p_dependencies,
        num_dependencies,
        GraphNodeKind::Memset(payload),
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphAddEmptyNode(
    p_graph_node: *mut cudaGraphNode_t,
    graph: cudaGraph_t,
    p_dependencies: *const cudaGraphNode_t,
    num_dependencies: usize,
) -> cudaError_t {
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    add_node_common(
        p_graph_node,
        graph,
        p_dependencies,
        num_dependencies,
        GraphNodeKind::Empty,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphAddDependencies(
    graph: cudaGraph_t,
    from: *const cudaGraphNode_t,
    to: *const cudaGraphNode_t,
    num_dependencies: usize,
) -> cudaError_t {
    if graph.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if num_dependencies == 0 {
        return cudaError_t::cudaSuccess;
    }
    if from.is_null() || to.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    // SAFETY: `from` and `to` each have `num_dependencies` readable entries.
    let from_slice = unsafe { std::slice::from_raw_parts(from, num_dependencies) };
    // SAFETY: Same as above.
    let to_slice = unsafe { std::slice::from_raw_parts(to, num_dependencies) };
    let gid = graph as u64;
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(g) = reg.graphs.get_mut(&gid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    for (&f, &t) in from_slice.iter().zip(to_slice.iter()) {
        if let Err(e) = g.add_dependency(f as u64, t as u64) {
            return crate::record_error(e);
        }
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphGetNodes(
    graph: cudaGraph_t,
    nodes: *mut cudaGraphNode_t,
    num_nodes: *mut usize,
) -> cudaError_t {
    if graph.is_null() || num_nodes.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let gid = graph as u64;
    let Ok(reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(g) = reg.graphs.get(&gid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let count = g.node_order.len();
    if nodes.is_null() {
        // SAFETY: `num_nodes` was checked non-null.
        unsafe { *num_nodes = count };
        return cudaError_t::cudaSuccess;
    }
    // SAFETY: `num_nodes` was checked non-null.
    let capacity = unsafe { *num_nodes };
    let to_write = capacity.min(count);
    for (i, &nid) in g.node_order.iter().take(to_write).enumerate() {
        // SAFETY: Caller guarantees `nodes` has capacity for `*num_nodes` entries.
        unsafe { *nodes.add(i) = nid as cudaGraphNode_t };
    }
    // SAFETY: `num_nodes` was checked non-null.
    unsafe { *num_nodes = to_write };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphNodeGetType(
    node: cudaGraphNode_t,
    p_type: *mut cudaGraphNodeType,
) -> cudaError_t {
    if node.is_null() || p_type.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let nid = node as u64;
    let Ok(reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(&gid) = reg.node_to_graph.get(&nid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let Some(g) = reg.graphs.get(&gid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let Some(n) = g.nodes.get(&nid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    // SAFETY: `p_type` was checked non-null.
    unsafe { *p_type = n.kind.node_type() };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphKernelNodeGetAttribute(
    h_node: cudaGraphNode_t,
    attr: c_int,
    value_out: *mut cudaKernelNodeAttrValue,
) -> cudaError_t {
    if h_node.is_null() || value_out.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let nid = h_node as u64;
    let Ok(reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(&gid) = reg.node_to_graph.get(&nid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let Some(n) = reg.graphs.get(&gid).and_then(|g| g.nodes.get(&nid)) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let GraphNodeKind::Kernel(ref k) = n.kind else {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    };
    let mut out = cudaKernelNodeAttrValue::default();
    match attr {
        CUDA_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW => {
            out.raw = k.access_policy_window;
        }
        CUDA_LAUNCH_ATTRIBUTE_COOPERATIVE => {
            out.raw[0..4].copy_from_slice(&k.cooperative.to_le_bytes());
        }
        CUDA_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION => {
            out.raw[0..4].copy_from_slice(&k.cluster_dim[0].to_le_bytes());
            out.raw[4..8].copy_from_slice(&k.cluster_dim[1].to_le_bytes());
            out.raw[8..12].copy_from_slice(&k.cluster_dim[2].to_le_bytes());
        }
        CUDA_LAUNCH_ATTRIBUTE_PRIORITY => {
            out.raw[0..4].copy_from_slice(&k.priority.to_le_bytes());
        }
        _ => return crate::record_error(cudaError_t::cudaErrorInvalidValue),
    }
    // SAFETY: `value_out` was checked non-null.
    unsafe { *value_out = out };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphKernelNodeSetAttribute(
    h_node: cudaGraphNode_t,
    attr: c_int,
    value: *const cudaKernelNodeAttrValue,
) -> cudaError_t {
    if h_node.is_null() || value.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    // SAFETY: `value` was checked non-null.
    let val = unsafe { *value };
    let nid = h_node as u64;
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(&gid) = reg.node_to_graph.get(&nid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let Some(n) = reg.graphs.get_mut(&gid).and_then(|g| g.nodes.get_mut(&nid)) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let GraphNodeKind::Kernel(ref mut k) = n.kind else {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    };
    match attr {
        CUDA_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW => {
            k.access_policy_window = val.raw;
        }
        CUDA_LAUNCH_ATTRIBUTE_COOPERATIVE => {
            let coop = i32::from_le_bytes([val.raw[0], val.raw[1], val.raw[2], val.raw[3]]);
            if coop != 0 {
                return crate::record_error(cudaError_t::cudaErrorNotSupported);
            }
            k.cooperative = 0;
        }
        CUDA_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION => {
            let x = u32::from_le_bytes([val.raw[0], val.raw[1], val.raw[2], val.raw[3]]);
            let y = u32::from_le_bytes([val.raw[4], val.raw[5], val.raw[6], val.raw[7]]);
            let z = u32::from_le_bytes([val.raw[8], val.raw[9], val.raw[10], val.raw[11]]);
            if x.saturating_mul(y).saturating_mul(z) > 1 {
                return crate::record_error(cudaError_t::cudaErrorNotSupported);
            }
            k.cluster_dim = [x.max(1), y.max(1), z.max(1)];
        }
        CUDA_LAUNCH_ATTRIBUTE_PRIORITY => {
            k.priority = i32::from_le_bytes([val.raw[0], val.raw[1], val.raw[2], val.raw[3]]);
        }
        _ => return crate::record_error(cudaError_t::cudaErrorInvalidValue),
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphKernelNodeSetParams(
    node: cudaGraphNode_t,
    p_node_params: *const cudaKernelNodeParams,
) -> cudaError_t {
    if node.is_null() || p_node_params.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    // SAFETY: `p_node_params` was checked non-null.
    let params = unsafe { *p_node_params };
    let new_payload = match build_kernel_payload(&params) {
        Ok(p) => p,
        Err(e) => return crate::record_error(e),
    };
    let nid = node as u64;
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(&gid) = reg.node_to_graph.get(&nid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let Some(n) = reg.graphs.get_mut(&gid).and_then(|g| g.nodes.get_mut(&nid)) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let GraphNodeKind::Kernel(ref mut k) = n.kind else {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    };
    *k = KernelNodePayload {
        cooperative: k.cooperative,
        cluster_dim: k.cluster_dim,
        priority: k.priority,
        access_policy_window: k.access_policy_window,
        ..new_payload
    };
    cudaError_t::cudaSuccess
}

// ============================================================================
// Graph Instantiation, Update & Execution
// ============================================================================

fn build_exec_snapshot(g: &GraphState) -> Result<GraphExecState, cudaError_t> {
    let order = g.topological_sort()?;
    let topo_nodes = order
        .into_iter()
        .filter_map(|nid| {
            g.nodes.get(&nid).map(|n| ExecNodeSnapshot {
                id: n.id,
                deps: n.deps.clone(),
                kind: n.kind.clone(),
            })
        })
        .collect();
    Ok(GraphExecState { topo_nodes })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphInstantiate(
    p_graph_exec: *mut cudaGraphExec_t,
    graph: cudaGraph_t,
    p_error_node: *mut cudaGraphNode_t,
    p_log_buffer: *mut c_char,
    buffer_size: usize,
) -> cudaError_t {
    if !p_error_node.is_null() {
        // SAFETY: `p_error_node` was checked non-null.
        unsafe { *p_error_node = ptr::null_mut() };
    }
    if !p_log_buffer.is_null() && buffer_size > 0 {
        // SAFETY: `p_log_buffer` is writable for `buffer_size` > 0 bytes.
        unsafe { *p_log_buffer = 0 };
    }
    // SAFETY: Delegates directly to `cudaGraphInstantiateWithFlags`.
    unsafe { cudaGraphInstantiateWithFlags(p_graph_exec, graph, 0) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphInstantiateWithFlags(
    p_graph_exec: *mut cudaGraphExec_t,
    graph: cudaGraph_t,
    flags: u64,
) -> cudaError_t {
    if p_graph_exec.is_null() || graph.is_null() || flags != 0 {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    let gid = graph as u64;
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(g) = reg.graphs.get(&gid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let exec_state = match build_exec_snapshot(g) {
        Ok(s) => s,
        Err(e) => return crate::record_error(e),
    };
    let exec_id = reg.alloc_id();
    reg.execs.insert(exec_id, exec_state);
    // SAFETY: `p_graph_exec` was checked non-null.
    unsafe { *p_graph_exec = exec_id as cudaGraphExec_t };
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphExecUpdate(
    h_graph_exec: cudaGraphExec_t,
    h_graph: cudaGraph_t,
    h_error_node_out: *mut cudaGraphNode_t,
    update_result_out: *mut cudaGraphExecUpdateResult,
) -> cudaError_t {
    if h_graph_exec.is_null() || h_graph.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let exec_id = h_graph_exec as u64;
    let gid = h_graph as u64;
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    let Some(g) = reg.graphs.get(&gid) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };
    let new_exec = match build_exec_snapshot(g) {
        Ok(s) => s,
        Err(e) => {
            if !update_result_out.is_null() {
                // SAFETY: Checked non-null.
                unsafe {
                    *update_result_out =
                        cudaGraphExecUpdateResult::cudaGraphExecUpdateErrorTopologyChanged;
                }
            }
            return crate::record_error(e);
        }
    };
    let Some(cur_exec) = reg.execs.get_mut(&exec_id) else {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    };

    if cur_exec.topo_nodes.len() != new_exec.topo_nodes.len() {
        if !h_error_node_out.is_null() {
            let err_nid = new_exec
                .topo_nodes
                .get(cur_exec.topo_nodes.len())
                .map_or(0, |n| n.id);
            // SAFETY: Checked non-null.
            unsafe { *h_error_node_out = err_nid as cudaGraphNode_t };
        }
        if !update_result_out.is_null() {
            // SAFETY: Checked non-null.
            unsafe {
                *update_result_out =
                    cudaGraphExecUpdateResult::cudaGraphExecUpdateErrorTopologyChanged;
            }
        }
        return crate::record_error(cudaError_t::cudaErrorGraphExecUpdateFailure);
    }

    // Build index mapping so equivalent isomorphic graphs match topology & edge structure.
    let old_idx_by_id: HashMap<u64, usize> = cur_exec
        .topo_nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();
    let new_idx_by_id: HashMap<u64, usize> = new_exec
        .topo_nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();

    for (old_n, new_n) in cur_exec.topo_nodes.iter().zip(new_exec.topo_nodes.iter()) {
        if old_n.kind.node_type() != new_n.kind.node_type() {
            if !h_error_node_out.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *h_error_node_out = new_n.id as cudaGraphNode_t };
            }
            if !update_result_out.is_null() {
                // SAFETY: Checked non-null.
                unsafe {
                    *update_result_out =
                        cudaGraphExecUpdateResult::cudaGraphExecUpdateErrorNodeTypeChanged;
                }
            }
            return crate::record_error(cudaError_t::cudaErrorGraphExecUpdateFailure);
        }
        let mut old_dep_idx: Vec<usize> = old_n
            .deps
            .iter()
            .filter_map(|d| old_idx_by_id.get(d).copied())
            .collect();
        let mut new_dep_idx: Vec<usize> = new_n
            .deps
            .iter()
            .filter_map(|d| new_idx_by_id.get(d).copied())
            .collect();
        old_dep_idx.sort_unstable();
        new_dep_idx.sort_unstable();
        if old_dep_idx != new_dep_idx {
            if !h_error_node_out.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *h_error_node_out = new_n.id as cudaGraphNode_t };
            }
            if !update_result_out.is_null() {
                // SAFETY: Checked non-null.
                unsafe {
                    *update_result_out =
                        cudaGraphExecUpdateResult::cudaGraphExecUpdateErrorTopologyChanged;
                }
            }
            return crate::record_error(cudaError_t::cudaErrorGraphExecUpdateFailure);
        }
    }

    *cur_exec = new_exec;
    if !h_error_node_out.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *h_error_node_out = ptr::null_mut() };
    }
    if !update_result_out.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *update_result_out = cudaGraphExecUpdateResult::cudaGraphExecUpdateSuccess };
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub extern "C" fn cudaGraphExecDestroy(graph_exec: cudaGraphExec_t) -> cudaError_t {
    if graph_exec.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    let Ok(mut reg) = graphs().lock() else {
        return crate::record_error(cudaError_t::cudaErrorUnknown);
    };
    if reg.execs.remove(&(graph_exec as u64)).is_none() {
        return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
    }
    cudaError_t::cudaSuccess
}

fn execute_memcpy_node(m: &MemcpyNodePayload, stream: cudaStream_t) -> cudaError_t {
    if m.width == 0 || m.height == 0 || m.depth == 0 {
        return cudaError_t::cudaSuccess;
    }
    if m.is_1d {
        // SAFETY: Validated node parameters; stream validated before graph launch.
        return unsafe {
            crate::execute_memcpy_1d_direct(
                m.dst_ptr as *mut c_void,
                m.src_ptr as *const c_void,
                m.width,
                m.kind,
                stream,
            )
        };
    }
    for z in 0..m.depth {
        let src_slice_off = (m.src_z + z)
            .saturating_mul(m.src_slice_stride)
            .saturating_add(m.src_y.saturating_mul(m.spitch))
            .saturating_add(m.src_x_bytes);
        let dst_slice_off = (m.dst_z + z)
            .saturating_mul(m.dst_slice_stride)
            .saturating_add(m.dst_y.saturating_mul(m.dpitch))
            .saturating_add(m.dst_x_bytes);
        let src_addr = (m.src_ptr as u64).saturating_add(src_slice_off as u64) as *const c_void;
        let dst_addr = (m.dst_ptr as u64).saturating_add(dst_slice_off as u64) as *mut c_void;
        // SAFETY: Validated slice bounds and pitches when constructing node.
        let rc = unsafe {
            crate::execute_memcpy_2d_direct(
                dst_addr, m.dpitch, src_addr, m.spitch, m.width, m.height, m.kind, stream,
            )
        };
        if rc != cudaError_t::cudaSuccess {
            return rc;
        }
    }
    cudaError_t::cudaSuccess
}

fn execute_memset_node(ms: &MemsetNodePayload) -> cudaError_t {
    let row_bytes = ms.width * ms.element_size as usize;
    let contiguous = ms.height == 1 || ms.pitch == 0 || ms.pitch == row_bytes;
    let run_one = |addr: CUdeviceptr, elem_count: usize| -> CUresult {
        match ms.element_size {
            1 => cuMemsetD8_v2(addr, ms.value as u8, elem_count),
            2 => cuMemsetD16_v2(addr, ms.value as u16, elem_count),
            4 => cuMemsetD32_v2(addr, ms.value, elem_count),
            _ => CUresult::CUDA_ERROR_INVALID_VALUE,
        }
    };
    if contiguous {
        let rc = run_one(ms.dst as CUdeviceptr, ms.width * ms.height);
        return crate::map_cu(rc);
    }
    for r in 0..ms.height {
        let addr = (ms.dst as u64).saturating_add((r * ms.pitch) as u64);
        let rc = run_one(addr, ms.width);
        if rc != CUresult::CUDA_SUCCESS {
            return crate::map_cu(rc);
        }
    }
    cudaError_t::cudaSuccess
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cudaGraphLaunch(
    graph_exec: cudaGraphExec_t,
    stream: cudaStream_t,
) -> cudaError_t {
    if graph_exec.is_null() {
        return crate::record_error(cudaError_t::cudaErrorInvalidValue);
    }
    if let Err(e) = crate::ensure_primary_context() {
        return e;
    }
    if invalidate_capture_if_active(stream) {
        return crate::record_error(cudaError_t::cudaErrorStreamCaptureUnsupported);
    }
    if let Err(e) = validate_stream_exists(stream) {
        return e;
    }
    let snapshot = {
        let Ok(reg) = graphs().lock() else {
            return crate::record_error(cudaError_t::cudaErrorUnknown);
        };
        let Some(exec) = reg.execs.get(&(graph_exec as u64)) else {
            return crate::record_error(cudaError_t::cudaErrorInvalidResourceHandle);
        };
        exec.topo_nodes.clone()
    };

    for node in snapshot {
        match node.kind {
            GraphNodeKind::Empty => {}
            GraphNodeKind::Kernel(mut k) => {
                let mut param_ptrs: Vec<*mut c_void> = k
                    .param_bytes
                    .iter_mut()
                    .map(|buf| buf.as_mut_ptr().cast::<c_void>())
                    .collect();
                let params_ptr = if param_ptrs.is_empty() {
                    ptr::null_mut()
                } else {
                    param_ptrs.as_mut_ptr()
                };
                // SAFETY: `param_bytes` owns storage for every kernel argument until `cuLaunchKernel` returns.
                let rc = unsafe {
                    cuLaunchKernel(
                        k.resolved_func as CUfunction,
                        k.grid_dim.x,
                        k.grid_dim.y,
                        k.grid_dim.z,
                        k.block_dim.x,
                        k.block_dim.y,
                        k.block_dim.z,
                        k.shared_mem_bytes,
                        stream,
                        params_ptr,
                        ptr::null_mut(),
                    )
                };
                if rc != CUresult::CUDA_SUCCESS {
                    let _ = k.raw_func;
                    return crate::map_cu(rc);
                }
            }
            GraphNodeKind::Memcpy(m) => {
                let rc = execute_memcpy_node(&m, stream);
                if rc != cudaError_t::cudaSuccess {
                    return rc;
                }
            }
            GraphNodeKind::Memset(ms) => {
                let rc = execute_memset_node(&ms);
                if rc != cudaError_t::cudaSuccess {
                    return rc;
                }
            }
        }
    }
    cudaError_t::cudaSuccess
}
