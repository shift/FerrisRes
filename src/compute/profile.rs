//! Optional per-kernel GPU timing.
//!
//! Off unless `FERRISRES_KERNEL_PROFILE=1` is in the environment and the
//! adapter exposes timestamp queries. Every instrumented compute pass writes a
//! begin/end timestamp into one query set; at each submission boundary the
//! written range is resolved into a staging buffer and added to a per-label
//! accumulator. Nothing polls the device per kernel, so a profiled step is the
//! same command stream as an unprofiled one (save for the two timestamp
//! commands) and the numbers attribute real GPU time rather than launch
//! overhead.
//!
//! The query set is sized for one step. If a submission records more passes
//! than it holds, recording stops for that submission and the report says so;
//! it never wraps around and silently attributes one kernel's time to another.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoder, ComputePassTimestampWrites, Device,
    Features, QuerySet, QueryType, Queue,
};

/// Wgpu caps one query set at 4096 queries, i.e. 2048 passes per submission.
/// A single submission at the real shape (one rebuilt visit, no router
/// readback) records fewer than 400, so the cap is not reached; if it were,
/// recording stops and the report says so rather than misattributing time.
const CAPACITY: u32 = 4096;

static ENABLED: AtomicBool = AtomicBool::new(false);
static STATE: OnceLock<State> = OnceLock::new();

struct State {
    query_set: QuerySet,
    resolve: Buffer,
    staging: Buffer,
    /// Label + matmul shape for each recorded pass, in index order.
    pending: Mutex<Vec<Pass>>,
    /// Next free timestamp index in the current submission.
    next: Mutex<u32>,
    totals: Mutex<BTreeMap<&'static str, Stat>>,
    /// Set when one submission needed more timestamps than `CAPACITY`.
    truncated: AtomicBool,
    /// Number of passes whose timestamps were read back.
    collected: Mutex<u64>,
}

#[derive(Clone, Copy)]
struct Pass {
    label: &'static str,
    m: u32,
    k: u32,
    n: u32,
    /// Set when this pass is a matrix product (GFLOP/s is reported for it).
    matmul: bool,
}

#[derive(Clone, Copy, Default)]
struct Stat {
    ms: f64,
    calls: u64,
    flops: f64,
}

/// A recorded pass handle. Carries the query indices so the caller does not
/// need to know the query set layout.
#[derive(Clone, Copy)]
pub struct Token {
    begin: u32,
    end: u32,
}

/// Enable profiling for this process if the adapter and environment allow it.
///
/// Called by the kernel types that own a device. Idempotent: the first call
/// that sees `FERRISRES_KERNEL_PROFILE=1` creates the query set, later calls
/// only refresh the feature check.
pub fn init(device: &Device) {
    let requested = std::env::var_os("FERRISRES_KERNEL_PROFILE").is_some_and(|v| v != "0");
    if !requested {
        return;
    }
    let supported = device
        .features()
        .contains(Features::TIMESTAMP_QUERY_INSIDE_PASSES);
    if !supported {
        tracing::warn!(
            event = "kernel_profile_unsupported",
            "FERRISRES_KERNEL_PROFILE is set but the adapter has no TIMESTAMP_QUERY_INSIDE_PASSES"
        );
        return;
    }
    STATE.get_or_init(|| {
        let bytes = CAPACITY as u64 * 8;
        State {
            query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("kernel_profile_queries"),
                ty: QueryType::Timestamp,
                count: CAPACITY,
            }),
            resolve: device.create_buffer(&BufferDescriptor {
                label: Some("kernel_profile_resolve"),
                size: bytes,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            staging: device.create_buffer(&BufferDescriptor {
                label: Some("kernel_profile_staging"),
                size: bytes,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            pending: Mutex::new(Vec::new()),
            next: Mutex::new(0),
            totals: Mutex::new(BTreeMap::new()),
            truncated: AtomicBool::new(false),
            collected: Mutex::new(0),
        }
    });
    ENABLED.store(true, Ordering::Relaxed);
}

/// True when a label will actually be recorded.
pub fn active() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// True when the environment asks for profiling, whether or not the adapter
/// ended up supporting it.
pub fn requested() -> bool {
    std::env::var_os("FERRISRES_KERNEL_PROFILE").is_some_and(|v| v != "0")
}

/// Record the start of a pass. `dims` is `(m, k, n)` for a matrix product and
/// `(elements, 0, 0)` otherwise; `matmul` selects the FLOP report.
pub fn begin(label: &'static str, dims: (u32, u32, u32), matmul: bool) -> Option<Token> {
    if !ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    let state = STATE.get()?;
    let mut next = state.next.lock().unwrap();
    if *next + 2 > CAPACITY {
        state.truncated.store(true, Ordering::Relaxed);
        return None;
    }
    let begin = *next;
    let end = begin + 1;
    *next += 2;
    drop(next);
    state.pending.lock().unwrap().push(Pass {
        label,
        m: dims.0,
        k: dims.1,
        n: dims.2,
        matmul,
    });
    Some(Token { begin, end })
}

/// Timestamp writes for a compute-pass descriptor.
pub fn writes(token: Option<Token>) -> Option<ComputePassTimestampWrites<'static>> {
    let token = token?;
    let state = STATE.get()?;
    Some(ComputePassTimestampWrites {
        query_set: &state.query_set,
        beginning_of_pass_write_index: Some(token.begin),
        end_of_pass_write_index: Some(token.end),
    })
}

/// Resolve every timestamp recorded since the last submission into the staging
/// buffer. Call once per command encoder, immediately before `finish()`.
pub fn resolve(encoder: &mut CommandEncoder) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let Some(state) = STATE.get() else { return };
    let next = *state.next.lock().unwrap();
    if next == 0 {
        return;
    }
    encoder.resolve_query_set(&state.query_set, 0..next, &state.resolve, 0);
    encoder.copy_buffer_to_buffer(&state.resolve, 0, &state.staging, 0, next as u64 * 8);
}

/// Read back the resolved timestamps after the submission has completed and add
/// them to the per-label totals. Call after `device.poll(wait)`.
pub fn drain(device: &Device, queue: &Queue) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let Some(state) = STATE.get() else { return };
    let next = {
        let mut guard = state.next.lock().unwrap();
        let n = *guard;
        *guard = 0;
        n
    };
    if next == 0 {
        return;
    }
    let passes = state.pending.lock().unwrap().clone();
    state.pending.lock().unwrap().clear();

    let staging = state.staging.slice(0..next as u64 * 8);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    if rx.recv().ok().and_then(|r| r.ok()).is_none() {
        return;
    }
    let ticks: Vec<u64> = {
        let view = staging.get_mapped_range();
        bytemuck::cast_slice::<u8, u64>(&view).to_vec()
    };
    state.staging.unmap();

    let period = queue.get_timestamp_period() as f64;
    let mut totals = state.totals.lock().unwrap();
    let pairs = next / 2;
    for (i, pass) in passes.iter().enumerate().take(pairs as usize) {
        let begin = ticks[i * 2];
        let end = ticks[i * 2 + 1];
        let ms = (end.saturating_sub(begin)) as f64 * period / 1e6;
        let entry = totals.entry(pass.label).or_default();
        entry.ms += ms;
        entry.calls += 1;
        if pass.matmul {
            entry.flops += 2.0 * pass.m as f64 * pass.k as f64 * pass.n as f64;
        }
    }
    *state.collected.lock().unwrap() += pairs as u64;
}

/// One reported kernel.
#[derive(Debug, Clone)]
pub struct Row {
    pub label: &'static str,
    pub calls: u64,
    pub ms: f64,
    pub gflops: Option<f64>,
}

/// Every kernel seen so far, descending by total time.
pub fn rows() -> Vec<Row> {
    let Some(state) = STATE.get() else {
        return Vec::new();
    };
    if !ENABLED.load(Ordering::Relaxed) {
        return Vec::new();
    }
    let totals = state.totals.lock().unwrap();
    let mut rows: Vec<Row> = totals
        .iter()
        .map(|(label, stat)| Row {
            label,
            calls: stat.calls,
            ms: stat.ms,
            gflops: if stat.flops > 0.0 && stat.ms > 0.0 {
                Some(stat.flops / (stat.ms / 1000.0) / 1e9)
            } else {
                None
            },
        })
        .collect();
    rows.sort_by(|a, b| b.ms.partial_cmp(&a.ms).unwrap_or(std::cmp::Ordering::Equal));
    rows
}

/// Forget every accumulated total (but keep the query set allocated).
pub fn reset_totals() {
    if let Some(state) = STATE.get() {
        state.totals.lock().unwrap().clear();
        *state.collected.lock().unwrap() = 0;
        state.truncated.store(false, Ordering::Relaxed);
    }
}

pub fn truncated() -> bool {
    STATE
        .get()
        .is_some_and(|s| s.truncated.load(Ordering::Relaxed))
}

/// Render a report table, or the reason there is none.
pub fn report(title: &str) -> String {
    if !ENABLED.load(Ordering::Relaxed) {
        return format!("{title}: kernel profiling is off (set FERRISRES_KERNEL_PROFILE=1)");
    }
    let rows = rows();
    if rows.is_empty() {
        return format!("{title}: no timestamps collected");
    }
    let total: f64 = rows.iter().map(|r| r.ms).sum();
    let mut out = String::new();
    out.push_str(&format!(
        "{title}: {:.1} ms over {} kernels\n{:38} {:>10} {:>7} {:>10} {:>10}\n",
        total,
        rows.len(),
        "kernel",
        "total_ms",
        "calls",
        "ms/call",
        "GFLOP/s"
    ));
    for row in rows.iter().take(24) {
        let gflops = row
            .gflops
            .map(|g| format!("{g:.1}"))
            .unwrap_or_else(|| "-".to_string());
        out.push_str(&format!(
            "{:38} {:>10.2} {:>7} {:>10.3} {:>10}\n",
            row.label,
            row.ms,
            row.calls,
            row.ms / row.calls.max(1) as f64,
            gflops
        ));
    }
    if truncated() {
        out.push_str("(timestamp capacity exceeded; some passes were not timed)\n");
    }
    out
}
