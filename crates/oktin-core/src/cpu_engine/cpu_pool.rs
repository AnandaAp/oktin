use super::*;
use oktin_loader::TensorDtype;
use oktin_quant::quant_ladder::f16_bits_to_f32;
use std::borrow::Cow;

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bfloat16` bits.
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        // Preserve Inf/NaN payload as quiet NaN if non-zero mantissa.
        return if (bits & 0x007F_FFFF) != 0 {
            ((bits >> 16) as u16) | 0x0040
        } else {
            (bits >> 16) as u16
        };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

pub(crate) fn to_bf16_bytes<'a>(
    name: &str,
    dtype: TensorDtype,
    raw: &'a [u8],
) -> Result<Cow<'a, [u8]>, String> {
    match dtype {
        TensorDtype::BF16 => Ok(Cow::Borrowed(raw)),
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len());
            for c in raw.as_chunks::<2>().0 {
                let f = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CPU backend (expected BF16, F16, or F32)"
        )),
    }
}

pub(crate) fn decode_tensor_to_f32(
    name: &str,
    dtype: TensorDtype,
    raw: &[u8],
) -> Result<Vec<f32>, String> {
    match dtype {
        TensorDtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd BF16 byte length {}",
                    raw.len()
                ));
            }
            Ok(decode_bf16(raw))
        }
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CPU backend (expected BF16, F16, or F32)"
        )),
    }
}

/// Maximum number of prompt tokens processed together in one batched prefill step.
pub(crate) const PREFILL_CHUNK: usize = 64;
/// Minimum rows handled by one pool task (keeps scheduling overhead below the useful work).
pub(crate) const MIN_ROWS_PER_TASK: usize = 16;
/// Default repetition penalty, identical to the CUDA engine so CPU, GPU and Hybrid agree.
pub(crate) const DEFAULT_REPETITION_PENALTY: f32 = 1.12;
pub(crate) const DEFAULT_REPETITION_WINDOW: usize = 128;

pub use oktin_backend::math::{SamplingConfig, sample_logits};

/// Returns the number of worker threads used for CPU inference.
///
/// Reserves 1 physical core for OS/desktop responsiveness on 4+ core machines (`cores - 1`)
/// to avoid compositor stutter without giving up decode bandwidth. Override with `OKTIN_THREADS=<n>`.
pub fn cpu_threads() -> usize {
    cpu_pool()
        .map(|p| p.current_num_threads())
        .unwrap_or_else(rayon::current_num_threads)
}

static DECODE_POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();

fn decode_width(value: Option<&str>, main_threads: usize) -> Option<usize> {
    if matches!(value, Some("auto" | "workload")) && main_threads >= 2 {
        return Some(main_threads / 2);
    }
    value?
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0 && n < main_threads)
}

#[derive(Clone, Copy, PartialEq)]
enum DecodeMode {
    Fixed,
    Auto,
    Workload,
}

static DECODE_MODE: OnceLock<DecodeMode> = OnceLock::new();

pub(super) fn workload_decode() -> bool {
    decode_pool().is_some() && DECODE_MODE.get() == Some(&DecodeMode::Workload)
}

fn decode_pool() -> Option<&'static rayon::ThreadPool> {
    DECODE_POOL
        .get_or_init(|| {
            let value = std::env::var("OKTIN_DECODE_THREADS").ok();
            DECODE_MODE.get_or_init(|| match value.as_deref() {
                Some("workload") => DecodeMode::Workload,
                Some("auto") => DecodeMode::Auto,
                _ => DecodeMode::Fixed,
            });
            let n = decode_width(value.as_deref(), main_pool()?.current_num_threads())?;
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("oktin-decode-{i}"))
                .build()
                .ok()
        })
        .as_ref()
}

pub(super) fn automatic_decode() -> bool {
    decode_pool().is_some() && DECODE_MODE.get() != Some(&DecodeMode::Fixed)
}

static PREFILL_POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();

pub(super) fn prefill_candidate() -> Option<&'static rayon::ThreadPool> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var("OKTIN_PREFILL_THREADS").as_deref() == Ok("auto")) {
        return None;
    }
    let width = main_pool()?.current_num_threads() / 2;
    if width == 0 {
        return None;
    }
    if let Some(pool) = decode_pool().filter(|p| p.current_num_threads() == width) {
        return Some(pool);
    }
    PREFILL_POOL
        .get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(width)
                .thread_name(|i| format!("oktin-prefill-{i}"))
                .build()
                .ok()
        })
        .as_ref()
}

// Sample each width once for warmup, then alternate the order of three pairs.
// Keep separate state per engine and stage. Skip timing between probe windows.
#[derive(Default)]
pub(crate) struct WorkerTuner {
    pub(super) step: usize,
    times: [[std::time::Duration; 3]; 2],
    smaller: bool,
    settled: usize,
    refreshing: bool,
    adaptive: bool,
    extra_hold: usize,
}

impl WorkerTuner {
    const ORDER: [bool; 8] = [false, true, false, true, true, false, false, true];

    const HOLD: usize = 64;

    fn next_sample(&mut self) -> Option<bool> {
        if self.step == Self::ORDER.len() {
            if self.settled < Self::HOLD + self.extra_hold {
                self.settled += 1;
                return None;
            }
            // Both pools are warm. Recheck in ABBA order to limit drift.
            self.step = 2;
            self.settled = 0;
            self.refreshing = true;
        }
        Some(Self::ORDER[self.step])
    }

    fn record(&mut self, elapsed: std::time::Duration) {
        if self.step >= 2 {
            self.times[Self::ORDER[self.step] as usize][(self.step - 2) / 2] = elapsed;
        }
        self.step += 1;
        if self.step == 6 {
            // A clear winner must take both pairs by at least 20% in latency.
            // On a noisy refresh, retain the current selection.
            let faster = |a: usize, b: usize| {
                (0..2).all(|i| {
                    let x = self.times[a][i].as_nanos();
                    let y = self.times[b][i].as_nanos();
                    x < y && 5 * x <= 4 * y
                })
            };
            let winner = if faster(1, 0) {
                Some(true)
            } else if faster(0, 1) {
                Some(false)
            } else {
                None
            };
            if self.refreshing && self.adaptive {
                // Extend only after the incumbent wins again and both pools
                // have repeatable timings. Never use the stale third pair.
                let stable = self.times.iter().all(|row| {
                    let a = row[0].as_nanos();
                    let b = row[1].as_nanos();
                    a.min(b) > 0 && 10 * a.abs_diff(b) <= a.min(b)
                });
                self.extra_hold = if winner == Some(self.smaller) && stable {
                    (Self::HOLD + 2 * self.extra_hold).min(3 * Self::HOLD)
                } else {
                    0
                };
            }
            if let Some(smaller) = winner {
                self.smaller = smaller;
            } else if !self.refreshing {
                return;
            }
            self.step = Self::ORDER.len();
            return;
        }
        if self.step == Self::ORDER.len() {
            for row in &mut self.times {
                row.sort_unstable();
            }
            self.smaller = self.times[1][1] < self.times[0][1];
        }
    }

    pub(crate) fn run<R: Send>(&mut self, f: impl FnOnce() -> R + Send) -> R {
        if let Some(pool) = decode_pool().filter(|_| DECODE_MODE.get() != Some(&DecodeMode::Fixed))
        {
            self.adaptive = workload_decode();
            self.compare(pool, f)
        } else {
            run_decode(f)
        }
    }

    pub(super) fn compare<R: Send>(
        &mut self,
        candidate: &rayon::ThreadPool,
        f: impl FnOnce() -> R + Send,
    ) -> R {
        if rayon::current_thread_index().is_some() {
            return run_in_cpu_pool(f);
        }
        let sample = self.next_sample();
        let start = sample.map(|_| std::time::Instant::now());
        let result = if sample.unwrap_or(self.smaller) {
            candidate.install(f)
        } else {
            run_in_cpu_pool(f)
        };
        if let Some(t) = start {
            self.record(t.elapsed());
        }
        result
    }
}

#[test]
fn adaptive_hold_is_bounded_and_resets_on_noise_or_reversal() {
    let mut tuner = WorkerTuner {
        adaptive: true,
        ..Default::default()
    };
    for ms in [1, 1, 20, 10, 10, 20] {
        tuner.record(std::time::Duration::from_millis(ms));
    }
    for (hold, window, expected) in [
        (64, [20, 10, 11, 22], true),
        (128, [20, 10, 10, 20], true),
        (256, [20, 10, 10, 20], true),
        (256, [20, 10, 10, 23], true),
        (64, [20, 10, 10, 20], true),
        (128, [10, 20, 10, 20], true),
        (64, [20, 10, 10, 20], true),
        (128, [10, 20, 20, 10], false),
        (64, [10, 20, 20, 10], false),
    ] {
        for _ in 0..hold {
            assert_eq!(tuner.next_sample(), None);
        }
        for (ms, small) in window.into_iter().zip([false, true, true, false]) {
            assert_eq!(tuner.next_sample(), Some(small));
            tuner.record(std::time::Duration::from_millis(ms));
        }
        assert_eq!(tuner.smaller, expected);
    }
}

#[test]
fn stable_calibration_reduces_timed_calls_only_for_workload() {
    for (adaptive, expected) in [(false, 64), (true, 26)] {
        let mut tuner = WorkerTuner {
            adaptive,
            ..Default::default()
        };
        let mut timed = 0;
        for _ in 0..1024 {
            if let Some(small) = tuner.next_sample() {
                timed += 1;
                tuner.record(std::time::Duration::from_millis(if small {
                    20
                } else {
                    10
                }));
            }
        }
        assert_eq!(timed, expected);
        assert!(!tuner.smaller);
    }
}

#[test]
fn worker_tuner_early_exit_and_recheck() {
    let mut t = WorkerTuner::default();
    for (window, expected) in [
        ([10, 8, 7, 10], true),
        ([10, 8, 11, 9], true),
        ([7, 10, 10, 8], false),
    ] {
        if t.step == 0 {
            for _ in 0..2 {
                assert!(t.next_sample().is_some());
                t.record(std::time::Duration::ZERO);
            }
        } else {
            for _ in 0..WorkerTuner::HOLD {
                assert_eq!(t.next_sample(), None);
            }
        }
        for (ms, small) in window.into_iter().zip([false, true, true, false]) {
            assert_eq!(t.next_sample(), Some(small));
            t.record(std::time::Duration::from_millis(ms));
        }
        assert_eq!(t.step, 8);
        assert_eq!(t.smaller, expected);
    }
}

#[test]
fn auto_uses_medians_and_keeps_main_on_ties() {
    assert_eq!(decode_width(Some("workload"), 1), None);
    assert_eq!(decode_width(Some("workload"), 5), Some(2));
    assert_eq!(decode_width(Some("auto"), 1), None);
    assert_eq!(decode_width(Some("auto"), 5), Some(2));
    for (small, expected) in [(9, true), (10, false), (11, false)] {
        let mut tuner = WorkerTuner::default();
        for ms in [0, 100, 10, small, 1000, 10, 1, small] {
            tuner.record(std::time::Duration::from_millis(ms));
        }
        assert_eq!(tuner.smaller, expected);
    }
}

pub(crate) fn run_decode<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if let Some(pool) = decode_pool()
        && rayon::current_thread_index().is_none()
    {
        return pool.install(f);
    }
    run_in_cpu_pool(f)
}

pub(crate) fn cpu_pool() -> Option<&'static rayon::ThreadPool> {
    if let Some(Some(pool)) = DECODE_POOL.get()
        && pool.current_thread_index().is_some()
    {
        return Some(pool);
    }
    if let Some(Some(pool)) = PREFILL_POOL.get()
        && pool.current_thread_index().is_some()
    {
        return Some(pool);
    }
    main_pool()
}

#[test]
fn decode_width_only_accepts_a_smaller_positive_pool() {
    for value in [
        None,
        Some(""),
        Some("0"),
        Some("4"),
        Some("5"),
        Some("-1"),
        Some("bad"),
    ] {
        assert_eq!(decode_width(value, 4), None);
    }
    assert_eq!(decode_width(Some("2"), 4), Some(2));
    assert_eq!(decode_width(Some("1"), 1), None);
}

#[test]
fn auto_calibration_is_bounded_and_skips_nested_work() {
    const CHILD: &str = "OKTIN_TEST_AUTO_POOLS";
    if std::env::var_os(CHILD).is_none() {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .arg("auto_calibration_is_bounded_and_skips_nested_work")
                .env(CHILD, "1")
                .env("OKTIN_THREADS", "4")
                .env("OKTIN_DECODE_THREADS", "auto")
                .status()
                .unwrap()
                .success()
        );
        return;
    }
    let mut t = WorkerTuner::default();
    assert_eq!(run_in_cpu_pool(|| t.run(cpu_threads)), 4);
    assert_eq!(t.step, 0);
    for width in [4, 2, 4, 2, 2, 4, 4, 2] {
        if t.step == 8 {
            break;
        }
        assert_eq!(t.run(|| run_in_cpu_pool(cpu_threads)), width);
    }
    let selected = if t.smaller { 2 } else { 4 };
    for _ in 0..10 {
        assert_eq!(t.run(cpu_threads), selected);
    }
    assert_eq!(t.step, 8);
}

#[test]
fn prefill_selects_half_and_respects_nested_work() {
    const CHILD: &str = "OKTIN_TEST_PREFILL_POOL";
    if std::env::var_os(CHILD).is_none() {
        for (main, decode) in [("1", "auto"), ("4", "2"), ("5", "1"), ("4", "")] {
            assert!(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .arg("prefill_selects_half_and_respects_nested_work")
                    .env(CHILD, "1")
                    .env("OKTIN_THREADS", main)
                    .env("OKTIN_PREFILL_THREADS", "auto")
                    .env("OKTIN_DECODE_THREADS", decode)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        return;
    }
    let n = cpu_threads();
    if n == 1 {
        assert!(prefill_candidate().is_none());
        return;
    }
    let pool = prefill_candidate().unwrap();
    if let Some(other) = decode_pool() {
        assert_eq!(
            std::ptr::eq(pool, other),
            other.current_num_threads() == n / 2
        );
    }
    let mut t = WorkerTuner::default();
    assert_eq!(run_in_cpu_pool(|| t.compare(pool, cpu_threads)), n);
    assert_eq!(t.step, 0);
    for width in [n, n / 2, n, n / 2, n / 2, n, n, n / 2] {
        if t.step == 8 {
            break;
        }
        assert_eq!(t.compare(pool, || run_in_cpu_pool(cpu_threads)), width);
    }
    assert_eq!(t.step, 8);
}

#[test]
fn concurrent_pools_keep_their_widths() {
    // Pool widths are process-global. Exercise the opt-in path independently
    // of test order without modifying the environment of other tests.
    const CHILD: &str = "OKTIN_TEST_CONCURRENT_POOLS";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("concurrent_pools_keep_their_widths")
            .env(CHILD, "1")
            .env("OKTIN_THREADS", "4")
            .env("OKTIN_DECODE_THREADS", "2")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    use std::sync::mpsc::channel;
    use std::time::Duration;
    let (started, ready) = channel();
    let (done, finish) = channel();
    let prefill = std::thread::spawn(move || {
        run_in_cpu_pool(move || {
            assert_eq!(cpu_threads(), 4);
            started.send(()).unwrap();
            finish.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(run_decode(cpu_threads), 4);
        });
    });
    ready.recv_timeout(Duration::from_secs(10)).unwrap();
    run_decode(|| {
        assert_eq!(cpu_threads(), 2);
        assert_eq!(run_in_cpu_pool(rayon::current_num_threads), 2);
        assert_eq!(run_decode(cpu_threads), 2);
    });
    done.send(()).unwrap();
    prefill.join().unwrap();
}

#[test]
fn nested_decode_respects_the_active_pool() {
    let main = cpu_threads();
    run_in_cpu_pool(|| run_decode(|| assert_eq!(cpu_threads(), main)));
    run_decode(|| {
        let active = cpu_threads();
        let requested = std::env::var("OKTIN_DECODE_THREADS").ok();
        let expected = decode_width(requested.as_deref(), main).unwrap_or(main);
        assert_eq!(active, expected);
        assert_eq!(active, rayon::current_num_threads());
        run_in_cpu_pool(|| assert_eq!(cpu_threads(), active));
    });
}

fn main_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::env::var("OKTIN_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                let (cores, is_heterogeneous) = physical_cores_info();
                // On hybrid P/E-core CPUs, use full P-core count (E-cores handle OS/compositor).
                if is_heterogeneous {
                    cores.max(1)
                } else if cores >= 4 {
                    cores - 1
                } else {
                    cores.max(1)
                }
            });
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("oktin-cpu-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

#[inline]
pub(crate) fn run_in_cpu_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if let Some(pool) = cpu_pool() {
        if pool.current_thread_index().is_some() {
            f()
        } else {
            pool.install(f)
        }
    } else {
        f()
    }
}

/// Returns `(compute_cores, is_heterogeneous)`.
/// On Windows hybrid P/E CPUs, `compute_cores` is the P-core count (`EfficiencyClass == max`).
pub(crate) fn physical_cores_info() -> (usize, bool) {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(target_os = "linux")]
    {
        if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut cores = std::collections::HashSet::new();
            let mut physical_id = String::new();
            for line in info.lines() {
                if let Some(v) = line.strip_prefix("physical id") {
                    physical_id = v.trim_start_matches([' ', '\t', ':']).to_string();
                } else if let Some(v) = line.strip_prefix("core id") {
                    cores.insert((
                        physical_id.clone(),
                        v.trim_start_matches([' ', '\t', ':']).to_string(),
                    ));
                }
            }
            if !cores.is_empty() {
                return (cores.len().min(logical), false);
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.physicalcpu"])
            .output()
        {
            if out.status.success() {
                if let Ok(n) = String::from_utf8_lossy(&out.stdout).trim().parse::<usize>() {
                    if n > 0 {
                        return (n.min(logical), false);
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(info) = windows_physical_cores_info() {
            return (info.0.clamp(1, logical), info.1);
        }
        if logical > 2 {
            return ((logical / 2).max(1), false);
        }
    }
    (logical, false)
}

#[cfg(target_os = "windows")]
fn windows_physical_cores_info() -> Option<(usize, bool)> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: i32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetLastError() -> u32;
    }
    const RELATION_PROCESSOR_CORE: i32 = 0;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    let mut len: u32 = 0;
    // SAFETY: First call with null buffer queries required byte length.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len)
    };
    if ok != 0 || len == 0 {
        return None;
    }
    // SAFETY: `GetLastError` takes no pointers and reads the calling thread's last-error slot.
    if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
        return None;
    }
    // Back the buffer with `u64` words so `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`
    // (8-byte aligned due to `KAFFINITY`) always meets its alignment contract.
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: `words` provides at least `len` writable, 8-byte aligned bytes.
    let ok2 = unsafe {
        GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            words.as_mut_ptr().cast::<u8>(),
            &mut len,
        )
    };
    if ok2 == 0 {
        return None;
    }
    // SAFETY: `words` is initialized `u64` storage of length `words.len() * 8` bytes.
    let buf: &[u8] =
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) };
    let total = (len as usize).min(buf.len());
    let mut offset = 0usize;
    let mut classes: Vec<u8> = Vec::new();
    while offset + 10 <= total {
        let rel = i32::from_le_bytes([
            buf[offset],
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
        ]);
        let size = u32::from_le_bytes([
            buf[offset + 4],
            buf[offset + 5],
            buf[offset + 6],
            buf[offset + 7],
        ]) as usize;
        if size < 10 || size > total - offset {
            break;
        }
        if rel == RELATION_PROCESSOR_CORE {
            // PROCESSOR_RELATIONSHIP.EfficiencyClass sits at offset + 9.
            classes.push(buf[offset + 9]);
        }
        offset += size;
    }
    if classes.is_empty() {
        return None;
    }
    let min_eff = *classes.iter().min().unwrap_or(&0);
    let max_eff = *classes.iter().max().unwrap_or(&0);
    if max_eff > min_eff {
        let p_cores = classes.iter().filter(|&&e| e == max_eff).count();
        Some((p_cores.max(1), true))
    } else {
        Some((classes.len(), false))
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2_fma() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}
