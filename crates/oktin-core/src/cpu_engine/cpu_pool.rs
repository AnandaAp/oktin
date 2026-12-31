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
    value?
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0 && n < main_threads)
}

/// An explicit smaller pool can reduce synchronization and bandwidth contention.
/// Stay in the active Oktin pool for nested work.
pub(crate) fn run_decode<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let pool = DECODE_POOL.get_or_init(|| {
        let n = decode_width(
            std::env::var("OKTIN_DECODE_THREADS").ok().as_deref(),
            main_pool()?.current_num_threads(),
        )?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("oktin-decode-{i}"))
            .build()
            .ok()
    });
    if let Some(pool) = pool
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
