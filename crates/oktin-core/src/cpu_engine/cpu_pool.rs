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
    if matches!(
        value,
        Some("auto" | "workload" | "multi" | "budget" | "empirical")
    ) && main_threads >= 2
    {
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
    Multi,
    Budget,
    Empirical,
}

static DECODE_MODE: OnceLock<DecodeMode> = OnceLock::new();

pub(super) fn budget_decode() -> bool {
    matches!(
        DECODE_MODE.get(),
        Some(DecodeMode::Budget | DecodeMode::Empirical)
    )
}

pub(super) fn workload_decode() -> bool {
    decode_pool().is_some()
        && matches!(
            DECODE_MODE.get(),
            Some(
                DecodeMode::Workload
                    | DecodeMode::Multi
                    | DecodeMode::Budget
                    | DecodeMode::Empirical
            )
        )
}

fn decode_pool() -> Option<&'static rayon::ThreadPool> {
    DECODE_POOL
        .get_or_init(|| {
            let value = std::env::var("OKTIN_DECODE_THREADS").ok();
            DECODE_MODE.get_or_init(|| match value.as_deref() {
                Some("empirical") => DecodeMode::Empirical,
                Some("budget") => DecodeMode::Budget,
                Some("multi") => DecodeMode::Multi,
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

// All engines share at most two additional pools. The main and half pools
// already exist. Never enter the initializer from nested Rayon work.
static EXTRA_POOLS: OnceLock<Vec<rayon::ThreadPool>> = OnceLock::new();

fn extra_widths(n: usize) -> impl Iterator<Item = usize> {
    [n - n.div_ceil(4), (n / 4).max(1)]
        .into_iter()
        .filter(move |&w| w < n && w != n / 2 && w != 0)
}

fn extra_pools(n: usize) -> &'static [rayon::ThreadPool] {
    EXTRA_POOLS.get_or_init(|| {
        extra_widths(n)
            .filter_map(|width| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(width)
                    .thread_name(move |i| format!("oktin-multi-{width}-{i}"))
                    .build()
                    .ok()
            })
            .collect()
    })
}

// Last paired measurement against the current incumbent, in basis points.
// Each history is local to one engine and KV bucket. No cross-device state.
#[derive(Clone, Copy, Default)]
struct ProbeEstimate {
    savings: i16,
    mad: u16,
    ttl: u16,
}

impl ProbeEstimate {
    fn new(median: i32, mad: i32) -> Self {
        Self {
            savings: median as i16,
            mad: mad as u16,
            ttl: 256,
        }
    }

    fn permits(self, remaining: usize, probes: usize, prior_cost: u64) -> bool {
        // Convert savings relative to the slower pool to a ratio relative
        // to the incumbent. Bound extreme slowdowns at 10 incumbent calls.
        let score = i64::from(self.savings) - i64::from(self.mad);
        let gain = score.max(0) as u64;
        let loss = (-score).clamp(0, 9090) as u64;
        let cost = 10_000 * loss / (10_000 - loss);
        // One prior and three measured pairs. The common divisor cancels.
        let benefit = (remaining.saturating_sub(probes) as u128) * u128::from(1000 + 3 * gain);
        let expense = (probes / 2) as u128 * u128::from(prior_cost + 3 * cost);
        benefit > expense
    }
}

// Sample each width once for warmup, then alternate the order of three pairs.
// Keep separate state per engine and stage. Only extended holds time occasional checks.
#[derive(Default)]
pub(crate) struct WorkerTuner {
    pub(super) step: usize,
    times: [[std::time::Duration; 3]; 2],
    smaller: bool,
    settled: usize,
    refreshing: bool,
    adaptive: bool,
    extra_hold: usize,
    slow_check: bool,
    incumbent: usize,
    challenger: usize,
    estimates: [ProbeEstimate; 4],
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

    // Signed savings in basis points relative to the slower pool. Positive
    // favors half width. Pair before sorting to cancel shared slowdowns.
    fn finish_workload(&mut self) {
        let mut savings = [0_i32; 3];
        self.slow_check = false;
        for (i, value) in savings.iter_mut().enumerate() {
            let main = self.times[0][i].as_nanos() as i128;
            let half = self.times[1][i].as_nanos() as i128;
            if main.min(half) == 0 {
                self.extra_hold = 0;
                return;
            }
            *value = ((main - half) * 10_000 / main.max(half)) as i32;
        }
        savings.sort_unstable();
        let median = savings[1];
        // For three sorted values MAD is the smaller adjacent gap.
        let mad = (median - savings[0]).min(savings[2] - median);
        let decisive = median.abs() >= 2000 && mad <= 1000;
        let half = median > 0;
        self.extra_hold = if self.refreshing && decisive && half == self.smaller {
            (Self::HOLD + 2 * self.extra_hold).min(3 * Self::HOLD)
        } else {
            0
        };
        if decisive || (!self.refreshing && median.abs() > mad) {
            self.smaller = half;
        }
        if DECODE_MODE.get() == Some(&DecodeMode::Empirical) && self.incumbent != self.challenger {
            self.learn_match(median, mad);
        }
        for row in &mut self.times {
            row.sort_unstable();
        }
    }

    fn check_due(&self) -> bool {
        self.extra_hold > 0 && self.settled > 0 && self.settled.is_multiple_of(48)
    }

    fn check_latency(&mut self, elapsed: std::time::Duration) {
        let reference = self.times[self.smaller as usize][1].as_nanos();
        let slow = elapsed.as_nanos() * 2 >= reference * 3;
        if slow && self.slow_check {
            // Reopen calibration next call. A slowdown alone cannot switch pools.
            self.extra_hold = 0;
            self.settled = Self::HOLD;
        }
        self.slow_check = slow;
    }

    fn record(&mut self, elapsed: std::time::Duration) {
        if self.step >= 2 {
            self.times[Self::ORDER[self.step] as usize][(self.step - 2) / 2] = elapsed;
        }
        self.step += 1;
        if self.adaptive {
            if self.step == Self::ORDER.len() {
                self.finish_workload();
            }
            return;
        }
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

    // A sequence of two-pool matches reuses the paired MAD estimator.
    // During the first sweep every available challenger gets one match.
    // Later, challenge the incumbent once per 64 eligible forwards.
    fn multi_sample(&mut self, count: usize) -> (usize, bool) {
        if self.step == Self::ORDER.len() {
            if self.settled < Self::HOLD {
                self.settled += 1;
                return (self.incumbent, false);
            }
            self.step = 2;
            self.settled = 0;
            self.refreshing = true;
        }
        if self.challenger == self.incumbent {
            self.challenger = (self.challenger + 1) % count;
        }
        let index = if Self::ORDER[self.step] {
            self.challenger
        } else {
            self.incumbent
        };
        (index, true)
    }

    fn multi_record(&mut self, count: usize, elapsed: std::time::Duration) {
        self.adaptive = true;
        self.record(elapsed);
        if self.step != Self::ORDER.len() {
            return;
        }
        if self.smaller {
            self.incumbent = self.challenger;
        }
        self.smaller = false;
        self.extra_hold = 0;
        self.challenger = (self.challenger + 1) % count;
        if !self.refreshing && self.challenger != 0 {
            self.step = 0;
        }
    }

    fn learn_match(&mut self, median: i32, mad: i32) {
        if self.smaller {
            // The challenger won. Only the reverse comparison remains valid.
            self.estimates = Default::default();
            self.estimates[self.incumbent] = ProbeEstimate::new(-median, mad);
        } else {
            self.estimates[self.challenger] = ProbeEstimate::new(median, mad);
        }
    }

    fn permits(
        &self,
        idx: usize,
        remaining: usize,
        probes: usize,
        current: usize,
        other: usize,
    ) -> bool {
        let estimate = self.estimates[idx];
        if estimate.ttl == 0 {
            return Self::affordable(remaining, probes, current, other);
        }
        let penalty = Self::penalty(current, other);
        estimate.permits(remaining, probes, penalty as u64 * 1000)
    }

    fn penalty(current: usize, other: usize) -> usize {
        (10 * current.saturating_sub(other)).div_ceil(other).max(5)
    }

    // Model savings of 10% per post-match forward. Charge each challenger
    // call at least half an incumbent call, or the ideal scaling loss when
    // narrowing. Compare in tenths to avoid rounding near the boundary.
    fn affordable(remaining: usize, probes: usize, current: usize, other: usize) -> bool {
        let penalty = Self::penalty(current, other);
        remaining.saturating_sub(probes) > probes / 2 * penalty
    }

    fn run_multi<R: Send>(
        &mut self,
        main: &rayon::ThreadPool,
        half: &rayon::ThreadPool,
        remaining: usize,
        f: impl FnOnce() -> R + Send,
    ) -> R {
        if rayon::current_thread_index().is_some() {
            return run_in_cpu_pool(f);
        }
        let budget = budget_decode();
        if DECODE_MODE.get() == Some(&DecodeMode::Empirical) && self.step == Self::ORDER.len() {
            for estimate in &mut self.estimates {
                estimate.ttl = estimate.ttl.saturating_sub(1);
            }
        }
        // A cold request can skip both the sweep and creation of extra pools.
        if budget
            && self.step == 0
            && self.challenger == 0
            && !Self::affordable(
                remaining,
                8,
                main.current_num_threads(),
                half.current_num_threads(),
            )
        {
            return main.install(f);
        }
        let extra = extra_pools(main.current_num_threads());
        let count = 2 + extra.len();
        let pool_at = |idx: usize| match idx {
            0 => main,
            1 => half,
            _ => &extra[idx - 2],
        };
        // A callback or EOS may have interrupted a previous match. Pause
        // the unfinished comparison on short requests; keep the incumbent.
        if budget
            && (1..Self::ORDER.len()).contains(&self.step)
            && !self.permits(
                self.challenger,
                remaining.saturating_add(self.step - if self.refreshing { 2 } else { 0 }),
                if self.refreshing { 6 } else { 8 },
                pool_at(self.incumbent).current_num_threads(),
                pool_at(self.challenger).current_num_threads(),
            )
        {
            return pool_at(self.incumbent).install(f);
        }
        let refresh_due = self.step == Self::ORDER.len() && self.settled >= Self::HOLD;
        if budget && (self.step == 0 || refresh_due) {
            let current = pool_at(self.incumbent);
            let probes = if refresh_due { 6 } else { 8 };
            // Skip expensive candidates for this sweep, without losing the
            // incumbent or blocking a cheaper challenger behind them.
            let next = (0..count)
                .map(|i| (self.challenger + i) % count)
                .take_while(|&idx| refresh_due || idx >= self.challenger)
                .find(|&idx| {
                    idx != self.incumbent
                        && self.permits(
                            idx,
                            remaining,
                            probes,
                            current.current_num_threads(),
                            pool_at(idx).current_num_threads(),
                        )
                });
            if let Some(idx) = next {
                self.challenger = idx;
            } else {
                if !refresh_due {
                    self.step = Self::ORDER.len();
                    self.challenger = 0;
                    self.settled = 0;
                }
                return current.install(f);
            }
        }
        let (index, probe) = self.multi_sample(count);
        let pool = pool_at(index);
        let start = probe.then(std::time::Instant::now);
        let result = pool.install(f);
        if let Some(start) = start {
            self.multi_record(count, start.elapsed());
        }
        result
    }

    #[cfg(test)]
    fn run<R: Send>(&mut self, f: impl FnOnce() -> R + Send) -> R {
        self.run_remaining(usize::MAX, f)
    }

    pub(super) fn run_remaining<R: Send>(
        &mut self,
        remaining: usize,
        f: impl FnOnce() -> R + Send,
    ) -> R {
        if let Some(pool) = decode_pool().filter(|_| DECODE_MODE.get() != Some(&DecodeMode::Fixed))
        {
            if matches!(
                DECODE_MODE.get(),
                Some(DecodeMode::Multi | DecodeMode::Budget | DecodeMode::Empirical)
            ) && let Some(main) = main_pool()
            {
                return self.run_multi(main, pool, remaining, f);
            }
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
        let check = sample.is_none() && self.check_due();
        let start = (sample.is_some() || check).then(std::time::Instant::now);
        let result = if sample.unwrap_or(self.smaller) {
            candidate.install(f)
        } else {
            run_in_cpu_pool(f)
        };
        if let Some(t) = start {
            if check {
                self.check_latency(t.elapsed());
            } else {
                self.record(t.elapsed());
            }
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
    for ms in [1, 1, 20, 10, 10, 20, 20, 10] {
        tuner.record(std::time::Duration::from_millis(ms));
    }
    for (hold, window, expected) in [
        (64, [20, 10, 100, 20, 20, 10], true),
        (128, [20, 10, 40, 80, 20, 10], true),
        (256, [20, 10, 10, 20, 20, 10], true),
        (256, [20, 5, 10, 20, 20, 15], true),
        (64, [10, 20, 20, 10, 10, 20], false),
        (64, [10, 20, 20, 10, 10, 20], false),
        (128, [10, 0, 20, 10, 10, 20], false),
        (64, [10, 10, 10, 10, 10, 10], false),
    ] {
        for _ in 0..hold {
            assert_eq!(tuner.next_sample(), None);
        }
        for (ms, small) in window
            .into_iter()
            .zip([false, true, true, false, false, true])
        {
            assert_eq!(tuner.next_sample(), Some(small));
            tuner.record(std::time::Duration::from_millis(ms));
        }
        assert_eq!(tuner.smaller, expected);
    }
}

#[test]
fn sustained_slowdown_reopens_calibration_without_switching() {
    use std::time::Duration;
    let mut t = WorkerTuner {
        adaptive: true,
        smaller: true,
        step: 8,
        extra_hold: 192,
        times: [
            [Duration::from_millis(20); 3],
            [Duration::from_millis(10); 3],
        ],
        ..Default::default()
    };
    for ms in [100, 10, 15] {
        t.check_latency(Duration::from_millis(ms));
        assert_eq!(t.next_sample(), None);
    }
    t.check_latency(Duration::from_millis(15));
    assert_eq!(t.next_sample(), Some(false));
    assert!(t.smaller);
}

#[test]
fn stable_calibration_reduces_probe_calls_only_for_workload() {
    for (adaptive, expected) in [(false, 64), (true, 38)] {
        let mut tuner = WorkerTuner {
            adaptive,
            ..Default::default()
        };
        let mut checks = 0;
        let mut timed = 0;
        for _ in 0..1024 {
            if let Some(small) = tuner.next_sample() {
                timed += 1;
                tuner.record(std::time::Duration::from_millis(if small {
                    20
                } else {
                    10
                }));
            } else if tuner.check_due() {
                checks += 1;
                tuner.check_latency(std::time::Duration::from_millis(10));
            }
        }
        assert_eq!(checks, if adaptive { 17 } else { 0 });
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
    if let Some(pools) = EXTRA_POOLS.get()
        && let Some(pool) = pools.iter().find(|p| p.current_thread_index().is_some())
    {
        return Some(pool);
    }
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

#[test]
fn multi_widths_are_distinct_and_bounded() {
    for n in 1..=128 {
        let extra: Vec<_> = extra_widths(n).collect();
        assert_eq!(extra.len(), n.saturating_sub(2).min(2));
        assert!(extra.iter().all(|&w| w > 0 && w < n && w != n / 2));
        assert!(extra.windows(2).all(|pair| pair[0] != pair[1]));
    }
    assert_eq!(extra_widths(4).collect::<Vec<_>>(), [3, 1]);
}

#[test]
fn multi_eliminates_then_revisits_all_challengers() {
    for count in 2..=4 {
        for best in 0..count {
            let mut tuner = WorkerTuner::default();
            let mut seen = [false; 4];
            for _ in 0..8 * (count - 1) {
                let (index, probe) = tuner.multi_sample(count);
                assert!(probe);
                seen[index] = true;
                tuner.multi_record(
                    count,
                    std::time::Duration::from_millis(if index == best { 5 } else { 10 }),
                );
            }
            assert!(seen[..count].iter().all(|v| *v));
            assert_eq!(tuner.incumbent, best);
            let new_best = (best + count - 1) % count;
            for _ in 0..count - 1 {
                for _ in 0..64 {
                    assert_eq!(tuner.multi_sample(count), (tuner.incumbent, false));
                }
                for _ in 0..6 {
                    let (index, probe) = tuner.multi_sample(count);
                    assert!(probe);
                    tuner.multi_record(
                        count,
                        std::time::Duration::from_millis(if index == new_best { 5 } else { 10 }),
                    );
                }
            }
            assert_eq!(tuner.incumbent, new_best);
        }
    }
}

#[test]
fn multi_preserves_nested_width_and_runs_each_forward_once() {
    const CHILD: &str = "OKTIN_TEST_MULTI";
    if std::env::var_os(CHILD).is_none() {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .arg("multi_preserves_nested_width_and_runs_each_forward_once")
                .env(CHILD, "1")
                .env("OKTIN_THREADS", "4")
                .env("OKTIN_DECODE_THREADS", "multi")
                .status()
                .unwrap()
                .success()
        );
        return;
    }
    let mut tuner = WorkerTuner::default();
    assert_eq!(run_in_cpu_pool(|| tuner.run(cpu_threads)), 4);
    assert_eq!(tuner.step, 0);
    let mut seen = [false; 4];
    let mut calls = 0;
    for _ in 0..24 {
        let width = tuner.run(|| {
            calls += 1;
            let outer = cpu_threads();
            assert_eq!(run_in_cpu_pool(cpu_threads), outer);
            outer
        });
        seen[width - 1] = true;
    }
    assert_eq!(calls, 24);
    assert_eq!(seen, [true; 4]);
}

#[test]
fn budget_break_even_requires_positive_savings() {
    for (probes, current, other, boundary) in [
        (8, 4, 2, 48),
        (8, 4, 3, 28),
        (8, 4, 1, 128),
        (6, 2, 4, 21),
        (6, 3, 1, 66),
    ] {
        assert!(!WorkerTuner::affordable(boundary, probes, current, other));
        assert!(WorkerTuner::affordable(
            boundary + 1,
            probes,
            current,
            other
        ));
    }
    assert!(!WorkerTuner::affordable(0, 8, 4, 1));
}

#[test]
fn budget_skips_short_sweeps_and_pauses_interrupted_matches() {
    const CHILD: &str = "OKTIN_TEST_BUDGET";
    if std::env::var_os(CHILD).is_none() {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .arg("budget_skips_short_sweeps_and_pauses_interrupted_matches")
                .env(CHILD, "1")
                .env("OKTIN_THREADS", "4")
                .env("OKTIN_DECODE_THREADS", "budget")
                .status()
                .unwrap()
                .success()
        );
        return;
    }
    let mut t = WorkerTuner::default();
    for left in (1..=15).rev() {
        assert_eq!(t.run_remaining(left, cpu_threads), 4);
    }
    assert_eq!(t.step, 0);
    assert!(EXTRA_POOLS.get().is_none());
    assert_eq!(t.run_remaining(63, cpu_threads), 4);
    assert_eq!(t.run_remaining(1, cpu_threads), 4);
    assert_eq!(t.step, 1);
    assert_eq!(t.run_remaining(62, cpu_threads), 2);
    t.step = 8;
    t.settled = 64;
    t.incumbent = 1;
    t.challenger = 3;
    assert_eq!(t.run_remaining(15, cpu_threads), 2);
    assert_eq!(t.step, 8);
    assert_eq!(t.run_remaining(30, cpu_threads), 2);
    assert_eq!(t.challenger, 0);
    for left in (17..=21).rev() {
        t.run_remaining(left, cpu_threads);
    }
    assert_eq!(t.step, 8);
}

#[test]
fn empirical_gate_accounts_for_gain_noise_and_cost() {
    let mut t = WorkerTuner {
        challenger: 1,
        ..Default::default()
    };
    assert!(!t.permits(1, 36, 6, 4, 2));
    t.learn_match(1000, 0);
    // (remaining - 6) * 4000 must exceed 30000.
    assert!(!t.permits(1, 13, 6, 4, 2));
    assert!(t.permits(1, 14, 6, 4, 2));
    t.learn_match(1000, 1000);
    assert!(!t.permits(1, 14, 6, 4, 2));
    t.learn_match(-5000, 0);
    assert!(!t.permits(1, 63, 6, 4, 2));
    assert!(t.permits(2, 63, 6, 4, 3));
    assert!(t.permits(1, 127, 6, 4, 2));
    t.learn_match(-9999, 9999);
    assert!(!t.permits(1, 0, 6, 4, 2));
    assert!(t.permits(1, usize::MAX, 6, 4, 2));
}

#[test]
fn empirical_learning_reverses_and_expires() {
    const CHILD: &str = "OKTIN_TEST_EMPIRICAL";
    if std::env::var_os(CHILD).is_none() {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .arg("empirical_learning_reverses_and_expires")
                .env(CHILD, "1")
                .env("OKTIN_THREADS", "4")
                .env("OKTIN_DECODE_THREADS", "empirical")
                .status()
                .unwrap()
                .success()
        );
        return;
    }
    assert!(automatic_decode() && workload_decode() && budget_decode());
    let mut t = WorkerTuner::default();
    t.estimates[3] = ProbeEstimate::new(2000, 0);
    for ms in [1, 1, 20, 10, 10, 20, 10, 1000] {
        t.multi_sample(4);
        t.multi_record(4, std::time::Duration::from_millis(ms));
    }
    assert_eq!(t.incumbent, 1);
    assert_eq!(t.estimates[0].savings, -5000);
    assert_eq!(t.estimates[0].mad, 0);
    assert_eq!(t.estimates[3].ttl, 0);
    assert!(!t.permits(0, 63, 6, 2, 4));
    assert!(WorkerTuner::default().permits(0, 63, 6, 2, 4));
    t.step = 8;
    for _ in 0..255 {
        assert_eq!(t.run_remaining(1, cpu_threads), 2);
    }
    assert_eq!(t.estimates[0].ttl, 1);
    t.run_remaining(1, cpu_threads);
    assert!(t.permits(0, 63, 6, 2, 4));
}
