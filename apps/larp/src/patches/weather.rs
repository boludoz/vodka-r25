//! Dynamic weather progression and seasonal schedule fixes, installed before
//! the title runs (`larp_game::hooks::Weather`).
//!
//! Ported from the community fix by sov87
//! (<https://github.com/sov87/larp-weather-fix>, commit 4a675df,
//! GPL-3.0-or-later), whose own patch targets `larp-dilih` `rel/1.2.2`; the
//! hooks here are rebased onto this tree's build table.
//!
//! All seasonal weather equivalences and cycle/subseason hashes are discovered
//! at runtime from the title's own loaded in-memory `SetEntry` / `CycleEntry` /
//! `DayPattern` tables — no title data tables or asset strings are embedded.
//!
//! Opt-in: the fixes are installed only when `LARP_WEATHER_FIX=1` and this
//! build has a weather hook table (`larp_game::hooks::Hooks::weather`). They
//! are not installed, and no state of theirs is armed, otherwise.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_game::hooks::{Function, Weather};

const MAX_WEATHER_TYPES: usize = 256;
const MAX_SUBSEASONS: usize = 8;

const POST_MISSION_GRACE_SEC: f32 = 15.0;
const POST_SAVE_GRACE_SEC: f32 = 30.0;
const FREEROAM_TIMEOUT_SEC: f32 = 120.0;
const RECENT_WINDOW: Duration = Duration::from_secs(600);
const CLOCK_RUNNING_WINDOW: Duration = Duration::from_secs(5);

struct At {
    w: Weather,
    base: usize,
}

static AT: OnceLock<At> = OnceLock::new();

fn at() -> &'static At {
    AT.get().expect("weather hooks installed before title runs")
}

// Original trampolines populated by `larp_loader::detour`.
static ORIG_CLEAR_WEATHER_PERSIST: AtomicUsize = AtomicUsize::new(0);
static ORIG_RESET_WEATHER_OVERRIDES: AtomicUsize = AtomicUsize::new(0);
static ORIG_FIND_WEATHER_IN_SEASON: AtomicUsize = AtomicUsize::new(0);
static ORIG_HANDOFF_TO_DYNAMIC: AtomicUsize = AtomicUsize::new(0);
static ORIG_EVAL_OFFSET_HOURS: AtomicUsize = AtomicUsize::new(0);
static ORIG_GET_PREV_DAY_PATTERN: AtomicUsize = AtomicUsize::new(0);
static ORIG_UPDATE_DYNAMIC: AtomicUsize = AtomicUsize::new(0);
static ORIG_UPDATE_OVERTIME: AtomicUsize = AtomicUsize::new(0);
static ORIG_WEATHER_CLOCK_SAVE: AtomicUsize = AtomicUsize::new(0);
static ORIG_WEATHER_CLOCK_LOAD: AtomicUsize = AtomicUsize::new(0);

// Runtime equivalence map built once from the title's loaded `DayPattern` tables.
struct RuntimeSeasonMap {
    /// Generic (`arr_a`) index for a given seasonal (`arr_b`) index, or `-1`.
    b_to_a: [i16; MAX_WEATHER_TYPES],
    /// Seasonal (`arr_b`) index for `(generic_idx, subseason_rank)`, or `-1`.
    a_to_b: [[i16; MAX_SUBSEASONS]; MAX_WEATHER_TYPES],
}

static SEASON_MAP: OnceLock<RuntimeSeasonMap> = OnceLock::new();

// Diagnostic counters (logged at powers of two / milestones).
static DAY0_WRAPS_FIXED: AtomicU32 = AtomicU32::new(0);

// Game-thread state.
static PENDING_SEASON_SYNC: AtomicBool = AtomicBool::new(true);

struct WatchdogState {
    last_story_rank: i32,
    prev_on_mission: u8,
    prev_active_presets: u32,
    mission_ended_at: Option<Instant>,
    last_save_at: Option<Instant>,
    last_clock_sec_key: i32,
    last_clock_adv_at: Option<Instant>,
    last_tick_at: Option<Instant>,
    lock_accum_sec: f32,
    tracked_lock_type: i32,
    tracked_frozen: u8,
}

impl Default for WatchdogState {
    fn default() -> Self {
        Self {
            last_story_rank: -2,
            prev_on_mission: 0,
            prev_active_presets: 0,
            mission_ended_at: None,
            last_save_at: None,
            last_clock_sec_key: -1,
            last_clock_adv_at: None,
            last_tick_at: None,
            lock_accum_sec: 0.0,
            tracked_lock_type: -2,
            tracked_frozen: 0,
        }
    }
}

static WATCHDOG: OnceLock<Mutex<WatchdogState>> = OnceLock::new();

fn watchdog() -> &'static Mutex<WatchdogState> {
    WATCHDOG.get_or_init(|| Mutex::new(WatchdogState::default()))
}

// ---------------------------------------------------------------------------
// Title binary layouts (verified against build b99f876b)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DateTime {
    weekday: i32,
    day: i32,    // 1..=31
    month: i32,  // 0..=11
    year: i32,   // >= 1970
    hour: i32,   // 0..=23
    minute: i32, // 0..=59
    second: i32, // 0..=59
    ms: i32,     // 0..=999
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SeasonDayState {
    cycle_idx: u32,
    season_idx: u32,
    day_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WeatherEvalOut {
    prev_type: u32,
    next_type: u32,
    interp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CycleEntry {
    hash: u32,
    day_of_year: i32,
    days: *const u32,
    count: u16,
    capacity: u16,
    _pad: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SetEntry {
    hash: u32,
    _pad0: u32,
    cycles: *const CycleEntry,
    count: u16,
    capacity: u16,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DayPattern {
    _header: [u8; 16],
    arr_a: *const u32,
    count_a: u16,
    _cap_a: u16,
    _pad_a: u32,
    arr_b: *const u32,
    count_b: u16,
    _cap_b: u16,
    _pad_b: u32,
    cum_times: *const f32,
    count_t: u16,
    _cap_t: u16,
    _pad_t: u32,
    _tail: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<DateTime>() == 32);
const _: () = assert!(std::mem::size_of::<CycleEntry>() == 40);
const _: () = assert!(std::mem::size_of::<SetEntry>() == 24);
const _: () = assert!(std::mem::size_of::<DayPattern>() == 80);

// ---------------------------------------------------------------------------
// Memory & title call helpers
// ---------------------------------------------------------------------------

/// # Safety
/// `addr` must be readable for `T`.
unsafe fn get<T: Copy>(addr: usize) -> T {
    unsafe { (addr as *const T).read_unaligned() }
}

/// # Safety
/// `addr` must be writable for `T`.
unsafe fn put<T>(addr: usize, value: T) {
    unsafe { (addr as *mut T).write_unaligned(value) }
}

impl At {
    fn g(&self, rva: usize) -> usize {
        self.base + rva
    }

    fn f(&self, rva: usize) -> usize {
        self.base + rva
    }

    unsafe fn lock_mutex(&self) {
        let f: extern "system" fn(usize) = unsafe { std::mem::transmute(self.f(self.w.calls.lock_mutex)) };
        f(self.g(self.w.globals.script_mutex));
    }

    unsafe fn unlock_mutex(&self) {
        let f: extern "system" fn(usize) = unsafe { std::mem::transmute(self.f(self.w.calls.unlock_mutex)) };
        f(self.g(self.w.globals.script_mutex));
    }

    unsafe fn condition_is_active(&self, hash: u32) -> bool {
        let f: extern "system" fn(u32) -> u8 =
            unsafe { std::mem::transmute(self.f(self.w.calls.condition_is_active)) };
        f(hash) != 0
    }

    unsafe fn get_ms_per_game_min(&self) -> i32 {
        let f: extern "system" fn() -> i32 = unsafe { std::mem::transmute(self.f(self.w.calls.get_ms_per_game_min)) };
        f()
    }

    unsafe fn eval_dynamic_at_date(&self, dt: *mut DateTime, sd: *mut SeasonDayState, out: *mut WeatherEvalOut) {
        let f: extern "system" fn(*mut DateTime, *mut SeasonDayState, *mut WeatherEvalOut) -> u64 =
            unsafe { std::mem::transmute(self.f(self.w.calls.eval_dynamic_at_date)) };
        f(dt, sd, out);
    }

    unsafe fn set_weather_cycle_season(&self, cycle_hash: u32, season_hash: u32) {
        let f: extern "system" fn(u32, u32) =
            unsafe { std::mem::transmute(self.f(self.w.calls.set_weather_cycle_season)) };
        f(cycle_hash, season_hash);
    }

    unsafe fn clear_forced_weather(&self) {
        let f: extern "system" fn() -> u64 =
            unsafe { std::mem::transmute(self.f(self.w.calls.clear_forced_weather)) };
        f();
    }

    unsafe fn start_overtime_weather(&self, type_idx: u32, dur_sec: f32, persist_after: u8) {
        let f: extern "system" fn(u32, f32, u8) =
            unsafe { std::mem::transmute(self.f(self.w.calls.start_overtime_weather)) };
        f(type_idx, dur_sec, persist_after);
    }

    unsafe fn find_segment_end_time(&self, state: *const SeasonDayState, frac_day: f32) -> f32 {
        let f: extern "system" fn(*const SeasonDayState, f32) -> f32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.find_segment_end_time)) };
        f(state, frac_day)
    }

    unsafe fn find_segment_start_time(&self, state: *const SeasonDayState, frac_day: f32) -> f32 {
        let f: extern "system" fn(*const SeasonDayState, f32) -> f32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.find_segment_start_time)) };
        f(state, frac_day)
    }

    unsafe fn get_time_scale_for_tod(&self, frac_day: f32) -> f32 {
        let f: extern "system" fn(f32) -> f32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.get_time_scale_for_tod)) };
        f(frac_day)
    }

    unsafe fn frac_day_to_hms(&self, frac_day: f32, h: *mut u32, m: *mut u32, s: *mut u32) {
        let f: extern "system" fn(f32, *mut u32, *mut u32, *mut u32) =
            unsafe { std::mem::transmute(self.f(self.w.calls.frac_day_to_hms)) };
        f(frac_day, h, m, s);
    }

    unsafe fn diff_seconds(&self, a: *const DateTime, b: *const DateTime) -> i32 {
        let f: extern "system" fn(*const DateTime, *const DateTime) -> i32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.diff_seconds)) };
        f(a, b)
    }

    unsafe fn add_seconds(&self, dt: *mut DateTime, seconds: i32) {
        let f: extern "system" fn(*mut DateTime, i32) -> u64 =
            unsafe { std::mem::transmute(self.f(self.w.calls.add_seconds)) };
        f(dt, seconds);
    }

    unsafe fn add_days(&self, dt: *mut DateTime, days: i32) {
        let f: extern "system" fn(*mut DateTime, i32) -> u64 =
            unsafe { std::mem::transmute(self.f(self.w.calls.add_days)) };
        f(dt, days);
    }

    unsafe fn epoch_seconds(&self, dt: *const DateTime, epoch_year: u32) -> i32 {
        let f: extern "system" fn(*const DateTime, u32) -> i32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.epoch_seconds)) };
        f(dt, epoch_year)
    }

    unsafe fn days_since_year(&self, dt: *const DateTime, epoch_year: u32) -> i32 {
        let f: extern "system" fn(*const DateTime, u32) -> i32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.days_since_year)) };
        f(dt, epoch_year)
    }
}

fn time_of_day_fraction(dt: &DateTime) -> f32 {
    let h = dt.hour as f32
        + (dt.minute as f32) / 60.0
        + (dt.second as f32) / 3600.0
        + (dt.ms as f32) / 3_600_000.0;
    h / 24.0
}

fn clock_is_valid(c: &DateTime) -> bool {
    (1970..2600).contains(&c.year)
        && (0..12).contains(&c.month)
        && (1..=31).contains(&c.day)
        && (0..24).contains(&c.hour)
        && (0..60).contains(&c.minute)
        && (0..60).contains(&c.second)
}

unsafe fn weather_tables_ready(t: &At) -> bool {
    let g = &t.w.globals;
    let set_count = unsafe { get::<u16>(t.g(g.weather_set_count)) };
    let pat_count = unsafe { get::<u16>(t.g(g.day_patterns_count)) };
    let sets = unsafe { get::<*const SetEntry>(t.g(g.weather_sets_ptr)) };
    let pats = unsafe { get::<*const DayPattern>(t.g(g.day_patterns_ptr)) };
    if set_count < 4 || pat_count == 0 || sets.is_null() || pats.is_null() {
        return false;
    }
    let ci = unsafe { get::<u32>(t.g(g.active_cycle_idx)) };
    let si = unsafe { get::<u32>(t.g(g.active_season_idx)) };
    if ci >= u32::from(set_count) {
        return false;
    }
    let set = unsafe { *sets.add(ci as usize) };
    if set.cycles.is_null() || si >= u32::from(set.count) {
        return false;
    }
    let cyc = unsafe { *set.cycles.add(si as usize) };
    !cyc.days.is_null() && cyc.count > 0
}

unsafe fn get_active_preset_count(t: &At) -> u32 {
    let mgr = unsafe { get::<usize>(t.g(t.w.globals.atmos_preset_mgr_ptr)) };
    if mgr == 0 {
        return 0;
    }
    unsafe { get::<u32>(mgr + 4) }
}

/// Builds the generic <-> seasonal weather equivalence map once from the
/// title's loaded in-memory `DayPattern` `arr_a` / `arr_b` pairs.
unsafe fn ensure_season_map(t: &At) -> &'static RuntimeSeasonMap {
    SEASON_MAP.get_or_init(|| {
        let mut map = RuntimeSeasonMap {
            b_to_a: [-1; MAX_WEATHER_TYPES],
            a_to_b: [[-1; MAX_SUBSEASONS]; MAX_WEATHER_TYPES],
        };
        let g = &t.w.globals;
        let set_count = unsafe { get::<u16>(t.g(g.weather_set_count)) }.min(4);
        let pat_count = usize::from(unsafe { get::<u16>(t.g(g.day_patterns_count)) });
        let sets = unsafe { get::<*const SetEntry>(t.g(g.weather_sets_ptr)) };
        let pats = unsafe { get::<*const DayPattern>(t.g(g.day_patterns_ptr)) };
        if sets.is_null() || pats.is_null() || pat_count == 0 {
            return map;
        }
        for ci in 0..usize::from(set_count) {
            let set = unsafe { *sets.add(ci) };
            if set.cycles.is_null() {
                continue;
            }
            let sub_count = usize::from(set.count).min(2);
            for si in 0..sub_count {
                let rank = ci * 2 + si;
                if rank >= MAX_SUBSEASONS {
                    continue;
                }
                let cyc = unsafe { *set.cycles.add(si) };
                if cyc.days.is_null() {
                    continue;
                }
                for d in 0..usize::from(cyc.count) {
                    let pat_idx = unsafe { *cyc.days.add(d) } as usize;
                    if pat_idx >= pat_count {
                        continue;
                    }
                    let pat = unsafe { *pats.add(pat_idx) };
                    if pat.arr_a.is_null() || pat.arr_b.is_null() {
                        continue;
                    }
                    let n = usize::from(pat.count_a.min(pat.count_b));
                    for j in 0..n {
                        let a = unsafe { *pat.arr_a.add(j) } as usize;
                        let b = unsafe { *pat.arr_b.add(j) } as usize;
                        if a < MAX_WEATHER_TYPES && b < MAX_WEATHER_TYPES {
                            if map.b_to_a[b] < 0 {
                                map.b_to_a[b] = a as i16;
                            }
                            if map.a_to_b[a][rank] < 0 {
                                map.a_to_b[a][rank] = b as i16;
                            }
                        }
                    }
                }
            }
        }
        map
    })
}

/// Scans the active subseason's generic `arr_a` slots directly for `type_idx`.
unsafe fn find_in_season_array_a(t: &At, type_idx: i32, out_day_off: *mut i32, out_time_off: *mut f32) -> bool {
    if type_idx < 0 || out_day_off.is_null() || out_time_off.is_null() || !unsafe { weather_tables_ready(t) } {
        return false;
    }
    let g = &t.w.globals;
    let ci = unsafe { get::<u32>(t.g(g.active_cycle_idx)) } as usize;
    let si = unsafe { get::<u32>(t.g(g.active_season_idx)) } as usize;
    let sets = unsafe { get::<*const SetEntry>(t.g(g.weather_sets_ptr)) };
    let pats = unsafe { get::<*const DayPattern>(t.g(g.day_patterns_ptr)) };
    let pat_count = usize::from(unsafe { get::<u16>(t.g(g.day_patterns_count)) });
    let cyc = unsafe { *(*sets.add(ci)).cycles.add(si) };
    let num_days = u32::from(cyc.count);
    if num_days == 0 {
        return false;
    }

    let clk = unsafe { get::<DateTime>(t.g(g.clock)) };
    if !clock_is_valid(&clk) {
        return false;
    }
    let raw_days = unsafe { t.days_since_year(&clk, 1970) }.max(0);
    let base_idx = (raw_days as u32) % num_days;
    let cur_frac = time_of_day_fraction(&clk);

    for d in 0..num_days {
        let idx = ((base_idx + d) % num_days) as usize;
        let pat_idx = unsafe { *cyc.days.add(idx) } as usize;
        if pat_idx >= pat_count {
            continue;
        }
        let pat = unsafe { *pats.add(pat_idx) };
        if pat.arr_a.is_null() || pat.cum_times.is_null() || pat.count_a == 0 || pat.count_t < pat.count_a {
            continue;
        }
        let mut found = false;
        let mut best_time = 0.0f32;
        let mut best_dist = 2.0f32;
        for j in 0..usize::from(pat.count_a) {
            if unsafe { *pat.arr_a.add(j) } as i32 == type_idx {
                let frac = unsafe { *pat.cum_times.add(j) };
                let dist = (frac - cur_frac).abs();
                if dist < best_dist {
                    best_dist = dist;
                    best_time = frac;
                    found = true;
                }
            }
        }
        if found {
            let mut diff = best_time - cur_frac;
            if diff.abs() < 0.01 {
                diff = 0.0;
            }
            unsafe {
                *out_day_off = d as i32;
                *out_time_off = diff;
            }
            return true;
        }
    }
    false
}

unsafe fn query_story_min_rank(t: &At) -> i32 {
    let g = &t.w.globals;
    let slots = unsafe { get::<u32>(t.g(g.story_cond_slots)) };
    let table = unsafe { get::<usize>(t.g(g.story_cond_table_ptr)) };
    if slots == 0 || table == 0 {
        return 0;
    }
    for &(cond_hash, ci, si) in &t.w.story_stages {
        if unsafe { t.condition_is_active(cond_hash) } {
            return (ci * 2 + si) as i32;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Detour implementations
// ---------------------------------------------------------------------------

/// Fix 2a: Season-suffix / runtime `DayPattern` lookup + non-negative `day_offset`.
extern "system" fn hook_find_weather_in_season(type_idx: i32, out_day_off: *mut i32, out_time_off: *mut f32) -> u8 {
    let t = at();
    let orig: extern "system" fn(i32, *mut i32, *mut f32) -> u8 =
        unsafe { std::mem::transmute(ORIG_FIND_WEATHER_IN_SEASON.load(Ordering::Acquire)) };
    let mut ok = orig(type_idx, out_day_off, out_time_off);

    unsafe {
        if ok == 0 && weather_tables_ready(t) {
            let g = &t.w.globals;
            let ci = get::<u32>(t.g(g.active_cycle_idx)) as usize;
            let si = get::<u32>(t.g(g.active_season_idx)) as usize;
            let rank = ci * 2 + si;

            // 1. Direct scan of the active subseason's generic `arr_a` slots.
            if find_in_season_array_a(t, type_idx, out_day_off, out_time_off) {
                ok = 1;
                tracing::debug!("weather: matched type #{type_idx} via active subseason arr_a (cycle={ci}, sub={si})");
            }

            // 2. Runtime equivalence graph across loaded `DayPattern` tables.
            if ok == 0 && type_idx >= 0 && (type_idx as usize) < MAX_WEATHER_TYPES && rank < MAX_SUBSEASONS {
                let map = ensure_season_map(t);
                let mut candidate = i32::from(map.a_to_b[type_idx as usize][rank]);
                if candidate < 0 {
                    let canon = map.b_to_a[type_idx as usize];
                    if canon >= 0 && (canon as usize) < MAX_WEATHER_TYPES {
                        candidate = i32::from(map.a_to_b[canon as usize][rank]);
                        if candidate < 0 && find_in_season_array_a(t, i32::from(canon), out_day_off, out_time_off) {
                            ok = 1;
                            tracing::debug!(
                                "weather: remapped type #{type_idx} via canonical #{canon} in arr_a (cycle={ci}, sub={si})"
                            );
                        }
                    }
                }
                if ok == 0 && candidate >= 0 && candidate != type_idx {
                    ok = orig(candidate, out_day_off, out_time_off);
                    if ok != 0 {
                        tracing::debug!(
                            "weather: remapped type #{type_idx} -> #{candidate} (cycle={ci}, sub={si})"
                        );
                    }
                }
            }
        }

        // Keep `*out_day_off >= 0` so negative offsets never push 1970-01-XX
        // into 1969 inside `days_since_year(..., 1970)`.
        if ok != 0 && !out_day_off.is_null() && !out_time_off.is_null() && weather_tables_ready(t) {
            let g = &t.w.globals;
            let ci = get::<u32>(t.g(g.active_cycle_idx)) as usize;
            let si = get::<u32>(t.g(g.active_season_idx)) as usize;
            let sets = get::<*const SetEntry>(t.g(g.weather_sets_ptr));
            let num_days = i32::from((*(*sets.add(ci)).cycles.add(si)).count);
            if num_days > 0 {
                let mut day_off = *out_day_off;
                while day_off < 0 {
                    day_off += num_days;
                }
                let clk = get::<DateTime>(t.g(g.clock));
                let raw_days = t.days_since_year(&clk, 1970);
                if raw_days + day_off <= 0 && *out_time_off < 0.0 {
                    day_off += num_days;
                }
                *out_day_off = day_off;
            }
        }
    }
    ok
}

/// Fix 2b: Never leave `force_type_idx` stuck when `allow_fallback == 0` fails lookup.
extern "system" fn hook_handoff_to_dynamic(type_idx: i32, allow_fallback: u8) {
    let t = at();
    let orig: extern "system" fn(i32, u8) =
        unsafe { std::mem::transmute(ORIG_HANDOFF_TO_DYNAMIC.load(Ordering::Acquire)) };
    orig(type_idx, allow_fallback);

    unsafe {
        let g = &t.w.globals;
        let force = get::<i32>(t.g(g.force_type_idx));
        let over = get::<i32>(t.g(g.over_type_idx));
        if allow_fallback == 0 && force >= 0 && over == -1 {
            tracing::debug!("weather: unmapped handoff for type #{type_idx}, falling back to dynamic");
            orig(type_idx, 1);
            if get::<i32>(t.g(g.force_type_idx)) >= 0 && get::<i32>(t.g(g.over_type_idx)) == -1 {
                t.clear_forced_weather();
            }
        }
    }
}

/// Fix 2c: Also clear `persist_after_over` when `CLEAR_WEATHER_TYPE_PERSIST`
/// runs mid-overtime transition.
extern "system" fn hook_clear_weather_persist() {
    let t = at();
    unsafe {
        let g = &t.w.globals;
        let force = get::<i32>(t.g(g.force_type_idx));
        let over = get::<i32>(t.g(g.over_type_idx));
        let pers_after = get::<u8>(t.g(g.persist_after_over));
        if force < 0 && over != -1 && pers_after == 1 {
            put::<u8>(t.g(g.persist_after_over), 0);
            tracing::debug!("weather: cleared mid-overtime persist flag for type #{over}");
        }
    }
    let orig: extern "system" fn() =
        unsafe { std::mem::transmute(ORIG_CLEAR_WEATHER_PERSIST.load(Ordering::Acquire)) };
    orig();
}

/// Fix 5: Implement `_RESET_WEATHER_OVERRIDES` (empty lock/unlock stub in this build).
extern "system" fn hook_reset_weather_overrides(ctx: usize) -> i64 {
    let t = at();
    let orig: extern "system" fn(usize) -> i64 =
        unsafe { std::mem::transmute(ORIG_RESET_WEATHER_OVERRIDES.load(Ordering::Acquire)) };
    let ret = orig(ctx);
    if ctx == 0 {
        return ret;
    }

    unsafe {
        // Negative arg count at ctx+16 is a native-ID discovery query, not a script call.
        let arg_count = get::<i32>(ctx + 16);
        if arg_count < 0 {
            return ret;
        }
        t.lock_mutex();
        let g = &t.w.globals;
        let force = get::<i32>(t.g(g.force_type_idx));
        let over = get::<i32>(t.g(g.over_type_idx));
        let freeze = get::<u8>(t.g(g.freeze_weather));
        let pers_after = get::<u8>(t.g(g.persist_after_over));
        if force >= 0 || freeze != 0 || (over != -1 && pers_after == 1) {
            put::<u8>(t.g(g.freeze_weather), 0);
            if over != -1 && pers_after == 1 {
                put::<u8>(t.g(g.persist_after_over), 0);
            }
            hook_clear_weather_persist();
            if get::<i32>(t.g(g.force_type_idx)) >= 0 && get::<i32>(t.g(g.over_type_idx)) == -1 {
                t.clear_forced_weather();
            }
            tracing::debug!("weather: _RESET_WEATHER_OVERRIDES cleared residual lock/freeze");
        }
        t.unlock_mutex();
    }
    ret
}

/// Fix 4: Fix unsigned `(day_idx - 1) % num_days` wraparound on day 0.
extern "system" fn hook_get_prev_day_pattern(state: *const SeasonDayState) -> usize {
    let t = at();
    let orig: extern "system" fn(*const SeasonDayState) -> usize =
        unsafe { std::mem::transmute(ORIG_GET_PREV_DAY_PATTERN.load(Ordering::Acquire)) };
    if state.is_null() || !unsafe { weather_tables_ready(t) } {
        return orig(state);
    }

    unsafe {
        let g = &t.w.globals;
        let s = *state;
        let set_count = get::<u16>(t.g(g.weather_set_count));
        if s.cycle_idx >= u32::from(set_count) {
            return orig(state);
        }
        let sets = get::<*const SetEntry>(t.g(g.weather_sets_ptr));
        let set = *sets.add(s.cycle_idx as usize);
        if set.cycles.is_null() || s.season_idx >= u32::from(set.count) {
            return orig(state);
        }
        let cyc = *set.cycles.add(s.season_idx as usize);
        let num_days = u32::from(cyc.count);
        if cyc.days.is_null() || num_days == 0 {
            return orig(state);
        }

        if s.day_idx == 0 {
            let n = DAY0_WRAPS_FIXED.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                tracing::debug!("weather: day-0 previous-day wraparound prevented ({n}x)");
            }
        }
        let prev_idx = (s.day_idx + num_days - 1) % num_days;
        let pat_idx = *cyc.days.add(prev_idx as usize) as usize;
        let pat_count = usize::from(get::<u16>(t.g(g.day_patterns_count)));
        if pat_idx >= pat_count {
            return orig(state);
        }
        let pat_base = get::<usize>(t.g(g.day_patterns_ptr));
        pat_base + pat_idx * std::mem::size_of::<DayPattern>()
    }
}

/// Fix 3c: Align forecast/check queries with `time_offset`.
extern "system" fn hook_eval_offset_hours(hours_ahead: f32, out: *mut WeatherEvalOut) {
    let t = at();
    let time_off_hours = unsafe { get::<f32>(t.g(t.w.globals.time_offset)) } * 24.0;
    let orig: extern "system" fn(f32, *mut WeatherEvalOut) =
        unsafe { std::mem::transmute(ORIG_EVAL_OFFSET_HOURS.load(Ordering::Acquire)) };
    orig(hours_ahead + time_off_hours, out);
}

/// Fix 3a: Align Stage-2 overtime release probe and `hold_until_epoch_sec` to
/// the shifted `(clock + day_offset + time_offset)` domain.
extern "system" fn hook_update_overtime(allow_complete: u8) -> u8 {
    let t = at();
    let orig: extern "system" fn(u8) -> u8 =
        unsafe { std::mem::transmute(ORIG_UPDATE_OVERTIME.load(Ordering::Acquire)) };

    unsafe {
        let g = &t.w.globals;
        let over_before = get::<i32>(t.g(g.over_type_idx));
        if over_before == -1 {
            return 0;
        }

        // Guard against 0/0 NaN if duration <= 0 or NaN.
        let mut dur_ms = get::<f32>(t.g(g.over_dur_ms));
        if !(dur_ms > 0.0) {
            dur_ms = 1.0;
            put::<f32>(t.g(g.over_dur_ms), dur_ms);
            put::<f32>(t.g(g.over_rem_ms), 0.0);
        }

        let pers_before = get::<u8>(t.g(g.persist_after_over));
        let rel_pending_before = get::<u8>(t.g(g.release_pending));

        if allow_complete == 0 || rel_pending_before != 1 {
            let done = orig(allow_complete);
            // Fix 2b (overtime completion path): if Stage 1 finished with
            // persist_after_over == 0 and HandoffToDynamic(over_before, 0)
            // left force_type_idx set, release smoothly now that over_type_idx is -1.
            if done != 0
                && allow_complete != 0
                && rel_pending_before == 0
                && pers_before == 0
                && get::<i32>(t.g(g.force_type_idx)) >= 0
                && get::<i32>(t.g(g.over_type_idx)) == -1
            {
                let handoff: extern "system" fn(i32, u8) =
                    std::mem::transmute(ORIG_HANDOFF_TO_DYNAMIC.load(Ordering::Acquire));
                handoff(over_before, 1);
                if get::<i32>(t.g(g.force_type_idx)) >= 0 && get::<i32>(t.g(g.over_type_idx)) == -1 {
                    t.clear_forced_weather();
                }
                tracing::debug!("weather: released unmapped overtime handoff for type #{over_before}");
            }
            return done;
        }

        let dt = get::<f32>(t.g(g.frame_dt));
        let next_rem = get::<f32>(t.g(g.over_rem_ms)) - 1000.0 * dt;
        // Match the title's exact completion threshold (`1.0 - min(1.0, next_rem / dur_ms) >= 1.0`).
        if (1.0f32 - (next_rem / dur_ms).min(1.0f32)) < 1.0f32 {
            return orig(allow_complete);
        }

        // Let the title finish Stage 1 cleanly without running its mismatched Stage-2 block.
        let rel_dur = get::<f32>(t.g(g.release_dur));
        put::<u8>(t.g(g.release_pending), 0);
        let done = orig(allow_complete);
        if done == 0 {
            put::<u8>(t.g(g.release_pending), 1);
            return 0;
        }

        let cur_clock = get::<DateTime>(t.g(g.clock));
        if !clock_is_valid(&cur_clock) {
            return 1;
        }

        let mut ms_per_min = t.get_ms_per_game_min();
        if ms_per_min <= 0 {
            ms_per_min = 5000;
        }
        let base_game_sec = (rel_dur * 60_000.0) / (ms_per_min as f32);
        let mut cur_scale = get::<f32>(t.g(g.clock_time_scale));
        if cur_scale <= 0.0 {
            cur_scale = 1.0;
        }

        let day_off = get::<i32>(t.g(g.day_offset));
        let time_off = get::<f32>(t.g(g.time_offset));
        let time_off_sec = (time_off * 86_400.0) as i32;

        let mut probe = cur_clock;
        t.add_seconds(&mut probe, (cur_scale * base_game_sec) as i32);
        let future_scale = t.get_time_scale_for_tod(time_of_day_fraction(&probe));
        if future_scale > cur_scale {
            probe = cur_clock;
            t.add_seconds(&mut probe, (future_scale * base_game_sec) as i32);
        }

        // Include `time_offset` before probing dynamic weather.
        t.add_seconds(&mut probe, time_off_sec);
        let mut probe_copy = probe;
        let mut sd_state = SeasonDayState::default();
        let mut eval_out = WeatherEvalOut::default();
        t.eval_dynamic_at_date(&mut probe_copy, &mut sd_state, &mut eval_out);

        t.start_overtime_weather(eval_out.next_type, rel_dur, 0);
        put::<u8>(t.g(g.release_pending), 0);
        put::<i32>(t.g(g.hold_until_epoch_sec), 0);

        if eval_out.interp < 1.0 {
            let shifted_frac = time_of_day_fraction(&probe_copy);
            let seg_end = t.find_segment_end_time(&sd_state, shifted_frac);
            let seg_start = t.find_segment_start_time(&sd_state, shifted_frac);
            let trans_frac = get::<f32>(t.g(g.transition_frac));
            let hold_frac = (seg_start + trans_frac * (seg_end - seg_start)).clamp(0.0, 0.9999);

            let (mut h, mut m, mut s) = (0u32, 0u32, 0u32);
            t.frac_day_to_hms(hold_frac, &mut h, &mut m, &mut s);

            // Compute `hold_until` in the same shifted clock domain as expiry checks.
            let mut shifted_now = cur_clock;
            t.add_days(&mut shifted_now, day_off);
            t.add_seconds(&mut shifted_now, time_off_sec);

            let mut hold_date = shifted_now;
            hold_date.hour = h.min(23) as i32;
            hold_date.minute = m.min(59) as i32;
            hold_date.second = s.min(59) as i32;
            hold_date.ms = 0;

            if t.diff_seconds(&shifted_now, &hold_date) < 0 {
                t.add_days(&mut hold_date, 1);
            }
            put::<i32>(t.g(g.hold_until_epoch_sec), t.epoch_seconds(&hold_date, 1970));
        }

        tracing::debug!(
            "weather: synced Stage-2 release -> type #{} (rel={rel_dur:.0}s, hold={})",
            eval_out.next_type,
            get::<i32>(t.g(g.hold_until_epoch_sec))
        );
    }
    1
}

extern "system" fn hook_weather_clock_save(save_buf: usize) -> i64 {
    let orig: extern "system" fn(usize) -> i64 =
        unsafe { std::mem::transmute(ORIG_WEATHER_CLOCK_SAVE.load(Ordering::Acquire)) };
    let ret = orig(save_buf);
    if let Ok(mut wd) = watchdog().lock() {
        wd.last_save_at = Some(Instant::now());
    }
    ret
}

extern "system" fn hook_weather_clock_load(save_buf: usize) -> u64 {
    let orig: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(ORIG_WEATHER_CLOCK_LOAD.load(Ordering::Acquire)) };
    let ret = orig(save_buf);
    PENDING_SEASON_SYNC.store(true, Ordering::Release);
    if let Ok(mut wd) = watchdog().lock() {
        wd.lock_accum_sec = 0.0;
        wd.mission_ended_at = None;
    }
    ret
}

unsafe fn release_weather_lock_on_game_thread(t: &At, reason: &str) {
    unsafe {
        t.lock_mutex();
        let g = &t.w.globals;
        let old_force = get::<i32>(t.g(g.force_type_idx));
        let old_freeze = get::<u8>(t.g(g.freeze_weather));

        put::<u8>(t.g(g.freeze_weather), 0);
        put::<i32>(t.g(g.override_type_idx), -1);
        put::<u8>(t.g(g.release_pending), 0);
        if get::<i32>(t.g(g.over_type_idx)) != -1 && get::<u8>(t.g(g.persist_after_over)) == 1 {
            put::<u8>(t.g(g.persist_after_over), 0);
        }
        if get::<i32>(t.g(g.force_type_idx)) >= 0 {
            hook_clear_weather_persist();
            if get::<i32>(t.g(g.force_type_idx)) >= 0 && get::<i32>(t.g(g.over_type_idx)) == -1 {
                t.clear_forced_weather();
            }
        }
        t.unlock_mutex();
        tracing::info!("weather: released orphaned lock (force=#{old_force}, frozen={old_freeze}) — {reason}");
    }
}

unsafe fn sync_season_on_game_thread(t: &At, target_rank: i32) {
    if !(0..MAX_SUBSEASONS as i32).contains(&target_rank) {
        return;
    }
    let dst_ci = (target_rank as usize) / 2;
    let dst_si = (target_rank as usize) % 2;
    unsafe {
        let g = &t.w.globals;
        let set_count = usize::from(get::<u16>(t.g(g.weather_set_count)));
        let sets = get::<*const SetEntry>(t.g(g.weather_sets_ptr));
        if sets.is_null() || dst_ci >= set_count {
            return;
        }
        let set = *sets.add(dst_ci);
        if set.cycles.is_null() || dst_si >= usize::from(set.count) {
            return;
        }
        let cyc = *set.cycles.add(dst_si);
        let cur_ci = get::<u32>(t.g(g.active_cycle_idx));
        let cur_si = get::<u32>(t.g(g.active_season_idx));

        t.lock_mutex();
        t.set_weather_cycle_season(set.hash, cyc.hash);
        t.unlock_mutex();
        tracing::info!(
            "weather: synced season ({cur_ci}, {cur_si}) -> ({dst_ci}, {dst_si}) (DOY {})",
            cyc.day_of_year
        );
    }
}

/// Fix 3b (stale hold timer), Fix 6 (monotonic season sync), and Fix 7
/// (free-roam orphaned-lock watchdog).
extern "system" fn hook_update_dynamic() {
    let t = at();

    // Fix 3b: Clear expired or mismatched hold timer before dynamic evaluation.
    unsafe {
        let g = &t.w.globals;
        let hold = get::<i32>(t.g(g.hold_until_epoch_sec));
        if hold > 0 {
            let clk = get::<DateTime>(t.g(g.clock));
            if clock_is_valid(&clk) {
                let mut shifted = clk;
                let day_off = get::<i32>(t.g(g.day_offset));
                let time_off = get::<f32>(t.g(g.time_offset));
                t.add_days(&mut shifted, day_off);
                t.add_seconds(&mut shifted, (time_off * 86_400.0) as i32);
                let now_sec = i64::from(t.epoch_seconds(&shifted, 1970));
                let hold64 = i64::from(hold);
                if hold64 < now_sec || hold64 > now_sec + 86_400 {
                    put::<i32>(t.g(g.hold_until_epoch_sec), 0);
                    tracing::debug!("weather: cleared stale/mismatched hold timer ({:+}h)", (hold64 - now_sec) / 3600);
                }
            }
        }
    }

    let orig: extern "system" fn() =
        unsafe { std::mem::transmute(ORIG_UPDATE_DYNAMIC.load(Ordering::Acquire)) };
    orig();

    unsafe {
        if !weather_tables_ready(t) {
            return;
        }
        let g = &t.w.globals;
        let clk = get::<DateTime>(t.g(g.clock));
        if !clock_is_valid(&clk) {
            return;
        }

        // Prime the runtime `DayPattern` map once tables are populated.
        let _ = ensure_season_map(t);

        let now = Instant::now();
        let on_mission = get::<u8>(t.g(g.on_mission_flag));
        let active_presets = get_active_preset_count(t);
        let clock_paused = get::<u8>(t.g(g.clock_paused_flag));
        let force_type = get::<i32>(t.g(g.force_type_idx));
        let over_type = get::<i32>(t.g(g.over_type_idx));
        let pers_after = get::<u8>(t.g(g.persist_after_over));
        let rel_pending = get::<u8>(t.g(g.release_pending));
        let frozen = get::<u8>(t.g(g.freeze_weather));
        let script_prev = get::<i32>(t.g(g.script_trans_prev));
        let script_next = get::<i32>(t.g(g.script_trans_next));
        let cur_ci = get::<u32>(t.g(g.active_cycle_idx));
        let cur_si = get::<u32>(t.g(g.active_season_idx));
        let cur_rank = (cur_ci * 2 + cur_si) as i32;
        let story_min_rank = query_story_min_rank(t);

        let release_in_flight = rel_pending != 0 || (over_type != -1 && pers_after == 0);
        let script_trans_active = script_prev != -1 && script_next != -1;

        let mut release_reason: Option<&'static str> = None;
        let mut sync_target: Option<i32> = None;

        if let Ok(mut wd) = watchdog().lock() {
            let elapsed_sec = wd
                .last_tick_at
                .map(|prev| now.saturating_duration_since(prev).as_secs_f32().min(0.25))
                .unwrap_or(0.0);
            wd.last_tick_at = Some(now);

            let sec_key = clk.hour * 3600 + clk.minute * 60 + clk.second;
            if sec_key != wd.last_clock_sec_key {
                wd.last_clock_sec_key = sec_key;
                wd.last_clock_adv_at = Some(now);
            }
            let clock_running = clock_paused == 0
                && wd
                    .last_clock_adv_at
                    .is_some_and(|t0| now.saturating_duration_since(t0) < CLOCK_RUNNING_WINDOW);

            if (wd.prev_on_mission != 0 && on_mission == 0)
                || (wd.prev_active_presets > 0 && active_presets == 0)
            {
                wd.mission_ended_at = Some(now);
                wd.lock_accum_sec = 0.0;
            }
            wd.prev_on_mission = on_mission;
            wd.prev_active_presets = active_presets;

            if story_min_rank != wd.last_story_rank {
                if wd.last_story_rank >= 0 && story_min_rank > wd.last_story_rank {
                    PENDING_SEASON_SYNC.store(true, Ordering::Release);
                }
                wd.last_story_rank = story_min_rank;
            }

            // Fix 6: Monotonic season reconciliation (never demotes subseasons).
            if PENDING_SEASON_SYNC.load(Ordering::Acquire) {
                if story_min_rank <= cur_rank {
                    PENDING_SEASON_SYNC.store(false, Ordering::Release);
                } else if on_mission == 0
                    && active_presets == 0
                    && force_type < 0
                    && frozen == 0
                    && over_type == -1
                    && !script_trans_active
                {
                    PENDING_SEASON_SYNC.store(false, Ordering::Release);
                    sync_target = Some(story_min_rank);
                }
            }

            // Fix 7: Free-roam orphaned-lock / freeze watchdog.
            let has_lock = force_type >= 0 || frozen != 0;
            let in_freeroam =
                on_mission == 0 && active_presets == 0 && !release_in_flight && !script_trans_active;
            if has_lock && in_freeroam {
                if force_type != wd.tracked_lock_type || frozen != wd.tracked_frozen {
                    wd.tracked_lock_type = force_type;
                    wd.tracked_frozen = frozen;
                    wd.lock_accum_sec = 0.0;
                }
                let recent_mission = wd
                    .mission_ended_at
                    .is_some_and(|t0| now.saturating_duration_since(t0) < RECENT_WINDOW);
                let recent_save = wd
                    .last_save_at
                    .is_some_and(|t0| now.saturating_duration_since(t0) < RECENT_WINDOW);
                let (target_sec, why) = if recent_mission {
                    (POST_MISSION_GRACE_SEC, "post-mission grace elapsed")
                } else if recent_save {
                    (POST_SAVE_GRACE_SEC, "post-save grace elapsed")
                } else {
                    (FREEROAM_TIMEOUT_SEC, "free-roam timeout elapsed")
                };
                if clock_running {
                    wd.lock_accum_sec += elapsed_sec;
                    if wd.lock_accum_sec >= target_sec {
                        wd.lock_accum_sec = 0.0;
                        wd.tracked_lock_type = -2;
                        wd.tracked_frozen = 0;
                        wd.mission_ended_at = None;
                        release_reason = Some(why);
                    }
                }
            } else {
                wd.lock_accum_sec = 0.0;
                wd.tracked_lock_type = -2;
                wd.tracked_frozen = 0;
            }
        }

        if let Some(target_rank) = sync_target {
            sync_season_on_game_thread(t, target_rank);
        }
        if let Some(why) = release_reason {
            release_weather_lock_on_game_thread(t, why);
        }
    }
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

/// Whether `LARP_WEATHER_FIX` asks for the fixes: opt-in, only when it is `1`.
///
/// Enabled by default (opt-out with `LARP_WEATHER_FIX=0` / `off` / `false`).
fn parse_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

fn env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("LARP_WEATHER_FIX").ok().as_deref()))
}

/// Atomically places the 1 byte patch + 10 detours; if ANY site fails to patch
/// or detour, rolls back every previously placed site and clears its original
/// trampoline pointer so the title is never left half-patched (review fix on
/// LarpCity PR #3715).
fn install_all_atomic<FPatch, FDetour, FRestore>(
    w: Weather,
    base: usize,
    detours: &[(&str, Function, usize, &AtomicUsize); 10],
    mut apply_patch: FPatch,
    mut apply_detour: FDetour,
    mut restore_bytes: FRestore,
) -> Result<usize, String>
where
    FPatch: FnMut(usize, &[u8], &[u8]) -> Result<(), String>,
    FDetour: FnMut(usize, &[u8], &[usize], usize, &AtomicUsize) -> Result<(), String>,
    FRestore: FnMut(usize, &[u8]),
{
    // Fix 1: 3-byte surgical patch (`mov r8b, 1` -> `mov r8b, bl`).
    let p = w.overtime_persist_patch;
    apply_patch(base + p.rva, p.old, p.new)
        .map_err(|e| format!("overtime persist patch at title+{:#x} failed: {e}", p.rva))?;

    let mut placed_detours: Vec<(usize, &'static [u8], &AtomicUsize)> = Vec::with_capacity(detours.len());
    for &(name, f, hook, original) in detours {
        if let Err(e) = apply_detour(base + f.rva, f.entry, f.rip_relative, hook, original) {
            // Roll back in reverse order so the mapped image is restored verbatim.
            for (addr, orig_bytes, orig_tramp) in placed_detours.into_iter().rev() {
                restore_bytes(addr, orig_bytes);
                orig_tramp.store(0, Ordering::Release);
            }
            restore_bytes(base + p.rva, p.old);
            return Err(format!("{name} at title+{:#x} not detoured: {e}; rolled back all weather hooks", f.rva));
        }
        placed_detours.push((base + f.rva, f.entry, original));
    }

    Ok(1 + placed_detours.len())
}

/// Restores original instructions over a patched/detoured site during rollback.
unsafe fn restore_code_bytes(target: usize, orig: &[u8]) {
    let mut current = vec![0u8; orig.len()];
    // SAFETY: mapped code verified readable at `target`; reading current bytes
    // lets `larp_loader::patch` restore `orig` through `VirtualProtect` + `FlushInstructionCache`.
    unsafe { core::ptr::copy_nonoverlapping(target as *const u8, current.as_mut_ptr(), orig.len()) };
    if current != orig {
        if let Err(e) = unsafe { larp_loader::patch(target, &current, orig) } {
            tracing::error!("weather: rollback at {target:#x} failed: {e}");
        }
    }
}

/// Installs the dynamic weather and season fixes in the mapped image at `base`
/// if this build has a weather hook table (`larp_game::hooks::Hooks::weather`).
/// Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    // Install #5618 calendar rain sky & linear coverage BEFORE sov87 detours
    // `Weather_UpdatePerFrame` (0x2370F50), so its entry-byte check passes.
    rain::install_for_build(blake3_hex, base);
    if !env_enabled() {
        tracing::debug!("weather: not installed (LARP_WEATHER_FIX=1 installs the fixes)");
        return;
    }
    let Some(w) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.weather) else {
        tracing::debug!("weather: no hook table for this build");
        return;
    };

    // Nothing is placed unless every one of the eleven sites is this build's
    // shape. A partial install leaves the title half-patched, and the fixes
    // that arm state (the season sync, whose `PENDING_SEASON_SYNC` starts set,
    // and the watchdog) would then drive a schedule the missing site was
    // supposed to feed.
    let expected: [(&str, usize, &[u8]); 11] = [
        ("overtime_persist_patch", w.overtime_persist_patch.rva, w.overtime_persist_patch.old),
        ("clear_weather_persist", w.clear_weather_persist.rva, w.clear_weather_persist.entry),
        ("reset_weather_overrides", w.reset_weather_overrides.rva, w.reset_weather_overrides.entry),
        ("find_weather_in_season", w.find_weather_in_season.rva, w.find_weather_in_season.entry),
        ("handoff_to_dynamic", w.handoff_to_dynamic.rva, w.handoff_to_dynamic.entry),
        ("eval_offset_hours", w.eval_offset_hours.rva, w.eval_offset_hours.entry),
        ("get_prev_day_pattern", w.get_prev_day_pattern.rva, w.get_prev_day_pattern.entry),
        ("update_dynamic", w.update_dynamic.rva, w.update_dynamic.entry),
        ("update_overtime", w.update_overtime.rva, w.update_overtime.entry),
        ("weather_clock_save", w.weather_clock_save.rva, w.weather_clock_save.entry),
        ("weather_clock_load", w.weather_clock_load.rva, w.weather_clock_load.entry),
    ];
    for (name, rva, want) in expected {
        // SAFETY: the table is for this exact image (its BLAKE3 hash), mapped
        // at `base`, and no title code runs yet.
        let got = unsafe { core::slice::from_raw_parts((base + rva) as *const u8, want.len()) };
        if got != want {
            tracing::warn!(
                "weather: title+{rva:#x} ({name}) is not the shape this table has for this build; \
                 the weather fix is left out"
            );
            return;
        }
    }

    let detours: [(&str, Function, usize, &AtomicUsize); 10] = [
        (
            "clear_weather_persist",
            w.clear_weather_persist,
            hook_clear_weather_persist as *const () as usize,
            &ORIG_CLEAR_WEATHER_PERSIST,
        ),
        (
            "reset_weather_overrides",
            w.reset_weather_overrides,
            hook_reset_weather_overrides as *const () as usize,
            &ORIG_RESET_WEATHER_OVERRIDES,
        ),
        (
            "find_weather_in_season",
            w.find_weather_in_season,
            hook_find_weather_in_season as *const () as usize,
            &ORIG_FIND_WEATHER_IN_SEASON,
        ),
        (
            "handoff_to_dynamic",
            w.handoff_to_dynamic,
            hook_handoff_to_dynamic as *const () as usize,
            &ORIG_HANDOFF_TO_DYNAMIC,
        ),
        (
            "eval_offset_hours",
            w.eval_offset_hours,
            hook_eval_offset_hours as *const () as usize,
            &ORIG_EVAL_OFFSET_HOURS,
        ),
        (
            "get_prev_day_pattern",
            w.get_prev_day_pattern,
            hook_get_prev_day_pattern as *const () as usize,
            &ORIG_GET_PREV_DAY_PATTERN,
        ),
        (
            "update_dynamic",
            w.update_dynamic,
            hook_update_dynamic as *const () as usize,
            &ORIG_UPDATE_DYNAMIC,
        ),
        (
            "update_overtime",
            w.update_overtime,
            hook_update_overtime as *const () as usize,
            &ORIG_UPDATE_OVERTIME,
        ),
        (
            "weather_clock_save",
            w.weather_clock_save,
            hook_weather_clock_save as *const () as usize,
            &ORIG_WEATHER_CLOCK_SAVE,
        ),
        (
            "weather_clock_load",
            w.weather_clock_load,
            hook_weather_clock_load as *const () as usize,
            &ORIG_WEATHER_CLOCK_LOAD,
        ),
    ];

    match install_all_atomic(
        w,
        base,
        &detours,
        // SAFETY: all 11 sites were verified above before any title thread runs.
        |addr, old, new| unsafe { larp_loader::patch(addr, old, new) }.map_err(|e| e.to_string()),
        |addr, entry, rip_rel, hook, orig| {
            unsafe { larp_loader::detour(addr, entry, rip_rel, hook, orig) }.map_err(|e| e.to_string())
        },
        |addr, orig| unsafe { restore_code_bytes(addr, orig) },
    ) {
        Ok(placed) => {
            // Publish `AT` ONLY after all 11 hooks succeed atomically.
            let _ = AT.set(At { w, base });
            tracing::info!("weather: dynamic weather & season fixes installed ({placed}/11 hooks)");
        }
        Err(why) => {
            tracing::warn!("weather: {why}; weather fix left disabled");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AT, AtomicUsize, Ordering, install_all_atomic, parse_enabled};

    #[test]
    fn weather_fix_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" 1 ")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("false")));
        assert!(!parse_enabled(Some("no")));
    }

    /// If any detour fails mid-install, every previously placed patch/detour
    /// must be rolled back verbatim, every trampoline pointer cleared, and `AT`
    /// left unset.
    #[test]
    fn partial_detour_failure_rolls_back_all_sites_and_leaves_at_unset() {
        let w = larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
            .and_then(|h| h.weather)
            .expect("weather hook table");
        let origs: [AtomicUsize; 10] = std::array::from_fn(|_| AtomicUsize::new(0));
        let detours = [
            ("clear_weather_persist", w.clear_weather_persist, 1, &origs[0]),
            ("reset_weather_overrides", w.reset_weather_overrides, 2, &origs[1]),
            ("find_weather_in_season", w.find_weather_in_season, 3, &origs[2]),
            ("handoff_to_dynamic", w.handoff_to_dynamic, 4, &origs[3]),
            ("eval_offset_hours", w.eval_offset_hours, 5, &origs[4]),
            ("get_prev_day_pattern", w.get_prev_day_pattern, 6, &origs[5]),
            ("update_dynamic", w.update_dynamic, 7, &origs[6]),
            ("update_overtime", w.update_overtime, 8, &origs[7]),
            ("weather_clock_save", w.weather_clock_save, 9, &origs[8]),
            ("weather_clock_load", w.weather_clock_load, 10, &origs[9]),
        ];

        let patched: std::cell::RefCell<std::collections::BTreeMap<usize, Vec<u8>>> =
            std::cell::RefCell::new(std::collections::BTreeMap::new());
        let mut detour_calls = 0usize;
        let result = install_all_atomic(
            w,
            0x1000_0000,
            &detours,
            |addr, _old, new| {
                patched.borrow_mut().insert(addr, new.to_vec());
                Ok(())
            },
            |addr, entry, _rip_rel, _hook, orig| {
                detour_calls += 1;
                if detour_calls == 4 {
                    return Err("injected failure on detour #4".to_owned());
                }
                patched.borrow_mut().insert(addr, vec![0xE9; entry.len()]);
                orig.store(0xDEAD_0000 + detour_calls, Ordering::Release);
                Ok(())
            },
            |addr, orig_bytes| {
                patched.borrow_mut().insert(addr, orig_bytes.to_vec());
            },
        );

        assert!(result.is_err(), "injected failure must fail installation");
        assert!(AT.get().is_none(), "AT must stay unset on failed install");
        let patched = patched.borrow();
        // Byte patch and detours #1..#3 must all have been restored to original bytes.
        assert_eq!(patched.get(&(0x1000_0000 + w.overtime_persist_patch.rva)).map(Vec::as_slice), Some(w.overtime_persist_patch.old));
        assert_eq!(patched.get(&(0x1000_0000 + w.clear_weather_persist.rva)).map(Vec::as_slice), Some(w.clear_weather_persist.entry));
        assert_eq!(patched.get(&(0x1000_0000 + w.reset_weather_overrides.rva)).map(Vec::as_slice), Some(w.reset_weather_overrides.entry));
        assert_eq!(patched.get(&(0x1000_0000 + w.find_weather_in_season.rva)).map(Vec::as_slice), Some(w.find_weather_in_season.entry));
        for orig in &origs {
            assert_eq!(orig.load(Ordering::Acquire), 0, "all trampoline pointers must be cleared on rollback");
        }
    }
}

// ===========================================================================
// Calendar rain sky & coverage fixes (larpcity/larp #5574 / #5618)
// ===========================================================================
mod rain {
// Two opt-in fixes for rain from the title's weather calendar (#5574).
// The sites are in `larp_game::hooks::WeatherRain`, placed by `apps/larp`
// `hooks.rs` `weather_rain`; every site's bytes are compared first.
//
// The manager picks the weather from a fixed calendar (cycle set, variant,
// list of days, slots of hour and type) indexed by the game clock, in
// `Weather_UpdatePerFrame` (`+0x2370f50`). The calendar's rain types get a
// non-zero rain value, but they draw the sky of a type without rain, whose
// cloud gives the rain map almost no density: the rain effect is never
// made (or barely), while a mission's rain (type 36) rains.
//
// - `LARP_WEATHER_RAIN_SKY=1|N` (`weather/rain_sky.rs`): the season's
//   types named for rain that draw a sky some type without rain draws get
//   the sky preset (+0x28 only) of the base type of their name (`1`), or
//   of type N (2-167). Memory only; nothing is saved; a type shown waits
//   up to 120 s.
// - `LARP_WEATHER_RAIN_LINEAR=1` (`weather/rain_linear.rs`,
//   `LARP_WEATHER_RAIN_LINEAR_EXP` in [0.25, 1), default 0.5): the rain
//   map's coverage value `K` (+0x82C of the density pass's constant block)
//   is sent to the card as `K^EXP` inside (0, 1): at the downpour's 0.6
//   the map's `2K - 1` term goes from 0.2 to 0.55; 0 and 1 unchanged. A
//   per-thread copy of the block is sent; the title's block is not
//   written.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{LazyLock, OnceLock};

use larp_game::hooks::{Code, WeatherRain};
use larp_loader::callhook::{self, Regs};

/// The build's sites (`larp_game::hooks::WeatherRain`), set by [`install`].
static TABLE: OnceLock<&'static WeatherRain> = OnceLock::new();

/// # Panics
/// Before [`install`] set the table; every caller runs after it.
fn table() -> &'static WeatherRain {
    TABLE
        .get()
        .expect("weather: the table is set before any hook runs")
}

mod rain_linear {
// `LARP_WEATHER_RAIN_LINEAR=1` (`LARP_WEATHER_RAIN_LINEAR_EXP`, default
// 0.5): the rain map's coverage value is sent to the card raised to a
// power below 1, so a partial rain value covers more (the checked build).
//
// The compute `6336cb3769fc53d7` builds the rain map as
// `sat(sat(2K + M - 1) * D)`: `K` is the float at `+0x82C` of the 3424-byte
// constant block of the weather's density pass, `M` a thresholded mask and
// `D` the cloud volume. At `K = 0.6` (the seasons' downpour) the `2K - 1`
// term is only 0.2, so the map stays near `0.2 * D` wherever `M` is low,
// while at `K = 1` (missions) it is `D` everywhere. With `K^0.5` the term
// is 0.55 at `K = 0.6`. Where `M` is low on the map is not measured, so
// how much more rain shows is not known in advance. Of the 493 shaders
// that bind the block in the frame measured, only `6336cb` reads `+0x82C`
// (the hand-written replacement of `136986` does not); on the CPU nothing
// reads it back (the title stores it at `+0x545d645` and sends the block
// once).
//
// With the switch, the block's one send (the `call` at `+0x545f66c` in
// `+0x545bfa0`, to the upload at `+0x52dd400`) takes its source from a
// per-thread copy of ours whose `K` is `K^EXP` when `K` is inside (0, 1).
// The upload's three paths seen (small buffer `+0x4f45aa`, large buffer
// `+0x4f4a54`, texture `+0x4f47a6`) copy the source before returning, and
// its failure path (`+0x4f4abd`) copies nothing. The title's block is
// never written, so nothing compounds; 0 (no rain) and 1 stay as they
// are, and the curve is continuous through a weather blend (the title
// composes `K` before the store). The descriptor slot we point at our
// copy (`[rbp+0xf98]`) is written again by the next send (`+0x545f6c2`,
// reached on both sides of the `je` at `+0x545f68f`) before anything
// reads it.

use std::cell::UnsafeCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use larp_loader::callhook::{self, Regs};

use super::{first_mismatch, table};

/// The block's length and `K`'s offset in it (the sites are in
/// `larp_game::hooks::RainCoverage`).
const LEN: usize = 0xd60;
const K_AT: usize = 0x82c;

/// The exponent's range and default.
const EXP_MIN: f32 = 0.25;
const EXP_MAX: f32 = 1.0;
const EXP_DEFAULT: f32 = 0.5;

/// A log line when `K` moved by this much, at most once per [`LOG_GAP`].
const LOG_STEP: f32 = 0.02;
const LOG_GAP: Duration = Duration::from_secs(10);

static BASE: AtomicUsize = AtomicUsize::new(0);
static EXP_BITS: AtomicU32 = AtomicU32::new(0);
static SEEN: AtomicBool = AtomicBool::new(false);
static REFUSED: AtomicBool = AtomicBool::new(false);
/// The `K` last logged and when.
static LOGGED: Mutex<Option<(f32, Instant)>> = Mutex::new(None);

#[repr(C, align(16))]
struct Block(UnsafeCell<[u8; LEN]>);

thread_local! {
    /// The block as sent; per thread, so two sends can never share it.
    static OURS: Block = const { Block(UnsafeCell::new([0; LEN])) };
}

/// `LARP_WEATHER_RAIN_LINEAR_EXP`: inside [0.25, 1), else the default
/// (`Err` with the value refused).
pub(super) fn exponent(value: Option<&str>) -> Result<f32, String> {
    let Some(v) = value else {
        return Ok(EXP_DEFAULT);
    };
    v.trim()
        .parse::<f32>()
        .ok()
        .filter(|e| (EXP_MIN..EXP_MAX).contains(e))
        .ok_or_else(|| v.to_owned())
}

/// The `K` sent: `k^exp` inside (0, 1), the title's own value otherwise
/// (0, 1, out of range, NaN).
pub(super) fn curve(k: f32, exp: f32) -> f32 {
    if k > 0.0 && k < 1.0 { k.powf(exp) } else { k }
}

/// What [`rewrite`] did with one send.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sent {
    /// Not the block's send as checked: left alone.
    Refused,
    /// `K` kept (0, 1, out of range): the title's block goes.
    Kept(f32),
    /// Our copy goes, with `K` curved.
    Curved(f32, f32),
}

/// The send's source descriptor: kind, source, length.
#[derive(Clone, Copy, Debug)]
struct Descriptor {
    kind: u32,
    from: usize,
    len: usize,
}

/// Fills `ours` from `block` (the title's, as the descriptor names it) and
/// curves its `K`, if the descriptor is the checked send of `expected`.
fn rewrite(
    d: Descriptor,
    expected: usize,
    block: &[u8; LEN],
    ours: &mut [u8; LEN],
    exp: f32,
) -> Sent {
    if d.kind != 1 || d.from != expected || d.len != LEN {
        return Sent::Refused;
    }
    let k = f32::from_le_bytes(block[K_AT..K_AT + 4].try_into().unwrap());
    let sent = curve(k, exp);
    if sent.to_bits() == k.to_bits() {
        return Sent::Kept(k);
    }
    ours.copy_from_slice(block);
    ours[K_AT..K_AT + 4].copy_from_slice(&sent.to_le_bytes());
    Sent::Curved(k, sent)
}

/// Logs `K` when it moved by [`LOG_STEP`] since the last line, at most
/// once per [`LOG_GAP`].
fn log_k(k: f32, sent: f32) {
    let Ok(mut last) = LOGGED.try_lock() else {
        return;
    };
    let now = Instant::now();
    let due = match *last {
        None => true,
        Some((was, at)) => (k - was).abs() >= LOG_STEP && now.duration_since(at) >= LOG_GAP,
    };
    if due {
        *last = Some((k, now));
        if sent.to_bits() == k.to_bits() {
            tracing::info!("weather rain linear: K {k:.3} sent as is");
        } else {
            tracing::info!("weather rain linear: K {k:.3} sent as {sent:.3}");
        }
    }
}

/// Before the upload: if this is the block's send as checked, hands it our
/// copy with the curved `K`.
unsafe extern "C" fn before(regs: *mut Regs) {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    // SAFETY: the thunk's saved registers; we write none of them.
    let src = unsafe { &*regs }.r8 as usize;
    // SAFETY: at the checked site `r8` is the title's source descriptor on
    // its stack (`lea r8, [rbp+0xf90]`), filled by the checked bytes just
    // before the call.
    let d = unsafe {
        Descriptor {
            kind: (src as *const u32).read_unaligned(),
            from: ((src + 8) as *const usize).read_unaligned(),
            len: ((src + 0x10) as *const usize).read_unaligned(),
        }
    };
    let expected = base + table().coverage.block;
    let exp = f32::from_bits(EXP_BITS.load(Ordering::Relaxed));
    let sent = if d.kind == 1 && d.from == expected && d.len == LEN {
        // SAFETY: the title's block, an image global of the checked build
        // of `LEN` bytes (just compared with the descriptor).
        let block = unsafe { &*(expected as *const [u8; LEN]) };
        OURS.with(|ours| {
            // SAFETY: this thread's copy, which nothing else touches, and
            // nothing in this call reenters it.
            let buf = unsafe { &mut *ours.0.get() };
            let sent = rewrite(d, expected, block, buf, exp);
            if let Sent::Curved(..) = sent {
                // SAFETY: the descriptor read above; the upload copies our
                // buffer before it returns, and the slot is written again
                // before anything reads it (see the module's notes).
                unsafe { ((src + 8) as *mut usize).write_unaligned(buf.as_ptr() as usize) };
            }
            sent
        })
    } else {
        Sent::Refused
    };
    match sent {
        Sent::Refused => {
            if !REFUSED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    kind = d.kind,
                    len = d.len,
                    "weather rain linear: a send at the site is not the block's: left alone (once)"
                );
            }
        }
        Sent::Kept(k) => log_k(k, k),
        Sent::Curved(k, s) => log_k(k, s),
    }
    if !SEEN.swap(true, Ordering::Relaxed) {
        tracing::info!("weather rain linear: first send seen ({sent:?})");
    }
}

/// Places the switch if every site is the checked build's. `exp` is the raw
/// `LARP_WEATHER_RAIN_LINEAR_EXP`.
///
/// # Safety
/// `base` is the mapped title image; no title thread runs yet.
pub(super) unsafe fn install(base: usize, exp: Option<&str>) {
    let exp = match exponent(exp) {
        Ok(e) => e,
        Err(v) => {
            tracing::warn!(
                "weather rain linear: LARP_WEATHER_RAIN_LINEAR_EXP={v:?} is not a number in \
                 [{EXP_MIN}, {EXP_MAX}): {EXP_DEFAULT} instead"
            );
            EXP_DEFAULT
        }
    };
    let c = table().coverage;
    if let Some(rva) = first_mismatch(base, &[c.send, c.upload, c.copy, c.store, c.owner]) {
        tracing::warn!("weather rain linear: title+{rva:#x} is not the code the table names: off");
        return;
    }
    EXP_BITS.store(exp.to_bits(), Ordering::Relaxed);
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `redirect_call` checks the call's target.
    match unsafe { callhook::redirect_call(base + c.upload_call.rva, base + c.upload.rva, before) }
    {
        Ok(()) => tracing::info!("weather rain linear: on, K sent as K^{exp}"),
        Err(e) => {
            BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "weather rain linear: not placed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_lies_inside_the_block() {
        assert!(K_AT + 4 <= LEN);
    }

    #[test]
    fn the_curve_leaves_the_ends_alone() {
        assert_eq!(curve(0.0, 0.5), 0.0);
        assert_eq!(curve(1.0, 0.5), 1.0);
        assert_eq!(curve(-0.2, 0.5), -0.2);
        assert_eq!(curve(1.5, 0.5), 1.5);
        assert!(curve(f32::NAN, 0.5).is_nan());
        assert!((curve(0.6, 0.5) - 0.7746).abs() < 1e-3);
        assert!(curve(0.25, 0.5) > 0.25);
    }

    #[test]
    fn the_exponent_stays_in_range() {
        assert_eq!(exponent(None), Ok(0.5));
        assert_eq!(exponent(Some("0.7")), Ok(0.7));
        assert_eq!(exponent(Some(" 0.25 ")), Ok(0.25));
        assert!(exponent(Some("1")).is_err());
        assert!(exponent(Some("0,5")).is_err());
        assert!(exponent(Some("0.1")).is_err());
        assert!(exponent(Some("x")).is_err());
        assert!(exponent(Some("NaN")).is_err());
    }

    fn block_with(k: f32) -> Box<[u8; LEN]> {
        let mut b = Box::new([0u8; LEN]);
        for (i, x) in b.iter_mut().enumerate() {
            *x = i as u8;
        }
        b[K_AT..K_AT + 4].copy_from_slice(&k.to_le_bytes());
        b
    }

    const AT: usize = 0x7000_0000;

    fn good() -> Descriptor {
        Descriptor {
            kind: 1,
            from: AT,
            len: LEN,
        }
    }

    #[test]
    fn a_rain_value_is_curved_in_our_copy_only() {
        let block = block_with(0.6);
        let mut ours = Box::new([0u8; LEN]);
        let sent = rewrite(good(), AT, &block, &mut ours, 0.5);
        let Sent::Curved(k, s) = sent else {
            panic!("{sent:?}")
        };
        assert_eq!(k, 0.6);
        assert!((s - 0.6f32.sqrt()).abs() < 1e-6);
        assert_eq!(
            f32::from_le_bytes(block[K_AT..K_AT + 4].try_into().unwrap()),
            0.6
        );
        assert_eq!(
            f32::from_le_bytes(ours[K_AT..K_AT + 4].try_into().unwrap()),
            s
        );
        assert_eq!(ours[..K_AT], block[..K_AT]);
        assert_eq!(ours[K_AT + 4..], block[K_AT + 4..]);
    }

    #[test]
    fn the_ends_and_nan_send_the_title_block() {
        for k in [0.0, 1.0, f32::NAN, 2.0] {
            let block = block_with(k);
            let mut ours = Box::new([0u8; LEN]);
            assert!(
                matches!(rewrite(good(), AT, &block, &mut ours, 0.5), Sent::Kept(_)),
                "{k}"
            );
            assert!(ours.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn another_descriptor_is_refused() {
        let block = block_with(0.6);
        let mut ours = Box::new([0u8; LEN]);
        for d in [
            Descriptor { kind: 0, ..good() },
            Descriptor {
                from: AT + 0x10,
                ..good()
            },
            Descriptor {
                len: 0x7e30,
                ..good()
            },
        ] {
            assert_eq!(rewrite(d, AT, &block, &mut ours, 0.5), Sent::Refused);
        }
    }
}
}

mod rain_sky {
// `LARP_WEATHER_RAIN_SKY=1|N`: the seasons' rain types get a sky with rain
// clouds (the checked build).
//
// Each weather type's entry (0x38 bytes) points at +0x28 to its sky preset
// (what the frame draws: clouds, their textures, the rain the preset
// carries) and at +0x30 to its info (whose hash is the type's name, which
// the phone's app shows). No type of the seasons named for rain (DRIZZLE,
// SHOWER, RAIN, ...) points at a preset with rain: the winter's drizzle
// (60) and shower (61) draw the sky of "scattered clouds" (59), whose cloud
// cover leaves the rain map empty over the player.
//
// With `1`, each such type's +0x28 points at the preset of the base type
// (0-15) of its name; with `N`, at type N's (36: the mission's rain, whose
// dense clouds were seen to rain). Only those pointers change, in memory:
// the calendar, the types' components, the info and the save stay as they
// are, and nothing of it outlives the process: opening the game without
// the switch is the way back. A table loaded anew is changed again; a
// table the checks refuse is left as it is.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::{table, with_script_lock};

/// A type entry's size, its preset pointer and its info pointer.
const ENTRY: usize = 0x38;
const PRESET: usize = 0x28;
const INFO: usize = 0x30;
/// The checked build's counts: types, presets, infos.
const TYPES: u32 = 168;
const PRESETS: u32 = 25;
const INFOS: u32 = 26;
/// The base types, whose hash is their name's and their preset's.
const BASE_TYPES: usize = 16;
/// How often a change already made is checked for a table loaded anew in place.
const CHECK_EVERY: Duration = Duration::from_secs(1);
/// How long a change waits for a rain type to leave the weather shown.
const HOLD_AT_MOST: Duration = Duration::from_secs(120);

/// The title's name hash (`joaat`, lower case).
pub(super) const fn joaat(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        h = h.wrapping_add(bytes[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Rain names of the seasons' types, and the base type whose preset each gets.
const RAIN: [(&str, &str); 7] = [
    ("DRIZZLE", "DRIZZLE"),
    ("SHOWER", "SHOWER"),
    ("RAIN", "RAIN"),
    ("THUNDER", "THUNDER"),
    ("THUNDERSTORM", "THUNDERSTORM"),
    // No base type of these names: the nearest.
    ("HEAVYRAIN", "RAIN"),
    ("TROPICALSTORM", "THUNDERSTORM"),
];
/// Base types checked by hash before anything is written (with the ones `RAIN` names).
const SENTINELS: [&str; 3] = ["SUNNY", "CLOUDS", "OVERCAST"];

/// What the switch asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    /// Each rain type gets the preset of the base type of its name.
    Base,
    /// Every rain type gets type N's preset.
    Type(u32),
}

pub(super) fn mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::Base,
        Some(v) => match v.parse::<u32>() {
            Ok(n) if (2..TYPES).contains(&n) => Mode::Type(n),
            _ => Mode::Off,
        },
        None => Mode::Off,
    }
}

/// The title's memory as this module sees it (a fake one in the tests).
pub(super) trait Mem {
    /// Fills `out` from an address; false where it is not all readable.
    fn read(&self, at: usize, out: &mut [u8]) -> bool;
    /// Writes 8 bytes; false where it would not.
    fn write_ptr(&mut self, at: usize, value: usize) -> bool;
}

fn read_u32(mem: &impl Mem, at: usize) -> Option<u32> {
    let mut b = [0; 4];
    mem.read(at, &mut b).then(|| u32::from_le_bytes(b))
}

fn read_usize(mem: &impl Mem, at: usize) -> Option<usize> {
    let mut b = [0; 8];
    mem.read(at, &mut b).then(|| u64::from_le_bytes(b) as usize)
}

/// The table as the image globals give it: where, how many types, the presets' table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Print {
    pub table: usize,
    pub count: u32,
    pub presets: usize,
    pub preset_count: u32,
    pub info_count: u32,
}

/// One type's entry, as read.
#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    hash: u32,
    preset: usize,
    info: usize,
}

/// One change: the type, its original preset, ours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Change {
    pub index: usize,
    pub original: usize,
    pub ours: usize,
}

/// Why nothing was written.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    Counts(u32, u32, u32),
    Unreadable(usize),
    NullPreset(usize),
    BaseHash(&'static str),
    Source(u32),
}

fn entries(mem: &impl Mem, print: &Print) -> Result<Vec<Entry>, Refusal> {
    let mut bytes = vec![0u8; print.count as usize * ENTRY];
    if print.table == 0 || !mem.read(print.table, &mut bytes) {
        return Err(Refusal::Unreadable(print.table));
    }
    let out = bytes
        .chunks_exact(ENTRY)
        .map(|e| Entry {
            hash: u32::from_le_bytes(e[..4].try_into().unwrap_or_default()),
            preset: u64::from_le_bytes(e[PRESET..PRESET + 8].try_into().unwrap_or_default())
                as usize,
            info: u64::from_le_bytes(e[INFO..INFO + 8].try_into().unwrap_or_default()) as usize,
        })
        .collect::<Vec<_>>();
    if let Some(i) = out.iter().position(|e| e.preset == 0) {
        return Err(Refusal::NullPreset(i));
    }
    Ok(out)
}

/// The base type of a name, if its hash and its preset's are the name's.
fn base_of(mem: &impl Mem, types: &[Entry], name: &'static str) -> Result<usize, Refusal> {
    let hash = joaat(name);
    let i = types[..BASE_TYPES]
        .iter()
        .position(|e| e.hash == hash)
        .ok_or(Refusal::BaseHash(name))?;
    match read_u32(mem, types[i].preset) {
        Some(h) if h == hash => Ok(i),
        Some(_) => Err(Refusal::BaseHash(name)),
        None => Err(Refusal::Unreadable(types[i].preset)),
    }
}

/// The changes `mode` asks of the table, or why none.
pub(super) fn plan(mem: &impl Mem, print: &Print, mode: Mode) -> Result<Vec<Change>, Refusal> {
    if (print.count, print.preset_count, print.info_count) != (TYPES, PRESETS, INFOS) {
        return Err(Refusal::Counts(
            print.count,
            print.preset_count,
            print.info_count,
        ));
    }
    let types = entries(mem, print)?;
    for name in SENTINELS {
        base_of(mem, &types, name)?;
    }
    let mut sources = Vec::new();
    for (info_name, base_name) in RAIN {
        let source = match mode {
            Mode::Off => return Ok(Vec::new()),
            Mode::Base => types[base_of(mem, &types, base_name)?].preset,
            Mode::Type(n) => types.get(n as usize).ok_or(Refusal::Source(n))?.preset,
        };
        sources.push((joaat(info_name), source));
    }
    // Each type's name: its info's hash, or the type's own hash where it has no info (the base).
    let mut names = Vec::with_capacity(types.len());
    for e in &types {
        names.push(if e.info == 0 {
            e.hash
        } else {
            read_u32(mem, e.info).ok_or(Refusal::Unreadable(e.info))?
        });
    }
    let rainy = |h: u32| RAIN.iter().any(|(n, _)| joaat(n) == h);
    // The skies some type without rain draws. A rain type on one of them is the defect; a rain
    // type with a sky of its own (the mission's 36, say) already draws rain and is left alone.
    let plain: Vec<usize> = types
        .iter()
        .zip(&names)
        .filter(|&(_, &h)| !rainy(h))
        .map(|(e, _)| e.preset)
        .collect();
    let mut changes = Vec::new();
    for (index, e) in types.iter().enumerate().skip(BASE_TYPES) {
        if e.info == 0 || !plain.contains(&e.preset) {
            continue;
        }
        if let Some(&(_, ours)) = sources.iter().find(|&&(h, _)| h == names[index])
            && ours != e.preset
        {
            changes.push(Change {
                index,
                original: e.preset,
                ours,
            });
        }
    }
    Ok(changes)
}

/// Writes the changes; returns the ones written.
pub(super) fn apply(mem: &mut impl Mem, print: &Print, changes: &[Change]) -> Vec<Change> {
    changes
        .iter()
        .copied()
        .filter(|c| mem.write_ptr(print.table + c.index * ENTRY + PRESET, c.ours))
        .collect()
}

/// The title's own memory: reads through `ReadProcessMemory`, which fails
/// instead of faulting on memory that went away.
struct Title;

impl Mem for Title {
    fn read(&self, at: usize, out: &mut [u8]) -> bool {
        #[cfg(windows)]
        {
            unsafe extern "system" {
                fn GetCurrentProcess() -> *mut core::ffi::c_void;
                fn ReadProcessMemory(
                    process: *mut core::ffi::c_void,
                    base: *const core::ffi::c_void,
                    buf: *mut core::ffi::c_void,
                    size: usize,
                    read: *mut usize,
                ) -> i32;
            }
            let mut got = 0usize;
            // SAFETY: `out` is writable for its length; the call checks the source.
            let ok = unsafe {
                ReadProcessMemory(
                    GetCurrentProcess(),
                    at as *const core::ffi::c_void,
                    out.as_mut_ptr().cast(),
                    out.len(),
                    &mut got,
                )
            };
            ok != 0 && got == out.len()
        }
        #[cfg(not(windows))]
        {
            let _ = (at, out);
            false
        }
    }

    fn write_ptr(&mut self, at: usize, value: usize) -> bool {
        if !writable(at) {
            tracing::warn!("weather rain sky: {at:#x} is not writable; left as it is");
            return false;
        }
        // SAFETY: an entry's preset pointer of a table `plan` read and checked, in committed
        // writable memory, 8 bytes, aligned (entries are 0x38 apart from an aligned table):
        // one store for its readers.
        unsafe { std::ptr::write_volatile(at as *mut usize, value) };
        true
    }
}

/// Whether 8 bytes at `at` are aligned and in committed read-write memory.
fn writable(at: usize) -> bool {
    if !at.is_multiple_of(8) {
        return false;
    }
    #[cfg(windows)]
    {
        const MEM_COMMIT: u32 = 0x1000;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;
        #[repr(C)]
        struct MemBasicInfo {
            base_address: *mut core::ffi::c_void,
            allocation_base: *mut core::ffi::c_void,
            allocation_protect: u32,
            partition_id: u16,
            _pad: u16,
            region_size: usize,
            state: u32,
            protect: u32,
            mem_type: u32,
        }
        #[cfg(target_pointer_width = "64")]
        const _: () = assert!(std::mem::size_of::<MemBasicInfo>() == 48);
        unsafe extern "system" {
            fn VirtualQuery(
                address: *const core::ffi::c_void,
                buffer: *mut MemBasicInfo,
                length: usize,
            ) -> usize;
        }
        // SAFETY: plain data, filled by the call.
        let mut info: MemBasicInfo = unsafe { std::mem::zeroed() };
        // SAFETY: a query; `info` is writable for its size.
        let got = unsafe {
            VirtualQuery(
                at as *const core::ffi::c_void,
                &mut info,
                std::mem::size_of_val(&info),
            )
        };
        got != 0
            && info.state == MEM_COMMIT
            && matches!(info.protect, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
            && at + 8 <= info.base_address as usize + info.region_size
    }
    #[cfg(not(windows))]
    false
}

struct State {
    /// The table's print when it was changed, and the changes.
    done: Option<(Print, Vec<Change>)>,
    /// The print of the last frame, and whether it held for two frames.
    last: Option<Print>,
    checked: Option<Instant>,
    /// A refusal was said for this print (said once).
    refused: Option<Print>,
    /// Since when a change waits for its type to leave the weather shown.
    held: Option<Instant>,
}

static STATE: Mutex<State> = Mutex::new(State {
    done: None,
    last: None,
    checked: None,
    refused: None,
    held: None,
});

/// # Safety
/// The checked image at `base`.
unsafe fn print(base: usize) -> Print {
    let m = &table().manager;
    // SAFETY: the caller's promise; image globals.
    unsafe {
        Print {
            table: super::read(base, m.types),
            count: super::read(base, m.type_count),
            presets: super::read(base, m.presets),
            preset_count: super::read(base, m.preset_count),
            info_count: super::read(base, m.info_count),
        }
    }
}

fn name_of(hash: u32) -> &'static str {
    RAIN.iter()
        .find(|(n, _)| joaat(n) == hash)
        .map_or("?", |(n, _)| n)
}

/// The step for this frame, before the weather update.
///
/// # Safety
/// The checked image at `base`, on the title's thread before the weather update; the script
/// lock's functions were checked.
pub(super) unsafe fn step(base: usize, mode: Mode) {
    if mode == Mode::Off {
        return;
    }
    let Ok(mut guard) = STATE.try_lock() else {
        return;
    };
    let state = &mut *guard;
    // SAFETY: the caller's promise.
    let now = unsafe { print(base) };
    if now.table == 0 || now.count == 0 {
        state.last = Some(now);
        return;
    }
    let mut mem = Title;
    if let Some((was, changes)) = &state.done {
        if *was != now {
            // Loaded anew elsewhere: the old table is not ours to write.
            tracing::info!("weather rain sky: the type table was loaded anew; changing it again");
            state.done = None;
        } else {
            let due = state.checked.is_none_or(|t| t.elapsed() >= CHECK_EVERY);
            if !due {
                return;
            }
            state.checked = Some(Instant::now());
            let first = changes[0];
            if read_usize(&mem, now.table + first.index * ENTRY + PRESET) == Some(first.ours) {
                return;
            }
            // Loaded anew in place: plan again.
            tracing::info!(
                "weather rain sky: the type table was written anew in place; changing it again"
            );
            state.done = None;
        }
    }
    // The same print two frames running: not a table being built.
    let steady = state.last == Some(now);
    state.last = Some(now);
    if !steady {
        return;
    }
    // A table refused (or with nothing to change) is tried again once a while, not each frame.
    if state.refused == Some(now) && state.checked.is_some_and(|t| t.elapsed() < CHECK_EVERY) {
        return;
    }
    state.checked = Some(Instant::now());
    match plan(&mem, &now, mode) {
        Ok(changes) if changes.is_empty() => {
            if state.refused != Some(now) {
                state.refused = Some(now);
                tracing::info!("weather rain sky: nothing to change ({mode:?})");
            }
        }
        Ok(changes) => {
            let m = &table().manager;
            // SAFETY: the caller's promise; image globals.
            let shown: [i64; 6] = unsafe {
                [
                    super::read::<u32>(base, m.prev).into(),
                    super::read::<u32>(base, m.next).into(),
                    super::read::<i32>(base, m.transition_target).into(),
                    super::read::<i32>(base, m.pinned).into(),
                    super::read::<i32>(base, m.script_from).into(),
                    super::read::<i32>(base, m.script_to).into(),
                ]
            };
            let in_use = changes.iter().any(|c| shown.contains(&(c.index as i64)));
            // A sky changed under the weather shown cuts at once, and its textures may wait
            // for the next transition: wait for it to go, up to HOLD_AT_MOST, then change.
            if in_use {
                let since = *state.held.get_or_insert_with(|| {
                    tracing::info!(
                        "weather rain sky: the weather shown is a rain type; waiting for it to go"
                    );
                    Instant::now()
                });
                if since.elapsed() < HOLD_AT_MOST {
                    state.refused = Some(now);
                    return;
                }
            }
            state.held = None;
            let mut written = Vec::new();
            // SAFETY: the caller's promise.
            unsafe { with_script_lock(base, || written = apply(&mut mem, &now, &changes)) };
            let changes = written;
            if changes.is_empty() {
                state.refused = Some(now);
                return;
            }
            for c in &changes {
                let entry = now.table + c.index * ENTRY;
                let info = read_usize(&mem, entry + INFO)
                    .and_then(|i| read_u32(&mem, i))
                    .unwrap_or(0);
                let from = read_u32(&mem, c.original).unwrap_or(0);
                let to = read_u32(&mem, c.ours).unwrap_or(0);
                tracing::debug!(
                    "weather rain sky: type {} {} preset {from:#010x} -> {to:#010x}",
                    c.index,
                    name_of(info)
                );
            }
            tracing::info!(
                "weather rain sky: {} rain types now draw a sky with rain ({mode:?}){}",
                changes.len(),
                if in_use {
                    "; the weather shown is one of them (waited the most)"
                } else {
                    ""
                }
            );
            state.done = Some((now, changes));
            state.checked = Some(Instant::now());
        }
        Err(why) => {
            if state.refused != Some(now) {
                state.refused = Some(now);
                tracing::warn!(
                    "weather rain sky: not the checked build's table, nothing changed: {why:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// A fake title: a type table, presets and infos at made-up addresses.
    struct Fake {
        bytes: BTreeMap<usize, u8>,
    }

    impl Fake {
        fn put(&mut self, at: usize, data: &[u8]) {
            for (i, b) in data.iter().enumerate() {
                self.bytes.insert(at + i, *b);
            }
        }
    }

    impl Mem for Fake {
        fn read(&self, at: usize, out: &mut [u8]) -> bool {
            for (i, o) in out.iter_mut().enumerate() {
                match self.bytes.get(&(at + i)) {
                    Some(b) => *o = *b,
                    None => return false,
                }
            }
            true
        }
        fn write_ptr(&mut self, at: usize, value: usize) -> bool {
            self.put(at, &(value as u64).to_le_bytes());
            true
        }
    }

    const TABLE: usize = 0x10_0000;
    const PRESET_AT: usize = 0x20_0000;
    const INFO_AT: usize = 0x30_0000;
    const BASE_NAMES: [&str; 16] = [
        "HIGHPRESSURE",
        "SUNNY",
        "B2",
        "B3",
        "CLOUDS",
        "OVERCAST",
        "B6",
        "DRIZZLE",
        "RAIN",
        "THUNDER",
        "THUNDERSTORM",
        "HURRICANE",
        "SHOWER",
        "B13",
        "B14",
        "B15",
    ];
    const SPARSE: u32 = 0x6c98_f28e;

    /// 168 types: the base with own presets; 59, 60 (DRIZZLE), 61 (SHOWER) on the sparse preset;
    /// 36 (RAIN) on a dense one; 45 (HURRICANE); the rest SUNNY by name on the sparse preset.
    fn fake() -> (Fake, Print) {
        let mut f = Fake {
            bytes: BTreeMap::new(),
        };
        let preset = |k: usize| PRESET_AT + k * 0x200;
        let info = |k: usize| INFO_AT + k * 0x40;
        // Presets 0-15: the base's; 16: sparse; 17: dense.
        for (k, n) in BASE_NAMES.iter().enumerate() {
            f.put(preset(k), &joaat(n).to_le_bytes());
        }
        f.put(preset(16), &SPARSE.to_le_bytes());
        f.put(preset(17), &0xd117_1f87u32.to_le_bytes());
        let names = ["SUNNY", "DRIZZLE", "SHOWER", "RAIN", "HURRICANE", "CLOUDS"];
        for (k, n) in names.iter().enumerate() {
            f.put(info(k), &joaat(n).to_le_bytes());
        }
        for i in 0..TYPES as usize {
            let mut e = [0u8; ENTRY];
            let (hash, p, inf) = if i < 16 {
                (joaat(BASE_NAMES[i]), preset(i), 0)
            } else {
                let (p, inf) = match i {
                    60 => (preset(16), info(1)),
                    61 => (preset(16), info(2)),
                    36 => (preset(17), info(3)),
                    45 => (preset(11), info(4)),
                    58 => (preset(5), info(5)),
                    _ => (preset(16), info(0)),
                };
                (0x1000_0000 + i as u32, p, inf)
            };
            e[..4].copy_from_slice(&hash.to_le_bytes());
            e[PRESET..PRESET + 8].copy_from_slice(&(p as u64).to_le_bytes());
            e[INFO..INFO + 8].copy_from_slice(&(inf as u64).to_le_bytes());
            f.put(TABLE + i * ENTRY, &e);
        }
        (
            f,
            Print {
                table: TABLE,
                count: TYPES,
                presets: 0x40_0000,
                preset_count: PRESETS,
                info_count: INFOS,
            },
        )
    }

    fn preset_of(f: &Fake, i: usize) -> usize {
        read_usize(f, TABLE + i * ENTRY + PRESET).unwrap()
    }

    #[test]
    fn names_hash_as_the_title_hashes_them() {
        assert_eq!(joaat("DRIZZLE"), 0x995c_7f44);
        assert_eq!(joaat("SHOWER"), 0xe726_79d5);
        assert_eq!(joaat("SUNNY"), 0x614a_1f91);
        assert_eq!(joaat("OVERCAST"), 0xbb89_8d2d);
    }

    #[test]
    fn the_switch_reads_one_a_type_or_nothing() {
        assert_eq!(mode(Some("1")), Mode::Base);
        assert_eq!(mode(Some(" 36 ")), Mode::Type(36));
        assert_eq!(mode(Some("0")), Mode::Off);
        assert_eq!(mode(Some("168")), Mode::Off);
        assert_eq!(mode(Some("x")), Mode::Off);
        assert_eq!(mode(None), Mode::Off);
    }

    #[test]
    fn only_the_seasons_rain_types_change() {
        let (mut f, p) = fake();
        let before: Vec<usize> = (0..TYPES as usize).map(|i| preset_of(&f, i)).collect();
        let changes = plan(&f, &p, Mode::Base).unwrap();
        apply(&mut f, &p, &changes);
        let changed: Vec<usize> = changes.iter().map(|c| c.index).collect();
        // 36 draws a sky of its own (rain): left alone.
        assert_eq!(changed, vec![60, 61]);
        assert_eq!(preset_of(&f, 60), before[7]);
        assert_eq!(preset_of(&f, 61), before[12]);
        for i in (0..TYPES as usize).filter(|i| !changed.contains(i)) {
            assert_eq!(preset_of(&f, i), before[i], "type {i}");
        }
    }

    #[test]
    fn a_type_number_gives_its_preset_to_every_rain_type() {
        let (mut f, p) = fake();
        let dense = preset_of(&f, 36);
        let changes = plan(&f, &p, Mode::Type(36)).unwrap();
        apply(&mut f, &p, &changes);
        assert_eq!(
            changes.iter().map(|c| c.index).collect::<Vec<_>>(),
            vec![60, 61]
        );
        assert_eq!(preset_of(&f, 60), dense);
        assert_eq!(preset_of(&f, 61), dense);
    }

    #[test]
    fn another_build_is_left_alone() {
        let (f, mut p) = fake();
        p.count = 167;
        assert!(matches!(plan(&f, &p, Mode::Base), Err(Refusal::Counts(..))));
        let (mut f, p) = fake();
        f.put(PRESET_AT + 7 * 0x200, &0u32.to_le_bytes());
        assert_eq!(plan(&f, &p, Mode::Base), Err(Refusal::BaseHash("DRIZZLE")));
        let (mut f, p) = fake();
        f.put(TABLE + 70 * ENTRY + PRESET, &0u64.to_le_bytes());
        assert_eq!(plan(&f, &p, Mode::Base), Err(Refusal::NullPreset(70)));
        let (mut f, p) = fake();
        f.bytes.remove(&(TABLE + 100 * ENTRY));
        assert_eq!(plan(&f, &p, Mode::Base), Err(Refusal::Unreadable(TABLE)));
    }

    #[test]
    fn a_second_plan_after_the_change_is_empty() {
        let (mut f, p) = fake();
        let changes = plan(&f, &p, Mode::Base).unwrap();
        apply(&mut f, &p, &changes);
        assert!(plan(&f, &p, Mode::Base).unwrap().is_empty());
    }
}
}

static BASE: AtomicUsize = AtomicUsize::new(0);

fn weather_fix_disabled() -> bool {
    std::env::var("LARP_WEATHER_FIX").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

/// `LARP_WEATHER_RAIN_SKY=1|N` ([`rain_sky`]); defaults to `Mode::Type(36)`
/// (dense rain clouds from mission rain) unless disabled via
/// `LARP_WEATHER_RAIN_SKY=0` or `LARP_WEATHER_FIX=0`.
static RAIN_SKY: LazyLock<rain_sky::Mode> = LazyLock::new(|| {
    if weather_fix_disabled() {
        return rain_sky::Mode::Off;
    }
    match std::env::var("LARP_WEATHER_RAIN_SKY") {
        Ok(v) if !v.trim().is_empty() => rain_sky::mode(Some(&v)),
        _ => rain_sky::Mode::Type(36),
    }
});
static RAIN_SKY_OK: AtomicBool = AtomicBool::new(false);
/// `LARP_WEATHER_RAIN_LINEAR=1|0` ([`rain_linear`]); defaults to on unless
/// disabled via `LARP_WEATHER_RAIN_LINEAR=0` or `LARP_WEATHER_FIX=0`.
static RAIN_LINEAR: LazyLock<bool> = LazyLock::new(|| {
    if weather_fix_disabled() {
        return false;
    }
    !std::env::var("LARP_WEATHER_RAIN_LINEAR").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
});

/// # Safety
/// The checked image at `base`, on the title's thread before the weather update.
unsafe fn with_script_lock(base: usize, f: impl FnOnce()) {
    let t = table();
    // SAFETY: the caller's promise; `install` compared the functions' first bytes.
    unsafe {
        let lock: unsafe extern "system" fn(usize) = std::mem::transmute(base + t.script_lock.rva);
        let unlock: unsafe extern "system" fn(usize) =
            std::mem::transmute(base + t.script_unlock.rva);
        lock(base + t.script_mutex);
        f();
        unlock(base + t.script_mutex);
    }
}

fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes_match(base: usize, rva: usize, expected: &[u8]) -> bool {
    if rva.saturating_add(expected.len()) > image_size(base) {
        return false;
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

/// The first of `codes` whose bytes the image at `base` does not have.
fn first_mismatch(base: usize, codes: &[Code]) -> Option<usize> {
    codes
        .iter()
        .find(|c| !bytes_match(base, c.rva, c.bytes))
        .map(|c| c.rva)
}

/// # Safety
/// `base` is the mapped, checked image (see [`install`]).
unsafe fn read<T: Copy>(base: usize, rva: usize) -> T {
    // SAFETY: an image global of the checked build.
    unsafe { std::ptr::read_volatile((base + rva) as *const T) }
}

/// Before the frame's `Weather_UpdatePerFrame`, on the title's thread.
unsafe extern "C" fn frame(_regs: *mut Regs) {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !RAIN_SKY_OK.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `install` checked the build and the script lock; the title's thread before
    // the weather update.
    unsafe { rain_sky::step(base, *RAIN_SKY) };
}

/// Whether either switch is set (the caller looks the table up only then).
pub fn wanted() -> bool {
    *RAIN_LINEAR || *RAIN_SKY != rain_sky::Mode::Off
}

/// Places what `LARP_WEATHER_RAIN_SKY` and `LARP_WEATHER_RAIN_LINEAR` ask
/// for in the image at `base`, if its code has the table's bytes at every
/// site. The hooks: `apps/larp` `hooks.rs` `weather_rain`.
///
/// # Safety
/// `table` is for this exact image (its hash), mapped at `base`; no title
/// thread runs yet.
pub unsafe fn install(table: &'static WeatherRain, base: usize) {
    if TABLE.set(table).is_err() {
        return;
    }
    if *RAIN_LINEAR {
        let exp = std::env::var("LARP_WEATHER_RAIN_LINEAR_EXP").ok();
        // SAFETY: the caller's promise; the module checks every site it touches.
        unsafe { rain_linear::install(base, exp.as_deref()) };
    }
    if *RAIN_SKY == rain_sky::Mode::Off {
        return;
    }
    let t = table;
    let call_ok = bytes_match(base, t.update_call.rva, &t.update_call.bytes);
    let mismatch = first_mismatch(base, &[t.script_lock, t.script_unlock, t.update])
        .or((!call_ok).then_some(t.update_call.rva));
    if let Some(rva) = mismatch {
        tracing::warn!("weather rain sky: title+{rva:#x} is not the code the table names: off");
        return;
    }
    RAIN_SKY_OK.store(true, Ordering::Release);
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `redirect_call` checks the call's target.
    match unsafe { callhook::redirect_call(base + t.update_call.rva, base + t.update.rva, frame) } {
        Ok(()) => tracing::info!(
            "weather rain sky: {:?}, once the type table is loaded",
            *RAIN_SKY
        ),
        Err(e) => {
            BASE.store(0, Ordering::Release);
            RAIN_SKY_OK.store(false, Ordering::Release);
            tracing::warn!(error = %e, "weather rain sky: frame hook not placed");
        }
    }
}

pub(super) fn install_for_build(blake3_hex: &str, base: usize) {
    if !wanted() {
        return;
    }
    let Some(w) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.weather_rain.as_ref()) else {
        tracing::warn!("hook: none for this build (weather rain): the rain switches are off");
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    unsafe { install(w, base) };
}
}
