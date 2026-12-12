//! Unified dynamic weather & calendar rain fixes (on by default; `LARP_WEATHER_FIX=0` disables):
//! 1. `sov87` 11-hook schedule, season sync, day-0 wraparound, Stage-2 overtime sync, and orphaned-lock watchdog.
//! 2. `#5618` `rain_sky`: remaps calendar rain types sharing a dry sky preset (`+0x28`) to dense rain clouds
//!    (default: type 36; `LARP_WEATHER_RAIN_SKY=1|N|0`). Runs inside `hook_update_dynamic` (no extra frame hook).
//! 3. `#5618` `rain_linear`: curves rain map coverage `K` (`+0x82C`) as `K^exp` (`exp = 0.5` default;
//!    `LARP_WEATHER_RAIN_LINEAR=0` disables, `LARP_WEATHER_RAIN_LINEAR_EXP` tunes).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_game::hooks::{Weather, WeatherManager, WeatherRain};
use larp_loader::callhook::{self, Regs};

use super::{
    DetourSpec, env_bool, first_mismatch, install_atomic, joaat, read, try_read, try_read_usize,
    try_write_ptr, write,
};

const MAX_WEATHER_TYPES: usize = 256;
const MAX_SUBSEASONS: usize = 8;
const POST_MISSION_GRACE_SEC: f32 = 15.0;
const POST_SAVE_GRACE_SEC: f32 = 30.0;
const FREEROAM_TIMEOUT_SEC: f32 = 120.0;
const RECENT_WINDOW: Duration = Duration::from_secs(600);
const CLOCK_RUNNING_WINDOW: Duration = Duration::from_secs(5);

struct At {
    w: Weather,
    rain: Option<WeatherRain>,
    base: usize,
}

static AT: OnceLock<At> = OnceLock::new();
fn at() -> &'static At {
    AT.get().expect("weather patch installed before title runs")
}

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

struct SeasonMap {
    b_to_a: [i16; MAX_WEATHER_TYPES],
    a_to_b: [[i16; MAX_SUBSEASONS]; MAX_WEATHER_TYPES],
}
static SEASON_MAP: OnceLock<SeasonMap> = OnceLock::new();
static DAY0_WRAPS_FIXED: AtomicU32 = AtomicU32::new(0);
static PENDING_SEASON_SYNC: AtomicBool = AtomicBool::new(true);

struct Watchdog {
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
static WATCHDOG: Mutex<Watchdog> = Mutex::new(Watchdog {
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
});

// ---------------------------------------------------------------------------
// Title binary layouts (1.0.2.1 / b99f876b)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DateTime {
    weekday: i32,
    day: i32,
    month: i32,
    year: i32,
    hour: i32,
    minute: i32,
    second: i32,
    ms: i32,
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

const _: () = assert!(
    size_of::<DateTime>() == 32
        && size_of::<CycleEntry>() == 40
        && size_of::<SetEntry>() == 24
        && size_of::<DayPattern>() == 80
);

impl At {
    #[inline]
    fn addr(&self, rva: usize) -> usize {
        self.base + rva
    }
    #[inline]
    unsafe fn get<T: Copy>(&self, rva: usize) -> T {
        unsafe { read(self.base + rva) }
    }
    #[inline]
    unsafe fn put<T>(&self, rva: usize, val: T) {
        unsafe { write(self.base + rva, val) }
    }
    unsafe fn with_mutex<R>(&self, f: impl FnOnce() -> R) -> R {
        let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.addr(self.w.calls.lock_mutex)) };
        let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.addr(self.w.calls.unlock_mutex)) };
        let m = self.addr(self.w.globals.script_mutex);
        lock(m);
        let r = f();
        unlock(m);
        r
    }
    unsafe fn call_cond(&self, hash: u32) -> bool {
        let f: extern "system" fn(u32) -> u8 = unsafe { std::mem::transmute(self.addr(self.w.calls.condition_is_active)) };
        f(hash) != 0
    }
    unsafe fn ms_per_game_min(&self) -> i32 {
        let f: extern "system" fn() -> i32 = unsafe { std::mem::transmute(self.addr(self.w.calls.get_ms_per_game_min)) };
        f()
    }
    unsafe fn eval_dynamic(&self, dt: *mut DateTime, sd: *mut SeasonDayState, out: *mut WeatherEvalOut) {
        let f: extern "system" fn(*mut DateTime, *mut SeasonDayState, *mut WeatherEvalOut) -> u64 =
            unsafe { std::mem::transmute(self.addr(self.w.calls.eval_dynamic_at_date)) };
        f(dt, sd, out);
    }
    unsafe fn set_cycle_season(&self, cycle_hash: u32, season_hash: u32) {
        let f: extern "system" fn(u32, u32) = unsafe { std::mem::transmute(self.addr(self.w.calls.set_weather_cycle_season)) };
        f(cycle_hash, season_hash);
    }
    unsafe fn clear_forced(&self) {
        let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(self.addr(self.w.calls.clear_forced_weather)) };
        f();
    }
    unsafe fn start_overtime(&self, type_idx: u32, dur_sec: f32, persist: u8) {
        let f: extern "system" fn(u32, f32, u8) = unsafe { std::mem::transmute(self.addr(self.w.calls.start_overtime_weather)) };
        f(type_idx, dur_sec, persist);
    }
    unsafe fn seg_end(&self, s: *const SeasonDayState, frac: f32) -> f32 {
        let f: extern "system" fn(*const SeasonDayState, f32) -> f32 =
            unsafe { std::mem::transmute(self.addr(self.w.calls.find_segment_end_time)) };
        f(s, frac)
    }
    unsafe fn seg_start(&self, s: *const SeasonDayState, frac: f32) -> f32 {
        let f: extern "system" fn(*const SeasonDayState, f32) -> f32 =
            unsafe { std::mem::transmute(self.addr(self.w.calls.find_segment_start_time)) };
        f(s, frac)
    }
    unsafe fn tod_scale(&self, frac: f32) -> f32 {
        let f: extern "system" fn(f32) -> f32 = unsafe { std::mem::transmute(self.addr(self.w.calls.get_time_scale_for_tod)) };
        f(frac)
    }
    unsafe fn frac_to_hms(&self, frac: f32, h: *mut u32, m: *mut u32, s: *mut u32) {
        let f: extern "system" fn(f32, *mut u32, *mut u32, *mut u32) =
            unsafe { std::mem::transmute(self.addr(self.w.calls.frac_day_to_hms)) };
        f(frac, h, m, s);
    }
    unsafe fn diff_sec(&self, a: *const DateTime, b: *const DateTime) -> i32 {
        let f: extern "system" fn(*const DateTime, *const DateTime) -> i32 =
            unsafe { std::mem::transmute(self.addr(self.w.calls.diff_seconds)) };
        f(a, b)
    }
    unsafe fn add_sec(&self, dt: *mut DateTime, sec: i32) {
        let f: extern "system" fn(*mut DateTime, i32) -> u64 = unsafe { std::mem::transmute(self.addr(self.w.calls.add_seconds)) };
        f(dt, sec);
    }
    unsafe fn add_days(&self, dt: *mut DateTime, days: i32) {
        let f: extern "system" fn(*mut DateTime, i32) -> u64 = unsafe { std::mem::transmute(self.addr(self.w.calls.add_days)) };
        f(dt, days);
    }
    unsafe fn epoch_sec(&self, dt: *const DateTime, y: u32) -> i32 {
        let f: extern "system" fn(*const DateTime, u32) -> i32 = unsafe { std::mem::transmute(self.addr(self.w.calls.epoch_seconds)) };
        f(dt, y)
    }
    unsafe fn days_since(&self, dt: *const DateTime, y: u32) -> i32 {
        let f: extern "system" fn(*const DateTime, u32) -> i32 =
            unsafe { std::mem::transmute(self.addr(self.w.calls.days_since_year)) };
        f(dt, y)
    }
}

fn tod_frac(dt: &DateTime) -> f32 {
    (dt.hour as f32 + dt.minute as f32 / 60.0 + dt.second as f32 / 3600.0 + dt.ms as f32 / 3_600_000.0) / 24.0
}

fn clock_ok(c: &DateTime) -> bool {
    (1970..2600).contains(&c.year)
        && (0..12).contains(&c.month)
        && (1..=31).contains(&c.day)
        && (0..24).contains(&c.hour)
        && (0..60).contains(&c.minute)
        && (0..60).contains(&c.second)
}

unsafe fn tables_ready(t: &At) -> bool {
    let g = &t.w.globals;
    let (sc, pc) = unsafe { (t.get::<u16>(g.weather_set_count), t.get::<u16>(g.day_patterns_count)) };
    let (sets, pats) = unsafe { (t.get::<*const SetEntry>(g.weather_sets_ptr), t.get::<*const DayPattern>(g.day_patterns_ptr)) };
    if sc < 4 || pc == 0 || sets.is_null() || pats.is_null() {
        return false;
    }
    let (ci, si) = unsafe { (t.get::<u32>(g.active_cycle_idx), t.get::<u32>(g.active_season_idx)) };
    if ci >= u32::from(sc) {
        return false;
    }
    let set = unsafe { *sets.add(ci as usize) };
    if set.cycles.is_null() || si >= u32::from(set.count) {
        return false;
    }
    let cyc = unsafe { *set.cycles.add(si as usize) };
    !cyc.days.is_null() && cyc.count > 0
}

unsafe fn ensure_season_map(t: &At) -> &'static SeasonMap {
    SEASON_MAP.get_or_init(|| {
        let mut map = SeasonMap { b_to_a: [-1; MAX_WEATHER_TYPES], a_to_b: [[-1; MAX_SUBSEASONS]; MAX_WEATHER_TYPES] };
        let g = &t.w.globals;
        let sc = unsafe { t.get::<u16>(g.weather_set_count) }.min(4) as usize;
        let pc = unsafe { t.get::<u16>(g.day_patterns_count) } as usize;
        let sets = unsafe { t.get::<*const SetEntry>(g.weather_sets_ptr) };
        let pats = unsafe { t.get::<*const DayPattern>(g.day_patterns_ptr) };
        if sets.is_null() || pats.is_null() || pc == 0 {
            return map;
        }
        for ci in 0..sc {
            let set = unsafe { *sets.add(ci) };
            if set.cycles.is_null() { continue; }
            for si in 0..usize::from(set.count).min(2) {
                let rank = ci * 2 + si;
                if rank >= MAX_SUBSEASONS { continue; }
                let cyc = unsafe { *set.cycles.add(si) };
                if cyc.days.is_null() { continue; }
                for d in 0..usize::from(cyc.count) {
                    let pat_idx = unsafe { *cyc.days.add(d) } as usize;
                    if pat_idx >= pc { continue; }
                    let pat = unsafe { *pats.add(pat_idx) };
                    if pat.arr_a.is_null() || pat.arr_b.is_null() { continue; }
                    for j in 0..usize::from(pat.count_a.min(pat.count_b)) {
                        let (a, b) = unsafe { (*pat.arr_a.add(j) as usize, *pat.arr_b.add(j) as usize) };
                        if a < MAX_WEATHER_TYPES && b < MAX_WEATHER_TYPES {
                            if map.b_to_a[b] < 0 { map.b_to_a[b] = a as i16; }
                            if map.a_to_b[a][rank] < 0 { map.a_to_b[a][rank] = b as i16; }
                        }
                    }
                }
            }
        }
        map
    })
}

unsafe fn find_in_arr_a(t: &At, type_idx: i32, out_day: *mut i32, out_time: *mut f32) -> bool {
    if type_idx < 0 || out_day.is_null() || out_time.is_null() || !unsafe { tables_ready(t) } {
        return false;
    }
    let g = &t.w.globals;
    let (ci, si) = unsafe { (t.get::<u32>(g.active_cycle_idx) as usize, t.get::<u32>(g.active_season_idx) as usize) };
    let sets = unsafe { t.get::<*const SetEntry>(g.weather_sets_ptr) };
    let pats = unsafe { t.get::<*const DayPattern>(g.day_patterns_ptr) };
    let pc = unsafe { t.get::<u16>(g.day_patterns_count) } as usize;
    let cyc = unsafe { *(*sets.add(ci)).cycles.add(si) };
    let num_days = u32::from(cyc.count);
    let clk = unsafe { t.get::<DateTime>(g.clock) };
    if num_days == 0 || !clock_ok(&clk) {
        return false;
    }
    let base_idx = (unsafe { t.days_since(&clk, 1970) }.max(0) as u32) % num_days;
    let cur = tod_frac(&clk);
    for d in 0..num_days {
        let pat_idx = unsafe { *cyc.days.add(((base_idx + d) % num_days) as usize) } as usize;
        if pat_idx >= pc { continue; }
        let pat = unsafe { *pats.add(pat_idx) };
        if pat.arr_a.is_null() || pat.cum_times.is_null() || pat.count_t < pat.count_a { continue; }
        let mut best: Option<(f32, f32)> = None;
        for j in 0..usize::from(pat.count_a) {
            if unsafe { *pat.arr_a.add(j) } as i32 == type_idx {
                let frac = unsafe { *pat.cum_times.add(j) };
                let dist = (frac - cur).abs();
                if best.is_none_or(|(bd, _)| dist < bd) { best = Some((dist, frac)); }
            }
        }
        if let Some((_, best_time)) = best {
            let mut diff = best_time - cur;
            if diff.abs() < 0.01 { diff = 0.0; }
            unsafe { *out_day = d as i32; *out_time = diff; }
            return true;
        }
    }
    false
}

unsafe fn story_min_rank(t: &At) -> i32 {
    let g = &t.w.globals;
    if unsafe { t.get::<u32>(g.story_cond_slots) == 0 || t.get::<usize>(g.story_cond_table_ptr) == 0 } {
        return 0;
    }
    for &(hash, ci, si) in &t.w.story_stages {
        if unsafe { t.call_cond(hash) } {
            return (ci * 2 + si) as i32;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// sov87 detours
// ---------------------------------------------------------------------------

extern "system" fn hook_find_weather_in_season(type_idx: i32, out_day: *mut i32, out_time: *mut f32) -> u8 {
    let t = at();
    let orig: extern "system" fn(i32, *mut i32, *mut f32) -> u8 =
        unsafe { std::mem::transmute(ORIG_FIND_WEATHER_IN_SEASON.load(Ordering::Acquire)) };
    let mut ok = orig(type_idx, out_day, out_time);
    unsafe {
        let g = &t.w.globals;
        if ok == 0 && tables_ready(t) {
            let (ci, si) = (t.get::<u32>(g.active_cycle_idx) as usize, t.get::<u32>(g.active_season_idx) as usize);
            let rank = ci * 2 + si;
            if find_in_arr_a(t, type_idx, out_day, out_time) {
                ok = 1;
            } else if type_idx >= 0 && (type_idx as usize) < MAX_WEATHER_TYPES && rank < MAX_SUBSEASONS {
                let map = ensure_season_map(t);
                let mut cand = i32::from(map.a_to_b[type_idx as usize][rank]);
                if cand < 0 {
                    let canon = map.b_to_a[type_idx as usize];
                    if canon >= 0 && (canon as usize) < MAX_WEATHER_TYPES {
                        cand = i32::from(map.a_to_b[canon as usize][rank]);
                        if cand < 0 && find_in_arr_a(t, i32::from(canon), out_day, out_time) {
                            ok = 1;
                        }
                    }
                }
                if ok == 0 && cand >= 0 && cand != type_idx {
                    ok = orig(cand, out_day, out_time);
                }
            }
        }
        if ok != 0 && !out_day.is_null() && !out_time.is_null() && tables_ready(t) {
            let (ci, si) = (t.get::<u32>(g.active_cycle_idx) as usize, t.get::<u32>(g.active_season_idx) as usize);
            let sets = t.get::<*const SetEntry>(g.weather_sets_ptr);
            let num_days = i32::from((*(*sets.add(ci)).cycles.add(si)).count);
            if num_days > 0 {
                let mut day_off = *out_day;
                while day_off < 0 { day_off += num_days; }
                let clk = t.get::<DateTime>(g.clock);
                if t.days_since(&clk, 1970) + day_off <= 0 && *out_time < 0.0 {
                    day_off += num_days;
                }
                *out_day = day_off;
            }
        }
    }
    ok
}

extern "system" fn hook_handoff_to_dynamic(type_idx: i32, allow_fallback: u8) {
    let t = at();
    let orig: extern "system" fn(i32, u8) = unsafe { std::mem::transmute(ORIG_HANDOFF_TO_DYNAMIC.load(Ordering::Acquire)) };
    orig(type_idx, allow_fallback);
    unsafe {
        let g = &t.w.globals;
        if allow_fallback == 0 && t.get::<i32>(g.force_type_idx) >= 0 && t.get::<i32>(g.over_type_idx) == -1 {
            orig(type_idx, 1);
            if t.get::<i32>(g.force_type_idx) >= 0 && t.get::<i32>(g.over_type_idx) == -1 {
                t.clear_forced();
            }
        }
    }
}

extern "system" fn hook_clear_weather_persist() {
    let t = at();
    unsafe {
        let g = &t.w.globals;
        if t.get::<i32>(g.force_type_idx) < 0 && t.get::<i32>(g.over_type_idx) != -1 && t.get::<u8>(g.persist_after_over) == 1 {
            t.put::<u8>(g.persist_after_over, 0);
        }
    }
    let orig: extern "system" fn() = unsafe { std::mem::transmute(ORIG_CLEAR_WEATHER_PERSIST.load(Ordering::Acquire)) };
    orig();
}

extern "system" fn hook_reset_weather_overrides(ctx: usize) -> i64 {
    let t = at();
    let orig: extern "system" fn(usize) -> i64 =
        unsafe { std::mem::transmute(ORIG_RESET_WEATHER_OVERRIDES.load(Ordering::Acquire)) };
    let ret = orig(ctx);
    if ctx == 0 || unsafe { read::<i32>(ctx + 16) } < 0 {
        return ret;
    }
    unsafe {
        t.with_mutex(|| {
            let g = &t.w.globals;
            let (force, over, freeze, pers) = (
                t.get::<i32>(g.force_type_idx),
                t.get::<i32>(g.over_type_idx),
                t.get::<u8>(g.freeze_weather),
                t.get::<u8>(g.persist_after_over),
            );
            if force >= 0 || freeze != 0 || (over != -1 && pers == 1) {
                t.put::<u8>(g.freeze_weather, 0);
                if over != -1 && pers == 1 { t.put::<u8>(g.persist_after_over, 0); }
                hook_clear_weather_persist();
                if t.get::<i32>(g.force_type_idx) >= 0 && t.get::<i32>(g.over_type_idx) == -1 {
                    t.clear_forced();
                }
            }
        });
    }
    ret
}

extern "system" fn hook_get_prev_day_pattern(state: *const SeasonDayState) -> usize {
    let t = at();
    let orig: extern "system" fn(*const SeasonDayState) -> usize =
        unsafe { std::mem::transmute(ORIG_GET_PREV_DAY_PATTERN.load(Ordering::Acquire)) };
    if state.is_null() || !unsafe { tables_ready(t) } {
        return orig(state);
    }
    unsafe {
        let g = &t.w.globals;
        let s = *state;
        if s.cycle_idx >= u32::from(t.get::<u16>(g.weather_set_count)) { return orig(state); }
        let set = *t.get::<*const SetEntry>(g.weather_sets_ptr).add(s.cycle_idx as usize);
        if set.cycles.is_null() || s.season_idx >= u32::from(set.count) { return orig(state); }
        let cyc = *set.cycles.add(s.season_idx as usize);
        let num_days = u32::from(cyc.count);
        if cyc.days.is_null() || num_days == 0 { return orig(state); }
        if s.day_idx == 0 {
            let n = DAY0_WRAPS_FIXED.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() { tracing::debug!("weather: day-0 wraparound prevented ({n}x)"); }
        }
        let pat_idx = *cyc.days.add(((s.day_idx + num_days - 1) % num_days) as usize) as usize;
        if pat_idx >= usize::from(t.get::<u16>(g.day_patterns_count)) { return orig(state); }
        t.get::<usize>(g.day_patterns_ptr) + pat_idx * size_of::<DayPattern>()
    }
}

extern "system" fn hook_eval_offset_hours(hours_ahead: f32, out: *mut WeatherEvalOut) {
    let t = at();
    let off = unsafe { t.get::<f32>(t.w.globals.time_offset) } * 24.0;
    let orig: extern "system" fn(f32, *mut WeatherEvalOut) =
        unsafe { std::mem::transmute(ORIG_EVAL_OFFSET_HOURS.load(Ordering::Acquire)) };
    orig(hours_ahead + off, out);
}

extern "system" fn hook_update_overtime(allow_complete: u8) -> u8 {
    let t = at();
    let orig: extern "system" fn(u8) -> u8 = unsafe { std::mem::transmute(ORIG_UPDATE_OVERTIME.load(Ordering::Acquire)) };
    unsafe {
        let g = &t.w.globals;
        let over_before = t.get::<i32>(g.over_type_idx);
        if over_before == -1 { return 0; }

        let mut dur_ms = t.get::<f32>(g.over_dur_ms);
        if !(dur_ms > 0.0) {
            dur_ms = 1.0;
            t.put(g.over_dur_ms, dur_ms);
            t.put(g.over_rem_ms, 0.0f32);
        }
        let (pers_before, rel_pending) = (t.get::<u8>(g.persist_after_over), t.get::<u8>(g.release_pending));
        if allow_complete == 0 || rel_pending != 1 {
            let done = orig(allow_complete);
            if done != 0 && allow_complete != 0 && rel_pending == 0 && pers_before == 0
                && t.get::<i32>(g.force_type_idx) >= 0 && t.get::<i32>(g.over_type_idx) == -1
            {
                let handoff: extern "system" fn(i32, u8) = std::mem::transmute(ORIG_HANDOFF_TO_DYNAMIC.load(Ordering::Acquire));
                handoff(over_before, 1);
                if t.get::<i32>(g.force_type_idx) >= 0 && t.get::<i32>(g.over_type_idx) == -1 {
                    t.clear_forced();
                }
            }
            return done;
        }

        let next_rem = t.get::<f32>(g.over_rem_ms) - 1000.0 * t.get::<f32>(g.frame_dt);
        if 1.0f32 - (next_rem / dur_ms).min(1.0f32) < 1.0f32 {
            return orig(allow_complete);
        }

        let rel_dur = t.get::<f32>(g.release_dur);
        t.put::<u8>(g.release_pending, 0);
        if orig(allow_complete) == 0 {
            t.put::<u8>(g.release_pending, 1);
            return 0;
        }
        let clk = t.get::<DateTime>(g.clock);
        if !clock_ok(&clk) { return 1; }

        let ms_min = t.ms_per_game_min().max(1);
        let base_sec = (rel_dur * 60_000.0) / (ms_min as f32);
        let cur_scale = { let s = t.get::<f32>(g.clock_time_scale); if s > 0.0 { s } else { 1.0 } };
        let (day_off, time_off_sec) = (t.get::<i32>(g.day_offset), (t.get::<f32>(g.time_offset) * 86_400.0) as i32);

        let mut probe = clk;
        t.add_sec(&mut probe, (cur_scale * base_sec) as i32);
        let fut_scale = t.tod_scale(tod_frac(&probe));
        if fut_scale > cur_scale {
            probe = clk;
            t.add_sec(&mut probe, (fut_scale * base_sec) as i32);
        }
        t.add_sec(&mut probe, time_off_sec);
        let (mut probe_copy, mut sd, mut out) = (probe, SeasonDayState::default(), WeatherEvalOut::default());
        t.eval_dynamic(&mut probe_copy, &mut sd, &mut out);
        t.start_overtime(out.next_type, rel_dur, 0);
        t.put::<u8>(g.release_pending, 0);
        t.put::<i32>(g.hold_until_epoch_sec, 0);

        if out.interp < 1.0 {
            let sf = tod_frac(&probe_copy);
            let (s0, s1) = (t.seg_start(&sd, sf), t.seg_end(&sd, sf));
            let hold_frac = (s0 + t.get::<f32>(g.transition_frac) * (s1 - s0)).clamp(0.0, 0.9999);
            let (mut h, mut m, mut s) = (0, 0, 0);
            t.frac_to_hms(hold_frac, &mut h, &mut m, &mut s);
            let mut shifted = clk;
            t.add_days(&mut shifted, day_off);
            t.add_sec(&mut shifted, time_off_sec);
            let mut hold_dt = DateTime { hour: h.min(23) as i32, minute: m.min(59) as i32, second: s.min(59) as i32, ms: 0, ..shifted };
            if t.diff_sec(&shifted, &hold_dt) < 0 { t.add_days(&mut hold_dt, 1); }
            t.put::<i32>(g.hold_until_epoch_sec, t.epoch_sec(&hold_dt, 1970));
        }
    }
    1
}

extern "system" fn hook_weather_clock_save(buf: usize) -> i64 {
    let orig: extern "system" fn(usize) -> i64 = unsafe { std::mem::transmute(ORIG_WEATHER_CLOCK_SAVE.load(Ordering::Acquire)) };
    let r = orig(buf);
    if let Ok(mut wd) = WATCHDOG.lock() { wd.last_save_at = Some(Instant::now()); }
    r
}

extern "system" fn hook_weather_clock_load(buf: usize) -> u64 {
    let orig: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(ORIG_WEATHER_CLOCK_LOAD.load(Ordering::Acquire)) };
    let r = orig(buf);
    PENDING_SEASON_SYNC.store(true, Ordering::Release);
    if let Ok(mut wd) = WATCHDOG.lock() {
        wd.lock_accum_sec = 0.0;
        wd.mission_ended_at = None;
    }
    r
}

extern "system" fn hook_update_dynamic() {
    let t = at();

    // #5618 rain_sky: remap dry sky presets on calendar rain types before the frame evaluates weather.
    if let Some(rain) = &t.rain {
        unsafe { rain_sky::step(t, &rain.manager) };
    }

    // Clear expired or mismatched hold timer before dynamic evaluation.
    unsafe {
        let g = &t.w.globals;
        let hold = t.get::<i32>(g.hold_until_epoch_sec);
        if hold > 0 {
            let clk = t.get::<DateTime>(g.clock);
            if clock_ok(&clk) {
                let mut shifted = clk;
                t.add_days(&mut shifted, t.get::<i32>(g.day_offset));
                t.add_sec(&mut shifted, (t.get::<f32>(g.time_offset) * 86_400.0) as i32);
                let now_sec = i64::from(t.epoch_sec(&shifted, 1970));
                if i64::from(hold) < now_sec || i64::from(hold) > now_sec + 86_400 {
                    t.put::<i32>(g.hold_until_epoch_sec, 0);
                }
            }
        }
    }

    let orig: extern "system" fn() = unsafe { std::mem::transmute(ORIG_UPDATE_DYNAMIC.load(Ordering::Acquire)) };
    orig();

    unsafe {
        if !tables_ready(t) { return; }
        let g = &t.w.globals;
        let clk = t.get::<DateTime>(g.clock);
        if !clock_ok(&clk) { return; }
        let _ = ensure_season_map(t);

        let now = Instant::now();
        let on_mission = t.get::<u8>(g.on_mission_flag);
        let mgr = t.get::<usize>(g.atmos_preset_mgr_ptr);
        let active_presets = if mgr == 0 { 0 } else { read::<u32>(mgr + 4) };
        let (clock_paused, force, over, pers, rel, frozen) = (
            t.get::<u8>(g.clock_paused_flag),
            t.get::<i32>(g.force_type_idx),
            t.get::<i32>(g.over_type_idx),
            t.get::<u8>(g.persist_after_over),
            t.get::<u8>(g.release_pending),
            t.get::<u8>(g.freeze_weather),
        );
        let script_trans = t.get::<i32>(g.script_trans_prev) != -1 && t.get::<i32>(g.script_trans_next) != -1;
        let cur_rank = (t.get::<u32>(g.active_cycle_idx) * 2 + t.get::<u32>(g.active_season_idx)) as i32;
        let story_rank = story_min_rank(t);

        let (mut release_why, mut sync_target) = (None, None);
        if let Ok(mut wd) = WATCHDOG.lock() {
            let dt = wd.last_tick_at.map_or(0.0, |p| now.saturating_duration_since(p).as_secs_f32().min(0.25));
            wd.last_tick_at = Some(now);
            let sec_key = clk.hour * 3600 + clk.minute * 60 + clk.second;
            if sec_key != wd.last_clock_sec_key {
                wd.last_clock_sec_key = sec_key;
                wd.last_clock_adv_at = Some(now);
            }
            let running = clock_paused == 0 && wd.last_clock_adv_at.is_some_and(|t0| now.saturating_duration_since(t0) < CLOCK_RUNNING_WINDOW);
            if (wd.prev_on_mission != 0 && on_mission == 0) || (wd.prev_active_presets > 0 && active_presets == 0) {
                wd.mission_ended_at = Some(now);
                wd.lock_accum_sec = 0.0;
            }
            (wd.prev_on_mission, wd.prev_active_presets) = (on_mission, active_presets);

            if story_rank != wd.last_story_rank {
                if wd.last_story_rank >= 0 && story_rank > wd.last_story_rank {
                    PENDING_SEASON_SYNC.store(true, Ordering::Release);
                }
                wd.last_story_rank = story_rank;
            }
            if PENDING_SEASON_SYNC.load(Ordering::Acquire) {
                if story_rank <= cur_rank {
                    PENDING_SEASON_SYNC.store(false, Ordering::Release);
                } else if on_mission == 0 && active_presets == 0 && force < 0 && frozen == 0 && over == -1 && !script_trans {
                    PENDING_SEASON_SYNC.store(false, Ordering::Release);
                    sync_target = Some(story_rank);
                }
            }

            let release_in_flight = rel != 0 || (over != -1 && pers == 0);
            if (force >= 0 || frozen != 0) && on_mission == 0 && active_presets == 0 && !release_in_flight && !script_trans {
                if force != wd.tracked_lock_type || frozen != wd.tracked_frozen {
                    (wd.tracked_lock_type, wd.tracked_frozen, wd.lock_accum_sec) = (force, frozen, 0.0);
                }
                let (limit, why) = if wd.mission_ended_at.is_some_and(|t0| now.saturating_duration_since(t0) < RECENT_WINDOW) {
                    (POST_MISSION_GRACE_SEC, "post-mission grace elapsed")
                } else if wd.last_save_at.is_some_and(|t0| now.saturating_duration_since(t0) < RECENT_WINDOW) {
                    (POST_SAVE_GRACE_SEC, "post-save grace elapsed")
                } else {
                    (FREEROAM_TIMEOUT_SEC, "free-roam timeout elapsed")
                };
                if running {
                    wd.lock_accum_sec += dt;
                    if wd.lock_accum_sec >= limit {
                        (wd.lock_accum_sec, wd.tracked_lock_type, wd.tracked_frozen, wd.mission_ended_at) = (0.0, -2, 0, None);
                        release_why = Some(why);
                    }
                }
            } else {
                (wd.lock_accum_sec, wd.tracked_lock_type, wd.tracked_frozen) = (0.0, -2, 0);
            }
        }

        if let Some(rank) = sync_target
            && (0..MAX_SUBSEASONS as i32).contains(&rank)
        {
            let (dst_ci, dst_si) = ((rank as usize) / 2, (rank as usize) % 2);
            let sets = t.get::<*const SetEntry>(g.weather_sets_ptr);
            if !sets.is_null() && dst_ci < usize::from(t.get::<u16>(g.weather_set_count)) {
                let set = *sets.add(dst_ci);
                if !set.cycles.is_null() && dst_si < usize::from(set.count) {
                    let cyc = *set.cycles.add(dst_si);
                    t.with_mutex(|| t.set_cycle_season(set.hash, cyc.hash));
                    tracing::info!("weather: synced season -> ({dst_ci}, {dst_si}) (DOY {})", cyc.day_of_year);
                }
            }
        }
        if let Some(why) = release_why {
            t.with_mutex(|| {
                t.put::<u8>(g.freeze_weather, 0);
                t.put::<i32>(g.override_type_idx, -1);
                t.put::<u8>(g.release_pending, 0);
                if t.get::<i32>(g.over_type_idx) != -1 && t.get::<u8>(g.persist_after_over) == 1 {
                    t.put::<u8>(g.persist_after_over, 0);
                }
                if t.get::<i32>(g.force_type_idx) >= 0 {
                    hook_clear_weather_persist();
                    if t.get::<i32>(g.force_type_idx) >= 0 && t.get::<i32>(g.over_type_idx) == -1 {
                        t.clear_forced();
                    }
                }
            });
            tracing::info!("weather: released orphaned lock (force=#{force}, frozen={frozen}) — {why}");
        }
    }
}

// ---------------------------------------------------------------------------
// #5618 rain_sky: remap dry sky preset (+0x28) on calendar rain types
// ---------------------------------------------------------------------------

mod rain_sky {
    use super::*;

    const ENTRY: usize = 0x38;
    const PRESET: usize = 0x28;
    const INFO: usize = 0x30;
    const TYPES: u32 = 168;
    const PRESETS: u32 = 25;
    const INFOS: u32 = 26;
    const BASE_TYPES: usize = 16;
    const CHECK_EVERY: Duration = Duration::from_secs(1);
    const HOLD_AT_MOST: Duration = Duration::from_secs(120);

    const RAIN: [(&str, &str); 7] = [
        ("DRIZZLE", "DRIZZLE"),
        ("SHOWER", "SHOWER"),
        ("RAIN", "RAIN"),
        ("THUNDER", "THUNDER"),
        ("THUNDERSTORM", "THUNDERSTORM"),
        ("HEAVYRAIN", "RAIN"),
        ("TROPICALSTORM", "THUNDERSTORM"),
    ];
    const SENTINELS: [&str; 3] = ["SUNNY", "CLOUDS", "OVERCAST"];

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Mode {
        Off,
        Base,
        Type(u32),
    }

    pub(super) fn parse_mode(value: Option<&str>) -> Mode {
        match value.map(str::trim) {
            Some("1") => Mode::Base,
            Some(v) => v.parse::<u32>().ok().filter(|n| (2..TYPES).contains(n)).map_or(Mode::Off, Mode::Type),
            None => Mode::Off,
        }
    }

    static MODE: LazyLock<Mode> = LazyLock::new(|| match std::env::var("LARP_WEATHER_RAIN_SKY") {
        Ok(v) if !v.trim().is_empty() => parse_mode(Some(&v)),
        _ => Mode::Type(36),
    });

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct Print {
        pub table: usize,
        pub count: u32,
        pub presets: usize,
        pub preset_count: u32,
        pub info_count: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Change {
        pub index: usize,
        pub original: usize,
        pub ours: usize,
    }

    pub(super) trait Mem {
        fn read_bytes(&self, at: usize, out: &mut [u8]) -> bool;
        fn write_ptr(&mut self, at: usize, val: usize) -> bool;
        fn u32_at(&self, at: usize) -> Option<u32> {
            let mut b = [0; 4];
            self.read_bytes(at, &mut b).then(|| u32::from_le_bytes(b))
        }
    }

    struct TitleMem;
    impl Mem for TitleMem {
        fn read_bytes(&self, at: usize, out: &mut [u8]) -> bool { try_read(at, out) }
        fn write_ptr(&mut self, at: usize, val: usize) -> bool { try_write_ptr(at, val) }
    }

    pub(super) fn plan(mem: &impl Mem, print: &Print, mode: Mode) -> Option<Vec<Change>> {
        if (print.count, print.preset_count, print.info_count) != (TYPES, PRESETS, INFOS) || print.table == 0 {
            return None;
        }
        let mut bytes = vec![0u8; TYPES as usize * ENTRY];
        if !mem.read_bytes(print.table, &mut bytes) {
            return None;
        }
        let types: Vec<(u32, usize, usize)> = bytes
            .chunks_exact(ENTRY)
            .map(|e| (
                u32::from_le_bytes(e[..4].try_into().unwrap()),
                u64::from_le_bytes(e[PRESET..PRESET + 8].try_into().unwrap()) as usize,
                u64::from_le_bytes(e[INFO..INFO + 8].try_into().unwrap()) as usize,
            ))
            .collect();
        if types.iter().any(|&(_, p, _)| p == 0) {
            return None;
        }
        let base_of = |name: &str| -> Option<usize> {
            let h = joaat(name);
            let i = types[..BASE_TYPES].iter().position(|&(th, _, _)| th == h)?;
            (mem.u32_at(types[i].1) == Some(h)).then_some(i)
        };
        for s in SENTINELS { base_of(s)?; }

        let mut sources = Vec::with_capacity(RAIN.len());
        for (info_name, base_name) in RAIN {
            let src = match mode {
                Mode::Off => return Some(Vec::new()),
                Mode::Base => types[base_of(base_name)?].1,
                Mode::Type(n) => types.get(n as usize)?.1,
            };
            sources.push((joaat(info_name), src));
        }
        let mut names = Vec::with_capacity(types.len());
        for &(th, _, info) in &types {
            names.push(if info == 0 { th } else { mem.u32_at(info)? });
        }
        let rainy = |h: u32| RAIN.iter().any(|(n, _)| joaat(n) == h);
        let plain: Vec<usize> = types.iter().zip(&names).filter(|&(_, &h)| !rainy(h)).map(|(e, _)| e.1).collect();
        let changes = types
            .iter()
            .enumerate()
            .skip(BASE_TYPES)
            .filter_map(|(index, &(_, preset, info))| {
                if info == 0 || !plain.contains(&preset) { return None; }
                let &(_, ours) = sources.iter().find(|&&(h, _)| h == names[index])?;
                (ours != preset).then_some(Change { index, original: preset, ours })
            })
            .collect();
        Some(changes)
    }

    struct State {
        done: Option<(Print, Vec<Change>)>,
        last: Option<Print>,
        checked: Option<Instant>,
        refused: Option<Print>,
        held: Option<Instant>,
    }
    static STATE: Mutex<State> = Mutex::new(State { done: None, last: None, checked: None, refused: None, held: None });

    pub(super) unsafe fn step(t: &At, m: &WeatherManager) {
        let mode = *MODE;
        if mode == Mode::Off { return; }
        let Ok(mut state) = STATE.try_lock() else { return };
        let now = unsafe {
            Print {
                table: t.get(m.types),
                count: t.get(m.type_count),
                presets: t.get(m.presets),
                preset_count: t.get(m.preset_count),
                info_count: t.get(m.info_count),
            }
        };
        if now.table == 0 || now.count == 0 {
            state.last = Some(now);
            return;
        }
        if let Some((was, first)) = state.done.as_ref().map(|(w, c)| (*w, c[0])) {
            if was != now {
                state.done = None;
            } else {
                if state.checked.is_some_and(|c| c.elapsed() < CHECK_EVERY) { return; }
                state.checked = Some(Instant::now());
                if try_read_usize(now.table + first.index * ENTRY + PRESET) == Some(first.ours) { return; }
                state.done = None;
            }
        }
        let steady = state.last == Some(now);
        state.last = Some(now);
        if !steady || (state.refused == Some(now) && state.checked.is_some_and(|c| c.elapsed() < CHECK_EVERY)) {
            return;
        }
        state.checked = Some(Instant::now());
        let mut mem = TitleMem;
        let Some(changes) = plan(&mem, &now, mode) else {
            if state.refused != Some(now) {
                state.refused = Some(now);
                tracing::warn!("weather rain sky: type table did not match checked layout; left alone");
            }
            return;
        };
        if changes.is_empty() {
            state.refused = Some(now);
            return;
        }
        let shown: [i64; 6] = unsafe {
            [
                t.get::<u32>(m.prev).into(),
                t.get::<u32>(m.next).into(),
                t.get::<i32>(m.transition_target).into(),
                t.get::<i32>(m.pinned).into(),
                t.get::<i32>(m.script_from).into(),
                t.get::<i32>(m.script_to).into(),
            ]
        };
        let in_use = changes.iter().any(|c| shown.contains(&(c.index as i64)));
        if in_use {
            let since = *state.held.get_or_insert_with(Instant::now);
            if since.elapsed() < HOLD_AT_MOST {
                state.refused = Some(now);
                return;
            }
        }
        state.held = None;
        let written: Vec<Change> = unsafe {
            t.with_mutex(|| {
                changes.into_iter().filter(|c| mem.write_ptr(now.table + c.index * ENTRY + PRESET, c.ours)).collect()
            })
        };
        if written.is_empty() {
            state.refused = Some(now);
            return;
        }
        tracing::info!("weather rain sky: remapped {} calendar rain types ({mode:?})", written.len());
        state.done = Some((now, written));
        state.checked = Some(Instant::now());
    }
}

// ---------------------------------------------------------------------------
// #5618 rain_linear: curve rain map coverage K (+0x82C) as K^exp
// ---------------------------------------------------------------------------

mod rain_linear {
    use super::*;

    const LEN: usize = 0xd60;
    const K_AT: usize = 0x82c;
    const EXP_MIN: f32 = 0.25;
    const EXP_MAX: f32 = 1.0;
    const EXP_DEFAULT: f32 = 0.5;

    static BASE: AtomicUsize = AtomicUsize::new(0);
    static BLOCK_RVA: AtomicUsize = AtomicUsize::new(0);
    static EXP_BITS: AtomicU32 = AtomicU32::new(0);
    static SEEN: AtomicBool = AtomicBool::new(false);

    #[repr(C, align(16))]
    struct Block(UnsafeCell<[u8; LEN]>);
    thread_local! {
        static OURS: Block = const { Block(UnsafeCell::new([0; LEN])) };
    }

    pub(super) fn parse_exp(val: Option<&str>) -> Result<f32, String> {
        let Some(v) = val else { return Ok(EXP_DEFAULT); };
        v.trim().parse::<f32>().ok().filter(|e| (EXP_MIN..EXP_MAX).contains(e)).ok_or_else(|| v.to_owned())
    }

    pub(super) fn curve(k: f32, exp: f32) -> f32 {
        if k > 0.0 && k < 1.0 { k.powf(exp) } else { k }
    }

    pub(super) fn rewrite(kind: u32, from: usize, len: usize, expected: usize, block: &[u8; LEN], ours: &mut [u8; LEN], exp: f32) -> Option<(f32, f32)> {
        if kind != 1 || from != expected || len != LEN { return None; }
        let k = f32::from_le_bytes(block[K_AT..K_AT + 4].try_into().unwrap());
        let sent = curve(k, exp);
        if sent.to_bits() == k.to_bits() { return None; }
        ours.copy_from_slice(block);
        ours[K_AT..K_AT + 4].copy_from_slice(&sent.to_le_bytes());
        Some((k, sent))
    }

    unsafe extern "C" fn before(regs: *mut Regs) {
        let base = BASE.load(Ordering::Acquire);
        if base == 0 { return; }
        let src = unsafe { (*regs).r8 as usize };
        let (kind, from, len) = unsafe { (read::<u32>(src), read::<usize>(src + 8), read::<usize>(src + 0x10)) };
        let expected = base + BLOCK_RVA.load(Ordering::Relaxed);
        if kind != 1 || from != expected || len != LEN { return; }
        let block = unsafe { &*(expected as *const [u8; LEN]) };
        let exp = f32::from_bits(EXP_BITS.load(Ordering::Relaxed));
        OURS.with(|ours| {
            let buf = unsafe { &mut *ours.0.get() };
            if let Some((k, s)) = rewrite(kind, from, len, expected, block, buf, exp) {
                unsafe { write::<usize>(src + 8, buf.as_ptr() as usize) };
                if !SEEN.swap(true, Ordering::Relaxed) {
                    tracing::info!("weather rain linear: active (K {k:.3} -> {s:.3})");
                }
            }
        });
    }

    pub(super) unsafe fn install(rain: &WeatherRain, base: usize) {
        if !env_bool("LARP_WEATHER_RAIN_LINEAR", true) { return; }
        let exp = parse_exp(std::env::var("LARP_WEATHER_RAIN_LINEAR_EXP").ok().as_deref()).unwrap_or_else(|v| {
            tracing::warn!("weather rain linear: invalid LARP_WEATHER_RAIN_LINEAR_EXP={v:?}; using {EXP_DEFAULT}");
            EXP_DEFAULT
        });
        let c = rain.coverage;
        if let Some((name, rva)) = first_mismatch(base, &[
            ("send", c.send.rva, c.send.bytes),
            ("upload", c.upload.rva, c.upload.bytes),
            ("copy", c.copy.rva, c.copy.bytes),
            ("store", c.store.rva, c.store.bytes),
            ("owner", c.owner.rva, c.owner.bytes),
        ]) {
            tracing::warn!("weather rain linear: {name} at title+{rva:#x} mismatched; skipped");
            return;
        }
        EXP_BITS.store(exp.to_bits(), Ordering::Relaxed);
        BLOCK_RVA.store(c.block, Ordering::Relaxed);
        BASE.store(base, Ordering::Release);
        match unsafe { callhook::redirect_call(base + c.upload_call.rva, base + c.upload.rva, before) } {
            Ok(()) => tracing::info!("weather rain linear: on (K^{exp})"),
            Err(e) => {
                BASE.store(0, Ordering::Release);
                tracing::warn!(error = %e, "weather rain linear: redirect_call failed");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single public entry point
// ---------------------------------------------------------------------------

pub fn install(blake3_hex: &str, base: usize) {
    if !env_bool("LARP_WEATHER_FIX", true) {
        tracing::info!("weather: disabled via LARP_WEATHER_FIX=0");
        return;
    }
    let Some(hooks) = larp_game::hooks::hooks(blake3_hex) else { return };
    let Some(w) = hooks.weather else { return };

    let detours: [DetourSpec; 10] = [
        ("clear_weather_persist", w.clear_weather_persist, hook_clear_weather_persist as *const () as usize, &ORIG_CLEAR_WEATHER_PERSIST),
        ("reset_weather_overrides", w.reset_weather_overrides, hook_reset_weather_overrides as *const () as usize, &ORIG_RESET_WEATHER_OVERRIDES),
        ("find_weather_in_season", w.find_weather_in_season, hook_find_weather_in_season as *const () as usize, &ORIG_FIND_WEATHER_IN_SEASON),
        ("handoff_to_dynamic", w.handoff_to_dynamic, hook_handoff_to_dynamic as *const () as usize, &ORIG_HANDOFF_TO_DYNAMIC),
        ("eval_offset_hours", w.eval_offset_hours, hook_eval_offset_hours as *const () as usize, &ORIG_EVAL_OFFSET_HOURS),
        ("get_prev_day_pattern", w.get_prev_day_pattern, hook_get_prev_day_pattern as *const () as usize, &ORIG_GET_PREV_DAY_PATTERN),
        ("update_dynamic", w.update_dynamic, hook_update_dynamic as *const () as usize, &ORIG_UPDATE_DYNAMIC),
        ("update_overtime", w.update_overtime, hook_update_overtime as *const () as usize, &ORIG_UPDATE_OVERTIME),
        ("weather_clock_save", w.weather_clock_save, hook_weather_clock_save as *const () as usize, &ORIG_WEATHER_CLOCK_SAVE),
        ("weather_clock_load", w.weather_clock_load, hook_weather_clock_load as *const () as usize, &ORIG_WEATHER_CLOCK_LOAD),
    ];

    match unsafe { install_atomic(base, &[("overtime_persist_patch", w.overtime_persist_patch)], &detours) } {
        Ok(placed) => {
            let _ = AT.set(At { w, rain: hooks.weather_rain, base });
            if let Some(rain) = &hooks.weather_rain {
                unsafe { rain_linear::install(rain, base) };
            }
            tracing::info!("weather: installed {placed}/11 hooks + calendar rain sky/linear fixes");
        }
        Err(why) => tracing::warn!("weather: install failed: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct FakeMem(BTreeMap<usize, u8>);
    impl FakeMem {
        fn put(&mut self, at: usize, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() { self.0.insert(at + i, b); }
        }
    }
    impl rain_sky::Mem for FakeMem {
        fn read_bytes(&self, at: usize, out: &mut [u8]) -> bool {
            for (i, o) in out.iter_mut().enumerate() {
                let Some(&b) = self.0.get(&(at + i)) else { return false };
                *o = b;
            }
            true
        }
        fn write_ptr(&mut self, at: usize, val: usize) -> bool {
            self.put(at, &(val as u64).to_le_bytes());
            true
        }
    }

    #[test]
    fn rain_sky_remaps_dry_calendar_rain_types_only() {
        let mut f = FakeMem(BTreeMap::new());
        const BASE_NAMES: [&str; 16] = [
            "HIGHPRESSURE", "SUNNY", "B2", "B3", "CLOUDS", "OVERCAST", "B6", "DRIZZLE",
            "RAIN", "THUNDER", "THUNDERSTORM", "HURRICANE", "SHOWER", "B13", "B14", "B15",
        ];
        for (k, n) in BASE_NAMES.iter().enumerate() { f.put(0x20_0000 + k * 0x200, &joaat(n).to_le_bytes()); }
        f.put(0x20_0000 + 16 * 0x200, &0x6c98_f28eu32.to_le_bytes()); // sparse
        f.put(0x20_0000 + 17 * 0x200, &0xd117_1f87u32.to_le_bytes()); // dense (type 36)
        for (k, n) in ["SUNNY", "DRIZZLE", "SHOWER", "RAIN"].iter().enumerate() {
            f.put(0x30_0000 + k * 0x40, &joaat(n).to_le_bytes());
        }
        for i in 0..168usize {
            let mut e = [0u8; 0x38];
            let (h, p, inf) = if i < 16 {
                (joaat(BASE_NAMES[i]), 0x20_0000 + i * 0x200, 0)
            } else {
                let (pk, ik) = match i { 60 => (16, 1), 61 => (16, 2), 36 => (17, 3), _ => (16, 0) };
                (0x1000_0000 + i as u32, 0x20_0000 + pk * 0x200, 0x30_0000 + ik * 0x40)
            };
            e[..4].copy_from_slice(&h.to_le_bytes());
            e[0x28..0x30].copy_from_slice(&(p as u64).to_le_bytes());
            e[0x30..0x38].copy_from_slice(&(inf as u64).to_le_bytes());
            f.put(0x10_0000 + i * 0x38, &e);
        }
        let print = rain_sky::Print { table: 0x10_0000, count: 168, presets: 0x40_0000, preset_count: 25, info_count: 26 };

        let changes = rain_sky::plan(&f, &print, rain_sky::Mode::Type(36)).unwrap();
        assert_eq!(changes.iter().map(|c| c.index).collect::<Vec<_>>(), vec![60, 61]);
        assert!(changes.iter().all(|c| c.ours == 0x20_0000 + 17 * 0x200));

        assert_eq!(rain_sky::parse_mode(Some("1")), rain_sky::Mode::Base);
        assert_eq!(rain_sky::parse_mode(Some("36")), rain_sky::Mode::Type(36));
        assert_eq!(rain_sky::parse_mode(Some("0")), rain_sky::Mode::Off);
    }

    #[test]
    fn rain_linear_curves_only_open_interval_in_copy() {
        assert_eq!(rain_linear::parse_exp(None), Ok(0.5));
        assert!(rain_linear::parse_exp(Some("1.0")).is_err());
        assert_eq!(rain_linear::curve(0.0, 0.5), 0.0);
        assert_eq!(rain_linear::curve(1.0, 0.5), 1.0);

        let mut block = Box::new([0u8; 0xd60]);
        block[0x82c..0x830].copy_from_slice(&0.6f32.to_le_bytes());
        let mut ours = Box::new([0u8; 0xd60]);
        let (k, s) = rain_linear::rewrite(1, 0x7000, 0xd60, 0x7000, &block, &mut ours, 0.5).unwrap();
        assert_eq!(k, 0.6);
        assert!((s - 0.6f32.sqrt()).abs() < 1e-6);
        assert_eq!(f32::from_le_bytes(block[0x82c..0x830].try_into().unwrap()), 0.6);
        assert!(rain_linear::rewrite(0, 0x7000, 0xd60, 0x7000, &block, &mut ours, 0.5).is_none());
    }
}
