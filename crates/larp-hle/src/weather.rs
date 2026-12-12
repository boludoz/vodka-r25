//! Two opt-in fixes for rain from the title's weather calendar (#5574).
//! The sites are in `larp_game::hooks::WeatherRain`, placed by `apps/larp`
//! `hooks.rs` `weather_rain`; every site's bytes are compared first.
//!
//! The manager picks the weather from a fixed calendar (cycle set, variant,
//! list of days, slots of hour and type) indexed by the game clock, in
//! `Weather_UpdatePerFrame` (`+0x2370f50`). The calendar's rain types get a
//! non-zero rain value, but they draw the sky of a type without rain, whose
//! cloud gives the rain map almost no density: the rain effect is never
//! made (or barely), while a mission's rain (type 36) rains.
//!
//! - `LARP_WEATHER_RAIN_SKY=1|N` (`weather/rain_sky.rs`): the season's
//!   types named for rain that draw a sky some type without rain draws get
//!   the sky preset (+0x28 only) of the base type of their name (`1`), or
//!   of type N (2-167). Memory only; nothing is saved; a type shown waits
//!   up to 120 s.
//! - `LARP_WEATHER_RAIN_LINEAR=1` (`weather/rain_linear.rs`,
//!   `LARP_WEATHER_RAIN_LINEAR_EXP` in [0.25, 1), default 0.5): the rain
//!   map's coverage value `K` (+0x82C of the density pass's constant block)
//!   is sent to the card as `K^EXP` inside (0, 1): at the downpour's 0.6
//!   the map's `2K - 1` term goes from 0.2 to 0.55; 0 and 1 unchanged. A
//!   per-thread copy of the block is sent; the title's block is not
//!   written.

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

mod rain_linear;
mod rain_sky;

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
