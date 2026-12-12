//! `LARP_WEATHER_RAIN_LINEAR=1` (`LARP_WEATHER_RAIN_LINEAR_EXP`, default
//! 0.5): the rain map's coverage value is sent to the card raised to a
//! power below 1, so a partial rain value covers more (the checked build).
//!
//! The compute `6336cb3769fc53d7` builds the rain map as
//! `sat(sat(2K + M - 1) * D)`: `K` is the float at `+0x82C` of the 3424-byte
//! constant block of the weather's density pass, `M` a thresholded mask and
//! `D` the cloud volume. At `K = 0.6` (the seasons' downpour) the `2K - 1`
//! term is only 0.2, so the map stays near `0.2 * D` wherever `M` is low,
//! while at `K = 1` (missions) it is `D` everywhere. With `K^0.5` the term
//! is 0.55 at `K = 0.6`. Where `M` is low on the map is not measured, so
//! how much more rain shows is not known in advance. Of the 493 shaders
//! that bind the block in the frame measured, only `6336cb` reads `+0x82C`
//! (the hand-written replacement of `136986` does not); on the CPU nothing
//! reads it back (the title stores it at `+0x545d645` and sends the block
//! once).
//!
//! With the switch, the block's one send (the `call` at `+0x545f66c` in
//! `+0x545bfa0`, to the upload at `+0x52dd400`) takes its source from a
//! per-thread copy of ours whose `K` is `K^EXP` when `K` is inside (0, 1).
//! The upload's three paths seen (small buffer `+0x4f45aa`, large buffer
//! `+0x4f4a54`, texture `+0x4f47a6`) copy the source before returning, and
//! its failure path (`+0x4f4abd`) copies nothing. The title's block is
//! never written, so nothing compounds; 0 (no rain) and 1 stay as they
//! are, and the curve is continuous through a weather blend (the title
//! composes `K` before the store). The descriptor slot we point at our
//! copy (`[rbp+0xf98]`) is written again by the next send (`+0x545f6c2`,
//! reached on both sides of the `je` at `+0x545f68f`) before anything
//! reads it.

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
