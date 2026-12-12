//! Native First-Person view-mode cycle (`camViewModeManager`), driver head-bone
//! vehicle cockpit camera (`SKEL_Head`), and pause-menu Camera settings unlock
//! (PR #4181 / ReVIctory).

use std::ffi::c_char;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use super::{HookOp, install_ops, read, write};

const ACTION_VIEW_CYCLE_NEXT: u32 = 0xbd4a_4d8d;
const ACTION_VIEW_CYCLE_ALT: u32 = 0xb363_75c2;

static LAST_TOGGLE_STATE: AtomicBool = AtomicBool::new(false);
static LAST_VIEW_MODE_MGR: AtomicUsize = AtomicUsize::new(0);
static FP_JUST_EXITED: AtomicBool = AtomicBool::new(false);
static FP_LOGGED_MODES: AtomicU32 = AtomicU32::new(0);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct HeadMeta([u8; 0xc0]);

const FALLBACK_HEAD_META: HeadMeta = {
    let mut buf = [0u8; 0xc0];
    let bone = 0x796eu32.to_le_bytes(); // RAGE SKEL_Head
    buf[0x20] = bone[0];
    buf[0x21] = bone[1];
    buf[0x22] = bone[2];
    buf[0x23] = bone[3];
    HeadMeta(buf)
};

/// Value-copied `camFirstPersonPositionBehaviorMetadata` captured on a live `mode == 0` call.
static CACHED_HEAD_META: OnceLock<HeadMeta> = OnceLock::new();

static ADDR_COND_ATTR_ID: AtomicUsize = AtomicUsize::new(0);
static ADDR_TEXT_LOOKUP_ORIG: AtomicUsize = AtomicUsize::new(0);
static ADDR_VIS_CHECK_ORIG: AtomicUsize = AtomicUsize::new(0);
static ADDR_HAS_INPUT_ACTION: AtomicUsize = AtomicUsize::new(0);
static ADDR_CYCLE_VIEW_MODE: AtomicUsize = AtomicUsize::new(0);
static ADDR_ENFORCE_FP: AtomicUsize = AtomicUsize::new(0);
static ADDR_SET_VIEW_MODE: AtomicUsize = AtomicUsize::new(0);
static ADDR_FP_ATTACH_ORIG: AtomicUsize = AtomicUsize::new(0);
static ADDR_FP_HEAD_POS: AtomicUsize = AtomicUsize::new(0);
static ADDR_FP_PITCH_OFFSET: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// Pause-menu fallback English text table for unlocked FP Camera settings
// ---------------------------------------------------------------------------

#[repr(C)]
struct FakeTextVtable {
    dtor: extern "system" fn(*const FakeTextEntry),
    get_text: extern "system" fn(*const FakeTextEntry, u8, *mut u8) -> u8,
    flags: [extern "system" fn(*const FakeTextEntry) -> u8; 4],
}

#[repr(C)]
struct FakeTextEntry {
    vtable: &'static FakeTextVtable,
    text: *const c_char,
}

// SAFETY: immutable `'static` vtable + NUL-terminated ASCII string pointer.
unsafe impl Sync for FakeTextEntry {}

extern "system" fn fake_dtor(_: *const FakeTextEntry) {}
extern "system" fn fake_zero(_: *const FakeTextEntry) -> u8 { 0 }
extern "system" fn fake_get_text(this: *const FakeTextEntry, _: u8, out_buf: *mut u8) -> u8 {
    if this.is_null() || out_buf.is_null() { return 0; }
    unsafe { write(out_buf as usize + 0x18, (*this).text) };
    1
}

static FAKE_VTABLE: FakeTextVtable = FakeTextVtable {
    dtor: fake_dtor,
    get_text: fake_get_text,
    flags: [fake_zero; 4],
};

struct TextItem {
    hash: u32,
    entry: FakeTextEntry,
}

const fn item(hash: u32, text: &'static [u8]) -> TextItem {
    assert!(!text.is_empty() && text[text.len() - 1] == 0);
    TextItem { hash, entry: FakeTextEntry { vtable: &FAKE_VTABLE, text: text.as_ptr().cast() } }
}

/// Strictly ascending by `hash` for binary search.
static TEXT_TABLE: &[TextItem] = &[
    item(0x01f0_6877, b"First Person Vehicle Field of View\0"),
    item(0x1551_c556, b"Enables first-person camera movement during combat rolls.\0"),
    item(0x1968_611c, b"First Person Control Scheme\0"),
    item(0x207c_42a3, b"Automatically levels the first-person camera while moving.\0"),
    item(0x33b7_0478, b"Enables head bobbing motion while moving in first person.\0"),
    item(0x3f5a_ef60, b"First Person Head Bobbing\0"),
    item(0x4228_4d54, b"Keeps the camera in first person while ragdolling.\0"),
    item(0x4823_f6ea, b"Adjusts the on-foot field of view in first person.\0"),
    item(0x56b9_4203, b"First Person Auto-Center Delay\0"),
    item(0x7913_3599, b"First Person Ragdoll\0"),
    item(0x7cc2_c84b, b"Controls first-person camera behavior while swimming underwater.\0"),
    item(0x9a2d_44bb, b"First Person Auto-Level Camera\0"),
    item(0xa0c6_63f9, b"Adjusts the aiming response curve for camera input.\0"),
    item(0xc01f_7b03, b"Adjusts the vehicle field of view in first person.\0"),
    item(0xc7a6_d2dd, b"First Person Combat Roll\0"),
    item(0xd95a_c7f9, b"First Person On-Foot Field of View\0"),
    item(0xe017_741f, b"Switches to third-person view while taking cover in first person.\0"),
    item(0xe2fa_d124, b"Adjusts how quickly the first-person camera auto-centers.\0"),
    item(0xefd8_009a, b"First Person Third-Person Cover\0"),
];

// ---------------------------------------------------------------------------
// Hooks
// ---------------------------------------------------------------------------

unsafe extern "system" fn text_lookup_hook(this: *const u8, hash: u32, a3: usize, a4: usize) -> *const u8 {
    let orig = ADDR_TEXT_LOOKUP_ORIG.load(Ordering::Acquire);
    if orig != 0 {
        let f: unsafe extern "system" fn(*const u8, u32, usize, usize) -> *const u8 = unsafe { std::mem::transmute(orig) };
        let res = unsafe { f(this, hash, a3, a4) };
        if !res.is_null() { return res; }
    }
    TEXT_TABLE
        .binary_search_by_key(&hash, |e| e.hash)
        .map_or(std::ptr::null(), |i| std::ptr::addr_of!(TEXT_TABLE[i].entry).cast())
}

unsafe extern "system" fn vis_check_hook(widget: *mut u8) -> u8 {
    if !widget.is_null() {
        unsafe {
            let par = read::<*const u8>(widget as usize + 0x40);
            let attr_list: *const *const usize = if !par.is_null() {
                let d = read::<*const u8>(par as usize + 8);
                if d.is_null() { std::ptr::null() } else { read(d as usize) }
            } else {
                let alt = read::<*const u8>(widget as usize + 0x48);
                if alt.is_null() { std::ptr::null() } else { read(alt as usize + 0x10) }
            };
            let cond_id_ptr = ADDR_COND_ATTR_ID.load(Ordering::Acquire) as *const u32;
            if !attr_list.is_null() && !cond_id_ptr.is_null() {
                let vt = *attr_list;
                if !vt.is_null() && *vt.add(1) != 0 {
                    let get_attr: unsafe extern "system" fn(*const *const usize, u32) -> *const [u8; 4] =
                        std::mem::transmute(*vt.add(1));
                    let cond = get_attr(attr_list, *cond_id_ptr);
                    if !cond.is_null() {
                        let [en_cond, _, vis_cond, vis_exp] = *cond;
                        if en_cond == 0 && vis_exp == 1 && vis_cond == 29 {
                            write::<u8>(widget as usize + 0x38, 0);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    let orig = ADDR_VIS_CHECK_ORIG.load(Ordering::Acquire);
    if orig == 0 { return 1; }
    let f: unsafe extern "system" fn(*mut u8) -> u8 = unsafe { std::mem::transmute(orig) };
    unsafe { f(widget) }
}

unsafe extern "system" fn fp_toggle_input_check(count: u32, arr: *const *const u8, action_hash: u32) -> u8 {
    let addr = ADDR_HAS_INPUT_ACTION.load(Ordering::Acquire);
    if addr == 0 || !larp_hle::firstperson::on() { return 0; }
    let has_action: unsafe extern "system" fn(u32, *const *const u8, u32) -> u8 = unsafe { std::mem::transmute(addr) };
    unsafe {
        if has_action(count, arr, action_hash) != 0 { return 1; }
        let mgr = LAST_VIEW_MODE_MGR.load(Ordering::Acquire);
        if mgr != 0
            && read::<i32>(mgr + 0x98) == 2
            && (has_action(count, arr, ACTION_VIEW_CYCLE_NEXT) != 0
                || has_action(count, arr, ACTION_VIEW_CYCLE_ALT) != 0)
        {
            FP_JUST_EXITED.store(true, Ordering::Release);
            return 1;
        }
    }
    0
}

unsafe extern "system" fn fp_cycle_view_mode(mgr: *mut u8) {
    let cycle_addr = ADDR_CYCLE_VIEW_MODE.load(Ordering::Acquire);
    if mgr.is_null() || cycle_addr == 0 { return; }
    let m = mgr as usize;
    unsafe {
        if FP_JUST_EXITED.swap(false, Ordering::AcqRel) {
            write::<i32>(m + 0xac, 0);
            write::<u8>(m + 0xd9, 0);
            return;
        }
        let (prev_ac, prev_d9) = (read::<i32>(m + 0xac), read::<u8>(m + 0xd9));
        let cycle: unsafe extern "system" fn(*mut u8) = std::mem::transmute(cycle_addr);
        cycle(mgr);

        let set_addr = ADDR_SET_VIEW_MODE.load(Ordering::Acquire);
        if larp_hle::firstperson::on() && set_addr != 0 {
            let (new_ac, new_d9) = (read::<i32>(m + 0xac), read::<u8>(m + 0xd9));
            if prev_ac < 2 && (new_ac != prev_ac + 1 || new_d9 != 0) {
                write::<i32>(m + 0xac, (prev_ac + 1).max(0));
                write::<u8>(m + 0xd9, 0);
                return;
            }
            if prev_ac >= 2 && (new_d9 != 0 || prev_d9 != 0 || new_ac <= prev_ac) {
                let (d3, de, d6, a8) = (read::<u8>(m + 0xd3), read::<u8>(m + 0xde), read::<u8>(m + 0xd6), read::<i32>(m + 0xa8));
                if d3 == 0 && de == 0 && !(d6 == 1 && a8 == 0) {
                    let set_mode: unsafe extern "system" fn(*mut u8, i32) = std::mem::transmute(set_addr);
                    set_mode(mgr, 2);
                    write::<i32>(m + 0xac, 0);
                    write::<u8>(m + 0xd9, 0);
                }
            }
        }
    }
}

unsafe extern "system" fn fp_enforce_restrictions(mgr: *mut u8) {
    let enforce_addr = ADDR_ENFORCE_FP.load(Ordering::Acquire);
    if mgr.is_null() || enforce_addr == 0 { return; }
    let m = mgr as usize;
    LAST_VIEW_MODE_MGR.store(m, Ordering::Release);
    FP_JUST_EXITED.store(false, Ordering::Release);

    let set_addr = ADDR_SET_VIEW_MODE.load(Ordering::Acquire);
    let enabled = larp_hle::firstperson::on();
    unsafe {
        if LAST_TOGGLE_STATE.swap(enabled, Ordering::AcqRel) != enabled && set_addr != 0 {
            let set_mode: unsafe extern "system" fn(*mut u8, i32) = std::mem::transmute(set_addr);
            if enabled {
                set_mode(mgr, 2);
                write::<i32>(m + 0xac, 0);
                write::<u8>(m + 0xd9, 0);
            } else {
                set_mode(mgr, 0);
                write::<u8>(m + 0xd8, 1);
            }
        }
        let enforce: unsafe extern "system" fn(*mut u8) = std::mem::transmute(enforce_addr);
        if !enabled {
            if read::<i32>(m + 0x98) == 2 && set_addr != 0 {
                let set_mode: unsafe extern "system" fn(*mut u8, i32) = std::mem::transmute(set_addr);
                set_mode(mgr, 0);
                write::<u8>(m + 0xd8, 1);
            }
            enforce(mgr);
        } else {
            let meta_expr = read::<usize>(m + 0x30);
            write::<usize>(m + 0x30, 0);
            enforce(mgr);
            write::<usize>(m + 0x30, meta_expr);
            if read::<i32>(m + 0x98) == 2 {
                if read::<u8>(m + 0xd9) != 0 { write::<u8>(m + 0xd9, 0); }
                if read::<i32>(m + 0xac) > 2 { write::<i32>(m + 0xac, 0); }
            }
        }
    }
}

unsafe extern "system" fn fp_is_hood_cam(mgr: *const u8) -> u8 {
    if mgr.is_null() { return 0; }
    let m = mgr as usize;
    unsafe {
        if larp_hle::firstperson::on() && read::<i32>(m + 0x98) == 2 { return 0; }
        if read::<u8>(m + 0xdc) == 1 { return read(m + 0xdb); }
        if read::<u8>(m + 0xe7) != 0 { return 0; }
        if read::<u8>(m + 0xe6) != 0 { return 1; }
        read(m + 0xd9)
    }
}

fn should_redirect_veh_to_head(mode: u32, fp_on: bool, out_ok: bool, off_ok: bool, ped_ok: bool, veh_ok: bool, distinct: bool) -> bool {
    matches!(mode, 1..=3) && fp_on && out_ok && off_ok && ped_ok && veh_ok && distinct
}

unsafe fn cache_head_meta(meta: *const u8) {
    if !meta.is_null() && unsafe { read::<u32>(meta as usize + 0x20) } != 0 {
        let _ = CACHED_HEAD_META.get_or_init(|| unsafe { read::<HeadMeta>(meta as usize) });
    }
}

fn active_head_meta() -> (&'static HeadMeta, bool) {
    CACHED_HEAD_META.get().map_or((&FALLBACK_HEAD_META, false), |c| (c, true))
}

unsafe extern "system" fn fp_veh_attach_pos(
    behavior: *mut u8,
    out_pos: *mut [f32; 4],
    ped: *const u8,
    veh: *const u8,
    offset: *mut [f32; 4],
) {
    let (meta, mode) = if !behavior.is_null() {
        unsafe {
            let meta = read::<*const u8>(behavior as usize + 0x48);
            let mode = if meta.is_null() { u32::MAX } else { read::<u32>(meta as usize + 0x1c) };
            (meta, mode)
        }
    } else {
        (std::ptr::null(), u32::MAX)
    };
    if mode == 0 {
        unsafe { cache_head_meta(meta) };
    }
    if should_redirect_veh_to_head(mode, larp_hle::firstperson::on(), !out_pos.is_null(), !offset.is_null(), !ped.is_null(), !veh.is_null(), ped != veh) {
        let (head_addr, pitch_addr) = (ADDR_FP_HEAD_POS.load(Ordering::Acquire), ADDR_FP_PITCH_OFFSET.load(Ordering::Acquire));
        if head_addr != 0 && pitch_addr != 0 {
            let (head_meta, used_cached) = active_head_meta();
            let meta_ptr = std::ptr::addr_of!(*head_meta) as usize;
            let mut fake_beh = [0usize; 12];
            fake_beh[0x48 / size_of::<usize>()] = meta_ptr;
            let (mut head_pos, mut head_off) = ([0.0f32; 4], [0.0f32; 4]);
            unsafe {
                let head_fn: unsafe extern "system" fn(*mut u8, *mut [f32; 4], *const u8, *const u8, *mut [f32; 4]) =
                    std::mem::transmute(head_addr);
                head_fn(fake_beh.as_mut_ptr().cast(), &mut head_pos, ped, veh, &mut head_off);
            }
            if head_pos[0].is_finite() && head_pos[1].is_finite() && head_pos[2].is_finite()
                && (head_pos[0] != 0.0 || head_pos[1] != 0.0 || head_pos[2] != 0.0)
            {
                unsafe {
                    out_pos.write(head_pos);
                    offset.write(read::<[f32; 4]>(meta_ptr + 0x40));
                    let pitch_fn: unsafe extern "system" fn(*mut u8, *mut [f32; 4]) = std::mem::transmute(pitch_addr);
                    pitch_fn(behavior, offset);
                    let bit = 1u32 << mode;
                    if (FP_LOGGED_MODES.fetch_or(bit, Ordering::AcqRel) & bit) == 0 {
                        tracing::info!(mode, used_cached, "first_person: driver head-bone vehicle camera active");
                    }
                }
                return;
            }
        }
    }
    let orig = ADDR_FP_ATTACH_ORIG.load(Ordering::Acquire);
    if orig != 0 {
        let f: unsafe extern "system" fn(*mut u8, *mut [f32; 4], *const u8, *const u8, *mut [f32; 4]) =
            unsafe { std::mem::transmute(orig) };
        unsafe { f(behavior, out_pos, ped, veh, offset) };
    }
}

// ---------------------------------------------------------------------------
// Installation (reuses patches::install_ops)
// ---------------------------------------------------------------------------

pub fn install(blake3_hex: &str, base: usize) {
    let Some(fp) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.first_person.as_ref()) else {
        tracing::warn!("first_person: no hook table for this build");
        return;
    };
    let ops = [
        HookOp::Detour("text_lookup", fp.text_lookup, text_lookup_hook as *const () as usize, &ADDR_TEXT_LOOKUP_ORIG),
        HookOp::Detour("vis_check", fp.vis_check, vis_check_hook as *const () as usize, &ADDR_VIS_CHECK_ORIG),
        HookOp::Call("input_call", fp.input_call, fp_toggle_input_check as *const () as usize),
        HookOp::Call("cycle_call", fp.cycle_call, fp_cycle_view_mode as *const () as usize),
        HookOp::Call("enforce_call", fp.enforce_call, fp_enforce_restrictions as *const () as usize),
        HookOp::Replace("is_hood_cam", fp.is_hood_cam, fp_is_hood_cam as *const () as usize),
        HookOp::Detour("attach_pos", fp.attach_pos, fp_veh_attach_pos as *const () as usize, &ADDR_FP_ATTACH_ORIG),
    ];
    match unsafe { install_ops(base, &ops) } {
        Ok(n) => {
            ADDR_COND_ATTR_ID.store(base + fp.cond_attr_id_at, Ordering::Release);
            ADDR_HAS_INPUT_ACTION.store(base + fp.has_input_action, Ordering::Release);
            ADDR_CYCLE_VIEW_MODE.store(base + fp.cycle_view_mode, Ordering::Release);
            ADDR_ENFORCE_FP.store(base + fp.enforce_restrictions, Ordering::Release);
            ADDR_SET_VIEW_MODE.store(base + fp.set_view_mode, Ordering::Release);
            ADDR_FP_HEAD_POS.store(base + fp.head_pos, Ordering::Release);
            ADDR_FP_PITCH_OFFSET.store(base + fp.pitch_offset, Ordering::Release);
            LAST_TOGGLE_STATE.store(larp_hle::firstperson::on(), Ordering::Release);
            tracing::info!("first_person: installed {n}/7 hooks (view cycle, head-bone vehicle cam, camera menu)");
        }
        Err(why) => tracing::warn!("first_person: install failed: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_table_is_sorted_and_vtable_reads_text() {
        assert!(!TEXT_TABLE.is_empty());
        assert!(TEXT_TABLE.windows(2).all(|w| w[0].hash < w[1].hash));
        let idx = TEXT_TABLE.binary_search_by_key(&0x01f0_6877, |e| e.hash).unwrap();
        let entry = std::ptr::addr_of!(TEXT_TABLE[idx].entry);
        let mut out = [0u8; 32];
        assert_eq!((FAKE_VTABLE.get_text)(entry, 0, out.as_mut_ptr()), 1);
        let ptr = unsafe { read::<*const c_char>(out.as_ptr() as usize + 0x18) };
        let s = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_str().unwrap();
        assert_eq!(s, "First Person Vehicle Field of View");
    }

    #[test]
    fn head_meta_copies_by_value_and_gates_null_args() {
        assert!(!should_redirect_veh_to_head(1, true, true, false, true, true, true));
        assert!(should_redirect_veh_to_head(1, true, true, true, true, true, true));
        let mut raw = Box::new([0u8; 0xc0]);
        raw[0x20..0x24].copy_from_slice(&0x796eu32.to_le_bytes());
        raw[0x40..0x44].copy_from_slice(&0.25f32.to_le_bytes());
        unsafe { cache_head_meta(raw.as_ptr()) };
        drop(raw);
        let (meta, cached) = active_head_meta();
        assert!(cached);
        assert_eq!(unsafe { read::<u32>(std::ptr::addr_of!(*meta) as usize + 0x20) }, 0x796e);
        assert_eq!(unsafe { read::<f32>(std::ptr::addr_of!(*meta) as usize + 0x40) }, 0.25);
    }
}
