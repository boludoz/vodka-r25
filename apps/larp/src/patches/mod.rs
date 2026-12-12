//! Runtime game patches and shared memory/hook helpers.
//!
//! Keep common mechanics (env parsing, JOAAT hashing, safe memory access,
//! PE byte verification, and atomic patch+detour installation with rollback)
//! here so individual patches stay focused on game logic.

pub mod first_person;
pub mod weather;

use std::sync::atomic::{AtomicUsize, Ordering};

use larp_game::hooks::{CallSite, Function, Load};

pub fn parse_bool(value: Option<&str>, default: bool) -> bool {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return default;
    };
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => true,
        "0" | "false" | "off" | "no" => false,
        _ => default,
    }
}

pub fn env_bool(name: &str, default: bool) -> bool {
    parse_bool(std::env::var(name).ok().as_deref(), default)
}

/// RAGE lowercase Jenkins one-at-a-time hash.
pub const fn joaat(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let (mut h, mut i) = (0u32, 0usize);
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

/// # Safety
/// `addr` must be readable for `size_of::<T>()` bytes.
#[inline]
pub unsafe fn read<T: Copy>(addr: usize) -> T {
    unsafe { (addr as *const T).read_unaligned() }
}

/// # Safety
/// `addr` must be writable for `size_of::<T>()` bytes.
#[inline]
pub unsafe fn write<T>(addr: usize, value: T) {
    unsafe { (addr as *mut T).write_unaligned(value) }
}

/// Safe process-memory read that returns `false` instead of faulting.
pub fn try_read(addr: usize, out: &mut [u8]) -> bool {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn ReadProcessMemory(
                process: *mut core::ffi::c_void,
                base: *const core::ffi::c_void,
                buf: *mut core::ffi::c_void,
                size: usize,
                got: *mut usize,
            ) -> i32;
        }
        let mut got = 0usize;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                addr as *const core::ffi::c_void,
                out.as_mut_ptr().cast(),
                out.len(),
                &mut got,
            )
        };
        ok != 0 && got == out.len()
    }
    #[cfg(not(windows))]
    {
        let _ = (addr, out);
        false
    }
}

#[allow(dead_code)]
pub fn try_read_u32(addr: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    try_read(addr, &mut b).then(|| u32::from_le_bytes(b))
}

pub fn try_read_usize(addr: usize) -> Option<usize> {
    let mut b = [0u8; 8];
    try_read(addr, &mut b).then(|| u64::from_le_bytes(b) as usize)
}

/// Checks alignment + committed writable protection, then writes an 8-byte pointer.
pub fn try_write_ptr(addr: usize, value: usize) -> bool {
    if !addr.is_multiple_of(8) || !is_writable(addr, 8) {
        return false;
    }
    unsafe { std::ptr::write_volatile(addr as *mut usize, value) };
    true
}

fn is_writable(addr: usize, len: usize) -> bool {
    #[cfg(windows)]
    {
        const MEM_COMMIT: u32 = 0x1000;
        const PAGE_RW: u32 = 0x04;
        const PAGE_RWX: u32 = 0x40;
        #[repr(C)]
        struct Mbi {
            base: *mut core::ffi::c_void,
            alloc_base: *mut core::ffi::c_void,
            alloc_protect: u32,
            partition_id: u16,
            _pad: u16,
            region_size: usize,
            state: u32,
            protect: u32,
            mem_type: u32,
        }
        #[cfg(target_pointer_width = "64")]
        const _: () = assert!(std::mem::size_of::<Mbi>() == 48);
        unsafe extern "system" {
            fn VirtualQuery(addr: *const core::ffi::c_void, buf: *mut Mbi, len: usize) -> usize;
        }
        let mut info: Mbi = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(addr as *const core::ffi::c_void, &mut info, std::mem::size_of_val(&info)) };
        got != 0
            && info.state == MEM_COMMIT
            && matches!(info.protect, PAGE_RW | PAGE_RWX)
            && addr.saturating_add(len) <= (info.base as usize).saturating_add(info.region_size)
    }
    #[cfg(not(windows))]
    {
        let _ = (addr, len);
        false
    }
}

pub fn image_size(base: usize) -> usize {
    // SAFETY: mapped PE image retains DOS/NT headers.
    unsafe {
        let nt = base + read::<u32>(base + 0x3c) as usize;
        read::<u32>(nt + 0x50) as usize
    }
}

pub fn bytes_match(base: usize, rva: usize, expected: &[u8]) -> bool {
    if rva.saturating_add(expected.len()) > image_size(base) {
        return false;
    }
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

pub fn first_mismatch(base: usize, sites: &[(&'static str, usize, &[u8])]) -> Option<(&'static str, usize)> {
    sites
        .iter()
        .find(|&&(_, rva, bytes)| !bytes_match(base, rva, bytes))
        .map(|&(name, rva, _)| (name, rva))
}

pub type DetourSpec = (&'static str, Function, usize, &'static AtomicUsize);

/// One atomic hook operation verified & installed by [`install_ops`].
pub enum HookOp<'a> {
    #[allow(dead_code)]
    Patch(&'a str, Load),
    Detour(&'a str, Function, usize, &'static AtomicUsize),
    Call(&'a str, CallSite, usize),
    Replace(&'a str, Function, usize),
}

/// Pre-flight verifies every op's expected bytes, applies all ops in order,
/// and rolls back every earlier op in reverse on any failure.
///
/// # Safety
/// `base` is the mapped title image before title threads start.
pub unsafe fn install_ops(base: usize, ops: &[HookOp<'_>]) -> Result<usize, String> {
    for op in ops {
        let (name, rva, expected) = match op {
            HookOp::Patch(n, p) => (*n, p.rva, p.old),
            HookOp::Detour(n, f, _, _) | HookOp::Replace(n, f, _) => (*n, f.rva, f.entry),
            HookOp::Call(n, c, _) => (*n, c.rva, c.bytes.as_slice()),
        };
        if !bytes_match(base, rva, expected) {
            return Err(format!("{name} at title+{rva:#x} did not match expected bytes"));
        }
    }

    let mut applied: Vec<(usize, &[u8], Option<&'static AtomicUsize>)> = Vec::with_capacity(ops.len());
    for op in ops {
        let (name, addr, orig, slot, res) = match op {
            HookOp::Patch(n, p) => (
                *n,
                base + p.rva,
                p.old,
                None,
                unsafe { larp_loader::patch(base + p.rva, p.old, p.new) }.map_err(|e| format!("{e:#}")),
            ),
            HookOp::Detour(n, f, hook, slot) => (
                *n,
                base + f.rva,
                f.entry,
                Some(*slot),
                unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, *hook, slot) }
                    .map_err(|e| format!("{e:#}")),
            ),
            HookOp::Call(n, c, hook) => (
                *n,
                base + c.rva,
                c.bytes.as_slice(),
                None,
                unsafe { larp_loader::call_site(base + c.rva, &c.bytes, *hook) }.map_err(|e| format!("{e:#}")),
            ),
            HookOp::Replace(n, f, hook) => (
                *n,
                base + f.rva,
                f.entry,
                None,
                unsafe { larp_loader::replace(base + f.rva, f.entry, *hook) }.map_err(|e| format!("{e:#}")),
            ),
        };
        if let Err(e) = res {
            for (at, orig_bytes, orig_slot) in applied.into_iter().rev() {
                let mut cur = vec![0u8; orig_bytes.len()];
                unsafe { core::ptr::copy_nonoverlapping(at as *const u8, cur.as_mut_ptr(), orig_bytes.len()) };
                let _ = unsafe { larp_loader::patch(at, &cur, orig_bytes) };
                if let Some(s) = orig_slot {
                    s.store(0, Ordering::Release);
                }
            }
            return Err(format!("{name} at {addr:#x} failed: {e}; rolled back all hooks"));
        }
        applied.push((addr, orig, slot));
    }
    Ok(applied.len())
}

/// Applies byte patches + detours atomically, rolling back every placed site on error.
pub fn apply_atomic<FPatch, FDetour, FRestore>(
    base: usize,
    patches: &[(&str, Load)],
    detours: &[DetourSpec],
    mut apply_patch: FPatch,
    mut apply_detour: FDetour,
    mut restore: FRestore,
) -> Result<usize, String>
where
    FPatch: FnMut(usize, &[u8], &[u8]) -> Result<(), String>,
    FDetour: FnMut(usize, &[u8], &[usize], usize, &AtomicUsize) -> Result<(), String>,
    FRestore: FnMut(usize, &[u8]),
{
    let mut done_patches: Vec<(usize, &'static [u8])> = Vec::with_capacity(patches.len());
    for &(name, p) in patches {
        if let Err(e) = apply_patch(base + p.rva, p.old, p.new) {
            for (addr, orig) in done_patches.into_iter().rev() {
                restore(addr, orig);
            }
            return Err(format!("{name} at title+{:#x} failed: {e}", p.rva));
        }
        done_patches.push((base + p.rva, p.old));
    }

    let mut done_detours: Vec<(usize, &'static [u8], &AtomicUsize)> = Vec::with_capacity(detours.len());
    for &(name, f, hook, orig_slot) in detours {
        if let Err(e) = apply_detour(base + f.rva, f.entry, f.rip_relative, hook, orig_slot) {
            for (addr, orig, slot) in done_detours.into_iter().rev() {
                restore(addr, orig);
                slot.store(0, Ordering::Release);
            }
            for (addr, orig) in done_patches.into_iter().rev() {
                restore(addr, orig);
            }
            return Err(format!("{name} at title+{:#x} failed: {e}; rolled back all hooks", f.rva));
        }
        done_detours.push((base + f.rva, f.entry, orig_slot));
    }

    Ok(done_patches.len() + done_detours.len())
}

/// Verifies every patch/detour site first, then installs all of them atomically.
///
/// # Safety
/// `base` is the mapped title image before title threads start.
pub unsafe fn install_atomic(base: usize, patches: &[(&'static str, Load)], detours: &[DetourSpec]) -> Result<usize, String> {
    for &(name, p) in patches {
        if !bytes_match(base, p.rva, p.old) {
            return Err(format!("{name} at title+{:#x} did not match expected bytes", p.rva));
        }
    }
    for &(name, f, _, _) in detours {
        if !bytes_match(base, f.rva, f.entry) {
            return Err(format!("{name} at title+{:#x} did not match expected bytes", f.rva));
        }
    }
    apply_atomic(
        base,
        patches,
        detours,
        |at, old, new| unsafe { larp_loader::patch(at, old, new) }.map_err(|e| format!("{e:#}")),
        |at, entry, rip, hook, slot| {
            unsafe { larp_loader::detour(at, entry, rip, hook, slot) }.map_err(|e| format!("{e:#}"))
        },
        |at, orig| {
            let mut cur = vec![0u8; orig.len()];
            unsafe { core::ptr::copy_nonoverlapping(at as *const u8, cur.as_mut_ptr(), orig.len()) };
            let _ = unsafe { larp_loader::patch(at, &cur, orig) };
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bool_and_joaat_helpers() {
        assert!(parse_bool(None, true));
        assert!(!parse_bool(None, false));
        assert!(parse_bool(Some(" 1 "), false));
        assert!(!parse_bool(Some("off"), true));
        assert_eq!(joaat("DRIZZLE"), 0x995c_7f44);
        assert_eq!(joaat("SHOWER"), 0xe726_79d5);
        assert_eq!(joaat("SUNNY"), 0x614a_1f91);
        assert_eq!(joaat("OVERCAST"), 0xbb89_8d2d);
    }

    #[test]
    fn apply_atomic_rolls_back_on_partial_failure() {
        use std::cell::RefCell;
        use std::collections::BTreeMap;
        static S0: AtomicUsize = AtomicUsize::new(0);
        static S1: AtomicUsize = AtomicUsize::new(0);
        let p = Load { rva: 0x10, old: &[1, 2], new: &[9, 9] };
        let f0 = Function { rva: 0x20, entry: &[3, 4], rip_relative: &[] };
        let f1 = Function { rva: 0x30, entry: &[5, 6], rip_relative: &[] };
        let mem = RefCell::new(BTreeMap::from([(0x1010, vec![1, 2]), (0x1020, vec![3, 4]), (0x1030, vec![5, 6])]));
        let res = apply_atomic(
            0x1000,
            &[("p", p)],
            &[("f0", f0, 0xA, &S0), ("f1", f1, 0xB, &S1)],
            |at, _, new| { mem.borrow_mut().insert(at, new.to_vec()); Ok(()) },
            |at, _, _, hook, slot| {
                if hook == 0xB { return Err("boom".into()); }
                mem.borrow_mut().insert(at, vec![0xE9, 0x00]);
                slot.store(0xDEAD, Ordering::Release);
                Ok(())
            },
            |at, orig| { mem.borrow_mut().insert(at, orig.to_vec()); },
        );
        assert!(res.is_err());
        assert_eq!(mem.borrow()[&0x1010], vec![1, 2]);
        assert_eq!(mem.borrow()[&0x1020], vec![3, 4]);
        assert_eq!(S0.load(Ordering::Acquire), 0);
        assert_eq!(S1.load(Ordering::Acquire), 0);
    }
}
