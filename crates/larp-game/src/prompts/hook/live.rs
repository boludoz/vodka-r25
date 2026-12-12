//! Live Scaleform prompt switching via 3-frame `MovieClip` icons and one
//! `ApplicationDomain.getDefinition` detour (Series 1.0.2.1).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use larp_formats::gfx::Movie;
use larp_loader::LoadedImage;

use super::super::{HookOffsets, Style, active_style};

const ICON_PREFIX: &[u8] = b"platform_xbsx.input_icons.Main_Button_";
const LIVE_PREFIX: &[u8] = b"platform_live.input_icons.Main_Button_";
const LOOK_PROBE: &[u8] = b"larp_look.Current";
const LOOK_MARKERS: [&[u8]; 3] = [b"larp_look.L0", b"larp_look.L1", b"larp_look.L2"];
const VALUE_KIND_MASK: u32 = 0x1F;
const VALUE_OBJECT: u32 = 0x0C;
const VALUE_OBJ_OFFSET_WORDS: usize = 4;

type ClassLookupFn = unsafe extern "system" fn(usize, usize, *mut u32, *const u8, u32);
static CLASS_LOOKUP: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static EXPORTED_MASK: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU8 = AtomicU8::new(0);

pub(super) fn is_installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

/// Installs the single `ApplicationDomain.getDefinition` detour for the build.
///
/// # Safety
/// `image` is mapped and bound and no title thread runs yet.
pub(super) unsafe fn install(image: &LoadedImage, offsets: HookOffsets) {
    let Ok(target) = image.code_address(offsets.class_lookup.0) else {
        tracing::warn!("prompts: live getDefinition RVA invalid; using load-time switching");
        return;
    };
    let hook = class_lookup_hook as ClassLookupFn as usize;
    // SAFETY: `offsets.class_lookup_entry` holds whole instructions with no RIP-relative
    // operand at the start of `ApplicationDomain.getDefinition`; no title thread runs yet.
    if let Err(err) =
        unsafe { larp_loader::detour(target, offsets.class_lookup_entry, &[], hook, &CLASS_LOOKUP) }
    {
        tracing::warn!(%err, "prompts: live getDefinition hook refused; using load-time switching");
        return;
    }
    INSTALLED.store(true, Ordering::Release);
    tracing::info!("prompts: installed live getDefinition hook");
}

fn live_class_names() -> &'static [Box<[u8]>] {
    static NAMES: OnceLock<Vec<Box<[u8]>>> = OnceLock::new();
    NAMES.get_or_init(|| {
        (0..u64::BITS)
            .map(|n| {
                [LIVE_PREFIX, n.to_string().as_bytes()]
                    .concat()
                    .into_boxed_slice()
            })
            .collect()
    })
}

fn redirect_name_for(name: &[u8], style: Style, mask: u64) -> Option<&'static [u8]> {
    if name == LOOK_PROBE {
        return Some(LOOK_MARKERS[style as usize]);
    }
    let n: u32 = std::str::from_utf8(name.strip_prefix(ICON_PREFIX)?)
        .ok()?
        .parse()
        .ok()?;
    (n < u64::BITS && (mask & (1u64 << n)) != 0)
        .then(|| live_class_names().get(n as usize).map(|b| &**b))?
}

unsafe fn holds_object(out: *const u32) -> bool {
    // SAFETY: caller provides a valid AS3::Value out-slot when non-null.
    !out.is_null()
        && unsafe {
            (*out & VALUE_KIND_MASK) == VALUE_OBJECT
                && out
                    .add(VALUE_OBJ_OFFSET_WORDS)
                    .cast::<usize>()
                    .read_unaligned()
                    != 0
        }
}

unsafe extern "system" fn class_lookup_hook(
    vm: usize,
    domain: usize,
    out: *mut u32,
    name: *const u8,
    len: u32,
) {
    // SAFETY: `CLASS_LOOKUP` holds the original trampoline set before title threads start.
    let orig: ClassLookupFn = unsafe { std::mem::transmute(CLASS_LOOKUP.load(Ordering::Acquire)) };
    let asked = (!out.is_null() && !name.is_null() && (1..=256).contains(&len))
        .then(|| unsafe { std::slice::from_raw_parts(name, len as usize) });
    let mask = EXPORTED_MASK.load(Ordering::Relaxed);
    if let Some(alt) = asked.and_then(|n| redirect_name_for(n, active_style(), mask)) {
        unsafe { orig(vm, domain, out, alt.as_ptr(), alt.len() as u32) };
        if unsafe { holds_object(out) } {
            let bit = 1 + u8::from(asked == Some(LOOK_PROBE));
            if LOGGED.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
                tracing::info!(
                    alt = %String::from_utf8_lossy(alt),
                    "prompts: redirected class lookup to live asset"
                );
            }
            return;
        }
    }
    unsafe { orig(vm, domain, out, name, len) };
}

pub(super) fn combine(
    original: &[u8],
    kc: Option<&[u8]>,
    ps: Option<&[u8]>,
    initial: Style,
) -> Option<Vec<u8>> {
    if !is_installed() {
        return None;
    }
    let Some((out, mask, count, skipped)) = combine_movie(original, kc, ps, initial) else {
        tracing::warn!("prompts: combine_movie failed; falling back to load-time switching");
        return None;
    };
    EXPORTED_MASK.fetch_or(mask, Ordering::Release);
    if !skipped.is_empty() {
        tracing::info!(
            ?skipped,
            "prompts: kept stock multi-frame/unsupported icons"
        );
    }
    tracing::info!(
        icons = count,
        bytes = out.len(),
        "prompts: built 3-frame live icon movie"
    );
    Some(out)
}

fn combine_movie(
    original: &[u8],
    kc: Option<&[u8]>,
    ps: Option<&[u8]>,
    initial: Style,
) -> Option<(Vec<u8>, u64, usize, Vec<u32>)> {
    let base_bytes = match initial {
        Style::KeyCaps => kc,
        Style::PlayStation => ps,
        Style::Xbox => None,
    }
    .unwrap_or(original);
    let base = Movie::parse(base_bytes)?;
    let orig = Movie::parse(original)?;
    let kc_m = kc.and_then(Movie::parse);
    let ps_m = ps.and_then(Movie::parse);
    base.with_multiframe_sprites(
        &[Some(&orig), kc_m.as_ref(), ps_m.as_ref()],
        ICON_PREFIX,
        LIVE_PREFIX,
        build_live_abc,
    )
}

// --- Compact AVM2 DoABC writer for markers + shared-cache LiveIcon ---

fn put(out: &mut Vec<u8>, vals: &[u32]) {
    for &(mut v) in vals {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
}

#[derive(Default)]
struct Code(Vec<u8>);

impl Code {
    fn raw(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }
    fn op(&mut self, op: u8, a: u32) {
        self.0.push(op);
        put(&mut self.0, &[a]);
    }
    fn op2(&mut self, op: u8, a: u32, b: u32) {
        self.0.push(op);
        put(&mut self.0, &[a, b]);
    }
    fn jump(&mut self, op: u8) -> usize {
        self.0.extend([op, 0, 0, 0]);
        self.0.len() - 3
    }
    fn patch(&mut self, at: usize) {
        let rel = ((self.0.len() - (at + 3)) as i32).to_le_bytes();
        self.0[at..at + 3].copy_from_slice(&rel[..3]);
    }
}

fn intern<T: PartialEq>(pool: &mut Vec<T>, v: T) -> u32 {
    pool.iter().position(|x| *x == v).unwrap_or_else(|| {
        pool.push(v);
        pool.len() - 1
    }) as u32
        + 1
}

struct AbcMethod {
    params: u32,
    stack: u32,
    locals: u32,
    init_scope: u32,
    max_scope: u32,
    code: Vec<u8>,
}

struct AbcClass {
    name: u32,
    ancestry: Vec<u32>,
    ctor: u32,
    cinit: u32,
    method: Option<(u32, u32)>,
    cslots: Vec<u32>,
}

#[derive(Default)]
struct Abc {
    strings: Vec<Vec<u8>>,
    ns: Vec<u32>,
    mn: Vec<(u32, u32)>,
    methods: Vec<AbcMethod>,
    classes: Vec<AbcClass>,
}

impl Abc {
    fn qname(&mut self, full: &[u8]) -> u32 {
        let (pkg, name) = full
            .iter()
            .rposition(|&b| b == b'.')
            .map_or((&b""[..], full), |d| (&full[..d], &full[d + 1..]));
        let p = intern(&mut self.strings, pkg.to_vec());
        let n = intern(&mut self.strings, name.to_vec());
        let ns = intern(&mut self.ns, p);
        intern(&mut self.mn, (ns, n))
    }

    fn method(
        &mut self,
        params: u32,
        stack: u32,
        locals: u32,
        init_scope: u32,
        max_scope: u32,
        code: Vec<u8>,
    ) -> u32 {
        self.methods.push(AbcMethod {
            params,
            stack,
            locals,
            init_scope,
            max_scope,
            code,
        });
        self.methods.len() as u32 - 1
    }

    fn class(
        &mut self,
        name: u32,
        ancestry: &[u32],
        ctor: u32,
        method: Option<(u32, u32)>,
        cslots: &[u32],
    ) {
        let d = ancestry.len() as u32;
        let cinit = self.method(0, 1, 1, d + 2, d + 3, vec![0xD0, 0x30, 0x47]);
        self.classes.push(AbcClass {
            name,
            ancestry: ancestry.to_vec(),
            ctor,
            cinit,
            method,
            cslots: cslots.to_vec(),
        });
    }

    fn finish(mut self) -> Option<Vec<u8>> {
        let classes = std::mem::take(&mut self.classes);
        let mut scripts = Vec::with_capacity(classes.len());
        for (i, c) in classes.iter().enumerate() {
            let mut sc = Code::default();
            sc.raw(&[0xD0, 0x30]);
            sc.op(0x5D, c.name);
            for &anc in &c.ancestry {
                sc.op(0x60, anc);
                sc.raw(&[0x30]);
            }
            sc.op(0x60, *c.ancestry.last()?);
            sc.op(0x58, i as u32);
            sc.0.extend(std::iter::repeat_n(0x1D, c.ancestry.len()));
            sc.op(0x68, c.name);
            sc.raw(&[0x47]);
            scripts.push(self.method(0, 2, 1, 1, c.ancestry.len() as u32 + 2, sc.0));
        }
        let mut a = vec![1, 0, 0, 0, 0]; // DoABC flags=1 (lazy), empty name ""
        put(
            &mut a,
            &[16, 0, 46, 0, 0, 0, 0, self.strings.len() as u32 + 1],
        );
        for s in &self.strings {
            put(&mut a, &[s.len() as u32]);
            a.extend(s);
        }
        put(&mut a, &[self.ns.len() as u32 + 1]);
        for &ns in &self.ns {
            put(&mut a, &[0x16, ns]);
        }
        put(&mut a, &[0, self.mn.len() as u32 + 1]);
        for &(ns, nm) in &self.mn {
            put(&mut a, &[0x07, ns, nm]);
        }
        put(&mut a, &[self.methods.len() as u32]);
        for m in &self.methods {
            put(&mut a, &[m.params, 0]);
            a.extend(std::iter::repeat_n(0, m.params as usize));
            put(&mut a, &[0, 0]);
        }
        put(&mut a, &[0, classes.len() as u32]);
        for c in &classes {
            put(&mut a, &[c.name, *c.ancestry.last()?, 0, 0, c.ctor]);
            match c.method {
                Some((mn, id)) => put(&mut a, &[1, mn, 1, 0, id]),
                None => a.push(0),
            }
        }
        for c in &classes {
            put(&mut a, &[c.cinit, c.cslots.len() as u32]);
            for &s in &c.cslots {
                put(&mut a, &[s, 0, 0, 0, 0]);
            }
        }
        put(&mut a, &[classes.len() as u32]);
        for (i, (c, &s)) in classes.iter().zip(&scripts).enumerate() {
            put(&mut a, &[s, 1, c.name, 4, 1, i as u32]);
        }
        put(&mut a, &[self.methods.len() as u32]);
        for (i, m) in self.methods.iter().enumerate() {
            put(
                &mut a,
                &[
                    i as u32,
                    m.stack,
                    m.locals,
                    m.init_scope,
                    m.max_scope,
                    m.code.len() as u32,
                ],
            );
            a.extend(&m.code);
            put(&mut a, &[0, 0]);
        }
        Some(a)
    }
}

fn build_live_abc(icon_classes: &[&[u8]]) -> Option<Vec<u8>> {
    let mut abc = Abc::default();
    let mc: [u32; 7] = [
        &b".Object"[..],
        b"flash.events.EventDispatcher",
        b"flash.display.DisplayObject",
        b"flash.display.InteractiveObject",
        b"flash.display.DisplayObjectContainer",
        b"flash.display.Sprite",
        b"flash.display.MovieClip",
    ]
    .map(|n| abc.qname(n));
    let markers = LOOK_MARKERS.map(|m| abc.qname(m));
    let live_base = abc.qname(b"larp_live.LiveIcon");
    let [
        m_f,
        m_stop,
        m_add,
        m_ad,
        m_cd,
        m_gd,
        m_cf,
        m_gs,
        m_gt,
        m_t,
        m_s,
    ] = [
        &b"._f"[..],
        b".stop",
        b".addEventListener",
        b"flash.system.ApplicationDomain",
        b".currentDomain",
        b".getDefinition",
        b".currentFrame",
        b".gotoAndStop",
        b"flash.utils.getTimer",
        b"._t",
        b"._s",
    ]
    .map(|n| abc.qname(n));
    let s_ef = intern(&mut abc.strings, b"enterFrame".to_vec());
    let s_probe = intern(&mut abc.strings, LOOK_PROBE.to_vec());
    let plain = vec![0xD0, 0x30, 0xD0, 0x49, 0, 0x47];
    for mk in markers {
        let c = abc.method(0, 1, 1, 4, 5, plain.clone());
        abc.class(mk, &mc[..1], c, None, &[]);
    }

    // LiveIcon() { super(); stop(); addEventListener("enterFrame", _f, false, 0, true); _f(null); }
    let mut ctor = Code::default();
    ctor.raw(&[0xD0, 0x30, 0xD0, 0x49, 0, 0xD0]);
    ctor.op2(0x4F, m_stop, 0);
    ctor.raw(&[0xD0]);
    ctor.op(0x2C, s_ef);
    ctor.raw(&[0xD0]);
    ctor.op(0x66, m_f);
    ctor.raw(&[0x27, 0x24, 0, 0x26]);
    ctor.op2(0x4F, m_add, 5);
    ctor.raw(&[0xD0, 0x20]);
    ctor.op2(0x4F, m_f, 1);
    ctor.raw(&[0x47]);
    let live_ctor = abc.method(0, 7, 1, 10, 11, ctor.0);

    // Shared per-ms cache via `getTimer()` + static slots `_t`/`_s`: 1 detoured lookup/frame across all instances.
    let mut f = Code::default();
    f.raw(&[0xD0, 0x30]);
    f.op(0x5D, m_gt);
    f.op2(0x46, m_gt, 0);
    f.raw(&[0xD6]);
    f.op(0x60, live_base);
    f.op(0x66, m_t);
    f.raw(&[0xD2]);
    let j_hit = f.jump(0x19);
    f.op(0x60, live_base);
    f.raw(&[0xD2]);
    f.op(0x61, m_t);
    f.op(0x60, m_ad);
    f.op(0x66, m_cd);
    f.op(0x2C, s_probe);
    f.op2(0x46, m_gd, 1);
    f.raw(&[0xD6, 0x24, 1, 0xD7, 0xD2]);
    f.op(0x60, markers[1]);
    f.raw(&[0xAC]);
    let j1 = f.jump(0x12);
    f.raw(&[0x24, 2, 0xD7]);
    let js1 = f.jump(0x10);
    f.patch(j1);
    f.raw(&[0xD2]);
    f.op(0x60, markers[2]);
    f.raw(&[0xAC]);
    let js2 = f.jump(0x12);
    f.raw(&[0x24, 3, 0xD7]);
    f.patch(js1);
    f.patch(js2);
    f.op(0x60, live_base);
    f.raw(&[0xD3]);
    f.op(0x61, m_s);
    let j_apply = f.jump(0x10);
    f.patch(j_hit);
    f.op(0x60, live_base);
    f.op(0x66, m_s);
    f.raw(&[0xD7]);
    f.patch(j_apply);
    f.raw(&[0xD0]);
    f.op(0x66, m_cf);
    f.raw(&[0xD3]);
    let jd = f.jump(0x13);
    f.raw(&[0xD0, 0xD3]);
    f.op2(0x4F, m_gs, 1);
    f.patch(jd);
    f.raw(&[0x47]);
    let live_f = abc.method(1, 4, 4, 10, 11, f.0);
    abc.class(live_base, &mc, live_ctor, Some((m_f, live_f)), &[m_t, m_s]);

    let sub = [&mc[..], &[live_base]].concat();
    for full in icon_classes {
        let name = abc.qname(full);
        let c = abc.method(0, 1, 1, 11, 12, plain.clone());
        abc.class(name, &sub, c, None, &[]);
    }
    abc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rd<'a>(&'a [u8], usize);

    impl Rd<'_> {
        fn u8(&mut self) -> u8 {
            let b = self.0[self.1];
            self.1 += 1;
            b
        }
        fn u30(&mut self) -> u32 {
            let (mut v, mut sh) = (0u32, 0u32);
            loop {
                let x = self.u8();
                v |= u32::from(x & 0x7F) << sh;
                if x & 0x80 == 0 {
                    return v;
                }
                sh += 7;
            }
        }
        fn skip(&mut self, n: usize) {
            self.1 += n;
        }
    }

    fn check_abc(t: &[u8], want_cls: usize) {
        assert_eq!(&t[..9], &[1, 0, 0, 0, 0, 16, 0, 46, 0]);
        let mut r = Rd(t, 9);
        assert_eq!((r.u30(), r.u30(), r.u30()), (0, 0, 0));
        let strs = r.u30() as usize;
        for _ in 1..strs {
            let n = r.u30() as usize;
            r.skip(n);
        }
        let nss = r.u30() as usize;
        for _ in 1..nss {
            assert!(r.u8() == 0x16 && (r.u30() as usize) < strs);
        }
        assert_eq!(r.u30(), 0);
        let mns = r.u30() as usize;
        for _ in 1..mns {
            assert!(r.u8() == 0x07 && (r.u30() as usize) < nss && (r.u30() as usize) < strs);
        }
        let mths = r.u30() as usize;
        for _ in 0..mths {
            let n = r.u30() as usize;
            r.skip(3 + n);
        }
        assert_eq!((r.u30(), r.u30() as usize), (0, want_cls));
        for _ in 0..want_cls {
            assert!((r.u30() as usize) < mns && (r.u30() as usize) < mns);
            assert_eq!((r.u8(), r.u8()), (0, 0));
            assert!((r.u30() as usize) < mths);
            for _ in 0..r.u30() {
                assert!((r.u30() as usize) < mns && r.u8() == 1 && r.u30() == 0);
                assert!((r.u30() as usize) < mths);
            }
        }
        for i in 0..want_cls {
            assert!((r.u30() as usize) < mths);
            let tc = r.u30();
            assert_eq!(tc, if i == 3 { 2 } else { 0 });
            for _ in 0..tc {
                assert!((r.u30() as usize) < mns);
                r.skip(4);
            }
        }
        assert_eq!(r.u30() as usize, want_cls);
        for i in 0..want_cls {
            assert!((r.u30() as usize) < mths && r.u30() == 1 && (r.u30() as usize) < mns);
            assert_eq!((r.u8(), r.u8(), r.u30() as usize), (4, 1, i));
        }
        assert_eq!(r.u30() as usize, mths);
        for i in 0..mths {
            assert_eq!(r.u30() as usize, i);
            let (ms, loc, is, maxs, n) = (r.u30(), r.u30(), r.u30(), r.u30(), r.u30() as usize);
            assert!(ms >= 1 && loc >= 1 && maxs > is && n > 0);
            r.skip(n);
            assert_eq!((r.u30(), r.u30()), (0, 0));
        }
        assert_eq!(r.1, t.len());
    }

    #[test]
    fn live_movie_exports_three_frame_sprites_and_valid_abc() {
        use super::super::super::{Glyph, playstation::tests::title_like};
        use larp_formats::gfx::{Change, Contour, Edge};

        let square = |_: char| {
            Some(Glyph {
                contours: vec![Contour {
                    start: [0.0, 0.0],
                    edges: [[0.0, 0.5], [0.5, 0.5], [0.5, 0.0], [0.0, 0.0]]
                        .map(Edge::Line)
                        .to_vec(),
                }],
                advance_ems: 0.6,
            })
        };
        let own = title_like();
        let keys = Style::KeyCaps.redraw(&own, &square).unwrap();
        let ps = Style::PlayStation.redraw(&own, &square).unwrap();

        let (combined, mask, count, skipped) =
            combine_movie(&own, Some(&keys), Some(&ps), Style::KeyCaps).unwrap();
        assert!(count >= 20, "expected >= 20 live icons, got {count}");
        assert_eq!(mask.count_ones() as usize, count);
        assert!(skipped.is_empty(), "unexpected skipped icons: {skipped:?}");

        let movie = Movie::parse(&combined).expect("a whole movie, its length in its header");
        let classes = movie.classes().unwrap();
        let sprites = movie.sprites().unwrap();
        for number in (0..u64::BITS).filter(|n| mask & (1 << n) != 0) {
            let live_name = [LIVE_PREFIX, number.to_string().as_bytes()].concat();
            let &(sprite_id, _) = classes
                .iter()
                .find(|(_, c)| *c == live_name.as_slice())
                .unwrap();
            let sprite = sprites.iter().find(|s| s.id == sprite_id).unwrap();
            let frames: Vec<u16> = sprite
                .placements
                .iter()
                .filter(|p| matches!(p.change, Change::Place(_)))
                .map(|p| p.frame)
                .collect();
            assert!(
                frames.contains(&0) && frames.contains(&1) && frames.contains(&2),
                "{live_name:?}"
            );
        }
        // The title's own classes are kept on the base look.
        for entry in Movie::parse(&keys).unwrap().classes().unwrap() {
            assert!(classes.contains(&entry));
        }
        // L0, L1, L2, LiveIcon + `count` icon subclasses.
        check_abc(movie.tag_body(82).unwrap(), 4 + count);

        for (style, expected) in [
            (Style::Xbox, LOOK_MARKERS[0]),
            (Style::KeyCaps, LOOK_MARKERS[1]),
            (Style::PlayStation, LOOK_MARKERS[2]),
        ] {
            assert_eq!(redirect_name_for(LOOK_PROBE, style, mask), Some(expected));
        }
        let exported = mask.trailing_zeros();
        let missing = (0..u64::BITS).find(|&n| mask & (1 << n) == 0).unwrap();
        assert_eq!(
            redirect_name_for(
                &[ICON_PREFIX, exported.to_string().as_bytes()].concat(),
                Style::Xbox,
                mask,
            ),
            Some(
                [LIVE_PREFIX, exported.to_string().as_bytes()]
                    .concat()
                    .as_slice()
            ),
        );
        assert_eq!(
            redirect_name_for(
                &[ICON_PREFIX, missing.to_string().as_bytes()].concat(),
                Style::Xbox,
                mask,
            ),
            None,
        );
        assert_eq!(
            redirect_name_for(b"platform_xbsx.input_icons.Main", Style::Xbox, mask),
            None
        );
        assert_eq!(
            redirect_name_for(b"rockstar.input_icons.InputIconV2", Style::Xbox, mask),
            None
        );
    }

    const TITLES_CLASS: usize = 0x7171;
    const OUR_CLASS: usize = 0x0042;
    static ALTERNATE_ANSWER: AtomicU8 = AtomicU8::new(0);
    static ASKED: std::sync::Mutex<Vec<Vec<u8>>> = std::sync::Mutex::new(Vec::new());

    fn as3_value(kind: u32, object: usize) -> [u32; 8] {
        let mut words = [0u32; 8];
        words[0] = kind;
        for (word, bytes) in words[VALUE_OBJ_OFFSET_WORDS..]
            .iter_mut()
            .zip(object.to_le_bytes().chunks(4))
        {
            *word = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        words
    }

    unsafe extern "system" fn stand_in(
        _vm: usize,
        _domain: usize,
        out: *mut u32,
        name: *const u8,
        len: u32,
    ) {
        // SAFETY: `name` is valid for `len` bytes for the duration of the lookup call.
        let name = unsafe { std::slice::from_raw_parts(name, len as usize) }.to_vec();
        let ours = LOOK_MARKERS.contains(&&*name);
        ASKED.lock().unwrap().push(name);
        let answer = match (ours, ALTERNATE_ANSWER.load(Ordering::Relaxed)) {
            (false, _) => as3_value(VALUE_OBJECT, TITLES_CLASS),
            (true, 0) => as3_value(VALUE_OBJECT, OUR_CLASS),
            (true, 1) => as3_value(VALUE_OBJECT, 0),
            (true, _) => as3_value(0, 0),
        };
        // SAFETY: test caller provides an 8-word output buffer.
        unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), out, answer.len()) };
    }

    #[test]
    fn a_lookup_of_ours_that_finds_no_class_falls_back_to_the_titles_name() {
        CLASS_LOOKUP.store(stand_in as *const () as usize, Ordering::Release);
        let object = |out: &[u32; 8]| {
            let mut ptr = [0u8; 8];
            for (dst, word) in ptr.chunks_mut(4).zip(&out[VALUE_OBJ_OFFSET_WORDS..]) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            usize::from_le_bytes(ptr)
        };
        for (answer, expected, calls) in [
            (0, OUR_CLASS, 1),
            (1, TITLES_CLASS, 2),
            (2, TITLES_CLASS, 2),
        ] {
            ALTERNATE_ANSWER.store(answer, Ordering::Relaxed);
            ASKED.lock().unwrap().clear();
            let mut out = [0u32; 8];
            // SAFETY: 8-word buffer and valid probe name bytes.
            unsafe {
                class_lookup_hook(
                    0,
                    0,
                    out.as_mut_ptr(),
                    LOOK_PROBE.as_ptr(),
                    LOOK_PROBE.len() as u32,
                )
            };
            let names = ASKED.lock().unwrap().clone();
            assert_eq!(names.len(), calls, "answer {answer}: {names:?}");
            assert!(LOOK_MARKERS.contains(&&*names[0]), "ours is asked first");
            if calls == 2 {
                assert_eq!(names[1], LOOK_PROBE, "then the title's own name");
            }
            assert_eq!(object(&out), expected, "answer {answer}");
        }
    }

    #[test]
    fn only_an_object_with_a_pointer_counts_as_a_found_class() {
        // SAFETY: null or 8-word AS3::Value buffers.
        unsafe {
            assert!(!holds_object(std::ptr::null()));
            assert!(holds_object(as3_value(VALUE_OBJECT, OUR_CLASS).as_ptr()));
            assert!(!holds_object(as3_value(VALUE_OBJECT, 0).as_ptr()));
            assert!(!holds_object(as3_value(0, OUR_CLASS).as_ptr()));
            assert!(!holds_object(as3_value(VALUE_OBJECT | 0x20, 0).as_ptr()));
        }
    }
}
