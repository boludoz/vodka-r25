//! `LARP_DEFER_LISTS=auto`: whether threads of ours translate the lists
//! written down, chosen by trying both while the title runs.
//!
//! Why: testers' A/Bs of the deferral (larpcity/larp#2837) split by machine.
//! Where cores sit idle (an 18-core Xeon, 12- and 16-core Ryzens under
//! Linux, X3D parts) our threads take the translation off the title's
//! render workers and frames are 12-24% shorter. Where the title already
//! keeps the cores busy (a 5700G, a 5900X under Windows with an RTX 4090),
//! our threads compete with the title's, the submission waits for a list a
//! descheduled thread of ours holds, and frames come long and short in turn.
//! Neither core counts nor cache sizes told the two apart beforehand; the
//! frames themselves do.
//!
//! How: the lists are always written down (`thin`); what changes is who
//! translates a chunk handed over. Deferring, threads of ours do; not, the
//! title's thread that recorded it does, at once, as before the deferral
//! (`Front::hand_over`). The switch takes effect at the next chunk, keeps
//! the chunks of a list in order (a list already with a thread of ours
//! stays with it) and needs no other change to a list.
//!
//! [`Adapt`] tries each way for a [`WINDOW`] in turn, [`PAIRS`] times, then
//! keeps the faster for [`HOLD`] and tries again ([`RETRY`] after a trial
//! that could compare too few pairs). A window is scored by its
//! mean frame time, plus half the mean change from one frame to the next
//! (uneven frames count against a way even when the mean is shorter), plus a
//! quarter of how far its longest frame lies above the mean (a way that
//! hitches loses though its mean is shorter: the window's longest of ~30-60
//! frames is its p97-p98). Only
//! neighbouring windows of a like load are compared (draws a frame within
//! [`LIKE_DRAWS`]), as the title's load moves with the camera. Deferring is
//! kept only if it wins by [`MARGIN`] in most pairs; a tie keeps the title's
//! threads, which costs less processor time.
//!
//! `LARP_THIN_THREADS=auto` uses the same paired windows to compare worker
//! counts while deferral is stable. A tie keeps the current count.

use std::time::{Duration, Instant};

/// How long each way is tried at a time.
pub(super) const WINDOW: Duration = Duration::from_millis(1000);
/// What of a window is not counted: lists recorded before the switch are
/// still being submitted.
const SETTLE: Duration = Duration::from_millis(200);
/// Windows of each way per trial.
pub(super) const PAIRS: usize = 6;
/// How long the better way is kept before the next trial.
pub(super) const HOLD: Duration = Duration::from_secs(60);
/// After a trial that could compare too few pairs (menus, a loading screen),
/// how long until the next: not [`HOLD`], which kept the title's threads for
/// the first ~33 s in the world after every start (JokieDev on #3863, -12%).
pub(super) const RETRY: Duration = Duration::from_secs(5);
/// Neighbouring windows are compared only if their draws a frame are within
/// this share of each other.
const LIKE_DRAWS: f64 = 0.20;
/// Below this many draws a frame (menus, loading screens) a window says
/// nothing about the world and is not counted.
const FEW_DRAWS: f64 = 500.0;
/// The share by which deferring must score better in a pair to count as a
/// win.
const MARGIN: f64 = 0.03;
/// The weight of the frame-to-frame change in a window's score.
const UNEVEN: f64 = 0.5;
/// The weight of the longest frame's distance above the mean.
const TAIL: f64 = 0.25;

/// A window's frames.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Window {
    frames: u32,
    /// Sum of the frame times, ms.
    ms: f64,
    /// Sum of the changes from one frame time to the next, ms.
    steps: f64,
    steps_n: u32,
    draws: f64,
    /// The longest frame, ms.
    worst: f64,
}

impl Window {
    fn add(&mut self, ms: f64, step: Option<f64>, draws: f64) {
        self.frames += 1;
        self.ms += ms;
        self.worst = self.worst.max(ms);
        self.draws += draws;
        if let Some(step) = step {
            self.steps += step;
            self.steps_n += 1;
        }
    }

    fn draws(&self) -> f64 {
        self.draws / f64::from(self.frames.max(1))
    }

    /// Mean frame time, plus [`UNEVEN`] times the mean change from one frame
    /// to the next, plus [`TAIL`] times the longest frame's distance above the
    /// mean, ms; `None` if the window says nothing.
    fn score(&self) -> Option<f64> {
        if self.frames < 3 || self.draws() < FEW_DRAWS {
            return None;
        }
        let mean = self.ms / f64::from(self.frames);
        let uneven = if self.steps_n > 0 { self.steps / f64::from(self.steps_n) } else { 0.0 };
        Some(mean + UNEVEN * uneven + TAIL * (self.worst - mean).max(0.0))
    }
}

/// What a trial found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Verdict {
    pub(super) defer: bool,
    /// Pairs compared, and of them those deferring won.
    pub(super) pairs: usize,
    pub(super) wins: usize,
    /// Median over the pairs of the score with our threads over the score
    /// without (below 1: deferring better).
    pub(super) ratio: f64,
}

/// Decides from pairs of (deferring, not) windows.
pub(super) fn verdict(pairs: &[(Window, Window)]) -> Verdict {
    let mut ratios: Vec<f64> = pairs
        .iter()
        .filter_map(|(on, off)| {
            let (a, b) = (on.score()?, off.score()?);
            let (da, db) = (on.draws(), off.draws());
            ((da - db).abs() <= LIKE_DRAWS * da.max(db)).then_some(a / b)
        })
        .collect();
    let wins = ratios.iter().filter(|&&r| r < 1.0 - MARGIN).count();
    ratios.sort_by(f64::total_cmp);
    let n = ratios.len();
    let ratio = if n == 0 { 1.0 } else if n % 2 == 1 { ratios[n / 2] } else { (ratios[n / 2 - 1] + ratios[n / 2]) / 2.0 };
    // Most pairs, and at least half the trial's (a trial of few usable
    // pairs keeps the title's threads).
    let defer = n * 2 >= PAIRS && wins * 2 > n && ratio < 1.0 - MARGIN;
    Verdict { defer, pairs: n, wins, ratio }
}

#[derive(Debug)]
enum Phase {
    /// The first window waits for its partner before scoring.
    Trying { since: Instant, defer: bool, window: Window, waiting: Option<Window>, pairs: Vec<(Window, Window)> },
    /// Keeping a way until `until`.
    Keeping { until: Instant },
}

/// The controller: told of each presented frame, says which way to
/// translate.
#[derive(Debug)]
pub(super) struct Adapt {
    defer: bool,
    alternate_order: bool,
    phase: Phase,
    last: Option<Instant>,
    last_ms: Option<f64>,
    drawn: Option<u64>,
}

impl Adapt {
    /// Starts trying at `now`, deferring first.
    pub(super) fn new(now: Instant) -> Self {
        Adapt {
            defer: true,
            alternate_order: false,
            phase: Phase::Trying { since: now, defer: true, window: Window::default(), waiting: None, pairs: Vec::new() },
            last: None,
            last_ms: None,
            drawn: None,
        }
    }

    /// Whether threads of ours translate now.
    pub(super) fn defer(&self) -> bool {
        self.defer
    }

    pub(super) fn steady_deferral(&self) -> bool {
        self.defer && matches!(self.phase, Phase::Keeping { .. })
    }

    /// A frame presented at `now`, with `drawn` draws counted so far. A
    /// verdict when a trial ends.
    pub(super) fn frame(&mut self, now: Instant, drawn: u64) -> Option<Verdict> {
        let ms = self.last.map(|l| now.saturating_duration_since(l).as_secs_f64() * 1000.0);
        let draws = self.drawn.map(|d| drawn.saturating_sub(d) as f64);
        let step = match (ms, self.last_ms) {
            (Some(a), Some(b)) => Some((a - b).abs()),
            _ => None,
        };
        self.last = Some(now);
        self.last_ms = ms;
        self.drawn = Some(drawn);
        match &mut self.phase {
            Phase::Keeping { until } => {
                if now >= *until {
                    self.defer = true;
                    self.phase = Phase::Trying {
                        since: now,
                        defer: true,
                        window: Window::default(),
                        waiting: None,
                        pairs: Vec::new(),
                    };
                }
                None
            }
            Phase::Trying { since, defer, window, waiting, pairs } => {
                let into = now.saturating_duration_since(*since);
                if let (Some(ms), Some(draws)) = (ms, draws)
                    && into >= SETTLE
                {
                    window.add(ms, step, draws);
                }
                if into < WINDOW {
                    return None;
                }
                let done = std::mem::take(window);
                if let Some(first) = waiting.take() {
                    pairs.push(if *defer { (done, first) } else { (first, done) });
                    if !self.alternate_order {
                        *defer = !*defer;
                    }
                } else {
                    *waiting = Some(done);
                    *defer = !*defer;
                }
                *since = now;
                self.defer = *defer;
                if pairs.len() < PAIRS {
                    return None;
                }
                let v = verdict(pairs);
                self.defer = v.defer;
                let next = if v.pairs * 2 < PAIRS { RETRY } else { HOLD };
                self.phase = Phase::Keeping { until: now + next };
                Some(v)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Pool {
    pub(super) size: usize,
    pub(super) auto: bool,
    pub(super) fast: bool,
}

impl Pool {
    pub(super) fn new(
        threads: Option<&str>,
        cores: Option<&str>,
        cpus: usize,
        frame_cpus: usize,
    ) -> Self {
        let threads = threads.map(str::trim).unwrap_or_default();
        let auto = threads.eq_ignore_ascii_case("auto");
        let fast = match cores.map(str::trim) {
            None => auto,
            Some(value) => matches!(value.to_ascii_lowercase().as_str(), "1" | "fast" | "pcores"),
        };
        let cpus = if auto && fast { frame_cpus } else { cpus };
        let size = if auto && cpus >= 4 {
            cpus.min(8) & !1
        } else {
            threads
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .unwrap_or_else(|| (cpus / 2).clamp(2, 8))
        };
        Self { size, auto, fast }
    }
}

/// Compare each alternative with the best count so far.
pub(super) struct Workers {
    best: usize,
    limit: usize,
    remaining: Vec<usize>,
    trial: Option<(usize, Adapt)>,
    until: Option<Instant>,
}

impl Workers {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            best: limit,
            limit,
            remaining: Vec::new(),
            trial: None,
            until: None,
        }
    }

    pub(super) fn frame(&mut self, now: Instant, drawn: u64, steady: bool) -> usize {
        if !steady {
            self.trial = None;
            self.remaining.clear();
            return self.best;
        }
        if self.until.is_some_and(|until| now < until) {
            return self.best;
        }
        if self.trial.is_none() {
            if self.remaining.is_empty() {
                self.remaining.extend(
                    [8, 6, 4]
                        .into_iter()
                        .filter(|&n| n <= self.limit && n != self.best),
                );
            }
            let Some(count) = self.remaining.pop() else {
                return self.best;
            };
            // Reverse every other pair so a rising draw count favors neither pool.
            self.trial = Some((
                count,
                Adapt {
                    alternate_order: true,
                    ..Adapt::new(now)
                },
            ));
        }
        let (count, trial) = self.trial.as_mut().unwrap();
        if let Some(v) = trial.frame(now, drawn) {
            if v.defer {
                self.best = *count;
            }
            self.trial = None;
            if v.pairs * 2 < PAIRS {
                self.remaining.clear();
                self.until = Some(now + RETRY);
            } else if self.remaining.is_empty() {
                self.until = Some(now + HOLD);
            }
            return self.best;
        }
        if trial.defer() { *count } else { self.best }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_workers_respect_placement_and_manual_counts() {
        let default = Pool::new(None, None, 12, 6);
        assert_eq!(default.size, 6);
        assert!(!default.auto && !default.fast);
        let fixed = Pool::new(Some(" 7 "), Some("fast"), 12, 6);
        assert_eq!(fixed.size, 7);
        assert!(!fixed.auto && fixed.fast);
        let auto = Pool::new(Some(" AUTO "), None, 20, 7);
        assert_eq!(auto.size, 6);
        assert!(auto.auto && auto.fast);
        let all = Pool::new(Some("auto"), Some("all"), 20, 6);
        assert_eq!(all.size, 8);
        assert!(all.auto && !all.fast);
        assert_eq!(Pool::new(Some("auto"), None, 12, 5).size, 4);
        assert_eq!(Pool::new(Some("auto"), None, 12, 2).size, 2);
    }

    #[test]
    fn worker_trials_reverse_the_order_of_successive_pairs() {
        let mut workers = Workers::new(8);
        let mut now = Instant::now();
        for expected in [4, 8, 8, 4, 4, 8] {
            assert_eq!(workers.frame(now, 0, true), expected);
            now += WINDOW;
        }
    }

    #[test]
    fn measured_intervals_select_each_count_and_hold_it() {
        for best in [4, 6, 8] {
            let mut workers = Workers::new(8);
            let start = Instant::now();
            let mut now = start;
            let mut drawn = 0;
            let mut active = workers.frame(now, drawn, true);
            let mut seen = [false; 3];
            while now < start + Duration::from_secs(26) {
                assert!(matches!(active, 4 | 6 | 8));
                seen[(active - 4) / 2] = true;
                now += Duration::from_millis(if active == best { 20 } else { 25 });
                drawn += 6_000;
                active = workers.frame(now, drawn, true);
            }
            assert_eq!(seen, [true; 3]);
            assert_eq!(active, best);
            assert_eq!(workers.frame(start + HOLD, drawn, true), best);
            assert_ne!(workers.frame(now + HOLD, drawn, true), best);
        }
    }

    #[test]
    fn small_improvements_do_not_change_the_count() {
        let mut workers = Workers::new(6);
        let mut now = Instant::now();
        let mut active = workers.frame(now, 0, true);
        for frame in 1..=700 {
            assert!(matches!(active, 4 | 6));
            now += Duration::from_micros(if active == 4 { 19_600 } else { 20_000 });
            active = workers.frame(now, frame * 6_000, true);
        }
        assert_eq!(active, 6);
    }

    #[test]
    fn deferral_trials_cancel_worker_comparisons_and_menus_retry() {
        let mut workers = Workers::new(8);
        let mut now = Instant::now();
        let mut deferral = Adapt::new(now);
        assert_eq!(workers.frame(now, 0, true), 4);
        assert_eq!(workers.frame(now, 0, deferral.steady_deferral()), 8);
        let mut drawn = 0;
        run(&mut deferral, &mut now, &mut drawn, 14.0, |defer, _| {
            (if defer { 20.0 } else { 25.0 }, 6_000)
        });
        assert_eq!(workers.frame(now, drawn, deferral.steady_deferral()), 4);
        for _ in 0..600 {
            now += Duration::from_millis(20);
            drawn += 10;
            workers.frame(now, drawn, true);
        }
        assert_eq!(workers.frame(now, drawn, true), 8);
        assert_eq!(workers.frame(now + RETRY, drawn, true), 4);
    }

    /// Frames of `ms` each (alternating `ms + jitter` and `ms - jitter`) with
    /// `draws` draws, deferring or not, for `secs` seconds from `at`.
    fn run(a: &mut Adapt, at: &mut Instant, drawn: &mut u64, secs: f64, frame: impl Fn(bool, u64) -> (f64, u64)) -> Vec<Verdict> {
        let end = *at + Duration::from_secs_f64(secs);
        let mut out = Vec::new();
        let mut n = 0;
        while *at < end {
            let (ms, draws) = frame(a.defer(), n);
            n += 1;
            *at += Duration::from_secs_f64(ms / 1000.0);
            *drawn += draws;
            out.extend(a.frame(*at, *drawn));
        }
        out
    }

    #[test]
    fn deferring_is_kept_where_it_makes_frames_shorter() {
        let (mut at, mut drawn) = (Instant::now(), 0);
        let mut a = Adapt::new(at);
        let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 25.0 } else { 33.0 }, 6000));
        assert_eq!(v.len(), 1, "{v:?}");
        assert!(v[0].defer, "{v:?}");
        assert_eq!(v[0].pairs, PAIRS);
        assert!(a.defer());
    }

    #[test]
    fn the_titles_threads_are_kept_where_deferring_is_slower() {
        let (mut at, mut drawn) = (Instant::now(), 0);
        let mut a = Adapt::new(at);
        let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 52.0 } else { 48.0 }, 11_700));
        assert_eq!(v.len(), 1, "{v:?}");
        assert!(!v[0].defer, "{v:?}");
        assert!(!a.defer());
    }

    #[test]
    fn a_shorter_mean_with_frames_long_and_short_in_turn_loses() {
        // The 5900X + RTX 4090 report: deferring a little shorter on average
        // but each frame 35 ms off the one before.
        let (mut at, mut drawn) = (Instant::now(), 0);
        let mut a = Adapt::new(at);
        let v = run(&mut a, &mut at, &mut drawn, 16.0, |defer, n| {
            if defer { (if n % 2 == 0 { 30.0 } else { 62.0 }, 12_000) } else { (47.0, 11_800) }
        });
        assert!(!v[0].defer, "{v:?}");
    }

    #[test]
    fn a_shorter_mean_with_a_hitch_every_second_loses() {
        // jfm1894 on #3863: a mean ~19% shorter, but one 80 ms frame in each
        // window; without the tail in the score deferring would win.
        let (mut at, mut drawn) = (Instant::now(), 0);
        let mut a = Adapt::new(at);
        let v = run(&mut a, &mut at, &mut drawn, 16.0, |defer, n| {
            if defer { (if n % 30 == 0 { 80.0 } else { 25.0 }, 6000) } else { (33.0, 6000) }
        });
        assert!(!v[0].defer, "{v:?}");
    }

    #[test]
    fn a_tie_keeps_the_titles_threads() {
        // At a frame-rate cap both ways give the same frames.
        let (mut at, mut drawn) = (Instant::now(), 0);
        let mut a = Adapt::new(at);
        let v = run(&mut a, &mut at, &mut drawn, 14.0, |_, _| (16.7, 7000));
        assert!(!v[0].defer, "{v:?}");
    }

    #[test]
    fn menus_and_loading_screens_decide_nothing() {
        let (mut at, mut drawn) = (Instant::now(), 0);
        let mut a = Adapt::new(at);
        let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 10.0 } else { 16.0 }, 120));
        assert_eq!(v[0].pairs, 0, "{v:?}");
        assert!(!v[0].defer);
    }

    #[test]
    fn a_trial_in_the_menus_is_retried_soon_not_held() {
        // JokieDev on #3863: the menus' trial (no usable pairs) held the
        // title's threads for HOLD, about 33 s into the world.
        let (mut at, mut drawn) = (Instant::now(), 0);
        let mut a = Adapt::new(at);
        let menus = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 10.0 } else { 16.0 }, 120));
        assert_eq!(menus[0].pairs, 0, "{menus:?}");
        // In the world, well inside HOLD: a real trial has decided already.
        let world = run(&mut a, &mut at, &mut drawn, 20.0, |defer, _| (if defer { 25.0 } else { 33.0 }, 6000));
        assert_eq!(world.len(), 1, "{world:?}");
        assert!(world[0].defer && world[0].pairs == PAIRS, "{world:?}");
        assert!(a.defer());
    }

    #[test]
    fn windows_of_unlike_load_are_not_compared() {
        let on = Window { frames: 40, ms: 40.0 * 25.0, steps: 0.0, steps_n: 39, draws: 40.0 * 4000.0, worst: 25.0 };
        let off = Window { frames: 30, ms: 30.0 * 33.0, steps: 0.0, steps_n: 29, draws: 30.0 * 9000.0, worst: 33.0 };
        let v = verdict(&[(on, off); PAIRS]);
        assert_eq!(v.pairs, 0);
        assert!(!v.defer);
    }

    #[test]
    fn the_way_is_kept_for_the_hold_then_tried_again() {
        let (mut at, mut drawn) = (Instant::now(), 0);
        let mut a = Adapt::new(at);
        let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 25.0 } else { 33.0 }, 6000));
        assert_eq!(v.len(), 1);
        // Kept: no trial (no switching) until the hold ends.
        let mut switched = false;
        let end = at + HOLD - Duration::from_secs(1);
        while at < end {
            at += Duration::from_millis(25);
            drawn += 6000;
            assert!(a.frame(at, drawn).is_none());
            switched |= !a.defer();
        }
        assert!(!switched);
        // Then tried again, and the second trial ends with a verdict too.
        let v = run(&mut a, &mut at, &mut drawn, 16.0, |defer, _| (if defer { 40.0 } else { 33.0 }, 6000));
        assert_eq!(v.len(), 1, "{v:?}");
        assert!(!v[0].defer);
    }
}
