//! In-process 3-tier decode pool (`Current > Lookahead > Thumb`).

use std::collections::BTreeMap;
use std::collections::HashSet;
use std::fmt::Display;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
use std::time::Instant;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use parking_lot::Condvar;
use parking_lot::Mutex;

use crate::book::catalog::Direction;
use crate::book::source::Source;
use crate::book::thumbs::ThumbHandle;
use crate::image::pixels::Image;

const DEFAULT_CPU_THREADS: usize = 2;
const BACKGROUND_DECODE_THREADS: usize = 1;

const THUMB_WARM_AHEAD_PAGES: usize = 256;
const THUMB_WARM_BEHIND_PAGES: usize = 32;

/// Three-tier demand plan passed from `Reading` to [`DecodePool`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkPlan {
    pub current: Vec<usize>,
    pub lookahead: Vec<usize>,
    pub thumb_anchor: Option<(usize, Direction)>,
}

impl WorkPlan {
    fn contains(&self, page: usize) -> bool {
        self.current.contains(&page) || self.lookahead.contains(&page)
    }
}

pub enum PageEvent {
    Ready { page: usize, image: Arc<Image> },
    Failed { page: usize, fault: String },
}

pub struct DecodePool {
    shared: Arc<Shared>,
    events: Receiver<PageEvent>,
    workers: Vec<JoinHandle<()>>,
}

impl DecodePool {
    pub fn start(
        source: Arc<Source>,
        thumbs: Option<Arc<ThumbHandle>>,
        max_texture_edge: u32,
        initial_plan: WorkPlan,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        use std::thread::Builder;

        let budget = ThreadBudget::for_cpus(available_parallelism());
        let worker_count = budget.worker_count();
        let (event_sender, events) = crossbeam_channel::unbounded();
        let on_ready_source = Arc::clone(&source);
        let shared = Arc::new(Shared {
            source,
            thumbs,
            max_texture_edge,
            budget,
            state: Mutex::new(BookState::new(initial_plan)),
            wake: Condvar::new(),
            events: event_sender,
            ui_wake: wake,
            remaining_workers: AtomicUsize::new(worker_count),
        });
        let weak = Arc::downgrade(&shared);
        on_ready_source.set_on_ready(Some(Arc::new(move || {
            if let Some(live) = weak.upgrade() {
                live.wake_all();
            }
        })));

        let mut workers = Vec::with_capacity(worker_count);
        for worker_index in 0..worker_count {
            let thread_shared = Arc::clone(&shared);
            match Builder::new()
                .name(format!("cy-worker-{worker_index}"))
                .spawn(move || worker_loop(&thread_shared))
            {
                Ok(handle) => workers.push(handle),
                Err(error) => {
                    tracing::warn!(
                        worker_index,
                        ?error,
                        "worker thread spawn failed"
                    );
                    shared.on_worker_exit();
                }
            }
        }
        Self {
            shared,
            events,
            workers,
        }
    }

    pub fn set_work(&self, plan: WorkPlan) {
        self.shared.apply_work(plan);
    }

    pub fn drain(&self) -> impl Iterator<Item = PageEvent> + '_ {
        self.events.try_iter()
    }

    pub fn stop(&self) {
        self.shared.source.cancel();
        self.shared.source.set_on_ready(None);
        self.shared.stop();
    }

    pub fn stop_and_join(&mut self) {
        self.stop();
        for handle in self.workers.drain(..) {
            if handle.join().is_err() {
                tracing::warn!("worker thread panicked");
            }
        }
    }
}

impl Drop for DecodePool {
    fn drop(&mut self) {
        self.stop();
    }
}

fn available_parallelism() -> NonZeroUsize {
    thread::available_parallelism()
        .ok()
        .or_else(|| NonZeroUsize::new(DEFAULT_CPU_THREADS))
        .unwrap_or(NonZeroUsize::MIN)
}

#[derive(Clone, Copy)]
struct ThreadBudget {
    cpu_threads: NonZeroUsize,
}

impl ThreadBudget {
    fn for_cpus(cpu_threads: NonZeroUsize) -> Self {
        Self { cpu_threads }
    }

    fn worker_count(self) -> usize {
        const CPU_THREADS_PER_WORKER: usize = 2;
        const MAX_DECODE_WORKERS: usize = 4;

        self.cpu_threads
            .get()
            .checked_div(CPU_THREADS_PER_WORKER)
            .unwrap_or(1)
            .clamp(1, MAX_DECODE_WORKERS)
    }

    fn threads_for(self, concurrent_jobs: usize) -> usize {
        let active_workers = concurrent_jobs.clamp(1, self.worker_count());
        self.cpu_threads
            .get()
            .checked_div(active_workers)
            .unwrap_or(1)
            .max(1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JobTier {
    Current,
    Lookahead,
    Thumb,
}

struct InFlight {
    tier: JobTier,
    cancel: Arc<AtomicBool>,
}

impl InFlight {
    fn is_active(&self) -> bool {
        !self.cancel.load(Ordering::Relaxed)
    }

    fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

struct PageJob {
    page: usize,
    tier: JobTier,
    threads: usize,
    requested_at: Instant,
    cancel: Arc<AtomicBool>,
}

impl PageJob {
    fn is_canceled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

struct BookState {
    plan: WorkPlan,
    work_updated_at: Instant,
    /// Pages already handed over since they last entered the plan.
    served: HashSet<usize>,
    /// Pages whose first failure settled them for the session.
    failed: HashSet<usize>,
    in_flight: BTreeMap<usize, InFlight>,
    stopped: bool,
}

impl BookState {
    fn new(initial_plan: WorkPlan) -> Self {
        Self {
            plan: initial_plan,
            work_updated_at: Instant::now(),
            served: HashSet::new(),
            failed: HashSet::new(),
            in_flight: BTreeMap::new(),
            stopped: false,
        }
    }

    fn is_unsettled(&self, page: usize) -> bool {
        !(self.served.contains(&page) || self.failed.contains(&page))
    }

    fn active_plan_tier(
        &self,
        thumbs: Option<&ThumbHandle>,
    ) -> Option<JobTier> {
        if self
            .plan
            .current
            .iter()
            .any(|&page| self.is_unsettled(page))
        {
            Some(JobTier::Current)
        } else if self
            .plan
            .lookahead
            .iter()
            .any(|&page| self.is_unsettled(page))
        {
            Some(JobTier::Lookahead)
        } else if self.plan.thumb_anchor.is_some() && thumbs.is_some() {
            Some(JobTier::Thumb)
        } else {
            None
        }
    }

    fn has_active_tier(&self, tier: JobTier) -> bool {
        self.in_flight
            .values()
            .any(|job| job.tier == tier && job.is_active())
    }

    fn claim_publish(&mut self, page: usize) -> bool {
        if self.stopped
            || !self.plan.contains(page)
            || !self.is_unsettled(page)
        {
            return false;
        }
        self.served.insert(page);
        true
    }

    fn apply_work(
        &mut self,
        plan: WorkPlan,
        thumbs: Option<&ThumbHandle>,
    ) {
        self.work_updated_at = Instant::now();
        self.served.retain(|&page| plan.contains(page));
        self.plan = plan;
        let active_tier = self.active_plan_tier(thumbs);
        for (&page, job) in &self.in_flight {
            let keep = match active_tier {
                Some(JobTier::Current) => {
                    self.plan.current.contains(&page)
                }
                Some(JobTier::Lookahead) => {
                    self.plan.lookahead.contains(&page)
                }
                Some(JobTier::Thumb) => job.tier == JobTier::Thumb,
                None => false,
            };
            if !keep {
                job.cancel();
            }
        }
    }

    fn stop(&mut self) {
        self.stopped = true;
        for job in self.in_flight.values() {
            job.cancel();
        }
    }

    fn launch(
        &mut self,
        page: usize,
        tier: JobTier,
        threads: usize,
    ) -> PageJob {
        let cancel = Arc::new(AtomicBool::new(false));
        self.in_flight.insert(
            page,
            InFlight {
                tier,
                cancel: Arc::clone(&cancel),
            },
        );
        PageJob {
            page,
            tier,
            threads,
            requested_at: self.work_updated_at,
            cancel,
        }
    }

    fn next_thumb_page(
        &self,
        source: &Source,
        thumbs: &ThumbHandle,
        anchor: usize,
        direction: Direction,
    ) -> Option<usize> {
        let page_count = source.names().count().get();
        let anchor = anchor.min(page_count - 1);
        let is_eligible = |&page: &usize| {
            !self.failed.contains(&page)
                && !self.in_flight.contains_key(&page)
                && !thumbs.has(page)
                && source.is_ready(page)
        };
        let forward = |span: usize| {
            anchor.saturating_add(1)
                ..=anchor.saturating_add(span).min(page_count - 1)
        };
        let backward =
            |span: usize| (anchor.saturating_sub(span)..anchor).rev();
        match direction {
            Direction::Forward => {
                forward(THUMB_WARM_AHEAD_PAGES).find(is_eligible).or_else(
                    || backward(THUMB_WARM_BEHIND_PAGES).find(is_eligible),
                )
            }
            Direction::Backward => {
                backward(THUMB_WARM_AHEAD_PAGES).find(is_eligible).or_else(
                    || forward(THUMB_WARM_BEHIND_PAGES).find(is_eligible),
                )
            }
        }
    }

    fn take_job(
        &mut self,
        source: &Source,
        thumbs: Option<&ThumbHandle>,
        budget: ThreadBudget,
    ) -> Option<PageJob> {
        let current_pages: Vec<usize> = self
            .plan
            .current
            .iter()
            .copied()
            .filter(|&page| self.is_unsettled(page))
            .collect();
        if let Some(&page) = current_pages.iter().find(|&&page| {
            !self.in_flight.contains_key(&page) && source.is_ready(page)
        }) {
            // Only allocate all CPU threads when no other decode worker is busy.
            const MIN_SHARED_JOBS: usize = 2;

            let concurrent_jobs = if self.in_flight.is_empty() {
                current_pages.len()
            } else {
                current_pages.len().max(MIN_SHARED_JOBS)
            };
            return Some(self.launch(
                page,
                JobTier::Current,
                budget.threads_for(concurrent_jobs),
            ));
        }
        if !current_pages.is_empty()
            || self.has_active_tier(JobTier::Current)
        {
            return None;
        }

        if let Some(&page) = self.plan.lookahead.iter().find(|&&page| {
            self.is_unsettled(page)
                && !self.in_flight.contains_key(&page)
                && source.is_ready(page)
        }) {
            return Some(self.launch(
                page,
                JobTier::Lookahead,
                BACKGROUND_DECODE_THREADS,
            ));
        }
        let lookahead_active = self
            .plan
            .lookahead
            .iter()
            .any(|&page| self.is_unsettled(page))
            || self.has_active_tier(JobTier::Lookahead);
        if lookahead_active {
            return None;
        }

        if self.has_active_tier(JobTier::Thumb) {
            return None;
        }
        let (anchor, direction) = self.plan.thumb_anchor?;
        let thumbs = thumbs?;
        let page =
            self.next_thumb_page(source, thumbs, anchor, direction)?;
        Some(self.launch(
            page,
            JobTier::Thumb,
            BACKGROUND_DECODE_THREADS,
        ))
    }
}

struct Shared {
    source: Arc<Source>,
    thumbs: Option<Arc<ThumbHandle>>,
    max_texture_edge: u32,
    budget: ThreadBudget,
    state: Mutex<BookState>,
    wake: Condvar,
    events: Sender<PageEvent>,
    ui_wake: Arc<dyn Fn() + Send + Sync>,
    remaining_workers: AtomicUsize,
}

impl Shared {
    fn finish_page_job(&self, page: usize) {
        self.state.lock().in_flight.remove(&page);
        self.wake.notify_all();
    }

    fn on_worker_exit(&self) {
        use rustfs_mimalloc::MiMalloc;

        if self.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            if let Some(thumbs) = &self.thumbs {
                thumbs.flush();
            }
            MiMalloc::collect(true);
            MiMalloc::arenas_purge();
        }
    }

    fn is_stopped(&self) -> bool {
        self.state.lock().stopped
    }

    fn stop(&self) {
        self.state.lock().stop();
        self.wake.notify_all();
    }

    fn wake_all(&self) {
        drop(self.state.lock());
        self.wake.notify_all();
    }

    fn apply_work(&self, plan: WorkPlan) {
        tracing::debug!(
            current = plan.current.len(),
            lookahead = plan.lookahead.len(),
            has_thumb_anchor = plan.thumb_anchor.is_some(),
            "work plan"
        );
        self.state.lock().apply_work(plan, self.thumbs.as_deref());
        self.wake.notify_all();
    }

    #[expect(
        clippy::significant_drop_tightening,
        reason = "condvar wait loop holds the mutex guard across iterations"
    )]
    fn next_job(&self) -> Option<PageJob> {
        let mut state = self.state.lock();
        loop {
            if state.stopped {
                return None;
            }
            if let Some(job) = state.take_job(
                &self.source,
                self.thumbs.as_deref(),
                self.budget,
            ) {
                return Some(job);
            }
            self.wake.wait(&mut state);
        }
    }

    fn emit(&self, event: PageEvent) {
        if self.events.send(event).is_err() {
            self.stop();
            return;
        }
        (self.ui_wake)();
    }

    fn record_failure(&self, page: usize, error: &dyn Display) {
        if self.state.lock().failed.insert(page) {
            self.emit(PageEvent::Failed {
                page,
                fault: error.to_string(),
            });
        }
    }
}

fn decode_page_source(shared: &Shared, job: &PageJob) -> Option<Image> {
    use super::unwind;
    use crate::image::decode::codec;
    use crate::image::decode::codec::Outcome;

    let page = job.page;
    let bytes = match shared.source.bytes(page) {
        Ok(bytes) => bytes,
        Err(error) => {
            shared.record_failure(page, &error);
            return None;
        }
    };
    let Some(name) = shared.source.name(page) else {
        shared.record_failure(page, &"no such page");
        return None;
    };
    let decode_started = Instant::now();
    let decoded = match unwind::catch_panic("decoder", || {
        codec::page(&bytes, name, job.threads, &job.cancel)
    }) {
        Ok(Outcome::Ready(decoded)) => decoded,
        Ok(Outcome::Canceled) => {
            tracing::debug!(
                page,
                tier = ?job.tier,
                threads = job.threads,
                elapsed = ?decode_started.elapsed(),
                "decode canceled"
            );
            return None;
        }
        Err(error) => {
            shared.record_failure(page, &error);
            return None;
        }
    };
    tracing::debug!(
        page,
        tier = ?job.tier,
        threads = job.threads,
        animated = decoded.animated(),
        elapsed = ?decode_started.elapsed(),
        "decoded"
    );
    Some(decoded)
}

fn record_missing_thumb(shared: &Shared, page: usize, image: &Image) {
    use crate::image::resample;

    let Some(thumbs) = &shared.thumbs else {
        return;
    };
    if thumbs.has(page) || shared.is_stopped() {
        return;
    }
    match resample::derive_thumb(image) {
        Ok(thumb) => thumbs.record(page, thumb),
        Err(error) => {
            tracing::debug!(page, %error, "thumb derive failed");
        }
    }
}

fn finish_decoded_page(
    shared: &Shared,
    page: usize,
    tier: JobTier,
    requested_at: Instant,
    decoded: Image,
    started: Instant,
) {
    use crate::image::resample;

    if shared.is_stopped() {
        return;
    }

    let image = match resample::clamp_to_max_edge(
        decoded,
        shared.max_texture_edge,
    ) {
        Ok(image) => Arc::new(image),
        Err(fault) => {
            shared.record_failure(page, &fault);
            return;
        }
    };

    if shared.state.lock().claim_publish(page) {
        tracing::debug!(
            page,
            width = image.width(),
            height = image.height(),
            animated = image.animated(),
            ?tier,
            waited = ?requested_at.elapsed(),
            elapsed = ?started.elapsed(),
            "served"
        );
        shared.emit(PageEvent::Ready {
            page,
            image: Arc::clone(&image),
        });
    }
    record_missing_thumb(shared, page, &image);
}

fn worker_loop(shared: &Shared) {
    use std::mem::DropGuard;

    let _exit_guard = DropGuard::new((), |()| shared.on_worker_exit());
    while let Some(job) = shared.next_job() {
        let _job_guard =
            DropGuard::new(job.page, |page| shared.finish_page_job(page));
        tracing::debug!(
            page = job.page,
            tier = ?job.tier,
            threads = job.threads,
            waited = ?job.requested_at.elapsed(),
            "job"
        );
        let started = Instant::now();
        if let Some(decoded) = decode_page_source(shared, &job) {
            finish_decoded_page(
                shared,
                job.page,
                job.tier,
                job.requested_at,
                decoded,
                started,
            );
            if !job.is_canceled()
                && job.tier != JobTier::Current
                && let Some(thumbs) = &shared.thumbs
            {
                thumbs.flush_if_due();
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::TempDir;

    use super::*;
    use crate::book::thumbs::ThumbStore;
    use crate::testkit;

    const SEVENZ_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/two_pages.7z"
    );
    const UNSCALED_EDGE: u32 = 16;

    fn temp_thumbs(
        path: &Path,
        source: &Source,
    ) -> (TempDir, Arc<ThumbHandle>) {
        let cache_dir = TempDir::new().expect("cache dir");
        let store = ThumbStore::open_at(cache_dir.path()).expect("store");
        let thumbs = Arc::new(
            store
                .open_book(path, source.is_archive(), source.names())
                .expect("book thumbs"),
        );
        (cache_dir, thumbs)
    }

    fn page_dir(count: usize, size: u32) -> (TempDir, Arc<Source>) {
        let dir = TempDir::new().expect("create temp dir");
        for page in 0..count {
            let shade = u8::try_from(page % 256).expect("shade fits");
            let tint = u8::try_from(page >> 8).expect("tint fits");
            fs::write(
                dir.path().join(format!("p{page:04}.png")),
                testkit::tiny_png(size, size, [shade, tint, 90, 255]),
            )
            .expect("write page");
        }
        let source =
            Arc::new(Source::open(dir.path()).expect("temp source opens"));
        (dir, source)
    }

    struct LoaderHarness {
        loader: DecodePool,
        seen: Mutex<Vec<PageEvent>>,
    }

    impl LoaderHarness {
        fn start(
            source: Arc<Source>,
            thumbs: Option<Arc<ThumbHandle>>,
            plan: WorkPlan,
        ) -> Self {
            Self {
                loader: DecodePool::start(
                    source,
                    thumbs,
                    testkit::TEST_MAX_TEXTURE_EDGE,
                    plan,
                    testkit::noop_wake(),
                ),
                seen: Mutex::new(Vec::new()),
            }
        }

        fn drain(&self) {
            let mut seen = self.seen.lock();
            seen.extend(self.loader.drain());
        }

        fn ready(&self, what: &str, want: usize) -> Arc<Image> {
            testkit::eventually(what, || {
                self.drain();
                self.seen.lock().iter().find_map(|event| match event {
                    PageEvent::Ready { page, image } if *page == want => {
                        Some(Arc::clone(image))
                    }
                    PageEvent::Ready { .. } | PageEvent::Failed { .. } => {
                        None
                    }
                })
            })
        }

        fn failure(&self, page: usize) {
            testkit::eventually("page never failed", || {
                self.drain();
                self.seen.lock().iter().find_map(|event| match event {
                    PageEvent::Failed { page: failed, .. }
                        if *failed == page =>
                    {
                        Some(())
                    }
                    PageEvent::Ready { .. } | PageEvent::Failed { .. } => {
                        None
                    }
                })
            });
        }

        fn delivered(&self, page: usize) -> usize {
            self.drain();
            self.seen
                .lock()
                .iter()
                .filter(|event| {
                    matches!(
                        event,
                        PageEvent::Ready { page: delivered, .. }
                            if *delivered == page
                    )
                })
                .count()
        }

        fn failures(&self, page: usize) -> usize {
            self.drain();
            self.seen
                .lock()
                .iter()
                .filter(|event| {
                    matches!(
                        event,
                        PageEvent::Failed { page: failed, .. }
                            if *failed == page
                    )
                })
                .count()
        }
    }

    impl Drop for LoaderHarness {
        fn drop(&mut self) {
            self.loader.stop_and_join();
        }
    }

    #[test]
    fn an_archive_serves_page_and_records_thumb() {
        let fixture = Path::new(SEVENZ_FIXTURE);
        let source = Arc::new(Source::open(fixture).expect("7z opens"));
        let (_cache_dir, thumbs) = temp_thumbs(fixture, &source);
        let harness = LoaderHarness::start(
            Arc::clone(&source),
            Some(Arc::clone(&thumbs)),
            WorkPlan {
                current: vec![0],
                ..WorkPlan::default()
            },
        );

        let image = harness.ready("the archive page never served", 0);
        assert_eq!((image.width(), image.height()), (40, 30));
        let thumb =
            testkit::eventually("thumb never recorded", || thumbs.load(0));
        assert_eq!(thumb.dims, (40, 30));
    }

    #[test]
    fn a_failed_page_notifies_once_and_plan_advances() {
        let dir = TempDir::new().expect("create temp dir");
        fs::write(dir.path().join("p000.png"), b"not a png at all")
            .expect("write corrupt page");
        for page in 1..5_u8 {
            fs::write(
                dir.path().join(format!("p{page:03}.png")),
                testkit::tiny_png(
                    UNSCALED_EDGE,
                    UNSCALED_EDGE,
                    [page, 20, 30, 255],
                ),
            )
            .expect("write page");
        }
        let source =
            Arc::new(Source::open(dir.path()).expect("temp source opens"));
        let harness = LoaderHarness::start(
            Arc::clone(&source),
            None,
            WorkPlan {
                current: (0..5).collect(),
                ..WorkPlan::default()
            },
        );
        harness.failure(0);
        harness.ready("the failure stalled remaining items", 4);
        assert_eq!(
            harness.failures(0),
            1,
            "the failure was announced more than once"
        );
    }

    #[test]
    fn a_page_leaving_plan_is_served_again_when_readded() {
        use std::time::Duration;

        const REDUNDANT_DELIVERY_WAIT: Duration =
            Duration::from_millis(50);

        let (_dir, source) = page_dir(1, UNSCALED_EDGE);
        let harness = LoaderHarness::start(
            Arc::clone(&source),
            None,
            WorkPlan {
                current: vec![0],
                ..WorkPlan::default()
            },
        );

        harness.ready("page never delivered", 0);
        harness.loader.set_work(WorkPlan {
            current: vec![0],
            ..WorkPlan::default()
        });
        thread::sleep(REDUNDANT_DELIVERY_WAIT);
        assert_eq!(
            harness.delivered(0),
            1,
            "unchanged work fetched twice"
        );
        harness.loader.set_work(WorkPlan::default());
        harness.loader.set_work(WorkPlan {
            current: vec![0],
            ..WorkPlan::default()
        });
        testkit::eventually("re-added page never served", || {
            (harness.delivered(0) >= 2).then_some(())
        });
    }

    #[test]
    fn unready_archive_slots_do_not_starve_and_wake_when_filled() {
        use std::time::Duration;

        const WORKER_PARK_SETTLE: Duration = Duration::from_millis(20);

        let names = ["p000.png", "p001.png", "p002.png"]
            .into_iter()
            .map(String::from)
            .collect();
        let (source, slots) =
            Source::from_test_slots(names).expect("test archive");
        let source = Arc::new(source);
        slots.fill(0, testkit::tiny_png(16, 16, [10, 20, 30, 255]));

        let harness = LoaderHarness::start(
            Arc::clone(&source),
            None,
            WorkPlan {
                current: vec![1, 2, 0],
                ..WorkPlan::default()
            },
        );
        harness.ready("ready page 0 starved behind unready requests", 0);

        thread::sleep(WORKER_PARK_SETTLE);
        slots.fill(1, testkit::tiny_png(12, 12, [40, 50, 60, 255]));
        harness.ready("worker never woke when requested slot filled", 1);
    }

    #[test]
    fn background_thumb_tier_records_thumbs_without_page_delivery() {
        let (dir, source) = page_dir(3, UNSCALED_EDGE);
        let (_cache_dir, thumbs) = temp_thumbs(dir.path(), &source);
        let harness = LoaderHarness::start(
            Arc::clone(&source),
            Some(Arc::clone(&thumbs)),
            WorkPlan {
                current: Vec::new(),
                lookahead: Vec::new(),
                thumb_anchor: Some((0, Direction::Forward)),
            },
        );
        for page in 1..3 {
            testkit::eventually("background thumb never recorded", || {
                thumbs.load(page)
            });
            assert_eq!(
                harness.delivered(page),
                0,
                "background thumb tier must not deliver page images"
            );
        }
    }

    #[test]
    fn thread_budget_scales_workers_and_threads() {
        for (
            cpus,
            expected_workers,
            threads_0,
            threads_1,
            threads_2,
            threads_8,
        ) in [
            (1, 1, 1, 1, 1, 1),
            (2, 1, 2, 2, 2, 2),
            (3, 1, 3, 3, 3, 3),
            (4, 2, 4, 4, 2, 2),
            (8, 4, 8, 8, 4, 2),
            (12, 4, 12, 12, 6, 3),
            (64, 4, 64, 64, 32, 16),
        ] {
            let budget = ThreadBudget::for_cpus(testkit::nz(cpus));
            assert_eq!(budget.worker_count(), expected_workers, "{cpus}");
            assert_eq!(budget.threads_for(0), threads_0, "{cpus} j0");
            assert_eq!(budget.threads_for(1), threads_1, "{cpus} j1");
            assert_eq!(budget.threads_for(2), threads_2, "{cpus} j2");
            assert_eq!(budget.threads_for(8), threads_8, "{cpus} j8");
        }
    }

    #[test]
    fn fixed_pool_tiers_enforce_strict_priority_and_threads() {
        let names =
            (0..6).map(|index| format!("{index:03}.png")).collect();
        let (source, slots) =
            Source::from_test_slots(names).expect("test archive");
        for index in 0..6 {
            slots.fill(index, []);
        }
        let source = Arc::new(source);
        let cache_dir = TempDir::new().expect("cache dir");
        let store = ThumbStore::open_at(cache_dir.path()).expect("store");
        let thumbs = Arc::new(
            store.open_book_with_key([7; 16], 6).expect("book thumbs"),
        );
        let (event_sender, _) = crossbeam_channel::unbounded();
        let budget = ThreadBudget::for_cpus(testkit::nz(12));
        let shared = Shared {
            source: Arc::clone(&source),
            thumbs: Some(Arc::clone(&thumbs)),
            max_texture_edge: testkit::TEST_MAX_TEXTURE_EDGE,
            budget,
            state: Mutex::new(BookState::new(WorkPlan {
                current: vec![0],
                lookahead: vec![1, 2],
                thumb_anchor: Some((2, Direction::Forward)),
            })),
            wake: Condvar::new(),
            events: event_sender,
            ui_wake: testkit::noop_wake(),
            remaining_workers: AtomicUsize::new(budget.worker_count()),
        };

        let single_current_job = shared
            .state
            .lock()
            .take_job(&source, Some(&thumbs), budget)
            .expect("single current job");
        assert_eq!(
            (
                single_current_job.page,
                single_current_job.tier,
                single_current_job.threads
            ),
            (0, JobTier::Current, 12)
        );
        assert!(
            shared
                .state
                .lock()
                .take_job(&source, Some(&thumbs), budget)
                .is_none(),
            "lower tiers stay blocked while Tier 1 is in flight"
        );
        shared.finish_page_job(0);
        shared.state.lock().served.insert(0);

        let first_lookahead = shared
            .state
            .lock()
            .take_job(&source, Some(&thumbs), budget)
            .expect("lookahead job 1");
        let second_lookahead = shared
            .state
            .lock()
            .take_job(&source, Some(&thumbs), budget)
            .expect("lookahead job 2");
        assert_eq!(
            (
                first_lookahead.page,
                first_lookahead.tier,
                first_lookahead.threads
            ),
            (1, JobTier::Lookahead, BACKGROUND_DECODE_THREADS)
        );
        assert_eq!(
            (
                second_lookahead.page,
                second_lookahead.tier,
                second_lookahead.threads
            ),
            (2, JobTier::Lookahead, BACKGROUND_DECODE_THREADS)
        );
        assert!(
            shared
                .state
                .lock()
                .take_job(&source, Some(&thumbs), budget)
                .is_none(),
            "thumbs stay blocked while lookahead is active"
        );

        shared.apply_work(WorkPlan {
            current: vec![5, 4],
            lookahead: vec![1, 2],
            thumb_anchor: Some((2, Direction::Forward)),
        });
        assert!(first_lookahead.is_canceled());
        assert!(second_lookahead.is_canceled());
        let first_current = shared
            .state
            .lock()
            .take_job(&source, Some(&thumbs), budget)
            .expect("current pair job 1");
        let second_current = shared
            .state
            .lock()
            .take_job(&source, Some(&thumbs), budget)
            .expect("current pair job 2");
        assert_eq!(
            (
                first_current.page,
                first_current.tier,
                first_current.threads
            ),
            (5, JobTier::Current, 6)
        );
        assert_eq!(
            (
                second_current.page,
                second_current.tier,
                second_current.threads
            ),
            (4, JobTier::Current, 6)
        );
        shared.finish_page_job(1);
        shared.finish_page_job(2);
        shared.finish_page_job(5);
        shared.finish_page_job(4);

        shared.apply_work(WorkPlan {
            current: Vec::new(),
            lookahead: Vec::new(),
            thumb_anchor: Some((2, Direction::Forward)),
        });
        let thumb_job = shared
            .state
            .lock()
            .take_job(&source, Some(&thumbs), budget)
            .expect("background thumb job");
        assert_eq!(
            (thumb_job.page, thumb_job.tier, thumb_job.threads),
            (3, JobTier::Thumb, BACKGROUND_DECODE_THREADS)
        );
        assert!(
            shared
                .state
                .lock()
                .take_job(&source, Some(&thumbs), budget)
                .is_none(),
            "second worker stays idle while one background thumb is running"
        );

        // Jumping onto page 3 promotes the in-flight thumb job without canceling it.
        shared.apply_work(WorkPlan {
            current: vec![3],
            lookahead: Vec::new(),
            thumb_anchor: None,
        });
        assert!(!thumb_job.is_canceled());
    }
}
