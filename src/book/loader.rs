//! App-lived 3-tier decode scheduler (`Current > Lookahead > Thumb`)
//! running page jobs and JXL decode tasks on one `rayon::ThreadPool`.

use std::collections::BTreeMap;
use std::collections::HashSet;
use std::fmt::Display;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use parking_lot::Mutex;
use rayon::ThreadPool;

use crate::book::order::Direction;
use crate::book::source::PreparedBook;
use crate::book::source::Source;
use crate::book::thumbs::ThumbHandle;
use crate::image::pixels::Image;

const DEFAULT_CPU_THREADS: usize = 2;
const BACKGROUND_DECODE_THREADS: usize = 1;
const MAX_POOL_THREADS: usize = 16;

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
    scheduler: Arc<Scheduler>,
    events: Receiver<PageEvent>,
}

impl DecodePool {
    pub fn new(
        max_texture_edge: u32,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> eros::Result<Self> {
        use rayon::ThreadPoolBuilder;

        use super::unwind;

        let cpu_threads = available_parallelism();
        let pool_threads = cpu_threads.get().clamp(1, MAX_POOL_THREADS);
        let pool = ThreadPoolBuilder::new()
            .num_threads(pool_threads)
            .thread_name(|index| format!("cy-worker-{index}"))
            .panic_handler(|payload| {
                tracing::warn!(
                    reason = %unwind::panic_message(payload.as_ref()),
                    "decode worker panicked"
                );
            })
            .build()?;
        let scheduler = Arc::new(Scheduler {
            pool,
            max_texture_edge,
            cpu_threads,
            wake,
            state: Mutex::new(SchedulerState {
                next_book_id: 0,
                book: None,
                running_jobs: 0,
                background_tasks: 0,
                stopped: false,
                idle_signal: None,
            }),
        });
        Ok(Self {
            scheduler,
            events: crossbeam_channel::never(),
        })
    }

    pub fn open_book(
        &mut self,
        prepared: PreparedBook,
        thumbs: Option<Arc<ThumbHandle>>,
        initial_plan: WorkPlan,
    ) -> Arc<Source> {
        let weak_scheduler = Arc::downgrade(&self.scheduler);
        let on_ready = Box::new(move || {
            if let Some(scheduler) = weak_scheduler.upgrade() {
                scheduler.pump();
            }
        });
        let source = Arc::new(prepared.start(Some(on_ready)));
        let (event_sender, event_receiver) =
            crossbeam_channel::unbounded();
        let thumbs_to_touch = thumbs
            .as_ref()
            .filter(|handle| handle.needs_touch())
            .cloned();
        let previous_book = {
            let mut state = self.scheduler.state.lock();
            if state.stopped {
                drop(state);
                source.cancel();
                return source;
            }
            let book_id = state.next_book_id;
            state.next_book_id = state.next_book_id.wrapping_add(1);
            let previous_book = state.book.replace(ActiveBook::new(
                book_id,
                Arc::clone(&source),
                thumbs,
                event_sender,
                initial_plan,
            ));
            drop(state);
            previous_book
        };
        self.events = event_receiver;
        if let Some(previous_book) = previous_book {
            previous_book.cancel_all();
            self.scheduler
                .spawn_background_task(move || drop(previous_book));
            self.scheduler.pool.spawn_broadcast(|context| {
                use rustfs_mimalloc::MiMalloc;

                MiMalloc::collect(true);
                if context.index() == 0 {
                    MiMalloc::arenas_purge();
                }
            });
        }
        if let Some(thumbs_to_touch) = thumbs_to_touch {
            self.scheduler.spawn_background_task(move || {
                thumbs_to_touch.touch_if_needed();
            });
        }
        self.scheduler.pump();
        source
    }

    pub fn set_work(&self, plan: WorkPlan) {
        tracing::debug!(
            current = plan.current.len(),
            lookahead = plan.lookahead.len(),
            has_thumb_anchor = plan.thumb_anchor.is_some(),
            "work plan"
        );
        {
            let mut state = self.scheduler.state.lock();
            if let Some(book) = &mut state.book {
                book.apply_work(plan);
            }
        }
        self.scheduler.pump();
    }

    pub fn drain(&self) -> impl Iterator<Item = PageEvent> + '_ {
        self.events.try_iter()
    }

    pub fn stop(&self) {
        self.scheduler.shutdown(false);
    }

    pub fn stop_and_join(&self) {
        self.scheduler.shutdown(true);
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

fn worker_count(cpu_threads: NonZeroUsize) -> NonZeroUsize {
    const CPU_THREADS_PER_WORKER: usize = 2;
    const MAX_DECODE_WORKERS: usize = 4;

    let workers = cpu_threads
        .get()
        .checked_div(CPU_THREADS_PER_WORKER)
        .unwrap_or(1)
        .clamp(1, MAX_DECODE_WORKERS);
    NonZeroUsize::new(workers).unwrap_or(NonZeroUsize::MIN)
}

fn decode_threads(
    cpu_threads: NonZeroUsize,
    concurrent_jobs: NonZeroUsize,
) -> usize {
    let active_workers = concurrent_jobs.min(worker_count(cpu_threads));
    cpu_threads
        .get()
        .checked_div(active_workers.get())
        .unwrap_or(1)
        .max(1)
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
    book_id: u64,
    source: Arc<Source>,
    thumbs: Option<Arc<ThumbHandle>>,
    events: Sender<PageEvent>,
    page: usize,
    tier: JobTier,
    threads: usize,
    requested_at: Instant,
    cancel: Arc<AtomicBool>,
}

struct SchedulerState {
    next_book_id: u64,
    book: Option<ActiveBook>,
    running_jobs: usize,
    background_tasks: usize,
    stopped: bool,
    idle_signal: Option<Sender<()>>,
}

impl SchedulerState {
    const fn is_idle(&self) -> bool {
        self.running_jobs == 0 && self.background_tasks == 0
    }

    fn active_book(&self, book_id: u64) -> Option<&ActiveBook> {
        (!self.stopped)
            .then_some(self.book.as_ref())
            .flatten()
            .filter(|book| book.id == book_id)
    }

    fn active_book_mut(
        &mut self,
        book_id: u64,
    ) -> Option<&mut ActiveBook> {
        (!self.stopped)
            .then_some(self.book.as_mut())
            .flatten()
            .filter(|book| book.id == book_id)
    }
}

struct ActiveBook {
    id: u64,
    source: Arc<Source>,
    thumbs: Option<Arc<ThumbHandle>>,
    events: Sender<PageEvent>,
    plan: WorkPlan,
    work_updated_at: Instant,
    /// Pages already handed over since they last entered the plan.
    served: HashSet<usize>,
    /// Pages whose first failure settled them for the session.
    failed: HashSet<usize>,
    in_flight: BTreeMap<usize, InFlight>,
}

impl ActiveBook {
    fn new(
        id: u64,
        source: Arc<Source>,
        thumbs: Option<Arc<ThumbHandle>>,
        events: Sender<PageEvent>,
        initial_plan: WorkPlan,
    ) -> Self {
        Self {
            id,
            source,
            thumbs,
            events,
            plan: initial_plan,
            work_updated_at: Instant::now(),
            served: HashSet::new(),
            failed: HashSet::new(),
            in_flight: BTreeMap::new(),
        }
    }

    fn is_unsettled(&self, page: usize) -> bool {
        !(self.served.contains(&page) || self.failed.contains(&page))
    }

    fn active_in_flight(&self) -> usize {
        self.in_flight
            .values()
            .filter(|job| job.is_active())
            .count()
    }

    fn active_plan_tier(&self) -> Option<JobTier> {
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
        } else if self.plan.thumb_anchor.is_some() && self.thumbs.is_some()
        {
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

    fn apply_work(&mut self, plan: WorkPlan) {
        self.work_updated_at = Instant::now();
        self.served.retain(|&page| plan.contains(page));
        self.plan = plan;
        let active_tier = self.active_plan_tier();
        for (&page, job) in &mut self.in_flight {
            match active_tier {
                Some(JobTier::Current) => {
                    if self.plan.current.contains(&page) {
                        job.tier = JobTier::Current;
                    } else {
                        job.cancel();
                    }
                }
                Some(JobTier::Lookahead) => {
                    if self.plan.lookahead.contains(&page) {
                        job.tier = JobTier::Lookahead;
                    } else {
                        job.cancel();
                    }
                }
                Some(JobTier::Thumb) => {
                    if job.tier != JobTier::Thumb {
                        job.cancel();
                    }
                }
                None => job.cancel(),
            }
        }
    }

    fn cancel_all(&self) {
        self.source.cancel();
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
            book_id: self.id,
            source: Arc::clone(&self.source),
            thumbs: self.thumbs.clone(),
            events: self.events.clone(),
            page,
            tier,
            threads,
            requested_at: self.work_updated_at,
            cancel,
        }
    }

    fn next_thumb_page(
        &self,
        thumbs: &ThumbHandle,
        anchor: usize,
        direction: Direction,
    ) -> Option<usize> {
        let page_count = self.source.names().count().get();
        let anchor = anchor.min(page_count - 1);
        let is_eligible = |&page: &usize| {
            !self.failed.contains(&page)
                && !self.in_flight.contains_key(&page)
                && !thumbs.has(page)
                && self.source.is_ready(page)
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
        cpu_threads: NonZeroUsize,
        running_jobs: usize,
    ) -> Option<PageJob> {
        if let Some(unsettled_current) = NonZeroUsize::new(
            self.plan
                .current
                .iter()
                .filter(|&&page| self.is_unsettled(page))
                .count(),
        ) {
            if let Some(&page) = self.plan.current.iter().find(|&&page| {
                self.is_unsettled(page)
                    && !self.in_flight.contains_key(&page)
                    && self.source.is_ready(page)
            }) {
                // Only allocate all CPU threads when no other decode job is running.
                const MIN_SHARED_JOBS: NonZeroUsize =
                    NonZeroUsize::MIN.saturating_add(1);

                let concurrent_jobs =
                    if self.in_flight.is_empty() && running_jobs == 0 {
                        unsettled_current
                    } else {
                        unsettled_current.max(MIN_SHARED_JOBS)
                    };
                return Some(self.launch(
                    page,
                    JobTier::Current,
                    decode_threads(cpu_threads, concurrent_jobs),
                ));
            }
            return None;
        }
        if self.has_active_tier(JobTier::Current) {
            return None;
        }

        if let Some(&page) = self.plan.lookahead.iter().find(|&&page| {
            self.is_unsettled(page)
                && !self.in_flight.contains_key(&page)
                && self.source.is_ready(page)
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
        let thumbs = self.thumbs.as_deref()?;
        let page = self.next_thumb_page(thumbs, anchor, direction)?;
        Some(self.launch(page, JobTier::Thumb, BACKGROUND_DECODE_THREADS))
    }
}

enum PublishDecision {
    Publish,
    Skip,
    Stale,
}

struct Scheduler {
    pool: ThreadPool,
    max_texture_edge: u32,
    cpu_threads: NonZeroUsize,
    wake: Arc<dyn Fn() + Send + Sync>,
    state: Mutex<SchedulerState>,
}

impl Scheduler {
    fn pump(self: &Arc<Self>) {
        // Allow newly prioritized work to launch while canceled jobs wind down.
        const RUNNING_JOB_CAP_MULTIPLIER: usize = 2;

        let max_workers = worker_count(self.cpu_threads).get();
        let max_running =
            max_workers.saturating_mul(RUNNING_JOB_CAP_MULTIPLIER);
        loop {
            let job = {
                let mut state = self.state.lock();
                if state.stopped || state.running_jobs >= max_running {
                    return;
                }
                let running_jobs = state.running_jobs;
                let Some(book) = &mut state.book else {
                    return;
                };
                if book.active_in_flight() >= max_workers {
                    return;
                }
                let Some(job) =
                    book.take_job(self.cpu_threads, running_jobs)
                else {
                    return;
                };
                state.running_jobs += 1;
                job
            };
            let scheduler = Arc::clone(self);
            self.pool.spawn(move || run_page_job(&scheduler, &job));
        }
    }

    fn spawn_background_task(
        self: &Arc<Self>,
        task: impl FnOnce() + Send + 'static,
    ) {
        {
            let mut state = self.state.lock();
            state.background_tasks =
                state.background_tasks.saturating_add(1);
        }
        let scheduler = Arc::clone(self);
        self.pool.spawn(move || {
            use std::mem::DropGuard;

            let _task_guard = DropGuard::new(scheduler, |scheduler| {
                scheduler.finish_background_task();
            });
            task();
        });
    }

    fn finish_background_task(&self) {
        let idle_signal = {
            let mut state = self.state.lock();
            state.background_tasks =
                state.background_tasks.saturating_sub(1);
            if state.is_idle() {
                state.idle_signal.take()
            } else {
                None
            }
        };
        drop(idle_signal);
    }

    fn finish_page_job(self: &Arc<Self>, book_id: u64, page: usize) {
        let idle_signal = {
            let mut state = self.state.lock();
            if let Some(book) = state.active_book_mut(book_id) {
                book.in_flight.remove(&page);
            }
            state.running_jobs = state.running_jobs.saturating_sub(1);
            if state.is_idle() {
                state.idle_signal.take()
            } else {
                None
            }
        };
        drop(idle_signal);
        self.pump();
    }

    fn shutdown(&self, wait_for_idle: bool) {
        let (previous_book, idle_receiver) = {
            let mut state = self.state.lock();
            state.stopped = true;
            let previous_book = state.book.take();
            let idle_receiver =
                (wait_for_idle && !state.is_idle()).then(|| {
                    let (idle_sender, idle_receiver) =
                        crossbeam_channel::bounded(0);
                    state.idle_signal = Some(idle_sender);
                    idle_receiver
                });
            drop(state);
            (previous_book, idle_receiver)
        };
        if let Some(previous_book) = &previous_book {
            previous_book.cancel_all();
        }
        if let Some(idle_receiver) = idle_receiver {
            let _idle = idle_receiver.recv();
        }
        // Drop after idle so this holds the last `Arc<ThumbHandle>` and flushes before return.
        drop(previous_book);
    }

    fn is_stale(&self, book_id: u64) -> bool {
        self.state.lock().active_book(book_id).is_none()
    }

    fn claim_publish(&self, book_id: u64, page: usize) -> PublishDecision {
        let mut state = self.state.lock();
        let decision = state.active_book_mut(book_id).map_or(
            PublishDecision::Stale,
            |book| {
                if book.plan.contains(page) && book.is_unsettled(page) {
                    book.served.insert(page);
                    PublishDecision::Publish
                } else {
                    PublishDecision::Skip
                }
            },
        );
        drop(state);
        decision
    }

    fn emit(&self, events: &Sender<PageEvent>, event: PageEvent) {
        if events.send(event).is_err() {
            return;
        }
        (self.wake)();
    }

    fn record_failure(&self, job: &PageJob, error: &dyn Display) {
        let should_emit = self
            .state
            .lock()
            .active_book_mut(job.book_id)
            .is_some_and(|book| book.failed.insert(job.page));
        if should_emit {
            self.emit(
                &job.events,
                PageEvent::Failed {
                    page: job.page,
                    fault: error.to_string(),
                },
            );
        }
    }
}

fn decode_page_source(
    scheduler: &Scheduler,
    job: &PageJob,
) -> Option<Image> {
    use super::unwind;
    use crate::image::decode::codec;
    use crate::image::decode::codec::Outcome;

    let page = job.page;
    let bytes = match job.source.bytes(page) {
        Ok(bytes) => bytes,
        Err(error) => {
            scheduler.record_failure(job, &error);
            return None;
        }
    };
    let Some(name) = job.source.name(page) else {
        scheduler.record_failure(job, &"no such page");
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
            scheduler.record_failure(job, &error);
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

fn run_page_job(scheduler: &Arc<Scheduler>, job: &PageJob) {
    use std::mem::DropGuard;

    use crate::image::resample;

    let _job_guard = DropGuard::new(
        (Arc::clone(scheduler), job.book_id, job.page),
        |(scheduler, book_id, page)| {
            scheduler.finish_page_job(book_id, page);
        },
    );
    tracing::debug!(
        page = job.page,
        tier = ?job.tier,
        threads = job.threads,
        waited = ?job.requested_at.elapsed(),
        "job"
    );
    let started = Instant::now();
    let Some(decoded) = decode_page_source(scheduler, job) else {
        return;
    };
    if scheduler.is_stale(job.book_id) {
        return;
    }
    let image = match resample::clamp_to_max_edge(
        decoded,
        scheduler.max_texture_edge,
    ) {
        Ok(image) => Arc::new(image),
        Err(fault) => {
            scheduler.record_failure(job, &fault);
            return;
        }
    };
    match scheduler.claim_publish(job.book_id, job.page) {
        PublishDecision::Stale => return,
        PublishDecision::Skip => {}
        PublishDecision::Publish => {
            tracing::debug!(
                page = job.page,
                width = image.width(),
                height = image.height(),
                animated = image.animated(),
                tier = ?job.tier,
                waited = ?job.requested_at.elapsed(),
                elapsed = ?started.elapsed(),
                "served"
            );
            scheduler.emit(
                &job.events,
                PageEvent::Ready {
                    page: job.page,
                    image: Arc::clone(&image),
                },
            );
        }
    }
    if let Some(thumbs) = &job.thumbs
        && !thumbs.has(job.page)
    {
        match resample::derive_thumb(&image) {
            Ok(thumb) => {
                let flush_due = thumbs.record(job.page, thumb);
                if flush_due {
                    let thumbs_to_flush = Arc::clone(thumbs);
                    scheduler.spawn_background_task(move || {
                        thumbs_to_flush.try_flush();
                    });
                }
            }
            Err(error) => {
                tracing::debug!(
                    page = job.page,
                    %error,
                    "thumb derive failed"
                );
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
        prepared: &PreparedBook,
    ) -> (TempDir, Arc<ThumbHandle>) {
        let cache_dir = TempDir::new().expect("cache dir");
        let store = ThumbStore::open_at(cache_dir.path()).expect("store");
        let thumbs = Arc::new(
            store
                .open_book(
                    prepared.thumb_key().expect("thumb key"),
                    prepared.names().len(),
                )
                .expect("book thumbs"),
        );
        (cache_dir, thumbs)
    }

    fn page_dir(count: usize, size: u32) -> (TempDir, PreparedBook) {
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
        let prepared =
            PreparedBook::open(dir.path()).expect("temp source prepares");
        (dir, prepared)
    }

    struct LoaderHarness {
        loader: DecodePool,
        seen: Mutex<Vec<PageEvent>>,
    }

    impl LoaderHarness {
        fn start(
            prepared: PreparedBook,
            thumbs: Option<Arc<ThumbHandle>>,
            plan: WorkPlan,
        ) -> Self {
            let mut loader = DecodePool::new(
                testkit::TEST_MAX_TEXTURE_EDGE,
                testkit::noop_wake(),
            )
            .expect("decode pool");
            loader.open_book(prepared, thumbs, plan);
            Self {
                loader,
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
        let prepared = PreparedBook::open(fixture).expect("7z prepares");
        let (_cache_dir, thumbs) = temp_thumbs(&prepared);
        let harness = LoaderHarness::start(
            prepared,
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
        let prepared =
            PreparedBook::open(dir.path()).expect("temp source prepares");
        let harness = LoaderHarness::start(
            prepared,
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

        let (_dir, prepared) = page_dir(1, UNSCALED_EDGE);
        let harness = LoaderHarness::start(
            prepared,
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
        let names = ["p000.png", "p001.png", "p002.png"]
            .into_iter()
            .map(String::from)
            .collect();
        let (release_sender, release_receiver) =
            crossbeam_channel::bounded(0);
        let prepared =
            PreparedBook::from_materializer(names, move |slots| {
                slots.fill(
                    0,
                    Ok(testkit::tiny_png(16, 16, [10, 20, 30, 255])
                        .into()),
                );
                let _released = release_receiver.recv();
                slots.fill(
                    1,
                    Ok(testkit::tiny_png(12, 12, [40, 50, 60, 255])
                        .into()),
                );
                Ok(())
            })
            .expect("test archive");
        let harness = LoaderHarness::start(
            prepared,
            None,
            WorkPlan {
                current: vec![1, 2, 0],
                ..WorkPlan::default()
            },
        );
        harness.ready("ready page 0 starved behind unready requests", 0);

        testkit::eventually("scheduler never settled idle", || {
            harness
                .loader
                .scheduler
                .state
                .lock()
                .is_idle()
                .then_some(())
        });
        release_sender.send(()).expect("release slot 1");
        harness.ready("worker never woke when requested slot filled", 1);
    }

    #[test]
    fn background_thumb_tier_records_thumbs_without_page_delivery() {
        let (_dir, prepared) = page_dir(3, UNSCALED_EDGE);
        let (_cache_dir, thumbs) = temp_thumbs(&prepared);
        let harness = LoaderHarness::start(
            prepared,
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
    fn fixed_pool_tiers_enforce_strict_priority_and_threads() {
        let (_dir, prepared) = page_dir(6, UNSCALED_EDGE);
        let source = Arc::new(prepared.start(None));
        let cache_dir = TempDir::new().expect("cache dir");
        let store = ThumbStore::open_at(cache_dir.path()).expect("store");
        let thumbs = Arc::new(
            store.open_book([7; 16], 6).expect("book thumbs"),
        );
        let (event_sender, _) = crossbeam_channel::unbounded();
        let cpu_threads = testkit::nz(12);
        let mut book = ActiveBook::new(
            0,
            source,
            Some(thumbs),
            event_sender,
            WorkPlan {
                current: vec![0],
                lookahead: vec![1, 2],
                thumb_anchor: Some((2, Direction::Forward)),
            },
        );

        let single_current_job =
            book.take_job(cpu_threads, 0).expect("single current job");
        assert_eq!(
            (
                single_current_job.page,
                single_current_job.tier,
                single_current_job.threads
            ),
            (0, JobTier::Current, 12)
        );
        assert!(
            book.take_job(cpu_threads, 1).is_none(),
            "lower tiers stay blocked while Tier 1 is in flight"
        );
        book.in_flight.remove(&0);
        book.served.insert(0);

        let first_lookahead =
            book.take_job(cpu_threads, 0).expect("lookahead job 1");
        let second_lookahead =
            book.take_job(cpu_threads, 1).expect("lookahead job 2");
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
            book.take_job(cpu_threads, 2).is_none(),
            "thumbs stay blocked while lookahead is active"
        );

        book.apply_work(WorkPlan {
            current: vec![5, 4],
            lookahead: vec![1, 2],
            thumb_anchor: Some((2, Direction::Forward)),
        });
        assert!(first_lookahead.cancel.load(Ordering::Relaxed));
        assert!(second_lookahead.cancel.load(Ordering::Relaxed));
        let first_current =
            book.take_job(cpu_threads, 2).expect("current pair job 1");
        let second_current =
            book.take_job(cpu_threads, 3).expect("current pair job 2");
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
        book.in_flight.remove(&1);
        book.in_flight.remove(&2);
        book.in_flight.remove(&5);
        book.in_flight.remove(&4);

        book.apply_work(WorkPlan {
            current: Vec::new(),
            lookahead: Vec::new(),
            thumb_anchor: Some((2, Direction::Forward)),
        });
        let thumb_job =
            book.take_job(cpu_threads, 0).expect("background thumb job");
        assert_eq!(
            (thumb_job.page, thumb_job.tier, thumb_job.threads),
            (3, JobTier::Thumb, BACKGROUND_DECODE_THREADS)
        );
        assert!(
            book.take_job(cpu_threads, 1).is_none(),
            "second worker stays idle while one background thumb is running"
        );

        // Jumping onto page 3 promotes the in-flight thumb job without canceling it.
        book.apply_work(WorkPlan {
            current: vec![3],
            lookahead: Vec::new(),
            thumb_anchor: None,
        });
        assert!(!thumb_job.cancel.load(Ordering::Relaxed));
        assert_eq!(
            book.in_flight.get(&3).map(|job| job.tier),
            Some(JobTier::Current)
        );
    }
}
