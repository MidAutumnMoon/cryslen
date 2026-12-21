//! Self-paced animated frame playback feeding `Role::Fit` via a 1-frame mailbox.

use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

use parking_lot::Condvar;
use parking_lot::Mutex;

use crate::book::source::Source;
use crate::image::pixels::Image;
use crate::image::pixels::ImageLimits;

/// Browser convention treats `<= 10ms` delays as 100ms while preserving 60fps (`16ms`).
const SHORT_FRAME_DELAY_MAX: Duration = Duration::from_millis(10);
const FALLBACK_FRAME_DELAY: Duration = Duration::from_millis(100);

fn frame_delay(delay: Duration) -> Duration {
    if delay <= SHORT_FRAME_DELAY_MAX {
        FALLBACK_FRAME_DELAY
    } else {
        delay
    }
}

fn next_due(due: Instant, now: Instant, delay: Duration) -> Instant {
    let next = due + delay;
    if now >= next { now + delay } else { next }
}

struct MailboxState {
    frame: Option<Image>,
    stopped: bool,
}

struct Mailbox {
    state: Mutex<MailboxState>,
    condvar: Condvar,
}

impl Mailbox {
    fn new() -> Self {
        Self {
            state: Mutex::new(MailboxState {
                frame: None,
                stopped: false,
            }),
            condvar: Condvar::new(),
        }
    }

    fn stop(&self) {
        self.state.lock().stopped = true;
        self.condvar.notify_all();
    }

    fn take(&self) -> Option<Image> {
        let frame = self.state.lock().frame.take();
        if frame.is_some() {
            self.condvar.notify_one();
        }
        frame
    }

    fn publish_at(&self, frame: Image, due: Instant) -> bool {
        let mut state = self.state.lock();
        while !state.stopped && Instant::now() < due {
            self.condvar.wait_until(&mut state, due);
        }
        while !state.stopped && state.frame.is_some() {
            self.condvar.wait(&mut state);
        }
        if state.stopped {
            return false;
        }
        state.frame = Some(frame);
        true
    }
}

struct SeatPlayer {
    page: usize,
    mailbox: Arc<Mailbox>,
    worker: Option<JoinHandle<()>>,
}

impl SeatPlayer {
    fn start(
        page: usize,
        source: Arc<Source>,
        limits: ImageLimits,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        use std::thread::Builder;

        let mailbox = Arc::new(Mailbox::new());
        let worker_mailbox = Arc::clone(&mailbox);
        let worker = Builder::new()
            .name(String::from("cy-anim"))
            .spawn(move || {
                run_worker(page, &source, limits, &worker_mailbox, &*wake);
            })
            .inspect_err(|error| {
                tracing::warn!(page, %error, "could not spawn playback worker");
            })
            .ok();
        Self {
            page,
            mailbox,
            worker,
        }
    }
}

impl Drop for SeatPlayer {
    fn drop(&mut self) {
        self.mailbox.stop();
    }
}

pub struct Playback {
    seats: [Option<SeatPlayer>; 2],
    ready_for_next_frame: bool,
}

impl Default for Playback {
    fn default() -> Self {
        Self {
            seats: [None, None],
            ready_for_next_frame: true,
        }
    }
}

impl Playback {
    /// Sync active workers to `targets` and upload at most one ready frame
    /// per seat when the previous frame has been presented.
    pub fn step(
        &mut self,
        targets: [Option<usize>; 2],
        source: &Arc<Source>,
        limits: ImageLimits,
        wake: &Arc<dyn Fn() + Send + Sync>,
        mut upload: impl FnMut(usize, &Image),
    ) -> bool {
        let mut next_seats: [Option<SeatPlayer>; 2] = [None, None];
        let mut added_any = false;
        for (target_page, next_slot) in
            targets.into_iter().zip(&mut next_seats)
        {
            let Some(page) = target_page else {
                continue;
            };
            if let Some(existing_seat) =
                self.seats.iter_mut().find_map(|seat_slot| {
                    seat_slot.take_if(|seat| seat.page == page)
                })
            {
                *next_slot = Some(existing_seat);
                continue;
            }
            tracing::debug!(page, "playback start");
            *next_slot = Some(SeatPlayer::start(
                page,
                Arc::clone(source),
                limits,
                Arc::clone(wake),
            ));
            added_any = true;
        }
        let removed_any = self.seats.iter().any(Option::is_some);
        self.seats = next_seats;
        if added_any || removed_any {
            self.ready_for_next_frame = true;
        }
        if !self.ready_for_next_frame {
            return false;
        }

        let mut uploaded_any = false;
        for seat in self.seats.iter().flatten() {
            if let Some(image) = seat.mailbox.take() {
                upload(seat.page, &image);
                uploaded_any = true;
            }
        }
        if uploaded_any {
            self.ready_for_next_frame = false;
        }
        uploaded_any
    }

    pub fn on_frame_presented(&mut self) {
        self.ready_for_next_frame = true;
    }

    pub fn stop_and_join(&mut self) {
        for seat in self.seats.iter().flatten() {
            seat.mailbox.stop();
        }
        for seat in self.seats.iter_mut().flatten() {
            if let Some(handle) = seat.worker.take()
                && handle.join().is_err()
            {
                tracing::warn!(
                    page = seat.page,
                    "playback worker panicked"
                );
            }
        }
        self.seats = [None, None];
    }
}

fn run_worker(
    page: usize,
    source: &Source,
    limits: ImageLimits,
    mailbox: &Mailbox,
    wake: &dyn Fn(),
) {
    use crate::book::source;
    use crate::image::decode::codec;
    use crate::image::pixels::TargetRole;
    use crate::image::resample;

    const PLAYBACK_RESAMPLE_THREADS: usize = 1;

    let bytes = match source.bytes(page) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!(page, %error, "playback source read failed");
            return;
        }
    };
    let Some(page_name) = source.name(page) else {
        tracing::warn!(page, "playback page missing name");
        return;
    };

    let mut due = Instant::now();
    let result = source::catch_panic("playback", || {
        codec::play(&bytes, page_name, &mut |raw_image, raw_delay| {
            let delay = frame_delay(raw_delay);
            let fit_image = match resample::derive(
                &raw_image,
                TargetRole::Fit,
                limits,
                PLAYBACK_RESAMPLE_THREADS,
            ) {
                Ok(fit_image) => fit_image,
                Err(fault) => {
                    tracing::warn!(
                        page,
                        %fault,
                        "playback frame exceeds texture limit"
                    );
                    return false;
                }
            };
            if !mailbox.publish_at(fit_image.into_owned(), due) {
                return false;
            }
            due = next_due(due, Instant::now(), delay);
            wake();
            true
        })
    });
    if let Err(error) = result {
        tracing::warn!(page, %error, "playback failed");
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use std::fs;

    use image::codecs::gif::Repeat;
    use tempfile::TempDir;

    use super::*;
    use crate::testkit;

    #[test]
    fn frame_delay_clamps_short_delays_and_keeps_60fps() {
        for (input_ms, expected_ms) in [
            (0, 100),
            (10, 100),
            (11, 11),
            (16, 16),
            (20, 20),
            (100, 100),
        ] {
            assert_eq!(
                frame_delay(Duration::from_millis(input_ms)),
                Duration::from_millis(expected_ms),
                "input {input_ms}ms"
            );
        }
    }

    #[test]
    fn next_due_preserves_cadence_and_gives_full_delay_after_stall() {
        let due = Instant::now();
        let delay = Duration::from_millis(50);
        // Normal post-`wait_until` wakeup with minor OS scheduler slack.
        assert_eq!(
            next_due(due, due + Duration::from_millis(1), delay),
            due + delay
        );
        // Full-frame stall or suspend re-anchors to `now + delay`.
        let at_deadline = due + delay;
        assert_eq!(next_due(due, at_deadline, delay), at_deadline + delay);
        let late = due + Duration::from_secs(2);
        assert_eq!(next_due(due, late, delay), late + delay);
    }

    #[test]
    fn playback_gates_frames_loops_gif_and_finishes_still_png() {
        let colors =
            [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        let dir = TempDir::new().expect("temp dir");
        fs::write(
            dir.path().join("000.gif"),
            testkit::tiny_animated_gif(
                8,
                8,
                &colors,
                20,
                Repeat::Finite(0),
            ),
        )
        .expect("write gif");
        fs::write(
            dir.path().join("001.png"),
            testkit::tiny_png(8, 8, [12, 34, 56, 255]),
        )
        .expect("write png");
        let source = Arc::new(Source::open(dir.path()).expect("source"));
        let wake = testkit::noop_wake();

        let mut playback = Playback::default();
        let mut seen_colors = Vec::new();
        let mut verified_gate = false;
        testkit::eventually("animated gif never looped", || {
            let uploaded = playback.step(
                [Some(0), Some(1)],
                &source,
                testkit::limits(),
                &wake,
                |page, image| {
                    assert_eq!(page, 0, "still png must emit no frames");
                    assert_eq!((image.width(), image.height()), (8, 8));
                    seen_colors.push(testkit::first_rgba_pixel(image));
                },
            );
            if uploaded {
                if !verified_gate {
                    let has_queued_frame =
                        |seats: &[Option<SeatPlayer>; 2]| {
                            seats[0].as_ref().is_some_and(|seat| {
                                seat.mailbox.state.lock().frame.is_some()
                            })
                        };
                    testkit::eventually(
                        "worker never queued next frame while gated",
                        || has_queued_frame(&playback.seats).then_some(()),
                    );
                    let mut uploaded_again = false;
                    assert!(
                        !playback.step(
                            [Some(0), Some(1)],
                            &source,
                            testkit::limits(),
                            &wake,
                            |_, _| uploaded_again = true,
                        ),
                        "unpresented frame must gate next upload"
                    );
                    assert!(!uploaded_again);
                    assert!(
                        has_queued_frame(&playback.seats),
                        "gated step must leave queued frame in mailbox"
                    );
                    verified_gate = true;
                }
                playback.on_frame_presented();
            }
            (seen_colors.len() >= 4).then_some(())
        });
        assert!(verified_gate);
        assert_eq!(
            seen_colors.get(..4),
            Some([colors[0], colors[1], colors[2], colors[0]].as_slice())
        );

        let png_worker = playback.seats[1]
            .as_mut()
            .and_then(|seat| seat.worker.take())
            .expect("png worker spawned");
        png_worker.join().expect("png worker finished cleanly");

        playback.step(
            [None, None],
            &source,
            testkit::limits(),
            &wake,
            |_, _| {},
        );
        playback.stop_and_join();
    }
}
