//! In-process GIF playback stream over a 1-frame bounded channel.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;

use crate::image::decode::gif::Animation;
use crate::image::decode::gif::Frame;
use crate::image::pixels::Image;
use crate::image::pixels::ImageLimits;

/// Below this a GIF delay is a stuck frame.
const MIN_FRAME_DELAY: Duration = Duration::from_millis(20);
/// The web convention plays zero and one-centisecond delays at 100 ms.
const FALLBACK_FRAME_DELAY: Duration = Duration::from_millis(100);

pub enum GifTick {
    Show { image: Image, next_due: Instant },
    Wait(Instant),
    Idle,
    Failed,
}

enum ProducerMessage {
    Frame(Frame),
    Finished,
    Failed,
}

pub struct GifPlayer {
    receiver: Receiver<ProducerMessage>,
    waiting_wake: Arc<AtomicBool>,
    next_due: Option<Instant>,
    finished: bool,
}

impl GifPlayer {
    pub fn start(
        bytes: Arc<[u8]>,
        limits: ImageLimits,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        use std::thread::Builder;

        let (sender, receiver) = crossbeam_channel::bounded(1);
        let waiting_wake = Arc::new(AtomicBool::new(false));
        let producer_wake = Arc::clone(&waiting_wake);
        let spawned =
            Builder::new().name(String::from("cy-gif")).spawn(move || {
                run_producer(
                    &bytes,
                    limits,
                    &sender,
                    &producer_wake,
                    &*wake,
                );
            });
        if let Err(error) = spawned {
            tracing::warn!(%error, "could not spawn gif player");
            return Self {
                receiver,
                waiting_wake,
                next_due: None,
                finished: true,
            };
        }
        Self {
            receiver,
            waiting_wake,
            next_due: None,
            finished: false,
        }
    }

    pub fn tick(&mut self, now: Instant) -> GifTick {
        if self.finished {
            return GifTick::Idle;
        }
        if let Some(due) = self.next_due
            && now < due
        {
            return GifTick::Wait(due);
        }
        if let Some(tick) = self.try_pop_frame(now) {
            return tick;
        }
        // Arm wakeup before re-checking so a concurrent send cannot be missed.
        self.waiting_wake.store(true, Ordering::Release);
        if let Some(tick) = self.try_pop_frame(now) {
            self.waiting_wake.store(false, Ordering::Relaxed);
            return tick;
        }
        GifTick::Idle
    }

    fn try_pop_frame(&mut self, now: Instant) -> Option<GifTick> {
        use crossbeam_channel::TryRecvError;

        match self.receiver.try_recv() {
            Ok(ProducerMessage::Frame(frame)) => {
                let next_due = now + frame_delay(frame.delay);
                self.next_due = Some(next_due);
                Some(GifTick::Show {
                    image: frame.image,
                    next_due,
                })
            }
            Ok(ProducerMessage::Finished) => {
                self.finished = true;
                Some(GifTick::Idle)
            }
            Ok(ProducerMessage::Failed)
            | Err(TryRecvError::Disconnected) => {
                self.finished = true;
                Some(GifTick::Failed)
            }
            Err(TryRecvError::Empty) => None,
        }
    }
}

fn frame_delay(delay: Duration) -> Duration {
    if delay < MIN_FRAME_DELAY {
        FALLBACK_FRAME_DELAY
    } else {
        delay
    }
}

fn run_producer(
    bytes: &Arc<[u8]>,
    limits: ImageLimits,
    sender: &Sender<ProducerMessage>,
    waiting_wake: &AtomicBool,
    wake: &dyn Fn(),
) {
    use crate::book::source;
    use crate::image::decode::gif;
    use crate::image::pixels::TargetRole;
    use crate::image::resample;

    const PLAYBACK_RESAMPLE_THREADS: usize = 1;

    let emit = |message: ProducerMessage| -> bool {
        let sent = sender.send(message).is_ok();
        if waiting_wake.swap(false, Ordering::AcqRel) {
            wake();
        }
        sent
    };

    let mut session = match source::catch_panic("playback open", || {
        gif::open_animation(Arc::clone(bytes))
    }) {
        Ok(animation) => PlaybackSession {
            animation,
            passes: 0,
        },
        Err(error) => {
            tracing::warn!(%error, "playback open failed");
            let _kept = emit(ProducerMessage::Failed);
            return;
        }
    };

    loop {
        let message = match source::catch_panic("playback frame", || {
            session.advance()
        }) {
            Ok(Some(mut frame)) => {
                match resample::derive(
                    &frame.image,
                    TargetRole::Full,
                    limits,
                    PLAYBACK_RESAMPLE_THREADS,
                ) {
                    Ok(derived) => {
                        frame.image = derived.into_owned();
                        ProducerMessage::Frame(frame)
                    }
                    Err(fault) => {
                        tracing::warn!(
                            %fault,
                            "playback frame exceeds texture limit"
                        );
                        ProducerMessage::Failed
                    }
                }
            }
            Ok(None) => ProducerMessage::Finished,
            Err(error) => {
                tracing::warn!(%error, "playback frame failed");
                ProducerMessage::Failed
            }
        };
        let done = !matches!(message, ProducerMessage::Frame(_));
        if !emit(message) || done {
            return;
        }
    }
}

struct PlaybackSession {
    animation: Animation,
    passes: u32,
}

impl PlaybackSession {
    fn advance(&mut self) -> eros::Result<Option<Frame>> {
        if let Some(frame) = self.animation.next_frame().transpose()? {
            return Ok(Some(frame));
        }
        self.passes = self.passes.saturating_add(1);
        if !self.should_repeat() {
            return Ok(None);
        }
        self.animation.rewind()?;
        self.animation.next_frame().transpose()
    }

    fn should_repeat(&self) -> bool {
        use crate::image::decode::gif::Loops;

        match self.animation.loops() {
            Loops::Infinite => true,
            Loops::Finite(total_passes) => self.passes < total_passes,
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use image::codecs::gif::Repeat;

    use super::*;
    use crate::testkit;

    const COLORS: [[u8; 4]; 3] =
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];

    fn sample_gif_bytes(repeat: Repeat) -> Arc<[u8]> {
        Arc::from(testkit::tiny_animated_gif(8, 8, &COLORS, 50, repeat))
    }

    fn next_shown(player: &mut GifPlayer, now: Instant) -> Image {
        testkit::eventually("no animation frame", || {
            match player.tick(now) {
                GifTick::Show { image, .. } => Some(image),
                GifTick::Wait(_) | GifTick::Idle => None,
                GifTick::Failed => panic!("playback failed"),
            }
        })
    }

    #[test]
    fn frame_delay_applies_floor_and_fallback() {
        for (input_ms, expected_ms) in
            [(0, 100), (19, 100), (20, 20), (100, 100)]
        {
            assert_eq!(
                frame_delay(Duration::from_millis(input_ms)),
                Duration::from_millis(expected_ms),
                "input {input_ms}ms"
            );
        }
    }

    #[test]
    fn playback_session_loops_and_stops_after_finite_passes() {
        use crate::image::decode::gif;

        for (repeat, passes) in [
            (Repeat::Finite(0), 1),
            (Repeat::Finite(1), 2),
            (Repeat::Infinite, 2),
        ] {
            let animation = gif::open_animation(sample_gif_bytes(repeat))
                .expect("animation opens");
            let mut session = PlaybackSession {
                animation,
                passes: 0,
            };
            for _ in 0..passes {
                for color in COLORS {
                    let frame = session
                        .advance()
                        .expect("advance succeeds")
                        .expect("frame present");
                    assert_eq!(
                        testkit::first_rgba_pixel(&frame.image),
                        color
                    );
                }
            }
            if matches!(repeat, Repeat::Infinite) {
                let looped = session
                    .advance()
                    .expect("advance succeeds")
                    .expect("infinite loops");
                assert_eq!(
                    testkit::first_rgba_pixel(&looped.image),
                    COLORS[0]
                );
            } else {
                assert!(session.advance().expect("ends").is_none());
            }
        }
    }

    #[test]
    fn gif_player_streams_waits_and_finishes() {
        let mut player = GifPlayer::start(
            sample_gif_bytes(Repeat::Finite(0)),
            testkit::limits(),
            testkit::noop_wake(),
        );
        let mut now = Instant::now();
        for color in COLORS {
            let image = next_shown(&mut player, now);
            assert_eq!((image.width(), image.height()), (8, 8));
            assert_eq!(testkit::first_rgba_pixel(&image), color);
            assert!(matches!(
                player.tick(now + Duration::from_millis(20)),
                GifTick::Wait(_)
            ));
            now += Duration::from_millis(50);
        }
        testkit::eventually("player never finished", || {
            player.tick(now);
            player.finished.then_some(())
        });
        assert!(matches!(player.tick(now), GifTick::Idle));
    }
}
