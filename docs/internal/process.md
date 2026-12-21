# Concurrency: in-process book lifecycle

`cy` is a pure single-process binary (`src/main.rs` -> `src/app/run.rs`); decoded rasters live directly in `Arc<Image>` without IPC serialization or shared-memory copies.

## Lifecycle

- Open (`src/app/run.rs`, `src/book/source.rs`): background `cy-open` thread runs `Source::open_listed(path, reclaimable_bytes)`, scanning entries and checking `/proc/meminfo` against 7z LZMA memory estimates (`src/book/sevenz.rs`) before opening `ThumbHandle` (`src/book/thumbs.rs`).
- Archive (`src/book/source.rs`): directories read on demand; ZIP and 7z share uniform `ArchiveSlots` populated asynchronously on `cy-unpack` only once `ListedBook::start()` runs, with cooperative read cancellation on switch/drop and mimalloc purging after unpack.
- Switch (`src/app/run.rs`): keep the previous `LoadedBook` on screen while `cy-open` runs (crediting its `archive_resident_bytes` as `reclaimable_bytes`), then drop the old book (`DecodePool::stop` + `Source::cancel`) and clear VRAM before calling `listed.start()`.
- Decode (`src/book/loader.rs`): `DecodePool` shares `Arc<Source>` across worker threads and wakes the event loop on completion.

## Playback (`src/book/playback.rs`, `src/app/run.rs`)

- Settled on-screen animated pages (discovered during `DecodePool` decode and tracked on `Reading`) spawn a `cy-anim` worker thread via `Playback::step` that reads source bytes off the UI thread, runs `codec::play` in a stack loop, resamples to `TargetRole::Fit`, and paces frames into a 1-frame `Mailbox`.
- `Playback::step` uploads a ready frame only after `on_frame_presented`, so compositor-suspended windows park the worker with no background decoding. Dropping a `SeatPlayer` signals stop and wakes the condvar.
