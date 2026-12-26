# Concurrency: in-process book lifecycle

`cy` is a pure single-process binary (`src/main.rs` -> `src/app/run.rs`); decoded rasters live directly in `Arc<Image>` without IPC serialization or shared-memory copies.

## Lifecycle

- Open (`src/app/run.rs`, `src/book/source.rs`): synchronous `Source::prepare(path, reclaimable_bytes)` scans entries and checks `/proc/meminfo` against memory estimates for 7z LZMA (`src/book/archive/sevenz.rs`) and RAR decoding (`src/book/archive/rar.rs`) before opening `ThumbHandle` (`src/book/thumbs.rs`). If prepare fails on a sibling switch, the previous book stays on screen.
- Archive (`src/book/source.rs`, `src/book/archive/{unpack,zip,sevenz,rar}.rs`): directories read on demand (`Cow::Owned`); ZIP, 7z and RAR unpack asynchronously on `cy-unpack` into zero-copy `Box<[u8]>` `ArchiveSlots` borrowed as `Cow::Borrowed` once `PreparedBook::start(on_ready)` runs, with cooperative read/seek cancellation (including 7z blocks) on switch/drop and mimalloc purging after unpack.
- Switch (`src/app/run.rs`): credit the previous book's `archive_resident_bytes` as `reclaimable_bytes` during `prepare`, then drop the old book (`Source::cancel`), clear VRAM, call `prepared.start(Some(decoder.ready_hook()))`, and hand the new book to the app-lived `DecodePool`.
- Decode (`src/book/loader.rs`): `App` owns one `DecodePool` (`rayon::ThreadPool` + event-driven `pump()`) and one `ThumbStore` (`cy-thumbs` writer thread); shutdown joins `Playback` → `DecodePool` → `ThumbStore` → `Window`.

## Playback (`src/book/playback.rs`, `src/app/run.rs`)

- Settled on-screen animated pages (tracked via `animated` on `SlotEntry`) spawn a `cy-anim` worker thread via `Playback::step` that reads source bytes off the UI thread, runs `codec::play` in a stack loop, clamps to `max_texture_edge` without per-frame CPU resampling, and paces frames into a bounded(1) `crossbeam-channel` paired with a bounded(0) stop channel.
- `Playback::step` uploads a ready frame only after `on_frame_presented`, so compositor-suspended windows park the worker with no background decoding. Dropping a seat's channels unblocks both deadline waits and blocked sends immediately.
