# Concurrency: in-process book lifecycle

`cy` is a pure single-process binary (`src/main.rs` -> `src/app/run.rs`); decoded rasters live directly in `Arc<Image>` without IPC serialization or shared-memory copies.

## Lifecycle

- Open (`src/app/run.rs`, `src/book/source.rs`): `PreparedBook::open(path)` classifies the CLI path internally (directories flat at depth 1 with optional `land_on`, archives recursive with memory estimates against `/proc/meminfo` for 7z LZMA and RAR); listing ignores hidden dotfiles and dotdirs (and direct CLI hidden image files are rejected). `App::adopt_book` opens `ThumbHandle` via `prepared.thumb_key()` and `ThumbStore::open_book` (`src/book/thumbs.rs`), picking `Normal` for directories and `Manga` for archives on first open.
- Archive (`src/book/source.rs`, `src/book/archive/{unpack,zip,sevenz,rar}.rs`): directories read on demand (`Cow::Owned`); ZIP, 7z and RAR unpack asynchronously on `cy-unpack` into zero-copy `Box<[u8]>` `ArchiveSlots` borrowed as `Cow::Borrowed` once `PreparedBook::start(on_ready)` runs, with cooperative read/seek cancellation (including 7z blocks) on switch/drop and mimalloc purging after unpack.
- Switch (`src/app/run.rs`, `src/book/source.rs`): `PreparedBook::open_sibling(current, direction, reclaimable_bytes)` walks visible mixed directory and archive siblings in proximity order (ignoring hidden entries), credits the previous book's `archive_resident_bytes` for archives, and silently skips candidates that fail to prepare. Once prepared, `App::adopt_book` drops the old book's UI handle, clears VRAM, and calls `DecodePool::open_book(prepared, thumbs, initial_plan)` (which starts archive unpacking with an internal wake callback and drops the previous book off the UI thread).
- Decode (`src/book/loader.rs`): `App` owns one `DecodePool` (`rayon::ThreadPool` + event-driven `pump()` + background thumb flush/touch/drop tasks) and one `ThumbStore`; shutdown joins `Playback` then `DecodePool` (flushing pending thumbs on drop), then drops `ThumbStore` and `Window`.

## Playback (`src/book/playback.rs`, `src/app/run.rs`)

- Settled on-screen animated pages (tracked via `animated` on `SlotEntry`) spawn a `cy-anim` worker thread via `Playback::step` that reads source bytes off the UI thread, runs `codec::play` in a stack loop, clamps to `max_texture_edge` without per-frame CPU resampling, and paces frames into a bounded(1) `crossbeam-channel` paired with a bounded(0) stop channel.
- `Playback::step` uploads a ready frame only after `on_frame_presented`, so compositor-suspended windows park the worker with no background decoding. Dropping a seat's channels unblocks both deadline waits and blocked sends immediately.
