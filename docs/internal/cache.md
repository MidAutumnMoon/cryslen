# Cache: roles, thumb store, decode pool

## Roles and layout

- Two VRAM roles (`Thumb`, `Page`), `WorkPlan` construction, and sliding-window retention (`Page` ±12, `Thumb` ±64) live in `src/app/reading.rs`; slot storage and `retain` live in `src/render/cache.rs` (`SlotTable<Item>`), GPU upload in `src/render/textures.rs`, rendering in `src/render/frame.rs`, and box downsampling in `src/image/resample.rs`.
- Layout and status use `PageInfo` (`dims`, `format`), so promoting `Thumb` to `Page` keeps spread pairing unchanged.
- Only thumbnails persist to disk (frame 0 for animated pages).

## Thumb store

- One shared `redb` database of lossy WebP thumbnails at `$XDG_CACHE_HOME/cryslen/thumbs-v1.redb` (`src/book/thumbs.rs`), opened once per `App` as `ThumbStore` with per-book `ThumbHandle` instances.
- Safe across concurrent `cy` windows (`MultiWriter`), recreates on corruption or schema/table mismatch, tracks page presence with lock-free `AtomicBool` flags in RAM so warm opens skip payload reads, reads via `redb` MVCC directly, and flushes/touches asynchronously via `DecodePool`'s `rayon::ThreadPool` (`try_flush` at 32 pending items, blocking `flush` on `ThumbHandle::drop`).
- `PreparedBook::thumb_key` (`src/book/source.rs`) hashes directory `mtime` and per-entry `(len, mtime)` for directories, or archive `(len, mtime)` and entry names for archives, and passes the 128-bit `BookKey` into `ThumbStore::open_book`.

## Decode pool (`src/book/loader.rs`)

- App-lived event-driven scheduler (`DecodePool`) dispatching onto one shared `rayon::ThreadPool` over a strict 3-tier `WorkPlan`: `current` preempts `lookahead`, which preempts background `thumb_anchor` warmup. `Current` scales across CPU threads; `lookahead` and `thumb` decode single-threaded per job.
- Preemption cancels lower-tier decodes cooperatively (`src/image/decode/jxl.rs`), leaving canceled JXL pages unfaulted. Finished decodes still publish if in plan and record missing thumbs (spawning non-blocking `try_flush` tasks when due); book switches drop the previous book and purge mimalloc arenas off the UI thread.
- Decoded pages clamp to `MAX_TEXTURE_SIZE` (`resample::clamp_to_max_edge`) and publish directly to `Role::Page`; `Thumb` generation derives off the critical path via `resample::derive_thumb`.

## Presentation and input

- Key-repeat skims (`src/app/run.rs`, `src/app/reading.rs`) pace turns to one spread ahead of screen, show warm thumbnails immediately, and pause `Page` work while every seat has a preview so stopping sharpens on an idle CPU.
- A single `WaitState` on `Reading` drives the 50 ms thumb-fallback grace, the 150 ms loading indicator, and the 250 ms hold log.
