mod app;
mod book;
mod image;
mod render;
#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a panic in test code is inconsequential"
)]
mod testkit;

use rustfs_mimalloc::MiMalloc;

#[global_allocator]
static ALLOC: MiMalloc = MiMalloc;

fn main() -> eros::Result<()> {
    use std::env;
    use std::path::Path;

    use app::run::App;

    // Dropping the guard stops the non-blocking log writer, so it must
    // live for the whole process.
    let _log_guard = ino_tracing::init_tracing_subscriber();

    // env::args panics on non-UTF-8 argv, which file managers pass.
    let Some(argument) = env::args_os().nth(1) else {
        eros::bail!("usage: cy <dir | archive | image-file>");
    };
    App::run(Path::new(&argument))
}
