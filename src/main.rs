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

fn main() -> anyhow::Result<()> {
    use std::env;
    use std::path::Path;

    use app::run::App;

    let _log_guard = ino_tracing::init_tracing_subscriber();

    let Some(argument) = env::args_os().nth(1) else {
        anyhow::bail!("usage: cy <dir | archive | image-file>");
    };
    App::run(Path::new(&argument))
}
