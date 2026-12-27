use std::any::Any;

pub fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

pub fn catch_panic<Output>(
    operation: &str,
    body: impl FnOnce() -> anyhow::Result<Output>,
) -> anyhow::Result<Output> {
    use std::panic;
    use std::panic::AssertUnwindSafe;

    match panic::catch_unwind(AssertUnwindSafe(body)) {
        Ok(result) => result,
        Err(payload) => anyhow::bail!(
            "{operation} panicked: {}",
            panic_message(payload.as_ref())
        ),
    }
}
