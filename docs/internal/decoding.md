# Decoding: choices and traps

Measured ratios are from one laptop.

## Backends

- JPEG (`src/image/decode/jpeg.rs`): `zune-jpeg` directly (zero-copy input, direct RGBA/Gray output; `turbojpeg` scaled decode saves little because entropy decode dominates).
- PNG/GIF/BMP/TIFF (`src/image/decode/raster.rs`): `image` crate (`image`'s PNG backend measured faster than `zune-png` on noise-heavy input).
- WebP (`src/image/decode/webp.rs`): `libwebp-sys`; opaque lossy pages keep planar YUV for the display shader.
- AVIF (`src/image/decode/avif.rs`): `libavif` + `dav1d` (`libaom` measured ~3x slower); keep YUV planes for the shader to avoid a CPU pass and cut 4:2:0 upload size.
- JXL (`src/image/decode/jxl.rs`): `jxl` (`jxl-rs`) with a `rayon`-backed parallel runner (`jxl-oxide` measured ~4x slower; the default runner is single-threaded).
- AVIF and JXL cost 1–2 orders of magnitude more per pixel than JPEG.

## Traps

- Animation (`src/image/decode/{codec,raster,webp}.rs`, `src/book/playback.rs`): `Image::animated()` is set during decode (`PngDecoder::is_apng` on 8-bit PNG and `GifDecoder::into_frames` in a single pass, `WebPAnimInfo.frame_count > 1` on WebP). `codec::play` streams composited frames in a loop and intentionally ignores file loop counts (`NETSCAPE2.0`, `acTL.num_plays`, `ANIM.loop_count`) so multi-frame animations loop indefinitely while on screen; still pages emit zero or one frame and exit. `image`'s `ApngDecoder` cannot composite 16-bit PNGs, so those stay on the still path. Delays `<= 10 ms` fall back to `100 ms` while preserving 60 fps (`16 ms`).
- Size caps and resampling: reject zero edges and pixel counts past `MAX_PIXELS` before allocating (`src/image/pixels.rs`); `src/image/resample.rs` uses a box downsampler to clamp textures past `MAX_TEXTURE_SIZE` and produce `<= 192 px` WebP thumbnails.
- Planar storage: `Plane` (`U8`/`U16`) and `PlaneSet<N>` (`src/image/pixels.rs`) hold native sample buffers without duplicating `U8`/`U16` match arms across decoders and uploaders.

## Out of scope

Reduced-resolution JXL/AVIF decode, hardware AV1/JXL still decode, pure-Rust AV1 decode, external thumbnail caches, and EXIF IFD1 thumbnails.

## Related docs

Scheduling and caches: `docs/internal/cache.md`. Concurrency and book lifecycle: `docs/internal/process.md`.
