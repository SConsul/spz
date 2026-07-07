# spz4

Rust encoder / decoder for the Niantic **SPZ v4** gaussian-splat file format
(wire magic `NGSP`, TOC + multi-stream ZSTD). Same encoding being standardised
by Khronos as `KHR_gaussian_splatting`.

The existing crates.io [`spz`](https://crates.io/crates/spz) crate is v3-only
(single-gzip legacy format); this crate implements the v4 variant that shipped
in [nianticlabs/spz](https://github.com/nianticlabs/spz).

Native builds link against `zstd`; wasm builds fall back to pure-Rust
`ruzstd` for decode. All decode primitives run on `rayon`; parallelism scales
across cores natively and is a no-op fallback on stock wasm (opt-in when the
build enables the `atomics` target feature).

## Format at a glance

```text
[ Header             | 32 B ]
[ TOC                | 6 × (compressed u64, uncompressed u64) ]
[ stream 0 positions | ZSTD, 24-bit fixed-point ×3 per splat  ]
[ stream 1 alphas    | ZSTD, sigmoid×255 per splat            ]
[ stream 2 colors    | ZSTD, SH-DC quantised ×3 per splat     ]
[ stream 3 scales    | ZSTD, log-scale quantised ×3 per splat ]
[ stream 4 rotations | ZSTD, smallest-three quaternion / u32  ]
[ stream 5 SH-rest   | ZSTD, u8 per coefficient               ]
```

## Usage

Eager whole-file decode:

```rust
let bytes = std::fs::read("scene.spz")?;
let gaussians = spz4::read_bytes(&bytes);
```

Streaming decode — feed chunks as they arrive over the network, emit an event
after each structural milestone. The `COARSE` field mask (positions + alphas
+ colors + scales, **no** rotations) lets you show a first frame ~25 % into
the file instead of waiting for the last byte.

```rust
let mut decoder = spz4::StreamingDecoder::new();
for chunk in network_chunks {
    for event in decoder.extend(&chunk) {
        match event {
            spz4::DecodeEvent::Header { num_points, sh_degree } => { … }
            spz4::DecodeEvent::StreamReady { renderable_now: true, .. } => {
                render(decoder.partial().unwrap().snapshot_sh0_only());
            }
            spz4::DecodeEvent::Done => {
                let gaussians = decoder.into_gaussians();
                …
            }
            _ => {}
        }
    }
}
```

## Related

- [`pspz`](https://github.com/SConsul/pspz) — progressive/tiered extension of
  this codec (wire magic `NGPR`). Layers geometric tiers on top of the SPZ v4
  per-stream encodings exported here.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or
  <http://opensource.org/licenses/MIT>)

at your option.
