//! Niantic SPZ v4 codec (`NGSP` wire magic).
//!
//! Wire format is being standardised by Khronos as `KHR_gaussian_splatting`.
//! v1–v3 (legacy 16 B header + single gzip body) are out of scope; only the
//! v4 TOC + multi-stream ZSTD variant is implemented here.
//!
//! The progressive `NGPR` extension that layers geometric tiers on top of
//! these primitives lives in the `pspz` crate.

pub mod codec;
pub mod stream;

pub use codec::{
    COLOR_SCALE, FRACTIONAL_BITS, HEADER_BYTES, MAGIC, NUM_STREAMS, NgspHeader,
    SH_SPARSIFY_THRESHOLD, STREAM_IDX_ALPHAS, STREAM_IDX_COLORS, STREAM_IDX_POSITIONS,
    STREAM_IDX_ROTATIONS, STREAM_IDX_SCALES, STREAM_IDX_SH, TocEntry, VERSION, byte_shuffle,
    byte_unshuffle, decode_alphas, decode_alphas_into, decode_colors, decode_colors_into,
    decode_positions, decode_positions_into, decode_rotations, decode_rotations_compact,
    decode_rotations_compact_into, decode_rotations_into, decode_scales, decode_scales_into,
    decode_sh, decode_sh_into, decompress, dequant_sh, encode_alphas, encode_colors,
    encode_positions, encode_scales, encode_sh, parse_header, parse_toc, read_bytes, sparsify_sh,
};
#[cfg(not(target_arch = "wasm32"))]
pub use codec::{encode_rotations_compact, morton_order_slice, read_file, zstd_compress};
pub use stream::{
    DecodeEvent, FieldMask, PartialGaussians, StreamingDecoder, decode_rotations_stream,
    decode_sh_rest,
};
