//! Niantic SPZ v4 wire format.
//!
//! ```text
//!   [ NgspFileHeader  | 32 B uncompressed ]
//!   [ extension bytes | variable, only if flags.has_extensions ]
//!   [ TOC            | num_streams × (compressed_size u64, uncompressed_size u64) ]
//!   [ stream 0 (positions) | ZSTD-compressed                      ]
//!   [ stream 1 (alphas)    | ZSTD-compressed                      ]
//!   [ stream 2 (colors)    | ZSTD-compressed                      ]
//!   [ stream 3 (scales)    | ZSTD-compressed                      ]
//!   [ stream 4 (rotations) | ZSTD-compressed (v3+ smallest-three) ]
//!   [ stream 5 (SH)        | ZSTD-compressed                      ]
//! ```
//!
//! Per-stream encoding (matches Niantic's reference):
//! * positions: 9 B/splat — three 24-bit signed fixed-point integers,
//!   `value = i24 / (1 << fractional_bits)`. Default `fractional_bits =
//!   12` ≈ 0.25 mm resolution at unit scale.
//! * alphas: 1 B/splat — `value = round(sigmoid(opacity_logit) · 255)`.
//!   Decode: `logit = inv_sigmoid(value / 255)`.
//! * colors: 3 B/splat — `value = round(((sh_dc · color_scale) + 0.5) ·
//!   255)`, `color_scale = 0.15`. Decode reverses, returning the raw
//!   SH-DC coefficient.
//! * scales: 3 B/splat — `value = round((log_scale + 10) · 16)`. Decode
//!   reverses to the log-scale our `Gaussians.scale` holds.
//! * rotations: 4 B/splat — `[2-bit largest-index | three 10-bit signed
//!   magnitudes]` packed into a u32. Reconstruction sets the omitted
//!   largest component from `sqrt(1 − sum²)`.
//! * SH: `count × rest_floats × 1 B` — `value = round(sh · 128 + 128)`.
//!   Decode: `sh = (value − 128) / 128`. Clipped to [-1, 1].

use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;

pub const MAGIC: [u8; 4] = *b"NGSP";
pub const VERSION: u32 = 4;
pub const HEADER_BYTES: usize = 32;
/// Default fixed-point precision — matches Niantic's reference encoder.
/// `2^-12 ≈ 0.000244` units; sub-millimetre at unit scale.
pub const FRACTIONAL_BITS: u8 = 12;
pub const COLOR_SCALE: f32 = 0.15;
pub const NUM_STREAMS: u8 = 6;
pub const STREAM_IDX_POSITIONS: usize = 0;
pub const STREAM_IDX_ALPHAS: usize = 1;
pub const STREAM_IDX_COLORS: usize = 2;
pub const STREAM_IDX_SCALES: usize = 3;
pub const STREAM_IDX_ROTATIONS: usize = 4;
pub const STREAM_IDX_SH: usize = 5;
pub const SH_SPARSIFY_THRESHOLD: f32 = 0.05;

/// Parsed header fields. Available after the first 32 bytes of an
/// NGSP v4 file arrive.
#[derive(Clone, Copy, Debug)]
pub struct NgspHeader {
    pub num_points: usize,
    pub sh_degree: ShDegree,
    pub fixed_scale: f32,
    pub toc_byte_offset: usize,
}

/// Per-stream entry in the TOC: file offset of the compressed bytes,
/// compressed size, uncompressed size.
#[derive(Clone, Copy, Debug, Default)]
pub struct TocEntry {
    pub file_offset: usize,
    pub compressed_size: usize,
    pub uncompressed_size: usize,
}

pub fn parse_header(bytes: &[u8]) -> NgspHeader {
    assert!(bytes.len() >= HEADER_BYTES, "ngsp header truncated");
    let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    assert_eq!(magic, MAGIC, "ngsp magic mismatch");
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!(version, VERSION, "only NGSP v4 supported");
    let num_points = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let sh_degree_raw = bytes[12];
    let fractional_bits = bytes[13];
    let flags = bytes[14];
    let num_streams = bytes[15];
    let toc_byte_offset = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    // bytes[20..32] are reserved.
    assert_eq!(num_streams, NUM_STREAMS, "expected 6 NGSP streams");
    assert!(
        flags & 0b10 == 0,
        "NGSP extensions unsupported (flags={flags:#04x})"
    );
    NgspHeader {
        num_points,
        sh_degree: ShDegree::new(sh_degree_raw),
        fixed_scale: 1.0 / (1u32 << fractional_bits) as f32,
        toc_byte_offset,
    }
}

pub fn parse_toc(bytes: &[u8], header: &NgspHeader) -> [TocEntry; NUM_STREAMS as usize] {
    let toc_bytes = NUM_STREAMS as usize * 16;
    assert!(
        bytes.len() >= header.toc_byte_offset + toc_bytes,
        "NGSP TOC out of bounds"
    );
    let mut entries = [TocEntry::default(); NUM_STREAMS as usize];
    let mut cursor = header.toc_byte_offset + toc_bytes;
    for (i, entry) in entries.iter_mut().enumerate() {
        let toc_off = header.toc_byte_offset + i * 16;
        let comp = u64::from_le_bytes(bytes[toc_off..toc_off + 8].try_into().unwrap()) as usize;
        let raw = u64::from_le_bytes(bytes[toc_off + 8..toc_off + 16].try_into().unwrap()) as usize;
        *entry = TocEntry {
            file_offset: cursor,
            compressed_size: comp,
            uncompressed_size: raw,
        };
        cursor += comp;
    }
    entries
}

/// Decompress a single ZSTD stream from a slice.
///
/// Native uses the `zstd` crate (C-bindgen, fast). Wasm uses `ruzstd`
/// (pure-Rust) because zstd-sys can't cross-compile to wasm32. Both
/// produce identical bytes.
#[cfg(not(target_arch = "wasm32"))]
pub fn decompress(compressed: &[u8], uncompressed_size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(uncompressed_size);
    zstd::Decoder::new(compressed)
        .unwrap()
        .read_to_end(&mut out)
        .unwrap();
    assert_eq!(
        out.len(),
        uncompressed_size,
        "NGSP stream uncompressed-size mismatch"
    );
    out
}

#[cfg(target_arch = "wasm32")]
pub fn decompress(compressed: &[u8], uncompressed_size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(uncompressed_size);
    let mut decoder = ruzstd::decoding::StreamingDecoder::new(compressed).unwrap();
    decoder.read_to_end(&mut out).unwrap();
    assert_eq!(
        out.len(),
        uncompressed_size,
        "NGSP stream uncompressed-size mismatch"
    );
    out
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_file(path: &Path) -> Gaussians {
    let file = std::fs::File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    read_bytes(&mmap)
}

pub fn read_bytes(bytes: &[u8]) -> Gaussians {
    assert!(bytes.len() >= HEADER_BYTES, "ngsp file truncated");
    let header = parse_header(bytes);
    let toc = parse_toc(bytes, &header);

    let stream_slice = |i: usize| -> Vec<u8> {
        let e = &toc[i];
        decompress(
            &bytes[e.file_offset..e.file_offset + e.compressed_size],
            e.uncompressed_size,
        )
    };
    let rest_per = header.sh_degree.rest_floats_per_gaussian();
    let positions = decode_positions(
        &stream_slice(STREAM_IDX_POSITIONS),
        header.num_points,
        header.fixed_scale,
    );
    let opacity = decode_alphas(&stream_slice(STREAM_IDX_ALPHAS), header.num_points);
    let sh_dc = decode_colors(&stream_slice(STREAM_IDX_COLORS), header.num_points);
    let scale = decode_scales(&stream_slice(STREAM_IDX_SCALES), header.num_points);
    let rotation = decode_rotations(&stream_slice(STREAM_IDX_ROTATIONS), header.num_points);
    let sh_rest = decode_sh(&stream_slice(STREAM_IDX_SH), header.num_points, rest_per);

    Gaussians::new(
        opacity,
        positions,
        rotation,
        scale,
        sh_dc,
        header.sh_degree,
        sh_rest,
    )
}

pub fn decode_positions(bytes: &[u8], count: usize, fixed_scale: f32) -> Vec<Vec3> {
    let mut out = vec![Vec3::ZERO; count];
    decode_positions_into(bytes, &mut out, fixed_scale);
    out
}

pub fn decode_positions_into(bytes: &[u8], dst: &mut [Vec3], fixed_scale: f32) {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), dst.len() * 9);
    dst.par_iter_mut()
        .zip(bytes.par_chunks_exact(9))
        .for_each(|(out, c)| {
            *out = Vec3::new(
                decode_i24(&c[0..3]) as f32 * fixed_scale,
                decode_i24(&c[3..6]) as f32 * fixed_scale,
                decode_i24(&c[6..9]) as f32 * fixed_scale,
            );
        });
}

/// Sign-extend a little-endian 24-bit two's-complement integer to i32.
const fn decode_i24(b: &[u8]) -> i32 {
    let mut v = (b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i32) << 16);
    if v & 0x800000 != 0 {
        v |= -0x1000000_i32;
    }
    v
}

pub fn decode_alphas(bytes: &[u8], count: usize) -> Vec<f32> {
    let mut out = vec![0f32; count];
    decode_alphas_into(bytes, &mut out);
    out
}

pub fn decode_alphas_into(bytes: &[u8], dst: &mut [f32]) {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), dst.len());
    dst.par_iter_mut()
        .zip(bytes.par_iter())
        .for_each(|(out, b)| *out = inv_sigmoid(*b as f32 / 255.0));
}

fn inv_sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(1.0 / 510.0, 1.0 - 1.0 / 510.0);
    (clamped / (1.0 - clamped)).ln()
}

pub fn decode_colors(bytes: &[u8], count: usize) -> Vec<Vec3> {
    let mut out = vec![Vec3::ZERO; count];
    decode_colors_into(bytes, &mut out);
    out
}

pub fn decode_colors_into(bytes: &[u8], dst: &mut [Vec3]) {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), dst.len() * 3);
    dst.par_iter_mut()
        .zip(bytes.par_chunks_exact(3))
        .for_each(|(out, c)| {
            *out = Vec3::new(
                (c[0] as f32 / 255.0 - 0.5) / COLOR_SCALE,
                (c[1] as f32 / 255.0 - 0.5) / COLOR_SCALE,
                (c[2] as f32 / 255.0 - 0.5) / COLOR_SCALE,
            );
        });
}

pub fn decode_scales(bytes: &[u8], count: usize) -> Vec<Vec3> {
    let mut out = vec![Vec3::ZERO; count];
    decode_scales_into(bytes, &mut out);
    out
}

pub fn decode_scales_into(bytes: &[u8], dst: &mut [Vec3]) {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), dst.len() * 3);
    dst.par_iter_mut()
        .zip(bytes.par_chunks_exact(3))
        .for_each(|(out, c)| {
            *out = Vec3::new(
                c[0] as f32 / 16.0 - 10.0,
                c[1] as f32 / 16.0 - 10.0,
                c[2] as f32 / 16.0 - 10.0,
            );
        });
}

pub fn decode_rotations(bytes: &[u8], count: usize) -> Vec<[f32; 4]> {
    let mut out = vec![[0f32; 4]; count];
    decode_rotations_into(bytes, &mut out);
    out
}

pub fn decode_rotations_into(bytes: &[u8], dst: &mut [[f32; 4]]) {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), dst.len() * 4);
    dst.par_iter_mut()
        .zip(bytes.par_chunks_exact(4))
        .for_each(|(out, b)| *out = decode_smallest_three(b));
}

/// Unpack `[2-bit largest_idx | three 10-bit signed magnitudes]` from a
/// little-endian u32. Reconstructs the omitted (largest) component from
/// `sqrt(1 - sum²)`. Returns `[w, x, y, z]` to match our quaternion layout.
fn decode_smallest_three(b: &[u8]) -> [f32; 4] {
    let packed =
        (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16) | ((b[3] as u32) << 24);
    let largest_idx = (packed >> 30) as usize;
    let scale = 1.0 / std::f32::consts::SQRT_2 / 511.0;
    let unpack_signed_10 = |shift: u32| -> f32 {
        let raw = ((packed >> shift) & 0x3ff) as i32;
        let signed = if raw & 0x200 != 0 { raw - 0x400 } else { raw };
        signed as f32 * scale
    };
    let c0 = unpack_signed_10(0);
    let c1 = unpack_signed_10(10);
    let c2 = unpack_signed_10(20);
    let sum_sq = (c0 * c0 + c1 * c1 + c2 * c2).min(1.0);
    let largest = (1.0 - sum_sq).sqrt();
    let mut q = [0.0f32; 4];
    let mut j = 0usize;
    let three = [c0, c1, c2];
    for (i, slot) in q.iter_mut().enumerate() {
        if i == largest_idx {
            *slot = largest;
        } else {
            *slot = three[j];
            j += 1;
        }
    }
    q
}

pub fn decode_sh(bytes: &[u8], count: usize, rest_per: usize) -> Vec<f32> {
    assert_eq!(bytes.len(), count * rest_per);
    let mut out = vec![0f32; count * rest_per];
    decode_sh_into(bytes, &mut out);
    out
}

pub fn decode_sh_into(bytes: &[u8], dst: &mut [f32]) {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), dst.len());
    dst.par_iter_mut()
        .zip(bytes.par_iter())
        .for_each(|(out, b)| *out = dequant_sh(*b));
}

/// Dequantize one SH-rest byte: `sh = (value − 128) / 128`, the inverse of
/// [`encode_sh`]'s per-coefficient quantization. Shared so the PQ codebook
/// path (pspz) reconstructs coefficients through the same formula.
#[inline]
pub fn dequant_sh(b: u8) -> f32 {
    (b as f32 - 128.0) / 128.0
}

pub fn decode_rotations_compact(bytes: &[u8], count: usize) -> Vec<[f32; 4]> {
    let mut out = vec![[0f32; 4]; count];
    decode_rotations_compact_into(bytes, &mut out);
    out
}

pub fn decode_rotations_compact_into(bytes: &[u8], dst: &mut [[f32; 4]]) {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), dst.len() * 4);
    dst.par_iter_mut()
        .zip(bytes.par_chunks_exact(4))
        .for_each(|(out, b)| {
            let largest_idx = b[0] as usize;
            let scale = 1.0 / std::f32::consts::SQRT_2 / 127.0;
            let c0 = b[1] as i8 as f32 * scale;
            let c1 = b[2] as i8 as f32 * scale;
            let c2 = b[3] as i8 as f32 * scale;
            let sum_sq = (c0 * c0 + c1 * c1 + c2 * c2).min(1.0);
            let largest = (1.0 - sum_sq).sqrt();
            let three = [c0, c1, c2];
            let mut j = 0usize;
            for (i, slot) in out.iter_mut().enumerate() {
                if i == largest_idx {
                    *slot = largest;
                } else {
                    *slot = three[j];
                    j += 1;
                }
            }
        });
}

pub fn encode_positions(positions: &[Vec3], fixed_scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(positions.len() * 9);
    for p in positions {
        write_i24(&mut out, (p.x * fixed_scale).round() as i32);
        write_i24(&mut out, (p.y * fixed_scale).round() as i32);
        write_i24(&mut out, (p.z * fixed_scale).round() as i32);
    }
    out
}

fn write_i24(out: &mut Vec<u8>, value: i32) {
    let clamped = value.clamp(-(1 << 23), (1 << 23) - 1) as u32 & 0x00ff_ffff;
    out.push((clamped & 0xff) as u8);
    out.push(((clamped >> 8) & 0xff) as u8);
    out.push(((clamped >> 16) & 0xff) as u8);
}

pub fn encode_alphas(opacities: &[f32]) -> Vec<u8> {
    opacities
        .iter()
        .map(|logit| {
            let p = 1.0 / (1.0 + (-logit).exp());
            (p * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

pub fn encode_colors(sh_dc: &[Vec3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sh_dc.len() * 3);
    for c in sh_dc {
        out.push(quantize_color(c.x));
        out.push(quantize_color(c.y));
        out.push(quantize_color(c.z));
    }
    out
}

fn quantize_color(c: f32) -> u8 {
    let scaled = c * COLOR_SCALE + 0.5;
    (scaled * 255.0).round().clamp(0.0, 255.0) as u8
}

pub fn encode_scales(scales: &[Vec3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(scales.len() * 3);
    for s in scales {
        out.push(quantize_scale(s.x));
        out.push(quantize_scale(s.y));
        out.push(quantize_scale(s.z));
    }
    out
}

fn quantize_scale(s: f32) -> u8 {
    let v = (s + 10.0) * 16.0;
    v.round().clamp(0.0, 255.0) as u8
}

/// NGSP v4 wire encoding: `[u32 packed smallest-three]` × count. Only
/// used by the test-side `encode` helper below.
#[cfg(test)]
fn encode_rotations(rotations: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rotations.len() * 4);
    for q in rotations {
        let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let n = [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
        let largest_idx = (0..4)
            .max_by(|&a, &b| n[a].abs().partial_cmp(&n[b].abs()).unwrap())
            .unwrap();
        let sign = if n[largest_idx] < 0.0 { -1.0 } else { 1.0 };
        let mut three = [0.0f32; 3];
        let mut j = 0;
        for (i, &c) in n.iter().enumerate() {
            if i == largest_idx {
                continue;
            }
            three[j] = c * sign;
            j += 1;
        }
        let scale = std::f32::consts::SQRT_2 * 511.0;
        let to_signed_10 = |x: f32| -> u32 {
            let q = (x * scale).round().clamp(-512.0, 511.0) as i32;
            (q & 0x3ff) as u32
        };
        let packed = (to_signed_10(three[0]))
            | (to_signed_10(three[1]) << 10)
            | (to_signed_10(three[2]) << 20)
            | ((largest_idx as u32) << 30);
        out.push((packed & 0xff) as u8);
        out.push(((packed >> 8) & 0xff) as u8);
        out.push(((packed >> 16) & 0xff) as u8);
        out.push(((packed >> 24) & 0xff) as u8);
    }
    out
}

/// Compact 8-bit-per-component rotation encoding used by the progressive
/// format. Trades ~0.2% precision for ~30% better ZSTD compressibility
/// under byte-shuffle.
#[cfg(not(target_arch = "wasm32"))]
pub fn encode_rotations_compact(rotations: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rotations.len() * 4);
    for q in rotations {
        let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let n = [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
        let largest_idx = (0..4)
            .max_by(|&a, &b| n[a].abs().partial_cmp(&n[b].abs()).unwrap())
            .unwrap();
        let sign = if n[largest_idx] < 0.0 { -1.0 } else { 1.0 };
        let mut three = [0.0f32; 3];
        let mut j = 0;
        for (i, &c) in n.iter().enumerate() {
            if i == largest_idx {
                continue;
            }
            three[j] = c * sign;
            j += 1;
        }
        let scale = std::f32::consts::SQRT_2 * 127.0;
        out.push(largest_idx as u8);
        for &v in &three {
            let q = (v * scale).round().clamp(-128.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

pub fn sparsify_sh(sh_rest: &[f32]) -> Vec<f32> {
    sh_rest
        .iter()
        .map(|&s| {
            if s.abs() < SH_SPARSIFY_THRESHOLD {
                0.0
            } else {
                s
            }
        })
        .collect()
}

pub fn encode_sh(sh_rest: &[f32]) -> Vec<u8> {
    sh_rest
        .iter()
        .map(|s| {
            (s.clamp(-1.0, 1.0) * 128.0 + 128.0)
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect()
}

pub fn byte_shuffle(data: &[u8], elem_size: usize) -> Vec<u8> {
    assert_eq!(data.len() % elem_size, 0);
    let n = data.len() / elem_size;
    let mut out = vec![0u8; data.len()];
    for i in 0..n {
        for j in 0..elem_size {
            out[j * n + i] = data[i * elem_size + j];
        }
    }
    out
}

pub fn byte_unshuffle(data: &[u8], elem_size: usize) -> Vec<u8> {
    assert_eq!(data.len() % elem_size, 0);
    let n = data.len() / elem_size;
    let mut out = vec![0u8; data.len()];
    for i in 0..n {
        for j in 0..elem_size {
            out[i * elem_size + j] = data[j * n + i];
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
pub fn zstd_compress(data: &[u8]) -> Vec<u8> {
    zstd::encode_all(data, 22).unwrap()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn morton_order_slice(positions: &[Vec3]) -> Vec<usize> {
    if positions.is_empty() {
        return vec![];
    }
    let (min, max) = position_bounds(positions);
    let extent = max - min;
    let inv = Vec3::new(
        if extent.x > 0.0 { 1.0 / extent.x } else { 0.0 },
        if extent.y > 0.0 { 1.0 / extent.y } else { 0.0 },
        if extent.z > 0.0 { 1.0 / extent.z } else { 0.0 },
    );
    let mut order: Vec<usize> = (0..positions.len()).collect();
    order.sort_unstable_by_key(|&i| {
        let n = (positions[i] - min) * inv;
        let x = (n.x.clamp(0.0, 1.0) * 2097151.0) as u32;
        let y = (n.y.clamp(0.0, 1.0) * 2097151.0) as u32;
        let z = (n.z.clamp(0.0, 1.0) * 2097151.0) as u32;
        morton_encode_3d(x, y, z)
    });
    order
}

#[cfg(not(target_arch = "wasm32"))]
fn position_bounds(positions: &[Vec3]) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for p in positions {
        min = min.min(*p);
        max = max.max(*p);
    }
    (min, max)
}

#[cfg(not(target_arch = "wasm32"))]
const fn morton_encode_3d(x: u32, y: u32, z: u32) -> u64 {
    expand_bits(x) | (expand_bits(y) << 1) | (expand_bits(z) << 2)
}

#[cfg(not(target_arch = "wasm32"))]
const fn expand_bits(v: u32) -> u64 {
    let mut v = v as u64 & 0x1f_ffff;
    v = (v | (v << 32)) & 0x1f00000000ffff;
    v = (v | (v << 16)) & 0x1f0000ff0000ff;
    v = (v | (v << 8)) & 0x100f00f00f00f00f;
    v = (v | (v << 4)) & 0x10c30c30c30c30c3;
    v = (v | (v << 2)) & 0x1249249249249249;
    v
}

/// NGSP v4 encoder — kept for streaming decoder tests only.
#[cfg(test)]
pub(crate) fn encode(gaussians: &Gaussians) -> Vec<u8> {
    let reordered = morton_reorder(gaussians);
    encode_ordered(&reordered)
}

#[cfg(test)]
fn morton_reorder(g: &Gaussians) -> Gaussians {
    reorder(g, &morton_order_slice(&g.positions))
}

#[cfg(test)]
fn reorder(g: &Gaussians, order: &[usize]) -> Gaussians {
    let rest_per = g.sh_degree.rest_floats_per_gaussian();
    let mut sh_rest = Vec::with_capacity(g.sh_rest.len());
    for &i in order {
        sh_rest.extend_from_slice(&g.sh_rest[i * rest_per..(i + 1) * rest_per]);
    }
    Gaussians::new(
        order.iter().map(|&i| g.opacity[i]).collect(),
        order.iter().map(|&i| g.positions[i]).collect(),
        order.iter().map(|&i| g.rotation[i]).collect(),
        order.iter().map(|&i| g.scale[i]).collect(),
        order.iter().map(|&i| g.sh_dc[i]).collect(),
        g.sh_degree,
        sh_rest,
    )
}

#[cfg(test)]
fn encode_ordered(gaussians: &Gaussians) -> Vec<u8> {
    let count = gaussians.count();
    let sh_degree = gaussians.sh_degree;
    let rest_per = sh_degree.rest_floats_per_gaussian();
    assert_eq!(gaussians.sh_rest.len(), count * rest_per);

    let fixed_scale = (1u32 << FRACTIONAL_BITS) as f32;
    let positions = encode_positions(&gaussians.positions, fixed_scale);
    let alphas = encode_alphas(&gaussians.opacity);
    let colors = encode_colors(&gaussians.sh_dc);
    let scales = encode_scales(&gaussians.scale);
    let rotations = encode_rotations(&gaussians.rotation);
    let sh_sparse = sparsify_sh(&gaussians.sh_rest);
    let sh = encode_sh(&sh_sparse);
    assert_eq!(positions.len(), count * 9);
    assert_eq!(alphas.len(), count);
    assert_eq!(colors.len(), count * 3);
    assert_eq!(scales.len(), count * 3);
    assert_eq!(rotations.len(), count * 4);
    assert_eq!(sh.len(), count * rest_per);

    let streams = [positions, alphas, colors, scales, rotations, sh];
    let compressed: Vec<Vec<u8>> = streams.iter().map(|s| zstd_compress(s)).collect();

    let toc_byte_offset = HEADER_BYTES as u32;
    let toc_bytes = NUM_STREAMS as usize * 16;
    let body_bytes: usize = compressed.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(HEADER_BYTES + toc_bytes + body_bytes);

    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.push(sh_degree.get());
    out.push(FRACTIONAL_BITS);
    out.push(0u8);
    out.push(NUM_STREAMS);
    out.extend_from_slice(&toc_byte_offset.to_le_bytes());
    out.extend_from_slice(&[0u8; 12]);

    for (raw, comp) in streams.iter().zip(compressed.iter()) {
        out.extend_from_slice(&(comp.len() as u64).to_le_bytes());
        out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    }
    for comp in &compressed {
        out.extend_from_slice(comp);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_minimal_ngsp() {
        let g = Gaussians::new(
            vec![1.5_f32],
            vec![Vec3::new(1.0, 2.0, 3.0)],
            vec![[0.95, 0.05, 0.1, 0.2]],
            vec![Vec3::new(-1.0, 0.0, 1.5)],
            vec![Vec3::new(0.4, -0.2, 0.7)],
            ShDegree::new(0),
            Vec::new(),
        );
        let bytes = encode(&g);
        assert_eq!(&bytes[0..4], &MAGIC);
        let back = read_bytes(&bytes);
        assert_eq!(back.count(), 1);
        for axis in 0..3 {
            let orig = g.positions[0][axis];
            let dec = back.positions[0][axis];
            assert!((orig - dec).abs() < 3e-4, "pos[{axis}] {orig} ≉ {dec}");
        }
        assert!((back.opacity[0] - 1.5).abs() < 0.05);
        for axis in 0..3 {
            let orig = g.scale[0][axis];
            let dec = back.scale[0][axis];
            assert!((orig - dec).abs() < 0.05, "scale[{axis}] {orig} ≉ {dec}");
        }
        for axis in 0..3 {
            let orig = g.sh_dc[0][axis];
            let dec = back.sh_dc[0][axis];
            assert!((orig - dec).abs() < 0.03, "color[{axis}] {orig} ≉ {dec}");
        }
        let q = back.rotation[0];
        let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        assert!(
            (norm_sq - 1.0).abs() < 0.01,
            "decoded quat not unit: {norm_sq}"
        );
    }

    #[test]
    fn round_trip_sh3_ngsp() {
        let rest: Vec<f32> = (0..45).map(|i| (i as f32 - 22.0) * 0.03).collect();
        let g = Gaussians::new(
            vec![0.5_f32],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            vec![[1.0, 0.0, 0.0, 0.0]],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            ShDegree::new(3),
            rest.clone(),
        );
        let bytes = encode(&g);
        let back = read_bytes(&bytes);
        assert_eq!(back.sh_rest.len(), 45);
        for (i, (orig, decoded)) in rest.iter().zip(back.sh_rest.iter()).enumerate() {
            let tol = if orig.abs() < SH_SPARSIFY_THRESHOLD {
                SH_SPARSIFY_THRESHOLD
            } else {
                0.01
            };
            assert!(
                (orig - decoded).abs() < tol,
                "sh_rest[{i}] {orig} ≉ {decoded}",
            );
        }
    }
}
