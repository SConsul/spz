//! Streaming-decode pipeline for Niantic SPZ v4.
//!
//! Eager [`super::codec::read_bytes`] needs the whole file to be on disk
//! before it returns anything. Over HTTP that means the user stares at
//! a blank screen until the last byte arrives — ~7.6 s for sutro on a
//! 50 Mbit/s link.
//!
//! [`StreamingDecoder`] consumes byte chunks as they arrive (e.g. from
//! `fetch().body.getReader()` in the browser) and emits an event after
//! each piece of structure decodes:
//!
//! * `DecodeEvent::Header` after the first 32 B — the caller now knows
//!   `num_points` and `sh_degree`, can pre-size GPU buffers.
//! * `DecodeEvent::Toc` after the next ~96 B — every per-stream
//!   compressed/uncompressed size is known.
//! * `DecodeEvent::StreamReady { idx, renderable_now }` six times,
//!   once per ZSTD stream as enough bytes accumulate to decompress it.
//!   `renderable_now = true` on the first event that puts
//!   `fields_present` over the COARSE threshold (positions + alphas +
//!   colors + scales — rotations deliberately excluded; they render as
//!   identity until stream 4 lands). The caller swaps in the partial
//!   scene at that point; later streams fill in real rotations, then
//!   `sh_rest` for view-dependent colour.
//! * `DecodeEvent::Done` after the final stream.

use bytemuck::Zeroable;
use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;

use crate::codec::{
    self, HEADER_BYTES, NUM_STREAMS, NgspHeader, STREAM_IDX_ALPHAS, STREAM_IDX_COLORS,
    STREAM_IDX_POSITIONS, STREAM_IDX_ROTATIONS, STREAM_IDX_SCALES, STREAM_IDX_SH, TocEntry,
};

bitflags::bitflags! {
    /// Which per-splat arrays have decoded so far. Used by
    /// [`PartialGaussians::renderable`] to decide whether the scene
    /// can be drawn at SH-0 quality.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct FieldMask: u8 {
        const POSITIONS = 1 << STREAM_IDX_POSITIONS;
        const ALPHAS    = 1 << STREAM_IDX_ALPHAS;
        const COLORS    = 1 << STREAM_IDX_COLORS;
        const SCALES    = 1 << STREAM_IDX_SCALES;
        const ROTATIONS = 1 << STREAM_IDX_ROTATIONS;
        const SH_REST   = 1 << STREAM_IDX_SH;
        /// Coarse-renderable threshold: positions + alphas + colors +
        /// scales, but NOT rotations. Rotations are the largest, least
        /// compressible SH-0 stream (~1.04× ZSTD ratio) and arrive last
        /// in stream order, so waiting for them delays first-pixel by
        /// their full download. Rendering with identity rotations
        /// (axis-aligned ellipsoids sized by scale) gets a recognizable
        /// frame on glass ~1 stream sooner; the real rotations swap in
        /// when stream 4 lands.
        const COARSE = Self::POSITIONS.bits()
                     | Self::ALPHAS.bits()
                     | Self::COLORS.bits()
                     | Self::SCALES.bits();
        /// Everything required for a full-orientation SH-0 render.
        const SH0 = Self::COARSE.bits() | Self::ROTATIONS.bits();
        const ALL = Self::SH0.bits() | Self::SH_REST.bits();
    }
}

/// Decoded state at some point during streaming. Fields outside
/// `fields_present` are zero-filled (positions = origin, rotation =
/// identity, etc.) so the struct length-invariants from
/// [`gaussamer_types::Gaussians`] always hold.
#[derive(Clone)]
pub struct PartialGaussians {
    pub num_points: usize,
    pub sh_degree: ShDegree,
    pub fields_present: FieldMask,
    pub positions: Vec<Vec3>,
    pub rotation: Vec<[f32; 4]>,
    pub scale: Vec<Vec3>,
    pub opacity: Vec<f32>,
    pub sh_dc: Vec<Vec3>,
    pub sh_rest: Vec<f32>,
}

impl PartialGaussians {
    fn new(header: &NgspHeader) -> Self {
        let n = header.num_points;
        let rest_per = header.sh_degree.rest_floats_per_gaussian();
        // Defaults that keep splats invisible until the real values
        // arrive. The renderer culls anything with `sigmoid(opacity)
        // < 0.01` — `opacity = -100` clears that gate by ~40 orders of
        // magnitude, so until alphas decode no splat is drawn.
        Self {
            num_points: n,
            sh_degree: header.sh_degree,
            fields_present: FieldMask::empty(),
            positions: vec![Vec3::ZERO; n],
            rotation: vec![[1.0, 0.0, 0.0, 0.0]; n],
            scale: vec![Vec3::ZERO; n],
            opacity: vec![-100.0; n],
            sh_dc: vec![Vec3::ZERO; n],
            sh_rest: vec![0.0; n * rest_per],
        }
    }

    /// True once enough fields have arrived to draw a coarse frame:
    /// positions + alphas + colors + scales. Rotations may still be
    /// missing (rendered as identity until stream 4 swaps in the real
    /// ones); `sh_rest` is likewise allowed to be missing — those
    /// coefficients read as zero (constant base colour).
    pub const fn renderable(&self) -> bool {
        self.fields_present.contains(FieldMask::COARSE)
    }

    /// Snapshot the partial state into a renderer-shaped
    /// [`Gaussians`]. Clones the per-splat vectors. Cost scales
    /// linearly with `num_points`; for sutro (~2 M splats, SH-3)
    /// that's ~470 MB of memory and tens of ms.
    pub fn snapshot(&self) -> Gaussians {
        Gaussians::new(
            self.opacity.clone(),
            self.positions.clone(),
            self.rotation.clone(),
            self.scale.clone(),
            self.sh_dc.clone(),
            self.sh_degree,
            self.sh_rest.clone(),
        )
    }

    /// Cheaper variant for the "we just hit FIRST RENDERABLE, want to
    /// launch the viewer" path. Returns a [`Gaussians`] whose
    /// `sh_rest` is set to `sh_degree = 0` so no SH-rest array is
    /// allocated — the renderer reads zero coefficients (DC-only
    /// colour) until the streaming load swaps in the full
    /// `Gaussians` with the real `sh_rest`. Saves the 360 MB
    /// zero-buffer clone on a sutro-class SH-3 scene.
    pub fn snapshot_sh0_only(&self) -> Gaussians {
        Gaussians::new(
            self.opacity.clone(),
            self.positions.clone(),
            self.rotation.clone(),
            self.scale.clone(),
            self.sh_dc.clone(),
            ShDegree::new(0),
            Vec::new(),
        )
    }
}

/// Events emitted by [`StreamingDecoder::extend`]. The caller drives
/// the decoder by feeding byte chunks; the decoder calls back via the
/// returned `Vec<DecodeEvent>` when each structural milestone passes.
#[derive(Clone, Copy, Debug)]
pub enum DecodeEvent {
    /// First 32 B parsed. `num_points` and `sh_degree` are now known;
    /// the renderer can size its GPU buffers.
    Header {
        num_points: usize,
        sh_degree: ShDegree,
    },
    /// All six TOC entries parsed. Sizes for every compressed stream
    /// are now known — useful for a progress bar.
    Toc { total_bytes: u64 },
    /// A compressed stream finished decompressing + decoding. Whether
    /// the scene is now drawable at SH-0 quality is reported up-front
    /// so the caller doesn't have to inspect `fields_present` after
    /// every event.
    StreamReady {
        idx: usize,
        fields_present: FieldMask,
        renderable_now: bool,
    },
    /// Final stream landed; [`StreamingDecoder::partial`] is now
    /// equivalent to [`crate::read_bytes`] on the same file.
    Done,
}

/// One-shot per-file decoder fed by network chunks. Not `Send` —
/// designed to live on the same thread that drives `fetch()` reads.
pub struct StreamingDecoder {
    state: DecoderState,
    bytes_received: u64,
}

enum DecoderState {
    NeedHeader {
        buf: Vec<u8>,
    },
    NeedToc {
        header: NgspHeader,
        buf: Vec<u8>,
    },
    Streaming {
        header: NgspHeader,
        toc: [TocEntry; NUM_STREAMS as usize],
        partial: PartialGaussians,
        // ZSTD-compressed bytes for the in-flight stream. Drained when
        // it reaches `toc[next_idx].compressed_size`.
        stream_buf: Vec<u8>,
        next_idx: usize,
    },
    Done {
        partial: PartialGaussians,
    },
}

impl StreamingDecoder {
    pub fn new() -> Self {
        Self {
            state: DecoderState::NeedHeader {
                buf: Vec::with_capacity(HEADER_BYTES),
            },
            bytes_received: 0,
        }
    }

    /// Total bytes consumed so far. Includes header/TOC and all
    /// per-stream compressed payloads delivered.
    pub const fn bytes_received(&self) -> u64 {
        self.bytes_received
    }

    /// `None` until the header parses. After that, the count + degree.
    pub const fn header(&self) -> Option<(usize, ShDegree)> {
        match &self.state {
            DecoderState::NeedHeader { .. } => None,
            DecoderState::NeedToc { header, .. } | DecoderState::Streaming { header, .. } => {
                Some((header.num_points, header.sh_degree))
            }
            DecoderState::Done { partial } => Some((partial.num_points, partial.sh_degree)),
        }
    }

    /// Snapshot view into the partial decode. `None` until at least
    /// the header has parsed.
    pub const fn partial(&self) -> Option<&PartialGaussians> {
        match &self.state {
            DecoderState::Streaming { partial, .. } | DecoderState::Done { partial } => {
                Some(partial)
            }
            _ => None,
        }
    }

    pub const fn is_done(&self) -> bool {
        matches!(self.state, DecoderState::Done { .. })
    }

    /// Take the partial state + any in-flight compressed bytes for the
    /// next stream out of an SH-0-renderable decoder, destroying it.
    /// The returned `pending_stream_buf` is the chunks-so-far for the
    /// stream the decoder was mid-way through (typically the SH-rest
    /// stream right after FIRST RENDERABLE fires) — callers append
    /// further network bytes to it before decoding.
    ///
    /// Used by the streaming web flow to hand both the already-decoded
    /// SH-0 arrays AND the start-of-SH-rest bytes the last phase-1
    /// chunk spilled into a worker thread.
    pub fn take_partial(&mut self) -> Option<(PartialGaussians, Vec<u8>)> {
        let state = std::mem::replace(
            &mut self.state,
            DecoderState::NeedHeader { buf: Vec::new() },
        );
        match state {
            DecoderState::Streaming {
                partial,
                stream_buf,
                ..
            } => Some((partial, stream_buf)),
            DecoderState::Done { partial } => Some((partial, Vec::new())),
            other => {
                self.state = other;
                None
            }
        }
    }

    /// Compressed-byte budget for the SH-rest stream, derived from the
    /// TOC parsed at header time. Phase-2 callers use this to know how
    /// many bytes to accumulate before dispatching the heavy decode.
    pub const fn sh_rest_stream_size(&self) -> Option<(usize, usize)> {
        match &self.state {
            DecoderState::Streaming { toc, .. } => {
                let e = toc[STREAM_IDX_SH];
                Some((e.compressed_size, e.uncompressed_size))
            }
            _ => None,
        }
    }

    /// Compressed + uncompressed byte budget for the rotations stream.
    /// The coarse-render path fires FIRST RENDERABLE before rotations
    /// land, so the phase-2 tail reader needs this to know where the
    /// rotations stream ends and the SH stream begins.
    pub const fn rotation_stream_size(&self) -> Option<(usize, usize)> {
        match &self.state {
            DecoderState::Streaming { toc, .. } => {
                let e = toc[STREAM_IDX_ROTATIONS];
                Some((e.compressed_size, e.uncompressed_size))
            }
            _ => None,
        }
    }

    /// Consume a finished decoder and move its decoded field arrays
    /// into a [`Gaussians`] without cloning. Saves the ~470 MB
    /// vector-clone the eager `partial().snapshot()` path would do
    /// on a sutro-class SH-3 scene. Panics if called before
    /// [`DecodeEvent::Done`] fires.
    pub fn into_gaussians(self) -> Gaussians {
        match self.state {
            DecoderState::Done { partial } => {
                assert!(
                    partial.fields_present.contains(FieldMask::ALL),
                    "into_gaussians called with fields_present = {:?}",
                    partial.fields_present
                );
                Gaussians::new(
                    partial.opacity,
                    partial.positions,
                    partial.rotation,
                    partial.scale,
                    partial.sh_dc,
                    partial.sh_degree,
                    partial.sh_rest,
                )
            }
            _ => panic!("into_gaussians called before stream completed"),
        }
    }

    /// Total file bytes the decoder still expects to consume (header +
    /// TOC + every compressed stream). Returns `None` until the TOC
    /// has parsed.
    pub fn total_bytes(&self) -> Option<u64> {
        let (header, toc) = match &self.state {
            DecoderState::Streaming { header, toc, .. } => (header, toc),
            _ => return None,
        };
        let stream_total: usize = toc.iter().map(|e| e.compressed_size).sum();
        Some((header.toc_byte_offset + 16 * NUM_STREAMS as usize + stream_total) as u64)
    }

    /// Consume a chunk of network bytes. Returns every event that
    /// fired during this call; an empty vec means "more bytes
    /// needed". Calls after [`DecodeEvent::Done`] panic (the file is
    /// over).
    pub fn extend(&mut self, mut chunk: &[u8]) -> Vec<DecodeEvent> {
        self.bytes_received += chunk.len() as u64;
        let mut events = Vec::new();
        // Drain the chunk one state at a time. Each branch may advance
        // the state machine and return some of the chunk untouched for
        // the next branch to consume.
        while !chunk.is_empty() {
            let consumed = self.advance_one(chunk, &mut events);
            assert!(consumed > 0, "streaming decoder stalled");
            chunk = &chunk[consumed..];
        }
        events
    }

    fn advance_one(&mut self, chunk: &[u8], events: &mut Vec<DecodeEvent>) -> usize {
        match &mut self.state {
            DecoderState::NeedHeader { buf } => {
                let want = HEADER_BYTES - buf.len();
                let take = want.min(chunk.len());
                buf.extend_from_slice(&chunk[..take]);
                if buf.len() == HEADER_BYTES {
                    let header = codec::parse_header(buf);
                    events.push(DecodeEvent::Header {
                        num_points: header.num_points,
                        sh_degree: header.sh_degree,
                    });
                    self.state = DecoderState::NeedToc {
                        header,
                        buf: Vec::with_capacity(16 * NUM_STREAMS as usize),
                    };
                }
                take
            }
            DecoderState::NeedToc { header, buf } => {
                let toc_bytes = 16 * NUM_STREAMS as usize;
                let want = toc_bytes - buf.len();
                let take = want.min(chunk.len());
                buf.extend_from_slice(&chunk[..take]);
                if buf.len() == toc_bytes {
                    // parse_toc expects file-offset bytes; prepend a
                    // header-sized zero pad so its slice indices work.
                    let mut framed = vec![0u8; header.toc_byte_offset];
                    framed.extend_from_slice(buf);
                    let toc = codec::parse_toc(&framed, header);
                    let total: usize = header.toc_byte_offset
                        + toc_bytes
                        + toc.iter().map(|e| e.compressed_size).sum::<usize>();
                    events.push(DecodeEvent::Toc {
                        total_bytes: total as u64,
                    });
                    let partial = PartialGaussians::new(header);
                    self.state = DecoderState::Streaming {
                        header: *header,
                        toc,
                        partial,
                        stream_buf: Vec::new(),
                        next_idx: 0,
                    };
                }
                take
            }
            DecoderState::Streaming {
                header,
                toc,
                partial,
                stream_buf,
                next_idx,
            } => {
                let entry = toc[*next_idx];
                let want = entry.compressed_size - stream_buf.len();
                let take = want.min(chunk.len());
                stream_buf.extend_from_slice(&chunk[..take]);
                if stream_buf.len() == entry.compressed_size {
                    let raw = codec::decompress(stream_buf, entry.uncompressed_size);
                    apply_stream(*next_idx, &raw, partial, header);
                    let bit = match *next_idx {
                        STREAM_IDX_POSITIONS => FieldMask::POSITIONS,
                        STREAM_IDX_ALPHAS => FieldMask::ALPHAS,
                        STREAM_IDX_COLORS => FieldMask::COLORS,
                        STREAM_IDX_SCALES => FieldMask::SCALES,
                        STREAM_IDX_ROTATIONS => FieldMask::ROTATIONS,
                        STREAM_IDX_SH => FieldMask::SH_REST,
                        _ => unreachable!(),
                    };
                    let was_renderable = partial.fields_present.contains(FieldMask::COARSE);
                    partial.fields_present |= bit;
                    let renderable_now =
                        !was_renderable && partial.fields_present.contains(FieldMask::COARSE);
                    events.push(DecodeEvent::StreamReady {
                        idx: *next_idx,
                        fields_present: partial.fields_present,
                        renderable_now,
                    });
                    stream_buf.clear();
                    *next_idx += 1;
                    if *next_idx >= NUM_STREAMS as usize {
                        events.push(DecodeEvent::Done);
                        self.state = DecoderState::Done {
                            partial: partial.clone(),
                        };
                    }
                }
                take
            }
            DecoderState::Done { .. } => {
                panic!("StreamingDecoder::extend called after Done")
            }
        }
    }
}

impl Default for StreamingDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper for the streaming web flow's phase 2: take the compressed
/// SH-rest stream, decompress + dequantize, return the dequantized
/// `Vec<f32>` ready to live on a [`Gaussians.sh_rest`].
///
/// Called from a `rayon::spawn` so the heavy ZSTD decode + u8→f32
/// conversion runs on a worker thread instead of the main thread —
/// the viewer's redraw loop keeps rendering uninterrupted during the
/// ~600-1000 ms it takes to land the SH-rest stream over the wire.
pub fn decode_sh_rest(
    compressed: &[u8],
    uncompressed_size: usize,
    count: usize,
    sh_degree: ShDegree,
) -> Vec<f32> {
    let raw = codec::decompress(compressed, uncompressed_size);
    let rest_per = sh_degree.rest_floats_per_gaussian();
    codec::decode_sh(&raw, count, rest_per)
}

/// Decompress + decode the rotations stream. Used by the coarse-render
/// streaming path, which fires FIRST RENDERABLE before rotations land
/// (identity rotations until then) and swaps the real ones in once this
/// returns.
pub fn decode_rotations_stream(
    compressed: &[u8],
    uncompressed_size: usize,
    count: usize,
) -> Vec<[f32; 4]> {
    let raw = codec::decompress(compressed, uncompressed_size);
    codec::decode_rotations(&raw, count)
}

/// Decode one decompressed stream into the matching field of `partial`.
fn apply_stream(idx: usize, raw: &[u8], partial: &mut PartialGaussians, header: &NgspHeader) {
    let n = header.num_points;
    match idx {
        STREAM_IDX_POSITIONS => {
            partial.positions = codec::decode_positions(raw, n, header.fixed_scale);
        }
        STREAM_IDX_ALPHAS => {
            partial.opacity = codec::decode_alphas(raw, n);
        }
        STREAM_IDX_COLORS => {
            partial.sh_dc = codec::decode_colors(raw, n);
        }
        STREAM_IDX_SCALES => {
            partial.scale = codec::decode_scales(raw, n);
        }
        STREAM_IDX_ROTATIONS => {
            partial.rotation = codec::decode_rotations(raw, n);
        }
        STREAM_IDX_SH => {
            let rest_per = header.sh_degree.rest_floats_per_gaussian();
            partial.sh_rest = codec::decode_sh(raw, n, rest_per);
        }
        _ => unreachable!(),
    }
}

// Silence the otherwise-unused bytemuck import on wasm. The bound
// proves the `Zeroable` traits we rely on indirectly (Vec3, [f32; 4])
// stay zeroable.
#[allow(dead_code)]
const fn _zeroable_sanity() {
    const fn assert_zeroable<T: Zeroable>() {}
    assert_zeroable::<Vec3>();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_gaussians(count: usize) -> Gaussians {
        let positions: Vec<Vec3> = (0..count)
            .map(|i| {
                let f = i as f32 * 0.01;
                Vec3::new(f.sin() * 5.0, f.cos() * 5.0, f * 0.1)
            })
            .collect();
        let rotation: Vec<[f32; 4]> = (0..count)
            .map(|i| {
                let t = i as f32 * 0.05;
                let s = (t / 2.0).sin();
                let c = (t / 2.0).cos();
                [c, s * 0.5, s * 0.4, s * 0.3]
            })
            .collect();
        let scale: Vec<Vec3> = (0..count).map(|_| Vec3::new(-1.0, 0.0, 0.5)).collect();
        let opacity: Vec<f32> = (0..count)
            .map(|i| (i as f32 / count as f32) * 2.0 - 1.0)
            .collect();
        let sh_dc: Vec<Vec3> = (0..count).map(|_| Vec3::new(0.4, -0.2, 0.7)).collect();
        let rest_per = ShDegree::new(3).rest_floats_per_gaussian();
        let sh_rest: Vec<f32> = (0..count * rest_per)
            .map(|i| (i as f32 * 0.001).sin())
            .collect();
        Gaussians::new(
            opacity,
            positions,
            rotation,
            scale,
            sh_dc,
            ShDegree::new(3),
            sh_rest,
        )
    }

    fn drain_chunks(bytes: &[u8], chunk_size: usize) -> (StreamingDecoder, Vec<DecodeEvent>) {
        let mut dec = StreamingDecoder::new();
        let mut all = Vec::new();
        let mut cursor = 0;
        while cursor < bytes.len() {
            let end = (cursor + chunk_size).min(bytes.len());
            all.extend(dec.extend(&bytes[cursor..end]));
            cursor = end;
        }
        (dec, all)
    }

    #[test]
    fn streaming_matches_eager_decode() {
        let g = synth_gaussians(257);
        let bytes = codec::encode(&g);
        let (dec, events) = drain_chunks(&bytes, 1024);
        let event_kinds: Vec<&'static str> = events
            .iter()
            .map(|e| match e {
                DecodeEvent::Header { .. } => "header",
                DecodeEvent::Toc { .. } => "toc",
                DecodeEvent::StreamReady { .. } => "stream",
                DecodeEvent::Done => "done",
            })
            .collect();
        assert_eq!(
            event_kinds,
            &[
                "header", "toc", "stream", "stream", "stream", "stream", "stream", "stream", "done"
            ]
        );
        let partial = dec.partial().unwrap();
        assert_eq!(partial.fields_present, FieldMask::ALL);
        let eager = crate::read_bytes(&bytes);
        for i in [0, 1, 100, 256] {
            assert!((partial.positions[i] - eager.positions[i]).length() < 1e-3);
            assert!((partial.opacity[i] - eager.opacity[i]).abs() < 0.05);
        }
    }

    #[test]
    fn renderable_flips_after_scales_stream() {
        let g = synth_gaussians(64);
        let bytes = codec::encode(&g);
        let mut dec = StreamingDecoder::new();
        let events = dec.extend(&bytes);
        // The `renderable_now = true` flag should fire exactly once, on
        // the scales stream (the 4th `StreamReady`) — the coarse
        // threshold deliberately does NOT wait for rotations.
        let renderable_events: Vec<usize> = events
            .iter()
            .filter_map(|e| match e {
                DecodeEvent::StreamReady {
                    renderable_now: true,
                    idx,
                    ..
                } => Some(*idx),
                _ => None,
            })
            .collect();
        assert_eq!(renderable_events, vec![STREAM_IDX_SCALES]);
    }

    #[test]
    fn one_byte_at_a_time() {
        let g = synth_gaussians(33);
        let bytes = codec::encode(&g);
        let (dec, events) = drain_chunks(&bytes, 1);
        let n_streams = events
            .iter()
            .filter(|e| matches!(e, DecodeEvent::StreamReady { .. }))
            .count();
        assert_eq!(n_streams, 6);
        assert!(dec.is_done());
    }
}
