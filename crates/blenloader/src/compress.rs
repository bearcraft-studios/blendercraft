// SPDX-FileCopyrightText: 2021 Blender Authors
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenlib/intern/filereader_zstd.cc (v5.3.1): the seek table at the
// end of compressed .blend files. Unlike the original, which decompresses frame by frame on
// demand, all frames are decompressed at once, in parallel, straight into their place in one
// buffer.

use rayon::prelude::*;
use std::io::Read;

/// How the file on disk was stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    None,
    /// gzip, written by 2.80 to 2.93.
    Gzip,
    /// zstd, written from 3.0 on; `frames` is the number of independently decodable frames found
    /// in the seek table (0 when there was none and the stream was decoded in one go).
    Zstd {
        frames: usize,
    },
}

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const SEEKABLE_MAGIC: u32 = 0x8F92_EAB1;
const SKIPPABLE_SEEK_MAGIC: u32 = 0x184D_2A5E;

fn u32_at(d: &[u8], at: usize) -> Option<u32> {
    let b: [u8; 4] = d.get(at..at.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(b))
}

/// One frame: its compressed byte range and its decompressed size.
#[derive(Debug, Clone, Copy)]
struct Frame {
    c_start: usize,
    c_len: usize,
    u_len: usize,
}

/// `zstd_read_seek_table`: the frames listed in the seekable-format footer, if any.
fn zstd_seek_table(d: &[u8]) -> Option<Vec<Frame>> {
    let n = d.len();
    if n < 17 || u32_at(d, n - 4)? != SEEKABLE_MAGIC {
        return None;
    }
    let flags = *d.get(n - 5)?;
    let has_checksums = flags & 0x80 != 0;
    if flags & 0x60 != 0 {
        return None;
    }
    let frames_num = usize::try_from(u32_at(d, n - 9)?).ok()?;
    let entry = if has_checksums { 12 } else { 8 };
    let expected_frame_length = frames_num.checked_mul(entry)?.checked_add(9)?;
    let frame_start_ofs = expected_frame_length.checked_add(8)?;
    let seek_frame_start = n.checked_sub(frame_start_ofs)?;
    if seek_frame_start < frames_num.checked_mul(8)? {
        return None;
    }
    if u32_at(d, seek_frame_start)? != SKIPPABLE_SEEK_MAGIC
        || usize::try_from(u32_at(d, seek_frame_start + 4)?).ok()? != expected_frame_length
    {
        return None;
    }
    let mut frames = Vec::with_capacity(frames_num);
    let mut c_ofs = 0usize;
    let mut at = seek_frame_start + 8;
    for _ in 0..frames_num {
        let c_len = usize::try_from(u32_at(d, at)?).ok()?;
        let u_len = usize::try_from(u32_at(d, at + 4)?).ok()?;
        frames.push(Frame { c_start: c_ofs, c_len, u_len });
        c_ofs = c_ofs.checked_add(c_len)?;
        at += entry;
    }
    // The frames must exactly fill the space before the seek table.
    (c_ofs == seek_frame_start).then_some(frames)
}

/// The length of the file header (12 or 17 bytes) from a file's first bytes.
#[must_use]
pub fn header_len(prefix: &[u8]) -> usize {
    if matches!(prefix.get(7), Some(b'_' | b'-')) { 12 } else { 17 }
}

/// An empty buffer for a file of about `capacity` bytes, already holding `base` padding bytes
/// chosen so that the blocks after a `header_len`-byte header start 16-byte aligned. Then arrays
/// inside blocks can be borrowed as `f32`/`i32` slices instead of copied (the 17-byte header of
/// 5.0 files would otherwise leave every block misaligned).
#[must_use]
pub fn aligned_buffer(capacity: usize, header_len: usize) -> (Vec<u8>, usize) {
    let mut v: Vec<u8> = Vec::with_capacity(capacity + 16);
    let addr = v.as_ptr() as usize;
    let base = (16 - (addr + header_len) % 16) % 16;
    v.resize(base, 0);
    (v, base)
}

/// Copies plain file bytes into an aligned buffer.
fn realign(raw: &[u8]) -> (Vec<u8>, usize) {
    let (mut v, base) = aligned_buffer(raw.len(), header_len(raw));
    v.extend_from_slice(raw);
    (v, base)
}

/// The first decompressed bytes of a stream, enough for the header.
fn prefix(mut r: impl Read) -> std::io::Result<Vec<u8>> {
    let mut p = Vec::with_capacity(17);
    r.by_ref().take(17).read_to_end(&mut p)?;
    Ok(p)
}

/// Decompresses a whole file read from disk, whatever its compression, into an aligned buffer.
/// Returns the buffer, the offset of the file's first byte in it, and the compression found.
pub fn decompress(raw: Vec<u8>) -> std::io::Result<(Vec<u8>, usize, Compression)> {
    if raw.starts_with(&ZSTD_MAGIC) {
        if let Some(frames) = zstd_seek_table(&raw) {
            let total: usize = frames.iter().map(|f| f.u_len).sum();
            let hl = header_len(&prefix(zstd::stream::read::Decoder::new(raw.as_slice())?)?);
            let (mut out, base) = aligned_buffer(total, hl);
            out.resize(base + total, 0);
            // Hand each frame its own disjoint slice of the output.
            let mut slices = Vec::with_capacity(frames.len());
            let mut rest: &mut [u8] = out.get_mut(base..).unwrap_or_default();
            for f in &frames {
                let n = f.u_len.min(rest.len());
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
                slices.push((f, head));
                rest = tail;
            }
            slices.into_par_iter().try_for_each(|(f, dst)| -> std::io::Result<()> {
                let src = raw.get(f.c_start..f.c_start + f.c_len).ok_or_else(|| bad("frame out of range"))?;
                let got = zstd::bulk::decompress_to_buffer(src, dst)?;
                if got == f.u_len { Ok(()) } else { Err(bad("frame size mismatch")) }
            })?;
            return Ok((out, base, Compression::Zstd { frames: frames.len() }));
        }
        let out = zstd::stream::decode_all(raw.as_slice())?;
        let (v, base) = realign(&out);
        return Ok((v, base, Compression::Zstd { frames: 0 }));
    }
    if raw.starts_with(&GZIP_MAGIC) {
        let hl = header_len(&prefix(flate2::read::GzDecoder::new(raw.as_slice()))?);
        let (mut out, base) = aligned_buffer(raw.len().saturating_mul(4), hl);
        flate2::read::MultiGzDecoder::new(raw.as_slice()).read_to_end(&mut out)?;
        return Ok((out, base, Compression::Gzip));
    }
    let (v, base) = realign(&raw);
    Ok((v, base, Compression::None))
}

fn bad(msg: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_bytes_pass_through() {
        let (out, base, c) = decompress(b"BLENDER-v405rest".to_vec()).unwrap();
        assert_eq!(c, Compression::None);
        assert_eq!(&out[base..], b"BLENDER-v405rest");
        // The blocks after the 12-byte header start 16-byte aligned.
        assert_eq!((out[base..].as_ptr() as usize + 12) % 16, 0);
    }

    #[test]
    fn reads_a_seekable_multi_frame_stream() {
        // Two frames and a seek table, as the original writes them.
        let a = vec![7u8; 100_000];
        let b = vec![9u8; 50_000];
        let fa = zstd::bulk::compress(&a, 3).unwrap();
        let fb = zstd::bulk::compress(&b, 3).unwrap();
        let mut file = Vec::new();
        file.extend_from_slice(&fa);
        file.extend_from_slice(&fb);
        let frames_num = 2u32;
        file.extend_from_slice(&SKIPPABLE_SEEK_MAGIC.to_le_bytes());
        file.extend_from_slice(&(frames_num * 8 + 9).to_le_bytes());
        for (c, u) in [(fa.len(), a.len()), (fb.len(), b.len())] {
            file.extend_from_slice(&(c as u32).to_le_bytes());
            file.extend_from_slice(&(u as u32).to_le_bytes());
        }
        file.extend_from_slice(&frames_num.to_le_bytes());
        file.push(0);
        file.extend_from_slice(&SEEKABLE_MAGIC.to_le_bytes());
        let (out, base, c) = decompress(file).unwrap();
        assert_eq!(c, Compression::Zstd { frames: 2 });
        let out = &out[base..];
        assert_eq!(out.len(), 150_000);
        assert!(out[..100_000].iter().all(|&x| x == 7));
        assert!(out[100_000..].iter().all(|&x| x == 9));
    }
}
