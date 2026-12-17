// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2025 Blender Authors
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenloader_core/intern/blo_core_blend_header.cc,
// blo_core_bhead.cc and the block bookkeeping of source/blender/blenloader/intern/readfile.cc
// (v5.3.1).

//! Reading .blend files.
//!
//! A .blend file is a header, a list of blocks and, last, the `DNA1` block that describes every
//! struct type in the file. Each block has a code (`OB\0\0` for an object, `DATA` for data owned
//! by the ID before it...), the struct type of its contents, a count, and the memory address the
//! data had when it was written: pointers inside structs hold such addresses, so following a
//! pointer means finding the block written at that address.
//!
//! Unlike the original, which copies every block into its own allocation and rewrites the
//! pointers, this reader keeps the whole file in one buffer and hands out views into it
//! (zero-copy): opening a file is reading it, decompressing it and indexing its blocks.

mod compress;
mod mmap;

pub use compress::Compression;
pub use makesdna::{Member, Prim, Sdna, Struct};

use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::fmt;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Debug)]
pub enum BlendError {
    Io(std::io::Error),
    /// Not a .blend file at all.
    NotBlend,
    /// A .blend file this reader can't read (yet), e.g. a big-endian one.
    Unsupported(String),
    /// The file is damaged.
    Corrupt(String),
}

impl fmt::Display for BlendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BlendError::Io(e) => write!(f, "read error: {e}"),
            BlendError::NotBlend => write!(f, "not a .blend file"),
            BlendError::Unsupported(s) => write!(f, "unsupported .blend file: {s}"),
            BlendError::Corrupt(s) => write!(f, "damaged .blend file: {s}"),
        }
    }
}

impl std::error::Error for BlendError {}

impl From<std::io::Error> for BlendError {
    fn from(e: std::io::Error) -> Self {
        BlendError::Io(e)
    }
}

/// The decoded file header (`BlenderHeader`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// 4 or 8.
    pub pointer_size: usize,
    /// The writing program's file version, e.g. 280 for 2.80 or 503 for 5.3.
    pub version: u32,
    /// The low-level format: 0 for the 12-byte header, 1 for the 17-byte one (5.0 on).
    pub format_version: u32,
    /// Size of the header in bytes.
    pub size: usize,
}

/// `BLO_readfile_blender_header_decode`.
pub fn decode_header(d: &[u8]) -> Result<Header, BlendError> {
    if !d.starts_with(b"BLENDER") {
        return Err(BlendError::NotBlend);
    }
    let byte = |i: usize| d.get(i).copied().unwrap_or(0);
    let digits = |r: std::ops::Range<usize>| -> Option<u32> {
        let s = d.get(r)?;
        if !s.iter().all(u8::is_ascii_digit) {
            return None;
        }
        std::str::from_utf8(s).ok()?.parse().ok()
    };
    match byte(7) {
        b'_' | b'-' => {
            let pointer_size = if byte(7) == b'_' { 4 } else { 8 };
            match byte(8) {
                b'v' => {}
                b'V' => return Err(BlendError::Unsupported("big-endian file".into())),
                _ => return Err(BlendError::Unsupported("unknown header".into())),
            }
            let version = digits(9..12).ok_or_else(|| BlendError::Unsupported("bad version".into()))?;
            Ok(Header { pointer_size, version, format_version: 0, size: 12 })
        }
        _ => {
            // "BLENDER" + header size (2 digits) + '-' + format version (2 digits) + 'v' + version.
            let size = digits(7..9).ok_or_else(|| BlendError::Unsupported("unknown header".into()))? as usize;
            let format_version = digits(10..12).ok_or_else(|| BlendError::Unsupported("unknown header".into()))?;
            if size != 17 || byte(9) != b'-' || format_version != 1 {
                return Err(BlendError::Unsupported(format!("header format {format_version}, size {size}")));
            }
            if byte(12) != b'v' {
                return Err(BlendError::Unsupported("big-endian file".into()));
            }
            let version = digits(13..17).ok_or_else(|| BlendError::Unsupported("bad version".into()))?;
            Ok(Header { pointer_size: 8, version, format_version, size })
        }
    }
}

/// A block header (`BHead`), with where its data starts in the file buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BHead {
    pub code: [u8; 4],
    pub sdna_index: u32,
    /// The address the data had when written.
    pub old: u64,
    pub len: usize,
    pub nr: usize,
    pub data_offset: usize,
}

impl BHead {
    /// ID blocks have two-letter codes (`OB\0\0`, `ME\0\0`...).
    #[must_use]
    pub fn is_id(&self) -> bool {
        self.code[2] == 0 && self.code[3] == 0 && self.code[0] != 0
    }

    #[must_use]
    pub fn code_str(&self) -> String {
        self.code.iter().take_while(|&&b| b != 0).map(|&b| char::from(b)).collect()
    }
}

/// Where the file's bytes live.
enum Storage {
    Owned(Vec<u8>),
    Mapped(mmap::Mapped),
}

impl Storage {
    fn bytes(&self) -> &[u8] {
        match self {
            Storage::Owned(v) => v,
            Storage::Mapped(m) => m.bytes(),
        }
    }
}

/// Uncompressed files at least this big are memory mapped rather than read.
const MMAP_MIN: usize = 64 << 20;

/// How long each step of opening took.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenTimings {
    pub read: Duration,
    pub decompress: Duration,
    pub index: Duration,
}

const NO_SCOPE: u32 = u32::MAX;

/// An open .blend file.
pub struct BlendFile {
    pub header: Header,
    pub compression: Compression,
    pub timings: OpenTimings,
    pub sdna: Sdna,
    /// The decompressed file, from `base` on (the bytes before are alignment padding).
    data: Storage,
    base: usize,
    blocks: Vec<BHead>,
    /// Per block: the block index of the ID (or other top-level block) owning it.
    scope: Vec<u32>,
    ids_by_old: FxHashMap<u64, u32>,
    data_by_scope_old: FxHashMap<(u32, u64), u32>,
    /// Fallback for pointers that cross ID scopes (unique addresses in older files).
    data_by_old: FxHashMap<u64, u32>,
}

impl BlendFile {
    /// Reads, decompresses and indexes a file. An uncompressed file is read straight into an
    /// aligned buffer (no second copy).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, BlendError> {
        use std::io::{Read, Seek, SeekFrom};
        let t0 = Instant::now();
        let mut f = std::fs::File::open(path)?;
        let len = usize::try_from(f.metadata()?.len()).unwrap_or(0);
        let mut head = Vec::with_capacity(17);
        f.by_ref().take(17).read_to_end(&mut head)?;
        f.seek(SeekFrom::Start(0))?;
        // Only files whose blocks all land 4-byte aligned in place can be used mapped: the
        // 12-byte header with padded blocks, up to 4.4 (4.5 stopped padding strings, 5.0 has a
        // 17-byte header). Others are read and their blocks realigned (see `realign_blocks`).
        let mappable = compress::header_len(&head) == 12
            && head.get(9..12).and_then(|v| std::str::from_utf8(v).ok()?.parse::<u32>().ok()).is_some_and(|v| v < 405);
        if head.starts_with(b"BLENDER") && len >= MMAP_MIN && mappable {
            let map = mmap::Mapped::new(&f)?;
            let read = t0.elapsed();
            let timings = OpenTimings { read, ..Default::default() };
            return Self::index(Storage::Mapped(map), 0, Compression::None, timings);
        }
        if head.starts_with(b"BLENDER") {
            let (mut buf, base) = compress::aligned_buffer(len, compress::header_len(&head));
            f.read_to_end(&mut buf)?;
            let read = t0.elapsed();
            return Self::index(
                Storage::Owned(buf),
                base,
                Compression::None,
                OpenTimings { read, ..Default::default() },
            );
        }
        let mut raw = Vec::with_capacity(len);
        f.read_to_end(&mut raw)?;
        let read = t0.elapsed();
        let mut file = Self::from_bytes(raw)?;
        file.timings.read = read;
        Ok(file)
    }

    /// Decompresses and indexes a file already in memory.
    pub fn from_bytes(raw: Vec<u8>) -> Result<Self, BlendError> {
        let t0 = Instant::now();
        let (data, base, compression) = compress::decompress(raw)?;
        let decompress = t0.elapsed();
        Self::index(Storage::Owned(data), base, compression, OpenTimings { decompress, ..Default::default() })
    }

    /// Indexes the blocks of a decompressed file held in `data` from `base` on.
    fn index(
        mut storage: Storage,
        base: usize,
        compression: Compression,
        timings: OpenTimings,
    ) -> Result<Self, BlendError> {
        let t1 = Instant::now();
        let (header, mut blocks) = {
            let data = storage.bytes();
            let header = decode_header(data.get(base..).unwrap_or(&[]))?;
            (header, read_bheads(data, base + header.size, &header)?)
        };
        if let Storage::Owned(v) = &mut storage {
            realign_blocks(v, &mut blocks);
        }
        let data = storage.bytes();
        let dna = blocks
            .iter()
            .rev()
            .find(|b| &b.code == b"DNA1")
            .ok_or_else(|| BlendError::Corrupt("no DNA1 block".into()))?;
        let dna_bytes = data
            .get(dna.data_offset..dna.data_offset + dna.len)
            .ok_or_else(|| BlendError::Corrupt("DNA1 out of range".into()))?;
        let sdna = Sdna::parse(dna_bytes, header.pointer_size).map_err(|e| BlendError::Corrupt(e.to_string()))?;

        let mut scope = Vec::with_capacity(blocks.len());
        let mut ids_by_old = FxHashMap::default();
        let mut data_by_scope_old = FxHashMap::default();
        let mut data_by_old = FxHashMap::default();
        let mut owner = NO_SCOPE;
        for (i, b) in blocks.iter().enumerate() {
            let i = i as u32;
            if &b.code == b"DATA" {
                scope.push(owner);
                data_by_scope_old.insert((owner, b.old), i);
                data_by_old.entry(b.old).or_insert(i);
            } else {
                owner = i;
                scope.push(i);
                if b.is_id() {
                    ids_by_old.insert(b.old, i);
                }
            }
        }
        let index = t1.elapsed();
        Ok(Self {
            header,
            compression,
            timings: OpenTimings { index, ..timings },
            sdna,
            data: storage,
            base,
            blocks,
            scope,
            ids_by_old,
            data_by_scope_old,
            data_by_old,
        })
    }

    #[must_use]
    pub fn blocks(&self) -> &[BHead] {
        &self.blocks
    }

    /// The decompressed size in bytes.
    #[must_use]
    pub fn size(&self) -> usize {
        self.data.bytes().len().saturating_sub(self.base)
    }

    /// The whole decompressed file.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.data.bytes().get(self.base..).unwrap_or(&[])
    }

    #[must_use]
    pub fn block(&self, index: u32) -> Option<BlockRef<'_>> {
        ((index as usize) < self.blocks.len()).then_some(BlockRef { file: self, index })
    }

    /// All ID blocks with the given two-letter code, e.g. `*b"OB"`.
    pub fn ids(&self, code: [u8; 2]) -> impl Iterator<Item = BlockRef<'_>> + '_ {
        self.blocks.iter().enumerate().filter_map(move |(i, b)| {
            (b.code == [code[0], code[1], 0, 0]).then_some(BlockRef { file: self, index: i as u32 })
        })
    }

    /// Follows a pointer written inside the block scope `scope`.
    #[must_use]
    pub fn resolve(&self, scope: u32, ptr: u64) -> Option<BlockRef<'_>> {
        if ptr == 0 {
            return None;
        }
        let index = self
            .data_by_scope_old
            .get(&(scope, ptr))
            .or_else(|| self.ids_by_old.get(&ptr))
            .or_else(|| self.data_by_old.get(&ptr))?;
        Some(BlockRef { file: self, index: *index })
    }
}

/// Block data alignment after [`realign_blocks`].
const BLOCK_ALIGN: usize = 16;

/// Moves every block's data to a 16-byte aligned position in the buffer, when any is not. From
/// 4.5 on, strings are written unpadded, so the blocks after the first odd-length one sit at any
/// byte offset; the original copies every block into its own allocation anyway. Here one pass
/// moves the data in place (back to front, so nothing is overwritten before it moves), and from
/// then on arrays in blocks can be borrowed as `f32`/`i32` slices.
fn realign_blocks(v: &mut Vec<u8>, blocks: &mut [BHead]) {
    let misaligned = |addr: usize, b: &BHead| b.len > 0 && !(addr + b.data_offset).is_multiple_of(BLOCK_ALIGN);
    if !blocks.iter().any(|b| misaligned(v.as_ptr() as usize, b)) {
        return;
    }
    // Room for the padding first: the address must not change after the offsets are chosen.
    v.reserve(blocks.len() * BLOCK_ALIGN);
    let addr = v.as_ptr() as usize;
    let mut shift = 0usize;
    let mut moves = Vec::with_capacity(blocks.len());
    for b in blocks.iter_mut() {
        let old = b.data_offset;
        let want = old + shift;
        let new = want + (BLOCK_ALIGN - (addr + want) % BLOCK_ALIGN) % BLOCK_ALIGN;
        shift = new - old;
        moves.push((old, new, b.len));
        b.data_offset = new;
    }
    let end = moves.iter().map(|&(_, new, len)| new + len).max().unwrap_or(0).max(v.len());
    v.resize(end, 0);
    for &(old, new, len) in moves.iter().rev() {
        if new != old {
            v.copy_within(old..old + len, new);
        }
    }
}

fn rd<const N: usize>(d: &[u8], at: usize) -> Option<[u8; N]> {
    d.get(at..at.checked_add(N)?)?.try_into().ok()
}

/// `BLO_readfile_read_bhead` for every block, up to `ENDB`.
fn read_bheads(d: &[u8], start: usize, h: &Header) -> Result<Vec<BHead>, BlendError> {
    let mut blocks = Vec::new();
    let mut at = start;
    let corrupt = |s: &str| BlendError::Corrupt(s.to_owned());
    while let Some(code) = rd::<4>(d, at) {
        let (sdna_index, old, len, nr, size) = match (h.pointer_size, h.format_version) {
            (8, 1) => {
                let sdna = i32::from_le_bytes(rd(d, at + 4).ok_or_else(|| corrupt("bhead"))?);
                let old = u64::from_le_bytes(rd(d, at + 8).ok_or_else(|| corrupt("bhead"))?);
                let len = i64::from_le_bytes(rd(d, at + 16).ok_or_else(|| corrupt("bhead"))?);
                let nr = i64::from_le_bytes(rd(d, at + 24).ok_or_else(|| corrupt("bhead"))?);
                (sdna, old, len, nr, 32)
            }
            (8, _) => {
                let len = i32::from_le_bytes(rd(d, at + 4).ok_or_else(|| corrupt("bhead"))?);
                let old = u64::from_le_bytes(rd(d, at + 8).ok_or_else(|| corrupt("bhead"))?);
                let sdna = i32::from_le_bytes(rd(d, at + 16).ok_or_else(|| corrupt("bhead"))?);
                let nr = i32::from_le_bytes(rd(d, at + 20).ok_or_else(|| corrupt("bhead"))?);
                (sdna, old, i64::from(len), i64::from(nr), 24)
            }
            _ => {
                let len = i32::from_le_bytes(rd(d, at + 4).ok_or_else(|| corrupt("bhead"))?);
                let old = u32::from_le_bytes(rd(d, at + 8).ok_or_else(|| corrupt("bhead"))?);
                let sdna = i32::from_le_bytes(rd(d, at + 12).ok_or_else(|| corrupt("bhead"))?);
                let nr = i32::from_le_bytes(rd(d, at + 16).ok_or_else(|| corrupt("bhead"))?);
                (sdna, u64::from(old), i64::from(len), i64::from(nr), 20)
            }
        };
        if &code == b"ENDB" {
            break;
        }
        let len = usize::try_from(len).map_err(|_| corrupt("negative block length"))?;
        let nr = usize::try_from(nr).map_err(|_| corrupt("negative block count"))?;
        let data_offset = at + size;
        let end = data_offset.checked_add(len).filter(|&e| e <= d.len()).ok_or_else(|| corrupt("block past end"))?;
        blocks.push(BHead { code, sdna_index: u32::try_from(sdna_index).unwrap_or(0), old, len, nr, data_offset });
        at = end;
    }
    Ok(blocks)
}

/// A block of the file.
#[derive(Clone, Copy)]
pub struct BlockRef<'a> {
    pub file: &'a BlendFile,
    pub index: u32,
}

impl<'a> BlockRef<'a> {
    #[must_use]
    pub fn bhead(&self) -> &'a BHead {
        // `index` is always in range: BlockRefs are only made by the file.
        static EMPTY: BHead = BHead { code: [0; 4], sdna_index: 0, old: 0, len: 0, nr: 0, data_offset: 0 };
        self.file.blocks.get(self.index as usize).unwrap_or(&EMPTY)
    }

    /// The block's bytes.
    #[must_use]
    pub fn data(&self) -> &'a [u8] {
        let b = self.bhead();
        self.file.data.bytes().get(b.data_offset..b.data_offset + b.len).unwrap_or(&[])
    }

    /// The block index of the ID this block belongs to.
    #[must_use]
    pub fn scope(&self) -> u32 {
        self.file.scope.get(self.index as usize).copied().unwrap_or(NO_SCOPE)
    }

    /// The struct type the block holds, by its SDNA index.
    #[must_use]
    pub fn sdna_struct(&self) -> Option<&'a Struct> {
        self.file.sdna.structs.get(self.bhead().sdna_index as usize)
    }

    /// The `i`-th struct in the block, read with the block's own struct type.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<StructRef<'a>> {
        let st = self.sdna_struct()?;
        self.get_as(st, i)
    }

    /// The `i`-th struct in the block, read as `st` (for raw blocks).
    #[must_use]
    pub fn get_as(&self, st: &'a Struct, i: usize) -> Option<StructRef<'a>> {
        let start = i.checked_mul(st.size)?;
        let bytes = self.data().get(start..start.checked_add(st.size)?)?;
        Some(StructRef { file: self.file, st, bytes, scope: self.scope() })
    }

    /// The first struct in the block.
    #[must_use]
    pub fn first(&self) -> Option<StructRef<'a>> {
        self.get(0)
    }

    /// Number of structs the block holds, as written in its header.
    #[must_use]
    pub fn count(&self) -> usize {
        self.bhead().nr
    }

    /// For an ID block: the ID name without its two-letter prefix (`"Cube"` for `"OBCube"`).
    #[must_use]
    pub fn id_name(&self) -> String {
        self.first()
            .and_then(|s| s.sub("id"))
            .and_then(|id| id.string("name"))
            .map(|n| n.chars().skip(2).collect())
            .unwrap_or_default()
    }
}

/// A view of one struct inside a block.
#[derive(Clone, Copy)]
pub struct StructRef<'a> {
    pub file: &'a BlendFile,
    pub st: &'a Struct,
    pub bytes: &'a [u8],
    /// The ID scope pointers inside it resolve in.
    pub scope: u32,
}

impl<'a> StructRef<'a> {
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.st.member(name).is_some()
    }

    fn member(&self, name: &str) -> Option<(&'a Member, &'a [u8])> {
        let m = self.st.member(name)?;
        let b = self.bytes.get(m.offset..m.offset.checked_add(m.size)?)?;
        Some((m, b))
    }

    /// Reads element `i` of an integer member, whatever its stored width.
    #[must_use]
    pub fn int_at(&self, name: &str, i: usize) -> Option<i64> {
        let (m, b) = self.member(name)?;
        if m.is_pointer {
            return None;
        }
        let at = i.checked_mul(m.elem_size)?;
        Some(match (m.prim, m.elem_size) {
            (Prim::I8, _) => i64::from(i8::from_le_bytes(rd(b, at)?)),
            (Prim::U8, _) | (Prim::Other, 1) => i64::from(u8::from_le_bytes(rd(b, at)?)),
            (Prim::I16, _) | (Prim::Other, 2) => i64::from(i16::from_le_bytes(rd(b, at)?)),
            (Prim::U16, _) => i64::from(u16::from_le_bytes(rd(b, at)?)),
            (Prim::I32, _) | (Prim::Other, 4) => i64::from(i32::from_le_bytes(rd(b, at)?)),
            (Prim::U32, _) => i64::from(u32::from_le_bytes(rd(b, at)?)),
            (Prim::I64, _) | (Prim::U64, _) | (Prim::Other, 8) => i64::from_le_bytes(rd(b, at)?),
            _ => return None,
        })
    }

    #[must_use]
    pub fn int(&self, name: &str) -> Option<i64> {
        self.int_at(name, 0)
    }

    /// Reads element `i` of a float member (float or double).
    #[must_use]
    pub fn float_at(&self, name: &str, i: usize) -> Option<f32> {
        let (m, b) = self.member(name)?;
        let at = i.checked_mul(m.elem_size)?;
        match m.prim {
            Prim::F32 => Some(f32::from_le_bytes(rd(b, at)?)),
            Prim::F64 => Some(f64::from_le_bytes(rd(b, at)?) as f32),
            _ => None,
        }
    }

    #[must_use]
    pub fn float(&self, name: &str) -> Option<f32> {
        self.float_at(name, 0)
    }

    /// The first `N` elements of a float array member.
    #[must_use]
    pub fn floats<const N: usize>(&self, name: &str) -> Option<[f32; N]> {
        let mut out = [0.0f32; N];
        for (i, v) in out.iter_mut().enumerate() {
            *v = self.float_at(name, i)?;
        }
        Some(out)
    }

    /// A pointer member's stored address (0 for null).
    #[must_use]
    pub fn ptr(&self, name: &str) -> Option<u64> {
        self.ptr_at(name, 0)
    }

    #[must_use]
    pub fn ptr_at(&self, name: &str, i: usize) -> Option<u64> {
        let (m, b) = self.member(name)?;
        if !m.is_pointer {
            return None;
        }
        let at = i.checked_mul(m.elem_size)?;
        if m.elem_size == 8 {
            Some(u64::from_le_bytes(rd(b, at)?))
        } else {
            Some(u64::from(u32::from_le_bytes(rd(b, at)?)))
        }
    }

    /// Follows a pointer member to the block it points at.
    #[must_use]
    pub fn deref(&self, name: &str) -> Option<BlockRef<'a>> {
        self.file.resolve(self.scope, self.ptr(name)?)
    }

    /// A `char[]` member up to its first NUL.
    #[must_use]
    pub fn string(&self, name: &str) -> Option<Cow<'a, str>> {
        let (m, b) = self.member(name)?;
        if m.is_pointer {
            return None;
        }
        let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
        Some(String::from_utf8_lossy(b.get(..end).unwrap_or(&[])))
    }

    /// An embedded struct member (not a pointer).
    #[must_use]
    pub fn sub(&self, name: &str) -> Option<StructRef<'a>> {
        let (m, b) = self.member(name)?;
        if m.is_pointer {
            return None;
        }
        let st = self.file.sdna.struct_for_type(m.type_index)?;
        Some(StructRef { file: self.file, st, bytes: b.get(..st.size)?, scope: self.scope })
    }

    /// The structs linked from a `ListBase` member, following `next`.
    #[must_use]
    pub fn list(&self, name: &str) -> ListIter<'a> {
        let first = self.sub(name).and_then(|lb| lb.ptr("first")).unwrap_or(0);
        ListIter { file: self.file, scope: self.scope, next: first, left: self.file.blocks.len() }
    }

    /// The type name of a member (`"float"`, `"Mesh"`...).
    #[must_use]
    pub fn member_type(&self, name: &str) -> Option<&'a str> {
        let m = self.st.member(name)?;
        Some(self.file.sdna.type_name(m.type_index))
    }
}

/// Walks a `ListBase`.
pub struct ListIter<'a> {
    file: &'a BlendFile,
    scope: u32,
    next: u64,
    /// A bound on the walk, against cycles in damaged files.
    left: usize,
}

impl<'a> Iterator for ListIter<'a> {
    type Item = StructRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next == 0 || self.left == 0 {
            return None;
        }
        self.left -= 1;
        let block = self.file.resolve(self.scope, self.next)?;
        let s = block.first()?;
        self.next = s.ptr("next").unwrap_or(0);
        Some(s)
    }
}

/// Reads an array of plain values (`f32`, `i32`, `[f32; 3]`...) from raw bytes: borrowed when the
/// bytes are aligned for `T` (the usual case), copied otherwise. Little-endian hosts only.
#[must_use]
pub fn cast_slice<T: bytemuck::Pod>(bytes: &[u8]) -> Cow<'_, [T]> {
    let size = std::mem::size_of::<T>();
    if size == 0 {
        return Cow::Owned(Vec::new());
    }
    let usable = bytes.len() - bytes.len() % size;
    let bytes = bytes.get(..usable).unwrap_or(&[]);
    match bytemuck::try_cast_slice::<u8, T>(bytes) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(bytemuck::pod_collect_to_vec(bytes)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn realigns_misaligned_blocks_in_place() {
        let mut v = vec![0u8; 3];
        v.extend_from_slice(&[1, 2, 3, 4, 5]);
        v.extend_from_slice(&[0; 7]);
        v.extend_from_slice(&[9, 8, 7, 6]);
        let block = |data_offset, len| BHead { code: *b"DATA", sdna_index: 0, old: 0, len, nr: 1, data_offset };
        let mut blocks = vec![block(3, 5), block(15, 4)];
        realign_blocks(&mut v, &mut blocks);
        for b in &blocks {
            assert_eq!((v.as_ptr() as usize + b.data_offset) % BLOCK_ALIGN, 0);
        }
        assert_eq!(&v[blocks[0].data_offset..][..5], &[1, 2, 3, 4, 5]);
        assert_eq!(&v[blocks[1].data_offset..][..4], &[9, 8, 7, 6]);
    }

    #[test]
    fn decodes_both_header_forms() {
        let h = decode_header(b"BLENDER-v280REND").unwrap();
        assert_eq!((h.pointer_size, h.version, h.format_version, h.size), (8, 280, 0, 12));
        let h = decode_header(b"BLENDER_v279").unwrap();
        assert_eq!(h.pointer_size, 4);
        let h = decode_header(b"BLENDER17-01v0503").unwrap();
        assert_eq!((h.pointer_size, h.version, h.format_version, h.size), (8, 503, 1, 17));
        assert!(matches!(decode_header(b"BLENDER-V280"), Err(BlendError::Unsupported(_))));
        assert!(matches!(decode_header(b"PNG"), Err(BlendError::NotBlend)));
    }
}
