// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/makesdna/intern/dna_genfile.cc and dna_utils.cc (v5.3.1): decoding
// the `DNA1` block (the file's own description of every struct it holds) and the member layout
// rules (pointer and array sizes, member name stripping).

//! The structure DNA ("SDNA") of a .blend file.
//!
//! Every .blend file carries a table of all the struct types it was written with: their names,
//! members, member types and sizes. Readers never hard-code struct layouts; they look members up
//! by name in this table, which is what lets one reader open files from many versions.
//!
//! Member names are the file's *static* names (the original keeps renamed members under their
//! old names on disk, e.g. `Mesh.totvert` for what the code calls `verts_num`).

use rustc_hash::FxHashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdnaError(pub String);

impl fmt::Display for SdnaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SDNA: {}", self.0)
    }
}

impl std::error::Error for SdnaError {}

fn err<T>(msg: impl Into<String>) -> Result<T, SdnaError> {
    Err(SdnaError(msg.into()))
}

/// The kind of a primitive member, from its type name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prim {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    /// A struct (or an unknown type, e.g. an enum, whose size is in the table).
    Other,
}

impl Prim {
    #[must_use]
    pub fn from_type_name(name: &str) -> Self {
        match name {
            "char" | "int8_t" => Prim::I8,
            "uchar" | "uint8_t" | "bool" => Prim::U8,
            "short" | "int16_t" => Prim::I16,
            "ushort" | "uint16_t" => Prim::U16,
            "int" | "int32_t" => Prim::I32,
            "uint" | "uint32_t" => Prim::U32,
            "int64_t" | "long" => Prim::I64,
            "uint64_t" | "ulong" => Prim::U64,
            "float" => Prim::F32,
            "double" => Prim::F64,
            _ => Prim::Other,
        }
    }
}

/// One member of a struct.
#[derive(Debug, Clone)]
pub struct Member {
    /// The stripped name: `"co"` for `"co[3]"`, `"next"` for `"*next"`, `"func"` for `"(*func)()"`.
    pub name: String,
    /// The name as stored, with pointer stars and array sizes.
    pub full_name: String,
    pub type_index: usize,
    /// Byte offset inside the struct.
    pub offset: usize,
    /// Total size in bytes (all array elements).
    pub size: usize,
    /// Size of one element (the pointer size for pointers).
    pub elem_size: usize,
    /// Number of elements (product of the array sizes; 1 when not an array).
    pub array_len: usize,
    pub is_pointer: bool,
    pub prim: Prim,
}

/// A struct layout.
#[derive(Debug, Clone)]
pub struct Struct {
    pub type_index: usize,
    pub name: String,
    /// Size in bytes as stored in the type length table.
    pub size: usize,
    pub members: Vec<Member>,
    by_name: FxHashMap<String, usize>,
}

impl Struct {
    #[must_use]
    pub fn member(&self, name: &str) -> Option<&Member> {
        self.by_name.get(name).and_then(|&i| self.members.get(i))
    }
}

/// A decoded SDNA table.
#[derive(Debug, Clone)]
pub struct Sdna {
    pub pointer_size: usize,
    pub types: Vec<String>,
    pub type_sizes: Vec<usize>,
    pub structs: Vec<Struct>,
    struct_by_name: FxHashMap<String, usize>,
    /// For each type index, the struct index describing it (if it is a struct).
    struct_by_type: Vec<Option<usize>>,
}

/// `DNA_elem_id_strip`: the identifier part of a member name.
#[must_use]
pub fn strip_member_name(full: &str) -> &str {
    let s = full.trim_start_matches(['*', '(']);
    let end = s.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(s.len());
    s.get(..end).unwrap_or(s)
}

/// `DNA_elem_array_size`: the product of all `[N]` in a member name.
#[must_use]
pub fn array_len(full: &str) -> usize {
    let mut len = 1usize;
    let mut rest = full;
    while let Some(open) = rest.find('[') {
        let after = rest.get(open + 1..).unwrap_or("");
        let Some(close) = after.find(']') else { break };
        let n: usize = after.get(..close).and_then(|s| s.trim().parse().ok()).unwrap_or(1);
        len = len.saturating_mul(n);
        rest = after.get(close + 1..).unwrap_or("");
    }
    len
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], SdnaError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        match end.and_then(|e| self.data.get(self.pos..e)) {
            Some(b) => {
                self.pos += n;
                Ok(b)
            }
            None => err("unexpected end of data"),
        }
    }
    fn tag(&mut self, want: &[u8; 4]) -> Result<(), SdnaError> {
        let got = self.bytes(4)?;
        if got == want { Ok(()) } else { err(format!("expected {:?}", String::from_utf8_lossy(want))) }
    }
    fn i32(&mut self) -> Result<i32, SdnaError> {
        let b: [u8; 4] = self.bytes(4)?.try_into().map_err(|_| SdnaError("short read".into()))?;
        Ok(i32::from_le_bytes(b))
    }
    fn u16(&mut self) -> Result<u16, SdnaError> {
        let b: [u8; 2] = self.bytes(2)?.try_into().map_err(|_| SdnaError("short read".into()))?;
        Ok(u16::from_le_bytes(b))
    }
    fn count(&mut self) -> Result<usize, SdnaError> {
        let n = self.i32()?;
        usize::try_from(n).map_err(|_| SdnaError(format!("negative count {n}")))
    }
    fn cstr(&mut self) -> Result<&'a str, SdnaError> {
        let rest = self.data.get(self.pos..).unwrap_or(&[]);
        let Some(nul) = rest.iter().position(|&b| b == 0) else { return err("unterminated string") };
        let s = rest.get(..nul).unwrap_or(&[]);
        self.pos += nul + 1;
        std::str::from_utf8(s).map_err(|_| SdnaError("string is not UTF-8".into()))
    }
    fn align4(&mut self) {
        self.pos = (self.pos + 3) & !3;
    }
}

impl Sdna {
    /// Decodes the payload of the `DNA1` block (little-endian files) for the file's pointer size.
    pub fn parse(data: &[u8], pointer_size: usize) -> Result<Self, SdnaError> {
        let mut c = Cursor { data, pos: 0 };
        c.tag(b"SDNA")?;
        c.tag(b"NAME")?;
        let names_num = c.count()?;
        let mut names = Vec::with_capacity(names_num.min(1 << 20));
        for _ in 0..names_num {
            names.push(c.cstr()?);
        }
        c.align4();
        c.tag(b"TYPE")?;
        let types_num = c.count()?;
        let mut types = Vec::with_capacity(types_num.min(1 << 20));
        for _ in 0..types_num {
            types.push(c.cstr()?.to_owned());
        }
        c.align4();
        c.tag(b"TLEN")?;
        let mut type_sizes = Vec::with_capacity(types_num);
        for _ in 0..types_num {
            type_sizes.push(usize::from(c.u16()?));
        }
        c.align4();
        c.tag(b"STRC")?;
        let structs_num = c.count()?;
        let mut structs = Vec::with_capacity(structs_num.min(1 << 20));
        let mut struct_by_name = FxHashMap::default();
        let mut struct_by_type = vec![None; types_num];
        for si in 0..structs_num {
            let type_index = usize::from(c.u16()?);
            let members_num = usize::from(c.u16()?);
            let Some(name) = types.get(type_index) else { return err("struct type index out of range") };
            let mut members = Vec::with_capacity(members_num);
            let mut by_name = FxHashMap::default();
            let mut offset = 0usize;
            for mi in 0..members_num {
                let mtype = usize::from(c.u16()?);
                let mname = usize::from(c.u16()?);
                let Some(full) = names.get(mname) else { return err("member name index out of range") };
                let Some(type_size) = type_sizes.get(mtype).copied() else {
                    return err("member type index out of range");
                };
                let is_pointer = full.starts_with('*') || full.starts_with("(*");
                let n = array_len(full);
                let elem_size = if is_pointer { pointer_size } else { type_size };
                let size = elem_size.saturating_mul(n);
                let stripped = strip_member_name(full).to_owned();
                let prim = if is_pointer {
                    Prim::Other
                } else {
                    Prim::from_type_name(types.get(mtype).map_or("", String::as_str))
                };
                by_name.entry(stripped.clone()).or_insert(mi);
                members.push(Member {
                    name: stripped,
                    full_name: (*full).to_owned(),
                    type_index: mtype,
                    offset,
                    size,
                    elem_size,
                    array_len: n,
                    is_pointer,
                    prim,
                });
                offset = offset.saturating_add(size);
            }
            let size = type_sizes.get(type_index).copied().unwrap_or(offset);
            struct_by_name.insert(name.clone(), si);
            if let Some(slot) = struct_by_type.get_mut(type_index) {
                *slot = Some(si);
            }
            structs.push(Struct { type_index, name: name.clone(), size, members, by_name });
        }
        Ok(Self { pointer_size, types, type_sizes, structs, struct_by_name, struct_by_type })
    }

    #[must_use]
    pub fn struct_by_name(&self, name: &str) -> Option<&Struct> {
        self.struct_by_name.get(name).and_then(|&i| self.structs.get(i))
    }

    #[must_use]
    pub fn struct_index_by_name(&self, name: &str) -> Option<usize> {
        self.struct_by_name.get(name).copied()
    }

    /// The struct describing a type index, when the type is a struct.
    #[must_use]
    pub fn struct_for_type(&self, type_index: usize) -> Option<&Struct> {
        self.struct_by_type.get(type_index).copied().flatten().and_then(|i| self.structs.get(i))
    }

    #[must_use]
    pub fn type_name(&self, type_index: usize) -> &str {
        self.types.get(type_index).map_or("", String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_member_names() {
        assert_eq!(strip_member_name("*next"), "next");
        assert_eq!(strip_member_name("co[3]"), "co");
        assert_eq!(strip_member_name("(*func)()"), "func");
        assert_eq!(strip_member_name("**mat"), "mat");
        assert_eq!(array_len("mat[4][4]"), 16);
        assert_eq!(array_len("name"), 1);
    }

    /// A hand-made table: `struct Pair { int a; float *b; short c[3]; }`.
    #[test]
    fn parses_a_small_table() {
        let mut d = Vec::new();
        d.extend_from_slice(b"SDNANAME");
        d.extend_from_slice(&3i32.to_le_bytes());
        d.extend_from_slice(b"a\0*b\0c[3]\0");
        while !d.len().is_multiple_of(4) {
            d.push(0);
        }
        d.extend_from_slice(b"TYPE");
        d.extend_from_slice(&4i32.to_le_bytes());
        d.extend_from_slice(b"int\0float\0short\0Pair\0");
        while !d.len().is_multiple_of(4) {
            d.push(0);
        }
        d.extend_from_slice(b"TLEN");
        for s in [4u16, 4, 2, 20] {
            d.extend_from_slice(&s.to_le_bytes());
        }
        d.extend_from_slice(b"STRC");
        d.extend_from_slice(&1i32.to_le_bytes());
        for v in [3u16, 3, 0, 0, 1, 1, 2, 2] {
            d.extend_from_slice(&v.to_le_bytes());
        }
        let sdna = Sdna::parse(&d, 8).unwrap();
        let st = sdna.struct_by_name("Pair").unwrap();
        assert_eq!(st.size, 20);
        let b = st.member("b").unwrap();
        assert!(b.is_pointer);
        assert_eq!((b.offset, b.size), (4, 8));
        let c = st.member("c").unwrap();
        assert_eq!((c.offset, c.size, c.array_len, c.prim), (12, 6, 3, Prim::I16));
    }
}
