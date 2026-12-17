// SPDX-FileCopyrightText: 2006 Blender Authors
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/makesdna/DNA_customdata_types.h and DNA_attribute_types.h
// (v5.3.1): the layer type numbers stored in files, and finding a layer by type and name.

use blenloader::{BlockRef, StructRef};

/// `eCustomDataType` values as stored in files. These numbers never change.
pub mod cd {
    pub const MVERT: i64 = 0;
    pub const MEDGE: i64 = 3;
    pub const PROP_FLOAT: i64 = 10;
    pub const PROP_INT32: i64 = 11;
    pub const MPOLY: i64 = 25;
    pub const MLOOP: i64 = 26;
    pub const PROP_INT32_2D: i64 = 46;
    pub const PROP_FLOAT3: i64 = 48;
    pub const PROP_FLOAT2: i64 = 49;
    pub const PROP_BOOL: i64 = 50;
}

/// One layer of a `CustomData` (a mesh's per-vertex, per-edge, per-face or per-corner data).
#[derive(Clone, Copy)]
pub struct Layer<'a> {
    pub kind: i64,
    pub block: BlockRef<'a>,
}

/// Finds a layer by type and (when given) name in the `CustomData` member `cd_member` of
/// `owner`. A named layer not found there is looked up in the `AttributeStorage` too, where 5.0
/// files keep mesh attributes.
#[must_use]
pub fn find_layer<'a>(owner: &StructRef<'a>, cd_member: &str, kind: i64, name: Option<&str>) -> Option<Layer<'a>> {
    find_custom_data_layer(owner, cd_member, kind, name)
        .or_else(|| name.and_then(|n| find_attribute(owner, n)).map(|block| Layer { kind, block }))
}

fn find_custom_data_layer<'a>(
    owner: &StructRef<'a>,
    cd_member: &str,
    kind: i64,
    name: Option<&str>,
) -> Option<Layer<'a>> {
    let cdata = owner.sub(cd_member)?;
    let total = usize::try_from(cdata.int("totlayer")?).ok()?;
    let layers = cdata.deref("layers")?;
    let st = owner.file.sdna.struct_by_name("CustomDataLayer")?;
    (0..total).find_map(|i| {
        let layer = layers.get_as(st, i)?;
        if layer.int("type")? != kind {
            return None;
        }
        if let Some(want) = name
            && layer.string("name")?.as_ref() != want
        {
            return None;
        }
        let block = layer.deref("data")?;
        Some(Layer { kind, block })
    })
}

/// Finds a generic attribute stored in the newer `AttributeStorage` (5.0 on) by name.
/// Returns the block holding its data: the whole array, or one value when the attribute is
/// stored as a single value (`AttrStorageType::Single`, or an array flagged `is_single`), which
/// callers spread over the domain.
#[must_use]
pub fn find_attribute<'a>(owner: &StructRef<'a>, name: &str) -> Option<BlockRef<'a>> {
    /// `AttrStorageType` values.
    const STORAGE_ARRAY: i64 = 0;
    const STORAGE_SINGLE: i64 = 1;
    let storage = owner.sub("attribute_storage")?;
    let total = usize::try_from(storage.int("dna_attributes_num")?).ok()?;
    let attrs = storage.deref("dna_attributes")?;
    let st = owner.file.sdna.struct_by_name("Attribute")?;
    let array_st = owner.file.sdna.struct_by_name("AttributeArray")?;
    let single_st = owner.file.sdna.struct_by_name("AttributeSingle");
    (0..total).find_map(|i| {
        let attr = attrs.get_as(st, i)?;
        let attr_name = owner.file.resolve(attr.scope, attr.ptr("name")?)?;
        let raw = attr_name.data();
        let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
        if raw.get(..end)? != name.as_bytes() {
            return None;
        }
        match attr.int("storage_type")? {
            STORAGE_ARRAY => attr.deref("data")?.get_as(array_st, 0)?.deref("data"),
            STORAGE_SINGLE => attr.deref("data")?.get_as(single_st?, 0)?.deref("data"),
            _ => None,
        }
    })
}
