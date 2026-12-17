// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Opens the test scene as saved by every original release from 2.80 to 5.3 and checks the
//! header form, the compression, the SDNA and the block list.

#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]

use blenloader::{BlendFile, Compression};
use std::path::PathBuf;

fn path(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../tests/data/{tag}_scene.blend"))
}

#[test]
fn headers_compression_and_blocks() {
    for (tag, version) in
        [("v280", 280), ("v293", 293), ("v306", 306), ("v402", 402), ("v405", 405), ("v500", 500), ("v503", 503)]
    {
        let f = BlendFile::open(path(tag)).unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert_eq!(f.header.version, version, "{tag}");
        assert_eq!(f.header.pointer_size, 8, "{tag}");
        // 5.0 introduced the 17-byte header with 64-bit block lengths.
        assert_eq!(f.header.format_version, u32::from(version >= 500), "{tag}");
        match f.compression {
            Compression::Gzip => assert!(version < 300, "{tag}: gzip"),
            Compression::Zstd { frames } => {
                assert!(version >= 300, "{tag}: zstd");
                assert!(frames > 0, "{tag}: written with a seek table");
            }
            Compression::None => panic!("{tag}: test files are saved compressed"),
        }
        for name in ["Mesh", "Object", "Scene", "CustomDataLayer", "View3D", "RegionView3D"] {
            assert!(f.sdna.struct_by_name(name).is_some(), "{tag}: no {name}");
        }
        // Every block's struct index is in range and every ID has a name.
        for (i, b) in f.blocks().iter().enumerate() {
            assert!((b.sdna_index as usize) < f.sdna.structs.len(), "{tag}: block {i}");
            if b.is_id() && &b.code != b"ID\0\0" {
                let r = f.block(i as u32).unwrap();
                assert!(!r.id_name().is_empty(), "{tag}: unnamed {}", b.code_str());
            }
        }
        let meshes = f.ids(*b"ME").count();
        assert_eq!(meshes, 5, "{tag}: Cube, SphereMesh, Cone, Circle, Suzanne");
        assert_eq!(f.ids(*b"OB").count(), 9, "{tag}: 7 meshes objects + camera + light");
    }
}

/// The original's own block-header test files (`tests/files/io_tests/blend_parsing` in its
/// source tree; not ours to commit, so read from the read-only clone beside the repo and skipped
/// when it is absent).
#[test]
fn original_block_header_files() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../blender-src/tests/files/io_tests/blend_parsing");
    if !dir.exists() {
        eprintln!("skipped: {} not present", dir.display());
        return;
    }
    for (name, pointer_size, format) in [("BHead4", 4, 0), ("SmallBHead8", 8, 0), ("LargeBHead8", 8, 1)] {
        let f = BlendFile::open(dir.join(format!("{name}.blend"))).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((f.header.pointer_size, f.header.format_version), (pointer_size, format), "{name}");
        assert!(f.blocks().len() > 10, "{name}: {} blocks", f.blocks().len());
        assert!(f.ids(*b"OB").count() > 0, "{name}: no objects");
        for b in f.ids(*b"ME") {
            assert!(!b.id_name().is_empty(), "{name}: unnamed mesh");
        }
    }
    // Big-endian files are refused cleanly, not misread.
    match BlendFile::open(dir.join("BHead4_big_endian.blend")) {
        Err(blenloader::BlendError::Unsupported(_)) => {}
        Err(e) => panic!("big-endian: unexpected error {e}"),
        Ok(_) => panic!("big-endian file opened"),
    }
}

/// The test files are public: they must not carry a user's folder names. The original stores the
/// save path, its file browser's default folder and paths to its own install in each file, so
/// they are made from neutral folders (see `tools/make_test_blends.py`).
#[test]
fn test_files_carry_no_user_paths() {
    for tag in ["v280", "v293", "v306", "v402", "v405", "v500", "v503"] {
        let f = BlendFile::open(path(tag)).unwrap();
        let d = f.bytes();
        let needle = b"\\Users\\";
        let mut at = 0;
        while let Some(i) = d[at..].windows(needle.len()).position(|w| w == needle) {
            let rest = &d[at + i + needle.len()..];
            assert!(rest.starts_with(b"Public"), "{tag}: a user folder at byte {}", at + i);
            at += i + 1;
        }
    }
}
