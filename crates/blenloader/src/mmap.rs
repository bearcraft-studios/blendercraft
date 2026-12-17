// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Memory-mapped reading of big uncompressed files, as the original does (its
//! `BLI_filereader_new_mmap`): the file's pages are used where the system cache already holds
//! them, with no copy into a fresh buffer and no page faults on a new allocation.

#![allow(unsafe_code)]

use std::fs::File;

/// A read-only mapping of a whole file.
pub struct Mapped(memmap2::Mmap);

impl Mapped {
    pub fn new(file: &File) -> std::io::Result<Mapped> {
        // SAFETY: the mapping is read only and lives as long as `Mapped`. Undefined behaviour
        // would need another process to truncate or rewrite the file while it is open; the
        // original accepts the same condition for its mapped reads. Files that small that the
        // copy costs nothing are read instead (see `BlendFile::open`).
        let map = unsafe { memmap2::Mmap::map(file)? };
        Ok(Mapped(map))
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}
