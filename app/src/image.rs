// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Writing and reading PNGs, and comparing two images.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

/// Writes 8-bit RGBA pixels (rows top to bottom).
pub fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::new(f), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())
}

/// Reads a PNG as 8-bit RGBA.
pub fn read_png(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_png(BufReader::new(f))
}

/// Decodes PNG bytes (e.g. an embedded icon) as 8-bit RGBA.
pub fn decode_png_bytes(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    decode_png(std::io::Cursor::new(bytes))
}

fn decode_png<R: std::io::BufRead + std::io::Seek>(r: R) -> Result<(u32, u32, Vec<u8>), String> {
    let mut dec = png::Decoder::new(r);
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or("image too big")?];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let (w, h) = (info.width, info.height);
    let px = (w * h) as usize;
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf.get(..px * 4).ok_or("short image")?.to_vec(),
        png::ColorType::Rgb => buf.as_chunks::<3>().0.iter().take(px).flat_map(|&[r, g, b]| [r, g, b, 255]).collect(),
        png::ColorType::Grayscale => buf.iter().take(px).flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => {
            buf.as_chunks::<2>().0.iter().take(px).flat_map(|&[g, a]| [g, g, g, a]).collect()
        }
        png::ColorType::Indexed => return Err("indexed PNG not expanded".into()),
    };
    Ok((w, h, rgba))
}

/// How far apart two images are.
#[derive(Debug, Clone, Copy)]
pub struct Difference {
    /// Mean absolute difference per channel, 0..255.
    pub mean: f64,
    pub max: u8,
    /// Share of pixels with any channel off by more than 8 (of 255).
    pub over_8: f64,
}

#[must_use]
pub fn difference(a: &[u8], b: &[u8]) -> Difference {
    let mut sum = 0u64;
    let mut max = 0u8;
    let mut over = 0usize;
    let mut n = 0usize;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let mut worst = 0u8;
        for (x, y) in pa.iter().zip(pb).take(3) {
            let d = x.abs_diff(*y);
            sum += u64::from(d);
            worst = worst.max(d);
        }
        max = max.max(worst);
        if worst > 8 {
            over += 1;
        }
        n += 1;
    }
    let n = n.max(1);
    Difference { mean: sum as f64 / (n * 3) as f64, max, over_8: over as f64 / n as f64 }
}

pub fn compare_files(a: &Path, b: &Path) -> Result<(), String> {
    let (wa, ha, pa) = read_png(a)?;
    let (wb, hb, pb) = read_png(b)?;
    if (wa, ha) != (wb, hb) {
        return Err(format!("sizes differ: {wa}x{ha} and {wb}x{hb}"));
    }
    let d = difference(&pa, &pb);
    println!(
        "{wa}x{ha}: mean difference {:.3} of 255, max {}, {:.2}% of pixels off by more than 8",
        d.mean,
        d.max,
        d.over_8 * 100.0
    );
    Ok(())
}
