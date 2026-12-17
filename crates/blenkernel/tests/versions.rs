// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Reads the test scene saved by every original release from 2.80 to 5.3
//! (`tests/data/vNNN_scene.blend`, made by `tools/make_test_blends.py`) and compares the meshes
//! and object transforms with what the original itself reported (`vNNN_scene.json`).

#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]

use blenkernel::mesh_normals::face_normals;
use blenkernel::mesh_tessellate::corner_tris;
use blenkernel::{DisplayScene, Mesh};
use blenloader::BlendFile;
use serde_json::Value;
use std::path::PathBuf;

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/data")
}

fn versions() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(data_dir())
        .unwrap()
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            name.strip_suffix("_scene.blend").map(str::to_owned)
        })
        .collect();
    v.sort();
    v
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

#[test]
fn every_version_is_present() {
    let v = versions();
    for want in ["v280", "v293", "v306", "v402", "v405", "v500", "v503"] {
        assert!(v.iter().any(|x| x == want), "missing {want}: {v:?}");
    }
}

#[test]
fn meshes_match_the_original() {
    for tag in versions() {
        let file = BlendFile::open(data_dir().join(format!("{tag}_scene.blend"))).unwrap();
        let expect: Value =
            serde_json::from_str(&std::fs::read_to_string(data_dir().join(format!("{tag}_scene.json"))).unwrap())
                .unwrap();
        let meshes = expect["meshes"].as_object().unwrap();
        let blocks: Vec<_> = file.ids(*b"ME").collect();
        assert_eq!(blocks.len(), meshes.len(), "{tag}: mesh count");
        for block in blocks {
            let mesh = Mesh::read(block).unwrap_or_else(|e| panic!("{tag}: {e}"));
            // From 4.0 on the arrays are stored as we use them: borrowed from the file, not
            // copied (which needs the loader's aligned buffer for 5.0's 17-byte header).
            if tag.as_str() >= "v402" {
                assert!(matches!(mesh.positions, std::borrow::Cow::Borrowed(_)), "{tag}: positions copied");
                assert!(matches!(mesh.corner_verts, std::borrow::Cow::Borrowed(_)), "{tag}: corners copied");
            }
            let e = &meshes[&mesh.name];
            let ctx = format!("{tag} {}", mesh.name);
            assert_eq!(mesh.verts_num() as u64, e["verts"].as_u64().unwrap(), "{ctx} verts");
            assert_eq!(mesh.edges.len() as u64, e["edges"].as_u64().unwrap(), "{ctx} edges");
            assert_eq!(mesh.faces_num() as u64, e["faces"].as_u64().unwrap(), "{ctx} faces");
            assert_eq!(mesh.corners_num() as u64, e["corners"].as_u64().unwrap(), "{ctx} corners");
            let cv: u64 = mesh.corner_verts.iter().map(|&v| v as u64).sum();
            assert_eq!(cv, e["corner_vert_sum"].as_u64().unwrap(), "{ctx} corner verts");
            let es: u64 = mesh.edges.iter().map(|e| e[0] as u64 + 3 * e[1] as u64).sum();
            assert_eq!(es, e["edge_sum"].as_u64().unwrap(), "{ctx} edges");
            for axis in 0..3 {
                let s: f64 = mesh.positions.iter().map(|p| f64::from(p[axis])).sum();
                let want = e["pos_sum"][axis].as_f64().unwrap();
                assert!((s - want).abs() < 1e-3, "{ctx} pos sum {axis}: {s} vs {want}");
            }
            let smooth = (0..mesh.faces_num()).filter(|&f| !mesh.is_sharp(f)).count();
            assert_eq!(smooth as u64, e["smooth_faces"].as_u64().unwrap(), "{ctx} smooth faces");
            let mi: i64 = (0..mesh.faces_num()).map(|f| i64::from(mesh.material_index(f))).sum();
            assert_eq!(mi, e["material_index_sum"].as_i64().unwrap(), "{ctx} material indices");
            let tris = corner_tris(&mesh, &face_normals(&mesh));
            assert_eq!(tris.len() as u64, e["tris"].as_u64().unwrap(), "{ctx} triangles");
        }
    }
}

#[test]
fn object_transforms_match_the_original() {
    for tag in versions() {
        let file = BlendFile::open(data_dir().join(format!("{tag}_scene.blend"))).unwrap();
        let expect: Value =
            serde_json::from_str(&std::fs::read_to_string(data_dir().join(format!("{tag}_scene.json"))).unwrap())
                .unwrap();
        let scene = DisplayScene::read(&file);
        for want in expect["objects"].as_array().unwrap() {
            let name = want["name"].as_str().unwrap();
            // The original doesn't evaluate objects hidden in the viewport (2.80 to 2.9x leave
            // their world matrix at identity), so its matrix isn't an oracle for them.
            if want["hide_viewport"].as_bool().unwrap_or(false) {
                continue;
            }
            let Some((&block, _)) = scene.all_objects.iter().find(|(_, o)| o.name == name) else {
                panic!("{tag}: object {name} not read");
            };
            let m = blenkernel::object::world_matrix(&scene.all_objects, block);
            for c in 0..4 {
                for r in 0..4 {
                    let w = want["matrix_world"][c][r].as_f64().unwrap();
                    let g = f64::from(m.0[c][r]);
                    assert!(close(g, w, 1e-4), "{tag} {name} [{c}][{r}]: {g} vs {w}");
                }
            }
        }
        // Visible mesh objects: all but the one hidden in the viewport.
        let shown: Vec<&str> = scene.mesh_objects().map(|o| o.name.as_str()).collect();
        assert!(!shown.contains(&"Hidden"), "{tag}: hidden object drawn");
        for name in ["Cube", "CubeTwin", "Sphere", "ConeChild", "NgonDisc", "Monkey"] {
            assert!(shown.contains(&name), "{tag}: {name} not shown ({shown:?})");
        }
        let cube = scene.mesh_objects().find(|o| o.name == "Cube").unwrap();
        assert!(cube.selected && cube.active, "{tag}: cube should be selected and active");
        let sphere = scene.mesh_objects().find(|o| o.name == "Sphere").unwrap();
        assert_eq!(sphere.materials.len(), 2, "{tag}: sphere slots");
        assert!((sphere.materials[0].color[0] - 0.8).abs() < 1e-6, "{tag}: red material");
        assert!((sphere.materials[1].metallic - 1.0).abs() < 1e-6, "{tag}: gold material");
    }
}

#[test]
fn saved_views_are_found() {
    for tag in versions() {
        let file = BlendFile::open(data_dir().join(format!("{tag}_scene.blend"))).unwrap();
        let scene = DisplayScene::read(&file);
        let view = blenkernel::view3d::saved_view(&file, |ob| scene.object_world(ob))
            .unwrap_or_else(|| panic!("{tag}: no 3D view"));
        assert!(view.size[0] > 100 && view.size[1] > 100, "{tag}: region size {:?}", view.size);
        assert_eq!(view.persp, blenkernel::view3d::RV3D_PERSP, "{tag}");
        // The factory view looks at the origin from about 17.6 units away.
        let eye = blenkernel::view3d::view_location(&view.viewmat);
        let d = blenkernel::view3d::distance(eye, [0.0; 3]);
        assert!(d > 5.0 && d < 40.0, "{tag}: eye at {eye:?}");
        assert!(scene.camera.is_some(), "{tag}: scene camera");
    }
}
