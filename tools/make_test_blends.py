# SPDX-FileCopyrightText: 2026 BlenderCraft authors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Make the .blend test files and their expected values with a real Blender.

Run inside Blender, in the background, from the factory start-up file:

    blender -b --factory-startup --python-exit-code 1 --python make_test_blends.py -- OUT_DIR TAG

Writes OUT_DIR/TAG_scene.blend (compressed) and OUT_DIR/TAG_scene.json: the counts, a position
checksum and the world matrix of every mesh object as Blender computes them. The Rust tests read
both, so Blender itself is the oracle. Must run on every Blender from 2.80 on (Python 3.7).

The files are committed, so they must not carry anyone's folder names. Blender stores the save
path, its file browser's default folder (from the home folder) and paths relative to its own
install (brush assets, 4.3 on) in every file. So: point USERPROFILE, HOME, HOMEDRIVE, HOMEPATH,
TEMP and TMP at a neutral folder (e.g. C:\Users\Public\blendercraft-tests\home and ...\tmp),
launch Blender through a junction inside that folder (mklink /J ...\b503 <blender folder>), save
into that folder, then copy the .blend and .json files into tests/data. The test
`test_files_carry_no_user_paths` checks the result.
"""

import json
import math
import os
import sys

import bpy


def args():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if len(rest) < 2:
        raise SystemExit("usage: ... -- OUT_DIR TAG [big]")
    return rest[0], rest[1], rest[2:]


def new_material(name, rgba, roughness, metallic):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgba
    mat.roughness = roughness
    mat.metallic = metallic
    return mat


def build_scene():
    scene = bpy.context.scene
    # The factory cube stays as it is (one material, flat shaded, selected and active).
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, location=(3.0, 0.0, 0.0))
    sphere = bpy.context.active_object
    sphere.name = "Sphere"
    sphere.data.name = "SphereMesh"
    bpy.ops.object.shade_smooth()
    sphere.rotation_mode = "XZY"
    sphere.rotation_euler = (0.3, 0.2, 0.1)
    sphere.scale = (1.0, 2.0, 1.0)
    sphere.delta_location = (0.0, 0.0, 0.5)
    sphere.data.materials.append(new_material("Red", (0.8, 0.1, 0.1, 1.0), 0.3, 0.0))
    sphere.data.materials.append(new_material("Gold", (0.9, 0.7, 0.2, 1.0), 0.2, 1.0))
    # Second half of the faces use the second material.
    for poly in sphere.data.polygons:
        if poly.index % 2 == 1:
            poly.material_index = 1

    bpy.ops.mesh.primitive_cone_add(vertices=12, location=(0.0, 0.0, 2.0))
    cone = bpy.context.active_object
    cone.name = "ConeChild"
    cone.rotation_mode = "QUATERNION"
    cone.rotation_quaternion = (0.9, 0.1, 0.3, 0.2)
    cone.parent = sphere
    cone.matrix_parent_inverse = sphere.matrix_world.inverted()

    bpy.ops.mesh.primitive_circle_add(vertices=32, fill_type="NGON", location=(-3.0, 0.0, 0.0))
    disc = bpy.context.active_object
    disc.name = "NgonDisc"
    disc.rotation_mode = "AXIS_ANGLE"
    disc.rotation_axis_angle = (0.5, 1.0, 0.0, 0.0)
    disc.delta_scale = (1.5, 1.5, 1.5)
    disc.delta_rotation_euler = (0.0, 0.0, 0.25)

    extra = bpy.data.collections.new("Extra")
    scene.collection.children.link(extra)
    bpy.ops.mesh.primitive_monkey_add(location=(0.0, 3.0, 0.0))
    monkey = bpy.context.active_object
    monkey.name = "Monkey"
    for col in list(monkey.users_collection):
        col.objects.unlink(monkey)
    extra.objects.link(monkey)

    # A second user of the cube's mesh, and an object hidden in the viewport.
    cube = bpy.data.objects["Cube"]
    twin = bpy.data.objects.new("CubeTwin", cube.data)
    twin.location = (0.0, -3.0, 0.0)
    scene.collection.objects.link(twin)
    hidden = bpy.data.objects.new("Hidden", cube.data)
    hidden.location = (0.0, 0.0, -3.0)
    hidden.hide_viewport = True
    scene.collection.objects.link(hidden)

    # Leave the cube selected and active, as in the factory file.
    for ob in scene.objects:
        ob.select_set(ob.name == "Cube")
    bpy.context.view_layer.objects.active = cube
    bpy.context.view_layer.update()


def expected():
    out = {"blender_version": list(bpy.app.version), "objects": [], "meshes": {}}
    for ob in sorted(bpy.data.objects, key=lambda o: o.name):
        row = {
            "name": ob.name,
            "type": ob.type,
            "data": ob.data.name if ob.data else None,
            "matrix_world": [list(r) for r in ob.matrix_world.transposed()],
            "hide_viewport": bool(ob.hide_viewport),
        }
        out["objects"].append(row)
    for me in bpy.data.meshes:
        pos_sum = [0.0, 0.0, 0.0]
        for v in me.vertices:
            for i in range(3):
                pos_sum[i] += v.co[i]
        corner_sum = 0
        for lp in me.loops:
            corner_sum += lp.vertex_index
        edge_sum = 0
        for e in me.edges:
            edge_sum += e.vertices[0] + 3 * e.vertices[1]
        tris = 0
        for p in me.polygons:
            tris += p.loop_total - 2
        out["meshes"][me.name] = {
            "verts": len(me.vertices),
            "edges": len(me.edges),
            "faces": len(me.polygons),
            "corners": len(me.loops),
            "tris": tris,
            "pos_sum": pos_sum,
            "first_vert": list(me.vertices[0].co) if len(me.vertices) else None,
            "corner_vert_sum": corner_sum,
            "edge_sum": edge_sum,
            "smooth_faces": sum(1 for p in me.polygons if p.use_smooth),
            "material_index_sum": sum(p.material_index for p in me.polygons),
            "materials": [m.name if m else None for m in me.materials],
        }
    return out


def build_big(kind):
    """Benchmark scenes, never committed."""
    scene = bpy.context.scene
    if kind == "bigmesh":
        # About 4 million vertices in one mesh, smooth shaded.
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2000, y_subdivisions=2000, size=20.0)
        ob = bpy.context.active_object
        ob.name = "BigGrid"
        bpy.ops.object.shade_smooth()
    elif kind == "manyobjects":
        # 10,000 objects, each with its own small mesh.
        src = bpy.data.objects["Cube"].data
        col = scene.collection
        for i in range(10000):
            me = src.copy()
            me.name = "M%05d" % i
            ob = bpy.data.objects.new("O%05d" % i, me)
            ob.location = ((i % 100) * 3.0 - 150.0, (i // 100) * 3.0 - 150.0, 0.0)
            col.objects.link(ob)
    bpy.context.view_layer.update()


def main():
    out_dir, tag, extra = args()
    os.makedirs(out_dir, exist_ok=True)
    if extra:
        build_big(extra[0])
        for compress in (False, True):
            name = "%s_%s%s.blend" % (tag, extra[0], "_z" if compress else "")
            bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, name), compress=compress)
        return
    build_scene()
    path = os.path.join(out_dir, tag + "_scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    with open(os.path.join(out_dir, tag + "_scene.json"), "w") as f:
        json.dump(expected(), f, indent=1, sort_keys=True)


main()
