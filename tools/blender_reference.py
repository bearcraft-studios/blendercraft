# SPDX-FileCopyrightText: 2026 BlenderCraft authors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference images and timings from a real Blender, to hold BlenderCraft against.

    blender -b --factory-startup --python-exit-code 1 --python blender_reference.py -- \
        render FILE OUT.png WIDTH HEIGHT
    blender -b --factory-startup --python-exit-code 1 --python blender_reference.py -- \
        baselines FILE OUT.json

`render` draws FILE through its scene camera with the solid (Workbench) engine, set up like the
viewport's solid mode: no anti-aliasing, "Standard" view transform, so the pixels can be compared
with `blendercraft render FILE --camera`.

`baselines` times opening FILE, evaluating it, and common mesh operations on its largest mesh,
and a Workbench render, and writes the numbers (milliseconds) as JSON.
"""

import json
import sys
import time

import bpy


def setup_solid_render(scene, width, height):
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.display.render_aa = "OFF"
    vs = scene.view_settings
    vs.view_transform = "Standard"
    vs.look = "None"
    vs.exposure = 0.0
    vs.gamma = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False


def render(path, out, width, height):
    bpy.ops.wm.open_mainfile(filepath=path)
    scene = bpy.context.scene
    setup_solid_render(scene, width, height)
    scene.render.filepath = out
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    print("BCREF render_ms %.3f" % ((time.perf_counter() - t0) * 1e3))


def timed(fn, runs=3):
    best = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        best.append((time.perf_counter() - t0) * 1e3)
    best.sort()
    return best[len(best) // 2]


def baselines(path, out):
    res = {"blender": bpy.app.version_string, "file": path}
    opens = []
    for _ in range(3):
        t0 = time.perf_counter()
        bpy.ops.wm.open_mainfile(filepath=path)
        opens.append((time.perf_counter() - t0) * 1e3)
    opens.sort()
    res["open_ms"] = opens[1]
    t0 = time.perf_counter()
    dg = bpy.context.evaluated_depsgraph_get()
    res["depsgraph_eval_ms"] = (time.perf_counter() - t0) * 1e3

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if meshes:
        ob = max(meshes, key=lambda o: len(o.data.vertices))
        ob_name = ob.name
        me = ob.data
        res["mesh"] = {"name": me.name, "verts": len(me.vertices), "faces": len(me.polygons)}
        res["mesh_loop_triangles_ms"] = timed(lambda: me.calc_loop_triangles())

        def normals():
            me.update()
            me.vertex_normals[0].vector

        res["mesh_update_and_normals_ms"] = timed(normals)
        for o in bpy.context.view_layer.objects:
            o.select_set(o == ob)
        bpy.context.view_layer.objects.active = ob

        def edit_round_trip():
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.object.mode_set(mode="OBJECT")

        # Entering edit mode converts the mesh to BMesh; leaving converts it back.
        t0 = time.perf_counter()
        bpy.ops.object.mode_set(mode="EDIT")
        res["enter_edit_mode_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        bpy.ops.mesh.select_all(action="SELECT")
        res["select_all_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        bpy.ops.mesh.normals_make_consistent(inside=False)
        res["recalc_normals_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        bpy.ops.mesh.quads_convert_to_tris()
        res["triangulate_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        bpy.ops.object.mode_set(mode="OBJECT")
        res["exit_edit_mode_ms"] = (time.perf_counter() - t0) * 1e3
        bpy.ops.wm.open_mainfile(filepath=path)
        ob = bpy.context.scene.objects[ob_name]
        mod = ob.modifiers.new("Subdivision", "SUBSURF")
        mod.levels = 1
        t0 = time.perf_counter()
        bpy.context.evaluated_depsgraph_get().update()
        res["subdivision_level1_eval_ms"] = (time.perf_counter() - t0) * 1e3
        ob.modifiers.remove(mod)

    bpy.ops.wm.open_mainfile(filepath=path)
    scene = bpy.context.scene
    if scene.camera is not None:
        setup_solid_render(scene, 1920, 1080)
        scene.render.filepath = out + ".png"
        renders = []
        for _ in range(3):
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=False)
            renders.append((time.perf_counter() - t0) * 1e3)
        res["workbench_render_1080p_ms"] = renders
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("BCREF " + json.dumps(res))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    if argv[0] == "render":
        render(argv[1], argv[2], int(argv[3]), int(argv[4]))
    elif argv[0] == "baselines":
        baselines(argv[1], argv[2])
    else:
        raise SystemExit("unknown command " + argv[0])


main()
