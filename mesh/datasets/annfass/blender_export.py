"""Runs inside Blender (called by prepare.py). Imports one labelled ANNFASS FBX and writes

    <out>.glb        all parts joined into one textured, triangulated mesh, Z-up
    <out>_faces.npz  per triangle: centroid (world, Z-up) and the source object's name index
                     + the list of object names

    blender -b --factory-startup --python blender_export.py -- input.fbx out_prefix
"""
import sys

import bmesh
import bpy
import numpy as np

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)

meshes = [o for o in bpy.data.objects if o.type == "MESH"]
names = sorted({o.name for o in meshes})
name_id = {n: i for i, n in enumerate(names)}

# tag every face with its object's name index, then join everything into one object
for o in meshes:
    if o.data.users > 1:
        o.data = o.data.copy()
    attr = o.data.attributes.new("src_obj", "INT", "FACE")
    attr.data.foreach_set("value", np.full(len(o.data.polygons), name_id[o.name], np.int32))

bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.hide_set(False)
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

bm = bmesh.new()
bm.from_mesh(obj.data)
bmesh.ops.triangulate(bm, faces=bm.faces[:])
bm.to_mesh(obj.data)
bm.free()

me = obj.data
n = len(me.polygons)
centers = np.empty(n * 3, np.float64)
me.polygons.foreach_get("center", centers)
src_obj = np.empty(n, np.int32)
me.attributes["src_obj"].data.foreach_get("value", src_obj)
np.savez_compressed(out + "_faces.npz", centers=centers.reshape(n, 3), src_obj=src_obj, names=np.array(names))

bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.ops.export_scene.gltf(filepath=out + ".glb", export_format="GLB", export_yup=False,
                          use_selection=True, export_apply=True)
print(f"blender_export: {len(meshes)} objects, {n} triangles -> {out}.glb")
