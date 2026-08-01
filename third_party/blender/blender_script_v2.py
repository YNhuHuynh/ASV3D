"""Blender script to render images of 3D models.

This script is used to render images of 3D models. It takes in a list of paths
to .glb files and renders images of each model. The images are from rotating the
object around the origin. The images are saved to the output directory.

Example usage:
    blender -b -P blender_script.py -- \
        --object_path my_object.glb \
        --output_dir ./views \
        --engine CYCLES \
        --scale 0.8 \
        --num_images 12 \
        --camera_dist 1.2

Here, input_model_paths.json is a json file containing a list of paths to .glb.
"""

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

from mathutils import Vector, Matrix
import numpy as np

import bpy
from mathutils import Vector
import pickle

def read_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)

def save_pickle(data, pkl_path):
    # os.system('mkdir -p {}'.format(os.path.dirname(pkl_path)))
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)

parser = argparse.ArgumentParser()
parser.add_argument("--object_path", type=str, required=True)
parser.add_argument("--object_name", type=str, required=True)

parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--engine", type=str, default="CYCLES", choices=["CYCLES", "BLENDER_EEVEE"])
parser.add_argument("--camera_type", type=str, default='even')
parser.add_argument("--num_images", type=int, default=16)
parser.add_argument("--elevation", type=float, default=30)
parser.add_argument("--elevation_start", type=float, default=-10)
parser.add_argument("--elevation_end", type=float, default=40)
parser.add_argument("--device", type=str, default='CUDA')
parser.add_argument("--camera_dist", type=float, default=1.5,
                    help="Orbit distance multiplier (relative to object size)")
parser.add_argument("--resolution", type=int, default=1024,
                    help="Square render size (pixels)")
parser.add_argument("--rotate_x", type=float, default=0.0,
                    help="Rotate model +X degrees (after normalization)")
parser.add_argument("--rotate_y", type=float, default=0.0,
                    help="Rotate model +Y degrees (after normalization)")
parser.add_argument("--rotate_z", type=float, default=0.0,
                    help="Rotate model +Z degrees (after normalization)")
parser.add_argument("--scale", type=float, default=1.0,
                    help="Uniform scale factor (after normalization)")

argv = sys.argv[sys.argv.index("--") + 1 :]
args = parser.parse_args(argv)

print('===================', args.engine, '===================')

context = bpy.context
scene = context.scene
render = scene.render

cam = scene.objects["Camera"]
cam.location = (0, 2.0, 0)
cam.data.lens = 35
cam.data.sensor_width = 32

cam_constraint = cam.constraints.new(type="TRACK_TO")
cam_constraint.track_axis = "TRACK_NEGATIVE_Z"
cam_constraint.up_axis = "UP_Y"

render.engine = args.engine
render.image_settings.file_format = "PNG"
render.image_settings.color_mode = "RGBA"
render.resolution_x = args.resolution #256
render.resolution_y = args.resolution #256

render.resolution_percentage = 100

scene.cycles.device = "GPU"
scene.cycles.samples = 128
scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 1
scene.cycles.transparent_max_bounces = 3
scene.cycles.transmission_bounces = 3
scene.cycles.filter_width = 0.01
scene.cycles.use_denoising = True
scene.render.film_transparent = True

bpy.context.preferences.addons["cycles"].preferences.get_devices()
# Set the device_type
bpy.context.preferences.addons["cycles"].preferences.compute_device_type = args.device # or "OPENCL"
bpy.context.scene.cycles.tile_size = 8192

def _find_vcol_layer(obj):
    """Return the name of a vertex color layer if present, else None."""
    me = obj.data
    # Blender ≥3.3: color_attributes (preferred)
    if hasattr(me, "color_attributes") and me.color_attributes:
        names = [ca.name for ca in me.color_attributes]
        for cand in ("Col", "COLOR_0", "color", "colors", "vc", "vc0"):
            if cand in names:
                return cand
        return names[0]
    # Fallback: old vertex_colors API
    if hasattr(me, "vertex_colors") and me.vertex_colors:
        vnames = [vc.name for vc in me.vertex_colors]
        for cand in ("Col", "COLOR_0", "color", "colors", "vc", "vc0"):
            if cand in vnames:
                return cand
        return vnames[0]
    return None


def _mesh_has_tex_image(obj):
    """True if any material already has an Image Texture node."""
    for m in obj.data.materials:
        if not m:
            continue
        if not m.use_nodes:
            m.use_nodes = True
        if any(n.type == "TEX_IMAGE" for n in m.node_tree.nodes):
            return True
    return False


def _apply_vcol_material(obj, layer_name):
    """Replace materials with a simple Principled using vertex colors."""
    import bpy
    mat = bpy.data.materials.new("VColMat")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    outp = nodes.new("ShaderNodeOutputMaterial"); outp.location = (300, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (0, 0)
    attr = nodes.new("ShaderNodeAttribute"); attr.location = (-300, 0)
    attr.attribute_name = layer_name
    # Wire vertex colors into Base Color
    links.new(attr.outputs.get("Color", attr.outputs[0]), bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], outp.inputs["Surface"])
    # Assign
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def ensure_vertex_colors_visible(only_if_no_textures=True):
    """
    For each MESH:
      - detect a vertex color layer
      - if found (and either no textures or we allow override), assign vcol material.
    """
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        layer = _find_vcol_layer(obj)
        if not layer:
            continue
        if only_if_no_textures and _mesh_has_tex_image(obj):
            continue
        _apply_vcol_material(obj, layer)

def az_el_to_points(azimuths, elevations):
    x = np.cos(azimuths)*np.cos(elevations)
    y = np.sin(azimuths)*np.cos(elevations)
    z = np.sin(elevations)
    return np.stack([x,y,z],-1) #

def set_camera_location(cam_pt):
    # from https://blender.stackexchange.com/questions/18530/
    x, y, z = cam_pt # sample_spherical(radius_min=1.5, radius_max=2.2, maxz=2.2, minz=-2.2)
    camera = bpy.data.objects["Camera"]
    camera.location = x, y, z

    return camera

def get_calibration_matrix_K_from_blender(camera):
    f_in_mm = camera.data.lens
    scene = bpy.context.scene
    resolution_x_in_px = scene.render.resolution_x
    resolution_y_in_px = scene.render.resolution_y
    scale = scene.render.resolution_percentage / 100
    sensor_width_in_mm = camera.data.sensor_width
    sensor_height_in_mm = camera.data.sensor_height
    pixel_aspect_ratio = scene.render.pixel_aspect_x / scene.render.pixel_aspect_y

    if camera.data.sensor_fit == 'VERTICAL':
        # the sensor height is fixed (sensor fit is horizontal),
        # the sensor width is effectively changed with the pixel aspect ratio
        s_u = resolution_x_in_px * scale / sensor_width_in_mm / pixel_aspect_ratio
        s_v = resolution_y_in_px * scale / sensor_height_in_mm
    else:  # 'HORIZONTAL' and 'AUTO'
        # the sensor width is fixed (sensor fit is horizontal),
        # the sensor height is effectively changed with the pixel aspect ratio
        s_u = resolution_x_in_px * scale / sensor_width_in_mm
        s_v = resolution_y_in_px * scale * pixel_aspect_ratio / sensor_height_in_mm

    # Parameters of intrinsic calibration matrix K
    alpha_u = f_in_mm * s_u
    alpha_v = f_in_mm * s_u
    u_0 = resolution_x_in_px * scale / 2
    v_0 = resolution_y_in_px * scale / 2
    skew = 0  # only use rectangular pixels

    K = np.asarray(((alpha_u, skew, u_0),
                    (0, alpha_v, v_0),
                    (0, 0, 1)),np.float32)
    return K


def reset_scene() -> None:
    """Resets the scene to a clean state."""
    # delete everything that isn't part of a camera or a light
    for obj in bpy.data.objects:
        if obj.type not in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    # delete all the materials
    for material in bpy.data.materials:
        bpy.data.materials.remove(material, do_unlink=True)
    # delete all the textures
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture, do_unlink=True)
    # delete all the images
    for image in bpy.data.images:
        bpy.data.images.remove(image, do_unlink=True)


# load the glb model
def load_object(object_path: str) -> None:
    """Loads a model into the scene."""
    ext = os.path.splitext(object_path)[1].lower()
    if ext == ".glb" or ext == ".gltf":
        bpy.ops.import_scene.gltf(filepath=object_path, merge_vertices=True)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=object_path)
    elif ext == ".obj":
        bpy.ops.import_scene.obj(filepath=object_path)  # uses .mtl for textures
    elif ext == ".ply":
        bpy.ops.import_mesh.ply(filepath=object_path)   # vertex colors, no PBR textures
    else:
        raise ValueError(f"Unsupported file type: {object_path}")



def scene_bbox(single_obj=None, ignore_matrix=False):
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    for obj in scene_meshes() if single_obj is None else [single_obj]:
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            if not ignore_matrix:
                coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def scene_root_objects():
    for obj in bpy.context.scene.objects.values():
        if not obj.parent:
            yield obj


def scene_meshes():
    for obj in bpy.context.scene.objects.values():
        if isinstance(obj.data, (bpy.types.Mesh)):
            yield obj

# function from https://github.com/panmari/stanford-shapenet-renderer/blob/master/render_blender.py
def get_3x4_RT_matrix_from_blender(cam):
    bpy.context.view_layer.update()
    location, rotation = cam.matrix_world.decompose()[0:2]
    R = np.asarray(rotation.to_matrix())
    t = np.asarray(location)

    cam_rec = np.asarray([[1, 0, 0], [0, -1, 0], [0, 0, -1]], np.float32)
    R = R.T
    t = -R @ t
    R_world2cv = cam_rec @ R
    t_world2cv = cam_rec @ t

    RT = np.concatenate([R_world2cv,t_world2cv[:,None]],1)
    return RT

def normalize_scene():
    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)
    for obj in scene_root_objects():
        obj.scale = obj.scale * scale
    # Apply scale to matrix_world.
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    for obj in scene_root_objects():
        obj.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")

def apply_object_transforms(rx_deg: float, ry_deg: float, rz_deg: float, s: float) -> None:
    """Rotate (deg) and scale all root objects after normalization."""
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    for obj in scene_root_objects():
        # apply rotations in XYZ order
        obj.rotation_euler[0] += rx
        obj.rotation_euler[1] += ry
        obj.rotation_euler[2] += rz
        obj.scale = tuple(np.asarray(obj.scale) * s)
    bpy.context.view_layer.update()
def recenter_scene():
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    for obj in scene_root_objects():
        obj.matrix_world.translation += offset
    bpy.context.view_layer.update()
def fitted_orbit_distance(cam, margin=1.10):
    """Distance so the bounding sphere fits the camera frustum with a small margin."""
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    # radius of the bounding sphere of the bbox
    r = 0.5 * float(np.linalg.norm(np.array(bbox_max) - np.array(bbox_min)))
    # use real camera FOV (horizontal & vertical)
    angle_x = cam.data.angle_x
    angle_y = cam.data.angle_y
    d_x = r / max(math.tan(angle_x / 2.0), 1e-6)
    d_y = r / max(math.tan(angle_y / 2.0), 1e-6)
    return max(d_x, d_y) * margin

def save_images(object_file: str) -> None:
    # object_uid = os.path.basename(object_file).split(".")[0]
    object_uid = args.object_name
    os.makedirs(args.output_dir, exist_ok=True)

    reset_scene()
    # load the object
    load_object(object_file)
    # object_uid = os.path.basename(object_file).split(".")[0]
    ensure_vertex_colors_visible(only_if_no_textures=True) #add
    normalize_scene()
    # optional user transforms (applied after normalize-to-unit)
    # optional transforms after normalize-to-unit
    apply_object_transforms(getattr(args, "rotate_x", 0.0),
                        getattr(args, "rotate_y", 0.0),
                        getattr(args, "rotate_z", 0.0),
                        getattr(args, "scale",    1.0))
    recenter_scene()

    # create an empty object to track
    empty = bpy.data.objects.new("Empty", None)
    scene.collection.objects.link(empty)
    cam_constraint.target = empty

    world_tree = bpy.context.scene.world.node_tree
    back_node = world_tree.nodes['Background']
    env_light = 0.5
    back_node.inputs['Color'].default_value = Vector([env_light, env_light, env_light, 1.0])
    back_node.inputs['Strength'].default_value = 1.0

    base_dist = fitted_orbit_distance(cam, margin=1.0)
    distances = np.full(args.num_images, base_dist * float(args.camera_dist), dtype=np.float32)
    # distances = np.asarray([args.camera_dist for _ in range(args.num_images)])

    if args.camera_type=='fixed':
        azimuths = (np.arange(args.num_images)/args.num_images*np.pi*2).astype(np.float32)
        elevations = np.deg2rad(np.asarray([args.elevation] * args.num_images).astype(np.float32))
    elif args.camera_type=='random':
        azimuths = (np.arange(args.num_images) / args.num_images * np.pi * 2).astype(np.float32)
        elevations = np.random.uniform(args.elevation_start, args.elevation_end, args.num_images)
        elevations = np.deg2rad(elevations)
    else:
        raise NotImplementedError

    cam_pts = az_el_to_points(azimuths, elevations) * distances[:,None]
    cam_poses = []
    (Path(args.output_dir) / object_uid).mkdir(exist_ok=True, parents=True)
    for i in range(args.num_images):
        # set camera
        camera = set_camera_location(cam_pts[i])
        RT = get_3x4_RT_matrix_from_blender(camera)
        cam_poses.append(RT)

        render_path = os.path.join(args.output_dir, object_uid, f"{i:03d}.png")
        if os.path.exists(render_path): continue
        scene.render.filepath = os.path.abspath(render_path)
        bpy.ops.render.render(write_still=True)

    if args.camera_type=='random':
        K = get_calibration_matrix_K_from_blender(camera)
        cam_poses = np.stack(cam_poses, 0)
        save_pickle([K, azimuths, elevations, distances, cam_poses], os.path.join(args.output_dir, object_uid, "meta.pkl"))

if __name__ == "__main__":
    save_images(args.object_path)
