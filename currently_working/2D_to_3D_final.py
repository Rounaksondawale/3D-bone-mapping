"""
Bone Fracture 3D Reconstruction Pipeline
----------------------------------------
This script processes a 3D bone model (.glb) and X-ray image to:
1. Preprocess 3D mesh data.
2. Detect fractures from X-ray using YOLO.
3. Map fractures to the 3D model using landmarks.
4. Visualize fractured model parts.

Modules Required:
    - open3d
    - numpy
    - cv2
    - ultralytics
    - pymongo (optional for DB storage)

Author: [Your Name]
Date: [YYYY-MM-DD]
"""

# =====================
# Imports
# =====================
import os
import math
import copy
import numpy as np
import cv2
import open3d as o3d
from ultralytics import YOLO
import gridfs
from pymongo import MongoClient

# =====================
# Configuration
# =====================
MODEL_DATA_PATH = r"forearm_Bones.glb"
IMAGE_DATA_PATH = r"C:\Hackathon\3D bone mapping\working_code\WhatsApp Image 2025-06-01 at 22.33.46_7f2a5f5d.jpg"
YOLO_MODEL_PATH = "best(2).pt"
SCALE_PERCENT = 50  # Resize percentage for X-ray display

MODEL_LANDMARKS = {
    "ulna_head": (0.058, 0.35, 0.0),
    "ulna_tail": (0.0028, -0.43, 0.0),
    "radius_head": (-0.013, 0.35, 0.0),
    "radius_tail": (-0.07, -0.42, 0.0)
}

XRAY_LABELS = ['ulna head', 'ulna tail', 'radius head', 'radius tail']


# =====================
# Utility Functions
# =====================
def load_and_preprocess_mesh(path):
    """Load and clean 3D mesh."""
    mesh = o3d.io.read_triangle_mesh(path)
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.scale(1 / np.max(mesh.get_max_bound() - mesh.get_min_bound()), center=mesh.get_center())
    mesh.translate(-mesh.get_center())
    mesh.compute_vertex_normals()

    # Apply rotations
    R1 = mesh.get_rotation_matrix_from_axis_angle([np.pi, 0, 0])
    R2 = mesh.get_rotation_matrix_from_axis_angle([0, -np.pi / 2, 0])
    mesh.rotate(R2, center=(0, 0, 0))
    return mesh


def split_mesh_into_bones(mesh):
    """Split mesh into ulna and radius based on a cutting plane."""
    bbox = mesh.get_axis_aligned_bounding_box()
    min_bound, max_bound = bbox.get_min_bound(), bbox.get_max_bound()

    plane_height, plane_depth = max_bound[1] - min_bound[1], max_bound[2] - min_bound[2]
    plane_thickness = 0.001

    vertical_plane = o3d.geometry.TriangleMesh.create_box(
        width=plane_thickness, height=plane_height, depth=plane_depth
    )
    vertical_plane.translate((-plane_thickness / 2, -plane_height / 2, -plane_depth / 2))

    # Rotate plane
    angle_from_x = 94.11222884471846
    tilt_angle = angle_from_x - 90
    angle_rad = np.deg2rad(-tilt_angle)
    R = vertical_plane.get_rotation_matrix_from_axis_angle([0, 0, angle_rad])
    vertical_plane.rotate(R, center=vertical_plane.get_center())

    # Shift plane
    vertical_plane.translate((-0.015, 0, 0))

    # Separate mesh
    plane_normal = R @ np.array([1.0, 0.0, 0.0])
    plane_normal /= np.linalg.norm(plane_normal)
    plane_center = vertical_plane.get_center()
    points = np.asarray(mesh.vertices)
    signed_distances = np.dot(points - plane_center, plane_normal)

    mask_above = signed_distances > 0
    mask_below = signed_distances <= 0
    mesh_ulna = mesh.select_by_index(np.where(mask_above)[0].tolist())
    mesh_radius = mesh.select_by_index(np.where(mask_below)[0].tolist())

    mesh_ulna.paint_uniform_color([0.2, 0.8, 1.0])
    mesh_radius.paint_uniform_color([1.0, 0.4, 0.4])
    return mesh_ulna, mesh_radius


def draw_cylinder_between(p1, p2, radius=0.01, color=[1, 0, 0]):
    """Draw a cylinder between two 3D points."""
    p1, p2 = np.array(p1), np.array(p2)
    axis = p2 - p1
    height = np.linalg.norm(axis)
    midpoint = (p1 + p2) / 2

    cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height)
    cylinder.paint_uniform_color(color)
    cylinder.compute_vertex_normals()

    z_axis = np.array([0, 0, 1])
    axis_norm = axis / np.linalg.norm(axis)
    v = np.cross(z_axis, axis_norm)
    c = np.dot(z_axis, axis_norm)

    if np.linalg.norm(v) >= 1e-6:
        vx = np.array([[0, -v[2], v[1]],
                       [v[2], 0, -v[0]],
                       [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (np.linalg.norm(v) ** 2))
        cylinder.rotate(R, center=(0, 0, 0))
    cylinder.translate(midpoint)
    return cylinder


def click_landmarks(event, x, y, flags, param):
    """Mouse callback for X-ray landmark annotation."""
    img, resized, resize_factor, labels, points, index, xray_landmarks = param
    if event == cv2.EVENT_LBUTTONDOWN and index[0] < len(labels):
        label = labels[index[0]]
        orig_x, orig_y = int(x / resize_factor), int(y / resize_factor)
        points.append((orig_x, orig_y))
        xray_landmarks[label] = (orig_x, orig_y)

        cv2.circle(resized, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(resized, label, (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        index[0] += 1
        cv2.imshow("Image", resized)


def angle_from_negative_x(p1, p2, center=(0, 0)):
    """Compute fracture rotation angle from negative X-axis."""
    x1, y1 = p1[0] - center[0], p1[1] - center[1]
    x2, y2 = p2[0] - center[0], p2[1] - center[1]
    dx, dy = x2 - x1, y2 - y1

    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad) % 360
    angle_from_neg_x = (angle_deg - 180) % 360

    if angle_from_neg_x <= 90:
        return -(90 - angle_from_neg_x)
    elif angle_from_neg_x <= 180:
        return angle_from_neg_x - 90
    elif angle_from_neg_x <= 270:
        return 270 - angle_from_neg_x
    return 360 - angle_from_neg_x


def get_split_ratio(point_top, point_bottom, split_point):
    """Calculate vertical split ratio of fracture."""
    y_top, y_bottom, y_split = point_top[1], point_bottom[1], split_point[1]
    if y_top < y_bottom:
        y_top, y_bottom = y_bottom, y_top
    total_height = y_top - y_bottom
    return 1 - (y_top - y_split) / total_height if total_height else 0


def create_angle_mesh(mesh, angles, split_ratio):
    """Create rotated mesh parts for fracture visualization."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    min_y = vertices[:, 1].min()
    max_y = vertices[:, 1].max()
    mid_y = min_y + (max_y - min_y) * split_ratio
    top_mask = vertices[:, 1] >= mid_y
    bottom_mask = ~top_mask

    def rotate_part(mask, angle_deg, center_y):
        indices = np.where(mask)[0]
        sub_vertices = np.copy(vertices[indices])
        index_map = -np.ones(len(vertices), dtype=int)
        index_map[indices] = np.arange(len(indices))
        tri_mask = np.all(mask[triangles], axis=1)
        mapped_triangles = index_map[triangles[tri_mask]]
        angle_rad = np.radians(angle_deg)
        R = mesh.get_rotation_matrix_from_axis_angle([0, 0, angle_rad])
        center = [sub_vertices[:, 0].mean(), center_y, sub_vertices[:, 2].mean()]
        rotated = (R @ (sub_vertices - center).T).T + center
        sub_mesh = o3d.geometry.TriangleMesh()
        sub_mesh.vertices = o3d.utility.Vector3dVector(rotated)
        sub_mesh.triangles = o3d.utility.Vector3iVector(mapped_triangles)
        sub_mesh.compute_vertex_normals()
        return sub_mesh

    top_mesh = rotate_part(top_mask, angles[0], mid_y)
    bottom_mesh = rotate_part(bottom_mask, -angles[1], mid_y)
    return top_mesh + bottom_mesh


# =====================
# Main Execution
# =====================
if __name__ == "__main__":
    # Load 3D mesh and preprocess
    mesh = load_and_preprocess_mesh(MODEL_DATA_PATH)
    mesh_ulna, mesh_radius = split_mesh_into_bones(mesh)

    # Display X-ray for annotation
    img = cv2.imread(IMAGE_DATA_PATH)
    resize_factor = SCALE_PERCENT / 100
    resized_img = cv2.resize(img.copy(), None, fx=resize_factor, fy=resize_factor)
    points, index, xray_landmarks = [], [0], {}

    cv2.imshow("Image", resized_img)
    cv2.setMouseCallback("Image", click_landmarks,
                         param=(img, resized_img, resize_factor, XRAY_LABELS, points, index, xray_landmarks))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Run fracture detection
    model = YOLO(YOLO_MODEL_PATH)
    results = model(img)[0]
    Xray_breaks = {}
    h, w = img.shape[:2]
    cx = w // 2
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x_center, y_center = (x1 + x2) / 2, (y1 + y2) / 2
        if x_center < cx and 'radius break' not in Xray_breaks:
            Xray_breaks['radius break'] = (int(x_center - cx), int((h // 2) - y_center))
        elif x_center >= cx and 'ulna break' not in Xray_breaks:
            Xray_breaks['ulna break'] = (int(x_center - cx), int((h // 2) - y_center))

    # Apply fracture deformation
    fractured_ulna = mesh_ulna
    fractured_radius = mesh_radius

    if "ulna break" in Xray_breaks:
        split_ratio_ulna = get_split_ratio(xray_landmarks["ulna head"], xray_landmarks["ulna tail"], Xray_breaks["ulna break"])
        angle_ulna = angle_from_negative_x(xray_landmarks["ulna head"], Xray_breaks["ulna break"])
        fractured_ulna = create_angle_mesh(mesh_ulna, [angle_ulna, angle_ulna], split_ratio_ulna)

    if "radius break" in Xray_breaks:
        split_ratio_radius = get_split_ratio(xray_landmarks["radius head"], xray_landmarks["radius tail"], Xray_breaks["radius break"])
        angle_radius = angle_from_negative_x(xray_landmarks["radius head"], Xray_breaks["radius break"])
        fractured_radius = create_angle_mesh(mesh_radius, [angle_radius, angle_radius], split_ratio_radius)

    # Visualize result
    o3d.visualization.draw_geometries([fractured_radius, fractured_ulna])
