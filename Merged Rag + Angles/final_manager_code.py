import open3d as o3d
import numpy as np
import cv2
from ultralytics import YOLO
import math
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
import json
import os

def draw_cylinder_between(p1, p2, radius=0.01, color=[1, 0, 0]):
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

    if np.linalg.norm(v) < 1e-6:
        R = np.eye(3)
    else:
        vx = np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (np.linalg.norm(v) ** 2))

    cylinder.rotate(R, center=(0, 0, 0))
    cylinder.translate(midpoint)
    return cylinder

def angle_from_negative_x(p1, p2, center=(0, 0)):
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
    y_top, y_bottom, y_split = point_top[1], point_bottom[1], split_point[1]

    if y_top < y_bottom:
        y_top, y_bottom = y_bottom, y_top

    total_height = y_top - y_bottom
    return 1 - (y_top - y_split) / total_height if total_height else 0

def create_angle_mesh(mesh, angles, split_ratio):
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
        sub_triangles = triangles[tri_mask]
        mapped_triangles = index_map[sub_triangles]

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
    bottom_mesh = rotate_part(bottom_mask, angles[1], mid_y)
    return top_mesh + bottom_mesh

def get_deformed_part(mesh, split_ratio):
    if split_ratio is None:
        return "no break"

    bbox = mesh.get_axis_aligned_bounding_box()
    min_bound = bbox.get_min_bound()
    max_bound = bbox.get_max_bound()
    size = max_bound - min_bound

    y_min = min_bound[1]
    y_size = size[1]
    split_y = y_min + split_ratio * y_size

    ten_percent = 0.1 * y_size
    lower_y = split_y - ten_percent
    upper_y = split_y + ten_percent

    crop_min = np.array([min_bound[0], lower_y, min_bound[2]])
    crop_max = np.array([max_bound[0], upper_y, max_bound[2]])
    crop_bbox = o3d.geometry.AxisAlignedBoundingBox(crop_min, crop_max)

    deformed_part = mesh.crop(crop_bbox)
    return deformed_part

def get_api_key(path):

    with open(path, "r") as f:
        creds = json.load(f)

    return creds['api_key']

def get_embb_model():

    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_llm(api_key):

    llm = ChatGroq(api_key=api_key, model="llama3-70b-8192")
    return llm

def get_context(input, embedding_model):

    retriever = Chroma(
        persist_directory=r"C:\Hackathon\3D bone mapping\final_code\final_rag\ulna_chroma_db",
        embedding_function=embedding_model
    ).as_retriever()

    docs = retriever.invoke(input)
    context = "\n".join([doc.page_content for doc in docs])

    return context

def build_prompt(context, input_data):
    prompt_template = f"""
You are a medical reasoning assistant that predicts the likelihood of damage to specific forearm blood vessels and nerves.

### Context:
{context}

### Input Data:
{input_data}

### Task:
Using the provided context and input data, assess the likelihood (between 0.0 and 1.0) of damage to each of the following structures. 
Return your answer ONLY as a valid JSON object with these keys:
- radial_artery_damage_chance
- ulnar_artery_damage_chance
- anterior_interosseous_artery_damage_chance
- posterior_interosseous_artery_damage_chance
- cephalic_vein_damage_chance
- basilic_vein_damage_chance
- median_cubital_vein_damage_chance
- median_antebrachial_vein_damage_chance
- radial_veins_damage_chance
- ulnar_veins_damage_chance
- anterior_interosseous_vein_damage_chance
- posterior_interosseous_vein_damage_chance
- median_nerve_damage_chance
- ulnar_nerve_damage_chance
- radial_nerve_damage_chance
- notes  (1–3 sentences explaining reasoning and risk factors)

### Rules:
1. All *_damage_chance values must be numeric floats between 0.0 and 1.0.
2. The "notes" field must summarize why certain structures have higher or lower risk based on location, bone, and type of damage.
3. Output MUST be strictly valid JSON — no explanations, no markdown, no extra text outside the JSON.
4. Do not wrap JSON in code fences or add labels.
5. Use double quotes for all keys and string values.
"""
    return prompt_template

def main():
    # Data Path
    model_data = r"C:\Hackathon\3D bone mapping\Merged Rag + Angles\forearm_Bones.glb"
    # Fetch from user the image of xray 
    image_data = r"C:\Hackathon\3D bone mapping\Merged Rag + Angles\WhatsApp Image 2025-06-01 at 22.33.46_7f2a5f5d.jpg"

    # Load model and image
    mesh = o3d.io.read_triangle_mesh(model_data)
    img = cv2.imread(image_data)

    # Preprocess image
    scale_percent = 50
    width = int(img.shape[1] * scale_percent / 100)
    height = int(img.shape[0] * scale_percent / 100)
    resized_img = cv2.resize(img, (width, height))

    # Preprocess model
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()

    mesh.scale(1 / np.max(mesh.get_max_bound() - mesh.get_min_bound()), center=mesh.get_center())
    mesh.translate(-mesh.get_center())
    mesh.compute_vertex_normals()

    R1 = mesh.get_rotation_matrix_from_axis_angle([np.pi, 0, 0])
    R2 = mesh.get_rotation_matrix_from_axis_angle([0, -np.pi / 2, 0])
    R = R2 @ R1
    mesh.rotate(R2, center=(0, 0, 0))

    # Bounding Box around model
    bbox = mesh.get_axis_aligned_bounding_box()
    bbox.color = (1, 0, 0)
    min_bound = bbox.get_min_bound()
    max_bound = bbox.get_max_bound()
    size = max_bound - min_bound

    # Divide Mesh to make Clusters
    plane_height, plane_depth = size[1], size[2]
    plane_thickness = 0.001

    vertical_plane = o3d.geometry.TriangleMesh.create_box(
        width=plane_thickness,
        height=plane_height,
        depth=plane_depth
    )
    vertical_plane.translate((-plane_thickness/2, -plane_height/2, -plane_depth/2))

    center_x = (min_bound[0] + max_bound[0]) / 2
    vertical_plane.translate((center_x, 0, 0))

    angle_from_x = 94.11222884471846
    tilt_angle = angle_from_x - 90
    angle_rad = np.deg2rad(-tilt_angle)

    R = vertical_plane.get_rotation_matrix_from_axis_angle([0, 0, angle_rad])
    vertical_plane.rotate(R, center=vertical_plane.get_center())

    shift_amount = -0.015
    vertical_plane.translate((shift_amount, 0, 0))
    vertical_plane.paint_uniform_color([1, 0.7, 0.3])

    # Create Clusters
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

    # Model Landmarks
    model_landmarks = {
        "ulna_head": (0.058, 0.35, 0.0),
        "ulna_tail": (0.0028, -0.43, 0.0),
        "radius_head": (-0.013, 0.35, 0.0),
        "radius_tail": (-0.07, -0.42, 0.0)
    }

    # Landmark Marking
    ulna_line = draw_cylinder_between(model_landmarks["ulna_head"], model_landmarks["ulna_tail"], radius=0.01, color=[1, 0, 0])
    radius_line = draw_cylinder_between(model_landmarks["radius_head"], model_landmarks["radius_tail"], radius=0.01, color=[0, 1, 0])

    # Display Image
    # cv2.imshow("X-ray", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Landmark Selection with fixed implementation
    clone = img.copy()
    resize_factor = 0.5
    resized = cv2.resize(clone, None, fx=resize_factor, fy=resize_factor)

    class LandmarkSelector:
        def __init__(self):
            self.index = 0
            self.Xray_landmark = {}
            self.labels = ['ulna head', 'ulna tail', 'radius head', 'radius tail']
            self.points = []

        def click_landmarks(self, event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and self.index < len(self.labels):
                label = self.labels[self.index]
                orig_x, orig_y = int(x / resize_factor), int(y / resize_factor)
                self.points.append((orig_x, orig_y))
                self.Xray_landmark[label] = (orig_x, orig_y)

                cv2.circle(resized, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(resized, label, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                self.index += 1
                cv2.imshow("Image", resized)

                if self.index == len(self.labels):
                    h, w = img.shape[:2]
                    cx, cy = w // 2, h // 2

                    for k in self.Xray_landmark:
                        x, y = self.Xray_landmark[k]
                        self.Xray_landmark[k] = (x - cx, cy - y)

                    print("\n--> Centered Coordinates (origin at image center):")
                    for key, val in self.Xray_landmark.items():
                        print(f"{key} → {val}")

    selector = LandmarkSelector()
    cv2.imshow("Image", resized)
    cv2.setMouseCallback("Image", selector.click_landmarks)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    Xray_landmark = selector.Xray_landmark

    # Fracture detection
    h, w = img.shape[:2]
    cx = w // 2
    model = YOLO(r"C:\Hackathon\3D bone mapping\Merged Rag + Angles\best(2).pt")
    results = model(img)[0]
    boxes = []
    Xray_breaks = {}

    if len(results.boxes) == 0:
        print("❌ No fractures detected.")
    else:
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1

            boxes.append((x1, y1, x2, y2))

            if x_center < cx and 'radius break' not in Xray_breaks:
                Xray_breaks['radius break'] = (int(x_center - cx), int((h // 2) - y_center))
                print("→ radius fracture")
            elif x_center >= cx and 'ulna break' not in Xray_breaks:
                Xray_breaks['ulna break'] = (int(x_center - cx), int((h // 2) - y_center))
                print("→ ulna fracture")

    print("\n--> Detected Fracture Points (centered):")
    for k, v in Xray_breaks.items():
        print(f"{k} → {v}")

    # Create fractured meshes
    fractured_ulna = mesh_ulna
    fractured_radius = mesh_radius

    # Initialize empty lists for both bones
    bone_names = []
    damage_types = []
    locations = []
    top_angles = []
    bottom_angles = []

    # ULNA
    if "ulna break" in Xray_breaks and "ulna head" in Xray_landmark and "ulna tail" in Xray_landmark:
        split_ratio_ulna = get_split_ratio(
            Xray_landmark["ulna head"], Xray_landmark["ulna tail"], Xray_breaks["ulna break"]
        )
        top_angle_ulna = angle_from_negative_x(Xray_landmark["ulna head"], Xray_breaks["ulna break"])
        bottom_angle_ulna = angle_from_negative_x(Xray_breaks["ulna break"], Xray_landmark["ulna tail"])
        fractured_ulna = create_angle_mesh(mesh_ulna, angles=[top_angle_ulna, bottom_angle_ulna], split_ratio=split_ratio_ulna)

        bone_names.append("ulna")
        damage_types.append("crack")
        locations.append(split_ratio_ulna)
        top_angles.append(top_angle_ulna)
        bottom_angles.append(bottom_angle_ulna)
    else:
        fractured_ulna = mesh_ulna

    # RADIUS
    if "radius break" in Xray_breaks and "radius head" in Xray_landmark and "radius tail" in Xray_landmark:
        split_ratio_radius = get_split_ratio(
            Xray_landmark["radius head"], Xray_landmark["radius tail"], Xray_breaks["radius break"]
        )
        top_angle_radius = angle_from_negative_x(Xray_landmark["radius head"], Xray_breaks["radius break"])
        bottom_angle_radius = angle_from_negative_x(Xray_breaks["radius break"], Xray_landmark["radius tail"])
        fractured_radius = create_angle_mesh(mesh_radius, angles=[top_angle_radius, bottom_angle_radius], split_ratio=split_ratio_radius)

        bone_names.append("radius")
        damage_types.append("crack")
        locations.append(split_ratio_radius)
        top_angles.append(top_angle_radius)
        bottom_angles.append(bottom_angle_radius)
    else:
        fractured_radius = mesh_radius

    # Create JSON structure
    fracture_data = {
        "bone": bone_names,
        "damage": damage_types,
        "location": locations,
        "top_angle": top_angles,
        "bottom_angle": bottom_angles
    }

    api_path = r"C:\Hackathon\3D bone mapping\Merged Rag + Angles\creds.json"
    api_key = get_api_key(api_path)

    llm = get_llm(api_key)
    embedding_model = get_embb_model()

    query_text = f"Fracture in bones: {fracture_data['bone']}, damage: {fracture_data['damage']}, locations: {fracture_data['location']}"
    context = get_context(query_text, embedding_model)
    prompt = build_prompt(context, fracture_data)

    response_text = llm.invoke(prompt).content.strip()

    try:
        output_data = json.loads(response_text)
    except json.JSONDecodeError:
        print("Error: LLM output was not valid JSON.")
        print(response_text)
        return
    os.makedirs("Output", exist_ok=True)

    # Save output to file
    output_path = "Output/output.json"
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=4)

    print(f"JSON output saved to {output_path}")

    # Visualize results
    o3d.visualization.draw_geometries([fractured_radius, fractured_ulna])
    o3d.io.write_triangle_mesh("Output/output_model.glb", mesh)

if __name__ == "__main__":
    main()