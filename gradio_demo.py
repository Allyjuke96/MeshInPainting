# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import os
import shutil
from enum import Enum
from time import strftime

import cv2
import gradio as gr
import networkx as nx
import numpy as np
import torch
import trimesh
from accelerate import Accelerator
from PIL import Image
from scipy.spatial.transform import Rotation
import time
import csv

from meshpad.utils.auto_load_model import (
    load_add_model,
    load_del_model,
    load_speculator,
)
from meshpad.utils.pyrender_sketch import angle2location, get_edge_pcd, init_renderer


class State(Enum):
    ADD = 0
    DELETE = 1
    ACCEPT = 2


def update_during_generation(input_ids):
    input_ids = input_ids.cpu() - 3
    last_token = input_ids[0, -1]
    if last_token < 0:  # start, end, pad
        GVar.coor_loop_check = 0
        return
    if last_token == 128:  # split
        if GVar.coor_loop_check < 3:
            GVar.break_trigger["value"] = True
        GVar.coor_loop_check = 0
        return

    GVar.coor_loop_check += 1
    if GVar.coor_loop_check < 3:
        return

    if input_ids.shape[1] < 9:
        GVar.break_trigger["value"] = True
        return

    if GVar.coor_loop_check == 3:
        last9tokens = input_ids[0, -9:]
        last9coords = undiscretize(last9tokens)
        vertices = last9coords.reshape(3, 3).numpy()
        # vertices = vertices[:, [2, 0, 1]]
        vertices[:, [0, 2]] *= -1
        add_triangle(vertices)

    else:
        last3tokens = input_ids[0, -3:]
        last3coords = undiscretize(last3tokens)
        vertex = last3coords.numpy()
        # vertex = vertex[[2, 0, 1]]
        vertex[[0, 2]] *= -1
        add_vertex(vertex)


## global variables
class GVar:
    mesh = None
    step = 0
    data_dict = None
    sketchpad_scale = 4
    tmp_mesh = None
    tmp_sketch = None
    render_mesh = None
    state = State.ACCEPT
    break_trigger = {
        "value": False,
        "callback": update_during_generation,
    }
    fig_needs_update = True

    render_mesh_vert_s = ""
    render_mesh_face_s = ""

    # for live detokenize
    coor_loop_check = 0

    @classmethod
    def reset(cls):
        cls.mesh = None
        cls.step = 0
        cls.data_dict = None
        cls.tmp_mesh = None
        cls.tmp_sketch = None
        cls.state = State.ACCEPT
        cls.break_trigger["value"] = False
        cls.fig_needs_update = True
        cls.render_mesh = None
        cls.coor_loop_check = 0

        cls.render_mesh_vert_s = ""
        cls.render_mesh_face_s = ""


## Setup
renderer = init_renderer()
accelerator = Accelerator(mixed_precision="fp16")

print("Loading models...")
selection_model = load_del_model("pretrained/deletion/deletion.pth")
completion_model = load_add_model("pretrained/addition/addition.pth")
selection_model.eval(), completion_model.eval()
completion_speculator = load_speculator("pretrained/addition/speculator.pth")
completion_speculator.eval()

for model in [completion_model, completion_speculator, selection_model]:
    for name, param in model.named_parameters():
        if "layer_norm" in name or "bias" in name:
            param.data = param.data.float()  # keep layer norms and biases in fp32
        else:
            param.data = param.data.to(
                torch.float16
            )  # convert other parameters to bfloat16
    model.to(accelerator.device)
    model = accelerator.prepare(model)
print("Models loaded.")


head = """
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Three.js 101</title>
  <!--  Simple reset to delete the margins  -->
  <style>
    body { margin: 0; }
    canvas { width: 100%; height: 100% }
  </style>
  <!--  Three.js CDN  -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r83/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/gh/paulmasson/threejs-with-controls@r121/build/three.min.js"></script>
</head>
</html>
"""

body = """
<html>
    <body>
        <div id="demo"></div>
    </body>
  
    <script type="x-shader/x-fragment" id="PCSS">

            #define LIGHT_WORLD_SIZE 0.005
            #define LIGHT_FRUSTUM_WIDTH 3.75
            #define LIGHT_SIZE_UV (LIGHT_WORLD_SIZE / LIGHT_FRUSTUM_WIDTH)
            #define NEAR_PLANE 9.5

            #define NUM_SAMPLES 17
            #define NUM_RINGS 11
            #define BLOCKER_SEARCH_NUM_SAMPLES NUM_SAMPLES

            vec2 poissonDisk[NUM_SAMPLES];

            void initPoissonSamples( const in vec2 randomSeed ) {
                float ANGLE_STEP = PI2 * float( NUM_RINGS ) / float( NUM_SAMPLES );
                float INV_NUM_SAMPLES = 1.0 / float( NUM_SAMPLES );

                // jsfiddle that shows sample pattern: https://jsfiddle.net/a16ff1p7/
                float angle = rand( randomSeed ) * PI2;
                float radius = INV_NUM_SAMPLES;
                float radiusStep = radius;

                for( int i = 0; i < NUM_SAMPLES; i ++ ) {
                    poissonDisk[i] = vec2( cos( angle ), sin( angle ) ) * pow( radius, 0.75 );
                    radius += radiusStep;
                    angle += ANGLE_STEP;
                }
            }

            float penumbraSize( const in float zReceiver, const in float zBlocker ) { // Parallel plane estimation
                return (zReceiver - zBlocker) / zBlocker;
            }

            float findBlocker( sampler2D shadowMap, const in vec2 uv, const in float zReceiver ) {
                // This uses similar triangles to compute what
                // area of the shadow map we should search
                float searchRadius = LIGHT_SIZE_UV * ( zReceiver - NEAR_PLANE ) / zReceiver;
                float blockerDepthSum = 0.0;
                int numBlockers = 0;

                for( int i = 0; i < BLOCKER_SEARCH_NUM_SAMPLES; i++ ) {
                    float shadowMapDepth = unpackRGBAToDepth(texture2D(shadowMap, uv + poissonDisk[i] * searchRadius));
                    if ( shadowMapDepth < zReceiver ) {
                        blockerDepthSum += shadowMapDepth;
                        numBlockers ++;
                    }
                }

                if( numBlockers == 0 ) return -1.0;

                return blockerDepthSum / float( numBlockers );
            }

            float PCF_Filter(sampler2D shadowMap, vec2 uv, float zReceiver, float filterRadius ) {
                float sum = 0.0;
                float depth;
                #pragma unroll_loop_start
                for( int i = 0; i < 17; i ++ ) {
                    depth = unpackRGBAToDepth( texture2D( shadowMap, uv + poissonDisk[ i ] * filterRadius ) );
                    if( zReceiver <= depth ) sum += 1.0;
                }
                #pragma unroll_loop_end
                #pragma unroll_loop_start
                for( int i = 0; i < 17; i ++ ) {
                    depth = unpackRGBAToDepth( texture2D( shadowMap, uv + -poissonDisk[ i ].yx * filterRadius ) );
                    if( zReceiver <= depth ) sum += 1.0;
                }
                #pragma unroll_loop_end
                return sum / ( 2.0 * float( 17 ) );
            }

            float PCSS ( sampler2D shadowMap, vec4 coords ) {
                vec2 uv = coords.xy;
                float zReceiver = coords.z; // Assumed to be eye-space z in this code

                initPoissonSamples( uv );
                // STEP 1: blocker search
                float avgBlockerDepth = findBlocker( shadowMap, uv, zReceiver );

                //There are no occluders so early out (this saves filtering)
                if( avgBlockerDepth == -1.0 ) return 1.0;

                // STEP 2: penumbra size
                float penumbraRatio = penumbraSize( zReceiver, avgBlockerDepth );
                float filterRadius = penumbraRatio * LIGHT_SIZE_UV * NEAR_PLANE / zReceiver;

                // STEP 3: filtering
                //return avgBlockerDepth;
                return PCF_Filter( shadowMap, uv, zReceiver, filterRadius );
            }

    </script>
    
    <script type="x-shader/x-fragment" id="PCSSGetShadow">

        return PCSS( shadowMap, shadowCoord );

    </script>
</html>
"""

scripts = """
async (a) => {
    const width = 670;
    const height = 748 + 50;

    // Initialize global components if not already set
    function initializeGlobals() {
        if (!window.my_renderer_for_gradio) {
            window.my_renderer_for_gradio = new THREE.WebGLRenderer({ antialias: true });
            window.my_renderer_for_gradio.setClearColor("#FFFFFF");
            window.my_renderer_for_gradio.shadowMap.enabled = true;
            window.my_renderer_for_gradio.shadowMap.type = THREE.PCFSoftShadowMap;
            window.my_renderer_for_gradio.setSize(width, height);

            const viewer = document.getElementById("viewer_3d");
            viewer.innerHTML = ""; // Clear previous content
            viewer.appendChild(window.my_renderer_for_gradio.domElement);
        }

        if (!window.my_renderer_camera) {
            window.my_renderer_camera = new THREE.PerspectiveCamera(75, width / height, 0.1, 1000);
            window.my_renderer_camera.position.set(-0.8, 0.8, 0.8);
            window.my_renderer_camera.lookAt(new THREE.Vector3(0, 0, 0));
        }

        if (!window.my_renderer_controls) {
            window.my_renderer_controls = new THREE.OrbitControls(
                window.my_renderer_camera,
                window.my_renderer_for_gradio.domElement
            );
            window.my_renderer_controls.minDistance = 0.5;
            window.my_renderer_controls.maxDistance = 3;
            window.my_renderer_controls.addEventListener("change", render); // Render on user interaction
        }

        if (!window.my_renderer_scene) {
            window.my_renderer_scene = new THREE.Scene();

            const light = new THREE.DirectionalLight(0xffffff, 0.7);
            light.position.set(1, 1, 1);
            light.target.position.set(0, 0, 0);
            light.castShadow = true;
            light.shadow.mapSize.width = 2048;
            light.shadow.mapSize.height = 2048;
            light.shadow.bias = -0.001; // Tweak this value as needed
            light.shadow.camera.left = -1;
            light.shadow.camera.right = 1;
            light.shadow.camera.top = 1;
            light.shadow.camera.bottom = -1;
            light.shadow.camera.near = 0.5;
            light.shadow.camera.far = 4;

            const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);

            const planeGeometry = new THREE.PlaneGeometry(20, 20, 32, 32);
            const planeMaterial = new THREE.MeshStandardMaterial({ color: 0xffffff });
            const plane = new THREE.Mesh(planeGeometry, planeMaterial);
            plane.receiveShadow = true;
            plane.rotateX(-Math.PI / 2);
            plane.translateZ(-0.501);

            window.my_renderer_scene.add(light, ambientLight, plane);

            window.my_renderer_light = light;
            window.my_renderer_ambientLight = ambientLight;
            window.my_renderer_plane = plane;
            
            // Apply shader modification (only once)
            let shader = THREE.ShaderChunk.shadowmap_pars_fragment;

            shader = shader.replace(
                "#ifdef USE_SHADOWMAP",
                "#ifdef USE_SHADOWMAP" + document.getElementById("PCSS").textContent
            );

            shader = shader.replace(
                "#if defined( SHADOWMAP_TYPE_PCF )",
                document.getElementById("PCSSGetShadow").textContent + "#if defined( SHADOWMAP_TYPE_PCF )"
            );

            THREE.ShaderChunk.shadowmap_pars_fragment = shader;
        }
    }

    // Cleanup function
    function cleanUpScene(scene) {
        scene.traverse((object) => {
            if (object.isMesh) {
                object.geometry?.dispose();
                object.material?.dispose();
            }
        });

        scene.children = scene.children.filter(
            (child) =>
                child === window.my_renderer_light ||
                child === window.my_renderer_ambientLight ||
                child === window.my_renderer_plane
        );
    }

    // On-demand render function
    const render = () => {
        window.my_renderer_for_gradio.render(window.my_renderer_scene, window.my_renderer_camera);
    };

    function testFn() {
        initializeGlobals();
        cleanUpScene(window.my_renderer_scene);

        let geometry = new THREE.Geometry();
        eval(a); // Assuming `a` contains geometry-building code
        geometry.computeFaceNormals();
        
        // let geometry = new THREE.BoxGeometry(1, 1, 1);
        // geometry.translate(0, 0, 0); // Center the cube at the origin

        const material = new THREE.MeshPhongMaterial({ color: "#CD8C46", flatShading: true, side: THREE.DoubleSide });
        const cube = new THREE.Mesh(geometry, material);

        const wireframeGeo = new THREE.WireframeGeometry(cube.geometry);
        const wireframeMat = new THREE.LineBasicMaterial({ color: 0x000000 });
        const wireframe = new THREE.LineSegments(wireframeGeo, wireframeMat);
        cube.add(wireframe);

        cube.castShadow = true;
        cube.receiveShadow = true;
        window.my_renderer_scene.add(cube);
        
        // const helper = new THREE.CameraHelper(window.my_renderer_light.shadow.camera);
        // window.my_renderer_scene.add(helper);

        render(); // Render once after updates
    }

    // Execute only on explicit user action
    testFn();
}
"""


generation_args = {
    "num_beams": 1,
    "do_sample": True,
    "top_k": 10,
    "top_p": 0.8,
    "temperature": 0.5,
}


def undiscretize(
    t,
    low=-0.5,  # -0.5
    high=0.5,  # 0.5
    num_discrete=128,
):
    assert (t >= 0).all() and (t <= num_discrete - 1).all()
    assert high > low
    t = t.float()  # [0, num_discrete-1]

    t /= num_discrete  # 0<=t<1
    t = t * (high - low) + low  # -0.5 <= t < 0.5
    assert (t < high).all() and (t >= low).all()
    return t


def add_triangle(vertices):
    # Ensure vertices is a numpy array
    vertices = np.array(vertices)

    n_vertices = GVar.render_mesh_vert_s.count(";")
    for vi in vertices:
        GVar.render_mesh_vert_s += (
            f"geometry.vertices.push(new THREE.Vector3({vi[0]}, {vi[1]}, {vi[2]}));"
        )
    GVar.render_mesh_face_s += f"geometry.faces.push(new THREE.Face3({n_vertices}, {n_vertices + 1}, {n_vertices + 2}));"

    GVar.fig_needs_update = True


def add_vertex(vertex):
    n_vertices = GVar.render_mesh_vert_s.count(";")
    GVar.render_mesh_vert_s += f"geometry.vertices.push(new THREE.Vector3({vertex[0]}, {vertex[1]}, {vertex[2]}));"
    GVar.render_mesh_face_s += f"geometry.faces.push(new THREE.Face3({n_vertices - 2}, {n_vertices - 1}, {n_vertices}));"

    GVar.fig_needs_update = True


def rotate_gen2gt(mesh):
    vertices = mesh.vertices
    vertices = vertices[:, [2, 0, 1]]
    mesh.vertices = vertices
    return mesh


def mesh_to_str(mesh):
    if mesh is None:
        return "", ""
    v, f = mesh.vertices, mesh.faces
    r = Rotation.from_euler("xyz", [0, 90, 90], degrees=True)
    v = r.apply(v)
    str_mesh_vert = ""
    str_mesh_face = ""
    for vi in v:
        str_mesh_vert += (
            f"geometry.vertices.push(new THREE.Vector3({vi[0]}, {vi[1]}, {vi[2]}));"
        )
    for fi in f:
        str_mesh_face += (
            f"geometry.faces.push(new THREE.Face3({fi[0]}, {fi[1]}, {fi[2]}));"
        )
    return str_mesh_vert, str_mesh_face


def rotate_gt2gen(mesh):
    vertices = mesh.vertices
    vertices = vertices[:, [1, 2, 0]]
    mesh.vertices = vertices
    return mesh


def get_mesh_from_output_verts(outputs):
    success = True
    recon_mesh = outputs
    if recon_mesh[-1, -1, -1] == 0:
        success = False
    if not success:
        print(f"Failed to generate mesh, try again with different sampling")
        return None
    valid_mask = torch.all(~torch.isnan(recon_mesh.reshape((-1, 9))), dim=1)
    recon_mesh = recon_mesh[valid_mask]  # nvalid_face x 3 x 3
    vertices = recon_mesh.reshape(-1, 3).cpu()
    vertices_index = np.arange(len(vertices))  # 0, 1, ..., 3 x face
    triangles = vertices_index.reshape(-1, 3)

    scene_mesh = trimesh.Trimesh(
        vertices=vertices, faces=triangles, force="mesh", merge_primitives=True
    )
    scene_mesh.merge_vertices()
    scene_mesh.update_faces(scene_mesh.nondegenerate_faces())
    scene_mesh.update_faces(scene_mesh.unique_faces())
    scene_mesh.remove_unreferenced_vertices()
    scene_mesh.fix_normals()
    scene_mesh = rotate_gen2gt(scene_mesh)
    return scene_mesh


def resize4inference(image):
    new_size = (224, 224)
    image = image.resize(new_size, Image.NEAREST)
    return image


def resize4display(image):
    new_size = (224 * GVar.sketchpad_scale, 224 * GVar.sketchpad_scale)
    image = image.resize(new_size, Image.NEAREST)
    return image


def place_on_white_background(img):
    
    img = img.convert("RGBA")
    white_background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    combined_image = Image.alpha_composite(white_background, img)
    return combined_image


def pil_to_tensor(image):
    image_np = np.array(image)[..., :3]
    image_tensor = torch.tensor(image_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return image_tensor


def preprocess_before_generate(input_image):
    input_image = input_image.cuda()
    if GVar.data_dict is None:
        GVar.data_dict = {
            "image": input_image,
            "conditional_sequence": torch.tensor([[-1]]).cuda(),
            "conditional_id_sequence": torch.tensor([[-1]]).cuda(),
        }
    else:
        GVar.data_dict["image"] = input_image
    return GVar.data_dict


def render_sketch(mesh, xy_angle=45, z_angle=30):
    global renderer
    mesh = rotate_gt2gen(mesh.copy())
    vertices = mesh.vertices
    diag = np.linalg.norm(vertices, axis=1).max() * 2
    diag = max(diag, 1)
    mesh.vertices /= diag
    location = angle2location(z_angle * np.pi / 180, xy_angle * np.pi / 180)
    edge_pcd = get_edge_pcd(mesh, renderer, normalize=False, location=location)
    edge = edge_pcd["edges"]
    edge_img = np.stack([~edge, ~edge, ~edge], axis=-1).astype(np.uint8) * 255
    edge = Image.fromarray(edge_img)
    return edge


def process_mesh(mesh):
    mesh = rotate_gt2gen(mesh.copy())
    vertices = mesh.vertices
    faces = mesh.faces

    # normalized_verts = normalize_vertices(vertices)
    vertices, faces = sort_vertices_and_faces(vertices, faces)

    sequence, id_sequence = tokenize(trimesh.Trimesh(vertices=vertices, faces=faces))

    return sequence, id_sequence


def tokenize(mesh):
    num_tokens = 128
    naive_v_length = mesh.faces.shape[0] * 9

    graph = mesh.vertex_adjacency_graph

    unvisited_faces = mesh.faces.copy()
    dis_vertices = np.asarray((mesh.vertices.copy() + 0.5) * num_tokens)

    sequence = []
    while unvisited_faces.shape[0] > 0:
        # find the face with the smallest index
        if len(sequence) == 0 or sequence[-1] == -1:
            cur_face = unvisited_faces[0]
            unvisited_faces = unvisited_faces[1:]
            sequence.extend(cur_face.tolist())
        else:
            cur_cache = sequence[-2:]
            commons = sorted(
                list(nx.common_neighbors(graph, cur_cache[0], cur_cache[1]))
            )
            next_token = None
            for common in commons:
                common_face = sorted(np.array(cur_cache + [common]))
                # find index of common face
                equals = np.where((unvisited_faces == common_face).all(axis=1))[0]
                assert len(equals) == 1 or len(equals) == 0
                if len(equals) == 1:
                    next_token = common
                    next_face_index = equals[0]
                    break
            if next_token is not None:
                unvisited_faces = np.delete(unvisited_faces, next_face_index, axis=0)
                sequence.append(int(next_token))
            else:
                sequence.append(-1)  # split token

    final_sequence = []
    id_sequence = []
    split_flag = 3
    for token_id in sequence:
        if token_id == -1:
            final_sequence.append(num_tokens)  # split token
            id_sequence.append(3)
            split_flag = 3
        else:
            final_sequence.extend(dis_vertices[token_id].tolist())
            if split_flag == 0:
                id_sequence.extend([7, 8, 9])  # xyz for following triangle
            else:
                split_flag -= 1
                id_sequence.extend([4, 5, 6])  # xyz for starting triangle

    assert len(final_sequence) == len(id_sequence)
    cur_ratio = len(final_sequence) / naive_v_length

    return final_sequence, id_sequence


def sort_vertices_and_faces(vertices_, faces_):
    num_tokens = 128
    assert (vertices_ <= 0.5).all() and (vertices_ >= -0.5).all()  # [-0.5, 0.5]
    vertices = (vertices_ + 0.5) * num_tokens  # [0, num_tokens]
    # vertices -= 0.5  # for evenly distributed, [-0.5, num_tokens -0.5] will be round to 0 or num_tokens (-1)
    vertices_quantized_ = np.clip(vertices.round(), 0, num_tokens - 1).astype(
        int
    )  # [0, num_tokens -1]
    origin_face_num = len(faces_)

    cur_mesh = trimesh.Trimesh(vertices=vertices_quantized_, faces=faces_)

    cur_mesh.merge_vertices()
    cur_mesh.update_faces(cur_mesh.nondegenerate_faces())
    cur_mesh.update_faces(cur_mesh.unique_faces())
    cur_mesh.remove_unreferenced_vertices()

    sort_inds = np.lexsort(cur_mesh.vertices.T)
    vertices = cur_mesh.vertices[sort_inds]
    faces = [np.argsort(sort_inds)[f] for f in cur_mesh.faces]

    faces = [sorted(sub_arr) for sub_arr in faces]

    def sort_faces(face):
        return face[0], face[1], face[2]

    faces = sorted(faces, key=sort_faces)

    vertices = (
        vertices / num_tokens - 0.5
    )  # [0, num_tokens -1] to [-0.5, 0.5)  for computing

    return vertices, faces


def merge_mesh(mesh):
    if GVar.mesh is not None:
        merged_mesh = trimesh.util.concatenate([GVar.mesh, mesh])
        merged_mesh.merge_vertices()
        merged_mesh.update_faces(merged_mesh.nondegenerate_faces())
        merged_mesh.update_faces(merged_mesh.unique_faces())
        merged_mesh.remove_unreferenced_vertices()
        merged_mesh.fix_normals()
    else:
        merged_mesh = mesh
    return merged_mesh


def read_image(image_path):
    image = Image.open(image_path)
    return image


## gradio


def addition(sketch):
    save_name = strftime("%Y%m%d-%H%M%S")
    file_path = f"demo/outputs_eval_{save_name}.csv"
    GVar.render_mesh_vert_s, GVar.render_mesh_face_s = mesh_to_str(GVar.mesh)
    GVar.fig_needs_update = True
    input_sketch = None
    if sketch is not None and "composite" in sketch and sketch["composite"] is not None:
        # Opzione A: Usa l'immagine composita se disponibile (contiene strokes)
        input_sketch = sketch["composite"]
    elif GVar.tmp_sketch is not None:
        # Opzione B: Usa l'immagine caricata/renderizzata se il Canvas è vuoto
        input_sketch = GVar.tmp_sketch.copy()
    if input_sketch is None:
        return gr.skip(), "Errore: Caricare un'immagine o disegnare uno sketch."
    sketch = place_on_white_background(input_sketch)#(sketch["composite"])
    sketch = resize4inference(sketch)
    sketch = pil_to_tensor(sketch)
    data_dict = preprocess_before_generate(sketch)
    with accelerator.autocast():
        with torch.no_grad():
            with open(file_path, "w",newline='') as csvfile:
                fieldnames = ["CD", "LPIPL", "CLIP", "FID", "Infernce Time"]
                curr_time = time.time()
                GVar.break_trigger["value"] = False

                gen_output = completion_model.generate(
                    data_dict,
                    speculator=completion_speculator,
                    break_trigger=GVar.break_trigger,
                    **generation_args,
                )
                print("generate output value {}".format(gen_output[0]))
                gen_mesh = get_mesh_from_output_verts(gen_output[0])
                inf_time = time.time() - curr_time
                #curr_time = time.time()
                torch.cuda.empty_cache()

    merged_mesh = merge_mesh(gen_mesh)
    GVar.tmp_mesh = merged_mesh
    GVar.state = State.ADD

    GVar.render_mesh_vert_s, GVar.render_mesh_face_s = mesh_to_str(merged_mesh)
    GVar.fig_needs_update = True
    return (
        None,
        "Addition done! Click Accept to save the mesh or rerun the addition by clicking Add.",
    )


def deletion(sketch):
    sketch = place_on_white_background(sketch["composite"])
    sketch = resize4inference(sketch)
    sketch = pil_to_tensor(sketch)

    tmp_sketch = GVar.tmp_sketch.copy()
    tmp_sketch = resize4inference(tmp_sketch)
    tmp_sketch = pil_to_tensor(tmp_sketch)

    sketch[0, 1:] = tmp_sketch[0, 1:]

    data_dict = preprocess_before_generate(sketch)

    with accelerator.autocast():
        with torch.no_grad():
            # selection_model.cuda()
            selection_output = selection_model.predict(data_dict)
            # selection_model.cpu()
            torch.cuda.empty_cache()

    keep_mask = selection_output["pred_keep_label"].bool()
    partial_mesh_verts = selection_model.loop_detokenize(
        data_dict["sequence"], keep_mask
    )
    partial_mesh = get_mesh_from_output_verts(partial_mesh_verts[0])

    GVar.tmp_mesh = partial_mesh

    GVar.render_mesh_vert_s, GVar.render_mesh_face_s = mesh_to_str(partial_mesh)
    GVar.fig_needs_update = True
    GVar.state = State.DELETE
    return (
        None,
        "Deletion done! Click Accept to save the mesh or rerun the deletion by changing the sketch then click Delete.",
    )


def acceptance(
    sketch, render_after_addition, render_after_deletion, xy_degree, z_degree
):
    if GVar.state == State.ACCEPT:
        return gr.skip(), "No operation to accept"
    
    sketch = place_on_white_background(sketch["composite"])
    sketch = resize4inference(sketch)
    sketch.save(f"demo/outputs/sketch_{GVar.step}.png")

    GVar.mesh = GVar.tmp_mesh
    GVar.mesh.export(f"demo/outputs/mesh_{GVar.step}.obj")

    # update sketch
    if (GVar.state == State.ADD and render_after_addition) or (
        GVar.state == State.DELETE and render_after_deletion
    ):
        new_sketch = render_sketch(GVar.mesh, xy_degree, z_degree)
        new_sketch = resize4display(new_sketch)
    else:
        new_sketch = resize4display(sketch)

    # update data_dict
    sequence, id_sequence = process_mesh(GVar.mesh)
    GVar.data_dict["conditional_sequence"] = (
        torch.tensor(sequence).unsqueeze(0).long().cuda()
    )
    GVar.data_dict["conditional_id_sequence"] = (
        torch.tensor(id_sequence).unsqueeze(0).long().cuda()
    )
    # for deletion
    GVar.data_dict["sequence"] = GVar.data_dict["conditional_sequence"]
    GVar.data_dict["id_sequence"] = GVar.data_dict["conditional_id_sequence"]

    GVar.step += 1
    GVar.tmp_sketch = new_sketch
    GVar.state = State.ACCEPT

    text_output = f"Step {GVar.step}: Mesh saved successfully! You can continue adding or deleting."

    return new_sketch, text_output


def render_clicked(xy_degree, z_degree):
    if GVar.mesh is None:
        return gr.skip(), "No mesh to render"

    new_sketch = render_sketch(GVar.mesh, xy_degree, z_degree)
    new_sketch = resize4display(new_sketch)

    GVar.tmp_sketch = new_sketch

    text_output = f"Rendered edgemap of current mesh."

    return new_sketch, text_output


def reset():
    GVar.reset()
    shutil.rmtree("demo/outputs")
    os.makedirs("demo/outputs")
    return "Reset successfully!"


def save():
    save_name = strftime("%Y%m%d-%H%M%S")
    shutil.copytree("demo/outputs", f"demo/outputs_{save_name}")
    return "Save successfully!"


def stop():
    GVar.break_trigger["value"] = True
    return "Stopped addition!"


def drop_file(file_obj, make_red, apply_canny):
    if file_obj is None:
        return gr.skip(), None, gr.skip(), gr.skip()

    file_path = file_obj.name
    if file_path.endswith(".png") or file_path.endswith(".jpg"):
        image = read_image(file_obj.name)
        image = place_on_white_background(image)

        if apply_canny:
            image = resize4inference(image)
            image_np = np.array(image)
            edges = cv2.Canny(image_np, 100, 200)
            edges = np.stack([~edges, ~edges, ~edges], axis=-1)
            image = Image.fromarray(edges)

        image = resize4display(image)

        if make_red:
            image_np = np.array(image)
            image_np[..., 0] = 255  # Set the red channel to 255
            image = Image.fromarray(image_np)
        GVar.tmp_sketch = image.copy()
        return f"Loaded image.", None, image, gr.skip()
    else:

        def load_mesh(mesh_path):
            _ = reset()

            mesh = trimesh.load(mesh_path, force="mesh")
            mesh = rotate_gen2gt(mesh)
            GVar.tmp_mesh = mesh
            GVar.mesh = mesh
            GVar.state = State.ADD

            GVar.render_mesh_vert_s, GVar.render_mesh_face_s = mesh_to_str(mesh)
            GVar.fig_needs_update = True

            if GVar.data_dict is None:
                GVar.data_dict = {
                    "image": None,
                    "conditional_sequence": torch.tensor([[-1]]).cuda(),
                    "conditional_id_sequence": torch.tensor([[-1]]).cuda(),
                }

            # update data_dict
            sequence, id_sequence = process_mesh(GVar.mesh)
            GVar.data_dict["conditional_sequence"] = (
                torch.tensor(sequence).unsqueeze(0).long().cuda()
            )
            GVar.data_dict["conditional_id_sequence"] = (
                torch.tensor(id_sequence).unsqueeze(0).long().cuda()
            )
            # for deletion
            GVar.data_dict["sequence"] = GVar.data_dict["conditional_sequence"]
            GVar.data_dict["id_sequence"] = GVar.data_dict["conditional_id_sequence"]

            return gr.skip()

        return gr.skip(), None, gr.skip(), load_mesh(file_path)


css = """
.reset_button {
    background-color: #f44336; color: white
}

.accept_button {
    background-color: #04AA6D; color: white
}

.save_button {
    background-color: #008CBA; color: white
}

"""

with gr.Blocks(head=head, css=css) as demo:
    gr.HTML(body)
    gr.HTML(
        """
    <div style="padding: 20px; font-family: Arial, sans-serif;">
        <h1>Welcome to MeshPad 3D Editor</h1>
        <p>This application allows you to interact with and edit 3D models through sketches. You can add or delete parts and see the results in real-time.</p>
        <h2>How to Use:</h2>
        <ol>
            <li>Use the sketchpad on the left to draw or edit. We recommand to use a red brush of size 2 to draw new strokes, and use white brush to erase.</li>
            <li>Click the <strong>➕ Add Part</strong> button to add parts.</li>
            <li>Click the <strong>➖ Delete Part</strong> button to delete parts.</li>
            <li>Click the <strong>🛑 Stop</strong> button to stop the current operation.</li>
            <li>Click the <strong>🔄 Refresh Sketch</strong> button to refresh the sketch, according to the camera angles defined in the below sliders.</li>
            <li>Click the <strong>Accept Edit</strong> button to accept the edit.</li>
            <li>Click the <strong>Clear All</strong> button to clear the mesh.</li>
            <li>Click the <strong>Save Mesh</strong> button to save the mesh under <code>demo/outputs</code>.</li>
            <li>Drop an image or 3D model file into the file drop box to load it.</li>
            <li>Use the checkboxes to make strokes red or apply Canny edge detection to uploaded images.</li>
        </ol>
        <p>Enjoy your 3D editing experience!</p>
    </div>
    """
    )

    with gr.Row(equal_height=True, height=856):
        with gr.Column():
            sketchpad = gr.ImageEditor(
                width=250 * 3,
                height=250 * 3 + 50,
                crop_size=(224 * GVar.sketchpad_scale, 224 * GVar.sketchpad_scale),
                canvas_size=(224 * GVar.sketchpad_scale, 224 * GVar.sketchpad_scale),
                sources=(),
                layers=False,
                image_mode="RGBA",
                type="pil",
                brush=gr.Brush(
                    default_size=np.ceil(GVar.sketchpad_scale / 2),
                    colors=["#FF0000", "#FFFFFF", "#000000"],
                    default_color="#FF0000",
                    # color_mode="fixed"
                ),
            )
            with gr.Row():
                add_button = gr.Button("➕ Add Part")
                delete_button = gr.Button("➖ Delete Part")
                stop_button = gr.Button("🛑 Stop")
                render_button = gr.Button("🔄 Refresh Sketch")

        with gr.Column():
            plot = gr.Plot(elem_id="viewer_3d")
            with gr.Row(height=40):
                accept_button = gr.Button("Accept Edit", elem_classes=["accept_button"])
                reset_button = gr.Button("Clear All", elem_classes=["reset_button"])
                save_button = gr.Button("Save Mesh", elem_classes=["save_button"])
    with gr.Row(equal_height=True):
        with gr.Column(scale=4):
            with gr.Row():
                xy_degree = gr.Slider(
                    minimum=0,
                    maximum=180,
                    value=45,
                    label="Camera angle xy",
                    visible=True,
                )
                z_degree = gr.Slider(
                    minimum=0,
                    maximum=60,
                    value=30,
                    label="Camera angle z",
                    visible=True,
                )
            text = gr.Textbox("Information")

        file_drop = gr.File(label="Drop sketch or obj here", scale=2)
        with gr.Column():
            make_red_checkbox = gr.Checkbox(label="Make Strokes Red")
            apply_canny_checkbox = gr.Checkbox(label="Apply Canny")

    ### invisible
    render_after_addition = gr.Checkbox(
        label="Render after addition", value=True, visible=False
    )
    render_after_deletion = gr.Checkbox(label="Render after deletion", visible=False)

    ### realtime mesh update ###
    text_tmp = gr.Textbox("", visible=False)
    text_tmp.change(None, inputs=text_tmp, js=scripts)

    def tmp_func():
        if GVar.fig_needs_update:
            GVar.fig_needs_update = False
            return GVar.render_mesh_vert_s + GVar.render_mesh_face_s
        return gr.skip()

    gr.Timer(0.1).tick(tmp_func, outputs=text_tmp)
    ### END realtime mesh update ###

    add_button.click(fn=addition, inputs=sketchpad, outputs=[plot, text])
    delete_button.click(fn=deletion, inputs=sketchpad, outputs=[plot, text])
    accept_button.click(
        fn=acceptance,
        inputs=[
            sketchpad,
            render_after_addition,
            render_after_deletion,
            xy_degree,
            z_degree,
        ],
        outputs=[sketchpad, text],
    )
    stop_button.click(fn=stop, outputs=text)
    reset_button.click(fn=reset, outputs=text)
    save_button.click(fn=save, outputs=text)

    xy_degree.release(
        fn=render_clicked, inputs=[xy_degree, z_degree], outputs=[sketchpad, text]
    )
    z_degree.release(
        fn=render_clicked, inputs=[xy_degree, z_degree], outputs=[sketchpad, text]
    )

    file_drop.change(
        fn=drop_file,
        inputs=[file_drop, make_red_checkbox, apply_canny_checkbox],
        outputs=[text, file_drop, sketchpad, plot],
    )

    render_button.click(
        fn=render_clicked, inputs=[xy_degree, z_degree], outputs=[sketchpad, text]
    )

os.makedirs("demo/outputs", exist_ok=True)
demo.launch(share=False)
