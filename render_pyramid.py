import trimesh
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

# We import exact functions from your MeshPad environment!
from meshpad.utils.pyrender_sketch import init_renderer, get_edge_pcd

def generate_reference_sketch(input_obj, output_jpg):
    print(f"[*] Initialization of MeshPad renderer...")
    renderer = init_renderer()

    print(f"[*] Loading mesh: {input_obj}")
    mesh = trimesh.load(input_obj, force="mesh")

    # We set up a fixed and angled camera to see 3 faces well. (In place of
    # get_random_location() we use fixed coordinates to prevent bad luck from choosing a flat
    # angle)
    location = np.array([1.5, -0.8, 1.5]) 
    up_vec = np.array([0, 1, 0])

    print("[*] Generating renderings via get_edge_pcd...")
    renders = get_edge_pcd(mesh, renderer, location, up_vec=up_vec)

    print("[*] Application of the post-processing logic (train style)...")
    # _
    
    # 1. Create 3 RGB channels
    sketch = np.stack([renders["edges"], renders["edges"], renders["edges"]], axis=0)
    
    # 2. Reverse: background becomes 1.0 (White), edges 0.0 (Black)
    sketch = (~sketch).astype(np.float32) 
    
    # 3. We find the mask for the "red" edges using the exact dilation of the training
    red_mask = maximum_filter(renders["depth_mask"], size=3)
    
    # 4. Color Red: Let's put the R channel (index 0) to 1.0 where there is the mask. Since the
    # G and B channels on the edges are 0.0, the result is (1.0, 0.0, 0.0) -> PURE RED!
    sketch[0, red_mask] = 1.0 
    # -----------------------------------------------------------------------

    # We convert from [C, H, W] (PyTorch format) to [H, W, C] (Image format)
    sketch_hwc = np.transpose(sketch, (1, 2, 0))
    
    # Multiplied by 255 to save in JPG
    sketch_img = (sketch_hwc * 255).astype(np.uint8)

    # Saving
    img = Image.fromarray(sketch_img)
    img.save(output_jpg)
    print(f"[*] SUCCESS! Perfect image saved in: {output_jpg}")

if __name__ == "__main__":
    # Use your original pyramid file (the one with the top vertex)
    FILE_INPUT = "data/dummy/overfitting/train/1.obj"
    FILE_OUTPUT = "demo/outputs/test_pyramid_training_style.jpg"
    
    try:
        generate_reference_sketch(FILE_INPUT, FILE_OUTPUT)
    except Exception as e:
        print(f"Error during generation: {e}")


