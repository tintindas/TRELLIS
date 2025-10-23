import os

# os.environ['ATTN_BACKEND'] = 'xformers'   # Optional: 'flash-attn' (default) or 'xformers'
os.environ["SPCONV_ALGO"] = "native"  # 'native' avoids benchmarking delay

import numpy as np
import imageio
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import render_utils

# Load a pretrained pipeline
pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
pipeline.cuda()

# --- Load your input images ---
real_image = Image.open("assets/example_multi_image/real_image.png")

render_images = [
    Image.open("assets/example_multi_image/render_1.png"),
    Image.open("assets/example_multi_image/render_2.png"),
    Image.open("assets/example_multi_image/render_3.png"),
]

# --- Run the pipeline ---
outputs = pipeline.run_image_with_renders(
    real_image=real_image,
    render_images=render_images,
    seed=1,
    sparse_structure_sampler_params={
        "steps": 12,
        "cfg_strength": 7.5,
    },
    slat_sampler_params={
        "steps": 12,
        "cfg_strength": 3,
    },
    preprocess_image=True,
    mode="stochastic",  # or 'multidiffusion'
)

# run with gate
# outputs = pipeline.run_image_with_renders_gated(
#     real_image=real_image,
#     render_images=render_images,
#     seed=1,
#     sparse_structure_sampler_params={"steps": 12, "cfg_strength": 7.5},
#     slat_sampler_params={"steps": 12, "cfg_strength": 3.0},
#     preprocess_image=True,
#     mode="stochastic",  # or "multidiffusion"
# )

# --- Render output preview ---
# video_gs = render_utils.render_video(outputs['gaussian'][0])['color']
# video_mesh = render_utils.render_video(outputs['mesh'][0])['normal']

# Combine Gaussian color and Mesh normal frames side-by-side
# video = [
#     np.concatenate([frame_gs, frame_mesh], axis=1)
#     for frame_gs, frame_mesh in zip(video_gs, video_mesh)
# ]

# imageio.mimsave("sample_real_with_renders.mp4", video, fps=30)
# print("Saved: sample_real_with_renders.mp4")

# Optional: save individual artifacts
render_utils.save_mesh(outputs["mesh"][0], "mesh.obj")
# render_utils.save_gaussians(outputs['gaussian'][0], "gaussians.npz")
