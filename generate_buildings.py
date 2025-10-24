import os

os.environ['ATTN_BACKEND'] = 'xformers'   # Optional: 'flash-attn' (default) or 'xformers'
os.environ["SPCONV_ALGO"] = "native"  # 'native' avoids benchmarking delay

import glob
import numpy as np
import imageio
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

# =========================
# CONFIG (constants only)
# =========================
IMAGES_DIR = "assets/custom_all"  # where your real photos live
RENDERS_ROOT = "assets/generated_views"  # each photo's renders in RENDERS_ROOT/<photo_stem>/
OUTPUT_DIR = "outputs/attn_sampler"  # outputs go here
SEED = 1

# Sampler params
SPARSE_STEPS = 12
SPARSE_CFG = 7.5
SLAT_STEPS = 12
SLAT_CFG = 3.0

# Choose runner
USE_ATTN  = True
USE_GATED = False  # set True if your pipeline has run_image_with_renders_gated
USE_WEIGHTED_SPARSE = True
GATE_WEIGHTS_PATH = "alignment_modules/gatealign_tau0.15_lr0.001.pth"

# Render a preview video?
WRITE_VIDEO = False
VIDEO_FPS = 30

# Save artifacts
SAVE_MESH = True
SAVE_GAUSSIANS = False  # set True to save gaussian clouds

# Attn-align config (only used if USE_ATTN=True)
ATTN_D = 128
ATTN_HEADS = 2
ATTN_TAU = 1.0
ATTN_DROPOUT = 0.0
ATTN_MODE = "multidiffusion"  # recommended for weighted view fusion
ATTN_WEIGHTS_PATH = "alignment_modules/attn_tokens_heads2_tau0.15.pth"  # <<< NEW (optional)

# =========================
# Helpers
# =========================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_single_image(path: str) -> Image.Image:
    img = Image.open(path)
    # Force materialize; avoid open file handles later
    cpy = img.copy()
    img.close()
    return cpy


def load_images(paths):
    imgs = []
    for p in paths:
        if not os.path.isfile(p):
            continue
        imgs.append(load_single_image(p))
    return imgs


def list_image_files(folder: str):
    exts = ("*.png", "*.jpg", "*.jpeg")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, ext)))
    files.sort()
    return files


# =========================
# Pipeline init
# =========================
pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
pipeline.cuda()

# If you implemented lazy gate weight loading via `pipeline.gate_weights_path`
# (as discussed earlier), you can set it here:
if GATE_WEIGHTS_PATH is not None:
    pipeline.gate_weights_path = GATE_WEIGHTS_PATH  # your _ensure_gate can pick this up

ensure_dir(OUTPUT_DIR)

# =========================
# Batch loop
# =========================
photo_paths = list_image_files(IMAGES_DIR)
if len(photo_paths) == 0:
    raise RuntimeError(f"No images found in {IMAGES_DIR}")

for i, photo_path in enumerate(photo_paths):
    stem = os.path.splitext(os.path.basename(photo_path))[0]
    print(f"\n=== {i+1} Processing: {stem} ===")

    # 1) Real photo
    real_image = load_single_image(photo_path)

    # 2) Renders folder with same name as the photo stem
    renders_dir = os.path.join(RENDERS_ROOT, stem)
    render_paths = list_image_files(renders_dir)
    if len(render_paths) == 0:
        print(f"[skip] No renders found in {renders_dir}")
        continue
    render_images = load_images(render_paths)

    # 3) Run pipeline
    try:
        if USE_ATTN:
            if USE_WEIGHTED_SPARSE:
                print("USING WEIGHTED SPARSE")
                outputs = pipeline.run_image_with_renders_attn_weighted(
                    real_image=real_image,
                    render_images=render_images,
                    seed=SEED,
                    sparse_structure_sampler_params={
                        "steps": SPARSE_STEPS,
                        "cfg_strength": SPARSE_CFG,
                    },
                    slat_sampler_params={"steps": SLAT_STEPS, "cfg_strength": SLAT_CFG},
                    preprocess_image=True,
                    mode=ATTN_MODE,  # typically "multidiffusion"
                    attn_D=ATTN_D,
                    attn_heads=ATTN_HEADS,
                    attn_tau=ATTN_TAU,
                    attn_dropout=ATTN_DROPOUT,
                )
            else:
                # NEW: attention-aligned path
                print("USING ATTN")
                outputs = pipeline.run_image_with_renders_attn(
                    real_image=real_image,
                    render_images=render_images,
                    seed=SEED,
                    sparse_structure_sampler_params={
                        "steps": SPARSE_STEPS,
                        "cfg_strength": SPARSE_CFG,
                    },
                    slat_sampler_params={"steps": SLAT_STEPS, "cfg_strength": SLAT_CFG},
                    preprocess_image=True,
                    mode=ATTN_MODE,  # typically "multidiffusion"
                    attn_D=ATTN_D,
                    attn_heads=ATTN_HEADS,
                    attn_tau=ATTN_TAU,
                    attn_dropout=ATTN_DROPOUT,
                )
        elif USE_GATED:
            if USE_WEIGHTED_SPARSE:
                outputs = pipeline.run_image_with_renders_gated_weighted(
                    real_image=real_image,
                    render_images=render_images,
                    seed=SEED,
                    sparse_structure_sampler_params={
                        "steps": SPARSE_STEPS,
                        "cfg_strength": SPARSE_CFG,
                    },
                    slat_sampler_params={"steps": SLAT_STEPS, "cfg_strength": SLAT_CFG},
                    preprocess_image=True,
                    mode="multidiffusion",  # weighted blending shines here
                    gate_D=128,
                )
            else:
                outputs = pipeline.run_image_with_renders_gated(
                    real_image=real_image,
                    render_images=render_images,
                    seed=SEED,
                    sparse_structure_sampler_params={
                        "steps": SPARSE_STEPS,
                        "cfg_strength": SPARSE_CFG,
                    },
                    slat_sampler_params={"steps": SLAT_STEPS, "cfg_strength": SLAT_CFG},
                    preprocess_image=True,
                    mode="stochastic",  # or "multidiffusion"
                    # gate_D=128,  # if you want to override the GateAlign hidden dim
                )
        else:
            outputs = pipeline.run_image_with_renders(
                real_image=real_image,
                render_images=render_images,
                seed=SEED,
                sparse_structure_sampler_params={
                    "steps": SPARSE_STEPS,
                    "cfg_strength": SPARSE_CFG,
                },
                slat_sampler_params={"steps": SLAT_STEPS, "cfg_strength": SLAT_CFG},
                preprocess_image=True,
                mode="stochastic",  # or "multidiffusion"
            )
    except Exception as e:
        print(f"[error] Pipeline failed for {stem}: {e}")
        continue

    # 4) Save outputs
    out_dir = os.path.join(OUTPUT_DIR, stem)
    ensure_dir(out_dir)

    # Save mesh
    if SAVE_MESH and "mesh" in outputs and len(outputs["mesh"]) > 0:
        try:
            glb = postprocessing_utils.to_glb(
                outputs["gaussian"][0],
                outputs["mesh"][0],
                simplify=0.95,         # ratio of triangles to remove during simplification
                texture_size=1024,     # resolution of baked texture map
            )
            glb_path = os.path.join(out_dir, f"{stem}.glb")
            glb.export(glb_path)
            print(f"[ok] GLB saved -> {glb_path}")
        except Exception as e:
            print(f"[warn] failed to export GLB for {stem}: {e}")

    # Save gaussians
    if SAVE_GAUSSIANS and "gaussian" in outputs and len(outputs["gaussian"]) > 0:
        gs_path = os.path.join(out_dir, "gaussians.npz")
        try:
            render_utils.save_gaussians(outputs["gaussian"][0], gs_path)
            print(f"[ok] gaussians -> {gs_path}")
        except Exception as e:
            print(f"[warn] failed to save gaussians for {stem}: {e}")

    # Optional preview video
    if WRITE_VIDEO:
        try:
            video_gs = render_utils.render_video(outputs["gaussian"][0])["color"]
            video_mesh = render_utils.render_video(outputs["mesh"][0])["normal"]
            frames = [
                np.concatenate([fg, fm], axis=1) for fg, fm in zip(video_gs, video_mesh)
            ]
            vid_path = os.path.join(out_dir, "preview.mp4")
            imageio.mimsave(vid_path, frames, fps=VIDEO_FPS)
            print(f"[ok] video -> {vid_path}")
        except Exception as e:
            print(f"[warn] failed to write video for {stem}: {e}")

print("\nDone.")
