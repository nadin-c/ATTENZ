# from fastapi import FastAPI, UploadFile, File
# from fastapi.middleware.cors import CORSMiddleware
# import cv2
# import numpy as np
# import torch
# import base64
# from PIL import Image
# from io import BytesIO

# # ================= APP =================
# app = FastAPI(title="AI Visual Attention–Based Product Highlight Analyzer")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# device = torch.device("cpu")

# # ================= LOAD MiDaS (DEPTH) =================
# midas = torch.hub.load(
#     "intel-isl/MiDaS",
#     "DPT_Large",
#     trust_repo=True
# )
# midas.to(device).eval()

# midas_transform = torch.hub.load(
#     "intel-isl/MiDaS",
#     "transforms",
#     trust_repo=True
# ).dpt_transform

# # ================= UTILS =================

# def image_to_base64(img: np.ndarray) -> str:
#     _, buffer = cv2.imencode(".png", img)
#     return base64.b64encode(buffer).decode("utf-8")

# def get_depth(img: np.ndarray) -> np.ndarray:
#     inp = midas_transform(img).to(device)
#     with torch.no_grad():
#         pred = midas(inp)
#         depth = torch.nn.functional.interpolate(
#             pred.unsqueeze(1),
#             size=img.shape[:2],
#             mode="bicubic",
#             align_corners=False,
#         ).squeeze().cpu().numpy()

#     depth = (depth - depth.min()) / (depth.max() - depth.min())
#     return depth

# def get_saliency(img: np.ndarray) -> np.ndarray:
#     saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
#     success, sal_map = saliency.computeSaliency(img)
#     sal_map = cv2.resize(sal_map, (img.shape[1], img.shape[0]))
#     sal_map = (sal_map - sal_map.min()) / (sal_map.max() - sal_map.min())
#     return sal_map

# def get_texture(img: np.ndarray) -> np.ndarray:
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
#     lap = cv2.Laplacian(gray, cv2.CV_32F)
#     tex = np.abs(lap)
#     tex = (tex - tex.min()) / (tex.max() - tex.min())
#     return tex

# # ================= API =================

# @app.post("/analyze-product")
# async def analyze_product(image: UploadFile = File(...)):
#     contents = await image.read()

#     img = Image.open(BytesIO(contents)).convert("RGB")
#     img = np.array(img)
#     img = cv2.resize(img, (300, 300))

#     depth = get_depth(img)
#     saliency = get_saliency(img)
#     texture = get_texture(img)

#     importance = (depth ** 2) * saliency * (0.5 + texture)
#     importance = importance / importance.max()

#     product_attention = float(importance.mean() * 100)
#     background_attention = float(100 - product_attention)

#     depth_img = (depth * 255).astype(np.uint8)
#     saliency_img = (saliency * 255).astype(np.uint8)
#     importance_img = (importance * 255).astype(np.uint8)

#     return {
#         "product_attention_score": round(product_attention, 2),
#         "background_distraction_score": round(background_attention, 2),
#         "depth_map": image_to_base64(depth_img),
#         "saliency_map": image_to_base64(saliency_img),
#         "attention_map": image_to_base64(importance_img)
#     }

# if __name__ == "__main__":
#     import multiprocessing
#     multiprocessing.freeze_support()



# from fastapi import FastAPI, UploadFile, File
# from fastapi.middleware.cors import CORSMiddleware
# import cv2
# import numpy as np
# import torch
# import base64
# import time
# from PIL import Image
# from io import BytesIO
# from sklearn.cluster import KMeans

# # ================= APP =================
# app = FastAPI(title="AI Visual Attention–Based Product Highlight Analyzer")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# device = torch.device("cpu")

# # ================= LOAD MiDaS =================
# midas = torch.hub.load(
#     "intel-isl/MiDaS",
#     "DPT_Large",
#     trust_repo=True
# )
# midas.to(device).eval()

# midas_transform = torch.hub.load(
#     "intel-isl/MiDaS",
#     "transforms",
#     trust_repo=True
# ).dpt_transform

# # ================= UTILS =================

# def image_to_base64(img: np.ndarray) -> str:
#     _, buffer = cv2.imencode(".png", img)
#     return base64.b64encode(buffer).decode("utf-8")

# def rgb_to_hex(rgb):
#     return "#{:02x}{:02x}{:02x}".format(rgb[0], rgb[1], rgb[2])

# # ================= FEATURE MAPS =================

# def get_depth(img):
#     inp = midas_transform(img).to(device)
#     with torch.no_grad():
#         pred = midas(inp)
#         depth = torch.nn.functional.interpolate(
#             pred.unsqueeze(1),
#             size=img.shape[:2],
#             mode="bicubic",
#             align_corners=False,
#         ).squeeze().cpu().numpy()

#     depth = (depth - depth.min()) / (depth.max() - depth.min())
#     return depth

# def get_saliency(img):
#     saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
#     _, sal_map = saliency.computeSaliency(img)
#     sal_map = cv2.resize(sal_map, (img.shape[1], img.shape[0]))
#     sal_map = (sal_map - sal_map.min()) / (sal_map.max() - sal_map.min())
#     return sal_map

# def get_texture(img):
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
#     lap = cv2.Laplacian(gray, cv2.CV_32F)
#     tex = np.abs(lap)
#     tex = (tex - tex.min()) / (tex.max() - tex.min())
#     return tex

# # ================= DOMINANT COLORS =================

# def extract_dominant_colors(img, k=5):
#     img_small = cv2.resize(img, (200, 200))
#     lab = cv2.cvtColor(img_small, cv2.COLOR_RGB2LAB)
#     pixels = lab.reshape(-1, 3)

#     kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
#     labels = kmeans.fit_predict(pixels)

#     counts = np.bincount(labels)
#     percentages = counts / counts.sum()

#     lab_colors = kmeans.cluster_centers_.astype(np.uint8)
#     rgb_colors = cv2.cvtColor(
#         lab_colors.reshape(1, -1, 3),
#         cv2.COLOR_LAB2RGB
#     ).reshape(-1, 3)

#     idx = np.argsort(percentages)[::-1]

#     palette = []
#     for i in idx:
#         c = rgb_colors[i]
#         palette.append({
#             "rgb": [int(c[0]), int(c[1]), int(c[2])],
#             "hex": rgb_to_hex(c),
#             "percentage": round(float(percentages[i] * 100), 2)
#         })

#     return palette

# # ================= API =================

# @app.post("/analyze-product")
# async def analyze_product(image: UploadFile = File(...)):
#     start_time = time.time()

#     contents = await image.read()
#     pil_img = Image.open(BytesIO(contents)).convert("RGB")
#     img = np.array(pil_img)
#     img = cv2.resize(img, (300, 300))

#     # ---------- Feature Maps ----------
#     depth = get_depth(img)
#     saliency = get_saliency(img)
#     texture = get_texture(img)

#     # ---------- Visual Attention ----------
#     importance = (depth ** 2) * saliency * (0.5 + texture)
#     importance = importance / importance.max()

#     product_attention = float(importance.mean() * 100)
#     background_attention = 100 - product_attention

#     # ---------- TRUE Background Suppression ----------
#     mask = (importance > 0.35).astype(np.uint8)

#     foreground = img * mask[:, :, None]
#     background = cv2.GaussianBlur(img, (31, 31), 0)
#     final_image = foreground + background * (1 - mask[:, :, None])

#     # ---------- Heatmap Overlay ----------
#     importance_img = (importance * 255).astype(np.uint8)
#     heatmap = cv2.applyColorMap(importance_img, cv2.COLORMAP_JET)
#     overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

#     # ---------- Dominant Colors ----------
#     dominant_colors = extract_dominant_colors(img, k=5)

#     # ---------- Return ----------
#     return {
#         "original_image": image_to_base64(img),
#         "product_attention_score": round(product_attention, 2),
#         "background_distraction_score": round(background_attention, 2),
#         "dominant_colors": dominant_colors,
#         "depth_map": image_to_base64((depth * 255).astype(np.uint8)),
#         "saliency_map": image_to_base64((saliency * 255).astype(np.uint8)),
#         "attention_map": image_to_base64(importance_img),
#         "attention_overlay": image_to_base64(overlay),
#         "background_suppressed_image": image_to_base64(final_image),
#         "processing_time_seconds": round(time.time() - start_time, 2)
#     }

# if __name__ == "__main__":
#     import multiprocessing
#     multiprocessing.freeze_support()






from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import torch
import base64
import time
from PIL import Image
from io import BytesIO
from sklearn.cluster import KMeans
import warnings
from scipy import ndimage
warnings.filterwarnings('ignore')

# ================= APP =================
app = FastAPI(title="AI Visual Attention–Based Product Highlight Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cpu")

# ================= LOAD MiDaS =================
midas = torch.hub.load(
    "intel-isl/MiDaS",
    "DPT_Large",
    trust_repo=True
)
midas.to(device).eval()

midas_transform = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms",
    trust_repo=True
).dpt_transform

# ================= UTILS =================

def image_to_base64(img: np.ndarray) -> str:
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")

def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(rgb[0], rgb[1], rgb[2])

# ================= IMPROVED FEATURE MAPS =================

def get_improved_depth(img):
    """Improved depth estimation with edge preservation"""
    inp = midas_transform(img).to(device)
    with torch.no_grad():
        pred = midas(inp)
        depth = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

    # Normalize with percentile to reduce noise
    p1, p99 = np.percentile(depth, 1), np.percentile(depth, 99)
    depth = np.clip((depth - p1) / (p99 - p1), 0, 1)
    
    # Apply bilateral filter to preserve edges
    depth_uint8 = (depth * 255).astype(np.uint8)
    depth_filtered = cv2.bilateralFilter(depth_uint8, 9, 75, 75) / 255.0
    
    return depth_filtered

def get_improved_saliency(img):
    """Improved saliency with multiple methods"""
    # Method 1: Spectral Residual
    saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
    _, sal_map1 = saliency.computeSaliency(img)
    
    # Method 2: Fine Grained
    saliency2 = cv2.saliency.StaticSaliencyFineGrained_create()
    success, sal_map2 = saliency2.computeSaliency(img)
    
    if success:
        # Combine both methods
        sal_map = 0.7 * sal_map1 + 0.3 * sal_map2
    else:
        sal_map = sal_map1
    
    sal_map = cv2.resize(sal_map, (img.shape[1], img.shape[0]))
    
    # Apply Gaussian blur and thresholding
    sal_map = cv2.GaussianBlur(sal_map, (5, 5), 0)
    
    # Normalize with adaptive threshold
    sal_mean = sal_map.mean()
    sal_map = (sal_map - sal_mean) / (sal_map.max() - sal_mean + 1e-6)
    sal_map = np.clip(sal_map, 0, 1)
    
    return sal_map

def get_improved_texture(img):
    """Improved texture detection with multiple scales"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Multi-scale Laplacian
    texture_maps = []
    for sigma in [1, 2, 3]:
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
        lap = cv2.Laplacian(blurred, cv2.CV_32F)
        texture_maps.append(np.abs(lap))
    
    # Combine multi-scale textures
    tex = np.mean(texture_maps, axis=0)
    
    # Apply contrast enhancement
    tex = cv2.equalizeHist((tex * 255).astype(np.uint8)) / 255.0
    
    # Normalize
    tex = (tex - tex.min()) / (tex.max() - tex.min() + 1e-6)
    
    return tex

def create_refined_mask(attention_map):
    """Create refined binary mask with morphological operations"""
    # Adaptive thresholding
    thresh_val = np.percentile(attention_map, 70)
    mask = (attention_map > thresh_val).astype(np.uint8)
    
    # Morphological operations to clean mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Remove small noise
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
    
    # Find largest connected component (main object)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    if num_labels > 1:
        # Get largest component (skip background at index 0)
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (labels == largest_label).astype(np.uint8)
    
    # Smooth edges
    mask = cv2.GaussianBlur(mask.astype(float), (5, 5), 0)
    mask = (mask > 0.5).astype(np.uint8)
    
    return mask

# ================= ACCURATE FOREGROUND COLOR EXTRACTION =================

def extract_accurate_foreground_colors(img, attention_map, k=5):
    """
    Highly accurate foreground color extraction with multiple validation steps
    """
    # Step 1: Create refined mask
    mask = create_refined_mask(attention_map)
    
    # Debug: Save mask for visualization
    mask_vis = (mask * 255).astype(np.uint8)
    
    # Step 2: Validate mask quality
    mask_area = mask.sum()
    total_area = mask.size
    
    if mask_area / total_area < 0.01:  # Mask too small
        # Fallback to attention-based soft mask
        soft_mask = np.clip(attention_map, 0.3, 1)
        mask_weighted = soft_mask[:, :, np.newaxis]
        foreground_pixels = img[soft_mask > 0.3]
    else:
        # Use binary mask with dilation for boundary inclusion
        kernel = np.ones((3, 3), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel, iterations=1)
        mask_weighted = mask_dilated[:, :, np.newaxis].astype(float)
        foreground_pixels = img[mask_dilated > 0]
    
    # Step 3: Validate foreground pixel count
    if len(foreground_pixels) < 100:
        # Emergency fallback - use top 50% attention areas
        attention_sorted = np.sort(attention_map.flatten())[::-1]
        threshold = attention_sorted[min(len(attention_sorted)//2, len(foreground_pixels))]
        soft_mask = (attention_map > threshold).astype(float)
        mask_weighted = soft_mask[:, :, np.newaxis]
        foreground_pixels = img[attention_map > threshold]
    
    # Step 4: Sample representative pixels (avoid edges)
    if len(foreground_pixels) > 5000:
        # Use attention-weighted sampling
        attention_vals = attention_map[mask_weighted[:, :, 0] > 0]
        attention_vals = attention_vals / attention_vals.sum()
        
        if len(attention_vals) > 0 and len(attention_vals) == len(foreground_pixels):
            sample_indices = np.random.choice(
                len(foreground_pixels),
                size=min(5000, len(foreground_pixels)),
                p=attention_vals,
                replace=False
            )
            sampled_pixels = foreground_pixels[sample_indices]
        else:
            sampled_pixels = foreground_pixels[:5000]
    else:
        sampled_pixels = foreground_pixels
    
    # Step 5: Remove outliers using color statistics
    if len(sampled_pixels) > 100:
        # Convert to LAB for better color distance
        sampled_lab = cv2.cvtColor(
            sampled_pixels.reshape(-1, 1, 3).astype(np.uint8),
            cv2.COLOR_RGB2LAB
        ).reshape(-1, 3)
        
        # Remove color outliers
        color_mean = np.mean(sampled_lab, axis=0)
        color_std = np.std(sampled_lab, axis=0)
        
        # Keep pixels within 2 standard deviations
        inliers = np.all(
            np.abs(sampled_lab - color_mean) < 2 * color_std,
            axis=1
        )
        sampled_pixels = sampled_pixels[inliers]
    
    # Step 6: Check if we have enough valid pixels
    if len(sampled_pixels) < 10:
        # Final fallback - use k-means on whole image but weight by attention
        img_flat = img.reshape(-1, 3)
        attention_flat = attention_map.flatten()
        weights = attention_flat / attention_flat.sum()
        
        sample_size = min(5000, len(img_flat))
        indices = np.random.choice(len(img_flat), sample_size, p=weights)
        sampled_pixels = img_flat[indices]
    
    # Step 7: Perform accurate color clustering
    actual_k = min(k, len(np.unique(sampled_pixels, axis=0)))
    
    if actual_k < 2:
        # Single dominant color
        avg_color = np.median(sampled_pixels, axis=0).astype(int)
        return [{
            "rgb": [int(avg_color[0]), int(avg_color[1]), int(avg_color[2])],
            "hex": rgb_to_hex(avg_color),
            "percentage": 100.0
        }]
    
    # Convert to LAB for clustering
    lab_pixels = cv2.cvtColor(
        sampled_pixels.reshape(-1, 1, 3).astype(np.uint8),
        cv2.COLOR_RGB2LAB
    ).reshape(-1, 3)
    
    # Use optimized K-means
    kmeans = KMeans(
        n_clusters=actual_k,
        init='k-means++',
        n_init=20,
        max_iter=500,
        random_state=42
    )
    
    labels = kmeans.fit_predict(lab_pixels)
    
    # Calculate percentages
    unique, counts = np.unique(labels, return_counts=True)
    percentages = counts / counts.sum()
    
    # Get cluster centers in RGB
    lab_centers = kmeans.cluster_centers_.astype(np.uint8)
    rgb_centers = cv2.cvtColor(
        lab_centers.reshape(1, -1, 3),
        cv2.COLOR_LAB2RGB
    ).reshape(-1, 3)
    
    # Sort by percentage
    sorted_indices = np.argsort(percentages)[::-1]
    
    # Prepare palette
    palette = []
    for idx in sorted_indices:
        color_rgb = rgb_centers[idx]
        palette.append({
            "rgb": [int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2])],
            "hex": rgb_to_hex(color_rgb),
            "percentage": round(float(percentages[idx] * 100), 2)
        })
    
    # Ensure percentages sum to ~100%
    total_pct = sum(item["percentage"] for item in palette)
    if abs(total_pct - 100) > 1:
        scale_factor = 100 / total_pct
        for item in palette:
            item["percentage"] = round(item["percentage"] * scale_factor, 2)
    
    return palette

# ================= API =================

@app.post("/analyze-product")
async def analyze_product(image: UploadFile = File(...)):
    start_time = time.time()

    contents = await image.read()
    pil_img = Image.open(BytesIO(contents)).convert("RGB")
    img = np.array(pil_img)
    original_shape = img.shape
    img = cv2.resize(img, (400, 400))  # Increased resolution for better accuracy

    # ---------- Improved Feature Maps ----------
    depth = get_improved_depth(img)
    saliency = get_improved_saliency(img)
    texture = get_improved_texture(img)

    # ---------- Refined Visual Attention ----------
    # Weighted combination with validation
    depth_weighted = np.power(depth, 1.5)  # Less aggressive
    saliency_weighted = saliency
    texture_weighted = 0.3 + 0.7 * texture  # Adjusted range
    
    importance = depth_weighted * saliency_weighted * texture_weighted
    
    # Apply smoothing
    importance = cv2.GaussianBlur(importance, (7, 7), 0)
    
    # Normalize with robust statistics
    p95 = np.percentile(importance, 95)
    importance = np.clip(importance / (p95 + 1e-6), 0, 1)
    
    # ---------- Attention Scores ----------
    foreground_mask = create_refined_mask(importance)
    foreground_area = foreground_mask.sum()
    total_area = foreground_mask.size
    
    if foreground_area > 0:
        product_attention = float((importance * foreground_mask).sum() / foreground_area * 100)
        background_attention = 100 - product_attention
    else:
        product_attention = 50.0  # Default if no clear foreground
        background_attention = 50.0

    # ---------- Foreground Extraction ----------
    mask_3channel = np.stack([foreground_mask] * 3, axis=2)
    foreground = img * mask_3channel
    background = cv2.GaussianBlur(img, (51, 51), 30)  # More blur for background
    final_image = foreground + background * (1 - mask_3channel)

    # ---------- Visualization Maps ----------
    importance_img = (importance * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(importance_img, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)

    # ---------- Accurate Foreground Color Extraction ----------
    foreground_colors = extract_accurate_foreground_colors(img, importance, k=5)

    # ---------- Return ----------
    return {
        "original_image": image_to_base64(cv2.resize(img, (300, 300))),
        "product_attention_score": round(product_attention, 2),
        "background_distraction_score": round(background_attention, 2),
        "foreground_colors": foreground_colors,
        "depth_map": image_to_base64((depth * 255).astype(np.uint8)),
        "saliency_map": image_to_base64((saliency * 255).astype(np.uint8)),
        "attention_map": image_to_base64(importance_img),
        "attention_overlay": image_to_base64(overlay),
        "background_suppressed_image": image_to_base64(final_image),
        "mask_visualization": image_to_base64((foreground_mask * 255).astype(np.uint8)),
        "processing_time_seconds": round(time.time() - start_time, 2),
        "foreground_percentage": round(float(foreground_area / total_area * 100), 2)
    }

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()