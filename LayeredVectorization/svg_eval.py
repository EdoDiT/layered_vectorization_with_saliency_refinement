import cv2
import numpy as np
import sys
import torch
import os
from pathlib import Path
from scipy.stats import pearsonr
from scipy.spatial.distance import cosine
from skimage.morphology import thin

import pydiffvg
from utils.img_process import svg_to_img, rgba_to_rgb, sam_image
from scipy.spatial import KDTree

from controlnet_aux import PidiNetDetector

device = "cuda" if torch.cuda.is_available() else "cpu"

imgs = [
    "beach_vendor",
    "berengo_asylum",
    "berengo_coffee",
    "berengo_couple",
    "berengo_cruise",
    "berengo_road",
    "ghirri_lake",
    "ghirri_slide",
    "ghirri_swing",
    "gramps",
    "hiker",
    "lake_house",
    "mountain",
    "mountain_house",
    "nizar",
    "still_life",
    "sunbathing",
    "tree",
    "valley",
    "vietnam",
    "wide_valley",
]

def svg_to_numpy(svg_path: str) -> np.ndarray:
    canvas_width, canvas_height, shapes, shape_groups = pydiffvg.svg_to_scene(svg_path)
    img = svg_to_img(canvas_width, canvas_height, shapes, shape_groups, device)
    img = rgba_to_rgb(img, device)
    img = img.permute(1, 2, 0).detach().cpu().numpy()
    img = (img * 255).clip(0, 255).astype(np.uint8)
    return img

def thin_svg (img: np.ndarray, t: float):
    return thin(img > t)

def extract_edge_map(img: np.ndarray, pidi: PidiNetDetector) -> np.ndarray:
    H, W, _ = img.shape

    edge_map = pidi(img, detect_resolution=min(H, W),
                       image_resolution=min(H, W),
                       safe=False, scribble=False,
                       apply_filter=False, output_type="np")

    edge_map = cv2.resize(edge_map[:, :, 0], (W, H), interpolation=cv2.INTER_LINEAR)
    return edge_map.astype(np.float32) / 255.0

def match_edges(target_edges: np.ndarray, svg_edges: np.ndarray, r: float):
    target_points = np.argwhere(target_edges > 0)
    svg_points = np.argwhere(svg_edges > 0)

    matched_target = np.zeros(len(target_points), bool)
    matched_svg = np.zeros(len(svg_points), bool)

    if len(target_points) and len(svg_points):
        pairs = KDTree(target_points).sparse_distance_matrix(KDTree(svg_points), r, output_type='ndarray')
        for k in np.argsort(pairs["v"], kind="stable"):
            i, j = pairs["i"][k], pairs["j"][k]
            if not matched_target[i] and not matched_svg[j]:
                matched_target[i] = matched_svg[j] = True
    return target_points, svg_points, matched_target, matched_svg

def prf(target_points, svg_points, matched_target, matched_svg, w=None):
    target_weight = np.ones(len(target_points)) if w is None else w[target_points[:, 0], target_points[:, 1]]
    svg_weight = np.ones(len(svg_points)) if w is None else w[svg_points[:, 0], svg_points[:, 1]]
    R = (target_weight * matched_target).sum() / target_weight.sum() if len(target_points) else 0.0
    P = (svg_weight * matched_svg).sum() / svg_weight.sum() if len(svg_points) else 0.0
    F = 2 * P * R / (P + R) if P + R > 0 else 0.0
    return P, R, F

def similarity_metrics(target_path: str, svg_path: str, sal_path: str, pidi: PidiNetDetector) -> dict:

    # Load images
    target_img = cv2.imread(target_path, cv2.IMREAD_COLOR)
    if target_img is None:
        raise FileNotFoundError(f"Could not load image: {target_path}")
    target_img = cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB)

    svg_img = svg_to_numpy(svg_path)
    if svg_img is None:
        raise FileNotFoundError(f"Could not load image: {svg_path}")
    
    # Ensure images have the same shape
    assert target_img.shape == svg_img.shape, (target_img.shape, svg_img.shape)

    # Extract edge maps using PidiNet
    target_edge = extract_edge_map(target_img, pidi)
    svg_edge = extract_edge_map(svg_img, pidi)

    target_edge = thin_svg(target_edge, 0.5)
    svg_edge = thin_svg(svg_edge, 0.5)

    match = match_edges(target_edge, svg_edge, r=5)
    precision, recall, f1 = prf(*match)

    precisionW = recallW = f1W = float("nan")
    if sal_path is not None:
        saliency = cv2.imread(sal_path, cv2.IMREAD_GRAYSCALE)
        if saliency is None:
            raise FileNotFoundError(f"Could not load image: {sal_path}")
        if saliency.shape != target_img.shape[:2]:
            saliency = cv2.resize(saliency, (target_img.shape[1], target_img.shape[0]), interpolation=cv2.INTER_LINEAR)
        saliency = 0.1 + 0.9 * (saliency.astype(np.float32) / 255.0)
        precisionW, recallW, f1W = prf(*match, w=saliency)

    vis = np.full((*target_edge.shape, 3), 255, np.uint8)
    p_I, p_V, used_I, used_V = match
    vis[tuple(p_I[~used_I].T)] = (0, 0, 255)    # missed target edges (hurt recall)    - red
    vis[tuple(p_V[~used_V].T)] = (255, 0, 0)    # spurious render edges (hurt precision) - blue
    vis[tuple(p_V[used_V].T)]  = (0, 160, 0)    # matched                               - green
    
    debug_path = os.path.join(os.path.dirname(svg_path), "edges_debug.png")
    cv2.imwrite(debug_path, vis)          # BGR order: tuples above are B,G,R

    return {
        'precision': precision * 100,
        'recall': recall * 100,
        'f1': f1 * 100,
        'weighted_precision': precisionW * 100,
        'weighted_recall': recallW * 100,
        'weighted_f1': f1W * 100
    }

if __name__ == "__main__":

    keys = ["precision", "recall", "f1", "weighted_precision", "weighted_recall", "weighted_f1"]
    totals = {k: 0.0 for k in keys}
    n = 0

    pidi = PidiNetDetector.from_pretrained("lllyasviel/Annotators")
    pidi.to(device)

    for img in imgs:
        target_path = os.path.join("target_imgs", f"resized_{img}.jpg")
        svg_path = os.path.join("workdir", f"{img}_with_saliency", "final.svg")
        saliency_path = os.path.join("workdir", f"{img}_with_saliency", "saliency_map.png")

        try:
            m = similarity_metrics(target_path, svg_path, saliency_path, pidi)
            for k in keys:
                totals[k] += m[k]
            n += 1
        except FileNotFoundError as e:
            print(f"Error: {e}")
    
    print(f"Mean over {n} images:")
    print(f"  P / R / F1          : {totals['precision']/n:.2f} / {totals['recall']/n:.2f} / {totals['f1']/n:.2f}")
    print(f"  weighted P / R / F1 : {totals['weighted_precision']/n:.2f} / {totals['weighted_recall']/n:.2f} / {totals['weighted_f1']/n:.2f}")
