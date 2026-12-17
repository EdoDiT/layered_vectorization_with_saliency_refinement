import argparse
import cv2
import numpy as np
import sys
import torch
import os
from pathlib import Path
from scipy.stats import pearsonr
from scipy.spatial.distance import cosine
from skimage.morphology import thin
import tqdm

from math import comb
from shapely.geometry import Polygon
from shapely.validation import make_valid
from shapely.geometry import LinearRing

import pydiffvg
from utils.img_process import svg_to_img, rgba_to_rgb, sam_image
from scipy.spatial import KDTree

from controlnet_aux import PidiNetDetector

device = "cuda" if torch.cuda.is_available() else "cpu"

# file names in target_imgs/; each result folder is named after the file without extension
imgs = [
    "beach_vendor.jpg",
    "berengo_asylum.jpg",
    "berengo_coffee.jpg",
    "berengo_couple.jpg",
    "berengo_cruise.jpg",
    "berengo_road.jpg",
    "disabled.jpg",
    "ghirri_lake.jpg",
    "ghirri_slide.jpg",
    "ghirri_swing.jpg",
    "gramps.jpg",
    "hiker.jpg",
    "lake_house.jpg",
    "mountain.jpg",
    "mountain_house.jpg",
    "nizar.jpg",
    "potatoes.jpg",
    "still_life.jpg",
    "sunbathing.jpg",
    "tree.jpg",
    "valley.jpg",
    "venice.jpg",
    "vietnam.jpg",
    "wide_valley.jpg",
    "robot.png",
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

def edge_similarity(target_path: str, svg_path: str, sal_path: str, pidi: PidiNetDetector) -> dict:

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

def _sample_bezier(ctrl: np.ndarray, n: int):
    deg = len(ctrl) - 1
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    return sum(comb(deg, i) * (1 - t) ** (deg - i) * t ** i * ctrl[i] for i in range(deg + 1))

def path_outline(path, samples_per_seg: int = 16):
    pts = path.points.detach().cpu().numpy()
    n = len(pts)
    outline, idx = [], 0
    for nc in path.num_control_points.cpu().numpy():
        ids = [(idx + j) % n for j in range(nc + 2)]
        outline.append(_sample_bezier(pts[ids], samples_per_seg))
        idx += nc + 1
    return np.concatenate(outline)

def sliver_count(svg_path: str, min_area_frac: float = 5e-4, min_width: float = 2.0):
    
    W, H, shapes, groups = pydiffvg.svg_to_scene(svg_path)

    min_area = min_area_frac * W * H
    is_sliver = []
    for shape in tqdm.tqdm(shapes, desc="Counting slivers", leave=False):
        poly = Polygon(path_outline(shape))
        area = poly.area if poly.is_valid else make_valid(poly).area
        perimeter = poly.exterior.length
        width = 2 * area / perimeter if perimeter > 0 else 0.0
        is_sliver.append(area < min_area or width < min_width)

    is_sliver = np.array(is_sliver, bool)

    # debug: original SVG with every sliver redrawn in red on top (hidden ones included)
    red = torch.tensor([1.0, 0.0, 0.0, 0.7])
    overlay = list(groups) + [pydiffvg.ShapeGroup(shape_ids=torch.tensor([i]), fill_color=red)
                              for i in np.flatnonzero(is_sliver)]
    pydiffvg.save_svg(os.path.join(os.path.dirname(svg_path), "slivers_debug.svg"),
                      W, H, shapes, overlay)

    is_sliver = np.array(is_sliver, bool)
    return {
        'n_paths': len(shapes),
        'n_slivers': is_sliver.sum().astype(int),
        'sliver_ratio': 100.0 * is_sliver.mean() if len(shapes) else 0.0
    }     

def _render_float(W, H, shapes, groups) -> np.ndarray:
    img = svg_to_img(W, H, shapes, groups, device)
    return rgba_to_rgb(img, device).permute(1, 2, 0).detach().cpu().numpy()


def redundancy(svg_path: str, tau: float = 0.04):

    W, H, shapes, groups = pydiffvg.svg_to_scene(svg_path)
    full = _render_float(W, H, shapes, groups)

    def change_without(removed: set) -> float:
        kept = [g for k, g in enumerate(groups) if k not in removed]
        return np.abs(_render_float(W, H, shapes, kept) - full).max()

    loo = np.array([change_without({k}) for k in tqdm.tqdm(range(len(groups)), desc="Finding redundant paths", leave=False)])

    removed = set()
    for k in np.argsort(loo, kind="stable"):
        if loo[k] > tau:
            break
        if change_without(removed | {k}) <= tau:
            removed.add(k)

    n = len(groups)
    return {
        'n_removable': len(removed),
        'removable_ratio': 100.0 * len(removed) / n if n else 0.0,
    }

def self_intersections(svg_path: str):

    _, _, shapes, _ = pydiffvg.svg_to_scene(svg_path)

    n_cross = sum(not LinearRing(path_outline(s)).is_simple for s in tqdm.tqdm(shapes, desc="Counting self-intersections", leave=False))
    n = len(shapes)

    return {
        'n_self_intersections': n_cross,
        'self_intersection_ratio': 100.0 * n_cross / n if n else 0.0
    }

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Evaluate the final.svg of each image in a workdir")
    parser.add_argument("--workdir", type=str, default="workdir/saliency",
                        help="Folder holding one <image name>/final.svg per image")
    args = parser.parse_args()

    keys = [
        "precision", "recall", "f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
        "n_paths", "n_slivers", "sliver_ratio",
        "n_removable", "removable_ratio",
        "n_self_intersections", "self_intersection_ratio",
        ]
    totals = {k: 0.0 for k in keys}
    n = 0

    pidi = PidiNetDetector.from_pretrained("lllyasviel/Annotators")
    pidi.to(device)

    for img in tqdm.tqdm(imgs, desc="Evaluating SVGs"):
        name = Path(img).stem
        target_path = os.path.join("target_imgs", img)
        svg_path = os.path.join(args.workdir, name, "final.svg")
        saliency_path = os.path.join(args.workdir, name, "saliency_map.png")
        if not os.path.exists(saliency_path):
            saliency_path = None

        try:
            m = edge_similarity(target_path, svg_path, saliency_path, pidi)
            m.update(sliver_count(svg_path))
            m.update(redundancy(svg_path))
            m.update(self_intersections(svg_path))
            for k in keys:
                totals[k] += m[k]
            n += 1
        except FileNotFoundError as e:
            tqdm.tqdm.write(f"Error: {e}")
    
    if n == 0:
        sys.exit(f"No image could be evaluated in {args.workdir}")

    print(f"Mean over {n} images in {args.workdir}:")
    print(f"  P / R / F1                : {totals['precision']/n:.2f} / {totals['recall']/n:.2f} / {totals['f1']/n:.2f}")
    print(f"  weighted P / R / F1       : {totals['weighted_precision']/n:.2f} / {totals['weighted_recall']/n:.2f} / {totals['weighted_f1']/n:.2f}")
    print(f"  paths / sliver %          : {totals['n_paths']/n:.1f} / {totals['sliver_ratio']/n:.2f}")
    print(f"  removable paths / %       : {totals['n_removable']/n:.1f} / {totals['removable_ratio']/n:.2f}")
    print(f"  self-intersections / %    : {totals['n_self_intersections']/n:.1f} / {totals['self_intersection_ratio']/n:.2f}")
