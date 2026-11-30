import cv2
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import numpy as np
from PIL import Image
import os
import glob
from torchvision import transforms
import torch
import pydiffvg
from collections import Counter
from scipy.spatial.distance import cdist
from typing import Union,List
from tqdm import tqdm
import time
import random
from scipy.spatial import cKDTree

def svg_to_img(width: int, height: int, shapes, shape_groups, device):
    scene_args = pydiffvg.RenderFunction.serialize_scene(
        width, height, shapes, shape_groups
        )
    _render = pydiffvg.RenderFunction.apply
    img = _render(width,  # width
                height,  # height
                2,  # num_samples_x
                2,  # num_samples_y
                0,  # seed
                None,
                *scene_args)
    img = img.to(device)
    return img

def rgba_to_rgb(img: torch.Tensor, device, para_bg=None):
    if para_bg is None:
        para_bg = torch.tensor([1., 1., 1.], requires_grad=False, device=device)
    img = img[:, :, 3:4] * img[:, :, :3] + para_bg * (1 - img[:, :, 3:4])
    img = img.permute(2, 0, 1)
    return img

def sam_img_seq(device, simp_img_seq: list, masks_save_path: str = "-1", sam_conf: dict = None) -> list:
    def mask_preprocessing(masks):
        prepro_masks = []
        for mask in masks:
            filled_mask = filling_mask_holes(mask)
            num_labels, labels = cv2.connectedComponents(filled_mask)
            for i in range(1, num_labels):
                single_region = np.zeros_like(mask)
                single_region[labels == i] = 255
                prepro_masks.append(single_region)
        return prepro_masks
    
    def sorted_masks(masks):
        area_list=[]
        for mask in masks:
            area = cv2.countNonZero(mask)
            area_list.append(area)
        sorted_indices = sorted(range(len(area_list)), key=lambda k: area_list[k])
        sorted_indices.reverse()
        sorted_masks = []
        for i in sorted_indices:
            sorted_masks.append(masks[i])
        return sorted_masks
    
    all_masks = []
    with tqdm(total=len(simp_img_seq), desc="Processing image", unit="value") as pbar:
        for i,simp_img in enumerate(simp_img_seq):
            if masks_save_path != "-1":
                masks_save_path_i = f"{masks_save_path}/{i+1}"
                os.makedirs(masks_save_path_i,exist_ok=True)
                masks = sam_image(device, simp_img, masks_save_path_i, sam_conf)
            else:
                masks = sam_image(device, simp_img, "-1", sam_conf)
            masks = mask_preprocessing(masks)
            all_masks.append(sorted_masks(masks))
            pbar.update(1)
    all_masks.reverse()
    all_masks = [mask for sublist in all_masks for mask in sublist]
    return all_masks

def sam_image(device, image: Union[str, np.ndarray], masks_save_path: str = "-1", sam_conf: dict = None) -> list:
    sam_checkpoint = sam_conf["sam_checkpoint"]
    model_type = sam_conf["model_type"]
    if isinstance(image, str):
        image = cv2.imread(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)

    mask_generator_2 = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=sam_conf["points_per_side"],
        pred_iou_thresh=sam_conf["pred_iou_thresh"],
        stability_score_thresh=sam_conf["stability_score_thresh"],
        crop_n_layers=sam_conf["crop_n_layers"],
        crop_n_points_downscale_factor=sam_conf["crop_n_points_downscale_factor"],
        min_mask_region_area=sam_conf["min_mask_region_area"],  # Requires open-cv to run post-processing
        box_nms_thresh=sam_conf["box_nms_thresh"],
    )
    masks2 = mask_generator_2.generate(image)
    masks = [np.full(image.shape[:2], 255, dtype=np.uint8)]
    for i,mask in enumerate(masks2):
        image = np.where(mask['segmentation'], 255, 0).astype(np.uint8)
        masks.append(image)
        if masks_save_path != "-1":
            image = Image.fromarray(image)
            image.save(f'{masks_save_path}/{i}.png')
    return masks

def filling_mask_holes(image):
    if isinstance(image,str):
        image = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
    flood_fill_image = image.copy()
    h, w = image.shape[:2]
    mask = np.zeros((h+2, w+2), np.uint8)
    cv2.floodFill(flood_fill_image, mask, (0, 0), 255)
    flood_fill_inv = cv2.bitwise_not(flood_fill_image)
    filled_image = cv2.bitwise_or(image, flood_fill_inv)
    return filled_image

def layer_segmented_masks(layered_masks: list, unlayered_masks: list) -> list:
    while len(unlayered_masks)>0:
        found = False
        unlayered_mask = unlayered_masks.pop(0)
        for layer_i,layer in enumerate(layered_masks):
            if len(layer) > 0:
                for mask_i,mask in enumerate(layer):
                    area0 = cv2.countNonZero(mask)
                    area1 = cv2.countNonZero(unlayered_mask)
                    intersection_area = np.sum(mask.astype(np.float32)+unlayered_mask.astype(np.float32) == 510)
                    total_area = cv2.countNonZero(mask+unlayered_mask)
                    if intersection_area/total_area>0.70:  # 0.65
                        found = True
                        break 
                    if intersection_area/area0>=0.5 and area1>area0:
                        found = True
                        break 
                    if intersection_area/area1>=0.5 and area1<area0:
                        if layer_i == len(layered_masks)-1:
                            new_layer = [unlayered_mask]
                            layered_masks.append(new_layer)
                        break
                    if mask_i == len(layer)-1:
                        layered_masks[layer_i].append(unlayered_mask)
                        found = True
                        break

                if found:
                    break
    return layered_masks

def get_struct_masks_by_area(layerd_struct_masks: list, N: int):
    def get_top_n_indices(matrix,n):
        elements = []
        for i in range(len(matrix)):
            for j in range(len(matrix[i])):
                elements.append((matrix[i][j], i, j))
        sorted_elements = sorted(elements, key=lambda x: (-x[0], x[1], x[2]))
        indices = [(i, j) for val, i, j in sorted_elements[:n]]
        return indices
    
    if sum([len(x) for x in layerd_struct_masks])<= N:
        return layerd_struct_masks

    layer_area_list = []
    for struct_masks in layerd_struct_masks:
        area_list = []
        for struct_mask in struct_masks:
            area = np.sum(struct_mask.astype(np.float32))
            area_list.append(area)
        layer_area_list.append(area_list)
    indices = get_top_n_indices(layer_area_list,N)

    new_layerd_struct_masks = []
    for i,struct_masks in enumerate(layerd_struct_masks):
        new_struct_masks = []
        for j,struct_mask in enumerate(struct_masks):
            if (i,j) in indices:
                new_struct_masks.append(struct_mask)
        if len(new_struct_masks)>0:
            new_layerd_struct_masks.append(new_struct_masks)
    return new_layerd_struct_masks


def init_struct_target_imgs(layerd_struct_masks: list):
    struct_target_imgs = []
    struct_colors_list = []
    for i,monolayer_masks in enumerate(layerd_struct_masks):
        seg_image = 0
        mask_colors = []
        for mask in monolayer_masks:
            tensor0 = torch.zeros((3, 512, 512))
            color = []
            for channel in range(3):
                channel_value = 0.2 + (1 - 0.2) * torch.rand(1)
                tensor0[channel, :, :] = channel_value
                color.append(channel_value)
            mask_colors.append(color)

            # mask_image1 = Image.open(mask)
            mask_image1 = transforms.ToTensor()(Image.fromarray(mask))
            seg_image += tensor0*mask_image1
            seg_image = torch.clamp(seg_image, max=1.0)

        struct_target_imgs.append(seg_image)
        struct_colors_list.append(mask_colors)
    return struct_target_imgs, struct_colors_list


def find_closest_contours(contours):
    min_distance = float('inf')
    contours = [x[:, 0, :] for x in contours]
    for i, contour1 in enumerate(contours):
        for j, contour2 in enumerate(contours):
            if i >= j:
                continue
            distances = cdist(contour1, contour2)
            distance = np.min(distances)
            if distance < min_distance:
                min_distance = distance 
                row_idx, col_idx = np.where(distances == np.min(min_distance))
                closest_point_1 = contour1[row_idx[0]]
                closest_point_2 = contour2[col_idx[0]]
    return closest_point_1, closest_point_2



def save_contours_as_single_png(contour1, contour2, filename):
    # 找出所有轮廓点的最小和最大坐标
    all_points = np.vstack((contour1, contour2))
    min_x = np.min(all_points[:, 0, 0])
    max_x = np.max(all_points[:, 0, 0])
    min_y = np.min(all_points[:, 0, 1])
    max_y = np.max(all_points[:, 0, 1])

    # 创建空白图像
    width = max_x - min_x + 1
    height = max_y - min_y + 1
    image = np.zeros((height, width, 3), dtype=np.uint8)

    # 调整轮廓坐标以适应图像
    contour1_adj = contour1 - [min_x, min_y]
    contour2_adj = contour2 - [min_x, min_y]

    # 绘制轮廓
    cv2.drawContours(image, [contour1_adj], -1, (255, 255, 255), 1)
    cv2.drawContours(image, [contour2_adj], -1, (255, 255, 255), 1)

    # 保存图像
    cv2.imwrite(filename, image)


def init_path_by_mask(mask: Union[np.ndarray,torch.Tensor], epsilon: int = 5):
    def insert_points_in_segments(points, num_interpolations=2):
        def interpolate_points(point1, point2, num_interpolations):
            x_values = np.linspace(point1[0], point2[0], num=num_interpolations + 2)[1:-1]
            y_values = np.linspace(point1[1], point2[1], num=num_interpolations + 2)[1:-1]
            interpolated_points = np.column_stack((x_values, y_values))
            return interpolated_points
        new_points = []
        for i in range(len(points) - 1):
            point1 = points[i]
            point2 = points[i + 1]
            new_points.append(point1)
            interpolated_points = interpolate_points(point1, point2, num_interpolations)
            new_points.extend(interpolated_points)
        new_points.append(points[-1])
        return np.array(new_points)

    if isinstance(mask,torch.Tensor):
        mask = (mask).detach().cpu().numpy()
        mask = (mask*255).astype(np.uint8)

    mask = np.where(mask > 1, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    while len(contours)>1:
        point_1, point_2 = find_closest_contours(contours)
        cv2.line(mask, point_1, point_2, (255), 3)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    contour = contours[0]

    simplified_contour = cv2.approxPolyDP(contour, epsilon, closed=True)
    if len(simplified_contour)==2:
        new_point = np.array([simplified_contour[0,0,0]+random.uniform(2, 5),simplified_contour[0,0,1]+random.uniform(2, 5)])
        simplified_contour = np.insert(simplified_contour, 1, new_point, axis=0)
    if len(simplified_contour)==1:
        new_point = np.array([simplified_contour[0,0,0]+3,simplified_contour[0,0,1]+3])
        simplified_contour = np.insert(simplified_contour, 1, new_point, axis=0)
        new_point = np.array([simplified_contour[0,0,0]-3,simplified_contour[0,0,1]+3])
        simplified_contour = np.insert(simplified_contour, 1, new_point, axis=0)
    simplified_contour = simplified_contour[:,0,:]
    points = np.vstack((simplified_contour, simplified_contour[0]))
    # Insert control points for cubic Bezier curves
    points = insert_points_in_segments(points, num_interpolations=2)
    points = torch.FloatTensor(points[:-1])
    num_control_points = [2] * len(simplified_contour)
    path = pydiffvg.Path(
                        num_control_points=torch.LongTensor(num_control_points),
                        points=points,
                        stroke_width=torch.tensor(0.0),
                        is_closed=True
                    )
    return path

def get_mean_color(image: np.ndarray, mask: np.ndarray):
        masked_pixels = image[mask > 0]
        if len(masked_pixels) > 0:
            average_color = tuple(np.mean(masked_pixels, axis=0, dtype=int))
        else:
            average_color = (0, 0, 0)
        return average_color

def init_svg_by_mask(layerd_masks: list,target_img: np.ndarray, epsilon:int = 5):
    shapes =[]
    shape_groups=[]
    for masks in layerd_masks:
        for mask in masks:
            path = init_path_by_mask(mask,epsilon=epsilon)
            mean_color = get_mean_color(target_img,mask)
            path_group = pydiffvg.ShapeGroup(
                                    shape_ids=torch.LongTensor([len(shapes)]),
                                    fill_color=torch.tensor(list(mean_color)+[255])/255,
                                    stroke_color=torch.FloatTensor([0,0,0,1])
                                )
            shapes.append(path)
            shape_groups.append(path_group)
    return shapes,shape_groups


def color_fitting(shape_groups, target_img: np.ndarray, layerd_struct_masks: list, is_cluster: bool, k: int = 30):
    def combine_masks(masks):
        combine_masks = masks[0].copy()
        if len(masks)>1:
            for mask in masks[1:]:
                combine_masks+=mask
        return combine_masks
    if is_cluster:
        data = target_img.reshape((-1, 3))
        data = np.float32(data)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        centers = np.uint8(centers)
        segmented_data = centers[labels.flatten()]
        target_img = segmented_data.reshape((target_img.shape))

    most_common_color_list =[]
    for i,masks in enumerate(layerd_struct_masks):
        if i<=len(layerd_struct_masks)-2:
            masks_combine = combine_masks(layerd_struct_masks[i+1])
        else:
            masks_combine = np.zeros_like(masks[0])
        for j,mask in enumerate(masks):
            mask = mask - masks_combine
            mask_indices = np.where(mask == 255)
            colors = target_img[mask_indices]
            color_tuples = [tuple(color) for color in colors]
            color_counts = Counter(color_tuples)
            if color_counts:
                most_common_color = color_counts.most_common(1)[0][0]
            else:
                most_common_color = (0,0,0)
            most_common_color_list.append(list(most_common_color))
    for i,shape_group in enumerate(shape_groups):
        shape_group.fill_color=torch.FloatTensor(most_common_color_list[i]+[255])/255
    return shape_groups,target_img


def median_color_fitting(
    device,
    shapes: list,
    shape_groups: list,
    target_img: np.ndarray,
    is_cluster: bool = True,
    k: int = 80,
    min_visible_frac: float = 0.05,
):
    """
    Assign each structural shape the per-channel median RGB of target_img over its
    visible (uncovered) pixels in the current SVG stack. Shapes with less than
    min_visible_frac of their area visible keep their current color (avoiding 1px edge halos).
    Also returns the k-means clustered target_img (when is_cluster is True) so downstream
    Visual Refinement is unaffected.
    """
    img_height, img_width = target_img.shape[:2]

    with torch.no_grad():
        occluded = torch.zeros((img_height, img_width), dtype=torch.bool, device=device)
        for i in range(len(shapes) - 1, -1, -1):
            alpha_i = _render_alpha_mask(img_width, img_height, [shapes[i]], device)
            vis_i = alpha_i & (~occluded)
            occluded = occluded | alpha_i
            alpha_area = int(torch.sum(alpha_i).item())
            vis_area = int(torch.sum(vis_i).item())
            if alpha_area > 0 and vis_area > 0 and (vis_area / float(alpha_area)) >= min_visible_frac:
                vis_np = vis_i.detach().cpu().numpy()
                med_rgb = np.median(target_img[vis_np], axis=0).astype(np.float32) / 255.0
                shape_groups[i].fill_color = torch.FloatTensor(
                    [float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2]), 1.0]
                )

    target_img_cluster = target_img
    if is_cluster:
        data = np.float32(target_img.reshape((-1, 3)))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        centers = np.uint8(centers)
        target_img_cluster = centers[labels.flatten()].reshape(target_img.shape)

    return shape_groups, target_img_cluster

_LAB_DIRECTION_VECTORS = np.array(
    [
        # 6 principal Lab axes (±L, ±a, ±b) so neutral lightness shifts don't split across a/b=0
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        # 8 diagonal octant directions
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, -1.0, -1.0],
    ],
    dtype=np.float32,
)
_LAB_DIRECTION_VECTORS /= np.linalg.norm(_LAB_DIRECTION_VECTORS, axis=1, keepdims=True)


def select_mask_by_conn_area(
        pred: np.ndarray,
        gt: np.ndarray,
        saliency_map: np.ndarray,
        N: int = -1,
        min_de: float = 8.0,
        de_thresholds: tuple = (8.0, 14.0, 22.0, 32.0, 45.0, 65.0, 90.0),
        base_color_quantile: float = 0.25,
        score_exponent: float = 2.0,
        area_exponent: float = 0.7,
        saliency_log_strength: float = 2.0,
        saliency_base_weight: float = 0.05,
        nms_overlap_threshold: float = 0.5,
        min_area: int = 4,
        return_colors: bool = False,
    ):
    """
    Select visual refinement masks using CIELAB directional cumulative thresholding
    and sequential residual painting (semi-rendering) in Lab space.

    Each picked shape is immediately painted onto pred_lab in NumPy and candidates
    inside its bounding box are re-extracted, allowing multiple overlapping layers
    (e.g. eye socket -> eye -> pupil) to stack in exact back-to-front order within
    a single refinement round.
    """
    # 1. Convert pred and gt to (H, W, 3) float32 sRGB in [0, 1], then to CIELAB
    if pred.ndim == 3 and pred.shape[0] == 3 and pred.shape[2] != 3:
        pred_rgb = np.transpose(pred, (1, 2, 0)).astype(np.float32)
    else:
        pred_rgb = pred.astype(np.float32)
    if gt.ndim == 3 and gt.shape[0] == 3 and gt.shape[2] != 3:
        gt_rgb = np.transpose(gt, (1, 2, 0)).astype(np.float32)
    else:
        gt_rgb = gt.astype(np.float32)

    H, W = pred_rgb.shape[:2]
    pred_lab = _rgb01_to_lab(pred_rgb)
    gt_lab = _rgb01_to_lab(gt_rgb)

    # 2. Compute per-pixel saliency weight map in [saliency_base_weight, 1.0]
    if saliency_map is None:
        w_map = np.ones((H, W), dtype=np.float32)
    else:
        sal = saliency_map.astype(np.float32)
        if sal.max() > 1.0:
            sal = sal / 255.0
        sal = np.clip(sal, 0.0, 1.0)
        if saliency_log_strength > 0:
            log_sal = np.log(1.0 + saliency_log_strength * sal) / np.log(1.0 + saliency_log_strength)
        else:
            log_sal = sal
        base_w = float(np.clip(saliency_base_weight, 0.0, 1.0))
        w_map = base_w + (1.0 - base_w) * log_sal

    min_de_f = float(min_de)
    q = float(np.clip(base_color_quantile, 0.0, 1.0))
    p = float(score_exponent)
    area_exp = float(area_exponent)
    base_thresholds = sorted(set(float(t) for t in de_thresholds if float(t) >= min_de_f))
    if not base_thresholds:
        base_thresholds = [min_de_f]

    def _score_candidate(gx: int, gy: int, bw: int, bh: int, sub_mask: np.ndarray):
        area = int(np.count_nonzero(sub_mask))
        if area < min_area:
            return None
        sub_pred_lab = pred_lab[gy:gy + bh, gx:gx + bw][sub_mask]
        sub_gt_lab = gt_lab[gy:gy + bh, gx:gx + bw][sub_mask]
        sub_gt_rgb = gt_rgb[gy:gy + bh, gx:gx + bw][sub_mask]
        sub_w = w_map[gy:gy + bh, gx:gx + bw][sub_mask]

        sub_de = np.linalg.norm(sub_gt_lab - sub_pred_lab, axis=-1)
        de_q = float(np.quantile(sub_de, q))
        rim_sel = sub_de <= de_q
        rim_w = sub_w[rim_sel]
        rim_w_sum = float(np.sum(rim_w))
        if rim_w_sum <= 1e-8:
            return None

        c_base_lab = (rim_w[:, None] * sub_gt_lab[rim_sel]).sum(axis=0) / rim_w_sum
        c_base_rgb = (rim_w[:, None] * sub_gt_rgb[rim_sel]).sum(axis=0) / rim_w_sum

        de_after = np.linalg.norm(sub_gt_lab - c_base_lab, axis=-1)
        gain = (sub_de ** p) - (de_after ** p)
        raw_score = float(np.sum(sub_w * gain))
        if raw_score <= 0.0:
            return None

        final_score = raw_score * (area ** (area_exp - 1.0))
        return {
            'bbox': (gx, gy, bw, bh),
            'sub_mask': sub_mask,
            'area': area,
            'score': final_score,
            'color_lab': c_base_lab.astype(np.float32),
            'color_rgb': np.clip(c_base_rgb * 255.0, 0.0, 255.0),
        }

    def _extract_candidates_in_box(x0: int, y0: int, x1: int, y1: int):
        roi_delta = gt_lab[y0:y1, x0:x1] - pred_lab[y0:y1, x0:x1]
        roi_de = np.linalg.norm(roi_delta, axis=-1)
        roi_valid = roi_de >= min_de_f
        if not np.any(roi_valid):
            return []

        roi_dir = np.full(roi_de.shape, -1, dtype=np.int8)
        roi_dir[roi_valid] = np.argmax(
            roi_delta[roi_valid] @ _LAB_DIRECTION_VECTORS.T, axis=-1
        ).astype(np.int8)

        roi_max_de = float(roi_de[roi_valid].max())
        thresholds = [t for t in base_thresholds if t <= roi_max_de]
        if not thresholds:
            thresholds = [min_de_f]

        found = []
        present_dirs = np.unique(roi_dir[roi_valid])
        for d in present_dirs:
            d_mask = (roi_dir == d)
            d_max_de = float(roi_de[d_mask].max())
            for thresh in thresholds:
                if thresh > d_max_de:
                    break
                level_mask = (d_mask & (roi_de >= thresh)).astype(np.uint8)
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(level_mask, connectivity=4)
                for i in range(1, num_labels):
                    area = int(stats[i, cv2.CC_STAT_AREA])
                    if area < min_area:
                        continue
                    lx = int(stats[i, cv2.CC_STAT_LEFT])
                    ly = int(stats[i, cv2.CC_STAT_TOP])
                    bw = int(stats[i, cv2.CC_STAT_WIDTH])
                    bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                    sub_mask = (labels[ly:ly + bh, lx:lx + bw] == i)
                    cand = _score_candidate(x0 + lx, y0 + ly, bw, bh, sub_mask)
                    if cand is not None:
                        found.append(cand)
        return found

    # 3. Initial full-image candidate extraction
    candidates = _extract_candidates_in_box(0, 0, W, H)
    if not candidates:
        return ([], []) if return_colors else []

    # 4. Sequential semi-rendering loop: pick best -> paint onto pred_lab -> refresh affected region
    final_masks = []
    final_colors = []
    while candidates and (N <= 0 or len(final_masks) < N):
        best_idx = max(range(len(candidates)), key=lambda idx: candidates[idx]['score'])
        best = candidates.pop(best_idx)

        bx, by, bw, bh = best['bbox']
        bmask = best['sub_mask']

        full_mask = np.zeros((H, W), dtype=np.uint8)
        full_mask[by:by + bh, bx:bx + bw][bmask] = 255
        final_masks.append(full_mask)
        final_colors.append(best['color_rgb'])

        if N > 0 and len(final_masks) >= N:
            break

        # Paint the chosen shape onto pred_lab in-place
        pred_lab[by:by + bh, bx:bx + bw][bmask] = best['color_lab']

        # Update or drop any existing candidates whose pixels overlap the painted shape
        bx2, by2 = bx + bw, by + bh
        updated_candidates = []
        for c in candidates:
            cx, cy, cw, ch = c['bbox']
            cx2, cy2 = cx + cw, cy + ch
            # Fast bbox rejection
            if cx2 <= bx or cx >= bx2 or cy2 <= by or cy >= by2:
                updated_candidates.append(c)
                continue

            # Compute intersection slice in both masks
            ix1, iy1 = max(bx, cx), max(by, cy)
            ix2, iy2 = min(bx2, cx2), min(by2, cy2)
            b_inter = bmask[iy1 - by:iy2 - by, ix1 - bx:ix2 - bx]
            c_inter = c['sub_mask'][iy1 - cy:iy2 - cy, ix1 - cx:ix2 - cx]
            if not np.any(b_inter & c_inter):
                updated_candidates.append(c)
                continue

            # Cut out the painted pixels from this candidate; nested residuals inside
            # best's bbox will be freshly re-extracted below.
            new_sub = c['sub_mask'].copy()
            new_sub[iy1 - cy:iy2 - cy, ix1 - cx:ix2 - cx] &= ~b_inter
            if int(np.count_nonzero(new_sub)) >= min_area:
                refreshed = _score_candidate(cx, cy, cw, ch, new_sub)
                if refreshed is not None:
                    updated_candidates.append(refreshed)

        # Re-extract fresh residual candidates inside the painted shape's bounding box
        new_cands = _extract_candidates_in_box(bx, by, bx2, by2)
        updated_candidates.extend(new_cands)
        candidates = updated_candidates

    if return_colors:
        return final_masks, final_colors
    return final_masks

def insert_in_struct_layer(mask: Union[np.ndarray,torch.Tensor],struct_masks: List[np.ndarray]):
    if isinstance(mask,torch.Tensor):
        mask = (mask).detach().cpu().numpy()
        mask = (mask*255).astype(np.uint8)
    is_pseudo_struct_mask = False
    for index,pseudo_struct_mask in enumerate(struct_masks):
        mask_area = np.sum(mask==255)
        pseudo_struct_area = np.sum(pseudo_struct_mask==255)
        intersection_area = np.sum((mask.astype(np.uint16)+pseudo_struct_mask.astype(np.uint16))==510)
        if intersection_area/pseudo_struct_area>=0.7 and mask_area > 1.1*pseudo_struct_area:
            struct_masks.insert(index,np.full((mask.shape[0], mask.shape[1]), 255, dtype=np.uint8))
            is_pseudo_struct_mask = True
            break
    return is_pseudo_struct_mask,struct_masks,index


def add_visual_paths(shapes,shape_groups,device,
                     struct_path_num: int,
                     target_img: np.ndarray, 
                     pseudo_struct_masks: List[np.ndarray], 
                     is_opt_list: List[int] = [],
                     epsilon: int=5, 
                     N: int = 50,
                     saliency_map: np.ndarray = None,
                     min_de: float = 8.0,
                     de_thresholds: tuple = (8.0, 14.0, 22.0, 32.0, 45.0, 65.0, 90.0),
                     base_color_quantile: float = 0.25,
                     score_exponent: float = 2.0,
                     area_exponent: float = 0.7,
                     saliency_log_strength: float = 2.0,
                     saliency_base_weight: float = 0.05,
                     nms_overlap_threshold: float = 0.5):
    if len(is_opt_list)==0:
        is_opt_list = [0 for i in range(len(shapes))]

    img_height, img_width = target_img.shape[:2]
    raster_img = svg_to_img(img_width,img_height,shapes,shape_groups,device)
    raster_img = rgba_to_rgb(raster_img,device=device)
    raster_img = raster_img.detach().cpu().numpy()
    target_img1 = np.transpose((target_img/255.0).astype(np.float32), (2, 0, 1))

    masks, colors = select_mask_by_conn_area(
        pred=raster_img,
        gt=target_img1,
        saliency_map=saliency_map,
        N=N,
        min_de=min_de,
        de_thresholds=de_thresholds,
        base_color_quantile=base_color_quantile,
        score_exponent=score_exponent,
        area_exponent=area_exponent,
        saliency_log_strength=saliency_log_strength,
        saliency_base_weight=saliency_base_weight,
        nms_overlap_threshold=nms_overlap_threshold,
        return_colors=True,
    )

    if len(masks) == 0:
        return shapes,shape_groups,pseudo_struct_masks,is_opt_list,-1

    for mask, color in zip(masks, colors):
        path_group = pydiffvg.ShapeGroup(
                                shape_ids=torch.LongTensor([0]),
                                fill_color=torch.FloatTensor(list(color)+[255.0])/255.0,
                                stroke_color=torch.FloatTensor([0,0,0,1])
                            )

        mask = connect_mask_interior_exterior(mask)
        # print(np.max(mask))
        path = init_path_by_mask(mask,epsilon)
        is_pseudo_struct_mask,pseudo_struct_masks,insert_index=insert_in_struct_layer(mask,pseudo_struct_masks)
        if is_pseudo_struct_mask:
            shapes.insert(insert_index,path)
            shape_groups.insert(insert_index,path_group)
            is_opt_list.insert(insert_index,1)
            struct_path_num += 1
        else:
            shapes.append(path)
            shape_groups.append(path_group)
            is_opt_list.append(1)

    for index,shape_group1 in enumerate(shape_groups):
        shape_group1.shape_ids=torch.LongTensor([index])
    return shapes,shape_groups,pseudo_struct_masks,is_opt_list,struct_path_num

# def merge_path(shapes,shape_groups,device,
#                img_width: int, 
#                img_height: int,
#                struct_path_num: int,
#                pseudo_struct_masks: List[np.ndarray], 
#                is_opt_list: List[int],
#                color_threshold: float = 0.05,
#                overlapping_area_threshold: int = 3):
    
#     def is_merge(shape_img,shape_img1,color,color1):
#         if torch.sum((shape_img+shape_img1) > 1.9).item() >= overlapping_area_threshold and torch.sum(torch.abs(color-color1))<=color_threshold:
#             return True
#         else:
#             return False

#     def merge_obj(shape_img,shape_img1,color,color1,record1,record2):
#         new_shape_img = shape_img+shape_img1
#         new_shape_img = torch.clamp(new_shape_img,max=1)
#         new_color = ((color+color1)/2).detach()
#         new_record=record1+record2
#         return new_shape_img,new_color,new_record
    
#     def merge_objs_based_on_threshold(path_raster_imgs,path_color_list):
#         record_list = [[i] for i in range(len(path_raster_imgs))]
#         merged = False
#         i = 0
#         while i < len(path_raster_imgs):
#             j = i + 1
#             while j < len(path_raster_imgs):
#                 if is_merge(path_raster_imgs[i],path_raster_imgs[j],path_color_list[i],path_color_list[j]):
#                     new_shape_img,new_color,new_record = merge_obj(path_raster_imgs[i],path_raster_imgs[j],path_color_list[i],path_color_list[j],record_list[i],record_list[j])
#                     path_raster_imgs[i] = new_shape_img
#                     path_raster_imgs.pop(j)
#                     path_color_list[i] = new_color
#                     path_color_list.pop(j)
#                     record_list[i] = new_record
#                     record_list.pop(j)
#                     merged = True
#                 else:
#                     j += 1
#             if not merged:
#                 i += 1
#             else:
#                 merged = False
#         path_raster_imgs = [x for i,x in enumerate(path_raster_imgs) if len(record_list[i])>1]
#         path_color_list = [x for i,x in enumerate(path_color_list) if len(record_list[i])>1]
#         record_list = [x for i,x in enumerate(record_list) if len(record_list[i])>1]
#         return record_list,path_raster_imgs,path_color_list
    
#     struct_shapes,struct_shape_groups = shapes[:struct_path_num],shape_groups[:struct_path_num]
#     visual_shapes,visual_shape_groups = shapes[struct_path_num:],shape_groups[struct_path_num:]

#     black_pg = torch.tensor([0., 0., 0.], requires_grad=False, device=device)
#     white_path_group = pydiffvg.ShapeGroup(
#                                 shape_ids=torch.LongTensor([0]),
#                                 fill_color=torch.FloatTensor([1,1,1,1]),
#                                 stroke_color=torch.FloatTensor([1,1,1,1])
#                             )
#     path_raster_imgs=[]
#     for shape in visual_shapes:
#         img = svg_to_img(img_width,img_height,[shape],[white_path_group],device)
#         img = rgba_to_rgb(img,device=device,para_bg=black_pg)
#         img = img[0]
#         path_raster_imgs.append(img)
#     path_color_list=[]
#     for shape_group in visual_shape_groups:
#         path_color_list.append(shape_group.fill_color)

#     record_list,merge_imgs,merge_color_list = merge_objs_based_on_threshold(path_raster_imgs,path_color_list)

#     flattened_record_list = [item for sublist in record_list for item in sublist]       
#     visual_shapes = [x for i,x in enumerate(visual_shapes) if i not in flattened_record_list]
#     visual_shape_groups = [x for i,x in enumerate(visual_shape_groups) if i not in flattened_record_list]
#     is_opt_list = is_opt_list[:len(shapes)-len(flattened_record_list)]

#     for i,record in enumerate(record_list):
#         if len(record)>1:
#             new_mask = connect_mask_interior_exterior(merge_imgs[i])
#             merge_path = init_path_by_mask(new_mask)
#             merge_path_group = pydiffvg.ShapeGroup(
#                             shape_ids=torch.LongTensor([0]),
#                             fill_color=merge_color_list[i],
#                             stroke_color=torch.FloatTensor([0,0,0,1])
#                         )
#             is_pseudo_struct_mask,pseudo_struct_masks,insert_index = insert_in_struct_layer(merge_imgs[i],pseudo_struct_masks)
#             if is_pseudo_struct_mask:
#                 struct_shapes.insert(insert_index,merge_path)
#                 struct_shape_groups.insert(insert_index,merge_path_group)
#                 is_opt_list.insert(insert_index,1)
#                 struct_path_num += 1
#             else:
#                 visual_shapes.append(merge_path)
#                 visual_shape_groups.append(merge_path_group)
#                 is_opt_list.append(1)
#     shapes = struct_shapes+visual_shapes
#     shape_groups = struct_shape_groups+visual_shape_groups

#     for index,shape_group in enumerate(shape_groups):
#         shape_group.shape_ids=torch.LongTensor([index])   

#     return shapes,shape_groups,pseudo_struct_masks,is_opt_list,struct_path_num

def merge_path(shapes,shape_groups,device,
               img_width: int, 
               img_height: int,
               struct_path_num: int,
               pseudo_struct_masks: List[np.ndarray], 
               is_opt_list: List[int],
               color_threshold: float = 0.05,
               overlapping_area_threshold: int = 3):
    
    def is_merge(shape_img,shape_img1,color,color1):
        if torch.sum((shape_img+shape_img1) > 1.9).item() >= overlapping_area_threshold and torch.sum(torch.abs(color-color1))<=color_threshold:
            return True
        else:
            return False

    def merge_obj(shape_img,shape_img1,color,color1,record1,record2):
        new_shape_img = shape_img+shape_img1
        new_shape_img = torch.clamp(new_shape_img,max=1)
        new_color = ((color+color1)/2).detach()
        new_record=record1+record2
        return new_shape_img,new_color,new_record
    
    def merge_objs_based_on_threshold(path_raster_imgs,path_color_list):
        record_list = [[i] for i in range(len(path_raster_imgs))]
        merged = False
        i = 0
        while i < len(path_raster_imgs):
            j = i + 1
            while j < len(path_raster_imgs):
                if is_merge(path_raster_imgs[i],path_raster_imgs[j],path_color_list[i],path_color_list[j]):
                    new_shape_img,new_color,new_record = merge_obj(path_raster_imgs[i],path_raster_imgs[j],path_color_list[i],path_color_list[j],record_list[i],record_list[j])
                    path_raster_imgs[i] = new_shape_img
                    path_raster_imgs.pop(j)
                    path_color_list[i] = new_color
                    path_color_list.pop(j)
                    record_list[i] = new_record
                    record_list.pop(j)
                    merged = True
                else:
                    j += 1
            if not merged:
                i += 1
            else:
                merged = False
        path_raster_imgs = [x for i,x in enumerate(path_raster_imgs) if len(record_list[i])>1]
        path_color_list = [x for i,x in enumerate(path_color_list) if len(record_list[i])>1]
        record_list = [x for i,x in enumerate(record_list) if len(record_list[i])>1]
        return record_list,path_raster_imgs,path_color_list
    
    struct_shapes,struct_shape_groups = shapes[:struct_path_num],shape_groups[:struct_path_num]
    visual_shapes,visual_shape_groups = shapes[struct_path_num:],shape_groups[struct_path_num:]

    black_pg = torch.tensor([0., 0., 0.], requires_grad=False, device=device)
    white_path_group = pydiffvg.ShapeGroup(
                                shape_ids=torch.LongTensor([0]),
                                fill_color=torch.FloatTensor([1,1,1,1]),
                                stroke_color=torch.FloatTensor([1,1,1,1])
                            )
    path_raster_imgs=[]
    for shape in visual_shapes:
        img = svg_to_img(img_width,img_height,[shape],[white_path_group],device)
        img = rgba_to_rgb(img,device=device,para_bg=black_pg)
        img = img[0]
        path_raster_imgs.append(img)
    path_color_list=[]
    for shape_group in visual_shape_groups:
        path_color_list.append(shape_group.fill_color)

    record_list,merge_imgs,merge_color_list = merge_objs_based_on_threshold(path_raster_imgs,path_color_list)

    flattened_record_list = [item for sublist in record_list for item in sublist]       
    visual_shapes = [x for i,x in enumerate(visual_shapes) if i not in flattened_record_list]
    visual_shape_groups = [x for i,x in enumerate(visual_shape_groups) if i not in flattened_record_list]
    is_opt_list = is_opt_list[:len(shapes)-len(flattened_record_list)]

    for i,record in enumerate(record_list):
        if len(record)>1:
            new_mask = connect_mask_interior_exterior(merge_imgs[i])
            merge_path = init_path_by_mask(new_mask)
            merge_path_group = pydiffvg.ShapeGroup(
                            shape_ids=torch.LongTensor([0]),
                            fill_color=merge_color_list[i],
                            stroke_color=torch.FloatTensor([0,0,0,1])
                        )
            
            visual_shapes.append(merge_path)
            visual_shape_groups.append(merge_path_group)
            is_opt_list.append(1)
    shapes = struct_shapes+visual_shapes
    shape_groups = struct_shape_groups+visual_shape_groups

    for index,shape_group in enumerate(shape_groups):
        shape_group.shape_ids=torch.LongTensor([index])   

    return shapes,shape_groups,pseudo_struct_masks,is_opt_list,struct_path_num

def find_closest_pair(contour1,contour2):
        closest_pair = (None, None)
        min_distance = float('inf')
        for outer_point in contour1:
            for inner_point in contour2:
                dist = np.linalg.norm(outer_point[0] - inner_point[0])  # 计算距离
                if dist < min_distance:
                    min_distance = dist
                    closest_pair = (tuple(outer_point[0]), tuple(inner_point[0]))
        return closest_pair

def connect_mask_interior_exterior(mask: Union[np.ndarray,torch.Tensor]):
    if isinstance(mask,torch.Tensor):
        mask = (mask).detach().cpu().numpy()
        mask = (mask*255).astype(np.uint8)
    mask = np.where(mask > 1, 255, 0).astype(np.uint8)
    # contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    contour_areas = [cv2.contourArea(contour) for contour in contours]
    sorted_contours = sorted(zip(contour_areas, contours), key=lambda x: x[0], reverse=True)
    if len(contours)>1:
        for contou in sorted_contours[1:]:
            closest_pair=find_closest_pair(sorted_contours[0][1],contou[1])  
            cv2.line(mask, closest_pair[0], closest_pair[1], (0), 3)  # 连接线 
    return mask

def remove_lowquality_paths(shapes, shape_groups,device,
                img_width: int, 
                img_height: int,
                visual_difference_threshold: float = 8.0,
                struct_path_num: int = 0,
                saliency_map: np.ndarray = None,
                saliency_protection: float = 0.8,
                ):
    img = svg_to_img(img_width,img_height,shapes,shape_groups,device)
    img = rgba_to_rgb(img,device)
    sal_tensor = None
    if saliency_map is not None:
        sal_arr = saliency_map.astype(np.float32)
        if sal_arr.max() > 1.0:
            sal_arr = sal_arr / 255.0
        sal_arr = np.clip(sal_arr, 0.0, 1.0)
        sal_tensor = torch.from_numpy(sal_arr).to(device=device, dtype=img.dtype)

    remove_index_list = []
    start_idx = max(0, int(struct_path_num))
    for i in range(start_idx, len(shapes)):
        shapes_copy=[x for j,x in enumerate(shapes) if j != i]
        shape_groups_copy=[x for j,x in enumerate(shape_groups) if j != i]
        for j in range(len(shape_groups_copy)):
            shape_groups_copy[j].shape_ids=torch.tensor([j])
        img_j = svg_to_img(img_width,img_height,shapes_copy,shape_groups_copy,device)
        img_j = rgba_to_rgb(img_j,device)
        diff_map = torch.abs(img_j - img).sum(dim=0)
        pixel_difference = diff_map.sum().item()
        eff_threshold = visual_difference_threshold
        if sal_tensor is not None and pixel_difference > 1e-8:
            shape_sal = (diff_map * sal_tensor).sum().item() / pixel_difference
            eff_threshold = visual_difference_threshold * (1.0 - saliency_protection * shape_sal)
        if pixel_difference <= eff_threshold:
            remove_index_list.append(i)

    shapes = [x for i,x in enumerate(shapes) if i not in remove_index_list]
    shape_groups = [x for i,x in enumerate(shape_groups) if i not in remove_index_list]
    for i in range(len(shape_groups)):
        shape_groups[i].shape_ids=torch.tensor([i])
    return shapes,shape_groups


def _get_path_orientation(points: torch.Tensor) -> float:
    """Return +1.0 or -1.0 for the closed cubic Bezier path's winding, or 0.0 if degenerate."""
    num_segs = points.shape[0] // 3
    if num_segs < 3:
        return 0.0
    t_vals = torch.tensor([0.0, 0.25, 0.5, 0.75], device=points.device, dtype=points.dtype)
    sampled = []
    for k in range(num_segs):
        p0 = points[3 * k]
        c1 = points[3 * k + 1]
        c2 = points[3 * k + 2]
        p1 = points[(3 * ((k + 1) % num_segs))]
        for t in t_vals:
            omt = 1.0 - t
            pt = (omt ** 3) * p0 + 3.0 * (omt ** 2) * t * c1 + 3.0 * omt * (t ** 2) * c2 + (t ** 3) * p1
            sampled.append(pt)
    poly = torch.stack(sampled, dim=0)
    poly_next = torch.roll(poly, shifts=-1, dims=0)
    signed_area = 0.5 * torch.sum(poly[:, 0] * poly_next[:, 1] - poly_next[:, 0] * poly[:, 1]).item()
    if abs(signed_area) < 1e-6:
        return 0.0
    return 1.0 if signed_area > 0 else -1.0


def _find_concave_vertices(points: torch.Tensor, orient: float, eps: float = 1e-3) -> List[int]:
    """Return indices of anchor vertices that form a concave angle based on anchor chords."""
    num_segs = points.shape[0] // 3
    concave = []
    for k in range(num_segs):
        prev_k = (k - 1) % num_segs
        next_k = (k + 1) % num_segs
        pk = points[3 * k]
        v_in = pk - points[3 * prev_k]
        v_out = points[3 * next_k] - pk
        n_in = torch.norm(v_in).item()
        n_out = torch.norm(v_out).item()
        if n_in < 1e-6 or n_out < 1e-6:
            continue
        v_in = v_in / n_in
        v_out = v_out / n_out
        cross_val = orient * (v_in[0] * v_out[1] - v_in[1] * v_out[0]).item()
        if cross_val < -eps:
            concave.append(k)
    return concave


def _is_segment_straight(
    p0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    p1: torch.Tensor,
    flat_tol: float = 0.5,
) -> bool:
    """Return True if both control points lie within flat_tol of the chord p0 -> p1."""
    chord = p1 - p0
    chord_len = torch.norm(chord).item()
    if chord_len < 1e-4:
        return True
    chord_unit = chord / chord_len
    d1 = abs((c1[0] - p0[0]) * chord_unit[1] - (c1[1] - p0[1]) * chord_unit[0]).item()
    d2 = abs((c2[0] - p0[0]) * chord_unit[1] - (c2[1] - p0[1]) * chord_unit[0]).item()
    return max(d1, d2) < flat_tol


def _find_concave_segments(points: torch.Tensor, orient: float, flat_tol: float = 0.5, curv_eps: float = 1e-2) -> List[int]:
    """Return indices of cubic Bezier segments that bend inward (concave)."""
    num_segs = points.shape[0] // 3
    concave = []
    t_vals = [0.2, 0.4, 0.6, 0.8]
    for k in range(num_segs):
        p0 = points[3 * k]
        c1 = points[3 * k + 1]
        c2 = points[3 * k + 2]
        p1 = points[3 * ((k + 1) % num_segs)]
        if _is_segment_straight(p0, c1, c2, p1, flat_tol):
            continue
        min_curv = float("inf")
        for t in t_vals:
            omt = 1.0 - t
            dp = 3.0 * (omt ** 2) * (c1 - p0) + 6.0 * omt * t * (c2 - c1) + 3.0 * (t ** 2) * (p1 - c2)
            ddp = 6.0 * omt * (c2 - 2.0 * c1 + p0) + 6.0 * t * (p1 - 2.0 * c2 + c1)
            curv_num = orient * (dp[0] * ddp[1] - dp[1] * ddp[0]).item()
            if curv_num < min_curv:
                min_curv = curv_num
        if min_curv < -curv_eps:
            concave.append(k)
    return concave


def _remove_vertex_harmonic(
    path: pydiffvg.Path, k: int, flat_tol: float = 0.5, harmonic: bool = True
) -> pydiffvg.Path:
    """Remove anchor vertex k and bridge P_{k-1} -> P_{k+1} with harmonic or straight-chord Bezier handles."""
    pts = path.points.detach().clone()
    num_segs = pts.shape[0] // 3
    prev_k = (k - 1) % num_segs
    next_k = (k + 1) % num_segs
    prev2_k = (k - 2) % num_segs
    next2_k = (k + 2) % num_segs

    p_prev = pts[3 * prev_k]
    p_next = pts[3 * next_k]
    chord = p_next - p_prev
    chord_len = torch.norm(chord).item()

    c2_other = pts[3 * prev2_k + 2]
    prev_seg_curved = harmonic and not _is_segment_straight(
        pts[3 * prev2_k], pts[3 * prev2_k + 1], c2_other, p_prev, flat_tol
    )
    u = p_prev - c2_other
    u_len = torch.norm(u).item()
    if prev_seg_curved and u_len > 1e-4 and chord_len > 1e-4:
        c1_new = p_prev + (u / u_len) * min(u_len, chord_len / 3.0)
    else:
        c1_new = p_prev + chord / 3.0

    c1_other = pts[3 * next_k + 1]
    next_seg_curved = harmonic and not _is_segment_straight(
        p_next, c1_other, pts[3 * next_k + 2], pts[3 * next2_k], flat_tol
    )
    v = p_next - c1_other
    v_len = torch.norm(v).item()
    if next_seg_curved and v_len > 1e-4 and chord_len > 1e-4:
        c2_new = p_next + (v / v_len) * min(v_len, chord_len / 3.0)
    else:
        c2_new = p_next - chord / 3.0

    pts[3 * prev_k + 1] = c1_new
    pts[3 * k + 2] = c2_new

    drop_indices = {3 * prev_k + 2, 3 * k, 3 * k + 1}
    keep_mask = [idx for idx in range(pts.shape[0]) if idx not in drop_indices]
    new_pts = pts[keep_mask]
    if k == 0:
        new_pts = torch.roll(new_pts, shifts=-1, dims=0)

    new_num_ctrl = torch.full((num_segs - 1,), 2, dtype=path.num_control_points.dtype, device=path.num_control_points.device)
    return pydiffvg.Path(
        num_control_points=new_num_ctrl,
        points=new_pts,
        stroke_width=path.stroke_width.detach().clone(),
        is_closed=path.is_closed,
    )


def _straighten_segment(path: pydiffvg.Path, k: int) -> pydiffvg.Path:
    """Straighten cubic Bezier segment k into a line between its endpoints."""
    pts = path.points.detach().clone()
    num_segs = pts.shape[0] // 3
    p0 = pts[3 * k]
    p1 = pts[3 * ((k + 1) % num_segs)]
    pts[3 * k + 1] = p0 + (p1 - p0) / 3.0
    pts[3 * k + 2] = p0 + 2.0 * (p1 - p0) / 3.0
    return pydiffvg.Path(
        num_control_points=path.num_control_points.detach().clone(),
        points=pts,
        stroke_width=path.stroke_width.detach().clone(),
        is_closed=path.is_closed,
    )


def _render_alpha_mask(width: int, height: int, shapes_subset: list, device) -> torch.Tensor:
    """Render a subset of shapes into a boolean coverage mask (H, W)."""
    if len(shapes_subset) == 0:
        return torch.zeros((height, width), dtype=torch.bool, device=device)
    white_groups = [
        pydiffvg.ShapeGroup(
            shape_ids=torch.LongTensor([idx]),
            fill_color=torch.FloatTensor([1.0, 1.0, 1.0, 1.0]),
            stroke_color=torch.FloatTensor([0.0, 0.0, 0.0, 0.0]),
        )
        for idx in range(len(shapes_subset))
    ]
    rendered = svg_to_img(width, height, shapes_subset, white_groups, device)
    return rendered[:, :, 3] > 0.5


def _reverse_cubic_path_points(points: torch.Tensor) -> torch.Tensor:
    """Reverse the winding direction of a closed cubic Bezier path's points tensor (3*N, 2)."""
    num_segs = points.shape[0] // 3
    rev_pts = torch.empty_like(points)
    for m in range(num_segs):
        k = (num_segs - 1 - m) % num_segs
        next_k = (k + 1) % num_segs
        rev_pts[3 * m] = points[3 * next_k]
        rev_pts[3 * m + 1] = points[3 * k + 2]
        rev_pts[3 * m + 2] = points[3 * k + 1]
    return rev_pts


def _sample_bezier_points(points: torch.Tensor) -> np.ndarray:
    """Sample 4 points per cubic Bezier segment for fast spatial distance checks."""
    pts_np = points.detach().cpu().numpy()
    num_segs = pts_np.shape[0] // 3
    if num_segs == 0:
        return np.zeros((0, 2), dtype=np.float32)
    t_vals = (0.0, 0.25, 0.5, 0.75)
    sampled = []
    for k in range(num_segs):
        p0 = pts_np[3 * k]
        c1 = pts_np[3 * k + 1]
        c2 = pts_np[3 * k + 2]
        p1 = pts_np[3 * ((k + 1) % num_segs)]
        for t in t_vals:
            omt = 1.0 - t
            sampled.append((omt ** 3) * p0 + 3.0 * (omt ** 2) * t * c1 + 3.0 * omt * (t ** 2) * c2 + (t ** 3) * p1)
    return np.asarray(sampled, dtype=np.float32)


def _convex_hull_indices(pts: np.ndarray, orient: float) -> List[int]:
    """Return indices of 2D convex hull vertices ordered in the given winding orientation (+1 or -1)."""
    n = len(pts)
    if n <= 2:
        return list(range(n))
    order = np.lexsort((pts[:, 1], pts[:, 0]))

    def _cross(o_idx: int, a_idx: int, b_idx: int) -> float:
        return float(
            (pts[a_idx, 0] - pts[o_idx, 0]) * (pts[b_idx, 1] - pts[o_idx, 1])
            - (pts[a_idx, 1] - pts[o_idx, 1]) * (pts[b_idx, 0] - pts[o_idx, 0])
        )

    lower = []
    for idx in order:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], int(idx)) <= 1e-5:
            lower.pop()
        lower.append(int(idx))

    upper = []
    for idx in reversed(order):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], int(idx)) <= 1e-5:
            upper.pop()
        upper.append(int(idx))

    hull = lower[:-1] + upper[:-1]
    if orient < 0:
        hull.reverse()
    return hull


def _extract_cyclic_hull_runs(hull_tags: list) -> list:
    """Group cyclic [(shape_id, anchor_idx), ...] into maximal contiguous runs [(shape_id, start_idx, end_idx), ...]."""
    if not hull_tags:
        return []
    m = len(hull_tags)
    first_diff = 0
    for k in range(m):
        if hull_tags[k][0] != hull_tags[(k - 1) % m][0]:
            first_diff = k
            break
    rot = hull_tags[first_diff:] + hull_tags[:first_diff]
    runs = []
    curr_s, start_idx = rot[0]
    end_idx = start_idx
    for s, idx in rot[1:]:
        if s == curr_s:
            end_idx = idx
        else:
            runs.append((curr_s, start_idx, end_idx))
            curr_s = s
            start_idx = idx
            end_idx = idx
    runs.append((curr_s, start_idx, end_idx))
    return runs


def _build_spliced_bezier_path_from_runs(
    pts1: torch.Tensor,
    pts2: torch.Tensor,
    runs: list,
    stroke_width: torch.Tensor,
    is_closed: bool,
) -> pydiffvg.Path:
    """
    Splice two closed cubic Bezier paths along cyclic hull runs [(shape_id, start_idx, end_idx), ...],
    keeping each shape's original Bezier segments within each run and bridging transitions with straight chords.
    """
    n1 = pts1.shape[0] // 3
    n2 = pts2.shape[0] // 3
    seg_triples = []
    num_runs = len(runs)

    for r_idx in range(num_runs):
        s_id, start_idx, end_idx = runs[r_idx]
        next_s_id, next_start_idx, _ = runs[(r_idx + 1) % num_runs]

        curr_pts = pts1 if s_id == 1 else pts2
        curr_n = n1 if s_id == 1 else n2
        next_pts = pts1 if next_s_id == 1 else pts2
        next_n = n1 if next_s_id == 1 else n2

        u = start_idx % curr_n
        steps = (end_idx - start_idx) % curr_n
        for _ in range(steps):
            seg_triples.append(curr_pts[3 * u : 3 * u + 3])
            u = (u + 1) % curr_n

        p_start = curr_pts[3 * (end_idx % curr_n)]
        p_end = next_pts[3 * (next_start_idx % next_n)]
        chord = p_end - p_start
        if torch.norm(chord).item() > 1e-4:
            bridge = torch.stack([p_start, p_start + chord / 3.0, p_start + 2.0 * chord / 3.0], dim=0)
            seg_triples.append(bridge)

    if len(seg_triples) < 3:
        return None

    new_pts = torch.cat(seg_triples, dim=0)
    num_new_segs = new_pts.shape[0] // 3
    new_num_ctrl = torch.full((num_new_segs,), 2, dtype=torch.long, device=pts1.device)
    return pydiffvg.Path(
        num_control_points=new_num_ctrl,
        points=new_pts,
        stroke_width=stroke_width.detach().clone(),
        is_closed=is_closed,
    )


def _generate_convex_bridge_candidates(path1: pydiffvg.Path, path2: pydiffvg.Path) -> List[pydiffvg.Path]:
    """
    Generate simple merged Bezier path candidates connecting path1 and path2 via their
    outer convex-hull common tangents while preserving existing outer Bezier curves.
    """
    pts1 = path1.points.detach().clone()
    pts2 = path2.points.detach().clone()
    n1 = pts1.shape[0] // 3
    n2 = pts2.shape[0] // 3
    if n1 < 3 or n2 < 3:
        return []

    orient1 = _get_path_orientation(pts1)
    orient2 = _get_path_orientation(pts2)
    if orient1 == 0.0 or orient2 == 0.0:
        return []
    if orient1 * orient2 < 0:
        pts2 = _reverse_cubic_path_points(pts2)

    anchors1 = pts1[0::3].cpu().numpy()
    anchors2 = pts2[0::3].cpu().numpy()

    dists = cdist(anchors1, anchors2)
    u_star, v_star = np.unravel_index(int(np.argmin(dists)), dists.shape)
    u_star, v_star = int(u_star), int(v_star)

    candidates = []
    seen_runs = set()

    window_configs = [
        (max(1, n1 // 4), max(1, n2 // 4)),
        (max(1, n1 // 3), max(1, n2 // 3)),
        (n1, n2),  # global hull
    ]

    for h1, h2 in window_configs:
        if h1 >= n1:
            idx1 = list(range(n1))
        else:
            idx1 = [(u_star + d) % n1 for d in range(-h1, h1 + 1)]
        if h2 >= n2:
            idx2 = list(range(n2))
        else:
            idx2 = [(v_star + d) % n2 for d in range(-h2, h2 + 1)]

        sub_pts = np.vstack([anchors1[idx1], anchors2[idx2]])
        hull = _convex_hull_indices(sub_pts, orient1)
        len1 = len(idx1)
        hull_tags = [(1, idx1[h]) if h < len1 else (2, idx2[h - len1]) for h in hull]
        runs = _extract_cyclic_hull_runs(hull_tags)

        if len(runs) == 1:
            if h1 >= n1 and h2 >= n2:
                candidates.append(path1 if runs[0][0] == 1 else path2)
            continue

        # For local windows only use clean 2-run bridges; for global hull allow multi-run envelope too
        if len(runs) == 2 or (h1 >= n1 and h2 >= n2 and len(runs) <= 6):
            runs_key = tuple(runs)
            if runs_key not in seen_runs:
                seen_runs.add(runs_key)
                cand = _build_spliced_bezier_path_from_runs(
                    pts1, pts2, runs, path1.stroke_width, path1.is_closed
                )
                if cand is not None and (cand.points.shape[0] // 3) >= 3:
                    candidates.append(cand)

    return candidates


def _points_in_poly(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check for pts (M, 2) against closed polygon poly (P, 2)."""
    if len(pts) == 0 or len(poly) < 3:
        return np.zeros((len(pts),), dtype=bool)
    x = pts[:, 0:1]
    y = pts[:, 1:2]
    x0 = poly[:, 0]
    y0 = poly[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)
    cond = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0)
    return (np.sum(cond, axis=1) % 2) == 1


def _split_cubic(p0: np.ndarray, c1: np.ndarray, c2: np.ndarray, p1: np.ndarray, t: float):
    """Split a cubic Bezier segment at parameter t in (0, 1) using exact De Casteljau subdivision."""
    u = 1.0 - t
    q0 = p0
    q1 = u * p0 + t * c1
    m = u * c1 + t * c2
    r2 = u * c2 + t * p1
    q2 = u * q1 + t * m
    r1 = u * m + t * r2
    q3 = u * q2 + t * r1
    return (q0, q1, q2, q3), (q3, r1, r2, p1)


def _split_cubic_multi(p0: np.ndarray, c1: np.ndarray, c2: np.ndarray, p1: np.ndarray, t_list: list) -> list:
    """Split a cubic Bezier segment at a sorted list of parameters in (0, 1)."""
    segs = []
    curr = (p0, c1, c2, p1)
    prev_t = 0.0
    for t in sorted(t_list):
        if t <= prev_t + 1e-3 or t >= 1.0 - 1e-3:
            continue
        local_t = (t - prev_t) / (1.0 - prev_t)
        left, curr = _split_cubic(*curr, local_t)
        segs.append(left)
        prev_t = t
    segs.append(curr)
    return segs


def _subdivide_path_at_poly_boundary(
    pts_np: np.ndarray,
    other_poly: np.ndarray,
    want_inside: bool,
    samples_per_seg: int = 20,
) -> list:
    """
    Subdivide each cubic Bezier segment of pts_np at crossings with other_poly and label each
    sub-segment by whether its midpoint matches want_inside.
    """
    n_seg = len(pts_np) // 3
    t_grid = np.linspace(0.0, 1.0, samples_per_seg + 1, dtype=np.float32)
    u_grid = 1.0 - t_grid
    sub_segs = []

    for s in range(n_seg):
        p0 = pts_np[3 * s]
        c1 = pts_np[3 * s + 1]
        c2 = pts_np[3 * s + 2]
        p1 = pts_np[(3 * s + 3) % len(pts_np)]
        eval_pts = (
            (u_grid[:, None] ** 3) * p0
            + 3.0 * (u_grid[:, None] ** 2) * t_grid[:, None] * c1
            + 3.0 * u_grid[:, None] * (t_grid[:, None] ** 2) * c2
            + (t_grid[:, None] ** 3) * p1
        )
        inside = _points_in_poly(eval_pts, other_poly)
        crossings = []
        for idx in range(samples_per_seg):
            if inside[idx] != inside[idx + 1]:
                ta, tb = float(t_grid[idx]), float(t_grid[idx + 1])
                ina = inside[idx]
                for _ in range(5):
                    tm = 0.5 * (ta + tb)
                    um = 1.0 - tm
                    pm = (um ** 3) * p0 + 3.0 * (um ** 2) * tm * c1 + 3.0 * um * (tm ** 2) * c2 + (tm ** 3) * p1
                    inm = bool(_points_in_poly(pm[None, :], other_poly)[0])
                    if inm == ina:
                        ta = tm
                    else:
                        tb = tm
                crossings.append(0.5 * (ta + tb))

        pieces = _split_cubic_multi(p0, c1, c2, p1, crossings)
        for qp0, qc1, qc2, qp1 in pieces:
            mid = 0.125 * qp0 + 0.375 * qc1 + 0.375 * qc2 + 0.125 * qp1
            mid_in = bool(_points_in_poly(mid[None, :], other_poly)[0])
            sub_segs.append((qp0, qc1, qc2, qp1, mid_in == want_inside))

    return sub_segs


def _extract_kept_chains(sub_segs: list):
    """Group contiguous kept cubic Bezier sub-segments into maximal cyclic chains."""
    if not sub_segs:
        return [], False
    kept_flags = [s[4] for s in sub_segs]
    if all(kept_flags):
        return [[s[:4] for s in sub_segs]], True
    if not any(kept_flags):
        return [], False
    first_false = kept_flags.index(False)
    rot = sub_segs[first_false:] + sub_segs[:first_false]
    chains = []
    curr = []
    for seg in rot:
        if seg[4]:
            curr.append(seg[:4])
        else:
            if curr:
                chains.append(curr)
                curr = []
    if curr:
        chains.append(curr)
    return chains, False


def _chains_to_bezier_path(
    chain_list: list,
    device,
    dtype,
    stroke_width: torch.Tensor,
    is_closed: bool,
) -> pydiffvg.Path:
    """Convert a cyclic sequence of cubic Bezier segment chains into a closed pydiffvg.Path."""
    triples = []
    m = len(chain_list)
    for idx, ch in enumerate(chain_list):
        for p0, c1, c2, _ in ch:
            triples.extend([p0, c1, c2])
        p_end = ch[-1][3]
        next_start = chain_list[(idx + 1) % m][0][0]
        chord = next_start - p_end
        if float(np.linalg.norm(chord)) > 0.5:
            triples.extend([p_end, p_end + chord / 3.0, p_end + 2.0 * chord / 3.0])

    num_segs = len(triples) // 3
    if num_segs < 3:
        return None
    pts_t = torch.tensor(np.asarray(triples, dtype=np.float32), dtype=dtype, device=device)
    num_ctrl = torch.full((num_segs,), 2, dtype=torch.long, device=device)
    return pydiffvg.Path(
        num_control_points=num_ctrl,
        points=pts_t,
        stroke_width=stroke_width.detach().clone(),
        is_closed=is_closed,
    )


def _cutout_bezier_shape(path_k: pydiffvg.Path, path_j: pydiffvg.Path) -> List[pydiffvg.Path]:
    """
    Cut path_j out of path_k (path_k \\ path_j) in cubic Bezier form.
    Returns 0 paths (if path_k is completely covered by path_j), 1 path (single cutout or untouched),
    or 2+ paths (if cutting path_j out splits path_k into multiple disconnected shapes or halves).
    """
    pts_k_t = path_k.points.detach()
    pts_j_t = path_j.points.detach()
    if (pts_k_t.shape[0] // 3) < 3 or (pts_j_t.shape[0] // 3) < 3:
        return [path_k]

    orient_k = _get_path_orientation(pts_k_t)
    orient_j = _get_path_orientation(pts_j_t)
    if orient_k == 0.0 or orient_j == 0.0:
        return [path_k]

    rev_j_t = _reverse_cubic_path_points(pts_j_t) if (orient_k * orient_j > 0) else pts_j_t.clone()
    pts_k = pts_k_t.cpu().numpy().astype(np.float32)
    rev_j = rev_j_t.cpu().numpy().astype(np.float32)

    poly_k = _sample_bezier_points(pts_k_t)
    poly_j = _sample_bezier_points(pts_j_t)

    sub_k = _subdivide_path_at_poly_boundary(pts_k, poly_j, want_inside=False)
    sub_j = _subdivide_path_at_poly_boundary(rev_j, poly_k, want_inside=True)
    chains_k, all_k = _extract_kept_chains(sub_k)
    chains_j, all_j = _extract_kept_chains(sub_j)

    # Case 1: path_k is completely inside path_j -> delete path_k
    if len(chains_k) == 0:
        return []

    # Case 2: No overlap at all
    if all_k and len(chains_j) == 0:
        return [path_k]

    device = pts_k_t.device
    dtype = pts_k_t.dtype

    # Case 3: path_j is strictly inside path_k (donut hole) -> split into 2 simple closed shapes around path_j
    if all_k and all_j:
        ck = chains_k[0]
        cj = chains_j[0]
        ak = np.array([s[0] for s in ck])
        aj = np.array([s[0] for s in cj])
        v1 = int(np.argmin(aj[:, 0]))
        v2 = int(np.argmax(aj[:, 0]))
        if v1 == v2:
            v2 = (v1 + max(1, len(cj) // 2)) % len(cj)

        d1 = np.linalg.norm(ak - aj[v1], axis=-1)
        left_mask = ak[:, 0] <= aj[v1, 0]
        if np.any(left_mask):
            d1 = np.where(left_mask, d1, d1 + 1e6)
        u1 = int(np.argmin(d1))

        d2 = np.linalg.norm(ak - aj[v2], axis=-1)
        right_mask = ak[:, 0] >= aj[v2, 0]
        if np.any(right_mask):
            d2 = np.where(right_mask, d2, d2 + 1e6)
        d2[u1] = 1e9
        u2 = int(np.argmin(d2))

        def _slice_cyclic(lst: list, start: int, end: int) -> list:
            res = []
            curr = start
            while curr != end:
                res.append(lst[curr])
                curr = (curr + 1) % len(lst)
            return res

        out_halves = []
        for c_pair in (
            [_slice_cyclic(ck, u1, u2), _slice_cyclic(cj, v2, v1)],
            [_slice_cyclic(ck, u2, u1), _slice_cyclic(cj, v1, v2)],
        ):
            if c_pair[0] and c_pair[1]:
                p = _chains_to_bezier_path(c_pair, device, dtype, path_k.stroke_width, path_k.is_closed)
                if p is not None:
                    out_halves.append(p)
        return out_halves if out_halves else [path_k]

    if len(chains_j) == 0:
        out_list = []
        for ck in chains_k:
            p = _chains_to_bezier_path([ck], device, dtype, path_k.stroke_width, path_k.is_closed)
            if p is not None:
                out_list.append(p)
        return out_list if out_list else [path_k]

    # Case 4: General Weiler-Atherton boundary cycle tracing (produces 1 or more closed shapes)
    used_k = [False] * len(chains_k)
    used_j = [False] * len(chains_j)
    k_starts = np.array([c[0][0] for c in chains_k])
    j_starts = np.array([c[0][0] for c in chains_j])
    result_paths = []

    for start_k in range(len(chains_k)):
        if used_k[start_k]:
            continue
        cycle = []
        curr_k = start_k
        while not used_k[curr_k]:
            used_k[curr_k] = True
            cycle.append(chains_k[curr_k])
            k_end = chains_k[curr_k][-1][3]
            avail_j = [idx for idx, u in enumerate(used_j) if not u]
            if not avail_j:
                break
            d_j = [float(np.linalg.norm(j_starts[idx] - k_end)) for idx in avail_j]
            best_j = avail_j[int(np.argmin(d_j))]
            used_j[best_j] = True
            cycle.append(chains_j[best_j])
            j_end = chains_j[best_j][-1][3]
            d_k = np.linalg.norm(k_starts - j_end, axis=-1)
            next_k = int(np.argmin(d_k))
            if next_k == start_k or used_k[next_k]:
                break
            curr_k = next_k

        p = _chains_to_bezier_path(cycle, device, dtype, path_k.stroke_width, path_k.is_closed)
        if p is not None:
            result_paths.append(p)

    return result_paths if result_paths else [path_k]


def _union_bezier_shapes(path1: pydiffvg.Path, path2: pydiffvg.Path) -> List[pydiffvg.Path]:
    """
    Compute the exact outer Bezier silhouette union (path1 U path2) of two overlapping shapes
    by subdividing both paths at their boundary crossings and splicing their exterior segments.
    """
    pts1_t = path1.points.detach()
    pts2_t = path2.points.detach()
    if (pts1_t.shape[0] // 3) < 3 or (pts2_t.shape[0] // 3) < 3:
        return []

    orient1 = _get_path_orientation(pts1_t)
    orient2 = _get_path_orientation(pts2_t)
    if orient1 == 0.0 or orient2 == 0.0:
        return []

    same_pts2_t = _reverse_cubic_path_points(pts2_t) if (orient1 * orient2 < 0) else pts2_t.clone()
    pts1 = pts1_t.cpu().numpy().astype(np.float32)
    pts2 = same_pts2_t.cpu().numpy().astype(np.float32)

    poly1 = _sample_bezier_points(pts1_t)
    poly2 = _sample_bezier_points(same_pts2_t)

    sub1 = _subdivide_path_at_poly_boundary(pts1, poly2, want_inside=False)
    sub2 = _subdivide_path_at_poly_boundary(pts2, poly1, want_inside=False)
    chains1, all1 = _extract_kept_chains(sub1)
    chains2, all2 = _extract_kept_chains(sub2)

    # If one shape is completely inside the other, the outer silhouette is just the enclosing shape
    if len(chains1) == 0:
        return [
            pydiffvg.Path(
                num_control_points=path2.num_control_points.detach().clone(),
                points=same_pts2_t,
                stroke_width=path1.stroke_width.detach().clone(),
                is_closed=path1.is_closed,
            )
        ]
    if len(chains2) == 0:
        return [path1]
    if all1 or all2:
        return []

    device = pts1_t.device
    dtype = pts1_t.dtype
    used1 = [False] * len(chains1)
    used2 = [False] * len(chains2)
    s1 = np.array([c[0][0] for c in chains1])
    s2 = np.array([c[0][0] for c in chains2])
    best_path = None
    best_area = -1.0

    for start1 in range(len(chains1)):
        if used1[start1]:
            continue
        cycle = []
        curr1 = start1
        while not used1[curr1]:
            used1[curr1] = True
            cycle.append(chains1[curr1])
            end1 = chains1[curr1][-1][3]
            avail2 = [idx for idx, u in enumerate(used2) if not u]
            if not avail2:
                break
            d2 = [float(np.linalg.norm(s2[idx] - end1)) for idx in avail2]
            best2 = avail2[int(np.argmin(d2))]
            used2[best2] = True
            cycle.append(chains2[best2])
            end2 = chains2[best2][-1][3]
            d1 = np.linalg.norm(s1 - end2, axis=-1)
            next1 = int(np.argmin(d1))
            if next1 == start1 or used1[next1]:
                break
            curr1 = next1

        cand = _chains_to_bezier_path(cycle, device, dtype, path1.stroke_width, path1.is_closed)
        if cand is not None:
            poly = _sample_bezier_points(cand.points)
            if len(poly) >= 3:
                pn = np.roll(poly, -1, axis=0)
                area = abs(0.5 * float(np.sum(poly[:, 0] * pn[:, 1] - pn[:, 0] * poly[:, 1])))
                if area > best_area:
                    best_area = area
                    best_path = cand

    return [best_path] if best_path is not None else []


def _shape_bbox_size(pts_np: np.ndarray) -> float:
    """Return the 2D bounding-box diagonal of a sampled Bezier curve."""
    if len(pts_np) == 0:
        return 0.0
    w = float(pts_np[:, 0].max() - pts_np[:, 0].min())
    h = float(pts_np[:, 1].max() - pts_np[:, 1].min())
    return float(np.hypot(w, h))


def _erode_4conn(mask_bool: torch.Tensor) -> torch.Tensor:
    """1-pixel 4-connected erosion: keep only True pixels whose up/down/left/right neighbors are also True."""
    if mask_bool.shape[0] < 3 or mask_bool.shape[1] < 3:
        return mask_bool
    eroded = torch.zeros_like(mask_bool)
    eroded[1:-1, 1:-1] = (
        mask_bool[1:-1, 1:-1]
        & mask_bool[:-2, 1:-1]
        & mask_bool[2:, 1:-1]
        & mask_bool[1:-1, :-2]
        & mask_bool[1:-1, 2:]
    )
    return eroded


def _rgb01_to_lab(rgb_01: np.ndarray) -> np.ndarray:
    """Convert sRGB array in [0, 1] (shape (..., 3)) to CIELAB (D65)."""
    arr = np.clip(np.asarray(rgb_01, dtype=np.float64), 0.0, 1.0)
    lin = np.where(arr > 0.04045, ((arr + 0.055) / 1.055) ** 2.4, arr / 12.92)
    M = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = lin @ M.T
    xyz = xyz / np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def merge_struct_shapes(
    device,
    shapes: list,
    shape_groups: list,
    target_img: np.ndarray,
    layerd_struct_masks: list = None,
    saliency_map: np.ndarray = None,
    distance_scale: float = 0.60,
    color_de_min: float = 8.0,
    color_de_max: float = 12.0,
    saliency_log_strength: float = 10.0,
    min_overlap_pct: float = 0.05,
    max_area_change_pct: float = 0.05,
    max_img_change_pct: float = 0.002,
):
    """
    Merge structural shapes anywhere in the stack that are spatially close (within distance_scale
    times the larger shape's bounding-box diagonal) or overlapping, and have perceptually similar
    colors in CIELAB space (with a saliency-modulated Delta-E threshold in [color_de_min, color_de_max]:
    stricter on salient foreground shapes, looser on low-saliency background shapes).
    All eligible pairs across the stack are sorted globally in two tiers (overlapping unions first,
    then closest bridges); after each accepted merge the scan restarts from scratch.
    """
    flat_masks = []
    flat_layer_ids = []
    if layerd_struct_masks is not None:
        for layer_idx, masks in enumerate(layerd_struct_masks):
            for mask in masks:
                flat_masks.append(mask)
                flat_layer_ids.append(layer_idx)

    has_valid_masks = (layerd_struct_masks is not None) and (len(flat_masks) == len(shapes))
    if len(shapes) <= 1:
        return shapes, shape_groups


def group_visual_shapes_by_struct(
    device,
    shapes: list,
    shape_groups: list,
    struct_path_num: int,
    img_width: int,
    img_height: int,
    min_overlap_ratio: float = 0.10,
    max_img_change_pct: float = 0.001,
    pixel_change_tol: float = 0.02,
):
    """
    Post-final phase: reorder visual refinement shapes so each one sits immediately
    above the highest (topmost) visible structural shape it meaningfully overlaps,
    gated by a lossless render-diff check so cross-boundary or edge-fixing shapes
    that would be occluded stay in a top-level overlay group.

    Returns:
        (new_shapes, new_shape_groups, groups_spec)
        where groups_spec is a list of (group_id, count_of_paths_in_group) in z-order.
    """
    n_total = len(shapes)
    n_struct = max(0, min(int(struct_path_num), n_total))
    if n_struct == 0 or n_struct >= n_total:
        groups_spec = [(f"struct_{s}", 1) for s in range(n_total)]
        return shapes, shape_groups, groups_spec

    with torch.no_grad():
        # Reference final render before any reordering
        ref_img = rgba_to_rgb(
            svg_to_img(img_width, img_height, shapes, shape_groups, device), device
        )

        # Build visible structural-ID map (H, W) in back-to-front structural z-order
        vis_struct_id = torch.full(
            (img_height, img_width), -1, dtype=torch.int32, device=device
        )
        for s in range(n_struct):
            s_mask = _render_alpha_mask(img_width, img_height, [shapes[s]], device) > 0.5
            vis_struct_id[s_mask] = s

        attached = [[] for _ in range(n_struct)]
        overlay = []

        def _build_order(cand_attached, cand_overlay, remaining_start):
            order = []
            for s in range(n_struct):
                order.append(s)
                order.extend(cand_attached[s])
            order.extend(cand_overlay)
            order.extend(range(remaining_start, n_total))
            return order

        for v_idx in range(n_struct, n_total):
            v_mask = _render_alpha_mask(img_width, img_height, [shapes[v_idx]], device) > 0.5
            v_area = int(v_mask.sum().item())
            if v_area == 0:
                overlay.append(v_idx)
                continue

            covered = vis_struct_id[v_mask]
            covered = covered[covered >= 0]
            if covered.numel() == 0:
                overlay.append(v_idx)
                continue

            uniq_ids, counts = torch.unique(covered, return_counts=True)
            ratios = counts.float() / float(v_area)
            sig_mask = ratios >= float(min_overlap_ratio)
            if torch.any(sig_mask):
                # Highest (topmost) structural shape meaningfully overlapped by this visual shape
                target_s = int(uniq_ids[sig_mask].max().item())
            else:
                # Fallback to the most-overlapped structural shape
                target_s = int(uniq_ids[torch.argmax(counts)].item())

            # Test moving v_idx just above target_s (preserving relative order among siblings)
            attached[target_s].append(v_idx)
            cand_order = _build_order(attached, overlay, v_idx + 1)
            cand_shapes = [shapes[k] for k in cand_order]
            cand_groups = [
                pydiffvg.ShapeGroup(
                    shape_ids=torch.LongTensor([new_i]),
                    fill_color=shape_groups[k].fill_color,
                    stroke_color=shape_groups[k].stroke_color,
                )
                for new_i, k in enumerate(cand_order)
            ]
            cand_img = rgba_to_rgb(
                svg_to_img(img_width, img_height, cand_shapes, cand_groups, device), device
            )
            changed_pct = (
                (torch.abs(cand_img - ref_img).mean(dim=0) > float(pixel_change_tol))
                .float()
                .mean()
                .item()
            )
            if changed_pct > float(max_img_change_pct):
                # Moving down caused visible occlusion -> keep in top-level overlay group
                attached[target_s].pop()
                overlay.append(v_idx)

    final_order = _build_order(attached, overlay, n_total)
    new_shapes = [shapes[k] for k in final_order]
    new_shape_groups = [shape_groups[k] for k in final_order]
    for new_i, sg in enumerate(new_shape_groups):
        sg.shape_ids = torch.LongTensor([new_i])

    groups_spec = [(f"struct_{s}", 1 + len(attached[s])) for s in range(n_struct)]
    if overlay:
        groups_spec.append(("overlay_details", len(overlay)))

    n_attached = sum(len(a) for a in attached)
    print(
        f"Visual shape grouping: attached {n_attached}/{n_total - n_struct} visual paths "
        f"to structural layers ({len(overlay)} kept in overlay_details)."
    )
    return new_shapes, new_shape_groups, groups_spec


def save_grouped_svg(
    filename: str,
    img_width: int,
    img_height: int,
    shapes: list,
    shape_groups: list,
    groups_spec: list,
):
    """
    Save shapes via pydiffvg.save_svg and wrap each structural layer + its attached
    visual details in its own <g id="..."> element for clean editing in Illustrator/Figma.
    """
    import re

    pydiffvg.save_svg(filename, img_width, img_height, shapes, shape_groups)
    with open(filename, "r", encoding="utf-8") as f:
        svg_txt = f.read()

    path_tags = re.findall(r"<path\b[^>]*/>", svg_txt)
    expected = sum(cnt for _, cnt in groups_spec)
    if len(path_tags) != expected:
        # Fallback: leave the valid flat SVG untouched if path count doesn't match
        return

    grouped_lines = []
    cursor = 0
    for group_id, count in groups_spec:
        grouped_lines.append(f'    <g id="{group_id}">')
        for p_tag in path_tags[cursor : cursor + count]:
            grouped_lines.append(f"      {p_tag}")
        grouped_lines.append("    </g>")
        cursor += count

    inner = "\n".join(grouped_lines)
    new_svg = re.sub(
        r"(<g>\s*)(.*?)(\s*</g>)",
        lambda m: f"{m.group(1)}{inner}\n  </g>",
        svg_txt,
        count=1,
        flags=re.DOTALL,
    )
    with open(filename, "w", encoding="utf-8") as f:
        f.write(new_svg), layerd_struct_masks

    img_height, img_width = target_img.shape[:2]
    total_pixels = float(img_height * img_width)

    # Scale Delta-E range by the image's CIELAB color spread (cautious on muted/pastel images)
    target_lab = _rgb01_to_lab(target_img.astype(np.float32) / 255.0).reshape(-1, 3)
    lab_std = float(np.linalg.norm(target_lab.std(axis=0)))
    variety_scale = float(np.clip(lab_std / 30.0, 0.5, 1.25))
    eff_de_min = color_de_min * variety_scale
    eff_de_max = color_de_max * variety_scale

    # Normalize saliency map to [0, 1] matching (img_height, img_width)
    sal_norm = None
    if saliency_map is not None:
        sal_arr = np.asarray(saliency_map, dtype=np.float32)
        if sal_arr.ndim == 3:
            sal_arr = sal_arr.mean(axis=-1)
        if sal_arr.shape[:2] != (img_height, img_width):
            sal_arr = cv2.resize(sal_arr, (img_width, img_height), interpolation=cv2.INTER_LINEAR)
        if float(sal_arr.max()) > 1.0:
            sal_arr = sal_arr / 255.0
        sal_norm = np.clip(sal_arr, 0.0, 1.0)

    with torch.no_grad():
        curr_img = rgba_to_rgb(svg_to_img(img_width, img_height, shapes, shape_groups, device), device)

        alphas = []
        areas = []
        sampled_curves = []
        shape_sizes = []
        for shape in shapes:
            alpha = _render_alpha_mask(img_width, img_height, [shape], device)
            area = max(int(torch.sum(alpha).item()), 1)
            sc = _sample_bezier_points(shape.points)
            alphas.append(alpha)
            areas.append(area)
            sampled_curves.append(sc)
            shape_sizes.append(_shape_bbox_size(sc))

        # Globally collect all eligible pairs (i, j) across shapes 0..N-1 in two priority tiers:
        #   tier 0 (union): overlap_ratio >= min_overlap_pct, sorted by highest overlap first
        #   tier 1 (bridge): disjoint / barely touching within max_dist, sorted by closest first
        # Accept the first valid merge and restart from scratch until a full pass accepts nothing.
        while True:
            colors_np = [
                np.clip(sg.fill_color[:3].detach().cpu().numpy(), 0.0, 1.0).astype(np.float32)
                for sg in shape_groups
            ]
            colors_lab = _rgb01_to_lab(np.stack(colors_np, axis=0))
            if sal_norm is not None:
                log_denom = float(np.log(1.0 + saliency_log_strength)) if saliency_log_strength > 0 else 1.0
                shape_sals = []
                for a in alphas:
                    a_np = a.detach().cpu().numpy()
                    raw_sal = float(sal_norm[a_np].mean()) if np.any(a_np) else 0.0
                    if saliency_log_strength > 0:
                        log_sal = float(np.log(1.0 + saliency_log_strength * raw_sal) / log_denom)
                    else:
                        log_sal = raw_sal
                    shape_sals.append(log_sal)
            else:
                shape_sals = [0.5] * len(shapes)

            cand_pairs = []
            for i_idx in range(len(shapes)):
                pts_i = sampled_curves[i_idx]
                if len(pts_i) == 0:
                    continue
                lab_i = colors_lab[i_idx]
                sal_i = shape_sals[i_idx]
                for j_idx in range(i_idx + 1, len(shapes)):
                    pair_sal = max(sal_i, shape_sals[j_idx])
                    max_de = eff_de_max - pair_sal * (eff_de_max - eff_de_min)
                    if float(np.linalg.norm(lab_i - colors_lab[j_idx])) > max_de:
                        continue
                    pts_j = sampled_curves[j_idx]
                    if len(pts_j) == 0:
                        continue
                    ov_ij = int(torch.sum(alphas[i_idx] & alphas[j_idx]).item())
                    overlap_ratio = ov_ij / float(max(min(areas[i_idx], areas[j_idx]), 1))
                    if overlap_ratio >= min_overlap_pct:
                        cand_pairs.append((0, -overlap_ratio, i_idx, j_idx))
                    else:
                        min_dist = 0.0 if ov_ij > 0 else float(np.min(cdist(pts_i, pts_j)))
                        max_dist = distance_scale * max(shape_sizes[i_idx], shape_sizes[j_idx])
                        if min_dist <= max_dist:
                            cand_pairs.append((1, min_dist, i_idx, j_idx))

            cand_pairs.sort()
            merged_any = False

            for tier, _, i, j in cand_pairs:
                c_i = colors_np[i]
                c_j = colors_np[j]

                # 3. Tier 0 (>= min_overlap_pct): exact outer silhouette union;
                #    Tier 1 (disjoint / barely touching): convex-hull tangent bridge
                if tier == 0:
                    candidates = _union_bezier_shapes(shapes[i], shapes[j])
                else:
                    candidates = _generate_convex_bridge_candidates(shapes[i], shapes[j])
                if not candidates:
                    continue

                # Visible area of shapes i and j before merging
                upper_j = torch.zeros((img_height, img_width), dtype=torch.bool, device=device)
                for k in range(j + 1, len(shapes)):
                    upper_j = upper_j | alphas[k]
                upper_i = upper_j | alphas[j]
                for k in range(i + 1, j):
                    upper_i = upper_i | alphas[k]
                vis_i = alphas[i] & (~upper_i)
                vis_j = alphas[j] & (~upper_j)
                vis_i_area = int(torch.sum(vis_i).item())
                vis_j_area = int(torch.sum(vis_j).item())
                if (vis_i_area + vis_j_area) <= 0:
                    continue
                min_vis_area = min(vis_i_area, vis_j_area)
                ref_vis_area = min_vis_area if min_vis_area > 0 else max(vis_i_area, vis_j_area)

                # Helper: cut out one or more shapes (i and/or j) from intermediate indices k_indices
                def _cutout_range(k_indices, cutters):
                    out_shapes, out_fills, out_strokes = [], [], []
                    out_alphas, out_areas, out_sampled, out_sizes = [], [], [], []
                    out_masks, out_lids = [], []
                    for k in k_indices:
                        active = [
                            c for c in cutters
                            if int(torch.sum(alphas[k] & c[1]).item()) > 0
                        ]
                        if not active:
                            out_shapes.append(shapes[k])
                            out_fills.append(shape_groups[k].fill_color)
                            out_strokes.append(shape_groups[k].stroke_color)
                            out_alphas.append(alphas[k])
                            out_areas.append(areas[k])
                            out_sampled.append(sampled_curves[k])
                            out_sizes.append(shape_sizes[k])
                            if has_valid_masks:
                                out_masks.append(flat_masks[k])
                                out_lids.append(flat_layer_ids[k])
                            continue
                        cut_union = active[0][1]
                        for c in active[1:]:
                            cut_union = cut_union | c[1]
                        ov_total = int(torch.sum(alphas[k] & cut_union).item())
                        if ov_total >= int(0.98 * areas[k]):
                            continue
                        pieces = [shapes[k]]
                        for c in active:
                            next_pieces = []
                            for p_sh in pieces:
                                next_pieces.extend(_cutout_bezier_shape(p_sh, c[0]))
                            pieces = next_pieces
                            if not pieces:
                                break
                        valid_rem = alphas[k] & (~cut_union)
                        for cp in pieces:
                            cp_alpha = _render_alpha_mask(img_width, img_height, [cp], device)
                            cp_area = int(torch.sum(cp_alpha).item())
                            if cp_area < 4:
                                continue
                            if int(torch.sum(cp_alpha & valid_rem).item()) < int(0.8 * cp_area):
                                continue
                            cp_sc = _sample_bezier_points(cp.points)
                            out_shapes.append(cp)
                            out_fills.append(shape_groups[k].fill_color.detach().clone())
                            out_strokes.append(shape_groups[k].stroke_color.detach().clone())
                            out_alphas.append(cp_alpha)
                            out_areas.append(cp_area)
                            out_sampled.append(cp_sc)
                            out_sizes.append(_shape_bbox_size(cp_sc))
                            if has_valid_masks:
                                cp_mask_u8 = np.where(
                                    cp_alpha.detach().cpu().numpy(), 255, 0
                                ).astype(np.uint8)
                                m_u8 = np.minimum(flat_masks[k], cp_mask_u8)
                                for c in active:
                                    m_u8 = np.minimum(m_u8, c[2])
                                out_masks.append(m_u8)
                                out_lids.append(flat_layer_ids[k])
                    return (
                        out_shapes, out_fills, out_strokes,
                        out_alphas, out_areas, out_sampled, out_sizes,
                        out_masks, out_lids,
                    )

                mask_j_inv_u8 = (
                    np.where(alphas[j].detach().cpu().numpy(), 0, 255).astype(np.uint8)
                    if has_valid_masks else None
                )
                # 4. Cut out top shape j from any intermediate shape k in (i, j) that overlaps j
                (
                    mid_shapes, mid_fills, mid_strokes,
                    mid_alphas, mid_areas, mid_sampled, mid_sizes,
                    mid_masks, mid_lids,
                ) = _cutout_range(range(i + 1, j), [(shapes[j], alphas[j], mask_j_inv_u8)])

                # Area-weighted fill color for the merged shape
                w_i, w_j = areas[i], areas[j]
                merged_rgb = (w_i * c_i + w_j * c_j) / float(w_i + w_j)
                merged_fill = torch.FloatTensor(
                    [float(merged_rgb[0]), float(merged_rgb[1]), float(merged_rgb[2]), 1.0]
                )
                own_shift = float(max(np.max(np.abs(c_i - merged_rgb)), np.max(np.abs(c_j - merged_rgb))))

                # 5. Evaluate candidates placed at the lower stack index i with cutouts applied in (i, j)
                best_cand = None
                prefix_fills = [g.fill_color for g in shape_groups[:i]]
                prefix_strokes = [g.stroke_color for g in shape_groups[:i]]
                suffix_fills = [g.fill_color for g in shape_groups[j + 1 :]]
                suffix_strokes = [g.stroke_color for g in shape_groups[j + 1 :]]

                all_fills = prefix_fills + [merged_fill] + mid_fills + suffix_fills
                all_strokes = prefix_strokes + [shape_groups[i].stroke_color] + mid_strokes + suffix_strokes

                for cand_path in candidates:
                    shapes_cand = shapes[:i] + [cand_path] + mid_shapes + shapes[j + 1 :]
                    groups_cand = [
                        pydiffvg.ShapeGroup(
                            shape_ids=torch.LongTensor([k_idx]),
                            fill_color=all_fills[k_idx],
                            stroke_color=all_strokes[k_idx],
                        )
                        for k_idx in range(len(shapes_cand))
                    ]

                    cand_img = rgba_to_rgb(
                        svg_to_img(img_width, img_height, shapes_cand, groups_cand, device), device
                    )
                    px_diff = torch.max(torch.abs(cand_img - curr_img), dim=0)[0]
                    changed_area = int(torch.sum(_erode_4conn(px_diff > (own_shift + 1e-3))).item())
                    img_change_frac = changed_area / total_pixels
                    shape_change_frac = changed_area / float(ref_vis_area)
                    if img_change_frac > max_img_change_pct:
                        continue
                    if max_area_change_pct is not None and max_area_change_pct > 0 and shape_change_frac > max_area_change_pct:
                        continue

                    if best_cand is None or shape_change_frac < best_cand[0]:
                        cand_alpha = _render_alpha_mask(img_width, img_height, [cand_path], device)
                        cand_area = max(int(torch.sum(cand_alpha).item()), 1)
                        best_cand = (
                            shape_change_frac,
                            cand_img,
                            cand_path,
                            cand_alpha,
                            cand_area,
                            shapes_cand,
                            groups_cand,
                            i,
                            mid_alphas,
                            mid_areas,
                            mid_sampled,
                            mid_sizes,
                            mid_masks,
                            mid_lids,
                        )

                # 5b. Push-down fallback for blocked bridges: if a bridge at i failed because it painted over
                #     foreground shapes sitting below i (in 1..i-1), try placing it right below the lowest
                #     blocking shape p >= 1 so the bridge is tucked behind the foreground.
                if best_cand is None and tier == 1 and i > 1:
                    mask_i_inv_u8 = (
                        np.where(alphas[i].detach().cpu().numpy(), 0, 255).astype(np.uint8)
                        if has_valid_masks else None
                    )
                    pd_cutters = [
                        (shapes[i], alphas[i], mask_i_inv_u8),
                        (shapes[j], alphas[j], mask_j_inv_u8),
                    ]
                    pd_cache = {}
                    for cand_path in candidates:
                        cand_alpha = _render_alpha_mask(img_width, img_height, [cand_path], device)
                        bridge_mask = cand_alpha & (~alphas[i]) & (~alphas[j])
                        if int(torch.sum(bridge_mask).item()) == 0:
                            continue
                        p = None
                        for k in range(1, i):
                            if int(torch.sum(alphas[k] & bridge_mask).item()) > 0:
                                p = k
                                break
                        if p is None:
                            continue
                        if p not in pd_cache:
                            pd_cache[p] = _cutout_range(range(p, i), pd_cutters)
                        (
                            pre_shapes, pre_fills, pre_strokes,
                            pre_alphas, pre_areas, pre_sampled, pre_sizes,
                            pre_masks, pre_lids,
                        ) = pd_cache[p]
                        pd_shapes = pre_shapes + mid_shapes
                        shapes_cand = shapes[:p] + [cand_path] + pd_shapes + shapes[j + 1 :]
                        # Guard: push-down cutouts must still strictly reduce shape count
                        if len(shapes_cand) >= len(shapes):
                            continue
                        pd_fills = [g.fill_color for g in shape_groups[:p]] + [merged_fill] + pre_fills + mid_fills + suffix_fills
                        pd_strokes = [g.stroke_color for g in shape_groups[:p]] + [shape_groups[i].stroke_color] + pre_strokes + mid_strokes + suffix_strokes
                        groups_cand = [
                            pydiffvg.ShapeGroup(
                                shape_ids=torch.LongTensor([k_idx]),
                                fill_color=pd_fills[k_idx],
                                stroke_color=pd_strokes[k_idx],
                            )
                            for k_idx in range(len(shapes_cand))
                        ]
                        cand_img = rgba_to_rgb(
                            svg_to_img(img_width, img_height, shapes_cand, groups_cand, device), device
                        )
                        px_diff = torch.max(torch.abs(cand_img - curr_img), dim=0)[0]
                        changed_area = int(torch.sum(_erode_4conn(px_diff > (own_shift + 1e-3))).item())
                        img_change_frac = changed_area / total_pixels
                        shape_change_frac = changed_area / float(ref_vis_area)
                        if img_change_frac > max_img_change_pct:
                            continue
                        if max_area_change_pct is not None and max_area_change_pct > 0 and shape_change_frac > max_area_change_pct:
                            continue
                        if best_cand is None or shape_change_frac < best_cand[0]:
                            cand_area = max(int(torch.sum(cand_alpha).item()), 1)
                            best_cand = (
                                shape_change_frac,
                                cand_img,
                                cand_path,
                                cand_alpha,
                                cand_area,
                                shapes_cand,
                                groups_cand,
                                p,
                                pre_alphas + mid_alphas,
                                pre_areas + mid_areas,
                                pre_sampled + mid_sampled,
                                pre_sizes + mid_sizes,
                                pre_masks + mid_masks,
                                pre_lids + mid_lids,
                            )

                if best_cand is None:
                    continue

                # Accept merge at place_idx with intermediate cutouts, remove j, and restart global scan
                (
                    _, curr_img, accepted_path, acc_alpha, acc_area, shapes, shape_groups,
                    place_idx, acc_mid_alphas, acc_mid_areas, acc_mid_sampled, acc_mid_sizes,
                    acc_mid_masks, acc_mid_lids,
                ) = best_cand
                acc_sampled = _sample_bezier_points(accepted_path.points)
                acc_size = _shape_bbox_size(acc_sampled)

                alphas = alphas[:place_idx] + [acc_alpha] + acc_mid_alphas + alphas[j + 1 :]
                areas = areas[:place_idx] + [acc_area] + acc_mid_areas + areas[j + 1 :]
                sampled_curves = sampled_curves[:place_idx] + [acc_sampled] + acc_mid_sampled + sampled_curves[j + 1 :]
                shape_sizes = shape_sizes[:place_idx] + [acc_size] + acc_mid_sizes + shape_sizes[j + 1 :]

                # Recompute merged shape's fill color as visible-area median of target_img
                # (skipping if < 5% of its area is visible to avoid 1px edge halos)
                upper_merged = torch.zeros((img_height, img_width), dtype=torch.bool, device=device)
                for k_up in range(place_idx + 1, len(alphas)):
                    upper_merged = upper_merged | alphas[k_up]
                vis_merged = acc_alpha & (~upper_merged)
                vis_merged_area = int(torch.sum(vis_merged).item())
                if acc_area > 0 and vis_merged_area > 0 and (vis_merged_area / float(acc_area)) >= 0.05:
                    vis_merged_np = vis_merged.detach().cpu().numpy()
                    med_rgb = np.median(target_img[vis_merged_np], axis=0).astype(np.float32) / 255.0
                    shape_groups[place_idx].fill_color = torch.FloatTensor(
                        [float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2]), 1.0]
                    )
                    curr_img = rgba_to_rgb(
                        svg_to_img(img_width, img_height, shapes, shape_groups, device), device
                    )

                if has_valid_masks:
                    merged_mask_u8 = np.maximum(flat_masks[i], flat_masks[j])
                    flat_masks = flat_masks[:place_idx] + [merged_mask_u8] + acc_mid_masks + flat_masks[j + 1 :]
                    flat_layer_ids = flat_layer_ids[:place_idx] + [flat_layer_ids[i]] + acc_mid_lids + flat_layer_ids[j + 1 :]

                merged_any = True
                break

            if not merged_any:
                break

    if has_valid_masks:
        new_layer_dict = {}
        for m_u8, lid in zip(flat_masks, flat_layer_ids):
            if lid not in new_layer_dict:
                new_layer_dict[lid] = []
            new_layer_dict[lid].append(m_u8)
        layerd_struct_masks = [
            new_layer_dict[k] for k in sorted(new_layer_dict.keys()) if len(new_layer_dict[k]) > 0
        ]

    return shapes, shape_groups


def group_visual_shapes_by_struct(
    device,
    shapes: list,
    shape_groups: list,
    struct_path_num: int,
    img_width: int,
    img_height: int,
    min_overlap_ratio: float = 0.10,
    max_img_change_pct: float = 0.001,
    pixel_change_tol: float = 0.02,
):
    """
    Post-final phase: reorder visual refinement shapes so each one sits immediately
    above the highest (topmost) visible structural shape it meaningfully overlaps,
    gated by a lossless render-diff check so cross-boundary or edge-fixing shapes
    that would be occluded stay in a top-level overlay group.

    Returns:
        (new_shapes, new_shape_groups, groups_spec)
        where groups_spec is a list of (group_id, count_of_paths_in_group) in z-order.
    """
    n_total = len(shapes)
    n_struct = max(0, min(int(struct_path_num), n_total))
    if n_struct == 0 or n_struct >= n_total:
        groups_spec = [(f"struct_{s}", 1) for s in range(n_total)]
        return shapes, shape_groups, groups_spec

    with torch.no_grad():
        # Reference final render before any reordering
        ref_img = rgba_to_rgb(
            svg_to_img(img_width, img_height, shapes, shape_groups, device), device
        )

        # Build visible structural-ID map (H, W) in back-to-front structural z-order
        vis_struct_id = torch.full(
            (img_height, img_width), -1, dtype=torch.int32, device=device
        )
        for s in range(n_struct):
            s_mask = _render_alpha_mask(img_width, img_height, [shapes[s]], device) > 0.5
            vis_struct_id[s_mask] = s

        attached = [[] for _ in range(n_struct)]
        overlay = []

        def _build_order(cand_attached, cand_overlay, remaining_start):
            order = []
            for s in range(n_struct):
                order.append(s)
                order.extend(cand_attached[s])
            order.extend(cand_overlay)
            order.extend(range(remaining_start, n_total))
            return order

        for v_idx in range(n_struct, n_total):
            v_mask = _render_alpha_mask(img_width, img_height, [shapes[v_idx]], device) > 0.5
            v_area = int(v_mask.sum().item())
            if v_area == 0:
                overlay.append(v_idx)
                continue

            covered = vis_struct_id[v_mask]
            covered = covered[covered >= 0]
            if covered.numel() == 0:
                overlay.append(v_idx)
                continue

            uniq_ids, counts = torch.unique(covered, return_counts=True)
            ratios = counts.float() / float(v_area)
            sig_mask = ratios >= float(min_overlap_ratio)
            if torch.any(sig_mask):
                # Highest (topmost) structural shape meaningfully overlapped by this visual shape
                target_s = int(uniq_ids[sig_mask].max().item())
            else:
                # Fallback to the most-overlapped structural shape
                target_s = int(uniq_ids[torch.argmax(counts)].item())

            # Test moving v_idx just above target_s (preserving relative order among siblings)
            attached[target_s].append(v_idx)
            cand_order = _build_order(attached, overlay, v_idx + 1)
            cand_shapes = [shapes[k] for k in cand_order]
            cand_groups = [
                pydiffvg.ShapeGroup(
                    shape_ids=torch.LongTensor([new_i]),
                    fill_color=shape_groups[k].fill_color,
                    stroke_color=shape_groups[k].stroke_color,
                )
                for new_i, k in enumerate(cand_order)
            ]
            cand_img = rgba_to_rgb(
                svg_to_img(img_width, img_height, cand_shapes, cand_groups, device), device
            )
            changed_pct = (
                (torch.abs(cand_img - ref_img).mean(dim=0) > float(pixel_change_tol))
                .float()
                .mean()
                .item()
            )
            if changed_pct > float(max_img_change_pct):
                # Moving down caused visible occlusion -> keep in top-level overlay group
                attached[target_s].pop()
                overlay.append(v_idx)

    final_order = _build_order(attached, overlay, n_total)
    new_shapes = [shapes[k] for k in final_order]
    new_shape_groups = [shape_groups[k] for k in final_order]
    for new_i, sg in enumerate(new_shape_groups):
        sg.shape_ids = torch.LongTensor([new_i])

    groups_spec = [(f"struct_{s}", 1 + len(attached[s])) for s in range(n_struct)]
    if overlay:
        groups_spec.append(("overlay_details", len(overlay)))

    n_attached = sum(len(a) for a in attached)
    print(
        f"Visual shape grouping: attached {n_attached}/{n_total - n_struct} visual paths "
        f"to structural layers ({len(overlay)} kept in overlay_details)."
    )
    return new_shapes, new_shape_groups, groups_spec


def save_grouped_svg(
    filename: str,
    img_width: int,
    img_height: int,
    shapes: list,
    shape_groups: list,
    groups_spec: list,
):
    """
    Save shapes via pydiffvg.save_svg and wrap each structural layer + its attached
    visual details in its own <g id="..."> element for clean editing in Illustrator/Figma.
    """
    import re

    pydiffvg.save_svg(filename, img_width, img_height, shapes, shape_groups)
    with open(filename, "r", encoding="utf-8") as f:
        svg_txt = f.read()

    path_tags = re.findall(r"<path\b[^>]*/>", svg_txt)
    expected = sum(cnt for _, cnt in groups_spec)
    if len(path_tags) != expected:
        # Fallback: leave the valid flat SVG untouched if path count doesn't match
        return

    grouped_lines = []
    cursor = 0
    for group_id, count in groups_spec:
        grouped_lines.append(f'    <g id="{group_id}">')
        for p_tag in path_tags[cursor : cursor + count]:
            grouped_lines.append(f"      {p_tag}")
        grouped_lines.append("    </g>")
        cursor += count

    inner = "\n".join(grouped_lines)
    new_svg = re.sub(
        r"(<g>\s*)(.*?)(\s*</g>)",
        lambda m: f"{m.group(1)}{inner}\n  </g>",
        svg_txt,
        count=1,
        flags=re.DOTALL,
    )
    with open(filename, "w", encoding="utf-8") as f:
        f.write(new_svg), layerd_struct_masks


def _polygon_to_bezier_path(poly_xy: np.ndarray, ref_path: pydiffvg.Path) -> pydiffvg.Path:
    """Convert an (M, 2) polygon into a closed cubic Bezier Path with 1/3-2/3 handles."""
    m = len(poly_xy)
    pts_list = []
    for idx in range(m):
        p0 = poly_xy[idx]
        p1 = poly_xy[(idx + 1) % m]
        pts_list.append(p0)
        pts_list.append(p0 + (p1 - p0) / 3.0)
        pts_list.append(p0 + 2.0 * (p1 - p0) / 3.0)
    new_pts = torch.tensor(np.array(pts_list), device=ref_path.points.device, dtype=ref_path.points.dtype)
    new_ctrl = torch.full((m,), 2, dtype=ref_path.num_control_points.dtype, device=ref_path.num_control_points.device)
    return pydiffvg.Path(
        num_control_points=new_ctrl,
        points=new_pts,
        stroke_width=ref_path.stroke_width.detach().clone(),
        is_closed=True,
    )


def _build_rect_candidates(mask: np.ndarray, ref_path: pydiffvg.Path) -> List[pydiffvg.Path]:
    """Build 4-vertex axis-aligned and oriented bounding-box Path candidates for mask."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return []
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    aabb = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    pts_xy = np.column_stack((xs, ys)).astype(np.float32)
    obb = cv2.boxPoints(cv2.minAreaRect(pts_xy)).astype(np.float32)
    return [_polygon_to_bezier_path(aabb, ref_path), _polygon_to_bezier_path(obb, ref_path)]


def simplify_struct_shapes(
    device,
    shapes: list,
    shape_groups: list,
    target_img: np.ndarray,
    max_changed_img_pct: float = 0.001,
    max_changed_shape_pct: float = 0.02,
    orig_loss_weight: float = 0.5,
):
    """
    Bottom-to-top pass simplifying each shape: first tries 4-vertex rectangle replacements,
    otherwise prunes Bezier vertices on the original shape. Large visual changes are allowed
    only if they improve likeness to target_img and keep damaging pixels within thresholds.
    """
    img_height, img_width = target_img.shape[:2]
    total_pixels = float(img_height * img_width)
    target_tensor = (torch.tensor(target_img, device=device, dtype=torch.float32) / 255.0).permute(2, 0, 1)

    with torch.no_grad():
        curr_img = rgba_to_rgb(svg_to_img(img_width, img_height, shapes, shape_groups, device), device)
        curr_err = torch.sum((curr_img - target_tensor) ** 2, dim=0)
        curr_sse = float(torch.sum(curr_err).item())
        alphas = [_render_alpha_mask(img_width, img_height, [s], device) for s in shapes]

        for i in tqdm(range(len(shapes)), desc="Structural simplification", unit="shape"):
            orig_alpha = alphas[i]
            orig_area = max(int(torch.sum(orig_alpha).item()), 1)
            if i + 1 < len(shapes):
                upper_alpha = torch.any(torch.stack(alphas[i + 1 :]), dim=0)
                visible_i = orig_alpha & (~upper_alpha)
            else:
                visible_i = orig_alpha
            vis_area = max(int(torch.sum(visible_i).item()), 1)

            ref_img = curr_img
            ref_err = curr_err
            ref_sse = curr_sse

            def _accept_best(candidates: List[pydiffvg.Path]) -> bool:
                nonlocal curr_img, curr_err, curr_sse
                best = None
                for cand_path in candidates:
                    shapes_cand = shapes[:i] + [cand_path] + shapes[i + 1 :]
                    cand_img = rgba_to_rgb(svg_to_img(img_width, img_height, shapes_cand, shape_groups, device), device)
                    changed_mask = torch.max(torch.abs(cand_img - ref_img), dim=0)[0] > 0.05
                    cand_err = torch.sum((cand_img - target_tensor) ** 2, dim=0)
                    cand_sse = float(torch.sum(cand_err).item())

                    damaging_pixels = int(torch.sum(changed_mask & (cand_err > (ref_err + 0.005))).item())
                    if (damaging_pixels / total_pixels) > max_changed_img_pct:
                        continue
                    if (damaging_pixels / float(vis_area)) > max_changed_shape_pct:
                        continue

                    total_changed = int(torch.sum(changed_mask).item())
                    if (total_changed / total_pixels) > max_changed_img_pct and cand_sse > ref_sse:
                        continue

                    cand_alpha = _render_alpha_mask(img_width, img_height, [cand_path], device)
                    missing_orig_frac = float(torch.sum(orig_alpha & (~cand_alpha)).item()) / float(orig_area)
                    score = cand_sse + orig_loss_weight * missing_orig_frac

                    if best is None or score < best[0]:
                        best = (score, cand_path, cand_img, cand_err, cand_sse)

                if best is None:
                    return False

                _, shapes[i], curr_img, curr_err, curr_sse = best
                return True

            # 1. Try 4-vertex rectangle replacements (full original shape first, then visible part)
            if (shapes[i].points.shape[0] // 3) > 4:
                rect_cands = _build_rect_candidates(orig_alpha.detach().cpu().numpy(), shapes[i])
                rect_cands += _build_rect_candidates(visible_i.detach().cpu().numpy(), shapes[i])
                if rect_cands and _accept_best(rect_cands):
                    continue

            # 2. Otherwise prune Bezier vertices on the original shape as much as possible
            changed = True
            while changed:
                changed = False
                num_segs = shapes[i].points.shape[0] // 3
                if num_segs <= 3:
                    break
                for k in range(num_segs):
                    cand_harmonic = _remove_vertex_harmonic(shapes[i], k, harmonic=True)
                    cand_straight = _remove_vertex_harmonic(shapes[i], k, harmonic=False)
                    candidates = (
                        [cand_harmonic]
                        if torch.allclose(cand_harmonic.points, cand_straight.points, atol=1e-4)
                        else [cand_harmonic, cand_straight]
                    )
                    if _accept_best(candidates):
                        changed = True
                        break

    return shapes, shape_groups


def group_visual_shapes_by_struct(
    device,
    shapes: list,
    shape_groups: list,
    struct_path_num: int,
    img_width: int,
    img_height: int,
    min_overlap_ratio: float = 0.10,
    max_img_change_pct: float = 0.001,
    pixel_change_tol: float = 0.02,
):
    """
    Post-final phase: reorder visual refinement shapes so each one sits immediately
    above the highest (topmost) visible structural shape it meaningfully overlaps,
    gated by a lossless render-diff check so cross-boundary or edge-fixing shapes
    that would be occluded stay in a top-level overlay group.

    Returns:
        (new_shapes, new_shape_groups, groups_spec)
        where groups_spec is a list of (group_id, count_of_paths_in_group) in z-order.
    """
    n_total = len(shapes)
    n_struct = max(0, min(int(struct_path_num), n_total))
    if n_struct == 0 or n_struct >= n_total:
        groups_spec = [(f"struct_{s}", 1) for s in range(n_total)]
        return shapes, shape_groups, groups_spec

    with torch.no_grad():
        # Reference final render before any reordering
        ref_img = rgba_to_rgb(
            svg_to_img(img_width, img_height, shapes, shape_groups, device), device
        )

        # Build visible structural-ID map (H, W) in back-to-front structural z-order
        vis_struct_id = torch.full(
            (img_height, img_width), -1, dtype=torch.int32, device=device
        )
        for s in range(n_struct):
            s_mask = _render_alpha_mask(img_width, img_height, [shapes[s]], device) > 0.5
            vis_struct_id[s_mask] = s

        attached = [[] for _ in range(n_struct)]
        overlay = []

        def _build_order(cand_attached, cand_overlay, remaining_start):
            order = []
            for s in range(n_struct):
                order.append(s)
                order.extend(cand_attached[s])
            order.extend(cand_overlay)
            order.extend(range(remaining_start, n_total))
            return order

        for v_idx in range(n_struct, n_total):
            v_mask = _render_alpha_mask(img_width, img_height, [shapes[v_idx]], device) > 0.5
            v_area = int(v_mask.sum().item())
            if v_area == 0:
                overlay.append(v_idx)
                continue

            covered = vis_struct_id[v_mask]
            covered = covered[covered >= 0]
            if covered.numel() == 0:
                overlay.append(v_idx)
                continue

            uniq_ids, counts = torch.unique(covered, return_counts=True)
            ratios = counts.float() / float(v_area)
            sig_mask = ratios >= float(min_overlap_ratio)
            if torch.any(sig_mask):
                # Highest (topmost) structural shape meaningfully overlapped by this visual shape
                target_s = int(uniq_ids[sig_mask].max().item())
            else:
                # Fallback to the most-overlapped structural shape
                target_s = int(uniq_ids[torch.argmax(counts)].item())

            # Test moving v_idx just above target_s (preserving relative order among siblings)
            attached[target_s].append(v_idx)
            cand_order = _build_order(attached, overlay, v_idx + 1)
            cand_shapes = [shapes[k] for k in cand_order]
            cand_groups = [
                pydiffvg.ShapeGroup(
                    shape_ids=torch.LongTensor([new_i]),
                    fill_color=shape_groups[k].fill_color,
                    stroke_color=shape_groups[k].stroke_color,
                )
                for new_i, k in enumerate(cand_order)
            ]
            cand_img = rgba_to_rgb(
                svg_to_img(img_width, img_height, cand_shapes, cand_groups, device), device
            )
            changed_pct = (
                (torch.abs(cand_img - ref_img).mean(dim=0) > float(pixel_change_tol))
                .float()
                .mean()
                .item()
            )
            if changed_pct > float(max_img_change_pct):
                # Moving down caused visible occlusion -> keep in top-level overlay group
                attached[target_s].pop()
                overlay.append(v_idx)

    final_order = _build_order(attached, overlay, n_total)
    new_shapes = [shapes[k] for k in final_order]
    new_shape_groups = [shape_groups[k] for k in final_order]
    for new_i, sg in enumerate(new_shape_groups):
        sg.shape_ids = torch.LongTensor([new_i])

    groups_spec = [(f"struct_{s}", 1 + len(attached[s])) for s in range(n_struct)]
    if overlay:
        groups_spec.append(("overlay_details", len(overlay)))

    n_attached = sum(len(a) for a in attached)
    print(
        f"Visual shape grouping: attached {n_attached}/{n_total - n_struct} visual paths "
        f"to structural layers ({len(overlay)} kept in overlay_details)."
    )
    return new_shapes, new_shape_groups, groups_spec


def save_grouped_svg(
    filename: str,
    img_width: int,
    img_height: int,
    shapes: list,
    shape_groups: list,
    groups_spec: list,
):
    """
    Save shapes via pydiffvg.save_svg and wrap each structural layer + its attached
    visual details in its own <g id="..."> element for clean editing in Illustrator/Figma.
    """
    import re

    pydiffvg.save_svg(filename, img_width, img_height, shapes, shape_groups)
    with open(filename, "r", encoding="utf-8") as f:
        svg_txt = f.read()

    path_tags = re.findall(r"<path\b[^>]*/>", svg_txt)
    expected = sum(cnt for _, cnt in groups_spec)
    if len(path_tags) != expected:
        # Fallback: leave the valid flat SVG untouched if path count doesn't match
        return

    grouped_lines = []
    cursor = 0
    for group_id, count in groups_spec:
        grouped_lines.append(f'    <g id="{group_id}">')
        for p_tag in path_tags[cursor : cursor + count]:
            grouped_lines.append(f"      {p_tag}")
        grouped_lines.append("    </g>")
        cursor += count

    inner = "\n".join(grouped_lines)
    new_svg = re.sub(
        r"(<g>\s*)(.*?)(\s*</g>)",
        lambda m: f"{m.group(1)}{inner}\n  </g>",
        svg_txt,
        count=1,
        flags=re.DOTALL,
    )
    with open(filename, "w", encoding="utf-8") as f:
        f.write(new_svg)


def group_visual_shapes_by_struct(
    device,
    shapes: list,
    shape_groups: list,
    struct_path_num: int,
    img_width: int,
    img_height: int,
    min_overlap_ratio: float = 0.10,
    max_img_change_pct: float = 0.001,
    pixel_change_tol: float = 0.02,
):
    """
    Post-final phase: reorder visual refinement shapes so each one sits immediately
    above the highest (topmost) visible structural shape it meaningfully overlaps,
    gated by a lossless render-diff check so cross-boundary or edge-fixing shapes
    that would be occluded stay in a top-level overlay group.

    Returns:
        (new_shapes, new_shape_groups, groups_spec)
        where groups_spec is a list of (group_id, count_of_paths_in_group) in z-order.
    """
    n_total = len(shapes)
    n_struct = max(0, min(int(struct_path_num), n_total))
    if n_struct == 0 or n_struct >= n_total:
        groups_spec = [(f"struct_{s}", 1) for s in range(n_total)]
        return shapes, shape_groups, groups_spec

    with torch.no_grad():
        # Reference final render before any reordering
        ref_img = rgba_to_rgb(
            svg_to_img(img_width, img_height, shapes, shape_groups, device), device
        )

        # Build visible structural-ID map (H, W) in back-to-front structural z-order
        vis_struct_id = torch.full(
            (img_height, img_width), -1, dtype=torch.int32, device=device
        )
        for s in range(n_struct):
            s_mask = _render_alpha_mask(img_width, img_height, [shapes[s]], device) > 0.5
            vis_struct_id[s_mask] = s

        attached = [[] for _ in range(n_struct)]
        overlay = []

        def _build_order(cand_attached, cand_overlay, remaining_start):
            order = []
            for s in range(n_struct):
                order.append(s)
                order.extend(cand_attached[s])
            order.extend(cand_overlay)
            order.extend(range(remaining_start, n_total))
            return order

        for v_idx in range(n_struct, n_total):
            v_mask = _render_alpha_mask(img_width, img_height, [shapes[v_idx]], device) > 0.5
            v_area = int(v_mask.sum().item())
            if v_area == 0:
                overlay.append(v_idx)
                continue

            covered = vis_struct_id[v_mask]
            covered = covered[covered >= 0]
            if covered.numel() == 0:
                overlay.append(v_idx)
                continue

            uniq_ids, counts = torch.unique(covered, return_counts=True)
            ratios = counts.float() / float(v_area)
            sig_mask = ratios >= float(min_overlap_ratio)
            if torch.any(sig_mask):
                # Highest (topmost) structural shape meaningfully overlapped by this visual shape
                target_s = int(uniq_ids[sig_mask].max().item())
            else:
                # Fallback to the most-overlapped structural shape
                target_s = int(uniq_ids[torch.argmax(counts)].item())

            # Test moving v_idx just above target_s (preserving relative order among siblings)
            attached[target_s].append(v_idx)
            cand_order = _build_order(attached, overlay, v_idx + 1)
            cand_shapes = [shapes[k] for k in cand_order]
            cand_groups = [
                pydiffvg.ShapeGroup(
                    shape_ids=torch.LongTensor([new_i]),
                    fill_color=shape_groups[k].fill_color,
                    stroke_color=shape_groups[k].stroke_color,
                )
                for new_i, k in enumerate(cand_order)
            ]
            cand_img = rgba_to_rgb(
                svg_to_img(img_width, img_height, cand_shapes, cand_groups, device), device
            )
            changed_pct = (
                (torch.abs(cand_img - ref_img).mean(dim=0) > float(pixel_change_tol))
                .float()
                .mean()
                .item()
            )
            if changed_pct > float(max_img_change_pct):
                # Moving down caused visible occlusion -> keep in top-level overlay group
                attached[target_s].pop()
                overlay.append(v_idx)

    final_order = _build_order(attached, overlay, n_total)
    new_shapes = [shapes[k] for k in final_order]
    new_shape_groups = [shape_groups[k] for k in final_order]
    for new_i, sg in enumerate(new_shape_groups):
        sg.shape_ids = torch.LongTensor([new_i])

    groups_spec = [(f"struct_{s}", 1 + len(attached[s])) for s in range(n_struct)]
    if overlay:
        groups_spec.append(("overlay_details", len(overlay)))

    n_attached = sum(len(a) for a in attached)
    print(
        f"Visual shape grouping: attached {n_attached}/{n_total - n_struct} visual paths "
        f"to structural layers ({len(overlay)} kept in overlay_details)."
    )
    return new_shapes, new_shape_groups, groups_spec


def save_grouped_svg(
    filename: str,
    img_width: int,
    img_height: int,
    shapes: list,
    shape_groups: list,
    groups_spec: list,
):
    """
    Save shapes via pydiffvg.save_svg and wrap each structural layer + its attached
    visual details in its own <g id="..."> element for clean editing in Illustrator/Figma.
    """
    import re

    pydiffvg.save_svg(filename, img_width, img_height, shapes, shape_groups)
    with open(filename, "r", encoding="utf-8") as f:
        svg_txt = f.read()

    path_tags = re.findall(r"<path\b[^>]*/>", svg_txt)
    expected = sum(cnt for _, cnt in groups_spec)
    if len(path_tags) != expected:
        # Fallback: leave the valid flat SVG untouched if path count doesn't match
        return

    grouped_lines = []
    cursor = 0
    for group_id, count in groups_spec:
        grouped_lines.append(f'    <g id="{group_id}">')
        for p_tag in path_tags[cursor : cursor + count]:
            grouped_lines.append(f"      {p_tag}")
        grouped_lines.append("    </g>")
        cursor += count

    inner = "\n".join(grouped_lines)
    new_svg = re.sub(
        r"(<g>\s*)(.*?)(\s*</g>)",
        lambda m: f"{m.group(1)}{inner}\n  </g>",
        svg_txt,
        count=1,
        flags=re.DOTALL,
    )
    with open(filename, "w", encoding="utf-8") as f:
        f.write(new_svg)