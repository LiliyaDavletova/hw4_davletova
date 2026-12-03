"""Reproduce HW4 stereo metrics and 32/5 depth/PLY artifacts."""
import json
from pathlib import Path

import cv2
import numpy as np

import calib3d

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT.parent / 'sample_data'
OUT = ROOT / 'out'
CONFIGS = ((16, 5), (32, 5), (48, 5), (32, 9))
rows = []
depth_rows = []
for case_index in range(1, 4):
    folder = SAMPLES / f'case{case_index}'
    left = calib3d.read_image(folder / 'left.png')
    right = calib3d.read_image(folder / 'right.png')
    with np.load(folder / 'gt.npz', allow_pickle=False) as data:
        truth, valid, K = data['disparity'], data['valid'], data['K']
        baseline, doffs = float(data['baseline_m']), float(data['doffs'])
    for disparities, block_size in CONFIGS:
        prediction = calib3d.sgbm(left, right, disparities, block_size)
        metrics = calib3d.disparity_metrics(prediction, truth, valid)
        rows.append(dict(case=f'case{case_index}', num_disparities=disparities,
                         block_size=block_size, P1=8 * 3 * block_size ** 2,
                         P2=32 * 3 * block_size ** 2, **metrics))
        if (disparities, block_size) != (32, 5):
            continue
        result_folder = OUT / f'case{case_index}'
        result_folder.mkdir(parents=True, exist_ok=True)
        depth = calib3d.stereo_depth(prediction, K[0, 0], baseline, doffs)
        gt_depth = calib3d.stereo_depth(truth, K[0, 0], baseline, doffs)
        valid_depth = valid & np.isfinite(gt_depth) & (gt_depth > 0)
        covered_depth = valid_depth & np.isfinite(depth) & (depth > 0)
        depth_error = depth[covered_depth] - gt_depth[covered_depth]
        depth_rows.append(dict(
            case=f'case{case_index}', region='all GT-valid pixels',
            gt_valid_pixels=int(valid_depth.sum()),
            depth_coverage_pct=float(100 * covered_depth.sum() / valid_depth.sum()),
            depth_rmse_m=float(np.sqrt(np.mean(depth_error ** 2))),
            depth_mae_m=float(np.mean(np.abs(depth_error))),
            gt_depth_m=float(np.median(gt_depth[valid_depth])),
            predicted_depth_m=float(np.median(depth[covered_depth]))))
        xyz = calib3d.point_cloud(depth, K)
        np.savez_compressed(result_folder / 'result.npz', disparity=prediction, depth_m=depth)
        calib3d.write_ply(result_folder / 'cloud.ply', xyz, left)
        disp_vis = np.zeros(prediction.shape, np.uint8)
        good = np.isfinite(prediction)
        if good.any():
            high = max(1.0, float(np.nanpercentile(prediction[good], 99)))
            disp_vis[good] = np.clip(prediction[good] / high * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(str(result_folder / 'disparity.png'),
                    cv2.applyColorMap(disp_vis, cv2.COLORMAP_TURBO))
        depth_vis = np.zeros(depth.shape, np.uint8)
        good = np.isfinite(depth)
        if good.any():
            low, high = np.nanpercentile(depth[good], [2, 98])
            depth_vis[good] = np.clip((depth[good] - low) / (high - low + 1e-8) * 255,
                                      0, 255).astype(np.uint8)
        cv2.imwrite(str(result_folder / 'depth.png'),
                    cv2.applyColorMap(255 - depth_vis, cv2.COLORMAP_TURBO))
        (result_folder / 'metrics.json').write_text(json.dumps(metrics, indent=2))
(OUT / 'stereo-sweep.json').write_text(json.dumps(rows, indent=2))
(OUT / 'depth-comparison.json').write_text(json.dumps(depth_rows, indent=2))
print(json.dumps(rows, indent=2))
