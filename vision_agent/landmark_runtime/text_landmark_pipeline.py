from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from vision_agent.intrinsics import normalize_camera_intrinsics


BUNDLE_ROOT = Path(__file__).resolve().parent
RUNTIME_ROOT = BUNDLE_ROOT / "runtime" / "cube_motion_experiment_128_portable"
for p in [RUNTIME_ROOT]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from . import run_correlation_landmark_experiment as base


IMAGE_SIZE = 128
NUM_FRAMES = 5
DEFAULT_CKPT = BUNDLE_ROOT / "checkpoints" / "landmark_mc2_entropy_near_160ep.pt"
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


@dataclass
class FrameRecord:
    image_name: str
    timestamp: float
    R: np.ndarray
    t: np.ndarray


def dataset_pose_convention(payload: dict) -> str:
    convention = str(payload.get("pose_convention", "c2w")).strip().lower()
    if convention not in {"c2w", "w2c"}:
        raise ValueError(f"Unsupported pose_convention in dataset: {convention}")
    return convention


def _guess_dataset_json(case_root: Path) -> Path:
    cands = sorted(case_root.glob("*.json"))
    if len(cands) == 1:
        return cands[0]
    exact = case_root / "camera_pose_dataset.json"
    if exact.exists():
        return exact
    raise FileNotFoundError(f"Could not uniquely find dataset json under {case_root}. Found: {cands}")


def _guess_frames_dir(case_root: Path) -> Path:
    exact = case_root / "frames" / "camera_pose_frames"
    if exact.exists():
        return exact
    cands = sorted(p.parent for p in case_root.glob("frames/**/frame_*.png"))
    if cands:
        uniq = []
        seen = set()
        for p in cands:
            if p not in seen:
                uniq.append(p)
                seen.add(p)
        if len(uniq) == 1:
            return uniq[0]
    raise FileNotFoundError(f"Could not find frames/camera_pose_frames under {case_root}")


def load_case(case_root: str | Path, dataset_json_path: str | Path | None = None, frames_dir_path: str | Path | None = None):
    case_root = Path(case_root).resolve()
    dataset_json_path = Path(dataset_json_path) if dataset_json_path else _guess_dataset_json(case_root)
    frames_dir_path = Path(frames_dir_path) if frames_dir_path else _guess_frames_dir(case_root)
    obj = json.loads(Path(dataset_json_path).read_text())
    intr = normalize_camera_intrinsics(obj["camera_intrinsics"])
    frames = [
        FrameRecord(
            image_name=f["image"],
            timestamp=float(f["timestamp"]),
            R=np.asarray(f["R"], dtype=np.float32),
            t=np.asarray(f["t"], dtype=np.float32),
        )
        for f in obj["frames"]
    ]
    return intr, frames, Path(dataset_json_path), Path(frames_dir_path)


def undistort_and_resize(image_bgr: np.ndarray, intr: dict) -> tuple[np.ndarray, np.ndarray]:
    h, w = image_bgr.shape[:2]
    K = np.array(
        [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    dist = np.array(intr["distortion"], dtype=np.float32)
    und = cv2.undistort(image_bgr, K, dist)
    resized = cv2.resize(und, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    sx = IMAGE_SIZE / float(w)
    sy = IMAGE_SIZE / float(h)
    K_resized = np.array(
        [[intr["fx"] * sx, 0.0, intr["cx"] * sx], [0.0, intr["fy"] * sy, intr["cy"] * sy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb, K_resized


def feature_to_image_coords(coords_feat: torch.Tensor) -> torch.Tensor:
    return coords_feat * base.FEATURE_STRIDE + 1.0


def image_to_feature_coords(coords_img: torch.Tensor) -> torch.Tensor:
    return (coords_img - 1.0) / base.FEATURE_STRIDE


def image_points_in_bounds(points_img: np.ndarray) -> np.ndarray:
    if len(points_img) == 0:
        return np.zeros((0,), dtype=bool)
    return (
        (points_img[:, 0] >= 0.0)
        & (points_img[:, 0] <= IMAGE_SIZE - 1)
        & (points_img[:, 1] >= 0.0)
        & (points_img[:, 1] <= IMAGE_SIZE - 1)
    )


def load_landmark_model(ckpt_path: str | Path = DEFAULT_CKPT, device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu"):
    device = torch.device(device)
    payload = torch.load(str(ckpt_path), map_location="cpu")
    model = base.CorrelationTripletModel(
        "corr_single",
        channels=payload["config"].get("channels", 16),
        encoder_variant=payload["config"].get("encoder_variant", "single"),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload, device


def projection_matrix_from_pose(K: np.ndarray, R_wc: np.ndarray, t_wc: np.ndarray) -> np.ndarray:
    return K @ np.concatenate([R_wc, t_wc.reshape(3, 1)], axis=1)


def interpret_pose(frame: FrameRecord, convention: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    R = frame.R
    t = frame.t
    if convention == "c2w":
        R_c2w = R
        t_w = t
        R_wc = R_c2w.T
        t_wc = -R_wc @ t_w
        return R_wc, t_wc, t_w
    if convention == "w2c":
        R_wc = R
        t_wc = t
        t_w = -(R_wc.T @ t_wc)
        return R_wc, t_wc, t_w
    raise ValueError(convention)


def triangulate_points(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    pts = []
    for a, b in zip(x1, x2):
        A = np.stack(
            [a[0] * P1[2] - P1[0], a[1] * P1[2] - P1[1], b[0] * P2[2] - P2[0], b[1] * P2[2] - P2[1]],
            axis=0,
        )
        _, _, vh = np.linalg.svd(A)
        X = vh[-1]
        denom = X[3] if abs(X[3]) > 1e-8 else 1e-8
        pts.append((X[:3] / denom).astype(np.float32))
    return np.stack(pts, axis=0) if pts else np.zeros((0, 3), dtype=np.float32)


def project_points(K: np.ndarray, R_wc: np.ndarray, t_wc: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    if len(points_world) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    Xc = (R_wc @ points_world.T + t_wc[:, None]).T
    z = np.clip(Xc[:, 2], 1e-6, None)
    u = K[0, 0] * (Xc[:, 0] / z) + K[0, 2]
    v = K[1, 1] * (Xc[:, 1] / z) + K[1, 2]
    return np.stack([u, v], axis=1).astype(np.float32)


def points_in_camera(R_wc: np.ndarray, t_wc: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    if len(points_world) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return (R_wc @ points_world.T + t_wc[:, None]).T.astype(np.float32)


def valid_world_all_frames(points_world: np.ndarray, extrinsics: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    if len(points_world) == 0:
        return np.zeros((0,), dtype=bool)
    ok = np.ones((len(points_world),), dtype=bool)
    for R_wc, t_wc in extrinsics:
        cam = points_in_camera(R_wc, t_wc, points_world)
        ok &= np.isfinite(cam).all(axis=1) & (cam[:, 2] > 1e-4)
    return ok


def save_points_csv(path: Path, points_world: np.ndarray, src_img: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["point_id", "x", "y", "z", "source_u", "source_v"])
        for i, (p, s) in enumerate(zip(points_world, src_img)):
            writer.writerow([i, float(p[0]), float(p[1]), float(p[2]), float(s[0]), float(s[1])])


def save_detail_npz(
    path: Path,
    rgbs: list[np.ndarray],
    frame_names: list[str],
    Ks: list[np.ndarray],
    src_img: np.ndarray,
    match2_img: np.ndarray,
    world: np.ndarray,
    alive: np.ndarray,
    reproj_imgs: list[np.ndarray],
    match_imgs: list[np.ndarray],
    later_errs: list[np.ndarray],
    later_valids: list[np.ndarray],
) -> None:
    payload = {
        "frame_names": np.array(frame_names),
        "src_img": src_img.astype(np.float32),
        "match2_img": match2_img.astype(np.float32),
        "world": world.astype(np.float32),
        "alive": alive.astype(np.bool_),
    }
    for i, rgb in enumerate(rgbs):
        payload[f"rgb_{i}"] = rgb.astype(np.float32)
        payload[f"K_{i}"] = Ks[i].astype(np.float32)
    for j, (rp, mt, err, valid) in enumerate(zip(reproj_imgs, match_imgs, later_errs, later_valids), start=3):
        payload[f"reproj_img_f{j}"] = rp.astype(np.float32)
        payload[f"match_img_f{j}"] = mt.astype(np.float32)
        payload[f"later_err_f{j}"] = err.astype(np.float32)
        payload[f"later_valid_f{j}"] = valid.astype(np.bool_)
    np.savez_compressed(path, **payload)


def make_window_viz(
    out_path: Path,
    rgbs: list[np.ndarray],
    triangulated_src_img: np.ndarray,
    src_img: np.ndarray,
    match2_img: np.ndarray,
    triangulated_world: np.ndarray,
    reproj_imgs: list[np.ndarray],
    match_imgs: list[np.ndarray],
    points_world: np.ndarray,
    title: str,
) -> None:
    fig = plt.figure(figsize=(18, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    axes += [fig.add_subplot(gs[1, i]) for i in range(2)]
    ax3d = fig.add_subplot(gs[1, 2], projection="3d")

    axes[0].imshow(rgbs[0])
    if len(triangulated_src_img):
        axes[0].scatter(triangulated_src_img[:, 0], triangulated_src_img[:, 1], s=5, c="lightgray", alpha=0.55)
    if len(src_img):
        axes[0].scatter(src_img[:, 0], src_img[:, 1], s=8, c="#ff7043")
    axes[0].set_title("frame1 triangulated-valid + selected")
    axes[0].axis("off")

    axes[1].imshow(rgbs[1])
    if len(match2_img):
        axes[1].scatter(match2_img[:, 0], match2_img[:, 1], s=8, c="#29b6f6")
    axes[1].set_title("frame2 matches")
    axes[1].axis("off")

    for ax_idx, frame_idx in enumerate([2, 3, 4], start=2):
        ax = axes[ax_idx]
        ax.imshow(rgbs[frame_idx])
        if len(reproj_imgs[frame_idx - 2]):
            ax.scatter(reproj_imgs[frame_idx - 2][:, 0], reproj_imgs[frame_idx - 2][:, 1], s=7, c="#66bb6a", alpha=0.8)
        if len(match_imgs[frame_idx - 2]):
            ax.scatter(match_imgs[frame_idx - 2][:, 0], match_imgs[frame_idx - 2][:, 1], s=7, c="#ef5350", alpha=0.8)
        ax.set_title(f"frame{frame_idx+1} reproj vs match")
        ax.axis("off")

    if len(triangulated_world):
        ax3d.scatter(triangulated_world[:, 0], triangulated_world[:, 1], triangulated_world[:, 2], c="lightgray", s=8, alpha=0.6)
    if len(points_world):
        ax3d.scatter(points_world[:, 0], points_world[:, 1], points_world[:, 2], c="#ff7043", s=12)
    ax3d.set_title("3D points")
    fig.suptitle(title)
    fig.savefig(str(out_path), dpi=180)
    plt.close(fig)


@torch.no_grad()
def run_window(model, frames: list[FrameRecord], intr: dict, frames_dir: Path, convention: str, device: torch.device, survival_threshold_px: float = 5.0):
    rgbs = []
    Ks = []
    tensors = []
    ext = []
    for fr in frames:
        bgr = cv2.imread(str(frames_dir / fr.image_name), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(frames_dir / fr.image_name)
        rgb, K = undistort_and_resize(bgr, intr)
        rgbs.append(rgb)
        Ks.append(K)
        tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device))
        R_wc, t_wc, _ = interpret_pose(fr, convention)
        ext.append((R_wc, t_wc))

    feats = []
    valids = []
    for t in tensors:
        feat = model.encode(t)[0]
        feats.append(feat)
        valids.append(torch.ones((base.FEATURE_SIZE, base.FEATURE_SIZE), dtype=torch.bool, device=device))

    src_feat = base.build_dense_candidate_grid(device)
    scale = model.correlation_scale()
    match2_feat, valid2, _ = base.match_in_frame(feats[0], feats[1], valids[1], src_feat, src_feat, scale, mode="argmax")
    src_feat_v = src_feat[valid2]
    match2_feat_v = match2_feat[valid2]
    src_img = feature_to_image_coords(src_feat_v).cpu().numpy()
    match2_img = feature_to_image_coords(match2_feat_v).cpu().numpy()
    P1 = projection_matrix_from_pose(Ks[0], *ext[0])
    P2 = projection_matrix_from_pose(Ks[1], *ext[1])
    world = triangulate_points(P1, P2, src_img, match2_img)
    valid_world = valid_world_all_frames(world, ext)

    keep = torch.from_numpy(valid_world).to(device)
    src_feat_a = src_feat_v[keep]
    src_img_a = src_img[valid_world]
    match2_feat_a = match2_feat_v[keep]
    match2_img_a = match2_img[valid_world]
    world_a = world[valid_world]

    reproj_imgs = []
    match_imgs = []
    alive = np.ones((len(world_a),), dtype=bool)
    later_errs = []
    later_valids = []
    for idx in range(2, NUM_FRAMES):
        reproj_img = project_points(Ks[idx], *ext[idx], world_a)
        reproj_feat = image_to_feature_coords(torch.from_numpy(reproj_img).to(device))
        match_feat, valid_match, _ = base.match_in_frame(
            feats[0], feats[idx], valids[idx], src_feat_a, reproj_feat, scale, mode="argmax"
        )
        match_img = feature_to_image_coords(match_feat).cpu().numpy()
        reproj_imgs.append(reproj_img)
        match_imgs.append(match_img)
        inb = (
            (reproj_feat[:, 0] >= 0.0)
            & (reproj_feat[:, 0] <= base.FEATURE_SIZE - 1)
            & (reproj_feat[:, 1] >= 0.0)
            & (reproj_feat[:, 1] <= base.FEATURE_SIZE - 1)
        ).cpu().numpy()
        valid_match_np = valid_match.cpu().numpy()
        later_valid = valid_match_np & inb
        err = np.linalg.norm(match_img - reproj_img, axis=1).astype(np.float32)
        err[~later_valid] = np.inf
        later_errs.append(err)
        later_valids.append(later_valid)
        alive &= later_valid & np.isfinite(err) & (err < survival_threshold_px)

    survivors_world = world_a[alive]
    survivors_src = src_img_a[alive]
    survivors_match2 = match2_img_a[alive]
    survivors_reproj = [x[alive] for x in reproj_imgs]
    survivors_match = [x[alive] for x in match_imgs]
    cams1 = points_in_camera(*ext[0], world_a)
    cams2 = points_in_camera(*ext[1], world_a)
    positive12 = (cams1[:, 2] > 1e-4) & (cams2[:, 2] > 1e-4)

    return {
        "convention": convention,
        "rgbs": rgbs,
        "survivors_world": survivors_world,
        "triangulated_world": world_a,
        "triangulated_src": src_img_a,
        "triangulated_match2": match2_img_a,
        "survivors_src": survivors_src,
        "survivors_match2": survivors_match2,
        "survivors_reproj": survivors_reproj,
        "survivors_match": survivors_match,
        "alive": alive,
        "all_reproj_imgs": reproj_imgs,
        "all_match_imgs": match_imgs,
        "later_errs": later_errs,
        "later_valids": later_valids,
        "Ks": Ks,
        "frame_names": [f.image_name for f in frames],
        "candidate_count": int(src_feat.shape[0]),
        "valid2_count": int(valid2.sum().item()),
        "triangulated_count": int(len(world_a)),
        "survivor_count": int(len(survivors_world)),
        "positive_depth_rate_12": float(np.mean(positive12)) if len(positive12) else 0.0,
        "median_later_err": float(np.median(np.concatenate(later_errs))) if later_errs else 0.0,
    }


def run_case(
    case_root: str | Path,
    ckpt_path: str | Path = DEFAULT_CKPT,
    output_dir: str | Path | None = None,
    survival_threshold_px: float = 5.0,
    force_pose_convention: str | None = None,
    dataset_json_path: str | Path | None = None,
    frames_dir_path: str | Path | None = None,
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
):
    case_root = Path(case_root).resolve()
    intr, frames, dataset_json_path, frames_dir = load_case(case_root, dataset_json_path=dataset_json_path, frames_dir_path=frames_dir_path)
    dataset_payload = json.loads(Path(dataset_json_path).read_text(encoding="utf-8"))
    output_dir = Path(output_dir) if output_dir else case_root / "bundle_outputs"
    img_dir = output_dir / "images"
    points_dir = output_dir / "points"
    details_dir = output_dir / "details"
    for p in [output_dir, img_dir, points_dir, details_dir]:
        p.mkdir(parents=True, exist_ok=True)

    model, payload, device = load_landmark_model(ckpt_path, device=device)

    windows = [frames[start : start + NUM_FRAMES] for start in range(0, len(frames) - NUM_FRAMES + 1)]
    all_results = []
    conventions = [force_pose_convention] if force_pose_convention else [dataset_pose_convention(dataset_payload)]
    for window_idx, window_frames in enumerate(windows):
        results = [run_window(model, window_frames, intr, frames_dir, conv, device, survival_threshold_px) for conv in conventions]
        best = max(results, key=lambda r: (r["survivor_count"], r["positive_depth_rate_12"], -r["median_later_err"]))
        csv_path = points_dir / f"window_{window_idx:02d}_{best['convention']}_points.csv"
        tri_csv_path = points_dir / f"window_{window_idx:02d}_{best['convention']}_triangulated_valid_points.csv"
        detail_npz_path = details_dir / f"window_{window_idx:02d}_{best['convention']}_details.npz"
        viz_path = img_dir / f"window_{window_idx:02d}_{best['convention']}.png"
        save_points_csv(csv_path, best["survivors_world"], best["survivors_src"])
        save_points_csv(tri_csv_path, best["triangulated_world"], best["triangulated_src"])
        save_detail_npz(
            detail_npz_path,
            best["rgbs"],
            best["frame_names"],
            best["Ks"],
            best["triangulated_src"],
            best["triangulated_match2"],
            best["triangulated_world"],
            best["alive"],
            best["all_reproj_imgs"],
            best["all_match_imgs"],
            best["later_errs"],
            best["later_valids"],
        )
        make_window_viz(
            viz_path,
            best["rgbs"],
            best["triangulated_src"],
            best["survivors_src"],
            best["survivors_match2"],
            best["triangulated_world"],
            best["survivors_reproj"],
            best["survivors_match"],
            best["survivors_world"],
            title=f"window {window_idx} best={best['convention']} survivors={best['survivor_count']}",
        )
        all_results.append(
            {
                "window_idx": window_idx,
                "frame_names": best["frame_names"],
                "chosen_convention": best["convention"],
                "candidate_count": best["candidate_count"],
                "valid2_count": best["valid2_count"],
                "triangulated_count": best["triangulated_count"],
                "survivor_count": best["survivor_count"],
                "triangulated_valid_points_csv": str(tri_csv_path),
                "detail_npz": str(detail_npz_path),
                "positive_depth_rate_12": best["positive_depth_rate_12"],
                "median_later_err": best["median_later_err"],
                "points_csv": str(csv_path),
                "viz_path": str(viz_path),
                "all_convention_results": [
                    {
                        "convention": r["convention"],
                        "survivor_count": r["survivor_count"],
                        "positive_depth_rate_12": r["positive_depth_rate_12"],
                        "median_later_err": r["median_later_err"],
                    }
                    for r in results
                ],
            }
        )

    report_path = output_dir / "report.md"
    metrics_path = output_dir / "metrics.json"
    report_lines = [
        "# Real-World Text Landmark Pipeline Output",
        "",
        f"- Model: `{ckpt_path}`",
        f"- Dataset JSON: `{dataset_json_path}`",
        f"- Input frames dir: `{frames_dir}`",
        f"- Windows evaluated: `{len(all_results)}`",
        f"- Survival threshold: `{survival_threshold_px} px`",
        "",
        "## Results",
        "",
    ]
    for row in all_results:
        report_lines.extend(
            [
                f"### Window {row['window_idx']}",
                "",
                f"- Frames: `{row['frame_names']}`",
                f"- Chosen pose convention: `{row['chosen_convention']}`",
                f"- candidates: `{row['candidate_count']}`",
                f"- valid frame2 matches: `{row['valid2_count']}`",
                f"- triangulated valid points: `{row['triangulated_count']}`",
                f"- surviving landmarks: `{row['survivor_count']}`",
                f"- detail npz: `{row['detail_npz']}`",
                f"- 3D points CSV: `{row['points_csv']}`",
                "",
                f"![window {row['window_idx']}](images/{Path(row['viz_path']).name})",
                "",
            ]
        )
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    metrics_path.write_text(json.dumps({"windows": all_results}, indent=2), encoding="utf-8")
    return output_dir


def load_clip_bundle(model_name: str = DEFAULT_CLIP_MODEL, device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu"):
    device = torch.device(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device)
    model.eval()
    return processor, model, device


def _clip_text_features(
    clip_model: CLIPModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    if hasattr(clip_model, "get_text_features"):
        text_features = clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        if torch.is_tensor(text_features):
            return text_features
        if hasattr(text_features, "text_embeds") and torch.is_tensor(text_features.text_embeds):
            return text_features.text_embeds
        if hasattr(text_features, "pooler_output") and torch.is_tensor(text_features.pooler_output):
            pooled = text_features.pooler_output
            if hasattr(clip_model, "text_projection"):
                return clip_model.text_projection(pooled)
            return pooled

    text_outputs = clip_model.text_model(input_ids=input_ids, attention_mask=attention_mask)
    if hasattr(text_outputs, "pooler_output") and torch.is_tensor(text_outputs.pooler_output):
        pooled = text_outputs.pooler_output
    elif isinstance(text_outputs, (tuple, list)) and len(text_outputs) > 1 and torch.is_tensor(text_outputs[1]):
        pooled = text_outputs[1]
    elif hasattr(text_outputs, "last_hidden_state") and torch.is_tensor(text_outputs.last_hidden_state):
        pooled = text_outputs.last_hidden_state[:, 0, :]
    else:
        raise TypeError(f"Unsupported CLIP text output type: {type(text_outputs)!r}")

    if hasattr(clip_model, "text_projection"):
        return clip_model.text_projection(pooled)
    return pooled


@torch.no_grad()
def clip_text_similarity_map(rgb_float01: np.ndarray, text_query: str, processor: CLIPProcessor, clip_model: CLIPModel, device: torch.device):
    image = Image.fromarray(np.clip(rgb_float01 * 255.0, 0, 255).astype(np.uint8))
    image_inputs = processor(images=image, return_tensors="pt")
    text_inputs = processor(text=[text_query], return_tensors="pt", padding=True, truncation=True)
    pixel_values = image_inputs["pixel_values"].to(device)
    input_ids = text_inputs["input_ids"].to(device)
    attention_mask = text_inputs["attention_mask"].to(device)

    vision_outputs = clip_model.vision_model(pixel_values=pixel_values)
    patch_tokens = vision_outputs.last_hidden_state[:, 1:, :]
    patch_embeds = clip_model.visual_projection(patch_tokens)
    text_embeds = _clip_text_features(clip_model, input_ids=input_ids, attention_mask=attention_mask)
    patch_embeds = F.normalize(patch_embeds, dim=-1)
    text_embeds = F.normalize(text_embeds, dim=-1)
    sims = torch.einsum("bnd,bd->bn", patch_embeds, text_embeds).reshape(1, 1, int(np.sqrt(patch_embeds.shape[1])), int(np.sqrt(patch_embeds.shape[1])))
    sim_img = F.interpolate(sims, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return sim_img.astype(np.float32)


def load_detail(detail_npz_path: str | Path, threshold_px: float = 5.0):
    d = np.load(str(detail_npz_path))
    later_keys = sorted([k for k in d.files if k.startswith("later_err_f")], key=lambda x: int(x.split("f")[-1]))
    later = np.stack([d[k] for k in later_keys], axis=1)
    valid_keys = [f"later_valid_f{int(k.split('f')[-1])}" for k in later_keys]
    if all(k in d.files for k in valid_keys):
        later_valid = np.stack([d[k].astype(bool) for k in valid_keys], axis=1)
    else:
        inferred_valid = []
        for frame_idx, err_key in enumerate(later_keys, start=3):
            reproj_key = f"reproj_img_f{frame_idx}"
            if reproj_key in d.files:
                inferred_valid.append(np.isfinite(d[err_key]) & image_points_in_bounds(d[reproj_key]))
            else:
                inferred_valid.append(np.isfinite(d[err_key]))
        later_valid = np.stack(inferred_valid, axis=1)

    safe_later = later.copy()
    safe_later[~later_valid] = np.inf
    mean_later = safe_later.mean(axis=1)
    max_later = safe_later.max(axis=1)
    alive = np.all(later_valid & (safe_later < threshold_px), axis=1)
    valid_frame_count = later_valid.sum(axis=1)
    all_later_valid = np.all(later_valid, axis=1)
    df = pd.DataFrame(
        {
            "point_id": np.arange(len(d["world"])),
            "x": d["world"][:, 0],
            "y": d["world"][:, 1],
            "z": d["world"][:, 2],
            "source_u": d["src_img"][:, 0],
            "source_v": d["src_img"][:, 1],
            "match2_u": d["match2_img"][:, 0],
            "match2_v": d["match2_img"][:, 1],
            "mean_later_err": mean_later,
            "max_later_err": max_later,
            "valid_frame_count": valid_frame_count,
            "all_later_valid": all_later_valid,
            "alive_under_threshold": alive,
            "alive_saved_from_eval": d["alive"],
        }
    )
    for j, k in enumerate(later_keys, start=3):
        df[f"err_f{j}"] = d[k]
        valid_key = f"later_valid_f{j}"
        if valid_key in d.files:
            df[f"valid_f{j}"] = d[valid_key].astype(bool)
        else:
            df[f"valid_f{j}"] = later_valid[:, j - 3]
    return d, df


def propose_landmarks_from_text(
    detail_npz_path: str | Path,
    text_query: str,
    processor: CLIPProcessor,
    clip_model: CLIPModel,
    device: torch.device,
    threshold_px: float = 5.0,
    top_n: int = 50,
    alpha_text: float = 0.5,
    beta_precision: float = 0.5,
):
    d, df = load_detail(detail_npz_path, threshold_px=threshold_px)
    candidate_mask = df["all_later_valid"].to_numpy(dtype=bool) & np.isfinite(df["mean_later_err"].to_numpy())
    if candidate_mask.any():
        df = df[candidate_mask].copy()
    sim_map = clip_text_similarity_map(d["rgb_0"], text_query, processor, clip_model, device)
    uu = np.clip(np.round(df["source_u"].to_numpy()).astype(int), 0, IMAGE_SIZE - 1)
    vv = np.clip(np.round(df["source_v"].to_numpy()).astype(int), 0, IMAGE_SIZE - 1)
    text_scores = sim_map[vv, uu]
    precision_scores = np.exp(-df["mean_later_err"].to_numpy() / max(threshold_px, 1e-6))
    t_min, t_max = float(text_scores.min()), float(text_scores.max())
    t_norm = (text_scores - t_min) / max(t_max - t_min, 1e-6)
    combined = alpha_text * t_norm + beta_precision * precision_scores
    df = df.copy()
    df["text_score"] = text_scores
    df["text_score_norm"] = t_norm
    df["precision_score"] = precision_scores
    df["combined_score"] = combined
    proposals = df.sort_values("combined_score", ascending=False).head(int(top_n)).copy()
    return d, df, proposals, sim_map


def compute_text_region(
    sim_map: np.ndarray,
    quantile: float = 0.92,
    min_pixels: int = 196,
    padding: int = 6,
):
    quantile = float(np.clip(quantile, 0.0, 0.999))
    heat = np.asarray(sim_map, dtype=np.float32)
    threshold = float(np.quantile(heat, quantile))
    mask = heat >= threshold
    if int(mask.sum()) < int(min_pixels):
        flat = heat.reshape(-1)
        count = min(int(min_pixels), flat.size)
        keep = np.argpartition(flat, -count)[-count:]
        mask = np.zeros_like(flat, dtype=bool)
        mask[keep] = True
        mask = mask.reshape(heat.shape)

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        h, w = heat.shape
        bbox = (0, 0, w - 1, h - 1)
        center = (0.5 * (w - 1), 0.5 * (h - 1))
    else:
        h, w = heat.shape
        x0 = max(int(xs.min()) - padding, 0)
        y0 = max(int(ys.min()) - padding, 0)
        x1 = min(int(xs.max()) + padding, w - 1)
        y1 = min(int(ys.max()) + padding, h - 1)
        bbox = (x0, y0, x1, y1)
        center = (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    return {
        "mask": mask.astype(bool),
        "bbox": bbox,
        "center_xy": np.array(center, dtype=np.float32),
        "threshold": threshold,
    }


def propose_landmarks_from_text_region(
    detail_npz_path: str | Path,
    text_query: str,
    processor: CLIPProcessor,
    clip_model: CLIPModel,
    device: torch.device,
    threshold_px: float = 5.0,
    top_n: int = 50,
    alpha_text: float = 0.5,
    beta_precision: float = 0.5,
    region_quantile: float = 0.92,
    region_min_pixels: int = 196,
):
    d, df = load_detail(detail_npz_path, threshold_px=threshold_px)
    candidate_mask = df["all_later_valid"].to_numpy(dtype=bool) & np.isfinite(df["mean_later_err"].to_numpy())
    if candidate_mask.any():
        df = df[candidate_mask].copy()
    sim_map = clip_text_similarity_map(d["rgb_0"], text_query, processor, clip_model, device)
    region = compute_text_region(sim_map, quantile=region_quantile, min_pixels=region_min_pixels)
    x0, y0, x1, y1 = region["bbox"]

    uu = np.clip(np.round(df["source_u"].to_numpy()).astype(int), 0, IMAGE_SIZE - 1)
    vv = np.clip(np.round(df["source_v"].to_numpy()).astype(int), 0, IMAGE_SIZE - 1)
    text_scores = sim_map[vv, uu]
    in_region = (df["source_u"] >= x0) & (df["source_u"] <= x1) & (df["source_v"] >= y0) & (df["source_v"] <= y1)
    region_df = df[in_region].copy()
    if region_df.empty:
        region_df = df.copy()
        in_region = pd.Series(np.ones((len(df),), dtype=bool), index=df.index)

    r_uu = np.clip(np.round(region_df["source_u"].to_numpy()).astype(int), 0, IMAGE_SIZE - 1)
    r_vv = np.clip(np.round(region_df["source_v"].to_numpy()).astype(int), 0, IMAGE_SIZE - 1)
    region_text_scores = sim_map[r_vv, r_uu]
    precision_scores = np.exp(-region_df["mean_later_err"].to_numpy() / max(threshold_px, 1e-6))
    t_min, t_max = float(region_text_scores.min()), float(region_text_scores.max())
    t_norm = (region_text_scores - t_min) / max(t_max - t_min, 1e-6)
    combined = alpha_text * t_norm + beta_precision * precision_scores

    df = df.copy()
    df["text_score"] = text_scores
    df["in_text_region"] = in_region.to_numpy(dtype=bool)
    region_df["text_score"] = region_text_scores
    region_df["text_score_norm"] = t_norm
    region_df["precision_score"] = precision_scores
    region_df["combined_score"] = combined
    proposals = region_df.sort_values("combined_score", ascending=False).head(int(top_n)).copy()
    return d, df, proposals, sim_map, region


def make_hover_figure(detail_npz_path: str | Path, threshold_px: float = 5.0, top_n: int | None = None):
    d, df = load_detail(detail_npz_path, threshold_px=threshold_px)
    df = df[df["all_later_valid"] & np.isfinite(df["mean_later_err"])].copy()
    if top_n is not None:
        selected = df.nsmallest(int(top_n), "mean_later_err").copy()
    else:
        selected = df[df["alive_under_threshold"]].copy()
    rgb0 = (d["rgb_0"] * 255).astype(np.uint8)
    fig = go.Figure()
    fig.add_trace(go.Image(z=rgb0))
    if len(df):
        fig.add_trace(go.Scatter(x=df["source_u"], y=df["source_v"], mode="markers", marker=dict(size=4, color="rgba(180,180,180,0.35)"), hoverinfo="skip", name="all"))
    if len(selected):
        custom = np.stack([selected["point_id"], selected["x"], selected["y"], selected["z"], selected["mean_later_err"]], axis=1)
        fig.add_trace(
            go.Scatter(
                x=selected["source_u"],
                y=selected["source_v"],
                mode="markers",
                marker=dict(size=8, color=selected["mean_later_err"], colorscale="Turbo", showscale=True),
                customdata=custom,
                name="selected",
                hovertemplate=(
                    "point_id=%{customdata[0]}<br>"
                    "3D=(%{customdata[1]:.4f}, %{customdata[2]:.4f}, %{customdata[3]:.4f})<br>"
                    "source=(%{x:.2f}, %{y:.2f})<br>"
                    "mean later err=%{customdata[4]:.3f}px<extra></extra>"
                ),
            )
        )
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    fig.update_layout(width=850, height=850, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def make_text_proposal_figure(proposals: pd.DataFrame, sim_map: np.ndarray, detail_npz_path: str | Path, title: str):
    d, df = load_detail(detail_npz_path)
    rgb0 = (d["rgb_0"] * 255).astype(np.uint8)
    fig = go.Figure()
    fig.add_trace(go.Image(z=rgb0))
    heat = (sim_map - sim_map.min()) / max(float(sim_map.max() - sim_map.min()), 1e-6)
    fig.add_trace(go.Heatmap(z=heat, opacity=0.35, colorscale="Viridis", showscale=True, colorbar=dict(title="text sim")))
    if len(proposals):
        custom = np.stack(
            [
                proposals["point_id"],
                proposals["x"],
                proposals["y"],
                proposals["z"],
                proposals["text_score"],
                proposals["precision_score"],
                proposals["combined_score"],
            ],
            axis=1,
        )
        fig.add_trace(
            go.Scatter(
                x=proposals["source_u"],
                y=proposals["source_v"],
                mode="markers+text",
                text=[str(int(x)) for x in proposals["point_id"]],
                textposition="top center",
                marker=dict(size=9, color=proposals["combined_score"], colorscale="Turbo", showscale=True, colorbar=dict(title="combined")),
                customdata=custom,
                hovertemplate=(
                    "point_id=%{customdata[0]}<br>"
                    "3D=(%{customdata[1]:.4f}, %{customdata[2]:.4f}, %{customdata[3]:.4f})<br>"
                    "text=%{customdata[4]:.4f}<br>"
                    "precision=%{customdata[5]:.4f}<br>"
                    "combined=%{customdata[6]:.4f}<extra></extra>"
                ),
                name="proposal",
            )
        )
    fig.update_layout(title=title, width=900, height=900, margin=dict(l=10, r=10, t=40, b=10))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    return fig
