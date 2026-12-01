from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def extract_color_features(roi_bgr: np.ndarray) -> dict:
    """Extracts CIELAB (L*, a*, b*, spatial stds) and HSV (circular Hue, Saturation, Value)."""
    lab_cv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_star = lab_cv[:, :, 0] * (100.0 / 255.0)
    a_star = lab_cv[:, :, 1] - 128.0
    b_star = lab_cv[:, :, 2] - 128.0

    hsv_cv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue_deg = hsv_cv[:, :, 0] * 2.0
    sat_pct = (hsv_cv[:, :, 1] / 255.0) * 100.0
    val_pct = (hsv_cv[:, :, 2] / 255.0) * 100.0

    hue_rad = np.deg2rad(hue_deg)
    hue_circ_mean = float(np.rad2deg(np.arctan2(np.mean(np.sin(hue_rad)), np.mean(np.cos(hue_rad)))) % 360.0)

    return {
        "lab_L_mean": round(float(np.mean(L_star)), 4),
        "lab_L_std": round(float(np.std(L_star)), 4),
        "lab_a_mean": round(float(np.mean(a_star)), 4),
        "lab_a_std": round(float(np.std(a_star)), 4),
        "lab_b_mean": round(float(np.mean(b_star)), 4),
        "lab_b_std": round(float(np.std(b_star)), 4),
        "hsv_H_deg": round(hue_circ_mean, 4),
        "hsv_S_pct": round(float(np.mean(sat_pct)), 4),
        "hsv_V_pct": round(float(np.mean(val_pct)), 4),
    }


def compute_delta_e_against_controls(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Computes ΔL*, Δa*, Δb*, and ΔE76 relative to Day 0 controls (CC for Cotton, CP for Polyester)."""
    out_df = df.copy()
    baseline_rows = []

    for fab in ["Cotton", "Polyester"]:
        ctrl = out_df[(out_df["fabric"] == fab) & (out_df["setting"] == "Control")]
        if len(ctrl) == 0:
            raise ValueError(f"No Day 0 Control samples found for fabric '{fab}'!")

        L0 = float(ctrl["lab_L_mean"].mean())
        a0 = float(ctrl["lab_a_mean"].mean())
        b0 = float(ctrl["lab_b_mean"].mean())

        baseline_rows.append({
            "fabric": fab,
            "control_group": "CC" if fab == "Cotton" else "CP",
            "n_controls": len(ctrl),
            "baseline_L0": round(L0, 4),
            "baseline_a0": round(a0, 4),
            "baseline_b0": round(b0, 4),
        })

        mask = out_df["fabric"] == fab
        out_df.loc[mask, "delta_L"] = (out_df.loc[mask, "lab_L_mean"] - L0).round(4)
        out_df.loc[mask, "delta_a"] = (out_df.loc[mask, "lab_a_mean"] - a0).round(4)
        out_df.loc[mask, "delta_b"] = (out_df.loc[mask, "lab_b_mean"] - b0).round(4)
        out_df.loc[mask, "delta_E"] = np.sqrt(
            (out_df.loc[mask, "lab_L_mean"] - L0) ** 2
            + (out_df.loc[mask, "lab_a_mean"] - a0) ** 2
            + (out_df.loc[mask, "lab_b_mean"] - b0) ** 2
        ).round(4)

    return out_df, pd.DataFrame(baseline_rows)


def extract_texture_features(gray_img: np.ndarray, canny_low: int = 25, canny_high: int = 75) -> dict:
    """Extracts rotation-invariant GLCM, Uniform LBP (P=8, R=1), and Canny Edge Density (%)."""
    angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    glcm = graycomatrix(gray_img, distances=[1], angles=angles, levels=256, symmetric=True, normed=True)

    lbp_map = local_binary_pattern(gray_img, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp_map.ravel(), bins=10, range=(0, 10), density=False)
    hist_prob = hist.astype(np.float64) / hist.sum()

    edges = cv2.Canny(gray_img, threshold1=canny_low, threshold2=canny_high)

    return {
        "glcm_contrast": round(float(np.mean(graycoprops(glcm, "contrast"))), 4),
        "glcm_homogeneity": round(float(np.mean(graycoprops(glcm, "homogeneity"))), 4),
        "glcm_energy": round(float(np.mean(graycoprops(glcm, "energy"))), 4),
        "glcm_correlation": round(float(np.mean(graycoprops(glcm, "correlation"))), 4),
        "lbp_entropy": round(float(-np.sum(hist_prob * np.log2(hist_prob + 1e-12))), 4),
        "lbp_energy": round(float(np.sum(hist_prob ** 2)), 4),
        "canny_edge_pct": round((float(np.count_nonzero(edges)) / float(edges.size)) * 100.0, 4),
    }


def run_feature_extraction_pipeline(
    manifest_df: pd.DataFrame,
    cropped_dir: Path,
    grayscale_dir: Path,
    canny_low: int = 25,
    canny_high: int = 75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs uniform color and texture extraction across all standardized 800x600 ROIs."""
    feature_rows = []

    for _, row in manifest_df.iterrows():
        roi_bgr = cv2.imread(str(cropped_dir / row["cropped_rel_path"]))
        roi_gray = cv2.imread(str(grayscale_dir / row["grayscale_rel_path"]), cv2.IMREAD_GRAYSCALE)

        if roi_bgr is None or roi_gray is None:
            raise FileNotFoundError(f"Missing processed ROI for {row['image_id']}")

        color_feats = extract_color_features(roi_bgr)
        tex_feats = extract_texture_features(roi_gray, canny_low=canny_low, canny_high=canny_high)

        row_dict = row.to_dict()
        session_num = int(str(row_dict["image_id"]).split("_")[1].lstrip("Dd"))
        row_dict["sampling_session"] = session_num
        row_dict["day"] = session_num * 2

        feature_rows.append({**row_dict, **color_feats, **tex_feats})

    master_df, baseline_df = compute_delta_e_against_controls(pd.DataFrame(feature_rows))
    return master_df, baseline_df