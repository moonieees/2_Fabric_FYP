from pathlib import Path
import cv2
import pandas as pd


def run_batch_preprocessing(
    inventory_df: pd.DataFrame,
    raw_dir: Path,
    cropped_dir: Path,
    grayscale_dir: Path,
) -> pd.DataFrame:
    """
    Applies identical standardized 800x600 ROI cropping and grayscale conversion
    to every valid image without grading or selective smoothing filters:
      1. Saves lossless color ROI (.png) to data/processed/cropped_roi/
      2. Saves lossless 8-bit grayscale ROI (.png) to data/processed/grayscale_roi/
    """
    valid_df = inventory_df[inventory_df["valid_image"]].copy().reset_index(drop=True)
    cropped_rel_paths = []
    grayscale_rel_paths = []

    for _, row in valid_df.iterrows():
        src_path = raw_dir / row["rel_path"]
        img_bgr = cv2.imread(str(src_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read raw image: {src_path}")

        rx, ry = int(row["roi_x"]), int(row["roi_y"])
        rw, rh = int(row["roi_w"]), int(row["roi_h"])

        # Standardized fixed ROI crop
        roi_bgr = img_bgr[ry:ry + rh, rx:rx + rw].copy()
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        rel_png = Path(row["group_code"]) / f"{row['image_id']}.png"

        out_crop_path = cropped_dir / rel_png
        out_crop_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_crop_path), roi_bgr)

        out_gray_path = grayscale_dir / rel_png
        out_gray_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_gray_path), roi_gray)

        cropped_rel_paths.append(str(rel_png))
        grayscale_rel_paths.append(str(rel_png))

    valid_df["cropped_rel_path"] = cropped_rel_paths
    valid_df["grayscale_rel_path"] = grayscale_rel_paths
    return valid_df