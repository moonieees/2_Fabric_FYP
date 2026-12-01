import re
from pathlib import Path
import cv2
import pandas as pd

GROUP_MAP = {
    "CC": ("Cotton", "Control", "Control"),
    "CP": ("Polyester", "Control", "Control"),
    "CI": ("Cotton", "Indoor", "Indoor"),
    "PI": ("Polyester", "Indoor", "Indoor"),
    "C1": ("Cotton", "Outdoor", "Site 1"),
    "C2": ("Cotton", "Outdoor", "Site 2"),
    "C3": ("Cotton", "Outdoor", "Site 3"),
    "P1": ("Polyester", "Outdoor", "Site 1"),
    "P2": ("Polyester", "Outdoor", "Site 2"),
    "P3": ("Polyester", "Outdoor", "Site 3"),
}

FILENAME_PATTERN = re.compile(
    r"^(CC|CP|CI|PI|C[1-3]|P[1-3])_D(\d+)_(\d+)$",
    re.IGNORECASE,
)

# Standardized fixed ROI coordinates for all 1228 x 922 microscope captures
# Centered horizontally (214 px left/right margins) and shifted 190 px from top to avoid corner vignetting
STANDARD_ROI_X = 214
STANDARD_ROI_Y = 250
STANDARD_ROI_W = 810
STANDARD_ROI_H = 650


def audit_dataset(raw_dir: Path) -> pd.DataFrame:
    """
    Scans all raw fabric images, maps sampling sessions (D0..D15) to actual exposure
    duration in days (0, 2, 4, ..., 30), and assigns the standardized 800x600 ROI coordinates.
    """
    records = []
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    for img_path in sorted(raw_dir.rglob("*")):
        if img_path.suffix.lower() not in valid_exts:
            continue

        match = FILENAME_PATTERN.match(img_path.stem)
        if match:
            group_code, session_str, sample_str = match.groups()
            group_code = group_code.upper()
            fabric, setting, site = GROUP_MAP.get(group_code, ("Unknown", "Unknown", "Unknown"))
            sampling_session = int(session_str)   # D0..D15
            day = sampling_session * 2            # Actual exposure duration: 0, 2, 4, ..., 30 days
            sample_num = int(sample_str)
        else:
            group_code = img_path.parent.name.upper()
            fabric, setting, site = GROUP_MAP.get(group_code, ("Unknown", "Unknown", "Unknown"))
            sampling_session, day, sample_num = -1, -1, -1

        img = cv2.imread(str(img_path))
        if img is None:
            records.append({
                "image_id": img_path.stem, "group_code": group_code, "fabric": fabric,
                "setting": setting, "site": site,
                "sampling_session": sampling_session, "day": day, "sample_num": sample_num,
                "rel_path": str(img_path.relative_to(raw_dir)),
                "width_px": 0, "height_px": 0,
                "roi_x": STANDARD_ROI_X, "roi_y": STANDARD_ROI_Y,
                "roi_w": STANDARD_ROI_W, "roi_h": STANDARD_ROI_H,
                "valid_image": False,
            })
            continue

        h, w = img.shape[:2]
        fits_roi = (w >= STANDARD_ROI_X + STANDARD_ROI_W) and (h >= STANDARD_ROI_Y + STANDARD_ROI_H)

        records.append({
            "image_id": img_path.stem,
            "group_code": group_code,
            "fabric": fabric,
            "setting": setting,
            "site": site,
            "sampling_session": sampling_session,
            "day": day,
            "sample_num": sample_num,
            "rel_path": str(img_path.relative_to(raw_dir)),
            "width_px": w,
            "height_px": h,
            "roi_x": STANDARD_ROI_X,
            "roi_y": STANDARD_ROI_Y,
            "roi_w": STANDARD_ROI_W,
            "roi_h": STANDARD_ROI_H,
            "valid_image": bool(fits_roi),
        })

    return pd.DataFrame(records)