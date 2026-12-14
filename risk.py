"""risk.py - rule-based pole risk scoring: Arm C boxes + seg masks + configs/risk_rules.yaml.

CLI: python risk.py data/local_ph/valid/images --out outputs/risk_valid.csv --vis outputs/risk_vis_valid
App: from risk import RiskEngine; poles = RiskEngine().score(img_bgr)
"""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

# ---------------- CONFIG ----------------
DEFAULT_RULES = "configs/risk_rules.yaml"
IMG_EXTS = {".jpg", ".jpeg", ".png"}
TIERS = ["Safe", "Moderate", "Critical"]
TIER_BGR = {"Safe": (76, 175, 80), "Moderate": (0, 165, 255), "Critical": (0, 0, 220)}
FIT_LINE_BGR = (255, 0, 255)  # Magenta centerline for fitted pole axis
FIELDS = ["file", "pole_idx", "cls", "conf", "borderline", "x1", "y1", "x2", "y2",
          "has_mask", "tilt_deg", "wire_load", "tier", "reasons"]
# ----------------------------------------


def mask_tilt(poly, shape, fit_frac):
    """Same geometry as tilt_eval.py: fit the axis on the lower fit_frac of the mask.

    Returns (tilt_deg, (p_top, p_bot)) or (None, None).
    """
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    if len(ys) < 2:
        return None, None
    y_min, y_max = int(ys.min()), int(ys.max())
    keep = ys >= y_max - fit_frac * (y_max - y_min)
    pts = np.column_stack([xs[keep], ys[keep]]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    if vy > 0:
        vx, vy = -vx, -vy
    deg = math.degrees(math.atan2(vx, -vy))  # positive = top leans right

    # Project fitted axis across the full vertical span of the pole mask
    if abs(vy) < 1e-6:
        return deg, None
    t_top = (y_min - y0) / vy
    t_bot = (y_max - y0) / vy
    p_top = (int(round(x0 + t_top * vx)), y_min)
    p_bot = (int(round(x0 + t_bot * vx)), y_max)
    return deg, (p_top, p_bot)


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def poly_box(poly):
    return [float(poly[:, 0].min()), float(poly[:, 1].min()),
            float(poly[:, 0].max()), float(poly[:, 1].max())]


def check_names(model, wanted, label):
    missing = set(wanted) - set(model.names.values())
    if missing:
        raise SystemExit(f"{label} model has no class named {sorted(missing)}; names: {model.names}")


class RiskEngine:
    def __init__(self, rules_path=DEFAULT_RULES):
        with open(rules_path, encoding="utf-8") as f:
            self.r = yaml.safe_load(f)
        with open(self.r["locked_params"], encoding="utf-8") as f:
            lp = yaml.safe_load(f)
        det, seg = lp["stage1a_detection"], lp["stage1b_segmentation_tilt"]
        # Stage 1 values come only from locked_params.yaml
        self.r["detector"].update(class_conf=det["class_conf"], imgsz=det["imgsz"])
        self.r["seg"].update(
            conf=seg["conf"],
            fit_frac=seg["fit_frac"],
            min_cover=seg.get("min_cover", 0.50),
            imgsz=det["imgsz"],
        )
        self.c = self.r["classes"]
        self.det = YOLO(det["weights"])
        self.seg = YOLO(seg["weights"])
        check_names(self.det, self.c.values(), "detector")
        check_names(self.seg, self.c.values(), "seg")

    # ---- stage 1A: detector boxes with per-class thresholds + lamp-post filter ----
    def _detect(self, img):
        d = self.r["detector"]
        low = min(min(d["class_conf"].values()), d["borderline_pole_conf"])
        res = self.det.predict(img, conf=low, imgsz=d["imgsz"], verbose=False)[0]
        poles, wires = [], []
        for box, cls, conf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(),
                                  res.boxes.conf.tolist()):
            name = self.det.names[int(cls)]
            if name == self.c["wires"]:
                if conf >= d["class_conf"][name]:
                    wires.append(box)
            elif name in (self.c["pole"], self.c["broken"]):
                if conf >= d["class_conf"][name]:
                    poles.append({"box": box, "cls": name, "conf": conf, "borderline": False})
                elif name == self.c["pole"] and conf >= d["borderline_pole_conf"]:
                    poles.append({"box": box, "cls": name, "conf": conf, "borderline": True})
        pad = d["near_wire_pad_frac"]
        return [p for p in poles if not p["borderline"] or self._near_wire(p["box"], wires, pad)]

    @staticmethod
    def _near_wire(box, wires, pad_frac):
        x1, y1, x2, y2 = box
        pad = pad_frac * (x2 - x1)
        grown = [x1 - pad, y1, x2 + pad, y2]
        return any(box_iou(grown, w) > 0 for w in wires)

    # ---- stage 1B: seg pole outlines + one union mask of all wires ----
    def _segment(self, img):
        s = self.r["seg"]
        res = self.seg.predict(img, conf=s["conf"], imgsz=s["imgsz"], verbose=False)[0]
        pole_polys, wire_mask = [], np.zeros(img.shape[:2], np.uint8)
        if res.masks is None:
            return pole_polys, wire_mask
        for poly, cls in zip(res.masks.xy, res.boxes.cls.tolist()):
            if len(poly) < 3:
                continue
            name = self.seg.names[int(cls)]
            if name == self.c["wires"]:
                cv2.fillPoly(wire_mask, [poly.astype(np.int32)], 1)
            elif name in (self.c["pole"], self.c["broken"]):
                pole_polys.append(poly)
        return pole_polys, wire_mask

    def _wire_load(self, box, wire_mask):
        w = self.r["wire_load"]
        x1, y1, x2, y2 = box
        pad = w["zone_pad_frac"] * (x2 - x1)
        h, wd = wire_mask.shape
        zx1, zx2 = int(max(0, x1 - pad)), int(min(wd, x2 + pad))
        zy1, zy2 = int(max(0, y1)), int(min(h, y1 + w["upper_frac"] * (y2 - y1)))
        zone = wire_mask[zy1:zy2, zx1:zx2]
        return float(zone.mean()) if zone.size else 0.0

    # ---- stage 2: rules ----
    def _tier(self, p):
        t, w = self.r["tilt"], self.r["wire_load"]
        levels, reasons = [], []
        if p["cls"] == self.c["broken"]:
            levels.append(2)
            reasons.append("broken pole (not validated locally)")
        if t["enabled"] and p["tilt_deg"] is not None:
            a = abs(p["tilt_deg"])
            if a >= t["critical_deg"]:
                levels.append(2)
                reasons.append(f"tilt {a:.1f} deg >= {t['critical_deg']:g}")
            elif a >= t["moderate_deg"]:
                levels.append(1)
                reasons.append(f"tilt {a:.1f} deg >= {t['moderate_deg']:g}")
        wl = p["wire_load"]
        if wl >= w["critical"]:
            levels.append(2)
            reasons.append(f"wire load {wl:.0%} >= {w['critical']:.0%}")
        elif wl >= w["moderate"]:
            levels.append(1)
            reasons.append(f"wire load {wl:.0%} >= {w['moderate']:.0%}")
        level = max(levels, default=0)
        if self.r["combine"]["escalate_two_moderate"] and levels.count(1) >= 2:
            level = 2
        if p["tilt_deg"] is None and t["enabled"]:
            reasons.append("no outline, tilt not measured")
        return TIERS[level], "; ".join(reasons) or "no factor above threshold"

    def score(self, img):
        """Return one dict per kept pole for a BGR image."""
        poles = self._detect(img)
        polys, wire_mask = self._segment(img)
        s = self.r["seg"]
        img_h = img.shape[0]
        min_shaft_h = 0.20 * img_h  # rejects truncated half-shown pole stubs
        for p in poles:
            best, best_iou = None, s["match_iou"]
            bx1, by1, bx2, by2 = p["box"]
            box_h = max(1.0, by2 - by1)
            for poly in polys:
                pbox = poly_box(poly)
                px1, py1, px2, py2 = pbox
                poly_h = py2 - py1
                vert_cover = (min(by2, py2) - max(by1, py1)) / box_h
                if (
                    vert_cover < s["min_cover"]
                    or poly_h < min_shaft_h
                    or poly_h <= (px2 - px1)
                ):
                    continue
                iou = box_iou(p["box"], pbox)
                if iou >= best_iou:
                    best, best_iou = poly, iou
            p["has_mask"] = best is not None
            if best is not None:
                p["tilt_deg"], p["fit_line"] = mask_tilt(best, img.shape, s["fit_frac"])
            else:
                p["tilt_deg"], p["fit_line"] = None, None
            p["wire_load"] = self._wire_load(p["box"], wire_mask)
            p["tier"], p["reasons"] = self._tier(p)
        return poles


def draw(img, poles):
    out = img.copy()
    for i, p in enumerate(poles):
        x1, y1, x2, y2 = map(int, p["box"])
        col = TIER_BGR[p["tier"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        if p.get("fit_line") is not None:
            cv2.line(out, p["fit_line"][0], p["fit_line"][1], FIT_LINE_BGR, 2)
        tilt = "n/a" if p["tilt_deg"] is None else f"{p['tilt_deg']:+.1f}"
        cv2.putText(out, f"{i}:{p['tier']} tilt {tilt}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", help="folder of images")
    ap.add_argument("--rules", default=DEFAULT_RULES)
    ap.add_argument("--out", default="outputs/risk.csv")
    ap.add_argument("--vis", default=None, help="folder for annotated images (optional)")
    args = ap.parse_args()

    eng = RiskEngine(args.rules)
    imgs = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXTS)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.vis:
        Path(args.vis).mkdir(parents=True, exist_ok=True)

    tiers, rows = Counter(), 0
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for ip in imgs:
            img = cv2.imread(str(ip))
            if img is None:
                print(f"WARNING: cannot read {ip.name}, skipped")
                continue
            poles = eng.score(img)
            for i, p in enumerate(poles):
                x1, y1, x2, y2 = p["box"]
                w.writerow({"file": ip.name, "pole_idx": i, "cls": p["cls"],
                            "conf": round(p["conf"], 3), "borderline": int(p["borderline"]),
                            "x1": round(x1), "y1": round(y1), "x2": round(x2), "y2": round(y2),
                            "has_mask": int(p["has_mask"]),
                            "tilt_deg": "" if p["tilt_deg"] is None else round(p["tilt_deg"], 2),
                            "wire_load": round(p["wire_load"], 3),
                            "tier": p["tier"], "reasons": p["reasons"]})
                tiers[p["tier"]] += 1
                rows += 1
            if args.vis:
                cv2.imwrite(str(Path(args.vis) / ip.name), draw(img, poles))

    print(f"{len(imgs)} images, {rows} poles -> {args.out}")
    print("tiers:", {t: tiers[t] for t in TIERS})


if __name__ == "__main__":
    main()