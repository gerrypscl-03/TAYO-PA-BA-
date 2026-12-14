"""test_single.py - run RiskEngine (Arm C + seg) plus Arm B Broken_Pole detection on one image."""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from risk import FIT_LINE_BGR, TIER_BGR, RiskEngine

ARMB_WEIGHTS = Path("runs/detect/runs/detect/open_pretrain/weights/best.pt")
ARMB_BROKEN_CONF = 0.25

WIRE_BOX_BGR = (255, 255, 0)     # Cyan for Arm C wire boxes
WIRE_MASK_BGR = (255, 220, 0)    # Light cyan tint for seg wire masks
BROKEN_RAW_BGR = (255, 0, 255)   # Magenta for Arm B / Arm C Broken_Pole boxes


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def draw_full(img, eng, armb_model, poles):
    out = img.copy()
    d = eng.r["detector"]
    s = eng.r["seg"]

    # 1. Draw translucent seg wire mask (what wire_load actually uses)
    seg_res = eng.seg.predict(img, conf=s["conf"], imgsz=s["imgsz"], verbose=False)[0]
    if seg_res.masks is not None:
        wire_overlay = out.copy()
        has_wire_mask = False
        for poly, cls in zip(seg_res.masks.xy, seg_res.boxes.cls.tolist()):
            if len(poly) >= 3 and eng.seg.names[int(cls)] == eng.c["wires"]:
                cv2.fillPoly(wire_overlay, [poly.astype(np.int32)], WIRE_MASK_BGR)
                has_wire_mask = True
        if has_wire_mask:
            out = cv2.addWeighted(wire_overlay, 0.35, out, 0.65, 0)

    # 2. Draw Arm C detector wire boxes & any Arm C Broken_Pole boxes
    min_det_conf = min(
        d["class_conf"][eng.c["wires"]],
        d["class_conf"][eng.c["broken"]],
    )
    det_res = eng.det.predict(img, conf=min_det_conf, imgsz=d["imgsz"], verbose=False)[0]

    wire_boxes = []
    broken_boxes = []
    for box, cls, conf in zip(
        det_res.boxes.xyxy.tolist(),
        det_res.boxes.cls.tolist(),
        det_res.boxes.conf.tolist(),
    ):
        name = eng.det.names[int(cls)]
        if name == eng.c["wires"] and conf >= d["class_conf"][eng.c["wires"]]:
            wire_boxes.append((box, conf))
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(out, (x1, y1), (x2, y2), WIRE_BOX_BGR, 1)
            cv2.putText(out, f"wire {conf:.2f}", (x1, max(15, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, WIRE_BOX_BGR, 1)
        elif name == eng.c["broken"] and conf >= d["class_conf"][eng.c["broken"]]:
            broken_boxes.append(("ArmC", box, conf))

    # 3. Run Arm B (open_pretrain) specifically to catch Broken_Pole
    if armb_model is not None:
        armb_res = armb_model.predict(img, conf=ARMB_BROKEN_CONF, imgsz=d["imgsz"], verbose=False)[0]
        for box, cls, conf in zip(
            armb_res.boxes.xyxy.tolist(),
            armb_res.boxes.cls.tolist(),
            armb_res.boxes.conf.tolist(),
        ):
            if armb_model.names[int(cls)] == eng.c["broken"]:
                broken_boxes.append(("ArmB", box, conf))

    # Draw all Broken_Pole boxes (Arm B + Arm C)
    for src, box, conf in broken_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), BROKEN_RAW_BGR, 2)
        cv2.putText(out, f"{src} Broken_Pole {conf:.2f}", (x1, min(out.shape[0] - 8, y2 + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, BROKEN_RAW_BGR, 2)

    # 4. Draw scored poles (escalate display to Critical if Arm B matched this pole)
    for i, p in enumerate(poles):
        x1, y1, x2, y2 = map(int, p["box"])
        armb_hit = any(
            src == "ArmB" and _iou(p["box"], b) >= 0.20
            for src, b, _ in broken_boxes
        )
        is_broken = bool(p.get("is_broken") or armb_hit)
        tier = "Critical" if is_broken else p["tier"]
        col = TIER_BGR[tier]

        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        if p.get("fit_line") is not None:
            cv2.line(out, p["fit_line"][0], p["fit_line"][1], FIT_LINE_BGR, 2)

        broken_tag = " [BROKEN-ArmB]" if armb_hit and not p.get("is_broken") else (" [BROKEN]" if is_broken else "")
        tilt = "n/a" if p["tilt_deg"] is None else f"{p['tilt_deg']:+.1f}"
        label = f"{i}:{tier}{broken_tag} tilt {tilt} | wire {p['wire_load']:.0%}"
        cv2.putText(out, label, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

    return out, len(wire_boxes), broken_boxes


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python test_single.py "path/to/image.jpg"')

    img_path = Path(sys.argv[1])
    img = cv2.imread(str(img_path))
    if img is None:
        raise SystemExit(f"Could not read image: {img_path}")

    eng = RiskEngine()
    armb_model = YOLO(str(ARMB_WEIGHTS)) if ARMB_WEIGHTS.exists() else None
    if armb_model is None:
        print(f"Warning: Arm B weights not found at {ARMB_WEIGHTS}")

    poles = eng.score(img)
    annotated, n_wire_boxes, broken_boxes = draw_full(img, eng, armb_model, poles)

    print(f"\nResults for {img_path.name}:")
    print(f"  Poles (Arm C): {len(poles)} | Broken_Pole hits: {len(broken_boxes)} | Wire boxes (Arm C): {n_wire_boxes}")
    for src, b, conf in broken_boxes:
        print(f"    -> {src} Broken_Pole conf={conf:.3f} box={[round(v, 1) for v in b]}")
    for i, p in enumerate(poles):
        tilt = "n/a" if p["tilt_deg"] is None else f"{p['tilt_deg']:+.2f} deg"
        print(f"  Pole {i}: [{p['tier']}] tilt={tilt} | wire_load={p['wire_load']:.1%} | {p['reasons']}")

    out_dir = Path("outputs/single_tests")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"scored_{img_path.name}"
    cv2.imwrite(str(out_path), annotated)
    print(f"\nSaved annotated image -> {out_path}")

    win_name = "Pole, Broken Pole (Arm B) & Wire Inspection"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    h, w = annotated.shape[:2]
    scale = min(1.0, 900 / max(h, w))
    cv2.resizeWindow(win_name, int(w * scale), int(h * scale))
    cv2.imshow(win_name, annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()