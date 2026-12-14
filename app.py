import os
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from risk import DEFAULT_RULES, FIT_LINE_BGR, TIER_BGR, TIERS, RiskEngine, box_iou, draw

try:
    import torch
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

ARM_B_DEFAULT = "runs/detect/runs/detect/open_pretrain/weights/best.pt"
ARM_B_BGR = (255, 128, 0)       # blue, distinct from tier colors and the magenta fit-line
WIRE_BGR = (255, 255, 0)        # cyan for detected Spaghetti_Wires boxes
ARM_B_DEDUP_IOU = 0.50
ARM_B_REASON = "broken pole (Arm B, not validated locally)"
IMG_EXT = {"jpg", "jpeg", "png", "webp"}
VID_EXT = {"mp4", "mov", "avi", "mkv"}
DISPLAY_MAX_SIDE = 1280


# ---------------------------------------------------------------- config
def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_arm_b_weights(locked):
    def walk(d, path=""):
        if isinstance(d, dict):
            for k, v in d.items():
                yield from walk(v, f"{path}/{k}".lower())
        elif isinstance(d, str):
            yield path, d
    for path, val in walk(locked):
        if val.endswith(".pt") and ("armb" in path or "arm_b" in path):
            return val
    return ARM_B_DEFAULT


def is_test_path(p):
    return "local_ph/test" in str(p).replace("\\", "/").lower()


@st.cache_resource(show_spinner="Loading RiskEngine...")
def get_engine():
    return RiskEngine(DEFAULT_RULES)


@st.cache_resource(show_spinner="Loading Arm B...")
def get_arm_b(weights):
    from ultralytics import YOLO
    return YOLO(weights)


# ---------------------------------------------------------------- processing
def run_arm_b(model, bgr, conf, imgsz, broken):
    res = model.predict(bgr, conf=conf, imgsz=imgsz, device=DEVICE, verbose=False)[0]
    out = []
    for box, cls, c in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        if model.names[int(cls)] == broken:
            out.append({"box": box, "conf": float(c)})
    return out


def detect_wires(engine, bgr, wire_cls, wire_conf, imgsz):
    det_model = getattr(engine, "det", None) or getattr(engine, "detector", None)
    if det_model is None:
        return []
    res = det_model.predict(bgr, conf=wire_conf, imgsz=imgsz, device=DEVICE, verbose=False)[0]
    wires = []
    for box, cls, c in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        if det_model.names[int(cls)] == wire_cls:
            wires.append({"box": box, "cls": wire_cls, "conf": float(c)})
    return wires


def merge_detections(poles, arm_b_dets, broken, dedup_iou=ARM_B_DEDUP_IOU):
    existing = [p["box"] for p in poles if p["cls"] == broken]
    extra, kept = [], []
    for d in arm_b_dets:
        if any(box_iou(d["box"], e) > dedup_iou for e in existing):
            continue
        kept.append(d)
        extra.append({"box": d["box"], "cls": broken, "conf": d["conf"], "borderline": False,
                      "has_mask": False, "tilt_deg": None, "wire_load": None,
                      "tier": TIERS[-1], "reasons": ARM_B_REASON, "source": "Arm B"})
    return extra, kept


def analyze_frame(bgr, engine, arm_b, arm_b_conf, imgsz, broken, wire_cls, wire_conf):
    poles = engine.score(bgr)
    wires = detect_wires(engine, bgr, wire_cls, wire_conf, imgsz)
    extra, kept = [], []
    if arm_b is not None:
        extra, kept = merge_detections(poles, run_arm_b(arm_b, bgr, arm_b_conf, imgsz, broken), broken)
    return poles, extra, kept, wires


def render(bgr, poles, kept, wires):
    out = draw(bgr, poles)
    t = max(2, int(max(out.shape[:2]) / 400))
    for w in wires:
        x1, y1, x2, y2 = [int(v) for v in w["box"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), WIRE_BGR, t)
        cv2.putText(out, f"{w['cls']} {w['conf']:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WIRE_BGR, 2, cv2.LINE_AA)
    for d in kept:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), ARM_B_BGR, t)
        cv2.putText(out, f"Arm B broken {d['conf']:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ARM_B_BGR, 2, cv2.LINE_AA)
    return out


def process_image(bgr, engine, arm_b=None, arm_b_conf=None, imgsz=640, broken="",
                  wire_cls="Spaghetti_Wires", wire_conf=0.18):
    poles, extra, kept, wires = analyze_frame(
        bgr, engine, arm_b, arm_b_conf, imgsz, broken, wire_cls, wire_conf
    )
    return render(bgr, poles, kept, wires), poles + extra, wires


def worst_tier(poles):
    ranks = [TIERS.index(p["tier"]) for p in poles]
    return TIERS[max(ranks)] if ranks else None


def detections_table(poles, wires):
    rows = []
    for i, p in enumerate(poles):
        rows.append({
            "idx": i,
            "cls": p["cls"],
            "conf": round(p["conf"], 3),
            "tier": p["tier"],
            "tilt_deg": f"{p['tilt_deg']:.1f}" if p["tilt_deg"] is not None else "tilt not measured",
            "wire_load": f"{p['wire_load']:.3f}" if p["wire_load"] is not None else "",
            "reasons": p["reasons"],
            "source": p.get("source", "Arm C"),
        })
    for j, w in enumerate(wires, start=len(rows)):
        rows.append({
            "idx": j,
            "cls": w["cls"],
            "conf": round(w["conf"], 3),
            "tier": "—",
            "tilt_deg": "—",
            "wire_load": "—",
            "reasons": "detected overhead wire cluster",
            "source": "Arm C",
        })
    return pd.DataFrame(rows, columns=["idx", "cls", "conf", "tier", "tilt_deg",
                                       "wire_load", "reasons", "source"])


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def reencode_h264(src, dst):
    exe = ffmpeg_exe()
    if exe is None:
        return False, "ffmpeg not found (install imageio-ffmpeg or add ffmpeg to PATH)"
    cmd = [exe, "-y", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(dst):
        return False, r.stderr[-600:]
    return True, ""


def process_video(path, engine, arm_b=None, arm_b_conf=None, imgsz=640, broken="",
                  wire_cls="Spaghetti_Wires", wire_conf=0.18,
                  stride=2, max_sec=0, progress_cb=None, cancel_cb=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open the video (corrupt or unsupported codec).")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    limit = int(max_sec * fps) if max_sec else 0
    if limit and total:
        total = min(total, limit)

    tmp = tempfile.mkdtemp(prefix="tayo_")
    raw_path = os.path.join(tmp, "raw.mp4")
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rows, idx, last_poles, last_kept, last_wires, cancelled = [], 0, [], [], [], False
    t0 = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (limit and idx >= limit):
                break
            if cancel_cb and cancel_cb():
                cancelled = True
                break
            if idx % max(1, stride) == 0:
                last_poles, extra, last_kept, last_wires = analyze_frame(
                    frame, engine, arm_b, arm_b_conf, imgsz, broken, wire_cls, wire_conf
                )
                allp = last_poles + extra
                rows.append({
                    "frame": idx,
                    "t_sec": round(idx / fps, 2),
                    "poles": len(allp),
                    "wires": len(last_wires),
                    "worst_tier": worst_tier(allp) or "No poles",
                })
            writer.write(render(frame, last_poles, last_kept, last_wires))
            idx += 1
            if progress_cb:
                eta = (time.time() - t0) / idx * (total - idx) if total else None
                progress_cb(idx, total, eta)
    finally:
        cap.release()
        writer.release()

    out_path = os.path.join(tmp, "h264.mp4")
    ok, err = reencode_h264(raw_path, out_path)
    with open(out_path if ok else raw_path, "rb") as f:
        data = f.read()
    shutil.rmtree(tmp, ignore_errors=True)
    return {"video": data, "playable": ok, "error": err, "frames": pd.DataFrame(rows),
            "cancelled": cancelled, "n_frames": idx}


# ---------------------------------------------------------------- UI helpers
def show_bgr(bgr, caption):
    h, w = bgr.shape[:2]
    s = DISPLAY_MAX_SIDE / max(h, w)
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption=caption)


def swatch(bgr, label):
    r, g, b = bgr[2], bgr[1], bgr[0]
    return f"<span style='color:rgb({r},{g},{b})'>&#9632;</span> {label}"


def render_image_result(name, res):
    st.subheader(name)
    c1, c2 = st.columns(2)
    with c1:
        show_bgr(res["orig"], "Original")
    with c2:
        show_bgr(res["annotated"], "Annotated")
    if not res["poles"] and not res["wires"]:
        st.info("No poles or spaghetti wires detected")
        return
    cols = st.columns(len(TIERS) + 1)
    for col, t in zip(cols[:-1], TIERS):
        col.metric(t, sum(p["tier"] == t for p in res["poles"]))
    cols[-1].metric("Spaghetti Wires", len(res["wires"]))
    df = detections_table(res["poles"], res["wires"])
    st.dataframe(df, use_container_width=True, hide_index=True)
    stem = os.path.splitext(name)[0]
    d1, d2 = st.columns(2)
    ok, buf = cv2.imencode(".png", res["annotated"])
    if ok:
        d1.download_button("Download annotated image", buf.tobytes(), f"{stem}_annotated.png",
                           "image/png", key=f"img_{name}")
    d2.download_button("Download table (CSV)", df.to_csv(index=False).encode("utf-8"),
                       f"{stem}_detections.csv", "text/csv", key=f"csv_{name}")


def render_video_result(name, res):
    st.subheader(name)
    if res["cancelled"]:
        st.warning(f"Cancelled after {res['n_frames']} frames.")
    if not res["playable"]:
        st.error(f"H.264 re-encode failed, the raw file may not play in the browser: {res['error']}")
    st.video(res["video"])
    stem = os.path.splitext(name)[0]
    st.download_button("Download annotated video", res["video"], f"{stem}_annotated.mp4",
                       "video/mp4", key=f"vid_{name}")
    df = res["frames"]
    if df.empty:
        st.info("No frames processed")
        return
    worst = worst_tier([{"tier": t} for t in df["worst_tier"] if t in TIERS]) or "No poles"
    m = st.columns(5)
    m[0].metric("Frames processed", len(df))
    m[1].metric("Pole detections", int(df["poles"].sum()))
    m[2].metric("Wire detections", int(df["wires"].sum()))
    m[3].metric("Worst tier seen", worst)
    m[4].metric("Frames with poles", int((df["poles"] > 0).sum()))
    share = df["worst_tier"].value_counts(normalize=True).mul(100).round(1)
    st.write("Share of processed frames by worst tier (%)")
    st.dataframe(share.rename("percent").to_frame(), use_container_width=True)
    st.caption("Worst tier over time (" + ", ".join(f"{t}={i}" for i, t in enumerate(TIERS)) + ")")
    level = df["worst_tier"].map({t: i for i, t in enumerate(TIERS)})
    st.line_chart(pd.DataFrame({"level": level.values}, index=df["t_sec"]))
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download per-frame results (CSV)", df.to_csv(index=False).encode("utf-8"),
                       f"{stem}_frames.csv", "text/csv", key=f"fcsv_{name}")


# ---------------------------------------------------------------- app
def main():
    st.set_page_config(page_title="TAYO PA BA?", layout="wide")
    st.title("TAYO PA BA?")
    st.caption("Utility pole hazard triage for Metro Manila street imagery: Safe / Moderate / Critical.")

    try:
        rules = load_yaml(DEFAULT_RULES)
        locked = load_yaml(rules["locked_params"])
        det = locked["stage1a_detection"]
        broken = rules["classes"]["broken"]
        wire_cls = rules["classes"].get("wires", "Spaghetti_Wires")
        imgsz = det["imgsz"]
        default_arm_b_conf = float(det["class_conf"].get(broken, 0.25))
        default_wire_conf = float(det["class_conf"].get(wire_cls, 0.18))
    except Exception as e:
        st.error(f"Could not read config files: {e}")
        st.stop()

    with st.sidebar:
        st.warning("Stage 2 rules are not yet validated against human raters.")
        wire_conf = st.slider(
            "Spaghetti Wires confidence threshold",
            min_value=0.05,
            max_value=0.90,
            value=default_wire_conf,
            step=0.01,
        )
        use_b = st.toggle("Enable Arm B (broken pole detection)", value=False)
        arm_b_conf = default_arm_b_conf
        if use_b:
            arm_b_conf = st.slider(
                "Arm B confidence threshold",
                min_value=0.05,
                max_value=0.90,
                value=0.10,
                step=0.05,
            )
        st.caption(f"Device: {DEVICE}")
        stride = st.number_input("Video frame stride (every Nth frame)", 1, 30, 2)
        max_sec = st.number_input("Video max duration in seconds (0 = full)", 0, 3600, 0)
        legend = (
            [swatch(TIER_BGR[t], t) for t in TIERS]
            + [swatch(FIT_LINE_BGR, "fitted pole axis"), swatch(WIRE_BGR, "Spaghetti Wires")]
        )
        if use_b:
            legend.append(swatch(ARM_B_BGR, "Arm B broken pole"))
        st.markdown("<br>".join(legend), unsafe_allow_html=True)
        with st.expander("Locked parameters"):
            st.json(locked)
            st.json(rules)

    arm_b = None
    if use_b:
        weights = find_arm_b_weights(locked)
        if is_test_path(weights):
            st.sidebar.error("Refusing a weights path under local_ph/test.")
        elif not os.path.isfile(weights):
            st.sidebar.error(f"Arm B weights not found: {weights}")
        elif arm_b_conf is None:
            st.sidebar.error(f"No {broken} confidence in class_conf of the locked params.")
        else:
            arm_b = get_arm_b(weights)
            if broken not in arm_b.names.values():
                st.sidebar.error(f"Arm B model has no class '{broken}'. Names: {arm_b.names}")
                arm_b = None

    try:
        engine = get_engine()
    except BaseException as e:
        st.error(f"Could not load RiskEngine: {e}")
        st.stop()

    files = st.file_uploader("Upload images or videos", accept_multiple_files=True,
                             type=sorted(IMG_EXT | VID_EXT))
    st.session_state.setdefault("results", {})
    st.session_state.setdefault("cancelled_key", None)

    for f in files or []:
        ext = f.name.rsplit(".", 1)[-1].lower()
        if is_test_path(f.name):
            st.warning(f"Refusing {f.name}: local_ph/test must not be used.")
            continue
        key = f"{f.name}|{f.size}|{arm_b is not None}|{arm_b_conf}|{wire_conf}|{stride}|{max_sec}"
        cache = st.session_state["results"]

        if key not in cache:
            if ext in IMG_EXT:
                bgr = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    st.error(f"Could not decode {f.name}")
                    continue
                annotated, poles, wires = process_image(
                    bgr, engine, arm_b, arm_b_conf, imgsz, broken, wire_cls, wire_conf
                )
                cache[key] = {
                    "kind": "image", "orig": bgr, "annotated": annotated,
                    "poles": poles, "wires": wires,
                }
            else:
                if st.session_state["cancelled_key"] == key:
                    st.info(f"{f.name}: cancelled.")
                    if st.button("Process again", key=f"again_{key}"):
                        st.session_state["cancelled_key"] = None
                        st.rerun()
                    continue
                st.button("Cancel", key=f"cancel_{key}",
                          on_click=lambda k=key: st.session_state.update(cancelled_key=k))
                bar, status = st.progress(0.0), st.empty()
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
                tmp.write(f.getvalue())
                tmp.close()

                def progress(done, total, eta, bar=bar, status=status):
                    bar.progress(min(1.0, done / total) if total else 0.0)
                    status.write(f"{done}/{total or '?'} frames"
                                 + (f", ETA {eta:.0f}s" if eta is not None else ""))

                try:
                    res = process_video(
                        tmp.name, engine, arm_b, arm_b_conf, imgsz, broken,
                        wire_cls, wire_conf, int(stride), int(max_sec), progress,
                        lambda: st.session_state["cancelled_key"] == key,
                    )
                    cache[key] = {"kind": "video", **res}
                except Exception as e:
                    st.error(f"{f.name}: {e}")
                    continue
                finally:
                    os.unlink(tmp.name)
                bar.empty()
                status.empty()

        res = cache[key]
        if res["kind"] == "image":
            render_image_result(f.name, res)
        else:
            render_video_result(f.name, res)


if __name__ == "__main__":
    main()
