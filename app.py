import os
import uuid
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO
from werkzeug.utils import secure_filename
import base64

app = Flask(__name__)
CORS(app)

# --- Config ---
UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "results"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "mp4", "avi", "mov", "mkv"}
CONFIDENCE_THRESHOLD = 0.40  # 40% minimum confidence
MAX_VIDEO_FRAMES = 300        # cap frame processing for large videos

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Load YOLOv8 model (downloads automatically on first run)
model = YOLO("yolov8n.pt")  # nano — fast. Swap to yolov8m.pt for better accuracy.

# Open Images V7 has 600 classes. YOLOv8 trained on COCO (80 classes) by default.
# To use Open Images, load the OIDv7 model weights below:
# model = YOLO("yolov8n-oiv7.pt")  # uncomment after downloading


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def is_video(filename):
    return filename.rsplit(".", 1)[1].lower() in {"mp4", "avi", "mov", "mkv"}


def encode_image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def run_detection_on_frame(frame):
    results = model(frame, conf=CONFIDENCE_THRESHOLD)[0]
    detections = []
    annotated = frame.copy()

    for box in results.boxes:
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "label": label,
            "confidence": round(conf * 100, 2),
            "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
        })

        # Draw bounding box
        color = (0, 220, 120)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, text, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    return annotated, detections


@app.route("/detect", methods=["POST"])
def detect():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # ---- IMAGE ----
    if not is_video(filename):
        frame = cv2.imread(filepath)
        if frame is None:
            return jsonify({"error": "Could not read image"}), 400

        annotated, detections = run_detection_on_frame(frame)

        result_name = f"result_{filename}"
        result_path = os.path.join(RESULT_FOLDER, result_name)
        cv2.imwrite(result_path, annotated)

        return jsonify({
            "type": "image",
            "detections": detections,
            "total_objects": len(detections),
            "result_image": encode_image_to_base64(result_path)
        })

    # ---- VIDEO ----
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return jsonify({"error": "Could not open video"}), 400

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    result_name = f"result_{uuid.uuid4().hex}.mp4"
    result_path = os.path.join(RESULT_FOLDER, result_name)
    out = cv2.VideoWriter(result_path, cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (width, height))

    all_detections = {}
    frame_count = 0

    while cap.isOpened() and frame_count < MAX_VIDEO_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, detections = run_detection_on_frame(frame)
        out.write(annotated)
        for d in detections:
            lbl = d["label"]
            if lbl not in all_detections or d["confidence"] > all_detections[lbl]["confidence"]:
                all_detections[lbl] = d
        frame_count += 1

    cap.release()
    out.release()

    # Grab thumbnail from first annotated frame for preview
    cap2 = cv2.VideoCapture(result_path)
    ret, thumb = cap2.read()
    cap2.release()
    thumb_name = f"thumb_{uuid.uuid4().hex}.jpg"
    thumb_path = os.path.join(RESULT_FOLDER, thumb_name)
    if ret:
        cv2.imwrite(thumb_path, thumb)

    return jsonify({
        "type": "video",
        "detections": list(all_detections.values()),
        "total_objects": len(all_detections),
        "frames_processed": frame_count,
        "total_frames": total_frames,
        "result_video_url": f"/results/{result_name}",
        "thumbnail": encode_image_to_base64(thumb_path) if ret else None
    })


@app.route("/results/<filename>")
def serve_result(filename):
    return send_from_directory(RESULT_FOLDER, filename)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "yolov8n", "confidence_threshold": CONFIDENCE_THRESHOLD})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
