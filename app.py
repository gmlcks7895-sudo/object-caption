from collections import Counter
from io import BytesIO
from typing import Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


@st.cache_resource
def load_model(model_path: str = "yolov8n.pt") -> YOLO:
    """Load and cache the YOLO model for faster repeated inference."""
    return YOLO(model_path)


def preprocess_image(
    image: Image.Image, max_size: int = 1024
) -> Tuple[Image.Image, np.ndarray]:
    """
    Convert input image to RGB and resize while preserving aspect ratio.
    Returns both PIL image and OpenCV BGR array.
    """
    image = image.convert("RGB")
    width, height = image.size

    if max(width, height) > max_size:
        scale = max_size / float(max(width, height))
        new_size = (int(width * scale), int(height * scale))
        image = image.resize(new_size)

    rgb_array = np.array(image)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    return image, bgr_array


def run_detection(model: YOLO, bgr_image: np.ndarray):
    """Run YOLO inference on CPU and return the first result."""
    results = model.predict(source=bgr_image, device="cpu", verbose=False)
    return results[0]


def draw_boxes(result, bgr_image: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
    """Draw bounding boxes and collect object metadata."""
    annotated = bgr_image.copy()
    detections: List[Dict] = []

    names = result.names
    boxes = result.boxes
    if boxes is None:
        return annotated, detections

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id))

        color = (0, 255, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(
            annotated,
            text,
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

        detections.append(
            {
                "label": label,
                "confidence": conf,
                "bbox": (x1, y1, x2, y2),
            }
        )

    return annotated, detections


def display_results(annotated_bgr: np.ndarray, detections: List[Dict]) -> None:
    """Render image and detection statistics in Streamlit."""
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    st.subheader("Detection Result")
    st.image(annotated_rgb, caption="Detected objects", use_container_width=True)

    st.subheader("Object List")
    if not detections:
        st.info("No objects detected.")
        return

    for i, det in enumerate(detections, start=1):
        st.write(f"{i}. `{det['label']}` - confidence: `{det['confidence']:.2f}`")

    counts = Counter(det["label"] for det in detections)
    st.subheader("Object Count Statistics")
    st.write({label: count for label, count in sorted(counts.items())})


def _get_input_image() -> Image.Image | None:
    st.subheader("Input")
    input_mode = st.radio("Choose image source", ["Camera", "Upload"], horizontal=True)

    if input_mode == "Camera":
        camera_file = st.camera_input("Capture an image")
        if camera_file is not None:
            return Image.open(BytesIO(camera_file.getvalue()))
    else:
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=False,
        )
        if uploaded_file is not None:
            return Image.open(uploaded_file)

    return None


def main() -> None:
    st.set_page_config(page_title="Mobile Object Detection App", layout="centered")
    st.title("Mobile Object Detection App")
    st.write(
        "Detect objects from smartphone camera captures or uploaded images "
        "using YOLOv8 (CPU mode)."
    )

    image = _get_input_image()

    if st.button("Run Detection", type="primary"):
        if image is None:
            st.warning("Please capture or upload an image first.")
            return

        with st.spinner("Loading model..."):
            model = load_model("yolov8n.pt")

        resized_image, bgr_image = preprocess_image(image, max_size=1024)
        st.subheader("Original (resized for performance)")
        st.image(resized_image, use_container_width=True)

        with st.spinner("Running inference..."):
            result = run_detection(model, bgr_image)
            annotated_bgr, detections = draw_boxes(result, bgr_image)

        display_results(annotated_bgr, detections)

        st.subheader("Possible Extensions")
        st.markdown(
            "- AI explanation of detected objects\n"
            "- Dangerous object alerting\n"
            "- Real-time video detection\n"
            "- Jetson edge deployment"
        )


if __name__ == "__main__":
    main()
