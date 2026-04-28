# Mobile Object Detection App

Streamlit web app for object detection from smartphone camera captures or uploaded images using YOLOv8.

## Features

- Mobile camera input (`st.camera_input`)
- Image upload input (`st.file_uploader`)
- YOLOv8 inference with pretrained `yolov8n.pt`
- CPU-only execution
- Bounding box visualization
- Label and confidence display
- Object count statistics
- User-friendly interface

## System Flow

Image Input -> Model Inference -> Detection -> Visualization -> Output

## Project Structure

- `app.py`: Main Streamlit application
  - `load_model()`
  - `preprocess_image()`
  - `run_detection()`
  - `draw_boxes()`
  - `display_results()`
- `requirements.txt`: Python dependencies

## Setup and Run

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

## Notes on Performance

- Input images are resized before inference to improve speed.
- Model loading is cached with Streamlit to reduce repeated overhead.
- Inference is forced to CPU mode for compatibility.

## Possible Extensions

- AI explanation for each detected object
- Dangerous object detection with alerts
- Real-time video detection pipeline
- NVIDIA Jetson deployment

## Submission Checklist

- Push this project to a GitHub repository.
- Verify the app runs successfully locally.
- Keep this README with setup instructions and feature summary.
