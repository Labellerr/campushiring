# YOLO-Seg Video Tracking Demo 

Upload a video, run YOLO-Seg with ByteTrack tracking, then download:
- Processed/annotated video
- Results JSON with track IDs, classes, bboxes, confidence, frame numbers

## Quick Start
```bash
pip install -r requirements.txt
python app.py
```
Open `http://localhost:5000` and upload a video (MP4/AVI/MOV/MKV, ≤500MB).

## Project Layout
```
aru_sharma/
├── app.py                 # Flask backend + YOLO/ByteTrack + JSON export
├── static/                # Frontend (HTML/CSS/JS)
├── weights/best.pt        # Trained YOLO-Seg model (cars, pedestrians)
├── training/              # Training metrics (images, csv)
├── outputs/               # Processed video + results JSON (auto-created)
└── uploads/               # Uploaded videos (auto-created)
```

## API
- POST `/upload` → start processing → `{ job_id }`
- GET `/status/<job_id>` → `{ status, progress, summary, output paths }`
- GET `/download/<job_id>` → processed video
- GET `/download-results/<job_id>` → tracking_results.json
- DELETE `/cleanup/<job_id>` → remove temp files for a job

## Configure (edit `app.py`)
- Classes: `classes=[0, 1]` (0=car, 1=pedestrian)
- Thresholds: `conf=0.25`, `iou=0.7`
- Upload limits: `MAX_CONTENT_LENGTH = 500 * 1024 * 1024`
- Model path: `./weights/best.pt`

## Requirements
```
flask==3.0.0
ultralytics>=8.0.200
opencv-python>=4.8.0
werkzeug==3.0.1
numpy>=2.0.0
```

## Results JSON (shape)
```json
{
  "video_info": {"width": 1920, "height": 1080, "fps": 30.0, "total_frames": 450},
  "tracked_objects": [
    {"frame_number": 0, "track_id": 1, "class_id": 0, "class_name": "car",
     "confidence": 0.92, "bbox": {"x1": 245.3, "y1": 156.8, "x2": 489.7, "y2": 302.5}}
  ]
}
```

## Troubleshooting
- Ensure `weights/best.pt` exists
- If downloads fail, check server logs and confirm files exist in `outputs/`
- Use Python ≥3.11 and NumPy 2.x (install via `requirements.txt`)
