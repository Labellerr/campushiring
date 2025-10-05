from flask import Flask, request, jsonify, send_file, render_template
import os
import cv2
from ultralytics import YOLO
import uuid
from werkzeug.utils import secure_filename
import threading
import json

app = Flask(__name__, static_folder='static', template_folder='static')
app.config['UPLOAD_FOLDER'] = './uploads'
app.config['OUTPUT_FOLDER'] = './outputs'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv'}

# Create necessary folders
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Store processing status
processing_status = {}

# Class names mapping
CLASS_NAMES = {
    0: 'car',
    1: 'pedestrian'
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def track_cars_pedestrians_with_bytetrack(input_video, output_video, results_json_path, model_path="./weights/best.pt", job_id=None):
    """
    Track cars and pedestrians using YOLO-Seg with ByteTrack integration.
    Exports tracking results to JSON.
    """
    tracking_results = {
        'video_info': {},
        'tracked_objects': []
    }
    
    try:
        if not os.path.exists(model_path):
            if job_id:
                processing_status[job_id] = {'status': 'error', 'message': f'Model not found at: {model_path}'}
            return
        
        # Load YOLO model
        model = YOLO(model_path)
        
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            if job_id:
                processing_status[job_id] = {'status': 'error', 'message': f'Failed to open video: {input_video}'}
            return
        
        # Get video properties
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Store video info
        tracking_results['video_info'] = {
            'width': w,
            'height': h,
            'fps': fps,
            'total_frames': total_frames,
            'input_video': os.path.basename(input_video)
        }
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video, fourcc, fps, (w, h))
        
        if job_id:
            processing_status[job_id] = {'status': 'processing', 'progress': 0, 'total_frames': total_frames}
        
        frame_count = 0
        
        # Track objects using ByteTrack (persist=True enables tracking)
        # classes=[0, 1] for car and pedestrian
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            try:
                # Run tracking with YOLO + ByteTrack
                results = model.track(
                    frame,
                    persist=True,  # Enable tracking across frames
                    classes=[0, 1],  # Track only cars (0) and pedestrians (1)
                    conf=0.25,
                    iou=0.7,
                    verbose=False
                )
                
                # Extract tracking information
                if results and len(results) > 0:
                    result = results[0]
                    
                    # Check if boxes exist and have tracking IDs
                    if result.boxes is not None and len(result.boxes) > 0:
                        boxes = result.boxes
                        
                        for i in range(len(boxes)):
                            box = boxes[i]
                            
                            # Get bounding box coordinates (xyxy format)
                            bbox = box.xyxy[0].cpu().numpy().tolist()
                            
                            # Get class ID and name
                            class_id = int(box.cls[0].cpu().numpy())
                            class_name = CLASS_NAMES.get(class_id, f'class_{class_id}')
                            
                            # Get confidence
                            confidence = float(box.conf[0].cpu().numpy())
                            
                            # Get tracking ID (if available)
                            track_id = int(box.id[0].cpu().numpy()) if box.id is not None else None
                            
                            # Store tracking data
                            tracking_data = {
                                'frame_number': frame_count,
                                'track_id': track_id,
                                'class_id': class_id,
                                'class_name': class_name,
                                'confidence': round(confidence, 3),
                                'bbox': {
                                    'x1': round(bbox[0], 2),
                                    'y1': round(bbox[1], 2),
                                    'x2': round(bbox[2], 2),
                                    'y2': round(bbox[3], 2)
                                }
                            }
                            
                            tracking_results['tracked_objects'].append(tracking_data)
                    
                    # Draw results on frame
                    annotated_frame = result.plot()
                    out.write(annotated_frame)
                else:
                    out.write(frame)
                    
            except Exception as e:
                print(f"Error processing frame {frame_count}: {e}")
                out.write(frame)
            
            frame_count += 1
            
            # Update progress
            if job_id and frame_count % 10 == 0:
                progress = int((frame_count / total_frames) * 100)
                processing_status[job_id]['progress'] = progress
        
        cap.release()
        out.release()
        
        # Save tracking results to JSON
        with open(results_json_path, 'w') as f:
            json.dump(tracking_results, f, indent=2)
        
        # Generate tracking summary
        unique_tracks = {}
        for obj in tracking_results['tracked_objects']:
            track_id = obj.get('track_id')
            if track_id is not None:
                if track_id not in unique_tracks:
                    unique_tracks[track_id] = {
                        'class_name': obj['class_name'],
                        'frame_count': 0,
                        'first_frame': obj['frame_number'],
                        'last_frame': obj['frame_number']
                    }
                unique_tracks[track_id]['frame_count'] += 1
                unique_tracks[track_id]['last_frame'] = obj['frame_number']
        
        summary = {
            'total_detections': len(tracking_results['tracked_objects']),
            'unique_tracked_objects': len(unique_tracks),
            'tracks_by_class': {}
        }
        
        for track_id, info in unique_tracks.items():
            class_name = info['class_name']
            if class_name not in summary['tracks_by_class']:
                summary['tracks_by_class'][class_name] = 0
            summary['tracks_by_class'][class_name] += 1
        
        if job_id:
            processing_status[job_id] = {
                'status': 'completed',
                'progress': 100,
                'output_file': output_video,
                'results_json': results_json_path,
                'summary': summary
            }
        
    except Exception as e:
        if job_id:
            processing_status[job_id] = {'status': 'error', 'message': str(e)}
        print(f"Error in track_cars_pedestrians_with_bytetrack: {e}")
        import traceback
        traceback.print_exc()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed types: mp4, avi, mov, mkv'}), 400
    
    # Generate unique job ID
    job_id = str(uuid.uuid4())
    
    # Save uploaded file
    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{job_id}_{filename}")
    file.save(input_path)
    
    # Generate output paths
    output_filename = f"processed_{job_id}.mp4"
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    
    results_json_filename = f"results_{job_id}.json"
    results_json_path = os.path.join(app.config['OUTPUT_FOLDER'], results_json_filename)
    
    # Start processing in background thread
    processing_status[job_id] = {'status': 'queued', 'progress': 0}
    thread = threading.Thread(
        target=track_cars_pedestrians_with_bytetrack,
        args=(input_path, output_path, results_json_path, "./weights/best.pt", job_id)
    )
    thread.daemon = True
    thread.start()
    
    return jsonify({'job_id': job_id, 'message': 'Video uploaded successfully. Processing started.'}), 200

@app.route('/status/<job_id>', methods=['GET'])
def get_status(job_id):
    if job_id not in processing_status:
        return jsonify({'error': 'Job not found'}), 404
    
    return jsonify(processing_status[job_id]), 200

@app.route('/download/<job_id>', methods=['GET'])
def download_video(job_id):
    if job_id not in processing_status:
        return jsonify({'error': 'Job not found'}), 404
    
    status = processing_status[job_id]
    
    if status['status'] != 'completed':
        return jsonify({'error': 'Video processing not completed yet'}), 400
    
    output_file = status.get('output_file')
    
    if not output_file:
        return jsonify({'error': 'Output file path not found'}), 404
    
    if not os.path.exists(output_file):
        return jsonify({'error': f'Output file not found: {output_file}'}), 404
    
    try:
        return send_file(
            output_file,
            as_attachment=True,
            download_name="processed_video.mp4",
            mimetype='video/mp4'
        )
    except Exception as e:
        print(f"Error sending video file: {e}")
        return jsonify({'error': f'Error downloading video: {str(e)}'}), 500

@app.route('/download-results/<job_id>', methods=['GET'])
def download_results(job_id):
    """Download the tracking results JSON file"""
    if job_id not in processing_status:
        return jsonify({'error': 'Job not found'}), 404
    
    status = processing_status[job_id]
    
    if status['status'] != 'completed':
        return jsonify({'error': 'Video processing not completed yet'}), 400
    
    results_file = status.get('results_json')
    
    if not results_file:
        return jsonify({'error': 'Results file path not found'}), 404
    
    if not os.path.exists(results_file):
        return jsonify({'error': f'Results file not found: {results_file}'}), 404
    
    try:
        return send_file(
            results_file,
            as_attachment=True,
            download_name="tracking_results.json",
            mimetype='application/json'
        )
    except Exception as e:
        print(f"Error sending JSON file: {e}")
        return jsonify({'error': f'Error downloading JSON: {str(e)}'}), 500

@app.route('/cleanup/<job_id>', methods=['DELETE'])
def cleanup(job_id):
    """Clean up uploaded and processed files"""
    if job_id in processing_status:
        # Find and delete files
        for folder in [app.config['UPLOAD_FOLDER'], app.config['OUTPUT_FOLDER']]:
            if os.path.exists(folder):
                for file in os.listdir(folder):
                    if job_id in file:
                        try:
                            os.remove(os.path.join(folder, file))
                        except Exception as e:
                            print(f"Error deleting file: {e}")
        
        # Remove from status
        del processing_status[job_id]
        
    return jsonify({'message': 'Cleanup successful'}), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
