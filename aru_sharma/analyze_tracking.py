import json
from collections import Counter, defaultdict

def load_tracking_results(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)

def analyze_results(data):
    
    print("=" * 60)
    print("VIDEO TRACKING ANALYSIS")
    print("=" * 60)
    
    video_info = data.get('video_info', {})
    print("\n VIDEO INFORMATION:")
    print(f"   Input Video: {video_info.get('input_video', 'N/A')}")
    print(f"   Resolution: {video_info.get('width', 0)}x{video_info.get('height', 0)}")
    print(f"   FPS: {video_info.get('fps', 0)}")
    print(f"   Total Frames: {video_info.get('total_frames', 0)}")
    
    tracked_objects = data.get('tracked_objects', [])
    
    print(f"\n DETECTION STATISTICS:")
    print(f"   Total Detections: {len(tracked_objects)}")
    
    classes = [obj['class_name'] for obj in tracked_objects]
    class_counts = Counter(classes)
    print(f"\n   Detections by Class:")
    for class_name, count in class_counts.items():
        print(f"      {class_name.capitalize()}: {count}")
    
    unique_tracks = set(obj.get('track_id') for obj in tracked_objects if obj.get('track_id') is not None)
    print(f"\n TRACKING STATISTICS:")
    print(f"   Unique Tracked Objects: {len(unique_tracks)}")
    
    track_info = defaultdict(lambda: {'class': None, 'frames': [], 'confidences': []})
    
    for obj in tracked_objects:
        track_id = obj.get('track_id')
        if track_id is not None:
            track_info[track_id]['class'] = obj['class_name']
            track_info[track_id]['frames'].append(obj['frame_number'])
            track_info[track_id]['confidences'].append(obj['confidence'])
    
    tracks_by_class = Counter(info['class'] for info in track_info.values())
    print(f"\n   Unique Tracks by Class:")
    for class_name, count in tracks_by_class.items():
        print(f"      {class_name.capitalize()}: {count}")
    
    print(f"\n TRACK DURATION ANALYSIS:")
    durations = []
    for track_id, info in track_info.items():
        frames = info['frames']
        duration = len(frames)
        durations.append(duration)
    
    if durations:
        avg_duration = sum(durations) / len(durations)
        max_duration = max(durations)
        min_duration = min(durations)
        
        print(f"   Average Track Duration: {avg_duration:.1f} frames")
        print(f"   Longest Track: {max_duration} frames")
        print(f"   Shortest Track: {min_duration} frames")
    
    print(f"\n CONFIDENCE STATISTICS:")
    confidences = [obj['confidence'] for obj in tracked_objects]
    if confidences:
        avg_conf = sum(confidences) / len(confidences)
        max_conf = max(confidences)
        min_conf = min(confidences)
        
        print(f"   Average Confidence: {avg_conf:.3f}")
        print(f"   Max Confidence: {max_conf:.3f}")
        print(f"   Min Confidence: {min_conf:.3f}")
    
    frames_with_detections = set(obj['frame_number'] for obj in tracked_objects)
    print(f"\n FRAME ANALYSIS:")
    print(f"   Frames with Detections: {len(frames_with_detections)}")
    if video_info.get('total_frames', 0) > 0:
        coverage = (len(frames_with_detections) / video_info['total_frames']) * 100
        print(f"   Detection Coverage: {coverage:.1f}%")
    
    print(f"\n TOP 5 LONGEST TRACKS:")
    sorted_tracks = sorted(track_info.items(), key=lambda x: len(x[1]['frames']), reverse=True)[:5]
    for i, (track_id, info) in enumerate(sorted_tracks, 1):
        print(f"   {i}. Track ID {track_id} ({info['class']}): {len(info['frames'])} frames")
        avg_conf = sum(info['confidences']) / len(info['confidences'])
        print(f"      Avg Confidence: {avg_conf:.3f}, Frames: {info['frames'][0]}-{info['frames'][-1]}")
    
    print("\n" + "=" * 60)

def export_track_trajectories(data, output_file='track_trajectories.txt'):
    """Export trajectory data for each track"""
    tracked_objects = data.get('tracked_objects', [])
    
    track_trajectories = defaultdict(list)
    for obj in tracked_objects:
        track_id = obj.get('track_id')
        if track_id is not None:
            track_trajectories[track_id].append({
                'frame': obj['frame_number'],
                'bbox': obj['bbox'],
                'class': obj['class_name'],
                'confidence': obj['confidence']
            })
    
    with open(output_file, 'w') as f:
        for track_id, trajectory in sorted(track_trajectories.items()):
            f.write(f"\n{'='*60}\n")
            f.write(f"Track ID: {track_id}\n")
            f.write(f"Class: {trajectory[0]['class']}\n")
            f.write(f"Duration: {len(trajectory)} frames\n")
            f.write(f"{'='*60}\n")
            for entry in trajectory:
                f.write(f"Frame {entry['frame']:4d}: "
                       f"bbox({entry['bbox']['x1']:.1f}, {entry['bbox']['y1']:.1f}, "
                       f"{entry['bbox']['x2']:.1f}, {entry['bbox']['y2']:.1f}) "
                       f"conf={entry['confidence']:.3f}\n")
    
    print(f"\n Trajectories exported to {output_file}")

if __name__ == "__main__":
    json_path = "tracking_results.json"
    
    try:
        data = load_tracking_results(json_path)
        analyze_results(data)
        
        export_track_trajectories(data)
        
    except FileNotFoundError:
        print(f"Error: File '{json_path}' not found.")
        print("Please provide the path to your tracking results JSON file.")
    except json.JSONDecodeError:
        print(f"Error: '{json_path}' is not a valid JSON file.")
    except Exception as e:
        print(f"Error: {e}")

