import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
from pathlib import Path
import shutil
from ultralytics import YOLO
import supervision as sv
import json
from datetime import timedelta, datetime
import csv

app = FastAPI(title="Person Counter - Zone & Line Detection")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
UPLOAD_FOLDER = Path('uploads')
OUTPUT_FOLDER = Path('outputs')
STATIC_FOLDER = Path('static')
TEMPLATES_FOLDER = Path('templates')
DATA_FOLDER = Path('data')
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB

# Create necessary folders
UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)
STATIC_FOLDER.mkdir(exist_ok=True)
TEMPLATES_FOLDER.mkdir(exist_ok=True)
DATA_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

# CUSTOMER ZONE CONFIGURATION
# Percentage of bounding box that must overlap with zone to count as detection
CUSTOMER_ZONE_OVERLAP_THRESHOLD = 0.20  # 20% - You can change this value (0.0 to 1.0)

# Mount static files - mounted here before routes
app.mount("/static", StaticFiles(directory="static"), name="static")

# Pydantic models
class Point(BaseModel):
    x: float
    y: float

class Zone(BaseModel):
    name: str
    type: str = "customer"
    points: List[Point]
    color: List[int]

class Line(BaseModel):
    name: str
    start: Point
    end: Point
    color: List[int]

class ProcessRequest(BaseModel):
    filename: str
    zones: List[Zone]
    lines: List[Line]

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def format_timestamp(frame_number: int, fps: float) -> str:
    """Convert frame number to MM:SS timestamp"""
    total_seconds = frame_number / fps
    minutes = int(total_seconds // 60)
    seconds = int(total_seconds % 60)
    return f"{minutes:02d}:{seconds:02d}"

class PersonTracker:
    """Track individual person data throughout the video"""
    def __init__(self, person_id: int, first_seen_frame: int, fps: float):
        self.id = person_id
        self.first_seen_frame = first_seen_frame
        self.last_seen_frame = first_seen_frame
        self.fps = fps
        self.zone_history = []  # List of (zone_name, entry_frame, exit_frame)
        self.current_zones = set()  # Currently active zones
        self.line_crossings = []  # List of (line_name, direction, frame)

    def update_frame(self, frame_number: int):
        """Update last seen frame"""
        self.last_seen_frame = frame_number

    def enter_zone(self, zone_name: str, frame_number: int):
        """Record zone entry"""
        if zone_name not in self.current_zones:
            self.current_zones.add(zone_name)
            self.zone_history.append({
                'zone': zone_name,
                'entry_frame': frame_number,
                'entry_time': format_timestamp(frame_number, self.fps),
                'exit_frame': None,
                'exit_time': None,
                'duration': None
            })

    def exit_zone(self, zone_name: str, frame_number: int):
        """Record zone exit"""
        if zone_name in self.current_zones:
            self.current_zones.remove(zone_name)
            # Find the last entry for this zone and update exit info
            for i in range(len(self.zone_history) - 1, -1, -1):
                if self.zone_history[i]['zone'] == zone_name and self.zone_history[i]['exit_frame'] is None:
                    self.zone_history[i]['exit_frame'] = frame_number
                    self.zone_history[i]['exit_time'] = format_timestamp(frame_number, self.fps)
                    duration_sec = (frame_number - self.zone_history[i]['entry_frame']) / self.fps
                    self.zone_history[i]['duration'] = f"{int(duration_sec // 60):02d}:{int(duration_sec % 60):02d}"
                    break

    def record_line_crossing(self, line_name: str, direction: str, frame_number: int):
        """Record line crossing event"""
        self.line_crossings.append({
            'line': line_name,
            'direction': direction,
            'frame': frame_number,
            'time': format_timestamp(frame_number, self.fps)
        })

    def finalize(self):
        """Close any open zone visits using the person's last seen frame"""
        for zone_name in list(self.current_zones):
            self.exit_zone(zone_name, self.last_seen_frame)

    def get_summary(self) -> Dict:
        """Get complete summary of person's activity"""
        total_time = (self.last_seen_frame - self.first_seen_frame) / self.fps
        return {
            'id': self.id,
            'first_seen': format_timestamp(self.first_seen_frame, self.fps),
            'last_seen': format_timestamp(self.last_seen_frame, self.fps),
            'total_time': f"{int(total_time // 60):02d}:{int(total_time % 60):02d}",
            'zone_visits': self.zone_history,
            'line_crossings': self.line_crossings,
            'total_zone_visits': len(self.zone_history),
            'total_line_crossings': len(self.line_crossings)
        }

def point_in_polygon(point, polygon):
    """Check if a point is inside a polygon using ray casting algorithm"""
    x, y = point
    n = len(polygon)
    inside = False

    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y

    return inside

def which_side_of_line(point, line_start, line_end):
    """Determine which side of the line a point is on"""
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end
    return ((x2 - x1) * (y0 - y1) - (y2 - y1) * (x0 - x1))

def point_to_line_distance(point, line_start, line_end):
    """Calculate perpendicular distance from point to line"""
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end

    num = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
    den = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)

    if den == 0:
        return 0
    return num / den

def calculate_bbox_zone_overlap(bbox, zone_polygon):
    """
    Calculate the percentage of bounding box area that overlaps with a polygon zone.

    Args:
        bbox: Tuple of (x1, y1, x2, y2) - bounding box coordinates
        zone_polygon: List of (x, y) tuples - polygon points

    Returns:
        float: Percentage of bbox area inside the zone (0.0 to 1.0)
    """
    x1, y1, x2, y2 = bbox
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    bbox_area = bbox_width * bbox_height

    if bbox_area == 0:
        return 0.0

    # Create a mask for the zone polygon
    # We'll sample points within the bounding box and check if they're in the polygon
    sample_points = 50  # Grid resolution for sampling
    inside_count = 0
    total_samples = 0

    # Sample points in a grid within the bounding box
    for i in range(sample_points):
        for j in range(sample_points):
            px = x1 + (bbox_width * i / (sample_points - 1))
            py = y1 + (bbox_height * j / (sample_points - 1))
            total_samples += 1

            if point_in_polygon((px, py), zone_polygon):
                inside_count += 1

    overlap_percentage = inside_count / total_samples if total_samples > 0 else 0.0
    return overlap_percentage

def check_line_crossing(track_id, new_centroid, line_start, line_end, track_history, track_counted, line_counts, line_offset=15):
    """Check if track crossed the counting line - Returns direction if crossed"""
    if track_counted.get(track_id, False):
        return None

    if track_id not in track_history:
        track_history[track_id] = new_centroid
        return None

    old_centroid = track_history[track_id]
    old_side = which_side_of_line(old_centroid, line_start, line_end)
    new_side = which_side_of_line(new_centroid, line_start, line_end)
    track_history[track_id] = new_centroid

    if old_side * new_side < 0:
        dist = point_to_line_distance(new_centroid, line_start, line_end)
        if dist < line_offset * 3:
            if old_side > 0 and new_side < 0:
                line_counts['in'] += 1
                track_counted[track_id] = True
                print(f"✓ Person IN  [ID: {track_id}] - Total IN: {line_counts['in']}")
                return 'in'
            elif old_side < 0 and new_side > 0:
                line_counts['out'] += 1
                track_counted[track_id] = True
                print(f"✓ Person OUT [ID: {track_id}] - Total OUT: {line_counts['out']}")
                return 'out'
    return None

def process_video(video_path: str, zones: List[Zone], lines: List[Line], output_path: str) -> Dict:
    """Process video with zone detection and line counting using Supervision"""
    model = YOLO('yolo11n.pt')

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0:
        fps = 30

    # Try different codecs for better compatibility
    # First try H.264 (avc1), then fall back to mp4v
    temp_output = str(Path(output_path).parent / f"temp_{Path(output_path).name}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))

    if not out.isOpened():
        print("Warning: Could not open video writer with mp4v codec")
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))

    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.6)

    # Create Supervision zones
    sv_zones = {}
    zone_annotators = {}
    for zone in zones:
        polygon_points = np.array([[int(p.x * width), int(p.y * height)] for p in zone.points], dtype=np.int32)
        sv_zones[zone.name] = sv.PolygonZone(polygon=polygon_points)
        zone_annotators[zone.name] = sv.PolygonZoneAnnotator(
            zone=sv_zones[zone.name],
            color=sv.Color(r=zone.color[2], g=zone.color[1], b=zone.color[0]),
            thickness=3,
            text_thickness=2,
            text_scale=0.8
        )

    # Create line counting data structures - ORIGINAL WORKING LOGIC
    line_data = {}
    for line in lines:
        line_data[line.name] = {
            'start': (int(line.start.x * width), int(line.start.y * height)),
            'end': (int(line.end.x * width), int(line.end.y * height)),
            'color': line.color,
            'track_history': {},
            'track_counted': {},
            'counts': {'in': 0, 'out': 0}
        }

    zone_ids = {zone.name: set() for zone in zones}
    track_history = {}
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Person tracking system
    person_trackers = {}  # Dict[int, PersonTracker]
    previous_zone_assignments = {}  # Track which zones each ID was in last frame

    # ID mapping system: ByteTrack ID -> Sequential ID
    id_mapping = {}  # Maps ByteTrack's random IDs to sequential IDs (1, 2, 3...)
    next_sequential_id = 1  # Counter for assigning sequential IDs

    print(f"Processing video: {total_frames} frames with Supervision")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processing frame {frame_count}/{total_frames}")

        results = model.track(
            frame,
            persist=True,
            conf=0.4,
            iou=0.5,
            classes=[0],
            verbose=False,
            tracker="botsort.yaml"  # Changed from bytetrack to botsort for better ID persistence
        )

        if results and len(results) > 0:
            detections = sv.Detections.from_ultralytics(results[0])

            if len(detections) > 0:
                labels = []
                for i in range(len(detections)):
                    if detections.tracker_id is not None:
                        bytetrack_id = int(detections.tracker_id[i])
                        # Use sequential ID if mapped, otherwise use ByteTrack ID temporarily
                        sequential_id = id_mapping.get(bytetrack_id, bytetrack_id)
                        conf = detections.confidence[i]
                        label = f"ID:{sequential_id} {conf:.2f}"
                    else:
                        conf = detections.confidence[i]
                        label = f"Person {conf:.2f}"
                    labels.append(label)

                frame = box_annotator.annotate(scene=frame, detections=detections)
                frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)

                # Draw centroids and tracking trails
                for i in range(len(detections)):
                    x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                    centroid_x = (x1 + x2) // 2
                    centroid_y = (y1 + y2) // 2
                    centroid = (centroid_x, centroid_y)

                    cv2.circle(frame, centroid, 6, (255, 0, 255), -1)
                    cv2.circle(frame, centroid, 8, (255, 255, 255), 2)

                    if detections.tracker_id is not None:
                        bytetrack_id = int(detections.tracker_id[i])

                        # Map ByteTrack ID to sequential ID
                        if bytetrack_id not in id_mapping:
                            id_mapping[bytetrack_id] = next_sequential_id
                            print(f"New person detected: ByteTrack ID {bytetrack_id} -> Sequential ID {next_sequential_id}")
                            next_sequential_id += 1

                        # Use sequential ID for all tracking
                        tracker_id = id_mapping[bytetrack_id]

                        # Initialize person tracker if first time seeing this sequential ID
                        if tracker_id not in person_trackers:
                            person_trackers[tracker_id] = PersonTracker(tracker_id, frame_count, fps)
                            previous_zone_assignments[tracker_id] = set()

                        # Update last seen frame
                        person_trackers[tracker_id].update_frame(frame_count)

                        if tracker_id not in track_history:
                            track_history[tracker_id] = []
                        track_history[tracker_id].append(centroid)

                        if len(track_history[tracker_id]) > 30:
                            track_history[tracker_id] = track_history[tracker_id][-30:]

                        points = track_history[tracker_id]
                        if len(points) > 1:
                            for j in range(1, len(points)):
                                thickness = max(1, int(3 * (j / len(points))))
                                cv2.line(frame, points[j-1], points[j], (255, 0, 255), thickness)

                # Process zones - handle different zone types
                for zone in zones:
                    zone_name = zone.name
                    zone_type = zone.type

                    zone_ids[zone_name] = set()

                    if zone_type == 'staff':
                        # Staff Zone: Use centroid-based detection
                        # Zone is ACTIVE if ANY centroid is inside the zone
                        if detections.tracker_id is not None:
                            polygon_points = [[int(p.x * width), int(p.y * height)] for p in zone.points]

                            for idx in range(len(detections)):
                                x1, y1, x2, y2 = detections.xyxy[idx].astype(int)
                                centroid_x = (x1 + x2) // 2
                                centroid_y = (y1 + y2) // 2
                                centroid = (centroid_x, centroid_y)

                                # If centroid is in zone, mark zone as active
                                if point_in_polygon(centroid, polygon_points):
                                    bytetrack_id = int(detections.tracker_id[idx])
                                    # Map to sequential ID
                                    tracker_id = id_mapping.get(bytetrack_id, bytetrack_id)
                                    zone_ids[zone_name].add(tracker_id)
                    else:
                        # Customer Zone: Use bounding box overlap percentage detection
                        if detections.tracker_id is not None:
                            polygon_points = [[int(p.x * width), int(p.y * height)] for p in zone.points]

                            for idx in range(len(detections)):
                                x1, y1, x2, y2 = detections.xyxy[idx].astype(int)
                                bbox = (x1, y1, x2, y2)

                                # Calculate what percentage of the bounding box is inside the zone
                                overlap_percentage = calculate_bbox_zone_overlap(bbox, polygon_points)

                                # If overlap exceeds threshold, count the person in the zone
                                if overlap_percentage >= CUSTOMER_ZONE_OVERLAP_THRESHOLD:
                                    bytetrack_id = int(detections.tracker_id[idx])
                                    # Map to sequential ID
                                    tracker_id = id_mapping.get(bytetrack_id, bytetrack_id)
                                    zone_ids[zone_name].add(tracker_id)

                # Update person trackers with zone entry/exit
                for zone_name, current_ids in zone_ids.items():
                    for tracker_id in person_trackers.keys():
                        was_in_zone = zone_name in previous_zone_assignments.get(tracker_id, set())
                        is_in_zone = tracker_id in current_ids

                        if is_in_zone and not was_in_zone:
                            # Person entered zone
                            person_trackers[tracker_id].enter_zone(zone_name, frame_count)
                        elif was_in_zone and not is_in_zone:
                            # Person exited zone
                            person_trackers[tracker_id].exit_zone(zone_name, frame_count)

                    # Update previous zone assignments
                    for tracker_id in current_ids:
                        if tracker_id not in previous_zone_assignments:
                            previous_zone_assignments[tracker_id] = set()
                        previous_zone_assignments[tracker_id].add(zone_name)

                    # Remove zone from trackers who left
                    for tracker_id in person_trackers.keys():
                        if tracker_id not in current_ids and zone_name in previous_zone_assignments.get(tracker_id, set()):
                            previous_zone_assignments[tracker_id].discard(zone_name)

                # Process line crossings with ORIGINAL WORKING LOGIC
                for i in range(len(detections)):
                    if detections.tracker_id is not None:
                        bytetrack_id = int(detections.tracker_id[i])
                        # Map to sequential ID
                        tracker_id = id_mapping.get(bytetrack_id, bytetrack_id)

                        x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                        centroid_x = (x1 + x2) // 2
                        centroid_y = (y1 + y2) // 2
                        centroid = (centroid_x, centroid_y)

                        for line_name, line_info in line_data.items():
                            direction = check_line_crossing(
                                tracker_id,
                                centroid,
                                line_info['start'],
                                line_info['end'],
                                line_info['track_history'],
                                line_info['track_counted'],
                                line_info['counts']
                            )
                            # Record line crossing in person tracker
                            if direction and tracker_id in person_trackers:
                                person_trackers[tracker_id].record_line_crossing(line_name, direction, frame_count)

        # Draw zones with custom ACTIVE/NOT ACTIVE status
        for zone in zones:
            zone_name = zone.name
            polygon = [(int(p.x * width), int(p.y * height)) for p in zone.points]
            pts = np.array(polygon, np.int32).reshape((-1, 1, 2))

            people_count = len(zone_ids[zone_name])
            zone_type = zone.type

            if people_count > 0:
                border_color = (0, 255, 0)
                fill_color = (0, 255, 0)
            else:
                border_color = (0, 0, 255)
                fill_color = (0, 0, 255)

            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], fill_color)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            cv2.polylines(frame, [pts], True, border_color, 3)

            type_label = "STAFF" if zone_type == 'staff' else "CUSTOMER"
            detection_method = "(Centroid)" if zone_type == 'staff' else "(Full Body)"

            if zone_type == 'staff':
                status = "ACTIVE" if people_count > 0 else "NOT ACTIVE"
                label = f"{zone_name}: {status}"
            else:
                if people_count == 1:
                    label = f"{zone_name}: {people_count} Person"
                else:
                    label = f"{zone_name}: {people_count} People"

            label2 = f"{type_label} {detection_method}"
            label_pos = polygon[0]

            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            (label2_w, label2_h), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

            cv2.rectangle(frame, (label_pos[0] - 5, label_pos[1] - label_h - 15),
                         (label_pos[0] + max(label_w, label2_w) + 5, label_pos[1] - 5), border_color, -1)
            cv2.putText(frame, label, (label_pos[0], label_pos[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.rectangle(frame, (label_pos[0] - 5, label_pos[1] + 5),
                         (label_pos[0] + label2_w + 5, label_pos[1] + label2_h + 10), border_color, -1)
            cv2.putText(frame, label2, (label_pos[0], label_pos[1] + label2_h + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw counting lines with ORIGINAL WORKING LOGIC visual style
        for line_name, line_info in line_data.items():
            start = line_info['start']
            end = line_info['end']
            cv2.line(frame, start, end, (0, 255, 255), 3)

            mid_x = (start[0] + end[0]) // 2
            mid_y = (start[1] + end[1]) // 2

            in_count = line_info['counts']['in']
            out_count = line_info['counts']['out']

            cv2.rectangle(frame, (mid_x + 10, mid_y - 35), (mid_x + 80, mid_y - 5), (0, 0, 0), -1)
            cv2.putText(frame, "IN", (mid_x + 20, mid_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.rectangle(frame, (mid_x + 10, mid_y + 5), (mid_x + 100, mid_y + 40), (0, 0, 0), -1)
            cv2.putText(frame, "OUT", (mid_x + 20, mid_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # Draw summary panel at top-left corner - ORIGINAL WORKING STYLE
        if lines:
            panel_height = 140
            panel_width = 320

            total_in = sum(line_info['counts']['in'] for line_info in line_data.values())
            total_out = sum(line_info['counts']['out'] for line_info in line_data.values())
            total_inside = total_in - total_out

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            cv2.putText(frame, f"IN:  {total_in}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
            cv2.putText(frame, f"OUT: {total_out}", (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
            cv2.putText(frame, f"Inside: {total_inside}", (15, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        out.write(frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()  # Ensure all resources are freed

    print(f"\n✓ Temporary video file written")

    # Convert to H.264 for browser compatibility using FFmpeg
    try:
        import subprocess
        print("Converting video to H.264 format for browser playback...")

        # FFmpeg command to convert to H.264 with web-optimized settings
        cmd = [
            'ffmpeg',
            '-i', temp_output,
            '-c:v', 'libx264',          # H.264 codec
            '-preset', 'fast',           # Encoding speed
            '-crf', '23',                # Quality (lower = better, 23 is default)
            '-movflags', '+faststart',   # Enable streaming (move moov atom to beginning)
            '-pix_fmt', 'yuv420p',       # Pixel format for compatibility
            '-y',                        # Overwrite output file
            output_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

        if result.returncode == 0:
            print(f"✓ Video converted successfully to: {output_path}")
            # Remove temporary file
            if os.path.exists(temp_output):
                os.remove(temp_output)
                print(f"✓ Temporary file removed")
        else:
            print(f"Warning: FFmpeg conversion failed, using original file")
            print(f"FFmpeg error: {result.stderr}")
            # If FFmpeg fails, just rename the temp file
            if os.path.exists(temp_output):
                shutil.move(temp_output, output_path)
    except FileNotFoundError:
        print("Warning: FFmpeg not found. Using original video format.")
        print("Install FFmpeg for better browser compatibility: https://ffmpeg.org/download.html")
        # FFmpeg not installed, just rename the temp file
        if os.path.exists(temp_output):
            shutil.move(temp_output, output_path)
    except Exception as e:
        print(f"Warning: Video conversion error: {e}")
        # If conversion fails, just use the original file
        if os.path.exists(temp_output):
            shutil.move(temp_output, output_path)

    print(f"✓ Final video file: {output_path}")
    if os.path.exists(output_path):
        print(f"✓ File size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")

    # Finalize all person trackers (close any open zone visits)
    for tracker in person_trackers.values():
        tracker.finalize()

    # Get line counts from ORIGINAL WORKING LOGIC
    final_line_counts = {}
    for line_name, line_info in line_data.items():
        final_line_counts[line_name] = {
            'in': int(line_info['counts']['in']),
            'out': int(line_info['counts']['out'])
        }

    # Generate tracking data
    # Sort persons by first_seen_frame (chronological order of first appearance)
    sorted_persons = sorted(person_trackers.values(), key=lambda x: x.first_seen_frame)

    # Filter out persons with no zone visits (only include persons who entered at least one zone)
    filtered_persons = [tracker for tracker in sorted_persons if len(tracker.zone_history) > 0]

    print(f"Total persons detected: {len(person_trackers)}")
    print(f"Persons with zone activity: {len(filtered_persons)}")
    print(f"Filtered out {len(person_trackers) - len(filtered_persons)} persons with no zone visits")

    # Prepare zone metadata with types
    zone_metadata = {}
    for zone in zones:
        zone_metadata[zone.name] = {
            'type': zone.type,
            'name': zone.name
        }

    tracking_data = {
        'video_info': {
            'total_frames': total_frames,
            'fps': fps,
            'duration': format_timestamp(total_frames, fps)
        },
        'zones': zone_metadata,  # Add zone metadata
        'persons': [tracker.get_summary() for tracker in filtered_persons],
        'summary': {
            'total_persons_detected': len(filtered_persons),  # Count only persons with zone activity
            'total_persons_seen': len(person_trackers),  # Total detected (including filtered)
            'zone_stats': {name: len(ids) for name, ids in zone_ids.items()},
            'line_stats': final_line_counts
        }
    }

    # Save tracking data to JSON file
    output_name = Path(output_path).stem
    json_path = DATA_FOLDER / f'{output_name}_tracking.json'
    with open(json_path, 'w') as f:
        json.dump(tracking_data, f, indent=2)

    # Save tracking data to CSV file
    csv_path = DATA_FOLDER / f'{output_name}_tracking.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Person ID', 'First Seen', 'Last Seen', 'Total Time', 'Zone', 'Entry Time', 'Exit Time', 'Duration'])

        for person in tracking_data['persons']:
            if person['zone_visits']:
                for visit in person['zone_visits']:
                    writer.writerow([
                        person['id'],
                        person['first_seen'],
                        person['last_seen'],
                        person['total_time'],
                        visit['zone'],
                        visit['entry_time'],
                        visit['exit_time'] or 'Still in zone',
                        visit['duration'] or 'N/A'
                    ])
            else:
                writer.writerow([
                    person['id'],
                    person['first_seen'],
                    person['last_seen'],
                    person['total_time'],
                    'No zones',
                    '-',
                    '-',
                    '-'
                ])

    print("\n" + "=" * 70)
    print("VIDEO PROCESSING COMPLETE")
    print("=" * 70)
    print(f"Total Persons Detected: {len(person_trackers)}")
    for line_name, counts in final_line_counts.items():
        print(f"{line_name}: IN={counts['in']} | OUT={counts['out']}")
    print(f"\nTracking data saved:")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")
    print("=" * 70)

    return {
        'zones': {name: list(ids) for name, ids in zone_ids.items()},
        'lines': final_line_counts,
        'total_frames': total_frames,
        'tracking_data': tracking_data,
        'data_files': {
            'json': str(json_path),
            'csv': str(csv_path)
        }
    }

@app.get("/")
async def root():
    return FileResponse("templates/index.html")

@app.post("/upload")
async def upload_video(video: UploadFile = File(...)):
    if not allowed_file(video.filename):
        raise HTTPException(status_code=400, detail="Invalid file type")

    filename = video.filename
    filepath = UPLOAD_FOLDER / filename

    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    cap = cv2.VideoCapture(str(filepath))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, frame = cap.read()
    if ret:
        preview_path = STATIC_FOLDER / 'preview.jpg'
        cv2.imwrite(str(preview_path), frame)
    cap.release()

    return JSONResponse({
        'success': True,
        'filename': filename,
        'width': width,
        'height': height,
        'fps': fps,
        'frames': frame_count,
        'preview': '/static/preview.jpg'
    })

@app.post("/process")
async def process(request: ProcessRequest):
    if not request.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    input_path = UPLOAD_FOLDER / request.filename
    output_filename = f'processed_{request.filename}'
    output_path = OUTPUT_FOLDER / output_filename

    try:
        stats = process_video(str(input_path), request.zones, request.lines, str(output_path))
        return JSONResponse({
            'success': True,
            'output': output_filename,
            'stats': stats
        })
    except Exception as e:
        print(f"Error processing video: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download/{filename:path}")
async def download(filename: str, custom_name: Optional[str] = None):
    """
    Download processed video with optional custom filename

    Args:
        filename: The source filename in outputs folder
        custom_name: Optional custom name for the downloaded file (query parameter)

    Example:
        /download/processed_video.mp4
        /download/processed_video.mp4?custom_name=my_custom_video.mp4
    """
    filepath = OUTPUT_FOLDER / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Use custom name if provided, otherwise use original filename
    download_name = custom_name if custom_name else filename

    # Ensure the download name has .mp4 extension
    if not download_name.endswith('.mp4'):
        download_name += '.mp4'

    return FileResponse(filepath, media_type='video/mp4', filename=download_name)

@app.get("/get-video-url/{filename:path}")
async def get_video_url(filename: str):
    """Copy video to static folder and return a simple filename for streaming"""
    print(f"[DEBUG] get_video_url called with filename: {filename}")
    source_path = OUTPUT_FOLDER / filename

    print(f"[DEBUG] Looking for source file: {source_path}")
    print(f"[DEBUG] Source file exists: {source_path.exists()}")

    if not source_path.exists():
        print(f"[ERROR] Video file not found at: {source_path}")
        raise HTTPException(status_code=404, detail=f"Video file not found: {filename}")

    # Create a simple filename without spaces or special characters
    # Use the hash of the original filename to create a unique simple name
    import hashlib
    file_hash = hashlib.md5(filename.encode()).hexdigest()[:8]
    simple_filename = f"video_{file_hash}.mp4"

    # Copy to static folder
    dest_path = STATIC_FOLDER / simple_filename

    print(f"[DEBUG] Destination path: {dest_path}")

    # Only copy if it doesn't already exist
    if not dest_path.exists():
        import shutil
        shutil.copy2(source_path, dest_path)
        print(f"[SUCCESS] Copied video: {filename} -> {simple_filename}")
    else:
        print(f"[INFO] Video already exists in static: {simple_filename}")

    video_url = f"/static/{simple_filename}"
    print(f"[DEBUG] Returning video URL: {video_url}")

    # Return the simple filename that can be accessed via /static/
    return JSONResponse({"video_url": video_url})

@app.get("/history")
async def history_page():
    """Serve the history page"""
    return FileResponse("templates/history.html")

@app.get("/api/history")
async def get_history():
    """Get list of all processed videos with their tracking data"""
    history = []

    # Get all processed videos from outputs folder
    for video_file in OUTPUT_FOLDER.glob('processed_*.mp4'):
        video_name = video_file.name
        base_name = video_name.replace('processed_', '').rsplit('.', 1)[0]

        # Try to get tracking data
        json_path = DATA_FOLDER / f'processed_{base_name}_tracking.json'

        if json_path.exists():
            with open(json_path, 'r') as f:
                tracking_data = json.load(f)

            history.append({
                'filename': video_name,
                'original_name': f'{base_name}.mp4',
                'processed_date': video_file.stat().st_mtime,
                'total_persons': tracking_data['summary']['total_persons_detected'],
                'duration': tracking_data['video_info']['duration'],
                'zones': list(tracking_data['summary']['zone_stats'].keys()),
                'has_data': True
            })
        else:
            history.append({
                'filename': video_name,
                'original_name': f'{base_name}.mp4',
                'processed_date': video_file.stat().st_mtime,
                'has_data': False
            })

    # Sort by date (newest first)
    history.sort(key=lambda x: x['processed_date'], reverse=True)

    return JSONResponse({'videos': history})

@app.get("/dashboard/{filename:path}")
async def dashboard(filename: str):
    """Serve the dashboard page"""
    return FileResponse("templates/dashboard.html")

@app.get("/tracking-data/{filename:path}")
async def get_tracking_data(filename: str):
    """Get tracking data for a processed video"""
    # Remove 'processed_' prefix and video extension to get the base name
    base_name = filename.replace('processed_', '').rsplit('.', 1)[0]
    json_path = DATA_FOLDER / f'processed_{base_name}_tracking.json'

    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Tracking data not found")

    with open(json_path, 'r') as f:
        data = json.load(f)

    return JSONResponse(data)

@app.get("/download-csv/{filename:path}")
async def download_csv(filename: str, custom_name: Optional[str] = None):
    """
    Download tracking data as CSV with optional custom filename

    Args:
        filename: The source video filename
        custom_name: Optional custom name for the downloaded CSV file (query parameter)

    Example:
        /download-csv/processed_video.mp4
        /download-csv/processed_video.mp4?custom_name=my_tracking_data.csv
    """
    base_name = filename.replace('processed_', '').rsplit('.', 1)[0]
    csv_path = DATA_FOLDER / f'processed_{base_name}_tracking.csv'

    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="CSV file not found")

    # Use custom name if provided, otherwise use default
    download_name = custom_name if custom_name else f'{base_name}_tracking.csv'

    # Ensure the download name has .csv extension
    if not download_name.endswith('.csv'):
        download_name += '.csv'

    return FileResponse(csv_path, media_type='text/csv', filename=download_name)

@app.get("/download-json/{filename:path}")
async def download_json(filename: str, custom_name: Optional[str] = None):
    """
    Download tracking data as JSON with optional custom filename

    Args:
        filename: The source video filename
        custom_name: Optional custom name for the downloaded JSON file (query parameter)

    Example:
        /download-json/processed_video.mp4
        /download-json/processed_video.mp4?custom_name=my_tracking_data.json
    """
    base_name = filename.replace('processed_', '').rsplit('.', 1)[0]
    json_path = DATA_FOLDER / f'processed_{base_name}_tracking.json'

    if not json_path.exists():
        raise HTTPException(status_code=404, detail="JSON file not found")

    # Use custom name if provided, otherwise use default
    download_name = custom_name if custom_name else f'{base_name}_tracking.json'

    # Ensure the download name has .json extension
    if not download_name.endswith('.json'):
        download_name += '.json'

    return FileResponse(json_path, media_type='application/json', filename=download_name)

if __name__ == '__main__':
    import uvicorn
    print("\n" + "="*60)
    print("🚀 FastAPI Person Counter Application Starting...")
    print("="*60)
    print("📍 Access the application at:")
    print("   → http://localhost:8001")
    print("   → http://127.0.0.1:8001")
    print("="*60 + "\n")
    uvicorn.run(app, host='0.0.0.0', port=8001)
