# System Architecture & Algorithms Documentation

Complete technical documentation of the Person Tracking & Analytics System's architecture, algorithms, and tracking mechanisms.

---

## 📑 Table of Contents

1. [System Architecture Overview](#system-architecture-overview)
2. [Detection & Tracking Pipeline](#detection--tracking-pipeline)
3. [Zone Detection Algorithms](#zone-detection-algorithms)
4. [Line Counting Algorithm](#line-counting-algorithm)
5. [Person Tracking System](#person-tracking-system)
6. [ByteTrack/BoTSORT Configuration](#bytetrackbotsort-configuration)
7. [Data Flow & Storage](#data-flow--storage)

---

## 🏗️ System Architecture Overview

### High-Level Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      CLIENT (Browser)                         │
│  ┌────────────┐  ┌────────────┐  ┌───────────────────────┐  │
│  │   Upload   │  │  History   │  │     Dashboard         │  │
│  │    Page    │  │    Page    │  │   (Zone Analytics)    │  │
│  └─────┬──────┘  └──────┬─────┘  └──────────┬────────────┘  │
└────────┼────────────────┼───────────────────┼────────────────┘
         │                │                   │
         │  HTTP/JSON     │                   │
         ▼                ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│                    FASTAPI SERVER                             │
│  ┌──────────────────────────────────────────────────────┐    │
│  │              API Endpoints                            │    │
│  │  /upload  /process  /tracking-data  /dashboard       │    │
│  └────────────────┬──────────────────────────────────────┘   │
│                   │                                           │
│  ┌────────────────▼──────────────────────────────────────┐   │
│  │           Video Processing Engine                      │   │
│  │  ┌───────────┐  ┌──────────┐  ┌─────────────────┐    │   │
│  │  │   YOLO11  │→ │ByteTrack/│→ │  Zone & Line    │    │   │
│  │  │ Detection │  │ BoTSORT  │  │    Analysis     │    │   │
│  │  └───────────┘  └──────────┘  └─────────────────┘    │   │
│  └────────────────┬──────────────────────────────────────┘   │
│                   │                                           │
│  ┌────────────────▼──────────────────────────────────────┐   │
│  │          Person Tracking System                        │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │   │
│  │  │PersonTracker │  │ ID Mapping   │  │Zone/Line   │  │   │
│  │  │   Objects    │  │   System     │  │  Tracking  │  │   │
│  │  └──────────────┘  └──────────────┘  └────────────┘  │   │
│  └────────────────┬──────────────────────────────────────┘   │
└───────────────────┼──────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────────┐
│                    DATA STORAGE                               │
│  ┌────────────┐  ┌────────────┐  ┌─────────────────────┐    │
│  │  uploads/  │  │  outputs/  │  │      data/          │    │
│  │ (Original) │  │(Processed) │  │ (JSON/CSV Reports)  │    │
│  └────────────┘  └────────────┘  └─────────────────────┘    │
└──────────────────────────────────────────────────────────────┘
```

### Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Frontend** | HTML5/CSS3/JavaScript | User Interface |
| **Visualization** | Chart.js | Analytics Charts |
| **Backend** | FastAPI (Python 3.8+) | Web Framework |
| **Object Detection** | YOLO11n (Ultralytics) | Person Detection |
| **Tracking** | BoTSORT/ByteTrack | Multi-Object Tracking |
| **CV Library** | OpenCV 4.x | Video Processing |
| **Annotation** | Supervision | Visual Overlays |
| **Deep Learning** | PyTorch | ML Framework |

---

## 🔍 Detection & Tracking Pipeline

### Frame-by-Frame Processing Loop

```python
while True:
    ret, frame = cap.read()  # Read next frame
    if not ret: break

    # ┌─────────────────────────────────────────┐
    # │ STEP 1: YOLO Detection                  │
    # └─────────────────────────────────────────┘
    results = model.track(
        frame,
        persist=True,
        conf=0.4,          # Confidence threshold
        iou=0.5,           # IoU for NMS
        classes=[0],       # Person only
        tracker="botsort.yaml"
    )

    # ┌─────────────────────────────────────────┐
    # │ STEP 2: Convert to Supervision Format   │
    # └─────────────────────────────────────────┘
    detections = sv.Detections.from_ultralytics(results[0])

    # ┌─────────────────────────────────────────┐
    # │ STEP 3: ID Mapping (ByteTrack → Sequential) │
    # └─────────────────────────────────────────┘
    for i in range(len(detections)):
        bytetrack_id = int(detections.tracker_id[i])
        if bytetrack_id not in id_mapping:
            id_mapping[bytetrack_id] = next_sequential_id
            next_sequential_id += 1
        sequential_id = id_mapping[bytetrack_id]

    # ┌─────────────────────────────────────────┐
    # │ STEP 4: Zone Detection                  │
    # └─────────────────────────────────────────┘
    for zone in zones:
        if zone.type == 'staff':
            # Centroid-based detection
            check_centroid_in_polygon()
        else:
            # Bounding box overlap detection
            calculate_bbox_overlap()

    # ┌─────────────────────────────────────────┐
    # │ STEP 5: Zone Entry/Exit Tracking        │
    # └─────────────────────────────────────────┘
    for zone_name, current_ids in zone_ids.items():
        for tracker_id in person_trackers.keys():
            was_in_zone = zone_name in previous_zone_assignments[tracker_id]
            is_in_zone = tracker_id in current_ids

            if is_in_zone and not was_in_zone:
                person_trackers[tracker_id].enter_zone(zone_name, frame_count)
            elif was_in_zone and not is_in_zone:
                person_trackers[tracker_id].exit_zone(zone_name, frame_count)

    # ┌─────────────────────────────────────────┐
    # │ STEP 6: Line Crossing Detection         │
    # └─────────────────────────────────────────┘
    for line_name, line_info in line_data.items():
        direction = check_line_crossing(
            tracker_id, centroid,
            line_info['start'], line_info['end'],
            line_info['track_history'],
            line_info['track_counted'],
            line_info['counts']
        )

    # ┌─────────────────────────────────────────┐
    # │ STEP 7: Visual Annotations              │
    # └─────────────────────────────────────────┘
    # Draw bounding boxes, labels, zones, lines, trails

    # ┌─────────────────────────────────────────┐
    # │ STEP 8: Write to Output Video           │
    # └─────────────────────────────────────────┘
    out.write(frame)
```

### Detection Parameters Explained

```python
# YOLO11 Detection Parameters
conf=0.4        # Confidence Threshold
                # • Higher (0.6-0.9): Fewer false positives, may miss some people
                # • Lower (0.2-0.4): More detections, more false positives
                # • Default 0.4: Good balance for most scenarios

iou=0.5         # Intersection over Union for Non-Maximum Suppression
                # • Higher (0.6-0.8): Keep more overlapping boxes
                # • Lower (0.3-0.5): Aggressive duplicate removal
                # • Default 0.5: Standard value

classes=[0]     # Only detect class 0 (person) from COCO dataset
                # COCO classes: 0=person, 1=bicycle, 2=car, etc.

persist=True    # Maintain tracking across frames
                # Critical for ID consistency

tracker="botsort.yaml"  # Tracking algorithm
                        # • botsort: Better ID persistence, fewer ID switches
                        # • bytetrack: Faster, but more ID switches
```

---

## 🎯 Zone Detection Algorithms

### Algorithm 1: Staff Zone (Centroid-Based)

**Mathematical Foundation**: Ray Casting (Point-in-Polygon)

**Core Algorithm**:

```python
def point_in_polygon(point, polygon):
    """
    Ray Casting Algorithm for Point-in-Polygon Test

    Theory:
    ------
    Cast a horizontal ray from the point to infinity.
    Count intersections with polygon edges.
    - ODD intersections → point is INSIDE
    - EVEN intersections → point is OUTSIDE

    Time Complexity: O(n) where n = number of polygon vertices
    Space Complexity: O(1)
    """
    x, y = point
    n = len(polygon)
    inside = False

    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]

        # Check if ray intersects this edge
        if y > min(p1y, p2y):              # Point is above lower vertex
            if y <= max(p1y, p2y):         # Point is below upper vertex
                if x <= max(p1x, p2x):     # Point is left of rightmost vertex
                    if p1y != p2y:         # Edge is not horizontal
                        # Calculate x-coordinate of intersection
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x

                    # Toggle inside/outside if ray crosses edge
                    if p1x == p2x or x <= xinters:
                        inside = not inside

        p1x, p1y = p2x, p2y

    return inside
```

**Visual Example**:

```
Polygon:        Centroid Test:
   A────B          Point P
   │    │           │
   │    │           ▼
   D────C         A────B    Ray →→→→→→∞
                  │ P  │    (intersections: 2 = EVEN = OUTSIDE)
Case 1:           │    │
Point OUTSIDE     D────C

                  A────B
                  │    │    Ray
                  │  P │    →→→→→→∞
Case 2:           │    │    (intersections: 1 = ODD = INSIDE)
Point INSIDE      D────C
```

**Implementation in System**:

```python
# For each person detection
for idx in range(len(detections)):
    x1, y1, x2, y2 = detections.xyxy[idx]

    # Calculate centroid
    centroid_x = (x1 + x2) // 2
    centroid_y = (y1 + y2) // 2
    centroid = (centroid_x, centroid_y)

    # Convert zone points to pixel coordinates
    polygon_points = [[int(p.x * width), int(p.y * height)]
                     for p in zone.points]

    # Test if centroid is in zone
    if point_in_polygon(centroid, polygon_points):
        bytetrack_id = int(detections.tracker_id[idx])
        tracker_id = id_mapping.get(bytetrack_id, bytetrack_id)
        zone_ids[zone_name].add(tracker_id)
```

**Characteristics**:

| Aspect | Value |
|--------|-------|
| Sensitivity | HIGH - Triggers on any part entering |
| Computation | O(n) per detection, very fast |
| Accuracy | Precise center-point detection |
| Use Case | Staff presence monitoring |
| Output | ACTIVE / NOT ACTIVE |

---

### Algorithm 2: Customer/Queue Zone (Overlap-Based)

**Mathematical Foundation**: Grid Sampling + Point-in-Polygon

**Core Algorithm**:

```python
def calculate_bbox_zone_overlap(bbox, zone_polygon):
    """
    Calculate percentage of bounding box overlapping with polygon zone

    Method:
    -------
    1. Create a uniform grid of sample points within the bbox
    2. Test each point for polygon inclusion
    3. Calculate percentage of points inside polygon

    Parameters:
    -----------
    bbox : tuple (x1, y1, x2, y2)
        Bounding box coordinates
    zone_polygon : list of (x, y) tuples
        Polygon vertices

    Returns:
    --------
    float : Overlap percentage (0.0 to 1.0)

    Time Complexity: O(samples² × n) where n = polygon vertices
    Space Complexity: O(1)
    """
    x1, y1, x2, y2 = bbox
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    bbox_area = bbox_width * bbox_height

    if bbox_area == 0:
        return 0.0

    # Grid configuration
    sample_points = 50  # 50×50 = 2500 sample points
    inside_count = 0
    total_samples = 0

    # Sample uniform grid within bounding box
    for i in range(sample_points):
        for j in range(sample_points):
            # Calculate sample point coordinates
            px = x1 + (bbox_width * i / (sample_points - 1))
            py = y1 + (bbox_height * j / (sample_points - 1))
            total_samples += 1

            # Test if point is inside polygon
            if point_in_polygon((px, py), zone_polygon):
                inside_count += 1

    # Calculate overlap percentage
    overlap_percentage = inside_count / total_samples
    return overlap_percentage
```

**Visual Representation**:

```
Bounding Box with Grid Sampling:

┌─────────────────────┐  ← Person's bounding box
│ · · · · · · · · · · │  ← Sample points (50×50 grid)
│ · · · · · · · · · · │
│ · · · · ┌──────────┐│  ← Zone polygon boundary
│ · · · · │● ● ● ● ● ││
│ · · · · │● ● ● ● ● ││  ● = Point inside zone
│ · · · · │● ● ● ● ● ││  · = Point outside zone
│ · · · · └──────────┘│
│ · · · · · · · · · · │
└─────────────────────┘

Calculation:
- Total points: 2500
- Points inside zone: 500
- Overlap: 500/2500 = 20%
- Threshold: 20%
- Result: Person IS in zone ✓
```

**Implementation in System**:

```python
# Configuration
CUSTOMER_ZONE_OVERLAP_THRESHOLD = 0.20  # 20% overlap required

# For each person detection
for idx in range(len(detections)):
    x1, y1, x2, y2 = detections.xyxy[idx].astype(int)
    bbox = (x1, y1, x2, y2)

    # Convert zone points to pixel coordinates
    polygon_points = [[int(p.x * width), int(p.y * height)]
                     for p in zone.points]

    # Calculate overlap percentage
    overlap_percentage = calculate_bbox_zone_overlap(bbox, polygon_points)

    # Check if overlap exceeds threshold
    if overlap_percentage >= CUSTOMER_ZONE_OVERLAP_THRESHOLD:
        bytetrack_id = int(detections.tracker_id[idx])
        tracker_id = id_mapping.get(bytetrack_id, bytetrack_id)
        zone_ids[zone_name].add(tracker_id)
```

**Threshold Tuning Guide**:

| Threshold | Behavior | Use Case |
|-----------|----------|----------|
| **0.05 (5%)** | Very sensitive, counts partial overlap | High traffic areas |
| **0.10 (10%)** | Moderate sensitivity | General purpose |
| **0.20 (20%)** | **Default**, balanced filtering | Queue monitoring |
| **0.30 (30%)** | Strict, person must be well inside | Restricted zones |
| **0.50 (50%)** | Very strict, most of person must be inside | Precise counting |

**Characteristics**:

| Aspect | Value |
|--------|-------|
| Sensitivity | MODERATE - Configurable threshold |
| Computation | O(2500×n) per detection, slower |
| Accuracy | High - full body consideration |
| Use Case | Queue counting, occupancy |
| Output | Count of people (0, 1, 2, ...) |

---

### Zone Detection Comparison

```
Scenario: Person approaching zone

STAFF ZONE (Centroid):
Frame 1: ●        |        NOT ACTIVE (centroid outside)
Frame 2:  ●       |        NOT ACTIVE
Frame 3:   ●      |        NOT ACTIVE
Frame 4:    ●─────|        ACTIVE! (centroid crosses boundary)
Frame 5:     ●    |        ACTIVE

CUSTOMER ZONE (Overlap):
Frame 1: ●        |        0 people (0% overlap)
Frame 2:  ●       |        0 people (5% overlap, < 20%)
Frame 3:   ●──────|        0 people (15% overlap, < 20%)
Frame 4:    ●─────|        1 person! (25% overlap, >= 20%)
Frame 5:     ●    |        1 person (60% overlap)
```

---

## 📏 Line Counting Algorithm

### Mathematical Foundation

**Cross Product for Side Detection + Distance Calculation**

### Algorithm Components

#### 1. Which Side of Line?

```python
def which_side_of_line(point, line_start, line_end):
    """
    Determine which side of a line a point is on using cross product

    Mathematical Basis:
    ------------------
    For line from (x1,y1) to (x2,y2) and point (x0,y0):

    Cross Product = (x2-x1)(y0-y1) - (y2-y1)(x0-x1)

    Result interpretation:
    • Positive (+) → Point is on LEFT side
    • Negative (-) → Point is on RIGHT side
    • Zero (0) → Point is ON the line

    Returns:
    --------
    float : Positive = left, Negative = right, 0 = on line
    """
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end

    # Calculate cross product
    cross_product = ((x2 - x1) * (y0 - y1) - (y2 - y1) * (x0 - x1))

    return cross_product
```

**Visual Example**:

```
        LEFT SIDE (+)
             ↑
             │
    (x1,y1)  │  (x2,y2)
       ●─────┼─────●
             │
             ↓
        RIGHT SIDE (-)

Point A (above line):  cross_product > 0  →  LEFT
Point B (below line):  cross_product < 0  →  RIGHT
```

#### 2. Distance to Line

```python
def point_to_line_distance(point, line_start, line_end):
    """
    Calculate perpendicular distance from point to line

    Formula:
    --------
    For line ax + by + c = 0 and point (x0, y0):

    distance = |ax0 + by0 + c| / √(a² + b²)

    Derived from:
    Line through (x1,y1) and (x2,y2):
    (y2-y1)x - (x2-x1)y + (x2y1 - y2x1) = 0

    Returns:
    --------
    float : Perpendicular distance in pixels
    """
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end

    # Calculate numerator: |ax0 + by0 + c|
    numerator = abs(
        (y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1
    )

    # Calculate denominator: √(a² + b²)
    denominator = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)

    if denominator == 0:
        return 0

    return numerator / denominator
```

#### 3. Complete Crossing Detection

```python
def check_line_crossing(track_id, new_centroid, line_start, line_end,
                        track_history, track_counted, line_counts,
                        line_offset=15):
    """
    Detect if a person crossed the counting line

    Algorithm:
    ----------
    1. Check if person already counted (prevent double-counting)
    2. Store centroid position history
    3. Calculate which side person was on (old vs new)
    4. Detect side change (crossing)
    5. Verify proximity to line (not far away)
    6. Determine direction (IN/OUT)
    7. Update counts

    Parameters:
    -----------
    track_id : int
        Person's tracking ID
    new_centroid : tuple (x, y)
        Current centroid position
    line_start : tuple (x, y)
        Line start point
    line_end : tuple (x, y)
        Line end point
    track_history : dict
        {track_id: last_centroid}
    track_counted : dict
        {track_id: bool} - Already counted?
    line_counts : dict
        {'in': count, 'out': count}
    line_offset : int
        Maximum distance to line for valid crossing (pixels)

    Returns:
    --------
    str or None : 'in', 'out', or None
    """
    # Step 1: Check if already counted
    if track_counted.get(track_id, False):
        return None

    # Step 2: Initialize history if first time
    if track_id not in track_history:
        track_history[track_id] = new_centroid
        return None

    # Step 3: Get previous position
    old_centroid = track_history[track_id]

    # Step 4: Calculate sides
    old_side = which_side_of_line(old_centroid, line_start, line_end)
    new_side = which_side_of_line(new_centroid, line_start, line_end)

    # Step 5: Update position
    track_history[track_id] = new_centroid

    # Step 6: Detect crossing (opposite signs = crossing)
    if old_side * new_side < 0:
        # Step 7: Verify proximity to line
        dist = point_to_line_distance(new_centroid, line_start, line_end)

        if dist < line_offset * 3:  # Within 45 pixels
            # Step 8: Determine direction
            if old_side > 0 and new_side < 0:
                # Crossed from LEFT to RIGHT
                line_counts['in'] += 1
                track_counted[track_id] = True
                print(f"✓ Person IN  [ID: {track_id}] - Total IN: {line_counts['in']}")
                return 'in'

            elif old_side < 0 and new_side > 0:
                # Crossed from RIGHT to LEFT
                line_counts['out'] += 1
                track_counted[track_id] = True
                print(f"✓ Person OUT [ID: {track_id}] - Total OUT: {line_counts['out']}")
                return 'out'

    return None
```

### State Machine Diagram

```
┌────────────────┐
│ Person Appears │
└───────┬────────┘
        │
        ▼
┌────────────────┐     First detection
│  Track History │ ←── Store initial position
│   Initialized  │
└───────┬────────┘
        │
        ▼
    ┌───────────────────┐
    │   Frame Update    │
    └────────┬──────────┘
             │
             ▼
    ┌────────────────────┐
    │ Calculate Old Side │
    │ Calculate New Side │
    └────────┬───────────┘
             │
             ▼
       ┌─────────┐
       │ Sides   │
       │ Same?   │
       └────┬────┘
            │
        Yes │  No
            │  │
            │  ▼
            │ ┌──────────────┐
            │ │ Side Changed │ ← Potential crossing
            │ └──────┬───────┘
            │        │
            │        ▼
            │ ┌───────────────┐
            │ │  Check        │
            │ │  Distance     │
            │ └──────┬────────┘
            │        │
            │   < 45 px?
            │        │
            │    Yes │  No
            │        │  │
            │        ▼  ▼
            │  ┌──────────┐  ┌──────────┐
            │  │  COUNT!  │  │  Ignore  │
            │  └────┬─────┘  └──────────┘
            │       │
            │       ▼
            │  ┌────────────────┐
            │  │ Mark Counted   │
            │  │ (Prevent Redo) │
            │  └────────────────┘
            │
            ▼
    ┌────────────────┐
    │  Next Frame    │
    └────────────────┘
```

### Example Scenario

```
Counting Line:  ─────────────  (Horizontal line at y=500)

Person's Journey (Frame by Frame):

Frame 1:  y=400  ●        Side: +100  (LEFT/ABOVE)
Frame 2:  y=450  ●        Side: +50   (LEFT/ABOVE)
Frame 3:  y=480  ●        Side: +20   (LEFT/ABOVE)
Frame 4:  y=505  ●        Side: -5    (RIGHT/BELOW) ← CROSSING!
                          Distance: 5px < 45px ✓
                          Direction: + → - = IN
                          Count IN++

Frame 5:  y=550  ●        Side: -50   (Already counted, ignored)
```

### Why 45-pixel Distance Threshold?

```python
line_offset = 15  # Base offset
max_distance = line_offset * 3  # 45 pixels

# Rationale:
# - Too small (10px): Miss people moving fast
# - Too large (100px): Count people far from line
# - 45px: Good balance for 1080p video
```

---

## 👤 Person Tracking System

### PersonTracker Class Architecture

```python
class PersonTracker:
    """
    Comprehensive tracking of individual person throughout video

    Responsibilities:
    ----------------
    1. Timestamp Management: Track first/last appearance
    2. Zone Tracking: Record all zone visits with duration
    3. Line Crossing: Log all crossing events
    4. Data Aggregation: Generate summary statistics
    """

    def __init__(self, person_id: int, first_seen_frame: int, fps: float):
        # Identity
        self.id = person_id                    # Sequential ID (1, 2, 3...)

        # Time tracking
        self.first_seen_frame = first_seen_frame
        self.last_seen_frame = first_seen_frame
        self.fps = fps

        # Zone tracking
        self.zone_history = []                 # List of zone visit records
        self.current_zones = set()             # Currently active zones

        # Line tracking
        self.line_crossings = []               # List of crossing events
```

### Zone Entry/Exit State Machine

```python
# State Variables per Person
previous_zone_assignments = {
    1: {'Checkout Queue'},           # Person 1 is in Checkout Queue
    2: {'Staff Area', 'Break Room'}, # Person 2 is in both zones
    3: set()                         # Person 3 is in no zones
}

# Zone Detection per Frame
zone_ids = {
    'Checkout Queue': {1, 4},        # Persons 1 and 4 detected
    'Staff Area': {2},               # Person 2 detected
    'Break Room': {2}                # Person 2 detected
}

# State Transitions
for zone_name, current_ids in zone_ids.items():
    for tracker_id in person_trackers.keys():
        was_in_zone = zone_name in previous_zone_assignments.get(tracker_id, set())
        is_in_zone = tracker_id in current_ids

        # Detect state changes
        if is_in_zone and not was_in_zone:
            # ENTRY: Person just entered zone
            person_trackers[tracker_id].enter_zone(zone_name, frame_count)

        elif was_in_zone and not is_in_zone:
            # EXIT: Person just left zone
            person_trackers[tracker_id].exit_zone(zone_name, frame_count)
```

### Data Structures

#### Zone Visit Record

```python
{
    'zone': 'Checkout Queue',
    'entry_frame': 450,
    'entry_time': '00:15',       # MM:SS format
    'exit_frame': 750,           # None if still in zone
    'exit_time': '00:25',        # None if still in zone
    'duration': '00:10'          # MM:SS, None if still in zone
}
```

#### Line Crossing Record

```python
{
    'line': 'Entrance',
    'direction': 'in',           # 'in' or 'out'
    'frame': 300,
    'time': '00:10'              # MM:SS format
}
```

#### Person Summary

```python
{
    'id': 1,
    'first_seen': '00:05',
    'last_seen': '00:45',
    'total_time': '00:40',
    'zone_visits': [...],        # List of zone visit records
    'line_crossings': [...],     # List of crossing records
    'total_zone_visits': 3,
    'total_line_crossings': 2
}
```

---

## 🔄 ByteTrack/BoTSORT Configuration

### Current Configuration

```python
# In app.py, line 338-346
results = model.track(
    frame,
    persist=True,              # Maintain tracks across frames
    conf=0.4,                  # Confidence threshold (40%)
    iou=0.5,                   # IoU for NMS (50%)
    classes=[0],               # Person class only
    verbose=False,             # Suppress output
    tracker="botsort.yaml"     # BoTSORT tracker
)
```

### Tracker Comparison

| Feature | ByteTrack | BoTSORT |
|---------|-----------|---------|
| **Speed** | Faster | Slightly slower |
| **ID Stability** | Good | Better |
| **Occlusion Handling** | Moderate | Better |
| **Re-ID After Lost** | Moderate | Better |
| **Crowded Scenes** | Good | Better |
| **Recommended For** | Fast processing | Accuracy priority |

### Optimization for Better Detection

To detect more people, adjust these parameters:

```python
# Option 1: Lower confidence threshold (detect more)
conf=0.25    # Instead of 0.4 (will detect more but may have false positives)

# Option 2: Adjust IoU (affect duplicate removal)
iou=0.45     # Instead of 0.5 (less aggressive NMS)

# Option 3: Use ByteTrack for speed
tracker="bytetrack.yaml"  # Faster but less stable IDs

# Option 4: Adjust track buffer (keep lost tracks longer)
# This requires creating custom tracker YAML file
track_buffer=30  # Frames to wait before removing lost track
```

### Custom Tracker Configuration

Create `custom_tracker.yaml`:

```yaml
# BoTSORT Configuration
tracker_type: botsort

# Detection thresholds
track_high_thresh: 0.5  # High confidence threshold
track_low_thresh: 0.1   # Low confidence for recovery
new_track_thresh: 0.6   # New track creation threshold

# Tracking parameters
track_buffer: 30        # Frames before removing lost tracks
match_thresh: 0.8       # Matching threshold
proximity_thresh: 0.5   # Spatial proximity threshold
appearance_thresh: 0.25 # Visual similarity threshold

# Re-identification
with_reid: true         # Enable ReID model
```

Then use it:

```python
results = model.track(
    frame,
    persist=True,
    conf=0.3,
    iou=0.45,
    classes=[0],
    tracker="custom_tracker.yaml"
)
```

---

## 💾 Data Flow & Storage

### Complete Data Pipeline

```
┌──────────────┐
│ Video Upload │
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│ Extract Preview  │ → static/preview.jpg
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ User Defines:    │
│ • Zones          │
│ • Lines          │
└──────┬───────────┘
       │
       ▼
┌──────────────────────────┐
│ Video Processing Loop    │
├──────────────────────────┤
│ Frame 1 → Detect/Track   │
│ Frame 2 → Detect/Track   │
│ ...                      │
│ Frame N → Detect/Track   │
└──────┬───────────────────┘
       │
       ▼
┌──────────────────────────┐
│ PersonTracker Objects    │
│ (In-Memory State)        │
├──────────────────────────┤
│ Person 1: {...}          │
│ Person 2: {...}          │
│ Person 3: {...}          │
└──────┬───────────────────┘
       │
       ▼
┌──────────────────────────┐
│ Finalize All Trackers    │
│ (Close Open Zones)       │
└──────┬───────────────────┘
       │
       ├──► outputs/processed_video.mp4 (Annotated video)
       │
       ├──► data/processed_video_tracking.json (Full data)
       │
       └──► data/processed_video_tracking.csv (Spreadsheet)
```

### JSON Data Structure

```json
{
  "video_info": {
    "total_frames": 1500,
    "fps": 30,
    "duration": "00:50"
  },
  "zones": {
    "Staff Area": {
      "type": "staff",
      "name": "Staff Area"
    },
    "Checkout Queue": {
      "type": "customer",
      "name": "Checkout Queue"
    }
  },
  "persons": [
    {
      "id": 1,
      "first_seen": "00:05",
      "last_seen": "00:45",
      "total_time": "00:40",
      "zone_visits": [
        {
          "zone": "Checkout Queue",
          "entry_time": "00:10",
          "exit_time": "00:20",
          "duration": "00:10"
        }
      ],
      "line_crossings": [
        {
          "line": "Entrance",
          "direction": "in",
          "time": "00:05"
        }
      ],
      "total_zone_visits": 1,
      "total_line_crossings": 1
    }
  ],
  "summary": {
    "total_persons_detected": 5,
    "total_persons_seen": 8,
    "zone_stats": {
      "Staff Area": 1,
      "Checkout Queue": 0
    },
    "line_stats": {
      "Entrance": {
        "in": 3,
        "out": 2
      }
    }
  }
}
```

---

## 🎯 Performance Considerations

### Processing Speed

| Video Resolution | FPS | Approx. Processing Speed |
|-----------------|-----|--------------------------|
| 720p (1280×720) | 30 | ~15-20 FPS (real-time) |
| 1080p (1920×1080) | 30 | ~8-12 FPS (slower) |
| 4K (3840×2160) | 30 | ~2-4 FPS (very slow) |

### Optimization Tips

1. **Use Smaller YOLO Model**:
   - yolo11n: Fastest, least accurate
   - yolo11s: Balanced
   - yolo11m: Better accuracy, slower

2. **Reduce Frame Processing**:
   ```python
   # Process every Nth frame
   if frame_count % 2 == 0:  # Process every 2nd frame
       results = model.track(...)
   ```

3. **Lower Resolution**:
   ```python
   # Resize frame before processing
   frame_resized = cv2.resize(frame, (960, 540))
   results = model.track(frame_resized, ...)
   ```

4. **GPU Acceleration**:
   ```python
   # Automatic if PyTorch detects CUDA
   # Check with: torch.cuda.is_available()
   ```

---

## 📚 References

- **YOLO11**: [Ultralytics Documentation](https://docs.ultralytics.com/)
- **ByteTrack**: [Paper](https://arxiv.org/abs/2110.06864)
- **BoTSORT**: [Paper](https://arxiv.org/abs/2206.14651)
- **Supervision**: [Documentation](https://supervision.roboflow.com/)

---

**Last Updated**: 2025
**Version**: 1.0
