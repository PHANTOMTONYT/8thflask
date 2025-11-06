# Person Counter - Zone & Line Detection

A FastAPI-based video analytics application using YOLO11 for person detection and tracking with zone detection and line counting capabilities.

## Features

- **Person Detection & Tracking**: Uses YOLO11n with ByteTrack for accurate person detection and tracking
- **Zone Detection**: 
  - Customer Zones (full body detection)
  - Staff Zones (centroid-based detection)
- **Line Counting**: Bidirectional people counting (IN/OUT)
- **Real-time Processing**: Process videos with visual feedback
- **Web Interface**: User-friendly interface for drawing zones and counting lines

## Project Structure

```
8thproblem/
├── venv/                  # Virtual environment
├── uploads/               # Uploaded videos
├── outputs/               # Processed videos
├── static/                # Static files (preview images)
├── templates/             # HTML templates
│   └── index.html
├── app.py                 # FastAPI application
├── requirements.txt       # Python dependencies
├── start.bat             # Windows startup script
├── start.sh              # Linux/Mac startup script
└── README.md             # This file
```

## Installation

### Prerequisites

- Python 3.12+ (tested with 3.12.7)
- Git (optional, for cloning)

### Setup

1. **Clone or navigate to the project directory**
   ```bash
   cd path/to/8thproblem
   ```

2. **The virtual environment is already created. Activate it:**

   **Windows:**
   ```cmd
   venv\Scripts\activate
   ```

   **Linux/Mac:**
   ```bash
   source venv/bin/activate
   ```

3. **All dependencies are already installed!**
   - FastAPI 0.115.6
   - Uvicorn 0.34.0
   - OpenCV 4.11.0.86
   - Ultralytics 8.3.63 (YOLO11)
   - Supervision 0.26.1
   - PyTorch 2.9.0
   - And more...

## Running the Application

### Option 1: Using Startup Scripts (Recommended)

**Windows:**
```cmd
start.bat
```

**Linux/Mac:**
```bash
./start.sh
```

### Option 2: Manual Start

```bash
# Activate virtual environment first
venv\Scripts\activate       # Windows
# or
source venv/bin/activate    # Linux/Mac

# Run the application
python app.py
```

### Option 3: Using Uvicorn Directly

```bash
uvicorn app:app --host 0.0.0.0 --port 8001 --reload
```

## Access the Application

Once started, open your browser and navigate to:
```
http://localhost:8001
```

## Usage

1. **Upload Video**: Click "Choose Video File" and select an MP4, AVI, MOV, or MKV file
2. **Draw Zones** (optional):
   - Select zone type (Staff/Customer)
   - Enter zone name
   - Click "Start Drawing Zone"
   - Click on the video preview to add points (minimum 3)
   - Right-click or click "Finish Polygon" to complete
3. **Draw Counting Lines** (optional):
   - Enter line name
   - Click "Add Counting Line"
   - Click start point, then end point on the video
4. **Process Video**: Click "Process Video" to start analysis
5. **Download**: The processed video will download automatically

## Zone Types

### Customer Zone (Bounding Box Overlap Detection)
- Uses **configurable overlap threshold** (default: 20%)
- Counts a person when at least 20% of their bounding box is inside the zone
- More accurate for customer tracking - avoids false positives from people passing by
- Shows person count
- **To change threshold**: Edit `CUSTOMER_ZONE_OVERLAP_THRESHOLD` in `app.py` (line 45)
  - Range: 0.0 to 1.0 (0% to 100%)
  - Example: `0.20` = 20%, `0.50` = 50%

### Staff Zone (Centroid Detection)
- Detects only when a person's center point is within the zone
- More precise for staff-only areas
- Shows ACTIVE/NOT ACTIVE status

## Line Counting

- **IN**: Counts people crossing from one side to the other
- **OUT**: Counts people crossing in the opposite direction
- **Inside**: Real-time count (IN - OUT)

## API Endpoints

- `GET /`: Main web interface
- `POST /upload`: Upload video file
- `POST /process`: Process video with zones and lines
- `GET /download/{filename}`: Download processed video
- `GET /static/{filename}`: Access static files

## Technical Details

### Technologies Used

- **Backend**: FastAPI (Python web framework)
- **ML Model**: YOLO11n (Ultralytics)
- **Tracking**: ByteTrack algorithm
- **Computer Vision**: OpenCV, Supervision
- **Deep Learning**: PyTorch

### Video Processing

- Supports formats: MP4, AVI, MOV, MKV
- Maximum file size: 500MB
- Processes at original video FPS
- Outputs in MP4V codec

### Detection Features

- Confidence threshold: 0.4
- IoU threshold: 0.5
- Person class only (COCO class 0)
- Tracking trails (last 30 frames)
- Real-time frame-by-frame processing

## Troubleshooting

### Common Issues

1. **Module not found errors**
   - Make sure virtual environment is activated
   - Reinstall dependencies: `pip install -r requirements.txt`

2. **Video upload fails**
   - Check file size (must be < 500MB)
   - Ensure supported format (MP4, AVI, MOV, MKV)

3. **Processing takes too long**
   - Large videos take time to process
   - Consider using shorter clips for testing

4. **Port 8001 already in use**
   - Change port in app.py (last line): `uvicorn.run(app, host='0.0.0.0', port=8002)`

## Development

### Project Migration from Flask

This project was migrated from Flask to FastAPI to take advantage of:
- Better performance with async/await support
- Automatic API documentation (Swagger UI)
- Built-in validation with Pydantic
- Modern Python type hints

### Differences from Flask Version

- Uses FastAPI instead of Flask
- Port changed from 5000 to 8001
- Pydantic models for request/response validation
- Async file handling with aiofiles
- Better error handling with HTTPException

## License

This project uses:
- YOLO11 (AGPL-3.0 license)
- FastAPI (MIT license)
- Other open-source libraries (see requirements.txt)

## Credits

- YOLO11 by Ultralytics
- Supervision by Roboflow
- FastAPI by Sebastián Ramírez

## Support

For issues or questions, please check:
1. This README file
2. The inline code documentation
3. FastAPI documentation: https://fastapi.tiangolo.com/
4. Ultralytics YOLO documentation: https://docs.ultralytics.com/

---

**Note**: This application requires a GPU for optimal performance, though it will run on CPU (slower).
