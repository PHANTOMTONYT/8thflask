# Installing FFmpeg for Video Playback

## Why FFmpeg is Needed

FFmpeg is required to convert processed videos to H.264 format for optimal browser compatibility. Without FFmpeg, videos may not play properly in the dashboard.

## Installation Instructions

### Windows

**Option 1: Using Chocolatey (Recommended)**
```bash
choco install ffmpeg
```

**Option 2: Manual Installation**
1. Download FFmpeg from: https://www.gyan.dev/ffmpeg/builds/
2. Download the "ffmpeg-release-essentials.zip" file
3. Extract the ZIP file to a location (e.g., `C:\ffmpeg`)
4. Add FFmpeg to your system PATH:
   - Right-click "This PC" → Properties
   - Click "Advanced system settings"
   - Click "Environment Variables"
   - Under "System variables", find and select "Path"
   - Click "Edit" → "New"
   - Add the path to the `bin` folder (e.g., `C:\ffmpeg\bin`)
   - Click OK on all windows
5. Restart your terminal/command prompt
6. Verify installation: `ffmpeg -version`

### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install ffmpeg
```

### macOS
```bash
brew install ffmpeg
```

## Verifying Installation

After installation, open a new terminal and run:
```bash
ffmpeg -version
```

You should see the FFmpeg version information.

## What Happens Without FFmpeg?

- Videos will still be created using the `mp4v` codec
- Videos may not play in some browsers (especially Safari and older Chrome versions)
- The "moov atom" error may occur, preventing video playback
- You can still download videos, but playback in the dashboard may not work

## After Installing FFmpeg

1. Restart your FastAPI server
2. Process a new video
3. The video will automatically be converted to H.264 format with browser-optimized settings
4. Videos will have the `+faststart` flag for better streaming performance

## Troubleshooting

**Issue: "ffmpeg: command not found"**
- Make sure FFmpeg is in your system PATH
- On Windows, restart your terminal after adding to PATH
- Try running `ffmpeg.exe -version` on Windows

**Issue: "Permission denied"**
- On Linux/macOS, you may need to use `sudo` for installation
- On Windows, run your terminal as Administrator

**Issue: Videos still not playing**
- Clear your browser cache
- Try a different browser (Chrome, Firefox, Edge)
- Check the browser console for error messages
- Download the video and play it locally to verify it's working
