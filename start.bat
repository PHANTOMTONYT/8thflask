@echo off
echo Starting FastAPI Person Counter Application...
echo.

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Run the application
python app.py

pause
