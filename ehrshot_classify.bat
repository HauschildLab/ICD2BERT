@echo off
REM Activate the virtual environment
call "%~dp0venv\Scripts\activate.bat"

REM Run the Python script
python "%~dp0src\classification_ehr_shot.py"

REM Optional: pause so window stays open
pause
