@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m pip install -r requirements.txt
python -m PyInstaller --noconfirm --clean TinyVanyaAudiobook.spec
echo.
echo Готово: dist\TinyVanyaAudiobook.exe
pause
