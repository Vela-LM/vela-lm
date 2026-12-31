@echo off
chcp 65001 > nul
cd /d "%~dp0"

set "PORT=8000"
set "URL=http://127.0.0.1:%PORT%"

for /f "tokens=5" %%P in ('netstat -aon ^| findstr /r /c:":%PORT% .*LISTENING"') do taskkill /PID %%P /F > nul 2>&1

start "VelaLM Playground" "%~dp0.venv\Scripts\python.exe" -m scripts.thinking_server --checkpoint checkpoints/sft-v0.4/final.pt --tokenizer tokenizer/artifacts/vocab-vi-16k.json --penalty 1.5 --port %PORT%
timeout /t 7 /nobreak > nul
start "" "%URL%"
