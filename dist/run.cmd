@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0asm-llm-magnitude.ps1" %*
if errorlevel 1 pause
