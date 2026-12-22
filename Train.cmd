@echo off
cd /d "%~dp0"
g++ -std=c++17 -O2 -Wall main.cpp -o forge.exe && forge.exe && python report.py && start "" index.html
pause
