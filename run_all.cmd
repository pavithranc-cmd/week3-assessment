@echo off
rem Runs run_all.ps1 from any folder, without changing the system's script policy.
rem   "C:\New folder\week3-assessment\run_all.cmd" -Quick -PriceIn 0.15 -PriceOut 0.60
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" %*
