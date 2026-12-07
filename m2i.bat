@echo off
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.runtime\python\python.exe"
if exist "%PY%" (
    "%PY%" "%ROOT%m2i.py" %*
    exit /b %errorlevel%
)
python "%ROOT%m2i.py" %*
exit /b %errorlevel%
