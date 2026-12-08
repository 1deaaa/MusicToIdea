@echo off
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.runtime\python\python.exe"
if exist "%PY%" goto :use_portable
python "%ROOT%m2i.py" %*
exit /b %errorlevel%

:use_portable
"%PY%" "%ROOT%m2i.py" %*
exit /b %errorlevel%
