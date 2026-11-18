@echo off
setlocal EnableExtensions DisableDelayedExpansion

for %%I in ("%~dp0.") do set "ROOT=%%~fI"
set "TARGET=%ROOT%\.cloud"

if not exist "%TARGET%" (
    mkdir "%TARGET%"
    if errorlevel 1 (
        echo [ERROR] Cannot create target directory.
        pause
        exit /b 1
    )
)

rem 清理并同步可直接发布到网盘的完整包（排除开发缓存、压测音频、输出目录与旧版废弃权重）
robocopy "%ROOT%" "%TARGET%" /MIR /XJ /FFT /R:2 /W:2 /COPY:DAT /DCOPY:DAT ^
    /XD ".git" ".cloud" ".runtime" "__pycache__" "_python_extract_temp" ".bench-params" "output" "tests" ".pytest_cache" ^
    /XF "*.pyc" "*.part" "*.import_part" "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956*"
set "RC=%ERRORLEVEL%"

if %RC% LEQ 7 (
    echo [OK] Cloud package is up to date.
    echo [INFO] Target: %TARGET%
    exit /b 0
)

echo [ERROR] Synchronization failed. Robocopy exit code: %RC%
exit /b %RC%
