@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Chess1 V2C.2 - AVX2 benchmark. Checking network...
certutil -hashfile nn-6abd563d6cfa.nnue SHA256 | findstr /i 6abd563d6cfaffd0d648c21bfd0417a90984907ea824c45cf21da6d211a708df || goto fail
engine.exe nnuecheck nn-6abd563d6cfa.nnue 2 > benchmark.txt 2>&1 || goto fail
echo Running depth 12...
engine.exe bench 12 >> benchmark.txt 2>&1 || goto fail
findstr /C:"Bench:" /C:"TOTAL nodes" benchmark.txt
findstr /C:"TOTAL nodes 2347865 " benchmark.txt >nul || goto fail
echo Android node signature matched.
pause
exit /b 0
:fail
echo Verification or benchmark failed. Check benchmark.txt if present.
pause
exit /b 1
