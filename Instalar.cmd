@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv
if errorlevel 1 goto erro
echo Escolha 1 para CPU ou 2 para GPU NVIDIA CUDA 12.8.
choice /c 12 /n
if errorlevel 2 goto gpu
".venv\Scripts\python.exe" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto erro
goto deps
:gpu
".venv\Scripts\python.exe" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto erro
:deps
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto erro
echo Instalacao concluida. Abra Iniciar.cmd.
pause
exit /b 0
:erro
echo Falha na instalacao. Confira o Python 3.12 e a conexao.
pause
exit /b 1
