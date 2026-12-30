@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Execute Instalar.cmd primeiro.
  pause
  exit /b 1
)
echo Os pesos atuais serao preservados em backup local.
".venv\Scripts\python.exe" baixar_pesos.py
if errorlevel 1 goto erro
".venv\Scripts\python.exe" preparar_piloto.py
if errorlevel 1 goto erro
".venv\Scripts\python.exe" gerar_dataset.py
if errorlevel 1 goto erro
".venv\Scripts\python.exe" treinar_todos.py --device 0 --replace
if errorlevel 1 goto erro
echo Treinamento concluido.
pause
exit /b 0
:erro
echo O treinamento falhou. Consulte a mensagem acima.
pause
exit /b 1
