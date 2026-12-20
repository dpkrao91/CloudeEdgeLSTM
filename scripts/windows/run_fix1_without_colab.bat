@echo off
REM Same work as notebooks/EFC_fix1_local.ipynb, but without Colab: runs directly in this window.
REM Expects the first paper run's results folder at E:\LSTM\results (downloaded from Google Drive).
setlocal
cd /d "%~dp0\..\.."
if not exist .venv (echo Run start_colab_local_runtime.bat once first, to install Python packages. & pause & exit /b 1)
call .venv\Scripts\activate.bat
set RES=E:\LSTM\results
if not exist "%RES%\runs\main" (echo Results of the first paper run not found in %RES%\runs\main & pause & exit /b 1)
python scripts\run_experiments.py --mode paper --results-dir "%RES%" --redo-models dlinear patchtst itransformer --redo-stages compression --stages data hpo main crosstier compression placement fast alibaba report
python -c "import shutil,os; r=r'%RES%'; t=r'E:\LSTM\_small'; shutil.rmtree(t,ignore_errors=True); [shutil.copytree(os.path.join(r,s),os.path.join(t,s)) for s in ('tables','figures')]; shutil.copy(os.path.join(r,'FINDINGS.md'),t); shutil.make_archive(r'E:\LSTM\results_small_fix1','zip',t); print('wrote E:\\LSTM\\results_small_fix1.zip')"
pause
