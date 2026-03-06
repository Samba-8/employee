@echo off
echo ============================================
echo  Employee Turnover App - Setup and Run
echo ============================================
echo.

echo [1/3] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [2/3] Installing required packages...
python -m pip install streamlit pandas numpy scikit-learn seaborn matplotlib scipy

echo.
echo [3/3] Launching the app...
python -m streamlit run employee_turnover_app.py

pause
