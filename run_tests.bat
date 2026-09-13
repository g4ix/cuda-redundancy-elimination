@echo off
REM Script per esecuzione su Windows
REM Utilizzo: run_tests.bat

setlocal enabledelayedexpansion

set BINARY=redundancy_checker.exe
set TEST_DIR=test

if not exist %BINARY% (
    echo Error: %BINARY% not found. Please compile first with: make
    exit /b 1
)

echo.
echo ============================================================
echo CUDA Redundancy Elimination - Test Suite
echo ============================================================
echo.

REM Test 1: Domain Redundant
echo Test 1: domain_redundant.txt
echo ============================================================
call %BINARY% %TEST_DIR%\domain_redundant.txt > test1_output.txt 2>&1
type test1_output.txt
echo.

REM Test 2: Pairwise + Domain Redundant
echo Test 2: one_redundant.txt
echo ============================================================
call %BINARY% %TEST_DIR%\one_redundant.txt > test2_output.txt 2>&1
type test2_output.txt
echo.

REM Test 3: Not Redundant
echo Test 3: not_redundant.txt
echo ============================================================
call %BINARY% %TEST_DIR%\not_redundant.txt > test3_output.txt 2>&1
type test3_output.txt
echo.

REM Test 4: Hidden Redundancy
echo Test 4: hidden_redundancy.txt
echo ============================================================
call %BINARY% %TEST_DIR%\hidden_redundancy.txt > test4_output.txt 2>&1
type test4_output.txt
echo.

REM Test 5: Mutual Implication (tie-break)
echo Test 5: mutual_implication.txt
echo ============================================================
call %BINARY% %TEST_DIR%\mutual_implication.txt > test5_output.txt 2>&1
type test5_output.txt
echo.

REM Test 6: Nonzero Lower Bounds
echo Test 6: lower_bound_redundancy.txt
echo ============================================================
call %BINARY% %TEST_DIR%\lower_bound_redundancy.txt > test6_output.txt 2>&1
type test6_output.txt
echo.

echo ============================================================
echo All test outputs saved to test1_output.txt, test2_output.txt, etc.
echo ============================================================

REM Eseguire la validazione automatica con Python se disponibile
where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo.
    echo Running automated validation...
    python validate_tests.py --binary %BINARY% --test-dir %TEST_DIR%
) else (
    echo.
    echo Python not found. Manual validation of outputs required.
)

endlocal
