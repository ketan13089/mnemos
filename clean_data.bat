@echo off
echo ===================================================
echo MNEMOS Data Cleanup Utility
echo ===================================================
echo WARNING: Make sure the MNEMOS server is STOPPED before proceeding!
echo This will completely wipe all your processed videos and databases.
echo.
pause
echo.

echo Deleting vector store (chroma)...
if exist data\chroma rmdir /s /q data\chroma

echo Deleting database (sqlite)...
if exist data\sqlite rmdir /s /q data\sqlite

echo Deleting uploaded files...
if exist data\uploads rmdir /s /q data\uploads

echo.
echo Cleanup complete! You can now start the server again.
pause
