@echo off
rem Starts stemd with the word written in token.txt, or else in STEMD_TOKEN.
rem Its log goes to this window and to stemd.log in the repository. More options can follow, as for stemd serve.
cd /d "%~dp0.."
".venv\Scripts\stemd.exe" serve --token-file token.txt --log stemd.log %*
if errorlevel 1 pause
