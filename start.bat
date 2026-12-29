@echo off
echo ===================================================
echo     DEMARRAGE DU PROJET DISASTER TWEETS
echo ===================================================
echo.

echo [1/2] Lancement de l'API Backend (Port 8000)...
cd disaster_tweets_api
start /B python -m uvicorn app:app --host 0.0.0.0 --port 8000 > nul 2>&1
cd ..

echo [2/2] Lancement du Frontend (Port 3000)...
cd Frontend
start /B python -m http.server 3000 > nul 2>&1
cd ..

echo.
echo ===================================================
echo  ✅ TOUT EST LANCE !
echo.
echo  Interface Web : http://localhost:3000
echo  API Backend   : http://localhost:8000
echo ===================================================
echo.
echo Gardez cette fenetre ouverte.
echo Pour fermer les serveurs, fermez simplement cette fenetre.
pause
