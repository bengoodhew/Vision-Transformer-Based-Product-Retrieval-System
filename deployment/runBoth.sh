export BACKENDIP=127.0.0.1
export FRONTENDIP=127.0.0.1
#0.0.0.0


# Backend
cd backend/src && uvicorn main:app --host "${BACKENDIP}" --port 8005 & 

# Fontend
python3 -m http.server 3001 --bind "${FRONTENDIP}" --directory frontend/src/
#


