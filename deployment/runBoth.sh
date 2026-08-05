# Backend
cd backend/src && uvicorn main:app --host 0.0.0.0 --port 8000 & 

# Fontend
python3 -m http.server 3000 --bind 0.0.0.0 --directory frontend/src/



