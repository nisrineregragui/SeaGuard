FROM python:3.13-slim
WORKDIR /app
COPY requirements-live.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && pip install --no-cache-dir -r requirements-live.txt
COPY backend backend
COPY seaguard seaguard
COPY configs configs
COPY data data
COPY models models
COPY frontend/dist frontend/dist
ENV OMP_NUM_THREADS=2
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8000"]
