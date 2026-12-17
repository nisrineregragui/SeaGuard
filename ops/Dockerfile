FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir kafka-python==2.3.1 websockets==16.0 "psycopg[binary]>=3.2,<4" redis boto3 prometheus-client
COPY archive.py schema.sql ./
ENTRYPOINT ["python","archive.py"]
