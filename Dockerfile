FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p data models
EXPOSE 8000 8501
CMD ["sh", "-c", "python -m src.sensor_generator && python -m src.train_model && uvicorn src.api:app --host 0.0.0.0 --port 8000 & streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501"]
