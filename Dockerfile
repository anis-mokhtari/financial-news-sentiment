# Small official Python image
FROM python:3.12-slim
WORKDIR /app

# Dependencies first: Docker keeps this layer in cache when only the code changes
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Put the trained model inside the image, so the container starts without internet
COPY src/download_model.py src/download_model.py
RUN python src/download_model.py

COPY api/main.py api/main.py

# Do not run the service as root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
