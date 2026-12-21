FROM python:3.11-slim

WORKDIR /app

# Install dependencies first so this layer is cached between code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY repomind/ repomind/
COPY .streamlit/ .streamlit/

# Chroma data and the embedding model live here; mount a volume to keep
# indexed repositories between container runs.
ENV REPOMIND_DATA_DIR=/app/data
VOLUME ["/app/data"]

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# GROQ_API_KEY must be supplied at run time, e.g. docker run -e GROQ_API_KEY=...
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
