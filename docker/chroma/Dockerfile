# ChromaDB server built from the same pip release as the backend's client (chromadb-client
# in backend/requirements.txt). Client and server versions must match; keep them in step.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install chromadb==1.5.9
VOLUME /data
EXPOSE 8000
CMD ["chroma", "run", "--host", "0.0.0.0", "--port", "8000", "--path", "/data"]
