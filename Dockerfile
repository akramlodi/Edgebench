FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy==2.3.5 psutil==7.2.2 onnxruntime==1.32.0
COPY edgebench edgebench
ENTRYPOINT ["python","-m","edgebench.worker"]
