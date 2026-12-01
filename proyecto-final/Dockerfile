# Imagen de nodo: solo CPU, versiones fijas, sin instalar nada en ejecucion.
FROM python:3.11.9-slim

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2

WORKDIR /workspace

RUN pip install --no-cache-dir pip==24.2

# PyTorch version CPU (exacta, no latest)
RUN pip install --no-cache-dir torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    pandas==2.2.2 \
    scikit-learn==1.5.0 \
    joblib==1.4.2 \
    grpcio==1.64.1 \
    grpcio-tools==1.64.1 \
    protobuf==5.27.2

COPY analisis.proto .
RUN python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. analisis.proto

COPY . .
# los datos NO van en la imagen: se montan desde ./datos (ver docker-compose.yml)
ENV DATOS_DIR=datos MODELOS_DIR=modelos

CMD ["sleep", "infinity"]
