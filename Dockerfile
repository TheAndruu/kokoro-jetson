FROM nvcr.io/nvidia/cuda:13.2.1-base-ubuntu24.04 AS engine
RUN apt-get update && apt-get install -y --no-install-recommends g++ make cuda-nvcc-13-2 cuda-cudart-dev-13-2
WORKDIR /b
COPY Makefile ./
COPY src/engine.cu src/
RUN make

FROM ubuntu:24.04 AS deps
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir --no-deps -r /requirements.txt && /venv/bin/pip uninstall -y pip && find /venv -name __pycache__ -prune -exec rm -rf {} +

FROM ubuntu:24.04
# The base image can lag behind Ubuntu's security updates, so install them here
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends python3 libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -r -u 10001 kokoro
COPY --from=deps /venv /venv
COPY weights /app/weights
COPY --from=engine /b/build/libkokoro.so /app/build/
COPY src/*.py /app/src/
COPY LICENSE THIRD_PARTY_NOTICES.md /licenses/
RUN cp /usr/share/common-licenses/GPL-3 /usr/share/common-licenses/LGPL-2.1 /usr/share/common-licenses/MPL-2.0 /licenses/
LABEL org.opencontainers.image.title="kokoro-jetson" org.opencontainers.image.description="Kokoro-82M text to speech for Jetson Orin on JetPack 7.2" org.opencontainers.image.licenses="Apache-2.0 AND GPL-3.0-or-later"
ENV HOST=0.0.0.0 PORT=8880 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER kokoro
EXPOSE 8880
HEALTHCHECK --interval=30s --start-period=30s CMD ["/venv/bin/python","-c","import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=3)"]
CMD ["/venv/bin/python","/app/src/server.py"]
