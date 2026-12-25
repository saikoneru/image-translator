FROM python:3.10-slim

WORKDIR /app

COPY src/image_translator/api_translator/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY src/image_translator/api_translator/translator_worker.py ./translator_worker.py

ENV WORKER_PORT=8004
ENV PYTHONUNBUFFERED=1

EXPOSE ${WORKER_PORT}

CMD ["sh", "-c", "python translator_worker.py"]
