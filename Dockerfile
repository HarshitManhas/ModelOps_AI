FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home lab && mkdir data && chown lab data
COPY engine.py embedded.py app.py check.py index.html ./
COPY fixtures/ fixtures/
RUN chmod 755 fixtures && chmod 644 *.py index.html fixtures/*.json
USER lab
EXPOSE 3000
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","3000"]
