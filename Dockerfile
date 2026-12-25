FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY retailmind ./retailmind
COPY app.py pytest.ini ./
COPY .streamlit ./.streamlit
COPY tests ./tests
COPY docker/entrypoint.sh /usr/local/bin/retailmind-entrypoint
RUN chmod +x /usr/local/bin/retailmind-entrypoint && mkdir -p data/raw data/processed reports
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).read()"]
ENTRYPOINT ["/usr/local/bin/retailmind-entrypoint"]
CMD ["serve"]
