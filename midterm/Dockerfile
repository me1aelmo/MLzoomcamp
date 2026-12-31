FROM python:3.11-slim

RUN pip install uv

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev

COPY predict.py ./
COPY models/model.joblib ./models/

EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8000"]