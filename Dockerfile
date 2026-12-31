FROM python:3.13-slim

WORKDIR /srv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH="/srv/.venv/bin:$PATH"

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra dashboard --no-install-project

COPY src src
COPY configs configs
COPY data/raw data/raw
COPY data/external data/external
COPY app app
COPY .streamlit .streamlit
RUN uv sync --locked --no-dev --extra dashboard

# Only the output folders are writable. Changing the owner of everything would store it twice.
RUN useradd --create-home app \
    && mkdir -p artifacts data/processed reports \
    && chown app artifacts data/processed reports
USER app
# Training takes seconds, so the image carries a model built from its own code and data.
RUN walmart-forecast run

EXPOSE 8501
CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.headless=true"]
