# Black Entropy — demo/server image.
#   docker build -t black-entropy .
#   docker run --rm -p 8100:8100 black-entropy          # seeded demo dashboard
#   docker run --rm black-entropy test                  # run the test suite
#   docker run --rm -p 8100:8100 black-entropy serve    # real DB (mount a volume
#                                                       #   at /app/calibration_engine/data)
#
# The optional LLM agent is NOT included: run Ollama on the host and use a
# normal (non-Docker) checkout for `python main.py agent …`.
#
# Public read-only deploy: add -e BLACK_ENTROPY_READONLY=1 (or gate writes
# with -e BLACK_ENTROPY_API_TOKEN=<token>).
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Loopback is the default outside Docker; inside the container the published
# port must be reachable from the host.
ENV BLACK_ENTROPY_HOST=0.0.0.0
EXPOSE 8100

ENTRYPOINT ["python", "main.py"]
CMD ["demo"]
