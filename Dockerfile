# Container for running the tests, the example and the cross-platform digest check.
# Build: docker build -t constraintshap .   Run: docker run --rm constraintshap
FROM python:3.13-slim
WORKDIR /app
COPY . /app
RUN python -m pip install --no-cache-dir -e ".[test]"
CMD ["sh", "-c", "python -m pytest -q && python experiments/example_minimal.py && python experiments/ci_repro.py"]
