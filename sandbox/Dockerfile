# Base image for agent sandboxes. Kept small; tasks install what they need.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir pytest
RUN useradd -m -u 1000 agent && mkdir -p /workspace /var/hearth/results \
    && chown -R agent /workspace /var/hearth
USER agent
WORKDIR /workspace
# Keep the container alive; work happens via `docker exec`.
CMD ["sleep", "infinity"]
