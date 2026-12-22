FROM nvidia/cuda:13.2-devel-ubuntu22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 ca-certificates g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /work
CMD ["bash","run.sh","probe"]
