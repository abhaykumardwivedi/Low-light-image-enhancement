# Docker image for the public demo on a free Hugging Face Space (CPU basic).
# It downloads the code from the public GitHub repository, installs the CPU build of
# PyTorch and the pinned packages, and starts the Streamlit app on port 7860.
# The segmentation models are downloaded from the Hugging Face Hub on first use.
FROM python:3.12-slim

# OpenCV needs these two system libraries even in its "headless" build.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000, so everything lives in that user's home folder.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user

# Change REPO_URL here if the repository moves. Rebuild the Space to pick up new code.
ARG REPO_URL=https://github.com/abhaykumardwivedi/Low-light-image-enhancement.git
RUN git clone --depth 1 "$REPO_URL" lowlight-seg

WORKDIR /home/user/lowlight-seg
# CPU-only PyTorch (much smaller than the CUDA build), then the pinned project packages
# without the test tools.
RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && grep -v -E "^(pytest|ruff)" requirements.txt > requirements-app.txt \
    && pip install --no-cache-dir --user -r requirements-app.txt \
    && pip install --no-cache-dir --user -e . --no-deps

# Download SegFormer-B0 while building, so the first visitor does not wait for it.
RUN python -c "from transformers import AutoImageProcessor, SegformerForSemanticSegmentation as M; \
n='nvidia/segformer-b0-finetuned-cityscapes-1024-1024'; AutoImageProcessor.from_pretrained(n); M.from_pretrained(n)"

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
