---
title: Low-light Street Segmentation
emoji: 🌃
colorFrom: indigo
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Does classical enhancement help segment night street photos?
---

# Low-light street segmentation demo

Upload a night street photo, pick one or more classical enhancement methods (gamma, histogram
equalisation, CLAHE, ...) and a pretrained Cityscapes segmentation model, and compare the
enhanced images, the predicted masks and the timings side by side. "Auto-select" chooses a
method for the photo and explains why.

The models are used as they are (no retraining). This Space runs on a free CPU, so
SegFormer-B0 takes a few seconds per photo and the larger models take longer.

Final-year project, GLA University. Code, method and full results:
https://github.com/abhaykumardwivedi/Low-light-image-enhancement
