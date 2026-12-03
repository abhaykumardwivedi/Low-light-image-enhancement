"""About: the method in short, limits, privacy and licences."""

import streamlit as st
import ui

st.title("About")
st.markdown(
    """
**The question.** Street cameras and cars see poorly at night. Can a cheap, classical brightening
step (gamma, histogram equalisation, CLAHE, ...) placed *before* a pretrained segmentation model
improve how well it labels dark street scenes, without retraining the model?

**The pipeline.**
1. The photo is analysed (lightness, contrast, noise, light sources).
2. A selector picks an enhancement method and its settings (or none).
3. The enhanced photo goes to a frozen street-scene model (SegFormer or Mask2Former, trained on
   Cityscapes) that labels every pixel with one of 19 classes.

**How we tested it.** Settings were tuned on night *training* images only and reported on separate
night *validation* images, with confidence intervals and significance tests. See *Research
results* for the numbers.
"""
)

st.markdown("### Limits")
st.markdown(
    "- The models know only 19 street classes; other photos (rooms, faces, food) give meaningless "
    "labels.\n"
    "- Results come from public research datasets; your cameras may behave differently.\n"
    "- On this free server the models run on a CPU, so large models take several seconds."
)

st.markdown("### Privacy")
st.markdown(
    "Photos are processed in memory for your session only. They are not saved, logged or shared."
)

st.markdown("### Licences and credits")
st.markdown(
    "- SegFormer (NVIDIA) and Mask2Former (Meta) checkpoints from the Hugging Face Hub, trained on "
    "Cityscapes. These weights and the datasets (Cityscapes, NightCity, KITTI, Dark Zurich) are "
    "for **non-commercial research and teaching only**.\n"
    "- Final-year project, GLA University."
)
ui.footer()
