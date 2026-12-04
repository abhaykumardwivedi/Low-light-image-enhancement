"""Demo logic and the Streamlit page (run headless with Streamlit's AppTest)."""

import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from lowlight import demo
from lowlight.datasets import write_image, write_label
from lowlight.models import BrightnessSegmenter

REPO = Path(__file__).resolve().parents[1]


def png_bytes(img: np.ndarray) -> bytes:
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".png", img)[1].tobytes()


def test_decode_image_handles_formats(scene):
    rgb = demo.decode_image(png_bytes(scene))
    assert np.array_equal(rgb, scene)  # BGR on disk -> RGB in memory
    gray = demo.decode_image(png_bytes(scene[..., 0]))
    assert gray.shape == (*scene.shape[:2], 3)
    rgba = cv2.cvtColor(cv2.cvtColor(scene, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2BGRA)
    assert demo.decode_image(cv2.imencode(".png", rgba)[1].tobytes()).shape == scene.shape
    sixteen = scene[..., 0].astype(np.uint16) * 257
    assert demo.decode_image(cv2.imencode(".png", sixteen)[1].tobytes()).dtype == np.uint8


def test_decode_image_rejects_bad_input():
    with pytest.raises(demo.DemoInputError):
        demo.decode_image(b"this is not an image")
    with pytest.raises(demo.DemoInputError):
        demo.decode_image(b"")
    with pytest.raises(demo.DemoInputError, match="too small"):
        demo.decode_image(png_bytes(np.zeros((10, 10, 3), np.uint8)))


def test_downscale():
    img = np.zeros((1000, 3000, 3), np.uint8)
    assert demo.downscale(img).shape == (341, 1024, 3)
    small = np.zeros((100, 200, 3), np.uint8)
    assert demo.downscale(small) is small


def test_decode_mask_checks():
    mask = np.zeros((40, 60), np.uint8)
    mask[:5] = 10
    mask[0, 0] = 255
    out = demo.decode_mask(png_bytes(mask), (40, 60), (20, 30))
    assert out.shape == (20, 30) and set(np.unique(out)) <= {0, 10, 255}
    with pytest.raises(demo.DemoInputError, match="same size"):
        demo.decode_mask(png_bytes(mask), (50, 60), (50, 60))
    bad = mask.copy()
    bad[1, 1] = 40
    with pytest.raises(demo.DemoInputError, match="trainIds"):
        demo.decode_mask(png_bytes(bad), (40, 60), (40, 60))
    colour = np.zeros((40, 60, 3), np.uint8)
    colour[..., 0] = 128
    with pytest.raises(demo.DemoInputError, match="colour"):
        demo.decode_mask(png_bytes(colour), (40, 60), (40, 60))


def test_run_methods_tables_and_zip(scene):
    gt = BrightnessSegmenter().predict(scene)
    results = demo.run_methods(
        scene, [("none", {}), ("gamma", {"gamma": 0.5})], BrightnessSegmenter(), gt
    )
    assert [r.method for r in results] == ["none", "gamma"]
    assert results[0].scores["miou"] == pytest.approx(1.0)  # same "model" made the labels
    table = demo.score_table(results)
    assert table[0]["best"] == "yes" and len(demo.timing_table(results)) == 2
    data = demo.results_zip(scene, results, {"model": "dummy"})
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        assert {"input.png", "legend.png", "gamma/enhanced.png", "gamma/mask_trainids.png"} <= names
        assert json.loads(z.read("results.json"))["model"] == "dummy"
    assert demo.label("gamma", {"gamma": 0.5}) == "gamma (gamma=0.5)"


def test_histogram_and_feature_text(scene):
    pytest.importorskip("matplotlib")
    from lowlight.features import compute_features

    fig = demo.histogram_figure({"input": scene, "gamma": scene})
    assert fig is not None
    assert len(demo.feature_sentences(compute_features(scene))) == 7


@pytest.fixture
def samples_dir(tmp_path, scene, monkeypatch):
    d = tmp_path / "samples"
    big = cv2.resize(scene, (192, 128))
    write_image(d / "night1.png", big // 3)
    write_label(d / "night1_gt.png", BrightnessSegmenter().predict(big // 3))
    monkeypatch.setenv("LOWLIGHT_SAMPLES", str(d))
    return d


def _app():
    from streamlit.testing.v1 import AppTest

    sys.path.insert(0, str(REPO / "src"))
    return AppTest.from_file(str(REPO / "app" / "streamlit_app.py"), default_timeout=60)


def test_streamlit_home_and_results_pages():
    pytest.importorskip("streamlit")
    at = _app()
    at.run()
    assert not at.exception, at.exception
    for page in ("views/results.py", "views/about.py", "views/batch.py"):
        at.switch_page(page)
        at.run()
        assert not at.exception, (page, at.exception)


def test_streamlit_batch_page_shows_stored_results():
    """Batch results kept in the session are drawn on the page (photos, charts, table)."""
    pytest.importorskip("streamlit")
    from lowlight import product

    rng = np.random.default_rng(0)
    img = rng.integers(0, 60, (64, 96, 3), dtype=np.uint8)
    mask = rng.integers(0, 19, (64, 96), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    rows = [
        product.batch_row(f"p{i}.jpg", img, img, mask, "gamma", {"gamma": 0.5}, 12.0 + i)
        for i in range(2)
    ]
    gallery = [
        {
            "name": r["file"],
            "original": enc.tobytes(),
            "enhanced": enc.tobytes(),
            "overlay": enc.tobytes(),
            "coverage": product.class_coverage(mask),
        }
        for r in rows
    ]
    at = _app()
    at.switch_page("views/batch.py")
    at.session_state["batch"] = {
        "rows": rows,
        "gallery": gallery,
        "skipped": ["bad.txt: not an image"],
        "zip": b"PK",
        "csv": "file\n",
        "model": "Test model",
        "choice": "gamma",
    }
    at.run()
    assert not at.exception, at.exception
    assert "Photos processed" in [m.label for m in at.metric]
    assert len(at.expander) == 2
    assert [t.label for t in at.tabs] == ["Every photo", "Charts", "Table"]


def test_streamlit_analyse_page_runs_with_test_model(samples_dir):
    pytest.importorskip("streamlit")
    at = _app()
    at.switch_page("views/analyse.py")
    at.run()
    assert not at.exception, at.exception
    at.selectbox[0].select("night1.png")
    at.selectbox[1].select("Test model (no download, not a real model)")
    at.run()
    assert not at.exception, at.exception
    assert not at.metric  # nothing runs until the button is pressed
    at.button(key="analyse_go").click()
    at.run()  # automatic mode
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert "Enhancement chosen" in [m.label for m in at.metric]
    assert "Our experiments" in [t.label for t in at.tabs]
    assert "E1 Real night" in [t.label for t in at.tabs]  # the experiment tabs inside it

    at.radio[0].set_value("Compare methods")
    at.toggle[0].set_value(True)  # darken first
    at.run()
    assert not at.exception, at.exception
    # The old result stays, with a note that the settings changed.
    assert any("press **Analyse photo**" in w.value for w in at.warning)
    assert "Enhancement chosen" in [m.label for m in at.metric]
    at.button(key="analyse_go").click()
    at.run()
    assert not at.exception, at.exception
    assert not at.warning
    headers = [h.value for h in at.markdown]
    assert any("Accuracy against the ground truth" in h for h in headers)  # the sample's _gt.png
    assert "Our experiments" in [t.label for t in at.tabs]


def test_method_in_context_for_a_real_model():
    """The experiments tab explains the chosen method with the E1 numbers of the same model."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def page():
        import sys
        from pathlib import Path

        app_dir = Path.cwd() / "app"
        sys.path[:0] = [str(app_dir), str(app_dir.parent / "src")]
        import research

        research.method_in_context("segformer_b0", ["none", "gamma"])

    at = AppTest.from_function(page, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "gamma" in text and "points vs no enhancement" in text


def test_decode_image_follows_exif_orientation():
    from PIL import Image

    img = np.zeros((40, 60, 3), np.uint8)
    img[:, :10] = 255  # white stripe on the left
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees clockwise to view", as phones write for portrait shots
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", exif=exif, quality=95)
    out = demo.decode_image(buf.getvalue())
    assert out.shape == (60, 40, 3)  # now upright (portrait)
    assert out[:10].mean() > 200 and out[-10:].mean() < 50  # left stripe is now at the top


def test_hosted_mode_hides_only_the_test_model(monkeypatch):
    pytest.importorskip("streamlit")
    import importlib

    sys.path.insert(0, str(REPO / "app"))
    import ui

    monkeypatch.setenv("LOWLIGHT_HOSTED", "1")
    hosted = importlib.reload(ui)
    assert set(hosted.MODELS.values()) == {"segformer_b0", "segformer_b2", "mask2former_swin_t"}
    monkeypatch.delenv("LOWLIGHT_HOSTED")
    assert "dummy" in importlib.reload(ui).MODELS.values()


def test_one_photo_at_a_time_wrapper_passes_through():
    pytest.importorskip("streamlit")
    sys.path.insert(0, str(REPO / "app"))
    import ui

    real = BrightnessSegmenter()
    wrapped = ui.OnePhotoAtATime(real)
    img = np.full((40, 60, 3), 30, np.uint8)
    np.testing.assert_array_equal(wrapped.predict(img), real.predict(img))
    assert not ui.model_lock().locked()  # the lock is released after each photo
