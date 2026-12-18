from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

MODEL_PATH = Path("models/handwriting.keras")

st.set_page_config(page_title="InkSight · Handwriting AI", page_icon="✍️", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
.stApp { background: #f4f7fc; color: #1b2940; font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] { background: #edf2f9; }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 4rem; }
h1,h2,h3 { font-family: 'Manrope', sans-serif !important; color: #1b2940 !important; }
.hero { background: linear-gradient(120deg,#172944,#263f65); padding: 27px 32px; border-radius: 22px; color: white; margin: 5px 0 22px; box-shadow: 0 12px 30px #20375620; }
.hero h1 { color: white !important; margin: 0; font-size: 31px; }
.hero p { color: #d4e0f2; margin: 8px 0 0; }
.step { border-radius: 13px; padding: 12px 16px; text-align: center; background: #e8edf5; color: #75839a; font-weight: 700; }
.step.active { background: #e6edff; color: #3e63d8; box-shadow: inset 0 0 0 1px #cbd8ff; }
.step.done { background: #e5f5ef; color: #23835f; }
.section-card { background: white; padding: 22px; border-radius: 18px; border: 1px solid #e5ebf3; box-shadow: 0 7px 22px #253a5610; }
.digit-card { background: #fbfcff; border: 1px solid #e7edf5; border-radius: 16px; padding: 16px 18px; height: 100%; }
.digit-num { font: 800 35px Manrope,sans-serif; color: #243651; margin: 1px 0 4px; }
.muted { color: #718098; font-size: 13px; }
.stButton button, .stDownloadButton button { border-radius: 10px; font-weight: 700; }
[data-testid="stFileUploader"] section { background: #fbfcff; border: 1px dashed #9bb1ee; border-radius: 14px; }
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ✍️ InkSight")
    st.caption("Handwriting recognition workspace")
    st.divider()
    page = st.radio("Workspace", ["Recognize a scan", "Drawing practice"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Image settings**")
    min_area = st.slider("Ignore tiny marks", 5, 500, 30, help="Raise this to filter specks and scan noise.")
    st.caption("Model: MNIST digits 0–9")


def preprocess(image: Image.Image) -> np.ndarray:
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)


def find_digits(binary: np.ndarray, min_area: int) -> list[tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= min_area and h >= 8:
            boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda b: (b[1] // 40, b[0]))


def normalize_digit(binary: np.ndarray) -> np.ndarray:
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return np.zeros((1, 28, 28, 1), dtype="float32")
    crop = binary[max(0, ys.min() - 3):ys.max() + 4, max(0, xs.min() - 3):xs.max() + 4]
    h, w = crop.shape
    scale = 20 / max(h, w)
    resized = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    oy, ox = (28 - resized.shape[0]) // 2, (28 - resized.shape[1]) // 2
    canvas[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
    return canvas.astype("float32")[None, ..., None] / 255.0


def box_input(binary: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    crop = binary[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3]
    return normalize_digit(crop)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    from tensorflow.keras.models import load_model as keras_load_model
    return keras_load_model(MODEL_PATH)


def show_steps(active: int):
    labels = ["①  Upload", "②  Clean", "③  Recognize"]
    cols = st.columns(3)
    for i, (col, label) in enumerate(zip(cols, labels)):
        state = "done" if i < active else ("active" if i == active else "")
        col.markdown(f'<div class="step {state}">{label}</div>', unsafe_allow_html=True)


st.markdown('<div class="hero"><h1>Handwriting, made readable.</h1><p>Turn handwritten digits into clear, editable results.</p></div>', unsafe_allow_html=True)

if page == "Recognize a scan":
    uploaded = st.file_uploader("Upload a handwritten digit image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], help="Use dark writing on a plain, light background.")
    show_steps(0 if not uploaded else 2)
    if not uploaded:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-card"><h3>Start with a scan</h3><p class="muted">Choose a clear image. We’ll remove background noise, find the digit regions, and prepare them for recognition.</p></div>', unsafe_allow_html=True)
    else:
        image = Image.open(uploaded).convert("RGB")
        binary = preprocess(image)
        boxes = find_digits(binary, min_area)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Image cleanup")
        original_col, clean_col = st.columns(2)
        with original_col:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("**Original scan**")
            st.image(image, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with clean_col:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("**Cleaned image**")
            st.image(255 - binary, clamp=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        model = load_model()
        st.markdown("### Recognition results")
        if model is None:
            st.warning("The digit model hasn’t been trained yet. Run `py -3.10 train.py` in the project folder, then refresh this page.")
        elif not boxes:
            st.info("No digit shapes found. Try a clearer scan or lower ‘Ignore tiny marks’ in the sidebar.")
        else:
            marked = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            results = []
            for box in boxes:
                x, y, w, h = box
                scores = model.predict(box_input(binary, box), verbose=0)[0]
                digit = int(np.argmax(scores))
                confidence = float(scores[digit])
                results.append((digit, confidence, scores))
                cv2.rectangle(marked, (x, y), (x + w, y + h), (75, 170, 110), 2)
                cv2.putText(marked, str(digit), (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, .7, (50, 100, 225), 2)
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("**Detected digits** · ordered left to right")
            cols = st.columns(min(4, len(results)))
            for i, (digit, confidence, scores) in enumerate(results):
                with cols[i % len(cols)]:
                    st.markdown('<div class="digit-card">', unsafe_allow_html=True)
                    st.markdown(f'<div class="digit-num">{digit}</div><div class="muted">Confidence · {confidence:.0%}</div>', unsafe_allow_html=True)
                    st.progress(confidence)
                    st.selectbox("Correct if needed", range(10), index=digit, key=f"correction_{i}")
                    st.markdown('</div>', unsafe_allow_html=True)
            corrected = "".join(str(st.session_state.get(f"correction_{i}", digit)) for i, (digit, _, _) in enumerate(results))
            st.markdown(f"**Recognized sequence:** `{corrected}`")
            st.download_button("Download result as text", corrected, file_name="recognized_digits.txt", mime="text/plain")
            st.markdown("</div>", unsafe_allow_html=True)
            with st.expander("View detected regions"):
                st.image(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption("Touching digits may be treated as one region. Review each card before using the result.")
else:
    st.markdown("### Drawing practice")
    st.write("Draw one digit in the pad, then send it to the model.")
    try:
        from streamlit_drawable_canvas import st_canvas
        canvas = st_canvas(fill_color="rgba(255,255,255,0)", stroke_width=14, stroke_color="#172944", background_color="#ffffff", height=300, width=500, drawing_mode="freedraw", key="digit_canvas")
        model = load_model()
        if st.button("Recognize drawing", type="primary"):
            if canvas.image_data is None or not np.any(canvas.image_data[:, :, 3] > 0):
                st.info("Draw a digit in the pad first.")
            elif model is None:
                st.warning("Train the model first with `py -3.10 train.py`.")
            else:
                rgba = canvas.image_data.astype(np.uint8)
                gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
                ink = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)[1]
                prediction = model.predict(normalize_digit(ink), verbose=0)[0]
                digit = int(np.argmax(prediction))
                st.success(f"The model predicts **{digit}** · {prediction[digit]:.0%} confidence")
                top = np.argsort(prediction)[-3:][::-1]
                for label in top:
                    st.write(f"{label} · {prediction[label]:.1%}")
                    st.progress(float(prediction[label]))
    except ImportError:
        st.info("Drawing pad requires one extra package. Install it with `py -3.10 -m pip install streamlit-drawable-canvas`, then restart the app.")
