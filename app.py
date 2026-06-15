import streamlit as st
from PIL import Image
import numpy as np
import cv2
import tempfile
import time
import os

if not os.path.exists("violations"):
    os.makedirs("violations")

if "log" not in st.session_state:
    st.session_state.log = []

from utils.detector import load_model, detect_image

st.set_page_config(page_title="Детекция нарушений", layout="wide")

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

CLASS_ALIASES = {
    "person": {"person"},
    "helmet": {"helmet", "hardhat", "hard_hat", "hard-hat", "safety_helmet"},
    "vest": {"vest", "safety_vest", "reflective_vest", "hi_vis_vest"},
}

def norm_cls(name):
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")

def is_helmet_on_head(person_box, helmet_box):
    px1, py1, px2, py2 = person_box
    hx1, hy1, hx2, hy2 = helmet_box
    head_bottom = py1 + (py2 - py1) * 0.35
    x_overlap = not (hx2 < px1 or hx1 > px2)
    y_overlap = hy2 >= py1 and hy1 <= head_bottom
    return x_overlap and y_overlap

def check_violation(result, model):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    persons, helmets, vests = [], [], []

    for b in boxes:
        cls = norm_cls(model.names[int(b.cls[0])])
        coords = b.xyxy[0].tolist()

        if cls in CLASS_ALIASES["person"]:
            persons.append(coords)
        elif cls in CLASS_ALIASES["helmet"]:
            helmets.append(coords)
        elif cls in CLASS_ALIASES["vest"]:
            vests.append(coords)

    violations = []

    for person in persons:
        has_helmet = any(is_helmet_on_head(person, helmet) for helmet in helmets)

        px1, py1, px2, py2 = person
        has_vest = any(
            not (vx2 < px1 or vx1 > px2 or vy2 < py1 or vy1 > py2)
            for vx1, vy1, vx2, vy2 in vests
        )

        if not has_helmet and not has_vest:
            violations.append("Нарушение! Отсутствует каска и жилет")
        elif not has_helmet:
            violations.append("Нарушение! Отсутствует каска")
        elif not has_vest:
            violations.append("Нарушение! Отсутствует жилет")

    return violations

st.title("Приложение автоматического контроля СИЗ")

tab1, tab2, tab3 = st.tabs(["Изображение", "Видео", "Журнал"])

with tab1:
    uploaded_file = st.file_uploader("Загрузите изображение", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Исходное изображение")
            st.image(image_np, width=600)

        with col2:
            result = detect_image(model, image_bgr, conf=0.5)
            plotted = result.plot()

            st.subheader("Результат детекции")
            st.image(plotted, channels="BGR", width=600)

            violations = check_violation(result, model)

            if len(violations) == 0:
                st.success("Нарушений нет")
            else:
                for v in violations:
                    st.error(v)

with tab2:
    video_file = st.file_uploader("Загрузите видео", type=["mp4", "avi", "mov"])

    if video_file:
        st.session_state.log = []

        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_id = 0

        st.info("Обработка видео...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_id += 1
            timestamp = frame_id / fps

            result = detect_image(model, frame, conf=0.3)
            plotted = result.plot()

            violations = check_violation(result, model)

            if len(violations) > 0:
                filename = f"violations/violation_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(filename, plotted)

                st.session_state.log.append({
                    "time": round(timestamp, 2),
                    "image": filename,
                    "violations": violations
                })

                cv2.putText(
                    plotted,
                    "NARUSHENIE",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )
            else:
                cv2.putText(
                    plotted,
                    "OK",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    3
                )

            stframe.image(plotted, channels="BGR", use_container_width=True)

        cap.release()

        st.subheader("Результаты анализа")

        if len(st.session_state.log) > 0:
            st.error(f"🚨 Всего нарушений: {len(st.session_state.log)}")

            for i, item in enumerate(st.session_state.log[:10]):
                st.write(f"Нарушение #{i + 1} (время: {item['time']} сек)")
                for v in item["violations"]:
                    st.write(v)
                st.image(item["image"])
        else:
            st.success("✅ Нарушений не обнаружено")

with tab3:
    st.subheader("Журнал нарушений")

    if len(st.session_state.log) == 0:
        st.info("Нарушений пока нет")
    else:
        for i, item in enumerate(st.session_state.log):
            st.write(f"{i+1}. Время: {item['time']} сек")
            for v in item.get("violations", []):
                st.write(v)
            st.image(item["image"])