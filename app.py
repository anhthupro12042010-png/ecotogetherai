import streamlit as st
from tensorflow import keras
import numpy as np
from PIL import Image

# ================== CẤU HÌNH ==================
st.set_page_config(page_title="EcoTogether", page_icon="♻️")

# ================== LOAD MODEL ==================
model = keras.models.load_model("keras_model.h5", compile=False)

with open("labels.txt", "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f.readlines()]

# ================== SESSION ==================
if "total_points" not in st.session_state:
    st.session_state.total_points = 0

# ================== UI ==================
st.title("♻️ EcoTogether – AI phân loại rác")
st.divider()

image_file = st.file_uploader(
    "📸 Chụp hoặc upload ảnh rác",
    type=["jpg", "png", "jpeg"]
)

if image_file:
    image = Image.open(image_file).convert("RGB")
    st.image(image, caption="Ảnh đã chọn", use_column_width=True)

    # ================== XỬ LÝ ẢNH ==================
    img = image.resize((224, 224))
    img_array = np.asarray(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ================== DỰ ĐOÁN ==================
    prediction = model.predict(img_array)
    index = np.argmax(prediction)
    trash_type = labels[index]
    confidence = prediction[0][index] * 100

    st.success(f"🧠 AI nhận diện: **{trash_type}** ({confidence:.1f}%)")

    # ================== CẢM BIẾN TRỌNG LƯỢNG ==================
    st.subheader("⚖️ Trọng lượng rác (giả lập)")
    weight = st.slider("Gram", 0, 500, 50, 10)

    points = weight / 10

    if st.button("✅ Xác nhận bỏ rác"):
        st.session_state.total_points += points
        st.success(f"🎉 +{points:.1f} điểm")

# ================== ĐIỂM ==================
st.divider()
st.subheader("⭐ Tổng điểm")
st.write(f"🎯 {st.session_state.total_points:.1f}")

# ================== ĐỔI QUÀ ==================
st.subheader("🎁 Quà đổi được")
if st.session_state.total_points >= 100:
    st.success("Quà đặc biệt : 100k Tiền mặt")
elif st.session_state.total_points >= 50:
    st.info("Quà nhỏ:50k Tiền Mặt")
else:
    st.warning("❌ Chưa đủ điểm")
