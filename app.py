import streamlit as st
st.set_page_config(page_title="Chinese → Khmer AI Dubbing", page_icon="🎬", layout="wide")
st.title("🎬 Chinese → Khmer AI Dubbing Studio")
st.caption("Prototype: Upload → Transcript → Translation → Khmer Voice → Export")
st.info("នេះជាគំរូដំបូង។ មុខងារ AI ត្រូវការភ្ជាប់សេវា speech recognition, translation និង Khmer text-to-speech ដែលគាំទ្រភាសាខ្មែរ។")
uploaded = st.file_uploader("1. Upload វីដេអូរឿងចិន", type=["mp4", "mov", "mkv", "webm"])
if uploaded:
    st.success(f"បានទទួលឯកសារ៖ {uploaded.name}")
    st.video(uploaded)
st.subheader("2. អត្ថបទចិន")
chinese_text = st.text_area("Chinese transcript", height=120)
st.subheader("3. បកប្រែជាភាសាខ្មែរ")
khmer_text = st.text_area("Khmer translation", height=150)
left, right = st.columns(2)
with left:
    voice = st.selectbox("ប្រភេទសំឡេង", ["សំឡេងប្រុស", "សំឡេងស្រី"])
with right:
    rate = st.slider("ល្បឿននិយាយ", 0.75, 1.25, 1.0, 0.05)
st.subheader("4. បង្កើតសំឡេង និង 5. Export")
st.warning("មុខងារបង្កើតសំឡេងខ្មែរ និង Export MP4 មិនទាន់បានភ្ជាប់ទេ។ ត្រូវបន្ថែមសេវា AI ដែលគាំទ្រភាសាខ្មែរ និង FFmpeg នៅជំហានបន្ទាប់។")
if uploaded:
    st.download_button("ទាញយកវីដេអូដើម", uploaded.getvalue(), file_name=uploaded.name)
