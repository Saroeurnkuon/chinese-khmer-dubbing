import streamlit as st
import tempfile
import time
from google import genai

st.set_page_config(
    page_title="Chinese Khmer AI Dubbing",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Chinese → Khmer AI Dubbing Studio")

st.write("Automatic Chinese transcription powered by Gemini AI")

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception:
    st.error("Gemini API Key not found. Please check Streamlit Secrets.")
    st.stop()

uploaded = st.file_uploader(
    "Upload Chinese video",
    type=["mp4", "mov", "mkv", "webm"]
)

if uploaded:
    st.video(uploaded)

    if st.button("🎧 Start Chinese Transcription"):
        try:
            with st.spinner("Uploading video to Gemini..."):

                suffix = "." + uploaded.name.split(".")[-1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp:
                    temp.write(uploaded.getvalue())
                    video_path = temp.name

                video_file = client.files.upload(
                    file=video_path
                )

            with st.spinner("Gemini is processing your video..."):

                while True:
                    video_file = client.files.get(
                        name=video_file.name
                    )

                    if video_file.state.name == "ACTIVE":
                        break

                    if video_file.state.name == "FAILED":
                        raise Exception("Gemini video processing failed.")

                    time.sleep(5)

            with st.spinner("Transcribing Chinese speech..."):

                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=[
                        video_file,
                        """
                        Listen carefully to the Chinese speech
                        in this video.

                        Transcribe all spoken Chinese words
                        accurately in Simplified Chinese.

                        Do not translate.
                        Do not summarize.
                        Do not invent dialogue.

                        Include timestamps for each speech segment.
                        Return only the Chinese transcript.
                        """
                    ]
                )

            st.success("Chinese transcription completed!")

            st.subheader("Chinese Transcript")

            st.text_area(
                "Transcript",
                value=response.text or "",
                height=300
            )

        except Exception as e:
            st.error(f"Error: {e}")

        finally:
            try:
                import os
                if "video_path" in locals():
                    os.remove(video_path)
            except Exception:
                pass
