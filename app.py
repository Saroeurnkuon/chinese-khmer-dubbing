
import streamlit as st
import tempfile
import time
import os
from google import genai
import asyncio
import re
import edge_tts
import imageio_ffmpeg
from pydub import AudioSegment

AudioSegment.converter = imageio_ffmpeg.get_ffmpeg_exe()
# ---------------------------------
# 1. PAGE SETTINGS
# ---------------------------------

st.set_page_config(
    page_title="Chinese Khmer AI Dubbing",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Chinese → Khmer AI Dubbing Studio")
st.write("Automatic Chinese transcription and Khmer translation powered by Gemini AI.")

# ---------------------------------
# 2. CONNECT GEMINI API
# ---------------------------------

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

except Exception:
    st.error("Gemini API Key not found. Please check Streamlit Secrets.")
    st.stop()

MODEL = "gemini-3.5-flash-lite"

# ---------------------------------
# 3. SESSION STORAGE
# ---------------------------------

if "transcript_text" not in st.session_state:
    st.session_state.transcript_text = ""

if "khmer_translation" not in st.session_state:
    st.session_state.khmer_translation = ""

# ---------------------------------
# 4. UPLOAD VIDEO
# ---------------------------------

uploaded = st.file_uploader(
    "Upload Chinese video",
    type=["mp4", "mov", "mkv", "webm"]
)

if uploaded:
    st.video(uploaded)

    # ---------------------------------
    # 5. CHINESE TRANSCRIPTION
    # ---------------------------------

    if st.button("🎧 Start Chinese Transcription"):
        video_path = None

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

                start_time = time.time()

                while True:
                    video_file = client.files.get(
                        name=video_file.name
                    )

                    state = video_file.state.name

                    if state == "ACTIVE":
                        break

                    if state == "FAILED":
                        raise Exception(
                            "Gemini video processing failed."
                        )

                    if time.time() - start_time > 600:
                        raise Exception(
                            "Video processing timed out. Please try again."
                        )

                    time.sleep(5)

            with st.spinner("Transcribing Chinese speech..."):

                response = client.models.generate_content(
                    model=MODEL,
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

                        Format:
                        00:00-00:05 Chinese dialogue

                        Return only the Chinese transcript.
                        """
                    ]
                )

            st.session_state.transcript_text = (
                response.text or ""
            )

            st.session_state.khmer_translation = ""

            st.success("Chinese transcription completed!")

        except Exception as e:
            st.error(f"Transcription Error: {e}")

        finally:
            if video_path and os.path.exists(video_path):
                os.remove(video_path)

    # ---------------------------------
    # 6. DISPLAY CHINESE TRANSCRIPT
    # ---------------------------------

    st.subheader("1. Chinese Transcript")

    transcript = st.text_area(
        "Chinese transcript",
        key="transcript_text",
        height=250
    )

    # ---------------------------------
    # 7. CHINESE TO KHMER TRANSLATION
    # ---------------------------------

    st.subheader("2. Khmer Translation")

    if st.button("🌐 Translate to Khmer"):

        chinese_text = st.session_state.transcript_text.strip()

        if not chinese_text:
            st.warning("Please transcribe the Chinese video first.")

        else:
            try:
                with st.spinner("Translating Chinese into Khmer..."):

                    translation_response = client.models.generate_content(
                        model=MODEL,
                        contents=[
                            f"""
                            You are a professional Chinese-to-Khmer
                            drama translator.

                            Translate the following Chinese dialogue
                            into natural, fluent, emotional Khmer.

                            IMPORTANT RULES:

                            1. Translate every dialogue accurately.
                            2. Use natural spoken Khmer suitable
                               for Chinese short dramas.
                            3. Preserve the original meaning and emotion.
                            4. Keep every timestamp exactly unchanged.
                            5. Keep the same dialogue order.
                            6. Do not summarize or omit dialogue.
                            7. Do not add new dialogue.
                            8. Return only the Khmer translation.
                            9. Preserve the timestamp format.

                            CHINESE TRANSCRIPT:

                            {chinese_text}
                            """
                        ]
                    )

                st.session_state.khmer_translation = (
                    translation_response.text or ""
                )

                if st.session_state.khmer_translation:
                    st.success("Khmer translation completed!")
                else:
                    st.warning("No translation was returned.")

            except Exception as e:
                st.error(f"Translation Error: {e}")

    # ---------------------------------
    # 8. DISPLAY KHMER TRANSLATION
    # ---------------------------------

    st.text_area(
        "Khmer translation",
        key="khmer_translation",
        height=300
    )

    if st.session_state.khmer_translation:

        st.download_button(
            "⬇️ Download Khmer Translation",
            data=st.session_state.khmer_translation,
            file_name="khmer_translation.txt",
            mime="text/plain"
        )

        st.success(
            "Step 2 completed! You can now download your Khmer translation."
        )
# ---------------------------------
# 9. KHMER AI VOICE GENERATION
# ---------------------------------

st.divider()
st.subheader("3. 🎙️ Khmer AI Voice Generation")

st.write(
    "Create Khmer drama voices using male and female AI voices."
)

st.info(
    "Speaker labels: [ប្រុស] for male voice, "
    "[ស្រី] for female voice."
)

voice_script = st.text_area(
    "Khmer dubbing script",
    placeholder=(
        "[ប្រុស] សួស្តី តើអ្នកសុខសប្បាយទេ?\n"
        "[ស្រី] ខ្ញុំសុខសប្បាយទេ អរគុណ។"
    ),
    height=250,
    key="voice_script"
)

async def generate_voice(text, voice, output_path):
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice
    )
    await communicate.save(output_path)


def create_dubbing_audio(script):

    lines = [
        line.strip()
        for line in script.splitlines()
        if line.strip()
    ]

    combined_audio = AudioSegment.empty()

    with tempfile.TemporaryDirectory() as temp_dir:

        for index, line in enumerate(lines):

            if line.startswith("[ប្រុស]"):
                voice = "km-KH-PisethNeural"
                text = line.replace("[ប្រុស]", "", 1).strip()

            elif line.startswith("[ស្រី]"):
                voice = "km-KH-SreymomNeural"
                text = line.replace("[ស្រី]", "", 1).strip()

            else:
                continue

            # Remove timestamps if included
            text = re.sub(
                r"^\d{2}:\d{2}(?:-\d{2}:\d{2})?\s*",
                "",
                text
            )

            if not text:
                continue

            output_path = os.path.join(
                temp_dir,
                f"voice_{index}.mp3"
            )

            asyncio.run(
                generate_voice(
                    text,
                    voice,
                    output_path
                )
            )

            segment = AudioSegment.from_mp3(output_path)

            combined_audio += segment
            combined_audio += AudioSegment.silent(
                duration=300
            )

        if len(combined_audio) == 0:
            raise ValueError(
                "No valid male or female dialogue found."
            )

        final_path = os.path.join(
            temp_dir,
            "khmer_dubbing.mp3"
        )

        combined_audio.export(
            final_path,
            format="mp3"
        )

        with open(final_path, "rb") as audio_file:
            return audio_file.read()


if st.button("🎙️ Generate Khmer AI Voices"):

    if not voice_script.strip():

        st.warning("Please enter Khmer dialogue first.")

    else:

        try:

            with st.spinner(
                "Generating Khmer male and female voices..."
            ):

                audio_data = create_dubbing_audio(
                    voice_script
                )

            st.success("Khmer AI Voice completed!")

            st.audio(
                audio_data,
                format="audio/mp3"
            )

            st.download_button(
                "⬇️ Download Khmer Dubbing MP3",
                data=audio_data,
                file_name="khmer_dubbing.mp3",
                mime="audio/mpeg"
            )

        except Exception as e:

            st.error(f"Voice Generation Error: {e}")
