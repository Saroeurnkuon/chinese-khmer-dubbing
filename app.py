
import streamlit as st
import tempfile
import time
import os
import re
import asyncio
import subprocess

from google import genai
import edge_tts
import imageio_ffmpeg


# ==========================================
# 1. PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Chinese Khmer AI Dubbing",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Chinese → Khmer AI Dubbing Studio")

st.write(
    "Automatic Chinese transcription, Khmer translation, "
    "AI voices and video dubbing."
)


# ==========================================
# 2. GEMINI API
# ==========================================

try:
    API_KEY = st.secrets["GEMINI_API_KEY"]

    client = genai.Client(api_key=API_KEY)

except Exception:
    st.error(
        "Gemini API Key not found. "
        "Please check Streamlit Secrets."
    )
    st.stop()


MODEL = st.secrets.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


# ==========================================
# 3. SESSION STATE
# ==========================================

defaults = {
    "transcript_text": "",
    "khmer_translation": "",
    "voice_script": "",
    "dubbed_audio": None,
    "dubbed_video": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# 4. FFMPEG
# ==========================================

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(command):

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr[-3000:]
        )


# ==========================================
# 5. VIDEO UPLOAD
# ==========================================

st.header("1. Upload Chinese Video")

uploaded = st.file_uploader(
    "Select your Chinese drama video",
    type=["mp4", "mov", "mkv", "webm"],
    help="Maximum file size depends on Streamlit settings."
)

if uploaded:

    st.video(uploaded)

    st.caption(
        f"File: {uploaded.name} | "
        f"Size: {uploaded.size / (1024 * 1024):.1f} MB"
    )


# ==========================================
# 6. CHINESE TRANSCRIPTION
# ==========================================

st.header("2. Chinese Automatic Transcription")


if uploaded:

    if st.button(
        "🎧 Start Chinese Transcription",
        use_container_width=True
    ):

        video_path = None
        video_file = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(uploaded.name)[1]
            ) as temp:

                temp.write(uploaded.getvalue())
                video_path = temp.name

            with st.spinner(
                "Uploading video to Gemini..."
            ):

                video_file = client.files.upload(
                    file=video_path
                )

            with st.spinner(
                "Gemini is processing the video..."
            ):

                start_time = time.time()

                while True:

                    video_file = client.files.get(
                        name=video_file.name
                    )

                    state = video_file.state.name

                    if state == "ACTIVE":
                        break

                    if state == "FAILED":
                        raise RuntimeError(
                            "Gemini video processing failed."
                        )

                    if time.time() - start_time > 600:
                        raise TimeoutError(
                            "Video processing timed out."
                        )

                    time.sleep(5)

            with st.spinner(
                "Transcribing Chinese dialogue..."
            ):

                response = client.models.generate_content(
                    model=MODEL,
                    contents=[
                        video_file,
                        """
                        Listen carefully to the Chinese speech.

                        Transcribe all spoken Chinese dialogue
                        accurately in Simplified Chinese.

                        Requirements:

                        1. Do not translate.
                        2. Do not summarize.
                        3. Do not invent dialogue.
                        4. Include timestamps.
                        5. Put each speech segment on a separate line.

                        Format:
                        00:00-00:05 Chinese dialogue

                        Return only the transcript.
                        """
                    ]
                )

            transcript = response.text or ""

            if not transcript.strip():
                raise RuntimeError(
                    "Gemini returned an empty transcript."
                )

            st.session_state.transcript_text = transcript
            st.session_state.khmer_translation = ""
            st.session_state.voice_script = ""
            st.session_state.dubbed_audio = None
            st.session_state.dubbed_video = None

            st.success(
                "Chinese transcription completed!"
            )

        except Exception as e:

            st.error(
                f"Transcription Error: {e}"
            )

        finally:

            if video_path and os.path.exists(video_path):
                os.remove(video_path)


# ==========================================
# 7. DISPLAY CHINESE TRANSCRIPT
# ==========================================

st.text_area(
    "Chinese Transcript",
    key="transcript_text",
    height=250
)


# ==========================================
# 8. CHINESE TO KHMER TRANSLATION
# ==========================================

st.header("3. Chinese → Khmer Translation")


if st.button(
    "🌐 Translate to Khmer",
    use_container_width=True
):

    chinese_text = st.session_state.transcript_text.strip()

    if not chinese_text:

        st.warning(
            "Please transcribe the video first."
        )

    else:

        try:

            with st.spinner(
                "Translating Chinese into Khmer..."
            ):

                response = client.models.generate_content(
                    model=MODEL,
                    contents=[
                        f"""
                        You are an expert Chinese-to-Khmer
                        short drama translator.

                        Translate this Chinese dialogue into
                        natural, fluent, emotional spoken Khmer.

                        Rules:

                        1. Translate every dialogue accurately.
                        2. Preserve the original meaning.
                        3. Preserve emotion and speaking style.
                        4. Keep timestamps exactly unchanged.
                        5. Keep the original dialogue order.
                        6. Do not summarize.
                        7. Do not omit dialogue.
                        8. Do not invent new dialogue.
                        9. Use natural Cambodian Khmer.

                        Return only the Khmer translation.

                        CHINESE TRANSCRIPT:

                        {chinese_text}
                        """
                    ]
                )

            translated = response.text or ""

            if not translated.strip():
                raise RuntimeError(
                    "No Khmer translation returned."
                )

            st.session_state.khmer_translation = translated
            st.session_state.voice_script = translated
            st.session_state.dubbed_audio = None
            st.session_state.dubbed_video = None

            st.success(
                "Khmer translation completed!"
            )

        except Exception as e:

            st.error(
                f"Translation Error: {e}"
            )


st.text_area(
    "Khmer Translation",
    key="khmer_translation",
    height=280
)


if st.session_state.khmer_translation:

    st.download_button(
        "⬇️ Download Khmer Translation",
        data=st.session_state.khmer_translation,
        file_name="khmer_translation.txt",
        mime="text/plain",
        use_container_width=True
    )


# ==========================================
# 9. KHMER VOICE SETTINGS
# ==========================================

st.header("4. Khmer AI Voice Settings")

st.info(
    "Use [ប្រុស] for male dialogue and "
    "[ស្រី] for female dialogue."
)

default_voice = st.selectbox(
    "Default Voice",
    [
        "Male - Piseth",
        "Female - Sreymom"
    ]
)

voice_script = st.text_area(
    "Khmer Dubbing Script",
    key="voice_script",
    height=300,
    help=(
        "Put each speaker's dialogue on a separate line. "
        "Use [ប្រុស] and [ស្រី] to identify speakers."
    )
)


# ==========================================
# 10. GENERATE INDIVIDUAL VOICES
# ==========================================

async def generate_voice(
    text,
    voice,
    output_path
):

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice
    )

    await communicate.save(output_path)


def parse_speaker_line(line, default_voice):

    text = line.strip()

    if not text:
        return None, None

    if text.startswith("[ប្រុស]"):

        voice = "km-KH-PisethNeural"
        text = text.replace(
            "[ប្រុស]", "", 1
        ).strip()

    elif text.startswith("[ស្រី]"):

        voice = "km-KH-SreymomNeural"
        text = text.replace(
            "[ស្រី]", "", 1
        ).strip()

    elif default_voice == "Male - Piseth":

        voice = "km-KH-PisethNeural"

    else:

        voice = "km-KH-SreymomNeural"

    # Remove timestamps

    text = re.sub(
        r"^\d{2}:\d{2}(?:-\d{2}:\d{2})?\s*",
        "",
        text
    )

    if not text:
        return None, None

    return text, voice


# ==========================================
# 11. CREATE KHMER DUBBING AUDIO
# ==========================================

def create_dubbing_audio(
    script,
    default_voice
):

    lines = [
        line.strip()
        for line in script.splitlines()
        if line.strip()
    ]

    with tempfile.TemporaryDirectory() as temp_dir:

        wav_files = []

        for index, line in enumerate(lines):

            text, voice = parse_speaker_line(
                line,
                default_voice
            )

            if not text:
                continue

            mp3_path = os.path.join(
                temp_dir,
                f"voice_{index}.mp3"
            )

            wav_path = os.path.join(
                temp_dir,
                f"voice_{index}.wav"
            )

            asyncio.run(
                generate_voice(
                    text,
                    voice,
                    mp3_path
                )
            )

            # Normalize audio using FFmpeg

            run_ffmpeg([
                FFMPEG,
                "-y",
                "-i", mp3_path,
                "-ar", "24000",
                "-ac", "1",
                "-c:a", "pcm_s16le",
                wav_path
            ])

            wav_files.append(wav_path)

        if not wav_files:

            raise ValueError(
                "No valid dialogue found."
            )

        list_path = os.path.join(
            temp_dir,
            "audio_list.txt"
        )

        with open(
            list_path,
            "w",
            encoding="utf-8"
        ) as f:

            for path in wav_files:

                safe_path = path.replace(
                    "\\", "/"
                ).replace("'", "'\\''")

                f.write(
                    f"file '{safe_path}'\n"
                )

        combined_wav = os.path.join(
            temp_dir,
            "combined.wav"
        )

        run_ffmpeg([
            FFMPEG,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", list_path,
            "-c:a", "pcm_s16le",
            combined_wav
        ])

        final_mp3 = os.path.join(
            temp_dir,
            "khmer_dubbing.mp3"
        )

        run_ffmpeg([
            FFMPEG,
            "-y",
            "-i", combined_wav,
            "-c:a", "libmp3lame",
            "-q:a", "3",
            final_mp3
        ])

        with open(final_mp3, "rb") as f:
            return f.read()


# ==========================================
# 12. GENERATE VOICE BUTTON
# ==========================================

st.header("5. Generate Khmer AI Dubbing")


if st.button(
    "🎙️ Generate Khmer AI Voices",
    use_container_width=True
):

    script = st.session_state.voice_script.strip()

    if not script:

        st.warning(
            "Please enter Khmer dialogue first."
        )

    else:

        try:

            with st.spinner(
                "Generating Khmer male and female voices..."
            ):

                audio_data = create_dubbing_audio(
                    script,
                    default_voice
                )

            st.session_state.dubbed_audio = audio_data
            st.session_state.dubbed_video = None

            st.success(
                "Khmer AI Voice completed!"
            )

        except Exception as e:

            st.error(
                f"Voice Generation Error: {e}"
            )


# ==========================================
# 13. AUDIO PREVIEW AND DOWNLOAD
# ==========================================

if st.session_state.dubbed_audio:

    st.subheader("Khmer Dubbing Audio Preview")

    st.audio(
        st.session_state.dubbed_audio,
        format="audio/mp3"
    )

    st.download_button(
        "⬇️ Download Khmer Dubbing MP3",
        data=st.session_state.dubbed_audio,
        file_name="khmer_dubbing.mp3",
        mime="audio/mpeg",
        use_container_width=True
    )


# ==========================================
# 14. EXPORT DUBBED MP4
# ==========================================

st.header("6. Export Khmer Dubbed Video")

st.warning(
    "This step replaces the original audio with "
    "the generated Khmer audio. The video picture "
    "is preserved."
)


if uploaded and st.session_state.dubbed_audio:

    if st.button(
        "🎬 Export Khmer Dubbed MP4",
        use_container_width=True
    ):

        try:

            with tempfile.TemporaryDirectory() as temp_dir:

                video_path = os.path.join(
                    temp_dir,
                    "original_video.mp4"
                )

                audio_path = os.path.join(
                    temp_dir,
                    "khmer_audio.mp3"
                )

                output_path = os.path.join(
                    temp_dir,
                    "khmer_dubbed_video.mp4"
                )

                with open(
                    video_path,
                    "wb"
                ) as f:

                    f.write(uploaded.getvalue())

                with open(
                    audio_path,
                    "wb"
                ) as f:

                    f.write(
                        st.session_state.dubbed_audio
                    )

                with st.spinner(
                    "Creating Khmer dubbed MP4..."
                ):

                    run_ffmpeg([
                        FFMPEG,
                        "-y",
                        "-i", video_path,
                        "-i", audio_path,
                        "-map", "0:v:0",
                        "-map", "1:a:0",
                        "-c:v", "copy",
                        "-c:a", "aac",
                        "-b:a", "192k",
                        "-af", "apad",
                        "-shortest",
                        output_path
                    ])

                with open(
                    output_path,
                    "rb"
                ) as f:

                    video_data = f.read()

                st.session_state.dubbed_video = video_data

                st.success(
                    "Khmer dubbed MP4 created successfully!"
                )

        except Exception as e:

            st.error(
                f"Video Export Error: {e}"
            )


# ==========================================
# 15. FINAL VIDEO DOWNLOAD
# ==========================================

if st.session_state.dubbed_video:

    st.subheader("Final Khmer Dubbed Video")

    st.video(
        st.session_state.dubbed_video
    )

    st.download_button(
        "⬇️ Download Final Khmer MP4",
        data=st.session_state.dubbed_video,
        file_name="Chinese_to_Khmer_Dubbed.mp4",
        mime="video/mp4",
        use_container_width=True
    )


# ==========================================
# 16. FOOTER
# ==========================================

st.divider()

st.caption(
    "Chinese → Khmer AI Dubbing Studio | "
    "Powered by Gemini AI, Edge TTS and FFmpeg"
)
