
import streamlit as st
import tempfile
import subprocess
import os
import re
import time
import asyncio
import imageio_ffmpeg
import edge_tts

from google import genai


# ==================================================
# 1. PAGE SETTINGS
# ==================================================

st.set_page_config(
    page_title="Chinese Khmer AI Dubbing Studio",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Chinese → Khmer AI Dubbing Studio")

st.write(
    "Automatic Chinese transcription, professional Khmer "
    "translation, Khmer AI voices, subtitles and video export."
)


# ==================================================
# 2. GEMINI CONNECTION
# ==================================================

try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=API_KEY)

except Exception as e:
    st.error("Gemini API Key not found. Check Streamlit Secrets.")
    st.stop()


MODEL = st.secrets.get(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)


# ==================================================
# 3. SESSION STATE
# ==================================================

defaults = {
    "transcript_text": "",
    "khmer_translation": "",
    "voice_script": "",
    "dubbed_audio": None,
    "dubbed_video": None,
    "subtitle_srt": "",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 4. FFMPEG SETUP
# ==================================================

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(command):

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=900
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr[-2500:]
        )


# ==================================================
# 5. TIMESTAMP FUNCTIONS
# ==================================================

TIME_PATTERN = (
    r"\d{2}:\d{2}(?::\d{2})?"
    r"(?:[,.]\d{1,3})?"
)


def time_to_seconds(value):

    value = value.replace(",", ".")

    parts = value.split(":")

    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes) * 60 + float(seconds)

    if len(parts) == 3:
        hours, minutes, seconds = parts
        return (
            float(hours) * 3600
            + float(minutes) * 60
            + float(seconds)
        )

    raise ValueError("Invalid timestamp: " + value)


def seconds_to_srt(seconds):

    milliseconds = int(round(seconds * 1000))

    hours = milliseconds // 3600000
    milliseconds %= 3600000

    minutes = milliseconds // 60000
    milliseconds %= 60000

    secs = milliseconds // 1000
    milliseconds %= 1000

    return (
        f"{hours:02}:{minutes:02}:{secs:02},"
        f"{milliseconds:03}"
    )


# ==================================================
# 6. PARSE DIALOGUE
# ==================================================

def parse_dialogue(script):

    segments = []

    pattern = re.compile(
        rf"^\s*({TIME_PATTERN})\s*[-–—]\s*"
        rf"({TIME_PATTERN})\s*(?:\||:)?\s*(.*?)\s*$"
    )

    for line in script.splitlines():

        line = line.strip()

        if not line:
            continue

        match = pattern.match(line)

        if not match:
            continue

        start = time_to_seconds(match.group(1))
        end = time_to_seconds(match.group(2))

        text = match.group(3).strip()

        if end <= start or not text:
            continue

        voice = "default"

        if text.startswith("[ប្រុស]"):
            voice = "male"
            text = text.replace("[ប្រុស]", "", 1).strip()

        elif text.startswith("[ស្រី]"):
            voice = "female"
            text = text.replace("[ស្រី]", "", 1).strip()

        if text:
            segments.append({
                "start": start,
                "end": end,
                "text": text,
                "voice": voice
            })

    return segments


# ==================================================
# 7. CREATE SRT SUBTITLES
# ==================================================

def create_srt(script):

    segments = parse_dialogue(script)

    if not segments:
        raise ValueError(
            "No valid timestamp dialogue found. "
            "Please check your Khmer script."
        )

    output = []

    for index, segment in enumerate(segments, 1):

        text = segment["text"]

        output.append(
            f"{index}\n"
            f"{seconds_to_srt(segment['start'])} --> "
            f"{seconds_to_srt(segment['end'])}\n"
            f"{text}\n"
        )

    return "\n".join(output)


# ==================================================
# 8. VIDEO UPLOAD
# ==================================================

st.header("1. Upload Chinese Drama")

uploaded = st.file_uploader(
    "Choose Chinese video",
    type=["mp4", "mov", "mkv", "webm"]
)

if uploaded:

    st.video(uploaded)

    st.caption(
        f"File: {uploaded.name} | "
        f"Size: {uploaded.size / (1024 * 1024):.1f} MB"
    )


# ==================================================
# 9. CHINESE AUTOMATIC TRANSCRIPTION
# ==================================================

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

            with st.spinner("Uploading video to Gemini..."):

                video_file = client.files.upload(
                    file=video_path
                )

            with st.spinner("Processing video..."):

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

            prompt = """
You are an expert Chinese speech transcription system.

Listen carefully to the entire uploaded video.

Transcribe ONLY the Chinese dialogue actually spoken.

STRICT RULES:

1. Use Simplified Chinese characters.
2. Do not translate.
3. Do not summarize.
4. Do not invent missing dialogue.
5. Preserve the original speaking order.
6. Identify every separate dialogue segment.
7. Include accurate timestamps.
8. Do not include background music descriptions.
9. Do not include English translations.
10. Each dialogue segment must be on a separate line.

FORMAT:

00:00-00:03 Chinese dialogue
00:03-00:07 Chinese dialogue

Return only the transcript.
"""

            with st.spinner("Transcribing Chinese speech..."):

                response = client.models.generate_content(
                    model=MODEL,
                    contents=[
                        video_file,
                        prompt
                    ]
                )

            transcript = response.text or ""

            if not transcript.strip():
                raise RuntimeError(
                    "No transcript returned."
                )

            st.session_state.transcript_text = transcript
            st.session_state.khmer_translation = ""
            st.session_state.voice_script = ""
            st.session_state.dubbed_audio = None
            st.session_state.dubbed_video = None
            st.session_state.subtitle_srt = ""

            st.success("Chinese transcription completed!")

            try:
                client.files.delete(name=video_file.name)
            except Exception:
                pass

        except Exception as e:

            st.error(f"Transcription Error: {e}")

        finally:

            if video_path and os.path.exists(video_path):
                os.remove(video_path)


transcript = st.text_area(
    "Chinese Transcript",
    key="transcript_text",
    height=230
)


# ==================================================
# 10. PROFESSIONAL KHMER TRANSLATION
# ==================================================

st.header("3. Chinese → Khmer Translation")

st.info(
    "ប្រព័ន្ធនេះផ្តោតលើភាសាខ្មែរធម្មជាតិ "
    "ដោយមិនឱ្យភាសាចិន ឬអង់គ្លេសលាយចូលក្នុងប្រយោគខ្មែរ។"
)

if st.button(
    "🌐 Translate into Natural Khmer",
    use_container_width=True
):

    chinese_text = st.session_state.transcript_text.strip()

    if not chinese_text:

        st.warning("Please transcribe the video first.")

    else:

        try:

            prompt = f"""
You are a professional Cambodian Khmer drama translator.

Translate the following Simplified Chinese dialogue into
natural, fluent, emotionally accurate Cambodian Khmer.

IMPORTANT LANGUAGE RULES:

1. The final translation MUST be written in Khmer script.
2. Do not leave Chinese characters in the translation.
3. Do not use English sentences.
4. Do not mix Chinese, English and Khmer.
5. Translate the meaning, not word-for-word mechanically.
6. Use natural spoken Cambodian Khmer.
7. Use appropriate pronouns and emotional expressions.
8. Preserve the meaning of every sentence.
9. Never summarize or omit dialogue.
10. Never invent dialogue.
11. Preserve every original timestamp exactly.
12. Keep the original dialogue order.
13. Translate names naturally into Khmer when appropriate.
14. Do not add translator notes or explanations.

OUTPUT FORMAT:

00:00-00:03 | Khmer dialogue
00:03-00:07 | Khmer dialogue

IMPORTANT:
Return only the translated Khmer dialogue.
Do not include the original Chinese.

CHINESE TRANSCRIPT:

{chinese_text}
"""

            with st.spinner("Translating into Cambodian Khmer..."):

                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt
                )

            translated = response.text or ""

            if not translated.strip():
                raise RuntimeError("Empty translation.")

            # Check for Chinese characters

            has_chinese = bool(
                re.search(
                    r"[\u3400-\u4DBF\u4E00-\u9FFF]",
                    translated
                )
            )

            # Ask Gemini to clean mixed-language output

            if has_chinese:

                with st.spinner("Cleaning mixed-language text..."):

                    clean_response = client.models.generate_content(
                        model=MODEL,
                        contents=f"""
Rewrite the following dialogue into pure,
natural Cambodian Khmer.

Remove every Chinese character and English sentence.
Keep all timestamps exactly unchanged.
Do not omit any dialogue.
Do not add new information.

Return only Khmer dialogue with timestamps.

TEXT:

{translated}
"""
                    )

                    translated = clean_response.text or translated

            st.session_state.khmer_translation = translated
            st.session_state.voice_script = translated
            st.session_state.dubbed_audio = None
            st.session_state.dubbed_video = None

            st.success("Khmer translation completed!")

        except Exception as e:

            st.error(f"Translation Error: {e}")


st.text_area(
    "Khmer Translation",
    key="khmer_translation",
    height=300
)


if st.session_state.khmer_translation:

    st.download_button(
        "⬇️ Download Khmer Translation",
        data=st.session_state.khmer_translation,
        file_name="khmer_translation.txt",
        mime="text/plain",
        use_container_width=True
    )


# ==================================================
# 11. SUBTITLE GENERATION
# ==================================================

st.header("4. Khmer Subtitle Generator")

if st.button(
    "📝 Generate Khmer SRT Subtitles",
    use_container_width=True
):

    try:

        srt_data = create_srt(
            st.session_state.khmer_translation
        )

        st.session_state.subtitle_srt = srt_data

        st.success("Khmer subtitles created!")

    except Exception as e:

        st.error(f"Subtitle Error: {e}")


if st.session_state.subtitle_srt:

    st.text_area(
        "SRT Preview",
        value=st.session_state.subtitle_srt,
        height=220
    )

    st.download_button(
        "⬇️ Download Khmer SRT",
        data=st.session_state.subtitle_srt.encode("utf-8"),
        file_name="khmer_subtitles.srt",
        mime="application/x-subrip",
        use_container_width=True
    )


# ==================================================
# 12. KHMER VOICE SETTINGS
# ==================================================

st.header("5. Khmer AI Voice Settings")

st.info(
    "ប្រើ [ប្រុស] សម្រាប់តួប្រុស និង [ស្រី] "
    "សម្រាប់តួស្រី នៅមុខប្រយោគនីមួយៗ។"
)

default_voice = st.selectbox(
    "Default Khmer Voice",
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
        "Keep timestamps. Add [ប្រុស] or [ស្រី] "
        "before dialogue when needed."
    )
)


# ==================================================
# 13. GENERATE KHMER VOICE
# ==================================================

async def generate_voice(text, voice, output_path):

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice
    )

    await communicate.save(output_path)




def create_dubbing_audio(script, default_voice):

    segments = parse_dialogue(script)

    if not segments:
        raise ValueError(
            "No valid timestamp dialogue found."
        )

    # Check timestamp order and overlap
    segments.sort(key=lambda x: x["start"])

    for i in range(1, len(segments)):
        if segments[i]["start"] < segments[i-1]["end"] - 0.01:
            raise ValueError(
                "Dialogue timestamps overlap. "
                "Please correct the timestamps first."
            )

    with tempfile.TemporaryDirectory() as temp_dir:

        audio_files = []

        for index, segment in enumerate(segments):

            text = segment["text"]

            start = segment["start"]
            end = segment["end"]
            target_duration = end - start

            if segment["voice"] == "male":
                voice = "km-KH-PisethNeural"

            elif segment["voice"] == "female":
                voice = "km-KH-SreymomNeural"

            elif default_voice == "Male - Piseth":
                voice = "km-KH-PisethNeural"

            else:
                voice = "km-KH-SreymomNeural"

            audio_path = os.path.join(
                temp_dir,
                f"voice_{index}.mp3"
            )

            asyncio.run(
                generate_voice(
                    text,
                    voice,
                    audio_path
                )
            )

            # Detect actual audio duration
            probe = subprocess.run(
                [FFMPEG, "-i", audio_path],
                capture_output=True,
                text=True
            )

            match = re.search(
                r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
                probe.stderr
            )

            if not match:
                raise RuntimeError(
                    "Cannot detect audio duration."
                )

            hours = int(match.group(1))
            minutes = int(match.group(2))
            seconds = float(match.group(3))

            actual_duration = (
                hours * 3600 +
                minutes * 60 +
                seconds
            )

            if target_duration <= 0:
                raise ValueError(
                    "Invalid dialogue timestamp."
                )

            # Calculate speed adjustment
            speed = actual_duration / target_duration

            # Build FFmpeg atempo filters
            tempo_filters = []

            while speed > 2.0:
                tempo_filters.append("atempo=2.0")
                speed /= 2.0

            while speed < 0.5:
                tempo_filters.append("atempo=0.5")
                speed /= 0.5

            tempo_filters.append(
                f"atempo={speed:.5f}"
            )

            delay = int(start * 1000)

            audio_files.append({
                "path": audio_path,
                "target": target_duration,
                "delay": delay,
                "tempo": ",".join(tempo_filters)
            })

        # Build timestamp synchronized audio
        command = [FFMPEG, "-y"]

        for item in audio_files:
            command.extend([
                "-i",
                item["path"]
            ])

        filters = []
        audio_labels = []

        for index, item in enumerate(audio_files):

            target = item["target"]
            delay = item["delay"]
            tempo = item["tempo"]

            filters.append(
                f"[{index}:a]"
                f"{tempo},"
                f"apad,"
                f"atrim=duration={target:.3f},"
                f"asetpts=PTS-STARTPTS,"
                f"adelay={delay}|{delay}"
                f"[a{index}]"
            )

            audio_labels.append(
                f"[a{index}]"
            )

        filter_complex = (
            ";".join(filters)
            + ";"
            + "".join(audio_labels)
            + f"amix=inputs={len(audio_files)}:"
              "duration=longest:"
              "dropout_transition=0:"
              "normalize=0,"
              "aresample=24000[aout]"
        )

        final_audio = os.path.join(
            temp_dir,
            "khmer_dubbing.mp3"
        )

        command.extend([
            "-filter_complex",
            filter_complex,
            "-map",
            "[aout]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            final_audio
        ])

        run_ffmpeg(command)

        with open(final_audio, "rb") as f:
            return f.read()



if st.button(
    "🎙️ Generate Khmer AI Voices",
    use_container_width=True
):

    script = st.session_state.voice_script.strip()

    if not script:

        st.warning("Please enter Khmer dialogue.")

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

            st.success("Khmer AI voice generated!")

        except Exception as e:

            st.error(f"Voice Generation Error: {e}")


# ==================================================
# 14. AUDIO PREVIEW
# ==================================================

if st.session_state.dubbed_audio:

    st.subheader("Khmer Audio Preview")

    st.audio(
        st.session_state.dubbed_audio,
        format="audio/mp3"
    )

    st.download_button(
        "⬇️ Download Khmer MP3",
        data=st.session_state.dubbed_audio,
        file_name="khmer_dubbing.mp3",
        mime="audio/mpeg",
        use_container_width=True
    )


# ==================================================
# 15. EXPORT FINAL VIDEO
# ==================================================

st.header("6. Export Khmer Dubbed Video")

st.info(
    "The original picture is preserved. "
    "The original audio is replaced with Khmer AI audio. "
    "Khmer subtitles are added as a selectable subtitle track."
)

if uploaded and st.session_state.dubbed_audio:

    if st.button(
        "🎬 Export Final Khmer MP4",
        use_container_width=True
    ):

        try:

            if not st.session_state.subtitle_srt:

                st.session_state.subtitle_srt = create_srt(
                    st.session_state.voice_script
                )

            with tempfile.TemporaryDirectory() as temp_dir:

                video_path = os.path.join(
                    temp_dir,
                    "original.mp4"
                )

                audio_path = os.path.join(
                    temp_dir,
                    "khmer_audio.mp3"
                )

                srt_path = os.path.join(
                    temp_dir,
                    "subtitles.srt"
                )

                output_path = os.path.join(
                    temp_dir,
                    "final_khmer_video.mp4"
                )

                with open(video_path, "wb") as f:
                    f.write(uploaded.getvalue())

                with open(audio_path, "wb") as f:
                    f.write(st.session_state.dubbed_audio)

                with open(
                    srt_path,
                    "w",
                    encoding="utf-8-sig"
                ) as f:
                    f.write(st.session_state.subtitle_srt)

                command = [
                    FFMPEG,
                    "-y",
                    "-i", video_path,
                    "-i", audio_path,
                    "-i", srt_path,
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-map", "2:0",
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-c:s", "mov_text",
                    "-metadata:s:s:0", "language=khm",
                    "-af", "apad",
                    "-shortest",
                    output_path
                ]

                with st.spinner(
                    "Exporting final Khmer video..."
                ):

                    run_ffmpeg(command)

                with open(output_path, "rb") as f:
                    video_data = f.read()

                st.session_state.dubbed_video = video_data

            st.success(
                "Final Khmer video exported successfully!"
            )

        except Exception as e:

            st.error(f"Video Export Error: {e}")


# ==================================================
# 16. FINAL VIDEO DOWNLOAD
# ==================================================

if st.session_state.dubbed_video:

    st.subheader("🎬 Final Khmer Dubbed Video")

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


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
    "Chinese → Khmer AI Dubbing Studio V2 | "
    "Gemini AI | Edge TTS | FFmpeg"
)
