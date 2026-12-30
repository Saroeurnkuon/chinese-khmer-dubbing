import streamlit as st
import tempfile
import subprocess
import os
import re
import time
import json
import asyncio
import random
from pathlib import Path

import imageio_ffmpeg
import edge_tts
from google import genai
from google.genai import types

# =========================================================
# Chinese -> Khmer AI Dubbing Studio
# =========================================================

st.set_page_config(
    page_title="Chinese → Khmer AI Dubbing Studio",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Chinese → Khmer AI Dubbing Studio")
st.caption("បកប្រែរឿងចិនទៅជាភាសាខ្មែរ • Khmer Voice • Subtitles • Background Music")

# Mobile-friendly layout
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1100px;}
.stButton button {width: 100%; min-height: 2.8rem;}
[data-testid="stFileUploader"] {width: 100%;}
</style>
""", unsafe_allow_html=True)

# ---------- Settings ----------
MAX_UPLOAD_MB = 400
DEFAULT_MODEL = "gemini-3.8-flash"
MALE_VOICE = "km-KH-PisethNeural"
FEMALE_VOICE = "km-KH-SreymomNeural"

if "segments" not in st.session_state:
    st.session_state.segments = []
if "translated_segments" not in st.session_state:
    st.session_state.translated_segments = []
if "voice_script" not in st.session_state:
    st.session_state.voice_script = ""
if "subtitle_srt" not in st.session_state:
    st.session_state.subtitle_srt = ""
if "dubbed_video" not in st.session_state:
    st.session_state.dubbed_video = None
if "dubbed_audio" not in st.session_state:
    st.session_state.dubbed_audio = None

# ---------- Helpers ----------
def get_ffmpeg():
    return imageio_ffmpeg.get_ffmpeg_exe()

def run_ffmpeg(args, timeout=1800):
    command = [get_ffmpeg(), "-y"] + args
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=timeout
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-5000:])
    return result

def fmt_srt_time(seconds):
    seconds = max(0.0, float(seconds))
    ms = int(round(seconds * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def create_srt(items):
    rows = []
    for i, item in enumerate(items, 1):
        start = max(0.0, float(item.get("start", 0)))
        end = max(start + 0.25, float(item.get("end", start + 2)))
        text = str(item.get("khmer", "")).strip()
        if text:
            rows.append(f"{i}\n{fmt_srt_time(start)} --> {fmt_srt_time(end)}\n{text}\n")
    return "\n".join(rows)

def parse_json_response(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}|\[.*\]", text, re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError("AI មិនបានផ្ញើ JSON ត្រឹមត្រូវទេ។ សូមសាកល្បងម្តងទៀត។")

def get_client():
    api_key = st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("រកមិនឃើញ GEMINI_API_KEY ក្នុង Streamlit Secrets ទេ។")
    return genai.Client(api_key=api_key)

def get_model():
    return st.secrets.get("GEMINI_MODEL", DEFAULT_MODEL)

def call_gemini_with_retry(client, model, contents, attempts=5):
    last_error = None
    for attempt in range(attempts):
        try:
            return client.models.generate_content(model=model, contents=contents)
        except Exception as exc:
            last_error = exc
            msg = str(exc).lower()
            retryable = any(x in msg for x in [
                "503", "500", "429", "unavailable", "overloaded",
                "resource exhausted", "temporarily", "deadline"
            ])
            if not retryable or attempt == attempts - 1:
                raise
            wait_seconds = min(45, (2 ** attempt) + random.uniform(0.5, 2.0))
            st.warning(f"Gemini កំពុងរវល់។ កំពុងសាកល្បងម្តងទៀតក្នុង {wait_seconds:.0f} វិនាទី...")
            time.sleep(wait_seconds)
    raise last_error

def upload_video_to_gemini(client, path):
    uploaded = client.files.upload(file=path)
    bar = st.progress(0, text="កំពុងផ្ទុកវីដេអូទៅ Gemini...")
    for i in range(120):
        current = client.files.get(name=uploaded.name)
        state = str(getattr(current, "state", "")).upper()
        if "ACTIVE" in state:
            bar.progress(100, text="វីដេអូរួចរាល់សម្រាប់វិភាគ")
            return current
        if "FAILED" in state:
            raise RuntimeError("Gemini មិនអាចដំណើរការឯកសារវីដេអូនេះបានទេ។")
        bar.progress(min(95, int((i + 1) / 120 * 95)), text="Gemini កំពុងរៀបចំវីដេអូ...")
        time.sleep(5)
    raise TimeoutError("ការរៀបចំវីដេអូចំណាយពេលយូរពេក។ សូមសាកល្បងវីដេអូខ្លី ឬតូចជាងនេះ។")

def normalize_segments(data):
    raw = data.get("segments", []) if isinstance(data, dict) else data
    cleaned = []
    for item in raw:
        try:
            start = max(0.0, float(item.get("start", 0)))
            end = max(start + 0.25, float(item.get("end", start + 2)))
            chinese = str(item.get("chinese", "")).strip()
            speaker = str(item.get("speaker_id", "S1")).strip() or "S1"
            gender = str(item.get("gender", "unknown")).lower()
            age = str(item.get("age_group", "adult")).lower()
            emotion = str(item.get("emotion", "neutral")).lower()
            if chinese:
                cleaned.append({
                    "start": start, "end": end, "chinese": chinese,
                    "speaker_id": speaker, "gender": gender,
                    "age_group": age, "emotion": emotion
                })
        except Exception:
            continue
    cleaned.sort(key=lambda x: x["start"])
    return cleaned

def normalize_translated(data, source_segments):
    raw = data.get("segments", []) if isinstance(data, dict) else data
    result = []
    for i, src in enumerate(source_segments):
        item = raw[i] if i < len(raw) else {}
        khmer = str(item.get("khmer", "")).strip()
        if not khmer:
            khmer = str(item.get("translation", "")).strip()
        result.append({
            **src,
            "khmer": khmer or src["chinese"]
        })
    return result

def choose_voice(item, male_voice, female_voice):
    gender = item.get("gender", "unknown")
    if gender == "female":
        voice = female_voice
    else:
        voice = male_voice

    # Khmer Edge TTS currently offers limited standard voice choices here.
    # Age/emotion adjustments are approximations, not genuine age-specific voices.
    rate = "+0%"
    pitch = "+0Hz"
    age = item.get("age_group", "adult")
    emotion = item.get("emotion", "neutral")

    if age in ("elderly", "old", "senior"):
        rate, pitch = "-12%", "-8Hz"
    elif age in ("child", "young_child"):
        rate, pitch = "+8%", "+10Hz"

    if emotion in ("sad", "crying", "afraid"):
        rate = "-8%"
    elif emotion in ("angry", "urgent"):
        rate = "+8%"
    elif emotion in ("happy", "excited"):
        rate = "+5%"

    return voice, rate, pitch

async def save_tts(text, output_path, voice, rate, pitch):
    communicate = edge_tts.Communicate(
        text=text, voice=voice, rate=rate, pitch=pitch
    )
    await communicate.save(output_path)

def build_voice_timeline(items, workdir, male_voice, female_voice):
    clips = []
    progress = st.progress(0, text="កំពុងបង្កើតសំឡេងខ្មែរ...")
    total = max(1, len(items))

    for index, item in enumerate(items):
        text = item.get("khmer", "").strip()
        if not text:
            continue
        voice, rate, pitch = choose_voice(item, male_voice, female_voice)
        clip_path = os.path.join(workdir, f"voice_{index:04d}.mp3")
        asyncio.run(save_tts(text, clip_path, voice, rate, pitch))
        clips.append((item, clip_path))
        progress.progress(int((index + 1) / total * 100),
                          text=f"បង្កើតសំឡេង {index + 1}/{total}")
    return clips

def make_dub_audio(clips, duration, workdir, music_path=None, music_percent=5):
    # Create dialogue clips positioned at their source timestamps.
    inputs = []
    filters = []
    labels = []
    for i, (item, path) in enumerate(clips):
        inputs += ["-i", path]
        delay = int(max(0, item["start"]) * 1000)
        label = f"a{i}"
        filters.append(
            f"[{i}:a]adelay={delay}|{delay},aresample=44100,"
            f"apad=pad_dur={duration}[{label}]"
        )
        labels.append(f"[{label}]")

    if not labels:
        raise ValueError("មិនមានសំឡេងខ្មែរសម្រាប់បង្កើតទេ។")

    filters.append(
        "".join(labels) +
        f"amix=inputs={len(labels)}:duration=longest:dropout_transition=0,"
        f"atrim=0:{duration},volume=1.0[voice]"
    )

    if music_path:
        inputs += ["-stream_loop", "-1", "-i", music_path]
        music_index = len(clips)
        music_volume = max(0.0, min(0.15, music_percent / 100.0))
        filters.append(
            f"[{music_index}:a]atrim=0:{duration},asetpts=PTS-STARTPTS,"
            f"volume={music_volume},afade=t=in:st=0:d=2,"
            f"afade=t=out:st={max(0, duration - 3)}:d=3[music]"
        )
        filters.append("[voice][music]amix=inputs=2:duration=longest:dropout_transition=0,"
                       f"atrim=0:{duration}[outa]")
        output_label = "[outa]"
    else:
        filters.append("[voice]anull[outa]")
        output_label = "[outa]"

    output_path = os.path.join(workdir, "khmer_dub_audio.m4a")
    run_ffmpeg(
        inputs + [
            "-filter_complex", ";".join(filters),
            "-map", output_label, "-t", str(duration),
            "-c:a", "aac", "-b:a", "192k", output_path
        ]
    )
    return output_path

def get_duration(path):
    result = subprocess.run(
        [get_ffmpeg(), "-i", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        raise ValueError("មិនអាចអានរយៈពេលវីដេអូបានទេ។")
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)

def export_video(video_path, audio_path, srt_text, workdir):
    srt_path = os.path.join(workdir, "khmer_subtitles.srt")
    with open(srt_path, "w", encoding="utf-8-sig") as f:
        f.write(srt_text)
    output_path = os.path.join(workdir, "Chinese_to_Khmer_Dubbed.mp4")
    # Subtitle is embedded as a selectable subtitle track.
    run_ffmpeg([
        "-i", video_path, "-i", audio_path, "-i", srt_path,
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-c:s", "mov_text", "-metadata:s:s:0", "language=khm",
        "-shortest", output_path
    ])
    return output_path

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ ការកំណត់")
    model_name = st.text_input("Gemini Model", value=get_model())
    st.caption("បើមាន Error 503 កម្មវិធីនឹងសាកល្បងឡើងវិញដោយស្វ័យប្រវត្តិ។")
    st.divider()
    st.markdown("**សំឡេងខ្មែរ**")
    male_voice_choice = st.selectbox("សំឡេងប្រុស", ["Piseth", "Piseth (default)"], index=0)
    female_voice_choice = st.selectbox("សំឡេងស្រី", ["Sreymom", "Sreymom (default)"], index=0)

male_voice = MALE_VOICE
female_voice = FEMALE_VOICE

# ---------- Upload ----------
st.subheader("1️⃣ អាប់ឡូតវីដេអូ")
uploaded_video = st.file_uploader(
    f"ជ្រើសរើសវីដេអូចិន (អតិបរមា {MAX_UPLOAD_MB} MB)",
    type=["mp4", "mov", "mkv", "webm"],
    key="video_upload"
)
music_file = st.file_uploader(
    "🎵 អាប់ឡូតតន្ត្រីផ្ទៃក្រោយ (អាចរំលងបាន)",
    type=["mp3", "wav", "m4a", "aac"],
    key="music_upload"
)

if uploaded_video:
    st.success(f"បានជ្រើសរើស៖ {uploaded_video.name} ({uploaded_video.size / 1024 / 1024:.1f} MB)")
    if uploaded_video.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"ឯកសារធំពេក។ សូមប្រើវីដេអូក្រោម {MAX_UPLOAD_MB} MB។")
        st.stop()

# ---------- Step 1: Transcription ----------
st.subheader("2️⃣ សម្គាល់សំឡេងចិន និងបែងចែកតួអង្គ")
if st.button("🔍 ចាប់ផ្តើមសម្គាល់សំឡេងចិន", disabled=uploaded_video is None):
    try:
        client = get_client()
        with tempfile.TemporaryDirectory() as workdir:
            video_path = os.path.join(workdir, uploaded_video.name)
            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())

            with st.spinner("កំពុងបញ្ជូនវីដេអូទៅ Gemini..."):
                gemini_file = upload_video_to_gemini(client, video_path)

            prompt = """
Analyze the Chinese video dialogue. Return ONLY valid JSON:
{
 "segments":[
  {
   "start":0.0,
   "end":2.5,
   "speaker_id":"S1",
   "gender":"male|female|unknown",
   "age_group":"child|adult|elderly|unknown",
   "emotion":"neutral|happy|sad|angry|crying|afraid|urgent",
   "chinese":"exact spoken Chinese dialogue"
  }
 ]
}
Rules:
- Use seconds for start/end, matching the video timeline.
- Keep each spoken sentence or short phrase as a separate segment.
- Assign stable speaker IDs (S1, S2...) to the same voice throughout the video.
- Estimate gender and age group from voice only when reasonably clear; otherwise use unknown.
- Do not guess family relationships. Do not invent dialogue.
- Exclude narration-free silence, sound effects, and music.
- Keep chronological order.
"""
            response = call_gemini_with_retry(
                client, model_name, [gemini_file, prompt]
            )
            data = parse_json_response(response.text)
            segments = normalize_segments(data)
            if not segments:
                raise ValueError("មិនរកឃើញប្រយោគចិនទេ។")
            st.session_state.segments = segments
            st.session_state.translated_segments = []
            st.success(f"រកឃើញប្រយោគចំនួន {len(segments)} និងតួអង្គប្រហែល {len(set(x['speaker_id'] for x in segments))} នាក់។")
    except Exception as e:
        st.error(f"មានបញ្ហា៖ {e}")

if st.session_state.segments:
    st.dataframe([
        {
            "Start": round(x["start"], 2),
            "End": round(x["end"], 2),
            "Speaker": x["speaker_id"],
            "Gender": x["gender"],
            "Age": x["age_group"],
            "Emotion": x["emotion"],
            "Chinese": x["chinese"]
        } for x in st.session_state.segments
    ], use_container_width=True)

# ---------- Step 2: Translation ----------
st.subheader("3️⃣ បកប្រែជាភាសាខ្មែរ")
if st.button("🇰🇭 បកប្រែទៅជាភាសាខ្មែរ", disabled=not st.session_state.segments):
    try:
        client = get_client()
        source = [
            {
                "start": x["start"], "end": x["end"],
                "speaker_id": x["speaker_id"], "gender": x["gender"],
                "age_group": x["age_group"], "emotion": x["emotion"],
                "chinese": x["chinese"]
            } for x in st.session_state.segments
        ]
        prompt = """
Translate the Chinese dialogue into natural, conversational Cambodian Khmer.
Return ONLY valid JSON:
{"segments":[{"khmer":"..."}]}
Rules:
- Keep the same number and order of segments as the input.
- Do not include Chinese or English unless it is a proper name that cannot be naturally translated.
- Use natural spoken Khmer suitable for dubbing a short drama.
- Preserve meaning, emotion, and character intent.
- Do not add explanations, speaker labels, or quotation marks.
Input JSON:
""" + json.dumps(source, ensure_ascii=False)
        with st.spinner("កំពុងបកប្រែ..."):
            response = call_gemini_with_retry(client, model_name, prompt)
        data = parse_json_response(response.text)
        translated = normalize_translated(data, st.session_state.segments)
        st.session_state.translated_segments = translated
        st.session_state.voice_script = "\n".join(
            f"[{x['speaker_id']}] {x['khmer']}" for x in translated
        )
        st.session_state.subtitle_srt = create_srt(translated)
        st.success("បកប្រែរួចរាល់។")
    except Exception as e:
        st.error(f"មានបញ្ហាក្នុងការបកប្រែ៖ {e}")

if st.session_state.translated_segments:
    st.text_area("ស្គ្រីបភាសាខ្មែរ (អាចកែសម្រួលបាន)", key="voice_script", height=250)
    st.download_button(
        "⬇️ ទាញយក Subtitle SRT",
        data=st.session_state.subtitle_srt.encode("utf-8-sig"),
        file_name="khmer_subtitles.srt",
        mime="application/x-subrip"
    )

# ---------- Step 3: Voice and music ----------
st.subheader("4️⃣ បង្កើតសំឡេងខ្មែរ និងតន្ត្រីផ្ទៃក្រោយ")
music_percent = st.slider(
    "កម្រិតសំឡេងតន្ត្រីផ្ទៃក្រោយ (%)",
    min_value=0, max_value=15, value=5,
    help="5% ជាកម្រិតទាបបំផុតដែលបានកំណត់ជាលំនាំដើម។ ជ្រើស 0 ដើម្បីបិទតន្ត្រី។"
)
if music_file:
    st.info(f"តន្ត្រី៖ {music_file.name}")
else:
    st.caption("មិនបានអាប់ឡូតតន្ត្រីទេ — វីដេអូនឹងមានតែសំឡេងនិយាយខ្មែរ។")

if st.button("🎙️ បង្កើតសំឡេង និងវីដេអូខ្មែរ", disabled=not st.session_state.translated_segments):
    try:
        with tempfile.TemporaryDirectory() as workdir:
            # Recreate the uploaded source file for this processing run.
            if uploaded_video is None:
                raise ValueError("សូមអាប់ឡូតវីដេអូដើមម្តងទៀត មុនបង្កើតវីដេអូចុងក្រោយ។")
            video_path = os.path.join(workdir, uploaded_video.name)
            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())

            duration = get_duration(video_path)
            music_path = None
            if music_file and music_percent > 0:
                music_path = os.path.join(workdir, music_file.name)
                with open(music_path, "wb") as f:
                    f.write(music_file.getbuffer())

            clips = build_voice_timeline(
                st.session_state.translated_segments,
                workdir, male_voice, female_voice
            )
            audio_path = make_dub_audio(
                clips, duration, workdir,
                music_path=music_path,
                music_percent=music_percent
            )
            srt_text = create_srt(st.session_state.translated_segments)
            output_path = export_video(video_path, audio_path, srt_text, workdir)

            with open(output_path, "rb") as f:
                st.session_state.dubbed_video = f.read()
            with open(audio_path, "rb") as f:
                st.session_state.dubbed_audio = f.read()
            st.success("🎉 បង្កើតវីដេអូខ្មែររួចរាល់!")
    except Exception as e:
        st.error(f"មិនអាចបង្កើតវីដេអូបានទេ៖ {e}")

# ---------- Output ----------
if st.session_state.dubbed_video:
    st.subheader("5️⃣ លទ្ធផល")
    st.video(st.session_state.dubbed_video)
    st.download_button(
        "⬇️ ទាញយកវីដេអូ MP4",
        data=st.session_state.dubbed_video,
        file_name="Chinese_to_Khmer_Dubbed.mp4",
        mime="video/mp4"
    )
    if st.session_state.dubbed_audio:
        st.download_button(
            "⬇️ ទាញយកសំឡេងខ្មែរ",
            data=st.session_state.dubbed_audio,
            file_name="khmer_dub_audio.m4a",
            mime="audio/mp4"
        )

st.divider()
st.caption(
    "ចំណាំ៖ សំឡេងមនុស្សចាស់/កុមារត្រូវបានប៉ាន់ប្រមាណដោយការកែ Rate និង Pitch "
    "លើសំឡេងខ្មែរដែលមានស្រាប់ មិនមែនជាសំឡេងកុមារ ឬមនុស្សចាស់ដើមទេ។ "
    "សូមប្រើវីដេអូ និងតន្ត្រីដែលអ្នកមានសិទ្ធិប្រើប្រាស់សម្រាប់ការរកប្រាក់។"
)
