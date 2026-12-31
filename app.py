import streamlit as st
import tempfile
import subprocess
import os
import re
import json
import time
import asyncio
import random
import hashlib
from pathlib import Path

import imageio_ffmpeg
import edge_tts
from google import genai

# =========================================================
# Chinese -> Khmer AI Dubbing Studio
# Duration-safe transcription, validated translation, safer dubbing
# =========================================================

st.set_page_config(
    page_title="Chinese → Khmer AI Dubbing Studio",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Chinese → Khmer AI Dubbing Studio")
st.caption("បកប្រែរឿងចិនទៅខ្មែរ • បង្កើតសំឡេង • Subtitle • Background Music")

st.markdown("""
<style>
.block-container {padding-top:1.1rem; max-width:1100px;}
.stButton button, .stDownloadButton button {width:100%; min-height:2.8rem;}
[data-testid="stFileUploader"] {width:100%;}
</style>
""", unsafe_allow_html=True)

MAX_UPLOAD_MB = 400
DEFAULT_MODEL = "gemini-3.8-flash"
MODEL_CHOICES = [
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]
MALE_VOICE = "km-KH-PisethNeural"
FEMALE_VOICE = "km-KH-SreymomNeural"

DEFAULTS = {
    "segments": [],
    "translated_segments": [],
    "voice_script": "",
    "subtitle_srt": "",
    "dubbed_video": None,
    "dubbed_audio": None,
    "translation_done": [],
    "translation_source_hash": "",
    "translation_model": "",
    "analysis_done": False,
    "video_duration": 0.0,
    "tts_warnings": [],
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------- General helpers ----------
def get_secret(name, default=""):
    try:
        value = st.secrets.get(name, default)
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name, default)


def get_client():
    key = get_secret("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "រកមិនឃើញ GEMINI_API_KEY ទេ។ សូមដាក់វានៅ Streamlit "
            "App → Settings → Secrets។ កុំដាក់ API Key ក្នុង GitHub។"
        )
    return genai.Client(api_key=key)


def get_ffmpeg():
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args, timeout=1800):
    result = subprocess.run(
        [get_ffmpeg(), "-y"] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-5000:])
    return result


def get_duration(path):
    result = subprocess.run(
        [get_ffmpeg(), "-i", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        raise ValueError("មិនអាចអានរយៈពេលវីដេអូ/សំឡេងបានទេ។")
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def fmt_srt_time(seconds):
    ms = int(round(max(0.0, float(seconds)) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def create_srt(items, duration=None):
    rows = []
    number = 0
    for item in items:
        phrase = str(item.get("khmer", "")).strip()
        if not phrase:
            continue
        start = max(0.0, float(item.get("start", 0)))
        end = max(start + 0.25, float(item.get("end", start + 2)))
        if duration is not None:
            if start >= duration:
                continue
            end = min(end, duration)
        if end <= start:
            continue
        number += 1
        rows.append(
            f"{number}\n{fmt_srt_time(start)} --> {fmt_srt_time(end)}\n{phrase}\n"
        )
    return "\n".join(rows)


def parse_json_response(raw_text):
    raw_text = (raw_text or "").strip()
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)
    try:
        return json.loads(raw_text)
    except Exception:
        match = re.search(r"\{.*\}|\[.*\]", raw_text, re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError("Gemini មិនបានផ្ញើ JSON ត្រឹមត្រូវទេ។")


def normalize_segments(data, duration):
    raw = data.get("segments", []) if isinstance(data, dict) else data
    cleaned = []
    for item in raw:
        try:
            start = max(0.0, float(item.get("start", 0)))
            end = max(start + 0.25, float(item.get("end", start + 2)))
            chinese = str(item.get("chinese", "")).strip()
            if not chinese or start >= duration:
                continue
            # Clip timestamps to the real uploaded video duration.
            end = min(end, duration)
            if end <= start:
                continue
            cleaned.append({
                "start": start,
                "end": end,
                "speaker_id": str(item.get("speaker_id", "S1")).strip() or "S1",
                "gender": str(item.get("gender", "unknown")).lower(),
                "age_group": str(item.get("age_group", "adult")).lower(),
                "emotion": str(item.get("emotion", "neutral")).lower(),
                "chinese": chinese,
            })
        except (TypeError, ValueError, AttributeError):
            continue
    cleaned.sort(key=lambda x: (x["start"], x["end"]))
    return cleaned


def source_hash(segments):
    raw = json.dumps(segments, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def api_error_message(exc):
    msg = str(exc)
    low = msg.lower()
    if "429" in low or "resource_exhausted" in low or "quota" in low:
        return (
            "Gemini API បានដល់កម្រិត Quota (429)។ សូមរង់ចាំ ឬពិនិត្យ "
            "Quota/Billing ក្នុង Google AI Studio។ Batch ដែលបានជោគជ័យមុននេះ "
            "នៅក្នុង Session ប្រសិនបើមិន Refresh/Restart App។"
        )
    if "404" in low or "not_found" in low:
        return "មិនអាចរកឃើញ Model នេះ ឬគណនី/API មិនមានសិទ្ធិប្រើ។ សូមជ្រើស Model ផ្សេង។ " + msg[:700]
    return msg[:1500]


def call_gemini(client, model, contents):
    for attempt in range(3):
        try:
            return client.models.generate_content(model=model, contents=contents)
        except Exception as exc:
            low = str(exc).lower()
            if "429" in low or "quota" in low or "resource_exhausted" in low:
                raise
            temporary = any(x in low for x in ["503", "500", "unavailable", "overloaded"])
            if not temporary or attempt == 2:
                raise
            time.sleep((2 ** attempt) + random.uniform(0.3, 1.0))


def upload_video_to_gemini(client, path):
    uploaded = client.files.upload(file=path)
    bar = st.progress(0, text="កំពុងផ្ទុកវីដេអូទៅ Gemini...")
    for i in range(120):
        current = client.files.get(name=uploaded.name)
        state = str(getattr(current, "state", "")).upper()
        if "ACTIVE" in state:
            bar.progress(100, text="វីដេអូរួចរាល់")
            return current
        if "FAILED" in state:
            raise RuntimeError("Gemini មិនអាចរៀបចំវីដេអូនេះបានទេ។")
        bar.progress(min(95, int((i + 1) / 120 * 95)))
        time.sleep(5)
    raise TimeoutError("ការរៀបចំវីដេអូចំណាយពេលយូរពេក។")


# ---------- Voice helpers ----------
def choose_voice(item):
    voice = FEMALE_VOICE if item.get("gender") == "female" else MALE_VOICE
    age = item.get("age_group", "adult")
    emotion = item.get("emotion", "neutral")
    rate, pitch = "+0%", "+0Hz"
    if age in ("elderly", "old", "senior"):
        rate, pitch = "-10%", "-5Hz"
    elif age in ("child", "young_child"):
        rate, pitch = "+6%", "+6Hz"
    if emotion in ("sad", "crying", "afraid"):
        rate = "-6%"
    elif emotion in ("angry", "urgent"):
        rate = "+6%"
    elif emotion in ("happy", "excited"):
        rate = "+4%"
    return voice, rate, pitch


async def save_tts(text, output_path, voice, rate, pitch):
    communicate = edge_tts.Communicate(
        text=text, voice=voice, rate=rate, pitch=pitch
    )
    await communicate.save(output_path)


def build_voice_clips(items, duration, workdir):
    clips = []
    warnings = []
    valid_items = [
        x for x in items
        if x.get("khmer", "").strip()
        and 0 <= float(x.get("start", 0)) < duration
    ]
    progress = st.progress(0, text="កំពុងបង្កើតសំឡេងខ្មែរ...")
    for index, item in enumerate(valid_items):
        phrase = item.get("khmer", "").strip()
        voice, rate, pitch = choose_voice(item)
        path = os.path.join(workdir, f"voice_{index:04d}.mp3")
        try:
            asyncio.run(save_tts(phrase, path, voice, rate, pitch))
            if not os.path.exists(path) or os.path.getsize(path) < 500:
                raise RuntimeError("ឯកសារសំឡេងទទេ ឬខូច")
            clip_duration = get_duration(path)
            clips.append({
                "item": item,
                "path": path,
                "duration": clip_duration,
            })
        except Exception as exc:
            warnings.append(
                f"ប្រយោគម៉ោង {float(item.get('start', 0)):.2f}s មិនអាចបង្កើតសំឡេងបាន៖ {str(exc)[:180]}"
            )
        progress.progress(
            int((index + 1) / max(1, len(valid_items)) * 100),
            text=f"កំពុងបង្កើតសំឡេង {index + 1}/{len(valid_items)}",
        )
    return clips, warnings


def make_dub_audio(clips, duration, workdir, music_path=None, music_percent=5):
    """
    Never trim a Khmer sentence to the next sentence's start.
    TTS clips are placed sequentially if they would overlap. The final mix is
    padded and trimmed to the exact source-video duration.
    """
    if not clips:
        raise ValueError("មិនមានសំឡេងខ្មែរដែលអាចប្រើបានទេ។")

    inputs = []
    filters = []
    labels = []
    previous_end = 0.0

    for i, clip in enumerate(clips):
        item = clip["item"]
        path = clip["path"]
        clip_len = float(clip["duration"])
        original_start = max(0.0, float(item.get("start", 0)))

        # Preserve the original start when possible; prevent overlapping speech.
        actual_start = max(original_start, previous_end)
        if actual_start >= duration:
            continue

        # Speed up modestly only when a clip would run beyond the video end.
        available = max(0.1, duration - actual_start)
        speed = min(1.35, max(1.0, clip_len / available))
        adjusted_len = clip_len / speed
        if actual_start + adjusted_len > duration:
            # Do not cut the sentence. Skip it rather than create truncated audio.
            continue

        input_index = len(inputs) // 2
        inputs += ["-i", path]
        label = f"v{i}"
        delay_ms = int(actual_start * 1000)
        filters.append(
            f"[{input_index}:a]atempo={speed:.4f},"
            f"asetpts=PTS-STARTPTS,volume=1.6,"
            f"adelay={delay_ms}|{delay_ms},aresample=48000[{label}]"
        )
        labels.append(f"[{label}]")
        previous_end = actual_start + adjusted_len

    if not labels:
        raise ValueError("មិនមានឃ្លាណាដែលអាចដាក់ក្នុងរយៈពេលវីដេអូបានទេ។")

    filters.append(
        "".join(labels)
        + f"amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0,"
        + f"apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[voice]"
    )
    output_label = "[voice]"

    if music_path and music_percent > 0:
        music_index = len(labels)
        inputs += ["-stream_loop", "-1", "-i", music_path]
        music_volume = min(0.15, max(0.0, music_percent / 100.0))
        filters.append(
            f"[{music_index}:a]atrim=0:{duration:.3f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,volume={music_volume:.3f},"
            f"afade=t=in:st=0:d=2,"
            f"afade=t=out:st={max(0, duration - 3):.3f}:d=3[music]"
        )
        filters.append(
            "[voice][music]amix=inputs=2:duration=longest:"
            "dropout_transition=0:weights='1 1':normalize=0,"
            f"apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[mixed]"
        )
        output_label = "[mixed]"

    filters.append(
        f"{output_label}alimiter=limit=0.95:attack=5:release=50,"
        f"apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[final]"
    )

    output_path = os.path.join(workdir, "khmer_dub_audio.m4a")
    run_ffmpeg(
        inputs + [
            "-filter_complex", ";".join(filters),
            "-map", "[final]",
            "-t", f"{duration:.3f}",
            "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
            output_path,
        ]
    )
    return output_path


def export_video(video_path, audio_path, srt_text, duration, workdir):
    srt_path = os.path.join(workdir, "khmer_subtitles.srt")
    with open(srt_path, "w", encoding="utf-8-sig") as f:
        f.write(srt_text)
    output_path = os.path.join(workdir, "Chinese_to_Khmer_Dubbed.mp4")
    # Do not use -shortest: it can unexpectedly truncate the video.
    run_ffmpeg([
        "-i", video_path, "-i", audio_path, "-i", srt_path,
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-c:s", "mov_text", "-metadata:s:s:0", "language=khm",
        "-t", f"{duration:.3f}",
        "-movflags", "+faststart",
        output_path,
    ])
    return output_path


# ---------- Sidebar settings ----------
with st.sidebar:
    st.header("⚙️ ការកំណត់")
    st.markdown("**Gemini Model**")
    selected_model = st.selectbox(
        "ជ្រើសរើស Model",
        MODEL_CHOICES,
        index=MODEL_CHOICES.index(DEFAULT_MODEL),
        help="បើ Model មួយមិនមានសិទ្ធិប្រើ សូមសាកល្បងជម្រើសផ្សេង។",
    )
    custom_model = st.text_input(
        "ឬបញ្ចូល Model Name ផ្ទាល់ (ទុកទទេដើម្បីប្រើជម្រើសខាងលើ)",
        value="",
        placeholder="ឧ. model-name ដែលគណនីអ្នកអាចប្រើបាន",
    )
    model_name = custom_model.strip() or selected_model
    batch_size = st.select_slider(
        "ចំនួនប្រយោគក្នុង ១ Request",
        options=[5, 10, 15, 20, 25, 30],
        value=20,
    )
    st.caption("Quota 429៖ App នឹងឈប់ភ្លាមៗ មិន Retry ដដែលៗទេ។")
    st.divider()
    st.markdown("**សំឡេងខ្មែរ**")
    st.caption("ប្រុស៖ Piseth • ស្រី៖ Sreymom")
    st.caption("ការកែ Pitch/Rate សម្រាប់អាយុ គ្រាន់តែជាការប៉ាន់ប្រមាណ។")


# ---------- Upload ----------
st.subheader("1️⃣ អាប់ឡូតវីដេអូ")
uploaded_video = st.file_uploader(
    f"ជ្រើសរើសវីដេអូចិន (អតិបរមា {MAX_UPLOAD_MB} MB)",
    type=["mp4", "mov", "mkv", "webm"],
    key="video_upload",
)
music_file = st.file_uploader(
    "🎵 តន្ត្រីផ្ទៃក្រោយ (អាចរំលងបាន)",
    type=["mp3", "wav", "m4a", "aac"],
    key="music_upload",
)

if uploaded_video:
    st.success(
        f"បានជ្រើសរើស៖ {uploaded_video.name} "
        f"({uploaded_video.size / 1024 / 1024:.1f} MB)"
    )
    if uploaded_video.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"ឯកសារធំពេក។ សូមប្រើក្រោម {MAX_UPLOAD_MB} MB។")
        st.stop()


# ---------- Step 1: Analyze dialogue ----------
st.subheader("2️⃣ សម្គាល់សំឡេងចិន និងបែងចែកតួអង្គ")
if st.button("🔍 ចាប់ផ្តើមសម្គាល់សំឡេងចិន", disabled=uploaded_video is None):
    try:
        client = get_client()
        with tempfile.TemporaryDirectory() as workdir:
            video_path = os.path.join(workdir, uploaded_video.name)
            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())
            duration = get_duration(video_path)
            st.session_state.video_duration = duration

            with st.spinner("កំពុងបញ្ជូនវីដេអូទៅ Gemini..."):
                gemini_file = upload_video_to_gemini(client, video_path)

            prompt = f"""
Analyze the Chinese spoken dialogue in this video.
The exact source video duration is {duration:.3f} seconds.
Return ONLY valid JSON:
{{"segments":[{{"start":0.0,"end":2.5,"speaker_id":"S1",
"gender":"male|female|unknown","age_group":"child|adult|elderly|unknown",
"emotion":"neutral|happy|sad|angry|crying|afraid|urgent",
"chinese":"exact spoken Chinese dialogue"}}]}}
Strict rules:
- All timestamps MUST be on the original video timeline.
- Every start must be >= 0 and strictly less than {duration:.3f}.
- Every end must be greater than start and MUST NOT exceed {duration:.3f}.
- Never create timestamps after the end of this video.
- Keep each spoken sentence or short phrase as a separate segment.
- Assign stable speaker IDs to the same voice.
- Estimate gender/age only when reasonably clear; otherwise unknown.
- Do not invent dialogue or relationships.
- Exclude silence, sound effects and music.
- Keep chronological order.
"""
            response = call_gemini(client, model_name, [gemini_file, prompt])
            segments = normalize_segments(parse_json_response(response.text), duration)
            if not segments:
                raise ValueError("មិនរកឃើញប្រយោគចិននៅក្នុងវីដេអូទេ។")

            st.session_state.segments = segments
            st.session_state.translated_segments = []
            st.session_state.translation_done = []
            st.session_state.translation_source_hash = source_hash(segments)
            st.session_state.translation_model = model_name
            st.session_state.voice_script = ""
            st.session_state.subtitle_srt = ""
            st.session_state.dubbed_video = None
            st.session_state.dubbed_audio = None
            st.session_state.analysis_done = True
            st.success(
                f"រកឃើញ {len(segments)} ប្រយោគ។ "
                f"រយៈពេលវីដេអូ៖ {duration:.2f} វិនាទី។"
            )
    except Exception as exc:
        st.error("មានបញ្ហា៖ " + api_error_message(exc))

if st.session_state.segments:
    st.caption(
        f"រយៈពេលវីដេអូដែលបានកត់ត្រា៖ "
        f"{st.session_state.video_duration:.2f} វិនាទី"
    )
    st.dataframe([
        {
            "Start": round(x["start"], 2),
            "End": round(x["end"], 2),
            "Speaker": x["speaker_id"],
            "Gender": x["gender"],
            "Age": x["age_group"],
            "Emotion": x["emotion"],
            "Chinese": x["chinese"],
        }
        for x in st.session_state.segments
    ], use_container_width=True)
    st.download_button(
        "⬇️ ទាញយកបញ្ជីសំឡេងចិន (JSON Backup)",
        data=json.dumps(st.session_state.segments, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="chinese_segments_backup.json",
        mime="application/json",
    )


# ---------- Step 2: Chunked translation with strict ID validation ----------
st.subheader("3️⃣ បកប្រែជាភាសាខ្មែរ")
if st.session_state.segments:
    total_segments = len(st.session_state.segments)
    current_hash = source_hash(st.session_state.segments)
    if st.session_state.translation_source_hash != current_hash:
        st.session_state.translation_done = []
        st.session_state.translated_segments = []
        st.session_state.translation_source_hash = current_hash

    chunks = [
        list(range(i, min(i + batch_size, total_segments)))
        for i in range(0, total_segments, batch_size)
    ]
    completed = set(st.session_state.translation_done)
    st.caption(
        f"Model: {model_name} • {len(chunks)} Batch • "
        f"បានបកប្រែរួច {len(completed)}/{len(chunks)} Batch"
    )
    st.progress(len(completed) / max(1, len(chunks)))

    if st.button("🇰🇭 បកប្រែ / បន្តពី Batch ដែលនៅសល់"):
        try:
            client = get_client()
            translated_by_index = {
                item.get("_source_index", i): item
                for i, item in enumerate(st.session_state.translated_segments)
            }
            progress = st.progress(0, text="កំពុងបកប្រែជាភាសាខ្មែរ...")
            for chunk_no, indexes in enumerate(chunks):
                if chunk_no in completed:
                    continue

                batch = [st.session_state.segments[i] for i in indexes]
                source = [
                    {
                        "id": indexes[j],
                        "speaker_id": item["speaker_id"],
                        "gender": item["gender"],
                        "age_group": item["age_group"],
                        "emotion": item["emotion"],
                        "chinese": item["chinese"],
                    }
                    for j, item in enumerate(batch)
                ]
                prompt = """
Translate the Chinese dialogue into natural conversational Cambodian Khmer.
Return ONLY valid JSON in this exact shape:
{"segments":[{"id":0,"khmer":"..."}]}
Rules:
- Translate every item exactly once.
- Preserve the same IDs; do not omit, duplicate, or change IDs.
- Use natural spoken Cambodian Khmer suitable for dubbing a short drama.
- Do not use Chinese or English except unavoidable proper names.
- Preserve meaning, emotion and character intent.
- Do not add explanations or speaker labels.
Input:
""" + json.dumps(source, ensure_ascii=False)

                response = call_gemini(client, model_name, prompt)
                data = parse_json_response(response.text)
                raw = data.get("segments", []) if isinstance(data, dict) else data
                returned = {}
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    try:
                        item_id = int(item.get("id"))
                    except (TypeError, ValueError):
                        continue
                    if item_id in returned:
                        raise ValueError(f"Gemini បានផ្ញើ ID {item_id} ស្ទួន។")
                    returned[item_id] = str(item.get("khmer", "")).strip()

                missing = [idx for idx in indexes if not returned.get(idx)]
                extra = [idx for idx in returned if idx not in indexes]
                if missing or extra:
                    raise ValueError(
                        f"Batch {chunk_no + 1} មិនពេញលេញ។ "
                        f"ID បាត់៖ {missing}; ID មិនត្រូវការ៖ {extra}។ "
                        "Batch នេះមិនត្រូវបានសម្គាល់ថាជោគជ័យទេ។ សូមចុចបន្តម្ដងទៀត។"
                    )

                for source_index, src in zip(indexes, batch):
                    translated_by_index[source_index] = {
                        **src,
                        "khmer": returned[source_index],
                        "_source_index": source_index,
                    }

                st.session_state.translated_segments = [
                    translated_by_index[i] for i in sorted(translated_by_index)
                ]
                st.session_state.translation_done.append(chunk_no)
                completed.add(chunk_no)
                progress.progress(
                    len(completed) / len(chunks),
                    text=f"បានបកប្រែ Batch {chunk_no + 1}/{len(chunks)}",
                )

            st.session_state.translated_segments = [
                {k: v for k, v in item.items() if k != "_source_index"}
                for item in st.session_state.translated_segments
            ]
            st.session_state.voice_script = "\n".join(
                f"[{x['speaker_id']}] {x['khmer']}"
                for x in st.session_state.translated_segments
            )
            st.session_state.subtitle_srt = create_srt(
                st.session_state.translated_segments,
                st.session_state.video_duration or None,
            )
            if len(st.session_state.translation_done) == len(chunks):
                st.success("បកប្រែរួចរាល់ទាំងអស់!")
            else:
                st.warning("បានរក្សាទុក Batch ដែលជោគជ័យ។ អ្នកអាចចុចបន្តពេលក្រោយ។")
        except Exception as exc:
            st.error("បញ្ហាក្នុងការបកប្រែ៖ " + api_error_message(exc))
            st.warning(
                "Batch ដែលបានបកប្រែជោគជ័យមុននេះត្រូវបានរក្សាទុកក្នុង Session។ "
                "សូមកុំ Refresh ឬ Restart App ហើយចុចបន្តក្រោយពេលបញ្ហាត្រូវបានដោះស្រាយ។"
            )

if st.session_state.translated_segments:
    st.text_area(
        "ស្គ្រីបភាសាខ្មែរ (អាចកែសម្រួលបាន)",
        key="voice_script",
        height=260,
    )
    edited_lines = st.session_state.voice_script.splitlines()
    if len(edited_lines) == len(st.session_state.translated_segments):
        for i, line in enumerate(edited_lines):
            st.session_state.translated_segments[i]["khmer"] = re.sub(
                r"^\[[^\]]+\]\s*", "", line
            ).strip()
        st.session_state.subtitle_srt = create_srt(
            st.session_state.translated_segments,
            st.session_state.video_duration or None,
        )
    st.download_button(
        "⬇️ ទាញយក Subtitle SRT",
        data=st.session_state.subtitle_srt.encode("utf-8-sig"),
        file_name="khmer_subtitles.srt",
        mime="application/x-subrip",
    )
    st.download_button(
        "⬇️ Backup ស្គ្រីប និង Progress (JSON)",
        data=json.dumps({
            "segments": st.session_state.segments,
            "translated_segments": st.session_state.translated_segments,
            "translation_done": st.session_state.translation_done,
            "model": model_name,
            "video_duration": st.session_state.video_duration,
        }, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="khmer_translation_backup.json",
        mime="application/json",
    )


# ---------- Step 3: Generate dubbing ----------
st.subheader("4️⃣ បង្កើតសំឡេងខ្មែរ និងតន្ត្រីផ្ទៃក្រោយ")
music_percent = st.slider(
    "កម្រិតសំឡេងតន្ត្រី (%)",
    min_value=0,
    max_value=15,
    value=5,
    help="កំណត់លំនាំដើម 5%។ ជ្រើស 0 ដើម្បីបិទតន្ត្រី។",
)
if music_file:
    st.info(f"តន្ត្រី៖ {music_file.name}")
else:
    st.caption("មិនបានអាប់ឡូតតន្ត្រីទេ។")

ready = (
    bool(st.session_state.translated_segments)
    and len(st.session_state.translated_segments) == len(st.session_state.segments)
    and all(x.get("khmer", "").strip() for x in st.session_state.translated_segments)
    and len(st.session_state.translation_done) > 0
)
if st.button(
    "🎙️ បង្កើតសំឡេង និងវីដេអូខ្មែរ",
    disabled=not ready or uploaded_video is None,
):
    try:
        with tempfile.TemporaryDirectory() as workdir:
            video_path = os.path.join(workdir, uploaded_video.name)
            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())
            duration = get_duration(video_path)
            st.session_state.video_duration = duration

            # Reject stale analysis/translation that belongs to a different duration.
            if st.session_state.segments and max(
                float(x.get("start", 0)) for x in st.session_state.segments
            ) >= duration:
                raise ValueError(
                    "ម៉ោងក្នុងបញ្ជីសំឡេងលើសពីវីដេអូបច្ចុប្បន្ន។ "
                    "សូមចុចសម្គាល់សំឡេងចិនម្ដងទៀតសម្រាប់វីដេអូនេះ។"
                )

            music_path = None
            if music_file and music_percent > 0:
                music_path = os.path.join(workdir, music_file.name)
                with open(music_path, "wb") as f:
                    f.write(music_file.getbuffer())

            clips, warnings = build_voice_clips(
                st.session_state.translated_segments, duration, workdir
            )
            if not clips:
                raise ValueError("មិនអាចបង្កើតសំឡេងខ្មែរបានទេ។ សូមពិនិត្យអ៊ីនធឺណិត និង Edge TTS។")

            audio_path = make_dub_audio(
                clips, duration, workdir, music_path, music_percent
            )
            srt_text = create_srt(st.session_state.translated_segments, duration)
            output_path = export_video(
                video_path, audio_path, srt_text, duration, workdir
            )
            st.session_state.dubbed_video = Path(output_path).read_bytes()
            st.session_state.dubbed_audio = Path(audio_path).read_bytes()
            st.session_state.tts_warnings = warnings

            st.success(
                f"🎉 បង្កើតវីដេអូខ្មែររួចរាល់! "
                f"រយៈពេលវីដេអូ៖ {duration:.2f} វិនាទី។ "
                f"បានបង្កើតសំឡេង {len(clips)}/{len(st.session_state.translated_segments)} ឃ្លា។"
            )
            if warnings:
                st.warning("មានឃ្លាខ្លះបង្កើតសំឡេងមិនបាន៖")
                for warning in warnings:
                    st.write("- " + warning)
    except Exception as exc:
        st.error("មិនអាចបង្កើតវីដេអូបានទេ៖ " + api_error_message(exc))


# ---------- Outputs ----------
if st.session_state.dubbed_video:
    st.subheader("5️⃣ លទ្ធផល")
    st.video(st.session_state.dubbed_video)
    st.download_button(
        "⬇️ ទាញយកវីដេអូ MP4",
        data=st.session_state.dubbed_video,
        file_name="Chinese_to_Khmer_Dubbed.mp4",
        mime="video/mp4",
    )
    if st.session_state.dubbed_audio:
        st.download_button(
            "⬇️ ទាញយកសំឡេងខ្មែរ",
            data=st.session_state.dubbed_audio,
            file_name="khmer_dub_audio.m4a",
            mime="audio/mp4",
        )
    if st.session_state.tts_warnings:
        st.warning("សូមពិនិត្យបញ្ជីឃ្លាដែលបង្កើតសំឡេងមិនបានខាងលើ។")

st.divider()
st.caption(
    "ចំណាំ៖ Progress បកប្រែរក្សាទុកក្នុង Session របស់ App ខណៈ Session នៅដំណើរការ។ "
    "សូមទាញយក JSON Backup ជាប្រចាំ ព្រោះវាមិនមែនជា Cloud Database អចិន្ត្រៃយ៍ទេ។ "
    "សំឡេងកុមារ/មនុស្សចាស់ប្រើការកែ Rate/Pitch ប៉ុណ្ណោះ។ "
    "សូមប្រើវីដេអូ និងតន្ត្រីដែលអ្នកមានសិទ្ធិប្រើប្រាស់។"
)
