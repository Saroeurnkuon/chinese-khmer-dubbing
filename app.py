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
import math
from pathlib import Path

import imageio_ffmpeg
import edge_tts
from google import genai

# ============================================================
# Chinese -> Khmer AI Dubbing Studio
# Full replacement: timestamp-safe dubbing + original ambience
# ============================================================

st.set_page_config(
    page_title="Chinese → Khmer AI Dubbing Studio",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Chinese → Khmer AI Dubbing Studio")
st.caption("បកប្រែរឿងចិនទៅខ្មែរ • សំឡេងតាមពេលវេលា • Subtitle • រក្សាសំឡេងបរិយាកាសដើម")

st.markdown("""
<style>
.block-container {padding-top:1.1rem; max-width:1150px;}
.stButton button, .stDownloadButton button {width:100%; min-height:2.8rem;}
[data-testid="stFileUploader"] {width:100%;}
</style>
""", unsafe_allow_html=True)

MAX_UPLOAD_MB = 400
MODEL_CHOICES = MODEL_CHOICES = [
    "gemini-3.5-flash-lite",
]
DEFAULT_MODEL = MODEL_CHOICES[0]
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
    "analysis_video_hash": "",
    "video_duration": 0.0,
    "tts_warnings": [],
    "tts_success_count": 0,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -------------------- General helpers --------------------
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
            "រកមិនឃើញ GEMINI_API_KEY ទេ។ សូមដាក់វានៅ Streamlit App → "
            "Settings → Secrets។ កុំដាក់ API Key ក្នុង GitHub។"
        )
    return genai.Client(api_key=key)


def get_ffmpeg():
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args, timeout=2400):
    result = subprocess.run(
        [get_ffmpeg(), "-hide_banner", "-y"] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-7000:])
    return result


def get_duration(path):
    result = subprocess.run(
        [get_ffmpeg(), "-hide_banner", "-i", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        raise ValueError("មិនអាចអានរយៈពេលឯកសារបានទេ។")
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def file_sha256(uploaded_file):
    h = hashlib.sha256()
    uploaded_file.seek(0)
    for block in iter(lambda: uploaded_file.read(1024 * 1024), b""):
        h.update(block)
    uploaded_file.seek(0)
    return h.hexdigest()


def safe_filename(name, fallback):
    base = Path(name).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    return base or fallback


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
    """
    Robust JSON parser:
    - Removes Markdown code fences.
    - Repairs invalid backslash escapes.
    - Extracts JSON object or array.
    - Raises a readable error if parsing still fails.
    """
    if not raw_text:
        raise ValueError("Gemini មិនបានផ្ញើលទ្ធផលមកទេ។")

    text = str(raw_text).strip()

    # Remove Markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)

    # Remove BOM and invisible leading characters
    text = text.lstrip("\ufeff\u200b\u2060").strip()

    # Extract JSON object or array if extra text exists
    start_positions = [
        pos for pos in (text.find("{"), text.find("["))
        if pos >= 0
    ]

    if start_positions:
        start = min(start_positions)
        text = text[start:]

    # Repair invalid Unicode escape sequences such as \uXXXX
    text = re.sub(
        r"\\u(?![0-9a-fA-F]{4})",
        r"\\\\u",
        text
    )

    # Repair other invalid JSON backslash escapes
    text = re.sub(
        r'\\(?!["\\/bfnrtu])',
        r"\\\\",
        text
    )

    # First attempt: parse complete response
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Second attempt: extract the first complete JSON object/array
    decoder = json.JSONDecoder()

    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            result, _ = decoder.raw_decode(text[index:])
            return result
        except json.JSONDecodeError:
            continue

    raise ValueError(
        "Gemini បានផ្ញើ JSON មិនត្រឹមត្រូវ។ "
        "សូមចុចបកប្រែម្ដងទៀត។"
    )



def normalize_segments(data, duration):
    raw = data.get("segments", []) if isinstance(data, dict) else data
    cleaned = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            start = max(0.0, float(item.get("start", 0)))
            end = float(item.get("end", start + 2))
            chinese = str(item.get("chinese", "")).strip()
            if not chinese or start >= duration:
                continue
            end = min(max(start + 0.25, end), duration)
            if end <= start:
                continue
            cleaned.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "speaker_id": str(item.get("speaker_id", "S1")).strip() or "S1",
                "gender": str(item.get("gender", "unknown")).lower(),
                "age_group": str(item.get("age_group", "adult")).lower(),
                "emotion": str(item.get("emotion", "neutral")).lower(),
                "chinese": chinese,
            })
        except (TypeError, ValueError):
            continue
    cleaned.sort(key=lambda x: (x["start"], x["end"]))
    # Remove exact duplicate dialogue/timestamps from model output.
    unique = []
    seen = set()
    for item in cleaned:
        sig = (round(item["start"], 2), round(item["end"], 2), item["chinese"])
        if sig not in seen:
            seen.add(sig)
            unique.append(item)
    return unique


def source_hash(segments):
    raw = json.dumps(segments, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def api_error_message(exc):
    msg = str(exc)
    low = msg.lower()
    if "429" in low or "resource_exhausted" in low or "quota" in low:
        return (
            "Gemini API បានដល់កម្រិត Quota (429)។ សូមរង់ចាំ ឬពិនិត្យ "
            "Quota/Billing ក្នុង Google AI Studio។ Batch ដែលជោគជ័យមុននេះ "
            "នៅក្នុង Session ប្រសិនបើមិន Refresh/Restart App។"
        )
    if "404" in low or "not_found" in low:
        return "រកមិនឃើញ Model ឬគណនីមិនមានសិទ្ធិប្រើ។ សូមជ្រើស Model ផ្សេង។ " + msg[:700]
    return msg[:1800]



def call_gemini(client, model, contents):
    for attempt in range(3):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config={
                    "response_mime_type": "application/json"
                }
            )

        except Exception as exc:
            low = str(exc).lower()

            if any(x in low for x in [
                "429", "quota", "resource_exhausted"
            ]):
                raise

            temporary = any(x in low for x in [
                "503", "500", "unavailable", "overloaded"
            ])

            if not temporary or attempt == 2:
                raise

            time.sleep(
                (2 ** attempt) + random.uniform(0.3, 1.0)
            )



def upload_video_to_gemini(client, path):
    uploaded = client.files.upload(file=path)
    bar = st.progress(0, text="កំពុងផ្ទុកវីដេអូទៅ Gemini...")
    for i in range(180):
        current = client.files.get(name=uploaded.name)
        state_obj = getattr(current, "state", "")
        state = str(getattr(state_obj, "name", state_obj)).upper()
        if "ACTIVE" in state:
            bar.progress(100, text="វីដេអូរួចរាល់")
            return current
        if "FAILED" in state:
            raise RuntimeError("Gemini មិនអាចរៀបចំវីដេអូនេះបានទេ។")
        bar.progress(min(95, int((i + 1) / 180 * 95)))
        time.sleep(5)
    raise TimeoutError("Gemini ចំណាយពេលរៀបចំវីដេអូយូរពេក។")


# -------------------- TTS helpers --------------------
def choose_voice(item):
    voice = FEMALE_VOICE if item.get("gender") == "female" else MALE_VOICE
    age = item.get("age_group", "adult")
    emotion = item.get("emotion", "neutral")
    rate, pitch = "+0%", "+0Hz"
    if age in ("elderly", "old", "senior"):
        rate, pitch = "-8%", "-3Hz"
    elif age in ("child", "young_child"):
        rate, pitch = "+5%", "+4Hz"
    if emotion in ("sad", "crying", "afraid"):
        rate = "-5%"
    elif emotion in ("angry", "urgent"):
        rate = "+5%"
    elif emotion in ("happy", "excited"):
        rate = "+3%"
    return voice, rate, pitch


async def save_tts(text, output_path, voice, rate, pitch):
    communicate = edge_tts.Communicate(
        text=text, voice=voice, rate=rate, pitch=pitch
    )
    await communicate.save(output_path)


def atempo_chain(speed):
    # FFmpeg atempo accepts 0.5..2.0 per filter; keep speed conservative.
    speed = max(1.0, min(1.8, float(speed)))
    factors = []
    remaining = speed
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    factors.append(remaining)
    return ",".join(f"atempo={x:.5f}" for x in factors)


def build_voice_clips(items, duration, workdir):
    clips = []
    warnings = []
    valid_items = [
        x for x in items
        if str(x.get("khmer", "")).strip()
        and 0 <= float(x.get("start", 0)) < duration
    ]
    progress = st.progress(0, text="កំពុងបង្កើតសំឡេងខ្មែរ...")
    for index, item in enumerate(valid_items):
        phrase = str(item.get("khmer", "")).strip()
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
                f"ម៉ោង {float(item.get('start', 0)):.2f}s៖ {str(exc)[:180]}"
            )
        progress.progress(
            int((index + 1) / max(1, len(valid_items)) * 100),
            text=f"បង្កើតសំឡេង {index + 1}/{len(valid_items)}",
        )
    return clips, warnings


def make_voice_track(clips, duration, workdir, max_rate=1.65):
    """
    Place each utterance at its source timestamp.
    If it exceeds the space before the next utterance, modestly speed it up.
    It is never silently discarded: an unfit phrase raises a visible warning.
    """
    inputs = []
    filters = []
    labels = []
    warnings = []
    accepted = 0

    for i, clip in enumerate(clips):
        item = clip["item"]
        start = max(0.0, float(item.get("start", 0)))
        if start >= duration:
            warnings.append(f"ឃ្លា {i + 1}: ម៉ោងចាប់ផ្តើមលើសរយៈពេលវីដេអូ។")
            continue

        # Find next later dialogue start. Allow a small 0.08s safety gap.
        later_starts = [
            float(other["item"].get("start", 0))
            for other in clips[i + 1:]
            if float(other["item"].get("start", 0)) > start + 0.03
        ]
        next_start = min(later_starts) if later_starts else duration
        slot = min(duration - start, max(0.25, next_start - start - 0.08))
        clip_len = float(clip["duration"])
        speed = max(1.0, clip_len / slot)
        if speed > max_rate:
            # Retain phrase instead of dropping it; use max rate and flag overlap risk.
            speed = max_rate
            warnings.append(
                f"ឃ្លា {i + 1} នៅ {start:.2f}s វែងជាងចន្លោះពេល។ "
                "បានបង្កើនល្បឿនដល់កម្រិតកំណត់; អាចជិតឃ្លាបន្ទាប់។"
            )

        input_index = len(inputs) // 2
        inputs += ["-i", clip["path"]]
        label = f"voice{accepted}"
        delay_ms = int(round(start * 1000))
        filters.append(
            f"[{input_index}:a]{atempo_chain(speed)},"
            f"asetpts=PTS-STARTPTS,aresample=48000,"
            f"adelay={delay_ms}:all=1,volume=1.35[{label}]"
        )
        labels.append(f"[{label}]")
        accepted += 1

    if not labels:
        raise ValueError("មិនមានឃ្លាដែលអាចបង្កើតសំឡេងបានទេ។")

    filters.append(
        "".join(labels)
        + f"amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0,"
        + f"apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[voice]"
    )
    voice_path = os.path.join(workdir, "khmer_voice_track.m4a")
    run_ffmpeg(
        inputs + [
            "-filter_complex", ";".join(filters),
            "-map", "[voice]", "-t", f"{duration:.3f}",
            "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
            voice_path,
        ]
    )
    return voice_path, warnings, accepted


def mix_audio_tracks(video_path, voice_path, duration, workdir,
                     original_percent=28, music_path=None, music_percent=2):
    """
    Keep source ambience/effects at a low level throughout.
    Original source audio is gently reduced while Khmer speech is active
    using sidechain compression, rather than being completely removed.
    """
    inputs = ["-i", video_path, "-i", voice_path]
    filters = [
        "[0:a]aresample=48000,volume={:.4f}[original]".format(
            max(0.0, min(1.0, original_percent / 100.0))
        ),
        "[1:a]aresample=48000,volume=1.0[voice]",
        # Voice triggers gentle ducking of original audio; ambience remains audible.
        "[original][voice]sidechaincompress="
        "threshold=0.025:ratio=5:attack=25:release=450:"
        "makeup=1: knee=2:detection=rms[ducked]",
        "[ducked][voice]amix=inputs=2:duration=longest:"
        "dropout_transition=0:weights='1 1':normalize=0[base]",
    ]
    output_label = "[base]"

    if music_path and music_percent > 0:
        music_index = 2
        inputs += ["-stream_loop", "-1", "-i", music_path]
        vol = max(0.0, min(0.05, music_percent / 100.0))
        filters.extend([
            f"[{music_index}:a]atrim=0:{duration:.3f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,volume={vol:.4f},"
            f"afade=t=in:st=0:d=2,"
            f"afade=t=out:st={max(0, duration - 3):.3f}:d=3[music]",
            "[base][music]amix=inputs=2:duration=longest:"
            "dropout_transition=0:normalize=0[mixed]",
        ])
        output_label = "[mixed]"

    filters.append(
        f"{output_label}alimiter=limit=0.95:attack=5:release=50,"
        f"apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[final]"
    )
    output_path = os.path.join(workdir, "khmer_dub_audio.m4a")
    run_ffmpeg(
        inputs + [
            "-filter_complex", ";".join(filters),
            "-map", "[final]", "-t", f"{duration:.3f}",
            "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
            output_path,
        ]
    )
    return output_path



def export_video(video_path, audio_path, srt_text, duration, workdir,
                 burn_subtitles=False):
    srt_path = os.path.join(workdir, "khmer_subtitles.srt")

    with open(srt_path, "w", encoding="utf-8-sig") as f:
        f.write(srt_text or "")

    output_path = os.path.join(
        workdir, "Chinese_to_Khmer_Dubbed.mp4"
    )

    # Add ALL input files before applying -map options.
    args = [
        "-i", video_path,
        "-i", audio_path,
    ]

    has_subtitles = bool((srt_text or "").strip())

    if has_subtitles:
        args += ["-i", srt_path]

    # Stream mapping comes after all input files.
    args += [
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-t", f"{duration:.3f}",
        "-movflags", "+faststart",
    ]

    # Add selectable Khmer subtitle track.
    if has_subtitles:
        args += [
            "-map", "2:0",
            "-c:s", "mov_text",
            "-metadata:s:s:0", "language=khm",
        ]

    args.append(output_path)

    run_ffmpeg(args)

    return output_path



# -------------------- Sidebar --------------------
with st.sidebar:
    st.header("⚙️ ការកំណត់")
    selected_model = st.selectbox(
        "Gemini Model", MODEL_CHOICES, index=0,
        help="ប្រសិនបើ Model មិនអាចប្រើបាន សូមសាកល្បង Model ផ្សេង។",
    )
    custom_model = st.text_input(
        "Model Name ផ្ទាល់ (ជាជម្រើស)",
        value="",
        placeholder="បញ្ចូលឈ្មោះ Model ដែល API Key អ្នកអាចប្រើបាន",
    )
    model_name = custom_model.strip() or selected_model
    batch_size = st.select_slider(
        "ចំនួនប្រយោគក្នុង ១ Request",
        options=[5, 10, 15, 20, 25, 30],
        value=15,
    )
    st.divider()
    st.markdown("**សំឡេងខ្មែរ**")
    st.caption("ប្រុស៖ Piseth • ស្រី៖ Sreymom")
    st.caption("ប្រព័ន្ធកំណត់តាម gender ដែល Gemini សម្គាល់។")
    st.divider()
    original_percent = st.slider(
        "សំឡេងបរិយាកាសដើម (%)",
        min_value=0, max_value=60, value=28,
        help="បន្ថយសំឡេងចិន/សំឡេងដើម ប៉ុន្តែរក្សាបរិយាកាស និង Sound Effects។",
    )
    music_percent = st.slider(
        "តន្ត្រីផ្ទៃក្រោយ (%)",
        min_value=0, max_value=5, value=2,
        help="កំណត់អតិបរមា 5% ដើម្បីឱ្យតន្ត្រីឮតិច។",
    )


# -------------------- Upload --------------------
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

current_video_hash = file_sha256(uploaded_video) if uploaded_video else ""
if uploaded_video:
    st.success(
        f"បានជ្រើសរើស៖ {uploaded_video.name} "
        f"({uploaded_video.size / 1024 / 1024:.1f} MB)"
    )
    if uploaded_video.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"ឯកសារធំពេក។ សូមប្រើក្រោម {MAX_UPLOAD_MB} MB។")
        st.stop()

    # Prevent old transcript/translation from being reused with a different video.
    if st.session_state.analysis_video_hash and (
        st.session_state.analysis_video_hash != current_video_hash
    ):
        st.warning("អ្នកបានប្តូរវីដេអូ។ សូមវិភាគវីដេអូថ្មីម្តងទៀត មុនបកប្រែ/បង្កើតសំឡេង។")
        for key, value in {
            "segments": [], "translated_segments": [], "voice_script": "",
            "subtitle_srt": "", "dubbed_video": None, "dubbed_audio": None,
            "translation_done": [], "translation_source_hash": "",
            "analysis_video_hash": "", "video_duration": 0.0,
            "tts_warnings": [], "tts_success_count": 0,
        }.items():
            st.session_state[key] = value


# -------------------- Step 1: Analyze --------------------
st.subheader("2️⃣ សម្គាល់សំឡេងចិន និងបែងចែកតួអង្គ")
if st.button("🔍 ចាប់ផ្តើមសម្គាល់សំឡេងចិន", disabled=uploaded_video is None):
    try:
        client = get_client()
        with tempfile.TemporaryDirectory() as workdir:
            video_path = os.path.join(workdir, safe_filename(uploaded_video.name, "source.mp4"))
            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())
            duration = get_duration(video_path)
            st.session_state.video_duration = duration
            with st.spinner("កំពុងបញ្ជូនវីដេអូទៅ Gemini..."):
                gemini_file = upload_video_to_gemini(client, video_path)

            prompt = f"""
You are a professional Chinese dialogue transcription and diarization system.
The exact original video duration is {duration:.3f} seconds.
Analyze the spoken Mandarin/Chinese dialogue across the ENTIRE video, from beginning to end.
Return ONLY valid JSON:
{{"segments":[{{"start":0.0,"end":2.5,"speaker_id":"S1",
"gender":"male|female|unknown","age_group":"child|adult|elderly|unknown",
"emotion":"neutral|happy|sad|angry|crying|afraid|urgent",
"chinese":"exact spoken Chinese dialogue"}}]}}
Mandatory rules:
- Inspect the whole timeline, not just the opening or first scenes.
- Include every clearly audible spoken line, including quiet speech and short replies.
- Do not stop after a scene change. Continue until the final frame.
- Use original-video timestamps in seconds.
- Every start must be >= 0 and < {duration:.3f}; every end must be > start and <= {duration:.3f}.
- Keep each short sentence/turn as a separate segment.
- Stable speaker IDs for the same voice throughout the video.
- Estimate gender only when reasonably clear; otherwise use unknown.
- Do not invent dialogue. Exclude music and non-speech sound effects.
- If a line is partly unclear, transcribe the audible words and do not fabricate the rest.
- Return segments in chronological order.
"""
            response = call_gemini(client, model_name, [gemini_file, prompt])
            segments = normalize_segments(parse_json_response(response.text), duration)
            if not segments:
                raise ValueError("មិនរកឃើញប្រយោគចិនទេ។")
            st.session_state.segments = segments
            st.session_state.translated_segments = []
            st.session_state.translation_done = []
            st.session_state.translation_source_hash = source_hash(segments)
            st.session_state.analysis_video_hash = current_video_hash
            st.session_state.voice_script = ""
            st.session_state.subtitle_srt = ""
            st.session_state.dubbed_video = None
            st.session_state.dubbed_audio = None
            st.session_state.tts_warnings = []
            st.success(
                f"រកឃើញ {len(segments)} ប្រយោគ • រយៈពេល {duration:.2f} វិនាទី។ "
                "សូមពិនិត្យតារាងខាងក្រោម ជាពិសេសចុងវីដេអូ។"
            )
    except Exception as exc:
        st.error("មានបញ្ហា៖ " + api_error_message(exc))

if st.session_state.segments:
    st.caption(f"រយៈពេលវីដេអូ៖ {st.session_state.video_duration:.2f} វិនាទី")
    st.dataframe([
        {
            "Start": round(x["start"], 2),
            "End": round(x["end"], 2),
            "Speaker": x["speaker_id"],
            "Gender": x["gender"],
            "Emotion": x["emotion"],
            "Chinese": x["chinese"],
        }
        for x in st.session_state.segments
    ], use_container_width=True)
    st.download_button(
        "⬇️ ទាញយក Chinese Segments (JSON)",
        data=json.dumps(st.session_state.segments, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="chinese_segments_backup.json",
        mime="application/json",
    )


# -------------------- Step 2: Translate --------------------
st.subheader("3️⃣ បកប្រែជាភាសាខ្មែរ")
if st.session_state.segments:
    total = len(st.session_state.segments)
    current_hash = source_hash(st.session_state.segments)
    if st.session_state.translation_source_hash != current_hash:
        st.session_state.translation_done = []
        st.session_state.translated_segments = []
        st.session_state.translation_source_hash = current_hash

    chunks = [
        list(range(i, min(i + batch_size, total)))
        for i in range(0, total, batch_size)
    ]
    completed = set(st.session_state.translation_done)
    st.caption(
        f"Model: {model_name} • {len(chunks)} Batch • "
        f"រួចរាល់ {len(completed)}/{len(chunks)} Batch"
    )
    st.progress(len(completed) / max(1, len(chunks)))

    if st.button("🇰🇭 បកប្រែ / បន្តពី Batch ដែលនៅសល់"):
        try:
            client = get_client()
            translated_by_index = {
                item.get("_source_index", i): item
                for i, item in enumerate(st.session_state.translated_segments)
            }
            progress = st.progress(0, text="កំពុងបកប្រែ...")
            for chunk_no, indexes in enumerate(chunks):
                if chunk_no in completed:
                    continue
                batch = [st.session_state.segments[i] for i in indexes]
                source = [
                    {
                        "id": indexes[j],
                        "speaker_id": item["speaker_id"],
                        "gender": item["gender"],
                        "emotion": item["emotion"],
                        "chinese": item["chinese"],
                    }
                    for j, item in enumerate(batch)
                ]
                prompt = """
Translate every Chinese dialogue item into natural spoken Cambodian Khmer.
Return ONLY JSON in this exact shape:
{"segments":[{"id":0,"khmer":"..."}]}
Rules:
- Translate each ID exactly once. Do not omit, duplicate or change IDs.
- Use natural, concise Cambodian Khmer suitable for dubbing.
- Preserve meaning, relationship, emotion and intent.
- Do not add explanations, speaker labels, Chinese text or English.
- Keep names consistent. Do not merge separate dialogue lines.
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
                        f"Batch {chunk_no + 1} មិនពេញលេញ។ ID បាត់៖ {missing}; "
                        f"ID លើស៖ {extra}។ សូមចុចបន្តម្ដងទៀត។"
                    )

                for source_index, src in zip(indexes, batch):
                    translated_by_index[source_index] = {
                        **src, "khmer": returned[source_index],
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
                st.warning("រក្សាទុក Batch ដែលជោគជ័យ។ អាចបន្តពេលក្រោយ។")
        except Exception as exc:
            st.error("បញ្ហាក្នុងការបកប្រែ៖ " + api_error_message(exc))
            st.warning("Batch ដែលជោគជ័យមុននេះនៅក្នុង Session។ សូមកុំ Refresh App។")

if st.session_state.translated_segments:
    st.text_area(
        "ស្គ្រីបភាសាខ្មែរ (អាចកែសម្រួលបាន)",
        key="voice_script",
        height=280,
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
        "⬇️ Backup Script និង Progress (JSON)",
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


# -------------------- Step 3: Dubbing --------------------
st.subheader("4️⃣ បង្កើតសំឡេងខ្មែរ និងវីដេអូ")
if music_file:
    st.info(f"តន្ត្រី៖ {music_file.name}")
else:
    st.caption("មិនបានអាប់ឡូតតន្ត្រីផ្ទៃក្រោយទេ។")

ready = (
    bool(st.session_state.translated_segments)
    and len(st.session_state.translated_segments) == len(st.session_state.segments)
    and all(str(x.get("khmer", "")).strip() for x in st.session_state.translated_segments)
    and len(st.session_state.translation_done) > 0
    and st.session_state.analysis_video_hash == current_video_hash
)
if st.button(
    "🎙️ បង្កើតសំឡេង និងវីដេអូខ្មែរ",
    disabled=not ready or uploaded_video is None,
):
    try:
        with tempfile.TemporaryDirectory() as workdir:
            video_path = os.path.join(workdir, safe_filename(uploaded_video.name, "source.mp4"))
            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())
            duration = get_duration(video_path)
            if abs(duration - st.session_state.video_duration) > 1.0:
                raise ValueError("រយៈពេលវីដេអូបានផ្លាស់ប្តូរ។ សូមវិភាគវីដេអូនេះម្ដងទៀត។")

            music_path = None
            if music_file and music_percent > 0:
                music_path = os.path.join(workdir, safe_filename(music_file.name, "music.mp3"))
                with open(music_path, "wb") as f:
                    f.write(music_file.getbuffer())

            clips, tts_warnings = build_voice_clips(
                st.session_state.translated_segments, duration, workdir
            )
            if not clips:
                raise ValueError("មិនអាចបង្កើតសំឡេងខ្មែរបានទេ។ សូមពិនិត្យអ៊ីនធឺណិត និង Edge TTS។")

            voice_path, timing_warnings, success_count = make_voice_track(
                clips, duration, workdir
            )
            audio_path = mix_audio_tracks(
                video_path, voice_path, duration, workdir,
                original_percent=original_percent,
                music_path=music_path,
                music_percent=music_percent,
            )
            srt_text = create_srt(
                st.session_state.translated_segments, duration
            )
            output_path = export_video(
                video_path, audio_path, srt_text, duration, workdir
            )

            st.session_state.dubbed_video = Path(output_path).read_bytes()
            st.session_state.dubbed_audio = Path(audio_path).read_bytes()
            st.session_state.tts_warnings = tts_warnings + timing_warnings
            st.session_state.tts_success_count = success_count

            st.success(
                f"🎉 បង្កើតរួចរាល់! រយៈពេល {duration:.2f} វិនាទី • "
                f"សំឡេងបានបង្កើត {success_count}/{len(st.session_state.translated_segments)} ឃ្លា។"
            )
            if st.session_state.tts_warnings:
                st.warning("សូមពិនិត្យឃ្លាដែលមានបញ្ហា៖")
                for warning in st.session_state.tts_warnings:
                    st.write("- " + warning)
    except Exception as exc:
        st.error("មិនអាចបង្កើតវីដេអូបានទេ៖ " + api_error_message(exc))


# -------------------- Outputs --------------------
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
        st.warning("មានឃ្លាខ្លះត្រូវពិនិត្យ។ សូមកុំផ្សព្វផ្សាយមុនពេលស្តាប់ពិនិត្យ។")

st.divider()
st.caption(
    "ចំណាំ៖ Progress បកប្រែរក្សាទុកក្នុង Session របស់ App ប៉ុណ្ណោះ។ "
    "សូមទាញយក JSON Backup ជាប្រចាំ។ សំឡេងដើមត្រូវបានបន្ថយពេលសំឡេងខ្មែរនិយាយ "
    "ហើយនៅតែមានកម្រិតទាបក្នុងចន្លោះស្ងាត់ ដើម្បីរក្សាបរិយាកាស។ "
    "សូមប្រើវីដេអូ និងតន្ត្រីដែលអ្នកមានសិទ្ធិប្រើប្រាស់។"
)
