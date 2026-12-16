import base64
import io
import math
import os
import random
import struct
import time
import wave

import streamlit as st
from google import genai
from google.genai import types

# ==========================================
# 1. 頁面基本設定與自訂 CSS 美化
# ==========================================

st.set_page_config(
    page_title="畫作解析之音樂生成系統",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    .stApp {
        background: linear-gradient(135deg, #fdfbfb 0%, #ebedee 100%);
        font-family: 'Segoe UI', 'Microsoft JhengHei', sans-serif;
    }

    .hero-header {
        text-align: center;
        padding: 2rem 1rem 1.5rem 1rem;
        background: white;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.05);
        margin-bottom: 2rem;
        border-top: 5px solid #6C5CE7;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #2D3436;
        margin-bottom: 0.5rem;
        letter-spacing: 1px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #636E72;
        max-width: 650px;
        margin: 0 auto;
        line-height: 1.6;
    }

    [data-testid="stImage"] img {
        border-radius: 8px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.12);
        border: 8px solid #ffffff;
    }

    .prompt-box {
        background-color: #F8F9FA;
        border-left: 4px solid #6C5CE7;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        color: #2D3436;
        font-style: italic;
        font-size: 0.95rem;
        margin: 1rem 0;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6C5CE7 0%, #a29bfe 100%);
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.5rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 12px rgba(108, 92, 231, 0.3);
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(108, 92, 231, 0.45);
    }
</style>
""",
    unsafe_allow_html=True,
)


def get_secret_or_env(key_name: str) -> str:
    val = os.getenv(key_name, "").strip()
    if val:
        return val
    try:
        return str(st.secrets[key_name]).strip()
    except (KeyError, FileNotFoundError, AttributeError):
        return ""


GEMINI_API_KEY = get_secret_or_env("GEMINI_API_KEY")


# ==========================================
# 2. 初始化 Gemini
# ==========================================

def get_gemini_client():
    if not GEMINI_API_KEY:
        raise ValueError("尚未設定 GEMINI_API_KEY，請於 Streamlit Secrets 或環境變數中設定。")
    if not GEMINI_API_KEY.isascii():
        raise ValueError("GEMINI_API_KEY 含有非 ASCII 字元，請確認金鑰內容。")
    return genai.Client(api_key=GEMINI_API_KEY)


# ==========================================
# 3. Gemini 圖片分析（色彩與構圖對應規則 + 重試與備援）
# ==========================================

def analyze_image(uploaded_file):
    fallback_prompt = (
        "Ambient instrumental background music, warm piano and soft atmospheric synth pads, "
        "slow calming tempo, spacious gallery mood, no vocals, high quality."
    )

    try:
        client = get_gemini_client()
    except Exception:
        return fallback_prompt, "Fallback Prompt", True

    image_bytes = uploaded_file.getvalue()
    mime_type = uploaded_file.type or "image/jpeg"

    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type,
    )

    prompt = """
    Analyze this artwork carefully following these precise mapping rules:
1. Color & Temperature Mapping:
  - Cool tones (blues, greens, purples): map to ambient, lofi, slow tempo, soft atmospheric synth pads or slow piano.
  - Warm tones (reds, yellows, oranges): map to warm piano, acoustic guitar, bossa nova, or uplifting mid-tempo melody.
2. Composition & Structure Mapping:
  - Minimalist or wide space: map to spacious, minimalist instrumental background music.
  - Dense or complex composition: map to rich textural layering, orchestral or electronic soundscapes.
3. Emotional Atmosphere: Translate the emotional mood accurately.

    Convert your analysis into one concise English music generation prompt.
    The prompt should describe:
- Music genre
- Emotional mood
- Instruments
- Tempo
- Musical atmosphere

    Generate instrumental background music only. No vocals, no lyrics.
    Output ONLY the English music prompt.
    """

    model_list = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-pro",
    ]

    max_retries = 3
    base_delay = 2

    for model_name in model_list:
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[image_part, prompt],
                )
                if not response.text:
                    raise ValueError("Gemini 沒有回傳分析結果。")

                st.toast(f"成功透過 {model_name} 完成畫作解析！", icon="✅")
                return response.text.strip(), model_name, False

            except Exception as e:
                error_msg = str(e)
                if "503" in error_msg or "UNAVAILABLE" in error_msg or "high demand" in error_msg.lower():
                    if attempt < max_retries:
                        wait_time = base_delay * (2 ** (attempt - 1))
                        st.warning(f"⏳ {model_name} 高負載（第 {attempt} 次失敗），{wait_time} 秒後自動重試...")
                        time.sleep(wait_time)
                        continue
                    st.warning(f"⚠️ {model_name} 重試 {max_retries} 次仍失敗，切換備援模型...")
                    break
                elif "404" in error_msg or "NOT_FOUND" in error_msg:
                    st.warning(f"⚠️ {model_name} 目前不可用，切換下一個模型...")
                    break
                else:
                    st.warning(f"⚠️ {model_name} 發生錯誤，切換下一個模型...")
                    break

    return fallback_prompt, "Fallback Prompt", True


# ==========================================
# 4. 音樂生成（Lyria 嘗試 + 內建 WAV 穩定備援）
# ==========================================

def _synthesize_fallback_wav(music_prompt: str, duration: int, variant_idx: int = 0) -> bytes:
    """雲端音樂服務不可用時，依提示詞與版本編號產生柔和器樂和弦 WAV 音訊。"""
    sample_rate = 22050
    num_samples = max(1, int(sample_rate * duration))
    prompt_lower = music_prompt.lower()

    chord_bank = [
        [261.63, 329.63, 392.00, 493.88],  # Cmaj7
        [220.00, 261.63, 329.63, 392.00],  # Am7
        [196.00, 246.94, 293.66, 392.00],  # G6
    ]
    is_warm = any(k in prompt_lower for k in ["warm", "uplifting", "bossa", "acoustic", "bright"])
    base_chord = chord_bank[variant_idx % len(chord_bank)]
    semitone_shift = (1.059463 ** (variant_idx * 2)) if is_warm else (1.059463 ** (-variant_idx))
    freqs = [f * semitone_shift for f in base_chord]

    rng = random.Random((hash(music_prompt) + variant_idx * 97) & 0xFFFFFFFF)
    phases = [rng.uniform(0, 2 * math.pi) for _ in freqs]
    lfo_phase = 0.0

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)

        frames = bytearray()
        for i in range(num_samples):
            t = i / sample_rate
            fade_in = min(1.0, t / 0.8)
            fade_out = min(1.0, max(0.0, (duration - t) / 1.2))
            env = fade_in * fade_out

            lfo_phase += 2 * math.pi * (0.22 + 0.06 * variant_idx) / sample_rate
            swell = 0.75 + 0.25 * math.sin(lfo_phase)

            sample_val = 0.0
            for idx, f in enumerate(freqs):
                detune = 1.0 + (idx - 1.5) * 0.0015
                sample_val += math.sin(2 * math.pi * f * detune * t + phases[idx]) / len(freqs)

            pcm = int(max(-1.0, min(1.0, sample_val * env * swell * 0.35)) * 32767)
            frames.extend(struct.pack("<h", pcm))

        wf.writeframes(frames)

    return buf.getvalue()


def _extract_lyria_audio_bytes(interaction) -> bytes:
    """從 interactions.create 回傳物件中萃取音訊 bytes。"""
    audio_obj = getattr(interaction, "output_audio", None)
    if audio_obj is not None:
        raw_data = getattr(audio_obj, "data", None)
        if isinstance(raw_data, bytes) and raw_data:
            return raw_data
        if isinstance(raw_data, str) and raw_data:
            return base64.b64decode(raw_data)

    steps = getattr(interaction, "steps", None) or []
    for step in steps:
        outputs = getattr(step, "outputs", None) or getattr(step, "content", None) or []
        for item in outputs:
            if getattr(item, "type", None) == "audio" and getattr(item, "data", None):
                d = item.data
                return d if isinstance(d, bytes) else base64.b64decode(d)

    raise ValueError("Lyria 回傳中未包含可解析的音訊資料。")


def generate_music_audio(music_prompt: str, duration: int, variant_idx: int = 0) -> tuple[bytes, str, str]:
    """
    回傳：(audio_bytes, model_label, mime_type)
    """
    variant_hint = [
        "calm and steady arrangement",
        "slightly varied harmonic texture",
        "gentle dynamic progression",
    ][variant_idx % 3]

    lyria_prompt = (
        f"{music_prompt}. Around {int(duration)} seconds long, {variant_hint}. "
        "Instrumental only, no vocals, no lyrics."
    )

    model_candidates = ["lyria-3.5", "lyria-3-clip-preview"]

    try:
        client = get_gemini_client()
        if hasattr(client, "interactions"):
            for model_name in model_candidates:
                try:
                    interaction = client.interactions.create(
                        model=model_name,
                        input=lyria_prompt,
                        response_format={"type": "audio"},
                    )
                    audio_bytes = _extract_lyria_audio_bytes(interaction)
                    if audio_bytes:
                        return audio_bytes, model_name, "audio/mpeg"
                except Exception:
                    continue
    except Exception:
        pass

    wav_bytes = _synthesize_fallback_wav(music_prompt, duration, variant_idx=variant_idx)
    return wav_bytes, "Fallback WAV Synth", "audio/wav"


# ==========================================
# 5. 前端視覺介面佈局
# ==========================================

st.markdown(
    """
<div class="hero-header">
    <div class="hero-title">🎨 畫作解析之音樂生成系統</div>
    <div class="hero-subtitle">
        透過多模態視覺理解技術與色彩構圖對應規則，解構藝術畫作的色彩溫度與情感張力，<br>
        為每一幅靜態畫作量身譜寫專屬的沉浸式背景樂章。
    </div>
</div>
""",
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1.1, 1], gap="large")

with left_col:
    st.markdown("### 🖼️ 1. 藝術畫作展區")
    uploaded_file = st.file_uploader(
        "請上傳欲解析的藝術畫作（支援 JPG / JPEG / PNG）",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        st.image(
            uploaded_file,
            caption=f"當前展品：{uploaded_file.name}",
            use_container_width=True,
        )
    else:
        st.info("👈 請先從上方選擇並上傳一幅畫作，畫作將會展示於此處。")

with right_col:
    st.markdown("### 🎼 2. 樂曲參數與生成控制台")

    with st.container(border=True):
        duration = st.slider(
            "⏱️ 設定生成音樂長度（秒）",
            min_value=5,
            max_value=15,
            value=8,
            step=1,
            help="建議設定 8 秒左右，兼顧生成速度與聆聽體驗。",
        )

        num_variants = st.slider(
            "🎶 產生多段試聽版本數量",
            min_value=1,
            max_value=3,
            value=1,
            step=1,
            help="可設定生成 1 到 3 個不同變體版本供對比試聽。",
        )

        loop_enabled = st.checkbox(
            "🔁 啟用播放器循環播放（Loop）",
            value=True,
            help="勾選後將在播放器下方提供循環播放提示。",
        )

        st.caption("💡 雲端與本機合成雙軌模式：優先嘗試雲端模型，無法取得時自動切換內建合成音訊確保正常播放與下載。")

        generate_btn = st.button(
            "✨ 開始解析並生成專屬音樂",
            type="primary",
            use_container_width=True,
            disabled=(uploaded_file is None),
        )

    if uploaded_file is not None and generate_btn:
        st.session_state.pop("audio_variants", None)
        st.session_state.pop("music_prompt", None)
        st.session_state.pop("used_model", None)
        st.session_state.pop("used_music_models", None)
        st.session_state.pop("audio_mimes", None)
        st.session_state.pop("saved_duration", None)

        with st.status("正在為您的畫作創作樂曲...", expanded=True) as status:
            st.write("🔍 **階段一**：正在解析畫作色彩、構圖與對應規則...")
            music_prompt, used_model, is_fallback = analyze_image(uploaded_file)
            if is_fallback:
                st.info("ℹ️ 畫作解析目前採用內建藝術提示詞。")
            st.write(f"✅ 畫作解析完成（使用模型：`{used_model}`）")

            audio_variants = []
            used_music_models = []
            audio_mimes = []

            for i in range(num_variants):
                st.write(f"🎹 **階段二**：正在合成第 {i + 1} 段試聽音訊中...")
                audio_data, music_model_name, mime_type = generate_music_audio(
                    music_prompt, duration, variant_idx=i
                )
                audio_variants.append(audio_data)
                used_music_models.append(music_model_name)
                audio_mimes.append(mime_type)

            st.write("✅ 所有試聽版本合成完畢！")
            status.update(label="🎉 專屬背景音樂生成完成！", state="complete", expanded=False)

        st.session_state["audio_variants"] = audio_variants
        st.session_state["music_prompt"] = music_prompt
        st.session_state["used_model"] = used_model
        st.session_state["used_music_models"] = used_music_models
        st.session_state["audio_mimes"] = audio_mimes
        st.session_state["saved_duration"] = duration

    if "audio_variants" in st.session_state:
        st.markdown("---")
        st.markdown("### 🎧 3. 專屬生成樂曲（多段試聽）")

        with st.container(border=True):
            variants = st.session_state["audio_variants"]
            music_models = st.session_state.get("used_music_models", ["Fallback WAV Synth"] * len(variants))
            mimes = st.session_state.get("audio_mimes", ["audio/wav"] * len(variants))

            if len(variants) > 1:
                selected_tab = st.radio(
                    "選擇試聽版本：",
                    [f"版本 {i + 1}" for i in range(len(variants))],
                    horizontal=True,
                )
                selected_idx = int(selected_tab.split(" ")[1]) - 1
            else:
                selected_idx = 0

            current_audio = variants[selected_idx]
            current_mime = mimes[selected_idx]
            current_music_model = music_models[selected_idx]
            ext = "mp3" if current_mime == "audio/mpeg" else "wav"

            st.audio(
                current_audio,
                format=current_mime,
                loop=loop_enabled,
            )

            if loop_enabled:
                st.caption("ℹ️ 提示：已開啟循環播放模式，適合展場連續播放。")

            st.markdown("**📝 AI 解析出的音樂氛圍提示詞：**")
            st.markdown(
                f'<div class="prompt-box">{st.session_state["music_prompt"]}</div>',
                unsafe_allow_html=True,
            )

            col_dl, col_meta = st.columns([1.2, 1])
            with col_dl:
                st.download_button(
                    label=f"⬇️ 下載版本 {selected_idx + 1} 音檔（.{ext}）",
                    data=current_audio,
                    file_name=f"artwork_soundtrack_v{selected_idx + 1}.{ext}",
                    mime=current_mime,
                    use_container_width=True,
                )
            with col_meta:
                shown_duration = st.session_state.get("saved_duration", duration)
                st.caption(
                    f"解析引擎：`{st.session_state.get('used_model', 'Fallback Prompt')}`\n\n"
                    f"音樂引擎：`{current_music_model}`\n\n"
                    f"音訊長度：`{shown_duration} 秒`"
                )
