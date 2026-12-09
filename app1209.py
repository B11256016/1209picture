import os
import time
import requests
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
    initial_sidebar_state="collapsed"
)

st.markdown("""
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
""", unsafe_allow_html=True)


def get_secret_or_env(key_name: str) -> str:
    val = os.getenv(key_name, "").strip()
    if val:
        return val
    try:
        return str(st.secrets[key_name]).strip()
    except (KeyError, FileNotFoundError, AttributeError):
        return ""


GEMINI_API_KEY = get_secret_or_env("GEMINI_API_KEY")
HF_API_TOKEN = get_secret_or_env("HF_API_TOKEN")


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
    client = get_gemini_client()
    image_bytes = uploaded_file.getvalue()
    mime_type = uploaded_file.type or "image/jpeg"

    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type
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
    last_error = None

    for model_name in model_list:
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[image_part, prompt]
                )
                if not response.text:
                    raise ValueError("Gemini 沒有回傳分析結果。")

                st.toast(f"成功透過 {model_name} 完成畫作解析！", icon="✅")
                return response.text.strip(), model_name, False

            except Exception as e:
                last_error = e
                error_msg = str(e)

                if "503" in error_msg or "UNAVAILABLE" in error_msg or "high demand" in error_msg.lower():
                    if attempt < max_retries:
                        wait_time = base_delay * (2 ** (attempt - 1))
                        st.warning(f"⏳ {model_name} 高負載（第 {attempt} 次失敗），{wait_time} 秒後自動重試...")
                        time.sleep(wait_time)
                        continue
                    else:
                        st.warning(f"⚠️ {model_name} 重試 {max_retries} 次仍失敗，切換備援模型...")
                        break
                elif "404" in error_msg or "NOT_FOUND" in error_msg:
                    st.warning(f"⚠️ {model_name} 目前不可用，切換下一個模型...")
                    break
                else:
                    st.warning(f"⚠️ {model_name} 發生錯誤，切換下一個模型...")
                    break

    fallback_prompt = (
        "Ambient instrumental background music, warm piano and soft atmospheric synth pads, "
        "slow calming tempo, spacious gallery mood, no vocals, high quality."
    )
    return fallback_prompt, "Fallback Prompt", True


# ==========================================
# 4. 雲端 API 音樂生成（含重試機制）
# ==========================================

import io
import math
import random
import struct
import wave


def _synthesize_fallback_wav(music_prompt: str, duration: int) -> bytes:
    """當雲端音樂 API 無法連線或找不到資源時，用純 Python 產生柔和器樂和弦 WAV。"""
    sample_rate = 22050
    num_samples = max(1, int(sample_rate * duration))
    prompt_lower = music_prompt.lower()

    # 依氛圍挑選基礎和弦頻率（偏冷色/靜謐用較低柔音，偏暖色/明亮用較開闊音程）
    if any(k in prompt_lower for k in ["warm", "uplifting", "bossa", "acoustic", "bright"]):
        freqs = [261.63, 329.63, 392.00, 493.88]  # Cmaj7
    else:
        freqs = [220.00, 261.63, 329.63, 392.00]  # Am7

    rng = random.Random(hash(music_prompt) & 0xFFFFFFFF)
    phases = [rng.uniform(0, 2 * math.pi) for _ in freqs]
    lfo_phase = 0.0

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)

        frames = bytearray()
        for i in range(num_samples):
            t = i / sample_rate
            # 頭尾淡入淡出，避免爆音
            fade_in = min(1.0, t / 0.8)
            fade_out = min(1.0, max(0.0, (duration - t) / 1.2))
            env = fade_in * fade_out

            lfo_phase += 2 * math.pi * 0.25 / sample_rate
            swell = 0.75 + 0.25 * math.sin(lfo_phase)

            sample_val = 0.0
            for idx, f in enumerate(freqs):
                detune = 1.0 + (idx - 1.5) * 0.0015
                sample_val += math.sin(2 * math.pi * f * detune * t + phases[idx]) / len(freqs)

            # 輕微泛音讓音色更柔和
            sample_val = 0.8 * sample_val + 0.2 * math.sin(2 * math.pi * (freqs[0] * 0.5) * t)
            pcm = int(max(-1.0, min(1.0, sample_val * env * swell * 0.35)) * 32767)
            frames.extend(struct.pack("<h", pcm))

        wf.writeframes(frames)

    return buf.getvalue()


def generate_music_cloud(music_prompt: str, duration: int) -> bytes:
    token = get_secret_or_env("REPLICATE_API_TOKEN")
    if token:
        try:
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Prefer": "wait",
            }
            url = "https://api.replicate.com/v1/models/meta/musicgen/predictions"
            payload = {
                "input": {
                    "prompt": music_prompt,
                    "duration": int(duration),
                    "output_format": "wav",
                }
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            if resp.status_code in (200, 201):
                data = resp.json()
                prediction_id = data.get("id")
                output = data.get("output")

                for _ in range(25):
                    if data.get("status") == "succeeded":
                        output = data.get("output")
                        break
                    if data.get("status") in ("failed", "canceled"):
                        break
                    time.sleep(2)
                    poll = requests.get(
                        f"https://api.replicate.com/v1/predictions/{prediction_id}",
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=20,
                    )
                    if poll.status_code != 200:
                        break
                    data = poll.json()

                audio_url = output[0] if isinstance(output, list) and output else output
                if isinstance(audio_url, str) and audio_url.startswith("http"):
                    audio_resp = requests.get(audio_url, timeout=60)
                    if audio_resp.status_code == 200 and audio_resp.content:
                        return audio_resp.content
        except requests.RequestException:
            pass

    st.warning("💡 雲端音樂模型端點目前無法取得，已自動切換為內建氛圍和弦合成音訊。")
    return _synthesize_fallback_wav(music_prompt, duration)


# ==========================================
# 5. 前端視覺介面佈局
# ==========================================

st.markdown("""
<div class="hero-header">
    <div class="hero-title">🎨 畫作解析之音樂生成系統</div>
    <div class="hero-subtitle">
        透過多模態視覺理解技術與色彩構圖對應規則，解構藝術畫作的色彩溫度與情感張力，<br>
        為每一幅靜態畫作量身譜寫專屬的沉浸式背景樂章。
    </div>
</div>
""", unsafe_allow_html=True)

left_col, right_col = st.columns([1.1, 1], gap="large")

with left_col:
    st.markdown("### 🖼️ 1. 藝術畫作展區")
    uploaded_file = st.file_uploader(
        "請上傳欲解析的藝術畫作（支援 JPG / JPEG / PNG）",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        st.image(
            uploaded_file,
            caption=f"當前展品：{uploaded_file.name}",
            use_container_width=True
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
            help="建議設定 8 秒左右，兼顧生成速度與聆聽體驗。"
        )

        num_variants = st.slider(
            "🎶 產生多段試聽版本數量",
            min_value=1,
            max_value=3,
            value=1,
            step=1,
            help="可設定生成 1 到 3 個不同變體版本供對比試聽。"
        )

        loop_enabled = st.checkbox(
            "🔁 啟用播放器循環播放（Loop）",
            value=True,
            help="勾選後將在播放器下方提供循環播放提示。"
        )

        st.caption("💡 雲端 API 模式：免本地 GPU，系統自動套用色彩與構圖對應規則生成純器樂音樂。")

        generate_btn = st.button(
            "✨ 開始解析並生成專屬音樂",
            type="primary",
            use_container_width=True,
            disabled=(uploaded_file is None)
        )

    if uploaded_file is not None and generate_btn:
        st.session_state.pop("audio_variants", None)
        st.session_state.pop("music_prompt", None)
        st.session_state.pop("used_model", None)
        st.session_state.pop("saved_duration", None)

        try:
            with st.status("正在為您的畫作創作樂曲...", expanded=True) as status:
                st.write("🔍 **階段一**：正在解析畫作色彩、構圖與對應規則...")
                music_prompt, used_model, is_fallback = analyze_image(uploaded_file)
                if is_fallback:
                    st.warning("⚠️ 雲端解析模型暫時忙碌，已自動套用備援藝術提示詞。")
                st.write(f"✅ 畫作解析完成（使用模型：`{used_model}`）")

                audio_variants = []
                for i in range(num_variants):
                    st.write(f"🎹 **階段二**：雲端合成第 {i + 1} 段試聽音訊中...")
                    audio_data = generate_music_cloud(music_prompt, duration)
                    audio_variants.append(audio_data)

                st.write("✅ 所有試聽版本合成完畢！")
                status.update(label="🎉 專屬背景音樂生成完成！", state="complete", expanded=False)

            st.session_state["audio_variants"] = audio_variants
            st.session_state["music_prompt"] = music_prompt
            st.session_state["used_model"] = used_model
            st.session_state["saved_duration"] = duration

        except Exception as e:
            st.error("❌ 音樂生成過程發生錯誤，請稍後再試。")
            st.exception(e)

    if "audio_variants" in st.session_state:
        st.markdown("---")
        st.markdown("### 🎧 3. 專屬生成樂曲（多段試聽）")

        with st.container(border=True):
            variants = st.session_state["audio_variants"]

            if len(variants) > 1:
                selected_tab = st.radio(
                    "選擇試聽版本：",
                    [f"版本 {i + 1}" for i in range(len(variants))],
                    horizontal=True
                )
                selected_idx = int(selected_tab.split(" ")[1]) - 1
            else:
                selected_idx = 0

            current_audio = variants[selected_idx]

            st.audio(
                current_audio,
                format="audio/wav",
                loop=loop_enabled
            )

            if loop_enabled:
                st.caption("ℹ️ 提示：已開啟循環播放模式，適合展場連續播放。")

            st.markdown("**📝 AI 解析出的音樂氛圍提示詞：**")
            st.markdown(
                f'<div class="prompt-box">{st.session_state["music_prompt"]}</div>',
                unsafe_allow_html=True
            )

            col_dl, col_meta = st.columns([1.2, 1])
            with col_dl:
                st.download_button(
                    label=f"⬇️ 下載版本 {selected_idx + 1} 音檔",
                    data=current_audio,
                    file_name=f"artwork_soundtrack_v{selected_idx + 1}.wav",
                    mime="audio/wav",
                    use_container_width=True
                )
            with col_meta:
                shown_duration = st.session_state.get("saved_duration", duration)
                st.caption(
                    f"解析引擎：`{st.session_state.get('used_model', 'Gemini')}`\n\n"
                    f"音訊長度：`{shown_duration} 秒`"
                )
