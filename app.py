import os
import io
import base64
import time
from dataclasses import dataclass
from typing import Optional

import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# -----------------------------
# Config
# -----------------------------
TRANSCRIBE_MODEL = os.getenv("TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
PROMPT_MODEL = os.getenv("PROMPT_MODEL", "gpt-4.1-mini")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gpt-image-1.5")  # or gpt-image-1, dall-e-3, etc.
DEFAULT_IMAGE_SIZE = os.getenv("IMAGE_SIZE", "1024x1024")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------------
# Helpers
# -----------------------------
@dataclass
class PipelineResult:
    transcript: str
    image_prompt: str
    image_pil: Optional[Image.Image]
    image_bytes: Optional[bytes]
    models_used: dict
    elapsed_s: float


def log(msg: str):
    # Console logs required by task
    print(f"[voice2image] {msg}")


def transcribe_audio(audio_bytes: bytes, filename: str) -> str:
    """
    Uses OpenAI Speech-to-Text transcription.
    Supports common formats (wav, mp3, m4a, webm, etc.) :contentReference[oaicite:2]{index=2}
    """
    log(f"Transcribing audio: name={filename}, bytes={len(audio_bytes)} model={TRANSCRIBE_MODEL}")
    # OpenAI SDK expects a file-like object
    file_obj = io.BytesIO(audio_bytes)
    file_obj.name = filename  # helps server detect format

    # Newer transcription models exist; whisper-1 also works.
    # API supports plain text output for gpt-4o-mini-transcribe :contentReference[oaicite:3]{index=3}
    resp = client.audio.transcriptions.create(
        model=TRANSCRIBE_MODEL,
        file=file_obj,
        response_format="text",
    )
    # resp is text for response_format="text" in most SDKs
    transcript = resp if isinstance(resp, str) else getattr(resp, "text", "")
    transcript = (transcript or "").strip()
    log(f"Transcript length={len(transcript)}")
    return transcript


def make_image_prompt(transcript: str, style_hint: str = "") -> str:
    """
    Uses an LLM to convert transcript -> a safe, detailed image prompt.
    """
    log(f"Generating image prompt model={PROMPT_MODEL}")
    system = (
        "You convert a user's short voice request into a high-quality image generation prompt.\n"
        "Rules:\n"
        "- Output ONLY the final image prompt.\n"
        "- Be concrete: subject, scene, lighting, camera, composition, mood, colors.\n"
        "- Avoid copyrighted characters/logos.\n"
        "- If request is unsafe or unclear, produce a safe alternative prompt.\n"
        "- Keep under 120 words.\n"
    )

    user = f"Transcript:\n{transcript}\n"
    if style_hint.strip():
        user += f"\nStyle hint: {style_hint.strip()}\n"

    resp = client.chat.completions.create(
        model=PROMPT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.6,
    )
    prompt = (resp.choices[0].message.content or "").strip()
    log(f"Prompt length={len(prompt)}")
    return prompt


def generate_image(prompt: str, size: str = DEFAULT_IMAGE_SIZE) -> tuple[Optional[Image.Image], Optional[bytes]]:
    """
    Generates an image from prompt via OpenAI Images API. :contentReference[oaicite:4]{index=4}
    For GPT image models, response is base64 (`b64_json`). :contentReference[oaicite:5]{index=5}
    """
    log(f"Generating image model={IMAGE_MODEL} size={size}")
    img = client.images.generate(
        model=IMAGE_MODEL,
        prompt=prompt,
        n=1,
        size=size,
    )

    # For GPT image models, data[0].b64_json is returned. :contentReference[oaicite:6]{index=6}
    b64 = getattr(img.data[0], "b64_json", None) or img.data[0].get("b64_json")
    if not b64:
        # If using dall-e-3 with url response_format, you might get a URL instead.
        # Keep minimal: require base64-capable model for this homework.
        log("No b64_json found in response. Try IMAGE_MODEL=gpt-image-1.5 (default).")
        return None, None

    image_bytes = base64.b64decode(b64)
    pil = Image.open(io.BytesIO(image_bytes))
    return pil, image_bytes


def run_pipeline(audio_bytes: bytes, filename: str, style_hint: str, size: str) -> PipelineResult:
    t0 = time.time()
    transcript = transcribe_audio(audio_bytes, filename)
    if not transcript:
        raise RuntimeError("Transcription returned empty text. Try a clearer/shorter audio clip.")

    prompt = make_image_prompt(transcript, style_hint=style_hint)
    pil, img_bytes = generate_image(prompt, size=size)

    elapsed = time.time() - t0
    return PipelineResult(
        transcript=transcript,
        image_prompt=prompt,
        image_pil=pil,
        image_bytes=img_bytes,
        models_used={
            "transcription_model": TRANSCRIBE_MODEL,
            "prompt_model": PROMPT_MODEL,
            "image_model": IMAGE_MODEL,
            "image_size": size,
        },
        elapsed_s=elapsed,
    )


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Voice → Image App", layout="wide")

st.title("🎤 Voice → 🖼️ Image App")
st.caption("Upload a short voice message → transcribe → generate an image prompt → generate an image.")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Set it in your environment or .env file, then restart Streamlit.")
    st.stop()

left, right = st.columns([1, 1])

with left:
    st.subheader("1) Voice input")
    audio_file = st.file_uploader(
        "Upload an audio message (wav/mp3/m4a/webm)",
        type=["wav", "mp3", "m4a", "webm", "mp4", "mpeg", "mpga"],
        accept_multiple_files=False,
    )

    style_hint = st.text_input("Optional style hint (e.g., 'cinematic', 'watercolor', '3D render')", value="cinematic")
    size = st.selectbox("Image size", options=["1024x1024", "1536x1024", "1024x1536"], index=0)

    run_btn = st.button("Generate image", type="primary", disabled=(audio_file is None))

    st.subheader("Models used")
    st.code(
        f"Transcription: {TRANSCRIBE_MODEL}\n"
        f"Prompt LLM: {PROMPT_MODEL}\n"
        f"Image: {IMAGE_MODEL}\n"
        f"Size: {size}",
        language="text",
    )

with right:
    st.subheader("2) Intermediate outputs + result")

    if "result" not in st.session_state:
        st.session_state.result = None
        st.session_state.error = None

    if run_btn and audio_file is not None:
        st.session_state.error = None
        st.session_state.result = None

        audio_bytes = audio_file.read()
        st.audio(audio_bytes, format=audio_file.type)

        with st.spinner("Transcribing → Prompting → Generating image..."):
            try:
                res = run_pipeline(audio_bytes, audio_file.name, style_hint, size)
                st.session_state.result = res
                log(f"Done in {res.elapsed_s:.2f}s")
            except Exception as e:
                st.session_state.error = str(e)
                log(f"ERROR: {e}")

    if st.session_state.error:
        st.error(st.session_state.error)

    res: PipelineResult = st.session_state.result
    if res:
        st.success(f"Completed in {res.elapsed_s:.2f}s")

        st.markdown("### Transcript")
        st.write(res.transcript)

        st.markdown("### Prompt sent to image generator")
        st.code(res.image_prompt, language="text")

        st.markdown("### Output image")
        if res.image_pil:
            st.image(res.image_pil, use_container_width=True)
            # Optional download button
            st.download_button(
                "Download image",
                data=res.image_bytes,
                file_name="generated.png",
                mime="image/png",
            )
        else:
            st.warning("No image bytes returned. Ensure IMAGE_MODEL is a GPT image model (e.g., gpt-image-1.5).")

        st.markdown("### Run metadata")
        st.json(res.models_used)