# Voice to Image App (Streamlit)

## Overview
This app takes a short voice message, transcribes it to text, converts the transcript into a detailed image prompt using an LLM, and generates an image using an image generation model.

## Requirements Coverage
- Python agent ✅
- Streamlit UI ✅
- Voice input (audio upload) ✅
- Transcript shown ✅
- Image prompt shown ✅
- Models used shown ✅
- Logs printed to console ✅
- README includes workflow + screenshots ✅

## Setup
1. Create virtualenv and install deps
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt