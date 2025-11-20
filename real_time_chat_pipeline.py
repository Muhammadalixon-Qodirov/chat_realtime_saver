# real_time_chat_pipeline.py
import re
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from langdetect import detect

# --------------------------
# CONFIG
# --------------------------
RAW_CHAT_FILE = "raw_chats.jsonl"
OUTPUT_DIR = Path("chat_dataset")
OUTPUT_DIR.mkdir(exist_ok=True)

CHAT_FILE = OUTPUT_DIR / "chat_dataset.jsonl"
INSTRUCTION_FILE = OUTPUT_DIR / "instruction_dataset.jsonl"
RAG_FILE = OUTPUT_DIR / "rag_dataset.jsonl"

ALLOWED_LANGS = ['uz', 'en', 'ru']

# --------------------------
# FastAPI app
# --------------------------
app = FastAPI(title="Real-Time Chat → LoRA/SFT Pipeline")

# --------------------------
# Pydantic schema
# --------------------------
class ChatInput(BaseModel):
    user_id: str
    text: str
    assistant_response: str

# --------------------------
# Functions
# --------------------------
def remove_pii(text):
    text = re.sub(r'\b\d{9,16}\b', '[CARD]', text)
    text = re.sub(r'\+?\d{8,15}', '[PHONE]', text)
    text = re.sub(r'\S+@\S+\.\S+', '[EMAIL]', text)
    text = re.sub(r'[A-Z]{2}\d{7}', '[ID]', text)
    return text

def clean_text(text):
    text = text.strip()
    text = remove_pii(text)
    text = re.sub(r'\s+', ' ', text)
    return text

def is_valid_language(text):
    try:
        lang = detect(text)
        return lang in ALLOWED_LANGS
    except:
        return False

def save_jsonl_entry(path, entry):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def format_chat(text, user_id):
    return {"role": "user", "content": text, "user_id": user_id}

def format_instruction(text):
    return {"instruction": text, "input": "", "response": text}

def format_rag(text):
    return {"question": text, "context": text, "answer": text}

# --------------------------
# API endpoint
# --------------------------
@app.post("/chat")
def receive_chat(chat: ChatInput):
    user_text = clean_text(chat.text)
    assistant_text = clean_text(chat.assistant_response)

    if len(user_text) < 1 or len(assistant_text) < 1:
        raise HTTPException(status_code=400, detail="Text too short")

    if not is_valid_language(user_text):
        raise HTTPException(status_code=400, detail="Language not supported")

    # 1️⃣ Save raw chat
    raw_entry = {"user_id": chat.user_id, "user": user_text, "assistant": assistant_text}
    save_jsonl_entry(RAW_CHAT_FILE, raw_entry)

    # 2️⃣ Convert & save chat format
    chat_entry = format_chat(user_text, chat.user_id)
    save_jsonl_entry(CHAT_FILE, chat_entry)

    # 3️⃣ Convert & save instruction format
    inst_entry = format_instruction(user_text)
    save_jsonl_entry(INSTRUCTION_FILE, inst_entry)

    # 4️⃣ Convert & save RAG format
    rag_entry = format_rag(user_text)
    save_jsonl_entry(RAG_FILE, rag_entry)

    return {"status": "success", "message": "Chat saved and processed"}

# --------------------------
# Run with:
# uvicorn real_time_chat_pipeline:app --reload --host 0.0.0.0 --port 8000
# --------------------------
