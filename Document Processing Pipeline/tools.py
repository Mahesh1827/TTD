"""
Tool Initialization for Document Processing Pipeline.
"""
import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

# ---------------------------------
# Tavily API Key Setup
# ---------------------------------

os.environ["TAVILY_API_KEY"] = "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"

# ---------------------------------

from paddleocr import PaddleOCR
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_huggingface import HuggingFaceEmbeddings
import re

# 1️⃣ Primary OCR
primary_ocr = PaddleOCR(use_angle_cls=True, lang="en")

# 2️⃣ Web Search Agent
web_search_agent = TavilySearchResults(k=3)

# 3️⃣ Embedding Model
embedding_model = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")


# ---------------------------------------------------
# TEXT CLEANING
# ---------------------------------------------------

def clean_text(text: str) -> str:

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,-]", "", text)

    return text.strip()


# ---------------------------------------------------
# KEYWORD EXTRACTION
# ---------------------------------------------------

def extract_keywords(text: str):

    words = text.split()

    keywords = [w for w in words if len(w) > 5]

    return " ".join(keywords[:8])


# ---------------------------------------------------
# Qwen2.5-VL Fallback
# ---------------------------------------------------

def qwen_vl_fallback(image_path: str) -> tuple:
    """
    Simulated Qwen2.5-VL extraction.
    Replace with real inference when model is installed.
    """

    extracted_text = f"Text extracted from {image_path} using Qwen2.5-VL"

    confidence = 0.9

    return extracted_text, confidence