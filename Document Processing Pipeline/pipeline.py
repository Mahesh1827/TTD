"""
Pipeline Logic for Document Processing.
"""

import os
import fitz

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from tools import (
    primary_ocr,
    web_search_agent,
    embedding_model,
    qwen_vl_fallback,
    clean_text,
    extract_keywords,
)


def document_processing_pipeline(pdf_path: str, confidence_threshold: float = 0.85):

    doc = fitz.open(pdf_path)

    processed_documents = []

    for page_num in range(len(doc)):

        # ------------------------------------------------
        # STEP 1 — Convert PDF Page to Image
        # ------------------------------------------------

        page = doc.load_page(page_num)

        pix = page.get_pixmap()

        img_path = f"page_{page_num}.png"

        pix.save(img_path)

        # ------------------------------------------------
        # STEP 2 — PaddleOCR
        # ------------------------------------------------

        ocr_result = primary_ocr.ocr(img_path)

        confidence_scores = []
        text_lines = []

        if ocr_result:

            for res in ocr_result:
                for line in res:
                    text_lines.append(line[1][0])
                    confidence_scores.append(line[1][1])

        avg_confidence = (
            sum(confidence_scores) / len(confidence_scores)
            if confidence_scores
            else 0
        )

        extracted_text = ""

        # ------------------------------------------------
        # STEP 3 — Confidence Check
        # ------------------------------------------------

        if avg_confidence >= confidence_threshold:

            extracted_text = "\n".join(text_lines)

            clean_output = clean_text(extracted_text)

        else:

            # ---------------------------------------------
            # STEP 4 — Qwen2.5-VL fallback
            # ---------------------------------------------

            vlm_text, vlm_confidence = qwen_vl_fallback(img_path)

            if vlm_confidence >= confidence_threshold:

                clean_output = clean_text(vlm_text)

            else:

                # -----------------------------------------
                # STEP 5 — Web Search Fallback
                # -----------------------------------------

                query = extract_keywords(vlm_text)

                search_results = web_search_agent.invoke(query)

                web_content = []

                for res in search_results:

                    if "content" in res:

                        web_content.append(res["content"])

                extracted_text = "\n".join(web_content)

                clean_output = clean_text(extracted_text)

        # ------------------------------------------------
        # STEP 6 — Store Clean Text
        # ------------------------------------------------

        if clean_output:

            processed_documents.append(
                Document(
                    page_content=clean_output,
                    metadata={
                        "source": pdf_path,
                        "page": page_num,
                    },
                )
            )
            print(f"✅ Page {page_num + 1} successfully processed.")

        # Remove temp image
        if os.path.exists(img_path):
            os.remove(img_path)

    # ------------------------------------------------
    # STEP 7 — Chunking
    # ------------------------------------------------

    if processed_documents:

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
        )

        chunked_docs = text_splitter.split_documents(processed_documents)

        # ------------------------------------------------
        # STEP 8 — Embedding Generation
        # ------------------------------------------------

        vector_db = FAISS.from_documents(chunked_docs, embedding_model)

        vector_db.save_local("tirumala_vector_kb")

        print("Vector database created successfully")

        return vector_db

    else:

        print("No documents processed")

        return None