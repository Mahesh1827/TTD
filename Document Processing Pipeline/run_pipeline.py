import os
from pipeline import document_processing_pipeline


def main():

    print("Running Document Processing Pipeline")

    pdf_files = [

        r"c:\Users\mahesh\Documents\TTD\Data\TTD pilgrimage guidance,Seva & Darshan Services\KIOSK.pdf",

        r"c:\Users\mahesh\Documents\TTD\Data\TTD pilgrimage guidance,Seva & Darshan Services\Tirupati Places.pdf",

    ]

    vector_dbs = []

    for pdf in pdf_files:

        if os.path.exists(pdf):

            print(f"\nProcessing: {pdf}")

            db = document_processing_pipeline(pdf)

            if db:

                vector_dbs.append(db)

        else:

            print(f"File not found: {pdf}")

    if not vector_dbs:

        print("No vector databases created")
        return

    # ------------------------------------------------
    # Merge FAISS indexes
    # ------------------------------------------------

    main_db = vector_dbs[0]

    for db in vector_dbs[1:]:

        main_db.merge_from(db)

    print("\nVector DB ready for RAG queries")

    # ------------------------------------------------
    # Query Testing
    # ------------------------------------------------

    queries = [

        "How many laddus can be purchased in KIOSK?",

        "What is Shilparamam Tirupati?",

        "Is there any zoo in Tirupati?"

    ]

    for q in queries:

        print("\nQuestion:", q)

        results = main_db.similarity_search(q, k=2)

        for i, res in enumerate(results):

            print(f"\nResult {i+1}")

            print(res.page_content[:200])


if __name__ == "__main__":
    main()