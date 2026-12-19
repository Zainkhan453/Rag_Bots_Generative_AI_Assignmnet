# RAG Lab — Jazz & UMT

Generative AI Lab assignment demonstrating retrieval-augmented generation against official Jazz Pakistan webpages and the UMT Undergraduate Participants’ Handbook (2025–2026).

## Interactive demo

**[Open the live RAG application](https://jazz-umt-rag-lab.streamlit.app/)**

The public Streamlit deployment was checked with the Jazz duration question, all three handbook questions, both unsupported questions, and all four retrieval configurations. The four retrieval configurations each returned Hit@3 = 3/3. The handbook answers had the expected PDF page citations.

Run `app.py` with Streamlit. Choose a knowledge base, enter a question or select an example, and inspect the answer, source citation and retrieved passages. The **Retrieval experiment** tab reruns the four Jazz comparisons in Chroma and Qdrant.

## Run locally

Use Python 3.12 and a compatible Linux environment (or another environment where the native model dependencies are permitted).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, the activation command is `.venv\Scripts\Activate.ps1`. The original notebook was verified in Google Colab because the local Windows application-control policy blocked a native gRPC library.

The first query downloads the public model weights, creates in-memory indexes, and may take several minutes. No API key is necessary. Hosting requires a Python backend with sufficient RAM and internet access for the initial model downloads.

## Assignment implementation

- **Notebook:** [`RAG_Assignment.ipynb`](RAG_Assignment.ipynb) contains the completed experiment and saved outputs.
- **Web demo:** `app.py` presents both workflows; `rag_engine.py` implements the same chunking, retrieval, and answer-grounding logic.
- **Task 1:** Fixed and heading-aware 180-word chunks, 30-word overlap, Chroma and Qdrant cosine search, top 3 results.
- **Task 2:** 155 page-local handbook chunks in a separate Chroma collection with physical PDF page citations.
- **Models:** `sentence-transformers/all-MiniLM-L6-v2`, `deepset/minilm-uncased-squad2`, and `google/flan-t5-small`.

### Recorded notebook results

| Chunking | Database | Chunks | Hit@3 |
| --- | --- | ---: | ---: |
| Fixed | Chroma | 7 | 3/3 |
| Fixed | Qdrant | 7 | 3/3 |
| Heading-aware | Chroma | 9 | 3/3 |
| Heading-aware | Qdrant | 9 | 3/3 |

The notebook also verified the answers to three UMT questions against physical PDF pages 9, 9 and 10. Both unsupported demonstration questions returned an insufficient-evidence message. These are assignment test results on a small dataset.

## Sources

- [Jazz Weekly Super Max](https://jazz.com.pk/prepaid/weekly-super-max)
- [Jazz Share](https://jazz.com.pk/prepaid/jazz-share)
- [Jazz Make Your Own Bundle](https://jazz.com.pk/prepaid/make-your-own-bundle/)
- [UMT Undergraduate Participants’ Handbook, 2025–2026](https://admin.umt.edu.pk/Media/Site/UMT/SubSites/ORG/FileManager/2026/Jan/Handbook%20Undergraduate%20Studies%202025-26%20150126.pdf)

The Jazz snapshot preserves the assignment's source text and access dates. The PDF is the official 2025–2026 edition and is checked against its SHA-256 before indexing. The source material belongs to its respective publishers.
