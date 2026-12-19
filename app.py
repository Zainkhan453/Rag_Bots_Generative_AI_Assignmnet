"""Interactive, source-grounded demonstration for Generative AI Assignment 1.

Author: Zain Khan
Student ID: F2023266844
Section: V4
"""

import streamlit as st

from rag_engine import HANDBOOK_QUESTIONS, HANDBOOK_URL, JAZZ_QUESTIONS, RagEngine

st.set_page_config(page_title="RAG Lab | Jazz & UMT", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner=False)
def engine():
    return RagEngine()


def source_link(chunk):
    url = chunk["url"]
    if "pdf_page" in chunk:
        return f"{url}#page={chunk['pdf_page']}"
    return url


st.title("RAG Lab")
st.markdown("Ask questions about Jazz Pakistan offers or the UMT student handbook and inspect the evidence behind every answer.")
st.caption("Generative AI · Retrieval-Augmented Generation")

metrics = st.columns(4)
metrics[0].metric("Jazz source pages", "3")
metrics[1].metric("Handbook chunks", "155")
metrics[2].metric("Embedding dimensions", "384")
metrics[3].metric("Retrieved passages", "3")

ask_tab, compare_tab, about_tab = st.tabs(["Ask a question", "Retrieval experiment", "Implementation"])

with ask_tab:
    settings, results = st.columns([1, 2], gap="large")
    with settings:
        st.subheader("Query settings")
        dataset = st.radio("Knowledge base", ["Jazz Pakistan", "UMT handbook"], horizontal=False)
        if dataset == "Jazz Pakistan":
            method = st.selectbox("Chunking", ["fixed", "heading"], format_func=lambda value: {"fixed": "Fixed size", "heading": "Heading-aware"}[value])
            database = st.selectbox("Vector database", ["Chroma", "Qdrant"])
            examples = [q[0] for q in JAZZ_QUESTIONS] + ["What is the Wi-Fi password at my local Jazz store?"]
        else:
            method, database = "handbook", "Chroma"
            st.caption("Page-local fixed chunks · Chroma")
            examples = HANDBOOK_QUESTIONS + ["What is the password for the Wi-Fi router in my home?"]

        question_key = "question_jazz" if dataset == "Jazz Pakistan" else "question_umt"

        def use_example():
            st.session_state[question_key] = st.session_state[f"{question_key}_example"]

        st.selectbox("Example question", examples, index=None, placeholder="Choose an example", key=f"{question_key}_example", on_change=use_example)
        with st.form(key=f"form_{question_key}"):
            question = st.text_area("Your question", key=question_key, height=100, max_chars=500, placeholder="Type a question about the selected source…")
            submitted = st.form_submit_button("Ask RAG", type="primary", use_container_width=True)

    with results:
        st.subheader("Answer and evidence")
        if submitted:
            if not question.strip():
                st.warning("Enter a question first.")
            else:
                st.session_state.pop("last_result", None)
                try:
                    with st.spinner("Retrieving evidence and checking the answer. First use may take several minutes while models download."):
                        result = engine().answer(question.strip(), method, database)
                    st.session_state["last_result"] = (dataset, method, database, question.strip(), result)
                except Exception as exc:
                    st.error("The RAG runtime could not complete this request. Please retry after the models have finished loading.")
                    with st.expander("Technical details"):
                        st.write(f"{type(exc).__name__}: {exc}")

        last = st.session_state.get("last_result")
        if last and last[:3] == (dataset, method, database):
            _, _, _, asked, result = last
            st.caption(asked)
            if result["source"]:
                source = result["source"]
                st.success(result["answer"])
                st.markdown(f"**Supporting evidence**")
                st.write(result["evidence"])
                st.markdown(f"[Open original source]({source_link(source)})")
                st.caption(f"Chunk {source['chunk_id']} · Retrieval rank {result['rank']} · Reader confidence {result['confidence']:.2f}")
                if "pdf_page" in source:
                    st.caption(f"Physical PDF page {source['pdf_page']} · Printed page {source['printed_page']}")
                else:
                    st.caption(f"Source snapshot date {source['accessed_on']}")
                st.caption(result["mode"])
            else:
                st.info(result["answer"])
            with st.expander("Inspect the three retrieved passages"):
                for rank, chunk in enumerate(result["retrieved"], 1):
                    st.markdown(f"**#{rank} · `{chunk['chunk_id']}`**")
                    st.write(chunk["text"][:450] + ("…" if len(chunk["text"]) > 450 else ""))
                    st.markdown(f"[Source]({source_link(chunk)})")
        else:
            st.info("Choose an example or enter your own question to see a grounded response, citation and retrieved evidence.")

with compare_tab:
    st.subheader("Compare chunking and vector databases")
    st.write("Re-run the three Jazz evaluation questions across all four configurations. Hit@3 measures whether supporting evidence appears in the top three passages.")
    for i, (question, _, _) in enumerate(JAZZ_QUESTIONS, 1):
        st.markdown(f"**Q{i}.** {question}")
    if st.button("Run retrieval comparison", type="primary"):
        try:
            with st.spinner("Embedding and searching the same three questions in Chroma and Qdrant…"):
                st.session_state["evaluation"] = engine().evaluate()
        except Exception as exc:
            st.error(f"Evaluation could not run ({type(exc).__name__}). Please retry.")
    if "evaluation" in st.session_state:
        st.dataframe(st.session_state["evaluation"], hide_index=True, use_container_width=True)
    else:
        st.caption("The completed notebook reported Hit@3 = 3/3 for all four combinations. Run the experiment to calculate fresh results.")

with about_tab:
    st.subheader("How the system works")
    st.markdown("1. Extract and clean three official Jazz pages and the 2025–2026 UMT handbook.\n2. Split into 180-word chunks with a 30-word overlap and retain source metadata.\n3. Generate 384-dimensional MiniLM embeddings and index them in cosine-similarity vector databases.\n4. Retrieve the top three chunks for each question.\n5. Check answerability with MiniLM-SQuAD2, generate with FLAN-T5, and validate against the extracted evidence.")
    st.markdown("The reader confidence threshold is 0.30. This is a heuristic, so the system can reject answerable questions or choose an imperfect supporting span. The demo shows its evidence to make the result reviewable.")
    st.subheader("Official sources")
    st.markdown("- [Weekly Super Max](https://jazz.com.pk/prepaid/weekly-super-max)\n- [Jazz Share](https://jazz.com.pk/prepaid/jazz-share)\n- [Make Your Own Bundle](https://jazz.com.pk/prepaid/make-your-own-bundle/)\n- [UMT undergraduate handbook, 2025–2026](" + HANDBOOK_URL + ")")
    st.caption("Jazz content is the reproducible snapshot used in the assignment. The handbook edition is verified by SHA-256.")
