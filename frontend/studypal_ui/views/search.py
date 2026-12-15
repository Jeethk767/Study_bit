import streamlit as st

from studypal_ui.components import md, pages_label
from studypal_ui.session import api, call

STRATEGIES = {
    "hybrid_rerank": "Hybrid + reranking (default)",
    "hybrid": "Hybrid: meaning + keywords, fused (RRF)",
    "dense": "Meaning only (embeddings)",
    "dense_mmr": "Meaning, diversified (MMR, the original prototype)",
    "bm25": "Keywords only (BM25)",
}


def render() -> None:
    st.title("Search", anchor=False)
    st.caption(
        "See which passages each search strategy finds for a question, and where each result ranked at "
        "every stage. Chat uses the default strategy to choose the passages it answers from."
    )
    documents = call(lambda: api().list_documents(status="completed"), fallback={"items": []})["items"]
    if not documents:
        st.info("Upload and process a PDF in the **Library** to search it.")
        return

    with st.form("search"):
        query = st.text_input("Question or keywords")
        left, right = st.columns([3, 1])
        strategy = left.selectbox("Strategy", options=list(STRATEGIES), format_func=STRATEGIES.get)
        top_k = right.number_input("Results", min_value=1, max_value=20, value=5)
        titles = {d["id"]: d["title"] for d in documents}
        scope = st.multiselect("Documents", options=list(titles), format_func=titles.get, placeholder="All documents")
        submitted = st.form_submit_button("Search", type="primary", icon=":material/search:")

    if not submitted or not query.strip():
        return
    with st.spinner("Searching…"):
        result = call(lambda: api().search(query, strategy=strategy, top_k=int(top_k), document_ids=scope or None))
    if result is None:
        return
    if result["strategy"] != strategy:
        st.warning(f"The server ran `{result['strategy']}` instead (the reranker isn't available).")
    total = result["timings_ms"].get("total")
    st.caption(f"{len(result['results'])} results from {result['searched_documents']} document(s) in {total:.0f} ms")
    if not result["results"]:
        st.info("Nothing matched.")
    for rank, hit in enumerate(result["results"], start=1):
        with st.container(border=True):
            st.markdown(f"**{rank}\\. {md(hit['document_title'])}**, {pages_label(hit['page_start'], hit['page_end'])}")
            stages = [
                f"meaning #{hit['dense_rank']}" if hit.get("dense_rank") else None,
                f"keywords #{hit['bm25_rank']}" if hit.get("bm25_rank") else None,
                f"fused #{hit['fused_rank']}" if hit.get("fused_rank") else None,
                f"reranker {hit['rerank_score']:.3f}" if hit.get("rerank_score") is not None else None,
            ]
            st.caption(" · ".join(s for s in stages if s) or f"score {hit['score']:.3f}")
            st.write(hit["text"])
