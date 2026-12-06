"""Streamlit UI. It only talks to the API over HTTP, so the two can be deployed separately."""

import json
import os

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("API_URL", "http://127.0.0.1:8600")
STATUS_COLOUR = {"ANSWERED": "green", "PARTIAL": "orange", "NOT_FOUND": "blue", "ERROR": "red"}

st.set_page_config(page_title="RAG Practice", layout="wide")
st.title("Document Q&A with citations")


def api(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API}{path}", timeout=120, **kw)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as exc:
        st.error(f"API call {path} failed: {exc}")
        return None


ask_tab, docs_tab, dash_tab = st.tabs(["Ask", "Documents", "Dashboard"])

with ask_tab:
    question = st.text_input("Question", placeholder="e.g. What does FR-15 require?")
    mode = st.radio("Retrieval", ["hybrid", "dense"], horizontal=True,
                    help="hybrid = BM25 + embeddings + rerank (config B); dense = embeddings only (config A)")
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("Retrieving and answering..."):
            st.session_state["last"] = api("POST", "/query", json={"question": question, "retrieval_mode": mode})

    res = st.session_state.get("last")
    if res:
        colour = STATUS_COLOUR.get(res["status"], "gray")
        st.markdown(f":{colour}[**{res['status']}**] · `{res['reason']}` · {res['latency_ms']['total_ms']:.0f} ms")
        st.write(res["answer"])
        for c in res["citations"]:
            st.caption(f"Source: {c['doc']} · {c['location']} · `{c['chunk_id']}`")
        with st.expander("Retrieved passages (evidence)"):
            for h in res["hits"]:
                ch = h["chunk"]
                st.markdown(f"**{ch['doc']}** · {ch['location']} · rerank {h['rerank_score']} · "
                            f"dense #{h['dense_rank']} · bm25 #{h['bm25_rank']}")
                st.text(ch["text"][:600])
        c1, c2, _ = st.columns([1, 1, 6])
        if c1.button("Helpful"):
            api("POST", "/feedback", json={"query_id": res["query_id"], "helpful": True})
            st.toast("Thanks, recorded.")
        if c2.button("Not helpful"):
            api("POST", "/feedback", json={"query_id": res["query_id"], "helpful": False})
            st.toast("Thanks, recorded.")

with docs_tab:
    health = api("GET", "/health")
    if health:
        st.write(f"Indexed chunks: **{health['chunks']}** · LLM: `{health['llm_provider']}/{health['model']}` "
                 f"({health['llm_mode']}) · embeddings: `{health['embed_model']}` · reranker: "
                 f"`{health['rerank_model']}` on {health['backend'].upper()}")
    files = st.file_uploader("Upload PDF, DOCX, TXT or MD", type=["pdf", "docx", "txt", "md"],
                             accept_multiple_files=True)
    if files and st.button("Upload and re-index"):
        with st.spinner("Indexing..."):
            out = api("POST", "/ingest", files=[("files", (f.name, f.getvalue())) for f in files])
        if out:
            st.success(f"Saved {out['saved']} · index now has {out['chunks']} chunks from {out['files']} files")
            if out["rejected"] or out["skipped"]:
                st.warning({"rejected": out["rejected"], "skipped": out["skipped"]})

with dash_tab:
    m = api("GET", "/metrics")
    if m:
        k = st.columns(5)
        k[0].metric("Queries", m["total_queries"])
        k[1].metric("Answered rate", f"{m['answered_rate']:.0%}")
        k[2].metric("Latency p50", f"{m['latency_p50_ms']:.0f} ms")
        k[3].metric("Latency p95", f"{m['latency_p95_ms']:.0f} ms")
        k[4].metric("Helpful rate", "n/a" if m["helpful_rate"] is None else f"{m['helpful_rate']:.0%}")
        st.write("By status:", m["by_status"])
    rows = api("GET", "/events", params={"limit": 200}) or []
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df[["ts", "question", "retrieval_mode", "status", "reason", "top_score", "total_ms", "helpful"]],
                     width="stretch", hide_index=True)
        pick = st.selectbox("Drill down into a query", df["query_id"],
                            format_func=lambda q: df.set_index("query_id").loc[q, "question"][:80])
        row = df.set_index("query_id").loc[pick].to_dict()
        row = {k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()}  # NaN -> null
        for key in ("hits_json", "citations_json"):
            row[key] = json.loads(row[key]) if row.get(key) else []
        st.json(row)
