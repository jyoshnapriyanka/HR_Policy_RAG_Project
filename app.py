import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from RAG.query import format_answer, search


st.set_page_config(
    page_title="HR Policy RAG",
    page_icon="",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        background: linear-gradient(135deg, #172554 0%, #1d4ed8 100%);
        color: white;
        margin-bottom: 1rem;
    }
    .main-header h1 {
        color: white;
        margin-bottom: 0.25rem;
    }
    .main-header p {
        color: #dbeafe;
        margin: 0;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid #e5e7eb;
        border-radius: 0.75rem;
        padding: 0.5rem 1rem;
        margin-bottom: 0.75rem;
        background: white;
        color: #111827;
        font-size: 1rem;
        line-height: 1.55;
        overflow-wrap: anywhere;
        word-break: normal;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] strong {
        color: #111827;
    }
    [data-testid="stChatMessage"] em {
        color: #475569;
    }
    [data-testid="stChatMessage"] .stMarkdown,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        color: #111827;
    }
    [data-testid="stAlert"] {
        color: #111827;
        font-size: 1rem;
        line-height: 1.5;
    }
    [data-testid="stChatInput"] {
        border-radius: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-header">
        <h1>HR Policy Assistant</h1>
        <p>Ask a question and get answers with supporting policy passages.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Search Settings")
    result_count = st.slider("Number of passages", 1, 10, 5)
    score_threshold = st.slider("Minimum relevance", 0.0, 1.0, 0.35, 0.05)
    st.divider()
    st.markdown("**Dataset**")
    st.caption("Sample HR Policy Handbook")
    st.info("Answers are based on retrieved policy text, not official HR advice.")
    st.warning(
        "The assistant currently uses the Sample HR Policy Handbook. "
        "It is a demo dataset, not a Google policy document."
    )
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown("#### Suggested questions")
    col1, col2 = st.columns(2)
    suggestions = [
        "What types of leave are provided?",
        "How much casual leave is available?",
        "What is the maternity leave policy?",
        "What is the resignation notice period?",
    ]
    for index, suggestion in enumerate(suggestions):
        column = col1 if index % 2 == 0 else col2
        if column.button(suggestion, use_container_width=True):
            st.session_state.pending_prompt = suggestion

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.session_state.pop("pending_prompt", None)
if prompt is None:
    prompt = st.chat_input("Ask a question about the HR policy...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the policy manual..."):
            try:
                results = search(prompt, limit=result_count, score_threshold=score_threshold)
                answer = format_answer(prompt, results)
            except Exception as exc:
                answer = f"**Unable to search:** {exc}"

        if "### Supporting passages" in answer:
            main_answer, supporting_passages = answer.split("### Supporting passages", 1)
            if "no single sentence directly answers this question" in main_answer:
                main_answer = main_answer.replace(
                    "I found related passages, but no single sentence directly answers this question.",
                    "I found related passages, but no single sentence directly answers this question.\n\n"
                    "Review the supporting passages below.",
                )
                st.warning(main_answer.strip())
            else:
                st.success(main_answer.strip())
            st.markdown("### Supporting passages")
            st.markdown(supporting_passages.strip())
        else:
            st.info(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
