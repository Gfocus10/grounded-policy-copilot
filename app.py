import json
import os
import sys
from datetime import date
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from google.genai import errors  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from policy_copilot.answer import RETRIEVAL_SCORE_CUTOFF, answer_question  # noqa: E402
from policy_copilot.bootstrap import ensure_index  # noqa: E402
from policy_copilot.config import get_settings  # noqa: E402
from policy_copilot.retrieval import Retriever  # noqa: E402

MAX_QUESTIONS_PER_SESSION = 10

REASONS = {
    "low_retrieval_score": "Nothing in the policy documents is close enough to this question.",
    "model_not_answerable": "The closest passages do not actually answer the question.",
    "unverified_quote": "A draft answer could not be backed by a word-for-word quote, so it was withheld.",
    "no_evidence": "No supporting quote was given, so the answer was withheld.",
    "invalid_model_output": "The AI service returned an unusable reply.",
    "no_hits": "No policy version was in force on the chosen date.",
}

st.set_page_config(page_title="Grounded School Policy Copilot")

try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ.setdefault("GEMINI_API_KEY", st.secrets["GEMINI_API_KEY"])
except Exception:
    pass  # no secrets file when running locally; the .env file is used instead


@st.cache_resource(show_spinner="Building the policy index (first start only)...")
def get_client() -> QdrantClient:
    ensure_index()
    return QdrantClient(path=str(get_settings().index_dir / "qdrant"))


@st.cache_data
def source_urls() -> dict[str, str]:
    path = get_settings().data_dir / "sources.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {doc["file"]: doc["source_url"] for doc in manifest["documents"]}


def quote_block(text: str) -> str:
    return "\n".join("> " + line for line in text.splitlines())


def clean_pdf_spacing(text: str) -> str:
    """The behaviour PDF text has a stray space after some capitals, for example 'P olicy'."""
    return text.replace("P olicy", "Policy")


st.session_state.setdefault("asked", 0)
client = get_client()

with st.sidebar:
    st.header("Policy date")
    as_of = st.date_input(
        "Answer as of",
        value=date.today(),
        min_value=date(2020, 1, 1),
        max_value=date(2035, 12, 31),
        help="The copilot uses the newest version of each policy that was in force on this date.",
    )
    retriever = Retriever(today=as_of, client=client)
    st.subheader("Versions in force")
    if retriever.active:
        for part in retriever.active:
            st.write(
                f"{part.topic} {part.doc_type}: v{part.version}, effective {part.effective_date}")
    else:
        st.warning("No policy version was in force on this date.")

st.title("Grounded School Policy Copilot")
st.caption(
    "Answers come only from public Western Australia Department of Education policy "
    "documents, with a quoted source and the version in force. If the documents do not "
    "answer the question, it says so and points you to a person."
)
st.info("Do not type student names or personal details. Questions are sent to Google's Gemini API.")

with st.form("ask_form"):
    question = st.text_area(
        "Your question",
        placeholder="e.g. Within how many school days must an explanation of a student's absence be provided?",
        height=90,
    )
    ask = st.form_submit_button("Ask", type="primary")

if ask and not question.strip():
    st.warning("Type a question first.")
elif ask:
    if st.session_state.asked >= MAX_QUESTIONS_PER_SESSION:
        st.warning(
            f"This demo allows {MAX_QUESTIONS_PER_SESSION} questions per session. Reload the page to start again.")
    else:
        st.session_state.asked += 1
        with st.spinner("Searching the policies..."):
            try:
                result = answer_question(question.strip(), retriever)
            except errors.APIError:
                st.error(
                    "The AI service is busy or its free quota is used up. Please try again in a minute.")
                st.stop()

        if result.refused:
            st.warning(
                "I can't answer this from the policy documents in force on that date.")
            st.write(REASONS.get(result.reason, result.reason))
            if result.escalation:
                st.subheader("Ask a person")
                st.text(clean_pdf_spacing(result.escalation))
        else:
            st.subheader("Answer")
            st.write(result.answer)
            st.subheader("Evidence")
            urls = source_urls()
            for c in result.citations:
                with st.container(border=True):
                    st.write(c.label)
                    page_word = "pages" if "-" in c.pages else "page"
                    note = f"Version {c.version}, effective {c.effective_date}. PDF {page_word} {c.pages}."
                    if c.kind == "guidance":
                        note += " This passage is guidance, not a rule."
                    st.caption(note)
                    st.markdown(quote_block(c.quote))
                    url = urls.get(c.chunk_id.split(":")[0] + ".pdf")
                    if url:
                        st.markdown(f"[Open the source PDF]({url})")

        with st.expander("How this was decided"):
            st.write(f"Date used: {result.as_of}")
            st.write(
                f"Top retrieval score: {result.top_score:.3f} (cutoff {RETRIEVAL_SCORE_CUTOFF})")
            st.write(f"Outcome: {result.reason}")
            st.write("Passages retrieved:")
            st.code("\n".join(result.retrieved))

st.divider()
st.caption(
    "Training project demo, not legal advice. Behaviour policy v3.0 passed its review date "
    "(17 July 2026), so a newer version may exist."
)
