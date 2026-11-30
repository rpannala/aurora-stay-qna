
import os

import requests
import streamlit as st


# ---------------------------------------------------------
# Configuration (overridable through environment variables)
# ---------------------------------------------------------

# Same variable name as the notebook's inference section, e.g.
# docker run -e BACKEND_URL=https://<codespace>-7860.app.github.dev ...
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:7860").rstrip("/")
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "180"))   # seconds


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Aurora Stays",
    page_icon="🏨",
    layout="wide"
)


# ---------------------------------------------------------
# Sidebar - model parameters
# ---------------------------------------------------------

with st.sidebar:

    st.header("⚙️ Parameters")

    k = st.slider(
        "k (chunks to retrieve)",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of relevant chunks fetched by the hybrid retriever."
    )

    effort = st.select_slider(
        "Reasoning effort",
        options=["low", "medium", "high"],
        value="low",
        help="How much Claude reasons before answering. Higher is slower but can help multi-part questions."
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=512,
        max_value=8192,
        value=2048,
        step=256,
        help="Caps Claude's reasoning plus answer tokens together."
    )

    st.caption(f"Backend: {BACKEND_URL}")


# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.title("🏨 Aurora Stays")
st.write("Internal policy assistant: ask a question about AuroraStay booking, room, refund, or guest-conduct policies. "
         "Always check the supporting chunks before quoting a guest.")

# Supporting sources are shown by default (source-display requirement)
response_type = st.radio(
    "Response mode",
    ["Answer + Relevant Chunks", "Answer only"],
    index=0,
    horizontal=True
)

query = st.text_input(
    "Your question",
    placeholder="e.g., What is the pet fee at ASH-MIA Brickell, and is it refundable?"
)


# ---------------------------------------------------------
# Submit
# ---------------------------------------------------------

if st.button("Submit", type="primary"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:
        endpoint = "/v1/answer" if response_type == "Answer only" else "/v1/answer_with_relevant_chunks"
        payload = {"query": query, "k": k, "effort": effort, "max_tokens": max_tokens}

        try:
            with st.spinner("Thinking…"):
                response = requests.post(f"{BACKEND_URL}{endpoint}", json=payload, timeout=REQUEST_TIMEOUT)

            if response.status_code == 200:
                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                if response_type != "Answer only":
                    st.subheader("Relevant Chunks")
                    for i, chunk in enumerate(result["relevant_chunks"], start=1):
                        with st.expander(f"Source chunk {i}"):
                            st.write(chunk)
            else:
                # The backend returns structured JSON errors: show its message when available
                try:
                    message = response.json().get("message", "")
                except ValueError:
                    message = ""
                st.error(f"The RAG API returned HTTP {response.status_code}. {message}")

        except requests.exceptions.Timeout:
            st.error(f"The RAG API did not respond within {REQUEST_TIMEOUT:.0f} seconds. Please try again.")
        except requests.exceptions.RequestException:
            st.error(f"Unable to connect to the RAG API at {BACKEND_URL}. Please make sure the backend service is running.")
