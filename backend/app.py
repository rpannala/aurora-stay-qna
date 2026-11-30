
# Import necessary libraries
import logging

import anthropic
from flask import Flask, request, jsonify
from werkzeug.exceptions import HTTPException
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import RAG utility functions
from rag_utils import retrieve, rag


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"          # built by this project only (see security note)

DEFAULT_MODEL = "claude-haiku-5-5"
ALLOWED_MODELS = {"claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"}   # explicit allowlist
MAX_QUERY_CHARS = 2000
K_RANGE = (1, 10)
MAX_TOKENS_RANGE = (256, 8192)
ALLOWED_EFFORTS = {"low", "medium", "high"}

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("aurora-api")


# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")


# ---------------------------------------------------------
# Load the embedding model and the saved FAISS vector store (once, at startup)
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# The docstore is pickled: only load the index this project produced (never a user-supplied file)
vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Request validation
# ---------------------------------------------------------

class ValidationError(ValueError):
    """A request parameter is missing, has the wrong type, or is out of range (HTTP 400)."""


def _int_param(data, name, default, low, high):
    value = data.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"'{name}' must be an integer.")
    if not low <= value <= high:
        raise ValidationError(f"'{name}' must be between {low} and {high}.")
    return value


def parse_request(with_generation):
    """Validate the JSON body and return clean parameters."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValidationError("Request body must be a JSON object.")

    query = data.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("'query' must be a non-empty string.")
    if len(query) > MAX_QUERY_CHARS:
        raise ValidationError(f"'query' must be at most {MAX_QUERY_CHARS} characters.")

    params = {"query": query.strip(), "k": _int_param(data, "k", 2, *K_RANGE)}

    if with_generation:
        model_name = data.get("model_name", DEFAULT_MODEL)
        if not isinstance(model_name, str) or model_name not in ALLOWED_MODELS:
            raise ValidationError(f"'model_name' must be one of {sorted(ALLOWED_MODELS)}.")
        effort = data.get("effort", "low")
        if not isinstance(effort, str) or effort not in ALLOWED_EFFORTS:
            raise ValidationError(f"'effort' must be one of {sorted(ALLOWED_EFFORTS)}.")
        params.update(
            model_name=model_name,
            effort=effort,
            max_tokens=_int_param(data, "max_tokens", 2048, *MAX_TOKENS_RANGE),
        )
    return params


# ---------------------------------------------------------
# Structured error handling (always JSON, never an HTML stack trace)
# ---------------------------------------------------------

def _error(status, code, message):
    return jsonify({"error": code, "message": message}), status


@rag_api.errorhandler(ValidationError)
def handle_validation_error(e):
    return _error(400, "invalid_request", str(e))


@rag_api.errorhandler(anthropic.APIStatusError)
def handle_llm_status_error(e):
    log.warning("Claude API error %s: %s", e.status_code, e)
    return _error(502, "llm_api_error", f"The Claude API returned HTTP {e.status_code}.")


@rag_api.errorhandler(anthropic.APIConnectionError)
def handle_llm_connection_error(e):
    log.warning("Claude API unreachable: %s", e)
    return _error(503, "llm_unavailable", "The Claude API could not be reached. Try again shortly.")


@rag_api.errorhandler(HTTPException)
def handle_http_error(e):
    return _error(e.code, e.name.lower().replace(" ", "_"), e.description)


@rag_api.errorhandler(Exception)
def handle_unexpected_error(e):
    log.exception("Unhandled error")
    return _error(500, "internal_error", "Unexpected server error.")


# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """Handles GET requests to the root URL."""
    return "Welcome to the Aurora Stay RAG API!"


@rag_api.get("/health")
def health():
    """Liveness check: confirms the container started and the index is loaded."""
    return jsonify({"status": "ok", "vectors": int(vectorstore.index.ntotal)})


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Returns the top-k relevant chunks.
    Example request: {"query": "What is the cancellation policy?", "k": 3}
    """
    p = parse_request(with_generation=False)
    chunks = retrieve(query=p["query"], k=p["k"], vectorstore=vectorstore)
    return jsonify({"query": p["query"], "k": p["k"], "relevant_chunks": chunks})


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Returns the generated answer and the chunks used to generate it.
    Example request: {"query": "...", "k": 5, "model_name": "claude-haiku-5-5", "effort": "low", "max_tokens": 2048}
    """
    p = parse_request(with_generation=True)
    answer, chunks = rag(
        query=p["query"], k=p["k"], model_name=p["model_name"],
        effort=p["effort"], max_tokens=p["max_tokens"], vectorstore=vectorstore
    )
    return jsonify({**p, "relevant_chunks": chunks, "answer": answer})


@rag_api.post("/v1/answer")
def answer():
    """
    Returns only the generated answer.
    Example request: {"query": "...", "k": 5, "model_name": "claude-haiku-5-5", "effort": "low", "max_tokens": 2048}
    """
    p = parse_request(with_generation=True)
    generated_answer, _ = rag(
        query=p["query"], k=p["k"], model_name=p["model_name"],
        effort=p["effort"], max_tokens=p["max_tokens"], vectorstore=vectorstore
    )
    return jsonify({"answer": generated_answer})


# ---------------------------------------------------------
# Run the Flask application (local debugging only; the container uses gunicorn)
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(debug=True)
