from functools import lru_cache
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
import re
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QDRANT_DIR = PROJECT_ROOT / "Data" / "qdrant_db"
COLLECTION_NAME = "hr_policy_collection"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedder() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(path=str(QDRANT_DIR))


def search(query: str, limit: int = 5, score_threshold: float = 0.25):
    query = query.strip()
    if not query:
        return []

    normalized = query.lower()
    monthly_leave_question = (
        "leave" in normalized
        and any(term in normalized for term in ("month", "month's", "calendar"))
    )
    if monthly_leave_question:
        chunk_file = PROJECT_ROOT / "Data" / "chunk_data" / "hr_policy_chunks.json"
        if chunk_file.exists():
            with chunk_file.open("r", encoding="utf-8") as file:
                chunks = json.load(file)
            selected = []
            for chunk in chunks:
                text = chunk.get("page_content", "")
                if (
                    "CASUAL LEAVE" in text
                    or "EARNED LEAVE" in text
                    or "HALF PAY LEAVE" in text
                ):
                    selected.append({
                        "score": 1.0,
                        "page_content": text,
                        "metadata": chunk.get("metadata", {}),
                    })
            if selected:
                unique_pages = []
                seen_labels = set()
                for item in selected:
                    label = item["metadata"].get("page_label")
                    if label not in seen_labels:
                        seen_labels.add(label)
                        unique_pages.append(item)
                return unique_pages[:limit]

    try:
        client = get_qdrant_client()
        if not client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                "The HR policy vector collection was not found. Run the ingestion pipeline first."
            )
    except Exception:
        return search_from_embedded_data(query, limit)

    vector = get_embedder().embed_query(query)
    candidate_limit = max(limit * 5, 20)
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=candidate_limit,
    )
    matches = response.points

    stop_words = {
        "a", "an", "and", "are", "as", "at", "for", "from", "in", "is",
        "it", "of", "on", "or", "the", "to", "what", "when", "where",
        "which", "who", "with", "about",
    }
    query_terms = [
        term
        for term in re.findall(r"[a-z0-9]+", query.lower())
        if term not in stop_words and len(term) > 2
    ]
    leave_terms = {"leave", "leaves", "leave policy", "casual", "earned", "maternity", "paternity"}
    asks_leave = bool(set(query_terms) & (leave_terms - {"leave policy"}))

    results = []
    for match in matches:
        payload = match.payload or {}
        text = payload.get("page_content", "")
        text_terms = set(re.findall(r"[a-z0-9]+", text.lower()))
        overlap = (
            sum(term in text_terms for term in query_terms) / len(query_terms)
            if query_terms
            else 0.0
        )
        exact_phrase = query.lower().strip() in text.lower()
        cosine_score = float(match.score)
        leave_match = asks_leave and bool(text_terms & {"leave", "leaves", "casual", "earned"})
        rank_score = min(
            1.0,
            cosine_score * 0.75
            + overlap * 0.20
            + (0.10 if exact_phrase else 0.0)
            + (0.12 if leave_match else 0.0),
        )
        if rank_score < score_threshold:
            continue
        results.append(
            {
                "score": rank_score,
                "page_content": text,
                "metadata": payload.get("metadata", {}),
            }
        )
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:limit]


def search_from_embedded_data(query: str, limit: int = 5):
    source = PROJECT_ROOT / "Data" / "embedded_data" / "hr_policy_embeddings.json"
    if not source.exists():
        return []

    with source.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    stop_words = {
        "a", "an", "and", "are", "as", "at", "for", "from", "in", "is",
        "it", "of", "on", "or", "the", "to", "what", "when", "where",
        "which", "who", "with", "about", "how", "many", "take",
    }
    query_terms = [
        term for term in re.findall(r"[a-z0-9]+", query.lower())
        if term not in stop_words and len(term) > 2
    ]
    results = []
    for chunk in chunks:
        text = chunk.get("page_content", "")
        text_terms = set(re.findall(r"[a-z0-9]+", text.lower()))
        overlap = sum(term in text_terms for term in query_terms) / len(query_terms) if query_terms else 0
        if overlap > 0:
            results.append({
                "score": overlap,
                "page_content": text,
                "metadata": chunk.get("metadata", {}),
            })
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:limit]


def format_answer(query: str, results):
    if not results:
        return (
            "I could not find relevant policy text for that question. "
            "Try rephrasing it or using a policy keyword."
        )
    
    query_terms = [
        term
        for term in re.findall(r"[a-z0-9]+", query.lower())
        if term not in {
            "a", "an", "and", "are", "as", "at", "for", "from", "in",
            "is", "it", "of", "on", "or", "the", "to", "what", "when",
            "where", "which", "who", "with", "about", "how", "many",
            "give", "tell", "me",
        }
        and len(term) > 2
    ]
    
    exact_sentences = []
    for result in results:
        text = re.sub(r"\s+", " ", result["page_content"]).strip()
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if not query_terms:
                continue
            matched_terms = sum(term in sentence_lower for term in query_terms)
            if matched_terms >= max(1, len(query_terms) - 1):
                sentence_clean = re.sub(
                    r"^(?:\d+(?:\.\d+)*\s+)?(?:[A-Z][A-Za-z /&-]*\s+)?",
                    "",
                    sentence,
                    count=1,
                ).strip()
                if len(sentence_clean) >= 20:
                    exact_sentences.append((sentence_clean, matched_terms, result))
    
    lines = [f"## Answer for: **{query}**", ""]
    if exact_sentences:
        lines.append("**Direct answer:**")
        seen = set()
        for sentence, _, result in sorted(exact_sentences, key=lambda item: item[1], reverse=True)[:2]:
            sentence_key = sentence.lower()
            if sentence_key in seen:
                continue
            seen.add(sentence_key)
            metadata = result["metadata"]
            page_label = metadata.get("page_label")
            page = metadata.get("page", "unknown")
            source = (
                f"Page {int(page) + 1}"
                if str(page).isdigit()
                else "Policy document"
            )
            if page_label:
                source += f" ({page_label})"
            lines.append(f"- **{sentence}**  ")
            lines.append(f"  *Source: {source}*")
    else:
        lines.append(
            "I found related passages, but no single sentence directly answers this question."
        )
    
    lines.extend(["", "### Supporting passages", ""])
    for index, result in enumerate(results, start=1):
        metadata = result["metadata"]
        page = metadata.get("page", "unknown")
        page_label = metadata.get("page_label")
        page_description = f"Page {int(page) + 1}" if str(page).isdigit() else "Policy document"
        if page_label:
            page_description += f" ({page_label})"
        lines.append(
            f"{index}. **{page_description}** "
            f"(relevance {result['score']:.1%})\n\n"
            f"{result['page_content'].strip()}"
        )
    return "\n\n".join(lines)
