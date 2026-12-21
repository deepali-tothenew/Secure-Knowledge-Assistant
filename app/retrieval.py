"""Hybrid retrieval: OpenAI embeddings + BM25, fused with RRF, behind team access."""

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings
from openai import OpenAI

from app.ingestion import Document, Section

EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage" / "chroma"
COLLECTION_NAME = "sections"

EMBED_BATCH_SIZE = 100
CANDIDATE_POOL = 20
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

# Teams whose documents each requesting team may see.
TEAM_ACCESS: dict[str, tuple[str, ...]] = {
    "hr": ("hr", "all"),
    "finance": ("finance", "all"),
    "general": ("all",),
}


@dataclass(frozen=True)
class IndexStats:
    embedded: int
    metadata_updated: int
    removed: int
    unchanged: int


@dataclass(frozen=True)
class RetrievedSection:
    section_id: str
    title: str
    heading: str
    heading_path: tuple[str, ...]
    doc_id: str
    version: str
    team: str
    date: str
    source: str
    status: str | None
    confidentiality: str | None
    content: str
    score: float = 0.0
    semantic_rank: int | None = None
    keyword_rank: int | None = None


@dataclass(frozen=True)
class Source:
    doc_id: str
    title: str
    version: str
    team: str
    date: str
    source: str
    status: str | None
    confidentiality: str | None
    section_count: int


class Retriever:
    def __init__(
        self,
        storage_dir: Path = DEFAULT_STORAGE_DIR,
        openai_client: OpenAI | None = None,
    ) -> None:
        # Embedded, on-disk Chroma only; no HTTP server is ever started.
        client = chromadb.PersistentClient(
            path=str(storage_dir), settings=Settings(anonymized_telemetry=False)
        )
        self._collection = client.get_or_create_collection(
            COLLECTION_NAME,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        self._openai = openai_client

    def index(self, documents: list[Document]) -> IndexStats:
        """Make the index mirror `documents`, embedding only new or changed text."""
        sections = [s for d in documents for s in d.sections]
        existing = self._collection.get(include=["metadatas"])
        stored = dict(zip(existing["ids"], existing["metadatas"]))

        to_embed: list[Section] = []
        to_update: list[Section] = []
        for section in sections:
            metadata = _to_metadata(section)
            old = stored.get(section.section_id)
            if old is None or old["text_hash"] != metadata["text_hash"]:
                to_embed.append(section)
            elif old != metadata:
                to_update.append(section)

        if to_embed:
            embeddings = self._embed([_section_text(_to_metadata(s), s.content) for s in to_embed])
            self._collection.upsert(
                ids=[s.section_id for s in to_embed],
                embeddings=embeddings,
                documents=[s.content for s in to_embed],
                metadatas=[_to_metadata(s) for s in to_embed],
            )
        if to_update:
            self._collection.update(
                ids=[s.section_id for s in to_update],
                metadatas=[_to_metadata(s) for s in to_update],
            )

        current_ids = {s.section_id for s in sections}
        stale = [i for i in stored if i not in current_ids]
        if stale:
            self._collection.delete(ids=stale)

        return IndexStats(
            embedded=len(to_embed),
            metadata_updated=len(to_update),
            removed=len(stale),
            unchanged=len(sections) - len(to_embed) - len(to_update),
        )

    def search(self, query: str, user_team: str, top_k: int = 5) -> list[RetrievedSection]:
        """Return the top_k sections the team may see, ranked by hybrid RRF."""
        if not query.strip():
            raise ValueError("query must not be empty")
        where = _access_filter(user_team)
        corpus = self._collection.get(where=where, include=["documents", "metadatas"])
        if not corpus["ids"]:
            return []

        rows = {
            id_: (doc, meta)
            for id_, doc, meta in sorted(
                zip(corpus["ids"], corpus["documents"], corpus["metadatas"])
            )
        }

        semantic = self._collection.query(
            query_embeddings=self._embed([query]),
            n_results=min(CANDIDATE_POOL, len(rows)),
            where=where,
        )["ids"][0]
        keyword = bm25_rank(
            query, {i: _section_text(meta, doc) for i, (doc, meta) in rows.items()}
        )[:CANDIDATE_POOL]

        fused = reciprocal_rank_fusion([semantic, keyword])
        ranked = sorted(fused, key=lambda i: (-fused[i], i))[:top_k]
        return [
            _to_result(
                i,
                *rows[i],
                score=fused[i],
                semantic_rank=semantic.index(i) + 1 if i in semantic else None,
                keyword_rank=keyword.index(i) + 1 if i in keyword else None,
            )
            for i in ranked
        ]

    def get_section(self, section_id: str, user_team: str) -> RetrievedSection | None:
        """Return one section, or None if it is missing OR not visible to the team."""
        found = self._collection.get(
            ids=[section_id],
            where=_access_filter(user_team),
            include=["documents", "metadatas"],
        )
        if not found["ids"]:
            return None
        return _to_result(found["ids"][0], found["documents"][0], found["metadatas"][0])

    def list_sources(self, user_team: str) -> list[Source]:
        """List the current documents visible to the team."""
        found = self._collection.get(where=_access_filter(user_team), include=["metadatas"])
        sources: dict[tuple[str, str], Source] = {}
        for meta in found["metadatas"]:
            key = (meta["doc_id"], meta["version"])
            count = sources[key].section_count if key in sources else 0
            sources[key] = Source(
                doc_id=meta["doc_id"],
                title=meta["title"],
                version=meta["version"],
                team=meta["team"],
                date=meta["date"],
                source=meta["source"],
                status=meta["status"] or None,
                confidentiality=meta["confidentiality"] or None,
                section_count=count + 1,
            )
        return [sources[key] for key in sorted(sources)]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        client = self._openai or self._create_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            response = client.embeddings.create(
                model=EMBEDDING_MODEL, input=texts[start : start + EMBED_BATCH_SIZE]
            )
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return vectors

    def _create_client(self) -> OpenAI:
        self._openai = create_openai_client()
        return self._openai


def create_openai_client() -> OpenAI:
    """Build an OpenAI client from the OPENAI_API_KEY environment variable."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set")
    return OpenAI(api_key=api_key)


def _access_filter(user_team: str) -> dict:
    """The single place where team access and version rules are defined.

    Applied inside every database read, so sections the team may not see
    (other teams, superseded versions) are never fetched or scored.
    """
    if user_team not in TEAM_ACCESS:
        raise ValueError(f"Unknown team '{user_team}'; expected one of {sorted(TEAM_ACCESS)}")
    return {
        "$and": [
            {"team": {"$in": list(TEAM_ACCESS[user_team])}},
            {"is_superseded": False},
        ]
    }


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Fuse ranked id lists: score(id) = sum of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank)
    return scores


def bm25_rank(query: str, corpus: dict[str, str]) -> list[str]:
    """Rank corpus ids by Okapi BM25 against the query; non-matches are omitted."""
    docs = {id_: Counter(_tokenize(text)) for id_, text in corpus.items()}
    lengths = {id_: sum(tf.values()) for id_, tf in docs.items()}
    avg_len = sum(lengths.values()) / len(docs) if docs else 0.0

    scores: dict[str, float] = {}
    for term in set(_tokenize(query)):
        df = sum(1 for tf in docs.values() if term in tf)
        if not df:
            continue
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for id_, tf in docs.items():
            if term in tf:
                norm = 1 - BM25_B + BM25_B * lengths[id_] / avg_len
                scores[id_] = scores.get(id_, 0.0) + idf * tf[term] * (BM25_K1 + 1) / (
                    tf[term] + BM25_K1 * norm
                )
    return sorted(scores, key=lambda i: (-scores[i], i))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _section_text(metadata: dict, content: str) -> str:
    """Text used for both embedding and keyword search."""
    path = " > ".join(json.loads(metadata["heading_path"]))
    return f"{metadata['title']}\n{path}\n\n{content}"


def _to_metadata(section: Section) -> dict:
    """Flat Chroma metadata. Optional fields use "" so updates overwrite them."""
    meta = section.metadata
    status = meta.status or ""
    metadata = {
        "doc_id": meta.doc_id,
        "title": meta.title,
        "team": meta.team,
        "date": meta.date,
        "version": meta.version,
        "source": meta.source,
        "status": status,
        "confidentiality": meta.confidentiality or "",
        "heading": section.heading,
        "heading_path": json.dumps(section.heading_path),
        "is_superseded": status.strip().lower().startswith("superseded"),
    }
    text = _section_text(metadata, section.content)
    metadata["text_hash"] = hashlib.sha256(f"{EMBEDDING_MODEL}\0{text}".encode()).hexdigest()
    return metadata


def _to_result(
    section_id: str,
    content: str,
    metadata: dict,
    score: float = 0.0,
    semantic_rank: int | None = None,
    keyword_rank: int | None = None,
) -> RetrievedSection:
    return RetrievedSection(
        section_id=section_id,
        title=metadata["title"],
        heading=metadata["heading"],
        heading_path=tuple(json.loads(metadata["heading_path"])),
        doc_id=metadata["doc_id"],
        version=metadata["version"],
        team=metadata["team"],
        date=metadata["date"],
        source=metadata["source"],
        status=metadata["status"] or None,
        confidentiality=metadata["confidentiality"] or None,
        content=content,
        score=score,
        semantic_rank=semantic_rank,
        keyword_rank=keyword_rank,
    )
