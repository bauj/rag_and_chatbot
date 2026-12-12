import sys
from pathlib import Path
from unittest.mock import MagicMock

CHATBOT_DIR = Path(__file__).parent.parent
if str(CHATBOT_DIR) not in sys.path:
    sys.path.insert(0, str(CHATBOT_DIR))

from core.corpus_loader import load_corpus_rows, join_chunks_text, join_page_chunks, build_page_catalog


class _FakeCollection:
    def __init__(self, ids, documents, metadatas):
        self._ids = ids
        self._documents = documents
        self._metadatas = metadatas
        self.get_calls = []

    def count(self):
        return len(self._ids)

    def get(self, limit=None, offset=0, include=None):
        self.get_calls.append({"limit": limit, "offset": offset, "include": include})
        end = offset + limit if limit is not None else len(self._ids)
        return {
            "ids": self._ids[offset:end],
            "documents": self._documents[offset:end],
            "metadatas": self._metadatas[offset:end],
        }


def _make_meta(idx):
    return {
        "title": f"Page {idx}",
        "url": f"dir/page_{idx}.html",
        "doc_type": "page",
        "hierarchy": f"H{idx}",
        "chunk_id": idx,
        "module": "MOD",
        "doc_category": "user",
        "parent_doc_id": f"dir/page_{idx}.html",
        "chunk_position": "1/1",
        "quality_score": 0.9,
        "has_code": False,
        "section_id": f"dir/page_{idx}.html#root",
    }


def test_load_corpus_rows_paginates_and_sorts_by_id():
    # Intentionally out of order to verify deterministic ID sort
    order = [4, 1, 3, 0, 2]
    col = _FakeCollection(
        ids=[f"{i:06d}" for i in order],
        documents=[f"body {i}" for i in order],
        metadatas=[_make_meta(i) for i in order],
    )
    vs = MagicMock()
    vs._collection = col

    rows = load_corpus_rows(vs, batch_size=2)

    assert [c["offset"] for c in col.get_calls] == [0, 2, 4]
    assert all(c["limit"] == 2 and c["include"] == ["documents", "metadatas"] for c in col.get_calls)
    assert [r["chunk_id"] for r in rows] == [0, 1, 2, 3, 4]
    assert [r["content"] for r in rows] == [f"body {i}" for i in range(5)]
    assert rows[0]["title"] == "Page 0"
    assert rows[0]["url"] == "dir/page_0.html"
    assert rows[0]["module"] == "MOD"
    assert rows[0]["doc_category"] == "user"
    assert rows[0]["metadata"]["section_id"] == "dir/page_0.html#root"
    assert rows[0]["metadata"]["chunk_position"] == "1/1"
    assert rows[0]["metadata"]["parent_doc_id"] == "dir/page_0.html"


def test_load_corpus_rows_empty_collection_returns_empty_list():
    col = _FakeCollection([], [], [])
    vs = MagicMock()
    vs._collection = col

    rows = load_corpus_rows(vs, batch_size=2)

    assert rows == []
    assert col.get_calls == []


def test_load_corpus_rows_none_vectorstore_returns_empty_list():
    assert load_corpus_rows(None) == []


def test_join_chunks_text_strips_repeated_title_and_overlap():
    fragments = [
        {"title": "MyPage", "content": "MyPage\n\nAlpha beta gamma delta epsilon."},
        {"title": "MyPage", "content": "MyPage\n\ngamma delta epsilon. Zeta eta theta."},
    ]
    joined = join_chunks_text(fragments, max_overlap=50)
    assert joined == "MyPage\n\nAlpha beta gamma delta epsilon. Zeta eta theta."


def test_build_page_catalog_groups_orders_and_disambiguates():
    rows = [
        {
            "title": "Construction Point",
            "content": "Part 2",
            "url": "https://docs.example.org/ConstructionPlugin/pointFeature.html#sec2",
            "module": "SHAPER",
            "doc_category": "user",
            "chunk_id": 2,
            "metadata": {"chunk_position": "2/2", "parent_doc_id": "p1"},
        },
        {
            "title": "Construction Point",
            "content": "Part 1",
            "url": "https://docs.example.org/ConstructionPlugin/pointFeature.html#sec1",
            "module": "SHAPER",
            "doc_category": "user",
            "chunk_id": 1,
            "metadata": {"chunk_position": "1/2", "parent_doc_id": "p1"},
        },
        {
            "title": "Sketch Point",
            "content": "Sketch body",
            "url": "https://docs.example.org/SketchPlugin/pointFeature.html",
            "module": "SHAPER",
            "doc_category": "user",
            "chunk_id": 3,
            "metadata": {"chunk_position": "1/1", "parent_doc_id": "p2"},
        },
        {
            "title": "No URL Page",
            "content": "Fallback body",
            "url": "",
            "module": "MOD",
            "doc_category": "dev",
            "chunk_id": 4,
            "metadata": {"chunk_position": "1/1", "parent_doc_id": "fallback/page.html"},
        },
    ]

    catalog, chunks_by_url = build_page_catalog(rows)

    assert len(catalog) == 3
    by_url = {e["url"]: e for e in catalog}
    c_url = "https://docs.example.org/ConstructionPlugin/pointFeature.html"
    s_url = "https://docs.example.org/SketchPlugin/pointFeature.html"
    assert by_url[c_url]["qualified_name"] == "ConstructionPlugin/pointFeature.html"
    assert by_url[s_url]["qualified_name"] == "SketchPlugin/pointFeature.html"
    assert [c["content"] for c in chunks_by_url[c_url]] == ["Part 1", "Part 2"]
    assert "fallback/page.html" in by_url
    assert by_url["fallback/page.html"]["filename"] == "page.html"


def test_build_page_catalog_empty_rows():
    catalog, chunks_by_url = build_page_catalog([])
    assert catalog == []
    assert chunks_by_url == {}


def test_build_page_catalog_preserves_multi_section_reading_order():
    """chunk_id is per-page reading order while chunk_position is per-section.
    A page with section A (chunks 1/2, 2/2) followed by section B (1/1) must
    keep [A1, A2, B1], NOT pull B1 ahead of A2."""
    rows = [
        {
            "title": "ClassA", "content": "Section B body.",
            "url": "classA.html#secB", "module": "M", "doc_category": "dev",
            "chunk_id": 2,
            "metadata": {"section_id": "classA.html#secB", "chunk_position": "1/1"},
        },
        {
            "title": "ClassA", "content": "Section A part 2.",
            "url": "classA.html#secA", "module": "M", "doc_category": "dev",
            "chunk_id": 1,
            "metadata": {"section_id": "classA.html#secA", "chunk_position": "2/2"},
        },
        {
            "title": "ClassA", "content": "Section A part 1.",
            "url": "classA.html#secA", "module": "M", "doc_category": "dev",
            "chunk_id": 0,
            "metadata": {"section_id": "classA.html#secA", "chunk_position": "1/2"},
        },
    ]
    _catalog, chunks_by_url = build_page_catalog(rows)
    assert [c["content"] for c in chunks_by_url["classA.html"]] == [
        "Section A part 1.",
        "Section A part 2.",
        "Section B body.",
    ]


def test_join_page_chunks_separates_distinct_sections_with_blank_line():
    chunks = [
        {"title": "Page", "content": "Page\n\nAlpha beta.", "metadata": {"section_id": "p#s1"}},
        {"title": "Page", "content": "Page\n\nbeta. Gamma.", "metadata": {"section_id": "p#s1"}},
        {"title": "Page", "content": "Next section heading.", "metadata": {"section_id": "p#s2"}},
    ]
    assert join_page_chunks(chunks) == "Page\n\nAlpha beta. Gamma.\n\nNext section heading."
