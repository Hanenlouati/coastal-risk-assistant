from coastal.ingest import chunk_words, clean, drop_references


def test_clean_drops_headers_page_numbers_and_joins_hyphens():
    raw = "Summary for Policymakers\n12\nSea level will con-\ntinue to rise\nunder all scenarios."
    assert clean(raw) == "Sea level will continue to rise under all scenarios."


def test_chunk_words_overlap_and_coverage():
    words = [f"w{i}" for i in range(700)]
    chunks = chunk_words(" ".join(words), size=300, overlap=100)
    assert [len(c.split()) for c in chunks] == [300, 300, 300]       # windows start at 0, 200, 400
    assert chunks[1].split()[:100] == chunks[0].split()[200:]        # 100 words shared with the previous chunk
    assert chunks[-1].split()[-1] == "w699"                          # nothing lost at the end


def test_chunk_words_short_text_is_one_chunk():
    assert chunk_words("only a few words") == ["only a few words"]


def test_drop_references_removes_bibliography_pages():
    pages = [{"doc": "A", "page": 1, "text": "Intro"},
             {"doc": "A", "page": 2, "text": "Body\nReferences\nSmith 2020"},
             {"doc": "A", "page": 3, "text": "Jones 2019"},
             {"doc": "B", "page": 1, "text": "Other doc"}]
    assert [(p["doc"], p["page"]) for p in drop_references(pages)] == [("A", 1), ("B", 1)]


def test_markdown_sections_strip_markup_and_keep_subsections():
    from coastal.papers import cite_paper, markdown_sections
    md = "# Title\nIntro ![badge](b.svg) see [repo](http://x).\n## Method\nUses **k**.\n### Detail\nMore.\n## Run\nbash"
    assert markdown_sections(md) == [("", "Intro see repo."), ("Method", "Uses k. ### Detail More."), ("Run", "bash")]
    assert cite_paper({"source": "Doc", "page": "Method"}) == "Doc, § Method"
    assert cite_paper({"source": "Doc", "page": 4}) == "Doc, p.4"
