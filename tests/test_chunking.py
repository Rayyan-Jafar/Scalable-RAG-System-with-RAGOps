from conftest import service_module

chunking = service_module("ingestion", "chunking")
Block, Chunker, WS = chunking.Block, chunking.Chunker, chunking.WhitespaceTokenCounter


def _blocks(n_paras=40, words=60, section="Coverage"):
    return [Block(text=" ".join(f"word{i}_{j}." if j % 12 == 11 else f"word{i}_{j}" for j in range(words)),
                  page=1 + i // 10, section=section) for i in range(n_paras)]


def test_chunks_respect_size_limit():
    counter = WS()
    for size in (64, 128, 256, 512):
        chunks = Chunker(counter, chunk_size=size, overlap_ratio=0.1).chunk(_blocks())
        assert chunks, size
        # joined text can differ from the sum of unit counts by a token or two
        assert all(counter.count(c.text) <= size + 2 for c in chunks), size


def test_chunk_indexes_are_sequential_and_pages_tracked():
    chunks = Chunker(WS(), chunk_size=128, overlap_ratio=0.0).chunk(_blocks())
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.page <= c.page_end for c in chunks)
    assert chunks[-1].page_end == 4


def test_overlap_repeats_text_between_neighbours():
    no = Chunker(WS(), chunk_size=128, overlap_ratio=0.0).chunk(_blocks())
    ov = Chunker(WS(), chunk_size=128, overlap_ratio=0.2).chunk(_blocks())
    assert not set(no[0].text.split()) & set(no[1].text.split())  # no overlap -> disjoint
    shared = set(ov[0].text.split()) & set(ov[1].text.split())
    assert shared, "consecutive chunks should share the overlap"


def test_section_change_starts_new_chunk_when_chunk_is_substantial():
    excl = [Block(text=" ".join(["excluded"] * 60), page=1, section="Exclusions") for _ in range(5)]
    cond = [Block(text=" ".join(["condition"] * 60), page=2, section="Conditions") for _ in range(5)]
    chunks = Chunker(WS(), chunk_size=512, overlap_ratio=0.1).chunk(excl + cond)
    assert {c.section for c in chunks} == {"Exclusions", "Conditions"}
    # no chunk mixes the two sections, and no overlap is carried across the boundary
    assert not any("excluded" in c.text and "condition" in c.text for c in chunks)


def test_tiny_sections_are_packed_together():
    # 30 one-line definitions must not become 30 chunks
    blocks = [Block(text=f"Term{i}: means something specific about item {i}.", page=1, section=f"Term{i}")
              for i in range(30)]
    chunker = Chunker(WS(), chunk_size=256, overlap_ratio=0.0)
    chunks = chunker.chunk(blocks)
    assert len(chunks) <= 5  # instead of 30
    assert all(c.token_count >= chunker.section_break_tokens for c in chunks[:-1])


def test_long_sentence_is_split_on_tokens():
    blocks = [Block(text=" ".join(["x"] * 2000), page=1)]
    chunks = Chunker(WS(), chunk_size=128, overlap_ratio=0.0).chunk(blocks)
    assert len(chunks) > 10
    assert all(WS().count(c.text) <= 130 for c in chunks)


def test_config_id_is_stable():
    assert Chunker(WS(), chunk_size=512, overlap_ratio=0.1).config_id == "c512-o51"
