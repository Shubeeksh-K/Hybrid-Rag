from src.chunking.base import Chunk
from src.rag.answer import REFUSAL, Answerer, pack_sources, split_sentences, verify
from src.retrieval.dense import DenseIndex
from src.retrieval.hybrid import Hit, HybridRetriever
from tests.fakes import FakeEmbedder, FakeLLM


def chunk(i, text):
    return Chunk(chunk_id=f"c{i}", strategy="t", text=text, header_path="1 Intro", section_id="1",
                 block_ids=[f"1:b{i}"], line_start=i, line_end=i, n_tokens=20)


def test_split_keeps_math_periods_and_citations():
    s = split_sentences("We have $x = 0.5$ here [1]. Then it follows [2][3]. Last one [1].")
    assert len(s) == 3 and s[1].endswith("[2][3].") or s[1].endswith("[2][3]")


def test_verify_flags_invalid_and_uncited():
    cited, invalid, uncited, refused = verify("First [1]. Second has no citation. Third [9].", 2)
    assert cited == [1, 9] and invalid == [9] and len(uncited) == 1 and not refused


def test_verify_grouped_citations_and_lowercase_sentence():
    cited, invalid, uncited, refused = verify(
        "The equation follows. [1, 3] a boundary term vanishes.", 2
    )
    assert cited == [1, 3]
    assert invalid == [3]
    assert uncited == ["a boundary term vanishes."]
    assert not refused


def test_verify_refusal_is_grounded():
    assert verify(REFUSAL, 3)[3] is True


def test_answerer_end_to_end_with_fake_llm():
    chunks = [chunk(1, "The Klein-Gordon equation is Box phi = m^2 phi."), chunk(2, "Wick theorem contractions.")]
    r = HybridRetriever(chunks, DenseIndex(chunks, FakeEmbedder(), "t", use_cache=False))
    llm = FakeLLM(["The field obeys the Klein-Gordon equation [1]."])
    a = Answerer(r, llm).ask("Klein-Gordon equation")
    assert a.grounded and a.cited == [1]
    assert "Klein-Gordon" in llm.calls[0][1] and "[1]" in llm.calls[0][1]


def sized(i, tokens):
    return Hit(i, 1.0, Chunk(chunk_id=f"c{i}", strategy="t", text=f"text {i}", header_path="1 Intro", section_id="1",
                             block_ids=[f"1:b{i}"], line_start=i, line_end=i, n_tokens=tokens))


def test_pack_stops_when_the_budget_is_used():
    sources = pack_sources([sized(i, 400) for i in range(1, 9)], budget=1500)
    assert [s.n for s in sources] == [1, 2, 3, 4]          # 4 x 400 = 1,600 >= 1,500
    assert sources[0].chunk_id == "c1" and sources[0].tokens == 400


def test_pack_skips_a_chunk_that_would_overshoot_by_half():
    sources = pack_sources([sized(1, 1000), sized(2, 3000), sized(3, 400)], budget=1500)
    assert [s.chunk_id for s in sources] == ["c1", "c3"]   # c2 would pass 1.5x the budget
    assert [s.n for s in sources] == [1, 2]                # numbering stays consecutive
