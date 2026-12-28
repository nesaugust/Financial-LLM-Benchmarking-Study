from analyse_results import load, summarise, validate
from wikifin_sea_pipeline import (
    detect_hallucination_fuzzy,
    generate_qa_pairs,
    is_factual_sentence,
    label_subdomain,
    split_into_sentences,
)


def test_saved_files_pass_every_check():
    failed = [name for name, ok in validate(*load()).items() if not ok]
    assert failed == []


def test_api_failures_are_not_scored():
    dataset, results = load()
    summary = summarise(dataset, results)
    assert summary["scored"] + summary["api_failures"] == summary["pairs"] == 244


def test_sentence_cleaning_removes_citations_and_headings():
    text = "== History ==\nInflation is a rise in the general price level.[12] It was 4 percent in 2020 worldwide."
    sentences = split_into_sentences(text, "en")
    assert len(sentences) == 2
    assert not any("[" in s or "==" in s for s in sentences)


def test_factual_filter():
    assert is_factual_sentence("The central bank raised its policy rate to 5 percent in 2023.")
    assert not is_factual_sentence("Too short.")


def test_question_generation_and_subdomain():
    article = {"title": "Inflation", "lang": "en",
               "extract": "Inflation is a general increase in prices across the economy over time."}
    pair = generate_qa_pairs(article)[0]
    assert pair["question"] == "What is Inflation?"
    assert pair["subdomain"] == label_subdomain("inflation") == "Macroeconomics"


def test_fuzzy_match():
    assert detect_hallucination_fuzzy("GDP measures output", "GDP measures output")[0] is False
    assert detect_hallucination_fuzzy("bananas", "GDP measures total output")[0] is True
