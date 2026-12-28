"""Validate the saved benchmark files and rebuild every figure in the README.

Needs no API key:
    python analyse_results.py
"""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "wikifin_sea_dataset.csv"
RESULTS = ROOT / "data" / "results_llama_3_3_70b_versatile.csv"
JUDGE_FAILED = "Judge query failed"
FUZZY_THRESHOLD = 60


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    results = pd.read_csv(RESULTS)
    judge = results["judge_response"].fillna("").str.strip()
    results["judge_says_no"] = judge.str.upper().str.startswith("NO")
    # API failures are not model errors, so they are set aside, not scored.
    results["scorable"] = results["model_answer"].notna() & ~judge.str.startswith(JUDGE_FAILED)
    results["mismatch"] = results["hallucinated_method_a"] & results["judge_says_no"]
    return pd.read_csv(DATASET), results


def validate(dataset: pd.DataFrame, results: pd.DataFrame) -> dict[str, bool]:
    fuzzy = results["hallucination_score"] < FUZZY_THRESHOLD
    return {
        # Eight older IDs collide because accented letters were replaced by "_".
        "each ID and reference pair is unique": not dataset.duplicated(["id", "reference_answer"]).any(),
        "every question has a reference and a source": bool(
            dataset[["question", "reference_answer", "source_url"]].notna().all().all()
        ),
        "every question was sent to the model once": set(dataset["id"]) == set(results["id"])
        and len(dataset) == len(results),
        "similarity scores are between 0 and 100": bool(results["hallucination_score"].between(0, 100).all()),
        "the fuzzy flag matches the documented threshold": bool((fuzzy == results["hallucinated_method_a"]).all()),
        "at least 90% of answers can be scored": bool(results["scorable"].mean() >= 0.9),
    }


def summarise(dataset: pd.DataFrame, results: pd.DataFrame) -> dict:
    scored = results[results["scorable"]]
    by_language = scored.groupby("language_name").agg(
        scored=("id", "size"), fuzzy=("hallucinated_method_a", "mean"), mismatch=("mismatch", "mean")
    )
    by_language["pairs"] = dataset.groupby("language_name").size()
    by_language["articles"] = dataset.groupby("language_name")["article_title"].nunique()
    shared = dataset.duplicated("question", keep=False)
    return {
        "pairs": len(dataset),
        "articles": int(dataset.groupby("language_name")["article_title"].nunique().sum()),
        "scored": len(scored),
        "api_failures": int((~results["scorable"]).sum()),
        "fuzzy_only_rate": round(float(scored["hallucinated_method_a"].mean()), 3),
        "fuzzy_and_judge_rate": round(float(scored["mismatch"].mean()), 3),
        "pairs_sharing_a_question": int(shared.sum()),
        "by_language": by_language.round(3).to_dict(orient="index"),
    }


def results_markdown(s: dict) -> str:
    lines = [
        "| Language | Articles | Q&A pairs | Scored | Flagged by text match | Flagged by text match and judge |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in sorted(s["by_language"].items(), key=lambda item: -item[1]["pairs"]):
        lines.append(
            f"| {name} | {r['articles']} | {r['pairs']} | {r['scored']} | {r['fuzzy']:.1%} | {r['mismatch']:.1%} |"
        )
    lines.append(
        f"| **All** | **{s['articles']}** | **{s['pairs']}** | **{s['scored']}** | "
        f"**{s['fuzzy_only_rate']:.1%}** | **{s['fuzzy_and_judge_rate']:.1%}** |"
    )
    lines += ["", f"{s['api_failures']} pairs are left out because the API returned no answer or no verdict."]
    return "\n".join(lines)


def main() -> None:
    dataset, results = load()
    checks = validate(dataset, results)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("Validation failed.")
    summary = summarise(dataset, results)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps({"validation": checks, **summary}, indent=2) + "\n", encoding="utf-8"
    )
    markdown = results_markdown(summary)
    readme = ROOT / "README.md"
    block = f"<!-- RESULTS:START -->\n{markdown}\n<!-- RESULTS:END -->"
    text = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block,
                  readme.read_text(encoding="utf-8"), flags=re.DOTALL)
    readme.write_text(text, encoding="utf-8")
    print(markdown)
    print("Pairs sharing a question with another reference:", summary["pairs_sharing_a_question"])


if __name__ == "__main__":
    main()
