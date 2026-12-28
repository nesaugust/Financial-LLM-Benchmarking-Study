# WikiFin-SEA

A pilot benchmark that compares LLM answers to financial questions with Wikipedia, in English and four Southeast Asian languages.

Python, Wikipedia API, Groq API, RapidFuzz · [Research report (Word)](WikiFin_SEA_Research_Report.docx)

**Status:** pilot. One model, Llama 3.3 70B, has been evaluated on 244 question-and-answer pairs.

## 1. The problem

People ask chatbots about loans, inflation and insurance in their own language, while most model testing is in English.

**Question:** how often does a model's answer to a financial question disagree with Wikipedia, and does that vary across English, Indonesian, Vietnamese, Thai and Tagalog?

## 2. The data

Text comes from 61 Wikipedia articles on topics such as GDP, interest rates, bonds, insurance and central banks. Each selected sentence becomes a reference answer, paired with a template question such as "What is Inflation?" or "Apa itu Inflasi?".

`data/wikifin_sea_dataset.csv` stores the question, reference, language, subdomain and source link.

## 3. Data cleaning

1. Download plain article text through the Wikipedia API.
2. Remove headings, citation numbers and short bracketed notes.
3. Split into sentences. Thai is split by line because it does not use full stops.
4. Keep sentences that contain a number, a currency or a financial term.
5. Label a subdomain by keyword.

## 4. Data validation

`analyse_results.py` checks the saved files without an API key. It confirms that every question has a reference and source, every question was sent to the model once, and the flags match the documented threshold. It also separates API failures from real answers, so an outage is not counted as a wrong answer.

## 5. Evaluation method

| Step | Method |
|---|---|
| Text match | RapidFuzz similarity below 60 out of 100 is flagged |
| LLM judge | Llama 3.3 70B decides whether the answer is consistent with the reference |
| Final flag | Both methods must agree |

<!-- RESULTS:START -->
| Language | Articles | Q&A pairs | Scored | Flagged by text match | Flagged by text match and judge |
|---|---:|---:|---:|---:|---:|
| English | 18 | 103 | 103 | 84.5% | 58.3% |
| Indonesian | 16 | 67 | 67 | 79.1% | 55.2% |
| Vietnamese | 10 | 33 | 33 | 66.7% | 60.6% |
| Thai | 10 | 21 | 21 | 100.0% | 57.1% |
| Tagalog | 7 | 20 | 3 | 100.0% | 100.0% |
| **All** | **61** | **244** | **227** | **81.9%** | **58.1%** |

17 pairs are left out because the API returned no answer or no verdict.
<!-- RESULTS:END -->

**How to read this**

- **These are disagreement rates, not confirmed hallucination rates.** 190 of the 244 pairs share a question with another pair but have a different reference sentence. A correct definition of GDP is flagged when the reference is a different fact about GDP.
- Text matching alone is too strict. The judge clears many correct answers that are worded differently.
- Only three Tagalog answers could be scored, because the free API limit was reached. That row should not be compared with the others.
- The judge is the same model that wrote the answers, so it may favour its own wording.
- The research report counts API failures as errors, so its headline is 60.7% instead of the figure above.

## 6. The final product

- A 244-pair dataset with sources in five languages.
- A pipeline that can evaluate further models. Groq and Google are configured.
- An offline analysis that rebuilds the results table.
- A research report.

## Run it

```bash
pip install -r requirements.txt
python analyse_results.py           # rebuild the table above, no API key needed
python -m pytest                    # needs: pip install pytest

export GROQ_API_KEY=your_key        # only needed to run new evaluations
python wikifin_sea_pipeline.py
```

GitHub Actions repeats the validation, analysis and tests on every push.

```text
wikifin_sea_pipeline.py    article download, question building, model evaluation
analyse_results.py         validation and results
data/                      dataset and saved model answers
reports/metrics.json       every result shown above
tests/                     cleaning, scoring and data tests
```

## Limitations and next steps

1. Write one specific question per reference sentence. This is the most important fix.
2. Use a different model as judge, and check a sample against human ratings.
3. Add models, and collect enough Thai and Tagalog pairs to compare languages fairly.

**Author:** Agnes Jeni Makay, Master of Data Science and Decisions, UNSW Sydney · [LinkedIn](https://www.linkedin.com/in/agnes-makay) · [Portfolio](https://nesaugust.github.io/)
