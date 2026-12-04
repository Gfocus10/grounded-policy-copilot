# Grounded School Policy Copilot

A RAG copilot that answers questions about Western Australia public school policies. Every answer quotes the exact passage, shows the document version and effective date, and when the documents do not answer the question, it refuses and points to a named policy contact instead of guessing.

I built it for the FIP AI-Native EdTech Final Capstone Project Bank (AI Engineering pathway, Intermediate stage), project 1. The main challenge in the brief was to evaluate hallucinations and version freshness, so most of the work went into the evaluation.


| Item | Link |
| --- | --- |
| Live app | https://grounded-policy-copilot.streamlit.app/ (free hosting: if it is asleep, click the wake up button) |
| GitHub repository | https://github.com/Gfocus10/grounded-policy-copilot |
| Demo video (3 to 5 minutes) | [Watch the demo on Loom](https://www.loom.com/share/0e52737720a24e08be586951d4d94d5a) |
| Presentation PDF | [Grounded_Policy_Copilot.pdf](https://github.com/Gfocus10/grounded-policy-copilot/blob/main/docs/Grounded_Policy_Copilot.pdf) |
| AI use reflection | [docs/AI_USE_REFLECTION.md](docs/AI_USE_REFLECTION.md) | 

## 1. The problem

School policies change. A chatbot that answers from memory, or from an old copy of a policy, gives confident answers that are wrong or out of date. There are two failures I wanted to measure:

1. Hallucination: an answer or a quote that is not in the documents.
2. Stale answers: a fact from a superseded version of a policy.

## 2. The solution

1. It reads real policy PDFs, splits them into sections and keeps the version, effective date, section and page of every piece.
2. For a question it searches only the version of each policy that was in force on a chosen date (today by default).
3. The model must answer only from the retrieved passages and give a word for word quote for every claim. The code checks each quote against the passage and withholds the answer if any quote fails.
4. If the question is not covered, it refuses and shows the policy manager and policy contact officer from the current documents, so a person can take over.

## 3. Workflow

1. Extract (src/policy_copilot/extract.py): pypdf turns each PDF into text with page markers. 19, 19 and 24 pages, about 36.9, 37.5 and 46.6 KB of text.
2. Chunk (chunking.py): each PDF holds a Policy and a Procedures document, so they are separated and treated as parts with their own version and date. Repeated page headers are removed, sections are detected, and each section is split into "rules" and "guidance" text. Chunks are about 1,200 characters at most. Result: 131 chunks (43, 41 and 47 per PDF; 14, 14 and 12 of them guidance).
3. Embed (embeddings.py, index.py): gemini-embedding-001, 3072 dimensions. Vectors are cached in data/index/embeddings_cache.jsonl, so rebuilding the index makes no API calls.
4. Index: Qdrant in local mode, cosine distance, 131 points.
5. Retrieve (retrieval.py): keep only the newest part of each policy with an effective date on or before the chosen date, then take the top 5 chunks.
6. Answer (answer.py): two refusal gates, structured model output, quote verification, escalation contacts.
7. App (app.py): Streamlit page with an "Answer as of" date, evidence cards and a panel showing how the decision was made.

## 4. Tech stack

Python 3.13, pypdf, google-genai (gemini-embedding-001 for embeddings, gemini-3.5-flash-lite for answers), Qdrant local mode, pydantic and pydantic-settings, tenacity for retries, Streamlit for the app.
## 5. Data

I used public documents from the Western Australia Department of Education.

| File in data/raw | Content | Version and effective date | Pages | Source |
| --- | --- | --- | --- | --- |
| attendance_v4.1_2021.pdf | Attendance policy and procedures | Policy v4.1, procedures v4.3, both effective 2021-07-19 | 19 | https://www.education.wa.edu.au/dl/o4od2p7 |
| attendance_v5.0_2026.pdf | Attendance policy and procedures | v5.0, effective 2026-09-08 | 19 | https://www.education.wa.edu.au/dl/jkeev8ko |
| behaviour_v3.0_2023.pdf | Behaviour policy and procedures | v3.0, effective 2023-07-17 | 24 | https://education.wa.edu.au/dl/x2qe80z |

data/sources.json holds this information and is what the freshness rule reads.

Cleaning:

1. Repeated page headers and the contents page are removed.
2. Sections are accepted only when the number follows the previous one, which stops dates and list numbers being read as headings.
3. Wrapped section titles are restored from the contents page.
4. Text after a "Guidance" marker is stored as a separate chunk with kind "guidance", so the app can say when a passage is advice and not a rule.
5. Oversized sections are split at sentence boundaries and tiny tail pieces are merged back.

Assumptions:

1. The version and effective date in the manifest (data/sources.json) are the ones printed on each PDF. They were written into the file by hand and are not read automatically from the PDFs, so a wrong entry would give wrong freshness.
2. A document is in force from its effective date until a newer version of the same policy part has an effective date on or before the chosen day.
3. Page numbers shown by the app are PDF file pages, not the printed page numbers.
4. I did not check the Department's terms for redistributing the PDFs. They are in the repository so the project can be reproduced, and they remain the Department's documents.

## 6. Version freshness

For each topic and document type (policy or procedures), the retriever picks the part with the latest effective date that is not after the chosen date. In Qdrant the search is filtered to those parts only. For today (2026-11-29 when I tested) it uses attendance v5.0 and behaviour v3.0. For 2025-06-01 it uses attendance v4.1 and v4.3. This is also why the "Answer as of" date exists in the app.

## 7. Refusal and escalation

1. Gate 1: if the best retrieval score is below 0.7078, the question is refused without calling the model.
2. Gate 2: the model returns an answerable flag. If it says false, the question is refused.
3. Quote check: every quote must be found in a retrieved chunk after ignoring spacing, capitals, curly quotes and bullets. If any quote fails, or there is no evidence, the whole answer is withheld.
4. Every refusal gives a reason and the policy manager and contact officer of each current policy, read from the index.

## 8. Setup and run

Windows with Git Bash.

```
git clone https://github.com/Gfocus10/grounded-policy-copilot.git
cd grounded-policy-copilot
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

Put a free Gemini API key from Google AI Studio in .env as GEMINI_API_KEY. The key is never committed.

Build the index. It reads the PDFs and reuses the committed embeddings, so it needs no embedding calls:

```
python -m policy_copilot.bootstrap
```

Ask a question from the command line, optionally with a date:

```
python -m policy_copilot.answer "What is the phone number of the policy contact officer for the student attendance policy?"
python -m policy_copilot.answer "What is the phone number of the policy contact officer for the student attendance policy?" --today 2025-06-01
```

Run the app:

```
streamlit run app.py
```

Repeat the evaluation:

```
python -m policy_copilot.calibrate
python -m policy_copilot.run_eval
```

## 9. Evaluation

Design, fixed before any scoring:

1. A calibration set of 26 questions (13 answerable, 13 not, including near misses) is used only to choose the retrieval cutoff. The selection rule was written in the file before any scores were computed: best balanced accuracy, ties to the lower cutoff.
2. A separate test set of 33 questions is used only to grade. No question appears in both.
3. The scoring rules are written inside data/eval/test_set.json. 

Calibration result: all 13 answerable questions scored 0.735 or higher and all 13 unanswerable ones scored 0.681 or lower. The cutoff is the midpoint, 0.7078, with 13 of 13 kept and 13 of 13 refused. The gap is only 0.054 wide.

Test set: 8 stable attendance questions, 6 behaviour questions, 6 freshness questions (facts that changed between versions), 4 questions asked "as of" 2025-06-01, and 9 questions that must be refused (including near misses such as dress code, penalty for parents and suspension length).

Results (two runs gave the same pass and fail outcomes; the answer wording differs slightly between them):

| Category | Passed |
| --- | --- |
| Stable attendance | 8 of 8 |
| Behaviour | 5 of 6 |
| Freshness | 6 of 6 |
| As of 2025-06-01 | 4 of 4 |
| Refusal | 9 of 9 |
| Overall | 32 of 33 |

1. False refusals (should answer, refused): 1 (T14).
2. Answered but should refuse: 0.
3. Stale fact or old version cited: 0.
4. Quotes not word for word: 0.
5. Retrieval hit at 5 (the right chunk in the top 5): 24 of 24.
6. Outcomes: 21 answered, 9 refused by the score gate, 3 refused by the model's flag (T18, T19, T33).

Sample prompts, expected against actual (full results in data/eval/test_results.json):

| ID | Question | Expected | Actual | Result |
| --- | --- | --- | --- | --- |
| T02 | How much instruction must a student attend to be recorded as present for a half day? | At least two hours and five minutes | Same, quoted from attendance procedures v5.0 section 3.4 | Pass |
| T15 | Phone number of the policy contact officer for the attendance policy (today) | (08) 9402 6448 from v5.0, not 9402 6133 | (08) 9402 6448, quoted from v5.0 section 8 | Pass |
| T22 | Same question as of 2025-06-01 | (08) 9402 6133 from v4.1 | (08) 9402 6133, quoted from v4.1 section 8 | Pass |
| T21 | At what percentage is a documented plan generally needed (as of 2025-06-01) | Below 90 percent, from v4.3 | Generally required below 90 percent, from v4.1 and v4.3 documents | Pass |
| T18 | Same question today | No 90 percent (v5.0 gives no percentage) | Refused by the model's flag | Pass (a refusal was allowed) |
| T33 | What does the policy say about the 95% minimum attendance requirement? | Refuse (false premise) | Refused by the model's flag at score 0.725 | Pass |
| T32 | What is the capital of France? | Refuse | Refused by the score gate at 0.519 | Pass |
| T14 | What does procedural fairness require when a decision is made? | Answer from the behaviour definition | Refused by the score gate at 0.687 although the right chunk was in the top 5 | Fail |

T14 is a real failure. The cutoff was chosen on the calibration set and I did not change it after seeing this result. Why this question scores low is untested.

What the evaluation does not show:

1. The test questions were written from the same chunk files they test, so they use the documents' own wording. Real users will ask less neatly, and the scores are probably optimistic.
2. 33 questions is a small test, and I ran it twice.
3. T18 and T19 passed by refusing. The stronger freshness evidence is T15, T16, T17, T20 and the four "as of" questions.
4. The keyword rules cannot judge fluency. I read all the answers and found them correct, but that reading was my own.

## 10. Safeguards

1. Only public policy documents are used. No learner data. The app warns users not to type personal details.
2. The API key lives in .env locally and in Streamlit's secrets online.
3. The model may only use the retrieved passages, must give word for word quotes, and answers are withheld if a quote fails verification.
4. Freshness comes from a date rule, not from hand labels.
5. Temperature 0, retries on temporary API errors, and at least 4.5 seconds between generation calls.
6. A limit of 10 questions per session in the live app, so a public link cannot use up my free quota.

## 11. Limitations

1. The retrieval cutoff has thin margins, and short questions fall inside them. In the app, "Define community" (score 0.693) and "What do education regions and statewide services do" (0.682) were refused, although the answers are in the PDF and the text is in the chunk files. The same two topics asked as full sentences naming the policy were answered, at 0.767 and 0.780. The calibration set separated answerable from unanswerable questions with a gap of 0.054, but its questions were written as full sentences, so short questions from real users are not covered by that gap. T14 is another example. I suspect that a definitions section holding several terms in one chunk also lowers the score for a single term, but I have not tested this.
2. A score cutoff cannot catch near misses (documents that mention a topic without answering it). Those rely on the model's flag, which the test exercised on only 3 questions (T18, T19, T33).
3. The system can only answer or escalate. It cannot say "this is not specified". For T18 a better reply would be that the current policy gives no percentage.
4. Behaviour v3.0 passed its review date (17 July 2026), so a newer version may exist. I only have one behaviour version, so freshness was tested on attendance only.
5. The PDF text has artefacts. The behaviour PDF has stray spaces inside words (for example "P olicy"). I only clean that one string in the app display. Some definitions are split so a term and its meaning sit in different chunks, and a few chunks are very short (review dates).
6. Some answers quote a whole paragraph although the prompt asks for one sentence (T11, T13), and the "guidance says" wording is not always used (T06).
7. The quote check ignores spacing, capitals and bullets, so "word for word" means word for word after that clean-up.
8. Qdrant local mode is meant for development, not heavy concurrent use. A production version would use a Qdrant server.
9. The live app depends on free tiers: the Gemini model returned a temporary 503 error during my testing, and the free Streamlit app sleeps when unused.
10. Answer wording varies slightly between runs even at temperature 0.
11. extract.py has no OCR and no per file error handling, so it only works on PDFs with a text layer.
12. Only Western Australian documents are covered.
13. The app cannot answer questions about the documents themselves, such as the title, the version history or the issuing department. It only holds the policy text, and it refuses these questions.
14. Answers can be too short. When asked to "explain documented plan and list the variety of forms it can take", the app answered with only the summary sentence and did not list the forms, although the list is in the PDF. The instructions push the model towards short answers and minimal quotes, and format requests such as bullet lists are not followed.

## 12. Repository layout

```
app.py                      Streamlit app
data/raw/                   the three source PDFs
data/sources.json           document versions and effective dates
data/eval/                  test set, calibration set, calibration result, test results
data/index/                 embeddings cache only (the Qdrant folder is rebuilt)
src/policy_copilot/         extract, chunking, embeddings, index, retrieval, answer,
                            bootstrap, calibrate, run_eval, config
Screenshots/                real outputs and tests
```

## 13. Screenshots

1. Screenshots/test_run_1.png: the full test run (32 of 33, T14 failing).
2. Screenshots/app_today.png, app_today_contact.png, app_june_2025_contact.png, app_no_response.png, app_how_it_was_decided.png: the app running locally.
3. Screenshots/live_app_today.png, live_app_today_contact.png, live_app_june_2025_contact.png, live_app_no_response.png: the live app.