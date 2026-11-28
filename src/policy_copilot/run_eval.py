import json
import re
import sys
from collections import Counter
from datetime import date

from policy_copilot.answer import Result, answer_question, normalise
from policy_copilot.config import get_settings
from policy_copilot.retrieval import Retriever


def load_chunk_texts() -> dict[str, str]:
    """Chunk text read straight from the chunk files, independent of the index."""
    texts = {}
    for path in sorted(get_settings().chunks_dir.glob("*.json")):
        for chunk in json.loads(path.read_text(encoding="utf-8")):
            texts[chunk["chunk_id"]] = chunk["text"]
    return texts


def has_phrase(text: str, phrase: str) -> bool:
    """Case-insensitive match that must start at a word boundary."""
    return re.search(r"(?<!\w)" + re.escape(phrase), text, re.IGNORECASE) is not None


def score_question(spec: dict, result: Result, chunk_texts: dict[str, str]) -> dict:
    expect = spec["expect"]
    gold = set(spec.get("gold_chunks", []))
    cited_ids = [c.chunk_id for c in result.citations]
    hit_at_5 = bool(gold & set(result.retrieved)
                    ) if expect != "refuse" else None

    if expect == "refuse":
        checks = {"refused": result.refused}
        passed = result.refused
    elif result.refused:
        checks = {"refused": True}
        passed = expect == "answer_or_refuse"
    else:
        forbidden = set(spec.get("forbidden_sources", []))
        checks = {
            "gold_cited": bool(gold & set(cited_ids)),
            "cited_in_retrieved": all(i in result.retrieved for i in cited_ids),
            "quotes_verbatim": all(
                normalise(c.quote) in normalise(
                    chunk_texts.get(c.chunk_id, ""))
                for c in result.citations
            ),
            "includes_required": all(
                any(has_phrase(result.answer, p) for p in group)
                for group in spec.get("must_include", [])
            ),
            "no_stale_phrase": not any(
                has_phrase(result.answer, p) for p in spec.get("must_not_include", [])
            ),
            "no_forbidden_source": not any(i.split(":")[0] in forbidden for i in cited_ids),
        }
        passed = all(checks.values())

    return {
        "id": spec["id"],
        "category": spec["category"],
        "question": spec["question"],
        "as_of": result.as_of,
        "expect": expect,
        "passed": passed,
        "checks": checks,
        "refused": result.refused,
        "reason": result.reason,
        "top_score": result.top_score,
        "answer": result.answer,
        "citations": [{"chunk_id": c.chunk_id, "quote": c.quote} for c in result.citations],
        "retrieved": result.retrieved,
        "hit_at_5": hit_at_5,
    }


def summarise(records: list[dict]) -> None:
    print("\nPass rate by category")
    categories: dict[str, list[int]] = {}
    for r in records:
        counts = categories.setdefault(r["category"], [0, 0])
        counts[0] += int(r["passed"])
        counts[1] += 1
    for name, (passed, total) in categories.items():
        print(f"  {name}: {passed}/{total}")
    total_passed = sum(int(r["passed"]) for r in records)
    print(f"  overall: {total_passed}/{len(records)}")

    false_refusals = [r for r in records if r["expect"]
                      == "answer" and r["refused"]]
    answered_but_should_refuse = [
        r for r in records if r["expect"] == "refuse" and not r["refused"]]
    stale = [
        r for r in records
        if r["category"] in ("freshness", "as_of") and not r["refused"]
        and not (r["checks"]["no_stale_phrase"] and r["checks"]["no_forbidden_source"])
    ]
    bad_quotes = [r for r in records if not r["refused"]
                  and not r["checks"]["quotes_verbatim"]]
    answer_items = [r for r in records if r["hit_at_5"] is not None]
    hits = sum(int(r["hit_at_5"]) for r in answer_items)

    print("\nProblem counts")
    print(
        f"  false refusals (should answer, refused): {len(false_refusals)} {[r['id'] for r in false_refusals]}")
    print(
        f"  answered but should refuse: {len(answered_but_should_refuse)} {[r['id'] for r in answered_but_should_refuse]}")
    print(
        f"  stale facts or old version cited: {len(stale)} {[r['id'] for r in stale]}")
    print(
        f"  quotes not word for word: {len(bad_quotes)} {[r['id'] for r in bad_quotes]}")
    print(
        f"\nRetrieval hit@5 (gold chunk in top 5): {hits}/{len(answer_items)}")
    print("\nOutcome by reason")
    for reason, count in Counter(r["reason"] for r in records).most_common():
        print(f"  {reason}: {count}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    spec = json.loads((settings.data_dir / "eval" /
                      "test_set.json").read_text(encoding="utf-8"))
    chunk_texts = load_chunk_texts()

    by_date: dict[str, list[dict]] = {}
    for q in spec["questions"]:
        by_date.setdefault(q.get("as_of", spec["default_as_of"]), []).append(q)

    scored: dict[str, dict] = {}
    for as_of, items in by_date.items():
        print(f"\n=== Date used: {as_of} ===")
        with Retriever(today=date.fromisoformat(as_of)) as retriever:
            for q in items:
                result = answer_question(q["question"], retriever)
                record = score_question(q, result, chunk_texts)
                scored[q["id"]] = record
                verdict = "PASS" if record["passed"] else "FAIL"
                print(
                    f"{q['id']} {q['category']:<9} {verdict}  {record['reason']:<22} "
                    f"{record['top_score']:.3f}  {q['question'][:50]}",
                    flush=True,
                )
                if not record["passed"]:
                    failed = [k for k, v in record["checks"].items() if not v]
                    print(f"      failed checks: {failed}")

    records = [scored[q["id"]] for q in spec["questions"]]
    summarise(records)

    out_path = settings.data_dir / "eval" / "test_results.json"
    out_path.write_text(
        json.dumps(
            {"test_set_version": spec["version"], "results": records}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
