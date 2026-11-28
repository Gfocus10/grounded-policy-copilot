import json
import sys
from datetime import date

from policy_copilot.config import get_settings
from policy_copilot.retrieval import Retriever


def candidate_cutoffs(scores: list[float]) -> list[float]:
    """Midpoints between neighbouring scores, plus one below the lowest and one above the highest."""
    ordered = sorted(set(scores))
    cutoffs = [round(ordered[0] - 0.001, 4)]
    cutoffs += [round((a + b) / 2, 4) for a, b in zip(ordered, ordered[1:])]
    cutoffs.append(round(ordered[-1] + 0.001, 4))
    return cutoffs


def evaluate_cutoff(rows: list[dict], cutoff: float) -> dict:
    """The system answers when top_score >= cutoff and refuses otherwise."""
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    kept = [r for r in answerable if r["top_score"] >= cutoff]
    refused = [r for r in unanswerable if r["top_score"] < cutoff]
    recall = len(kept) / len(answerable)
    refusal_rate = len(refused) / len(unanswerable)
    return {
        "cutoff": cutoff,
        "balanced_accuracy": round((recall + refusal_rate) / 2, 4),
        "answerable_kept": f"{len(kept)}/{len(answerable)}",
        "unanswerable_refused": f"{len(refused)}/{len(unanswerable)}",
        "false_refusals": [r["id"] for r in answerable if r["top_score"] < cutoff],
        "false_answers": [r["id"] for r in unanswerable if r["top_score"] >= cutoff],
    }


def choose_cutoff(rows: list[dict]) -> dict:
    """Best balanced accuracy. Cutoffs are tried from low to high and only a strictly
    better score replaces the current best, so ties go to the lower cutoff."""
    best = None
    for cutoff in candidate_cutoffs([r["top_score"] for r in rows]):
        result = evaluate_cutoff(rows, cutoff)
        if best is None or result["balanced_accuracy"] > best["balanced_accuracy"]:
            best = result
    return best


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    spec_path = settings.data_dir / "eval" / "calibration_set.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    as_of = date.fromisoformat(spec["as_of"])

    rows = []
    with Retriever(today=as_of) as retriever:
        for item in spec["questions"]:
            hits = retriever.retrieve(item["question"], top_k=5)
            top = hits[0] if hits else None
            rows.append(
                {
                    "id": item["id"],
                    "answerable": item["answerable"],
                    "question": item["question"],
                    "top_score": round(top.score, 4) if top else 0.0,
                    "top_label": top.payload["label"] if top else "",
                }
            )

    print(f"Date used: {as_of}")
    print("score   type  id   question")
    for row in sorted(rows, key=lambda r: r["top_score"], reverse=True):
        kind = "ANS" if row["answerable"] else "NO "
        print(
            f"{row['top_score']:.3f}  {kind}  {row['id']}  {row['question'][:70]}")

    answerable_scores = [r["top_score"] for r in rows if r["answerable"]]
    unanswerable_scores = [r["top_score"] for r in rows if not r["answerable"]]
    print()
    print(f"Lowest answerable score:    {min(answerable_scores):.3f}")
    print(f"Highest unanswerable score: {max(unanswerable_scores):.3f}")

    chosen = choose_cutoff(rows)
    print()
    print("Chosen cutoff by the fixed rule:")
    for key, value in chosen.items():
        print(f"  {key}: {value}")

    out_path = settings.data_dir / "eval" / "calibration_result.json"
    out_path.write_text(
        json.dumps({"as_of": str(as_of), "rows": rows,
                   "chosen": chosen}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
