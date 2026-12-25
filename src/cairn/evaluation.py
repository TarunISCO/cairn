from __future__ import annotations

import math
import re
import statistics
from typing import TYPE_CHECKING, Any

from cairn.models import EvalCase, EvalJudgement, EvalRequest, Principal, SearchHit, SearchRequest

if TYPE_CHECKING:
    from cairn.service import RetrievalService

REGRESSION_TOLERANCE = 0.05
_METRICS = ("hit_rate", "recall", "mrr", "ndcg", "precision")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def judgement_matches(j: EvalJudgement, hit: SearchHit) -> bool:
    c = hit.citation
    candidates = {_norm(x) for x in (c.doc_id, c.external_id, c.filename, c.title) if x}
    if _norm(j.doc) not in candidates:
        return False
    if j.page is not None:
        if c.page_start is None or not (c.page_start <= j.page <= (c.page_end or c.page_start)):
            return False
    if j.contains and _norm(j.contains) not in _norm(hit.text):
        return False
    if j.section and _norm(j.section) not in _norm(c.section):
        return False
    return True


def score_case(case: EvalCase, hits: list[SearchHit], k: int) -> dict[str, Any]:
    """Binary-relevance metrics. Each judgement can be satisfied once, so nDCG and recall are bounded by 1."""
    top = hits[:k]
    matched: set[int] = set()
    first_rank: int | None = None
    dcg = 0.0
    relevant_hits = 0
    for rank, hit in enumerate(top, 1):
        hit_matches = [i for i, j in enumerate(case.relevant) if judgement_matches(j, hit)]
        if hit_matches:
            relevant_hits += 1
            first_rank = first_rank or rank
        new = [i for i in hit_matches if i not in matched]
        if new:
            matched.add(new[0])
            dcg += 1 / math.log2(rank + 1)
    n_rel = len(case.relevant)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(n_rel, k) + 1))
    return {
        "hit_rate": 1.0 if first_rank else 0.0,
        "recall": len(matched) / n_rel if n_rel else 0.0,
        "mrr": 1 / first_rank if first_rank else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
        "precision": relevant_hits / k,
        "first_relevant_rank": first_rank,
    }


def config_label(cfg: dict[str, Any]) -> str:
    return f"{cfg.get('mode', 'hybrid')}{'+rerank' if cfg.get('rerank') else ''}"


def run_evaluation(service: RetrievalService, principal: Principal, req: EvalRequest) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    details: dict[str, Any] = {}
    skipped: list[str] = []
    for cfg in req.configs:
        label = config_label(cfg)
        if cfg.get("rerank") and service.reranker is None:
            skipped.append(f"{label}: no reranker configured")
            continue
        per_case, latencies = [], []
        for idx, case in enumerate(req.cases):
            resp = service.search(
                principal,
                SearchRequest(query=case.query, top_k=req.k, mode=cfg.get("mode", "hybrid"), rerank=bool(cfg.get("rerank"))),
                log=False,
            )
            latencies.append(resp.latency_ms)
            scores = score_case(case, resp.hits, req.k)
            per_case.append({"id": case.id or str(idx), "query": case.query, **scores,
                             "top_hits": [h.citation.label for h in resp.hits[:3]]})
        summary[label] = {
            **{m: round(statistics.fmean(c[m] for c in per_case), 4) if per_case else 0.0 for m in _METRICS},
            "latency_ms_p50": round(statistics.median(latencies), 1) if latencies else None,
            "cases": len(per_case),
        }
        details[label] = per_case

    run_id = service.meta.save_eval_run(principal.tenant_id, req.dataset_name, req.k, summary, details)
    prev = service.meta.previous_eval_run(principal.tenant_id, req.dataset_name, req.k, run_id)
    comparison, regressions = {}, []
    if prev:
        for label, cur in summary.items():
            old = prev["summary"].get(label)
            if not old:
                continue
            delta = {m: round(cur[m] - old.get(m, 0.0), 4) for m in _METRICS}
            comparison[label] = delta
            regressions += [f"{label} {m} dropped by {-d:.3f}" for m, d in delta.items() if d < -REGRESSION_TOLERANCE]
    best = max(summary, key=lambda lbl: (summary[lbl]["mrr"], summary[lbl]["recall"])) if summary else None
    return {
        "run_id": run_id,
        "dataset": req.dataset_name,
        "k": req.k,
        "summary": summary,
        "best_config": best,
        "skipped": skipped,
        "previous_run_id": prev["id"] if prev else None,
        "delta_vs_previous": comparison,
        "regressions": regressions,
        "details": details,
    }
