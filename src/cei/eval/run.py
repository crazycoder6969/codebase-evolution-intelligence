"""cei-eval: measure how well retrieval finds the right files for a set of questions.

No LLM is involved: this checks the step that decides what the model gets to
read. If the right file is not retrieved, no model can answer well.

Question file (JSONL), one question per line:
  {"repo": "pallets/itsdangerous", "question": "How do I make a token expire?",
   "expect": ["src/itsdangerous/timed.py"], "type": "specific"}

`expect` lists paths that would answer it; any one of them counts. Special
paths: "__repo__" (the repository summary) and "__overview__" (the file tree
+ README chunk). `type` ("broad", "specific", "flow") is only used to group
the results; the router decides the route itself.

Questions about how parts connect need several pieces, not one. `need`
lists them; each must be in the code the model reads:
  "src/orchestrator.py"                              any chunk of the file
  "src/orchestrator.py::Orchestrator._attack_cycle"  a chunk overlapping that function
  "src/orchestrator.py#L688-712"                     a chunk overlapping those lines
  ["a.py::f", "copy/a.py::f"]                        any one of these

Modes compared:
  code     plain top-k over code/doc chunks only (how CEI worked before summaries)
  plain    plain top-k over everything, summaries included
  noflow   the router without the flow route (flow questions go the specific way)
  routed   the router (cei.retrieve.routed), as used by cei-ask and the chat

Metrics:
  hit@k    share of questions where an expected path is in the first k results
  MRR      mean of 1/rank of the first expected path (0 when not found)
  seen     share where an expected path is anywhere in what the LLM would get
           (the router adds graph neighbours and summaries after the top k)
  cover    for questions with `need`: share of the needed pieces whose code is
           in what fits in the model's context (num_ctx 8192), averaged
  full     share of those questions where every needed piece is there
  chars    average characters of sources that fit, so a mode cannot win by
           sending more

Usage:
  cei-eval eval/itsdangerous.jsonl
  cei-eval eval/itsdangerous.jsonl -d rag_data -m gte-modernbert -k 6 --details
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from cei.embed.base import Embedder
from cei.generate.prompt import build_context, context_budget
from cei.graph.build import CodeGraph
from cei.retrieve.routed import Router, classify, is_summary
from cei.retrieve.simple import Hit, SimpleIndex

MODES = ("code", "plain", "noflow", "routed")
NUM_CTX = 8192


def load_questions(path: Path) -> list[dict]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        q = json.loads(line)
        if not q.get("question") or not q.get("expect"):
            raise ValueError(f"{path}:{n}: needs 'question' and 'expect'")
        out.append(q)
    return out


def hit_path(hit: Hit) -> str:
    return hit.chunk["metadata"]["path"]


def matches(path: str, expected: list[str]) -> bool:
    """A file path matches itself; a folder in `expect` (ending in /) matches
    anything inside it and the folder's own summary."""
    return any(path == e or (e.endswith("/") and (path.startswith(e) or path == e[:-1])) for e in expected)


def run_mode(mode: str, question: str, embedder: Embedder, index: SimpleIndex,
             router: Router, k: int) -> list[Hit]:
    if mode == "routed":
        return router.retrieve(question, k)
    if mode == "noflow":
        route = classify(question)
        return router.retrieve(question, k, route="specific" if route == "flow" else route)
    qv = embedder.embed_query(question)
    if mode == "code":
        return index.search(qv, k, only=index.mask("code", lambda c: not is_summary(c)))
    return index.search(qv, k)


def need_span(item: str, graph: CodeGraph | None) -> tuple[str, int, int] | None:
    """(path, first line, last line) for one `need` entry; whole file: (path, 0, 10**9)."""
    if "#L" in item:
        path, lines = item.split("#L", 1)
        a, _, b = lines.partition("-")
        return path, int(a), int(b.lstrip("L") or a)
    if "::" in item:
        node = graph.nodes.get(item) if graph else None
        if node is None:
            raise ValueError(f"need {item!r}: no such function or class in the code graph")
        return node["path"], node["start_line"], node["end_line"]
    return item, 0, 10 ** 9


def covered(spans: list[tuple[str, int, int]], hits: list[Hit]) -> bool:
    """Is any of `spans` overlapped by the code of one of the hits? Outlines
    and summaries do not count: the code itself must be there."""
    for h in hits:
        m = h.chunk["metadata"]
        if m.get("kind") in ("summary", "flow"):
            continue
        for path, a, b in spans:
            if m.get("path") == path and (m.get("start_line") or 0) <= b and (m.get("end_line") or 10 ** 9) >= a:
                return True
    return False


def evaluate(questions: list[dict], embedder: Embedder, index: SimpleIndex, k: int = 6,
             modes: tuple[str, ...] = MODES, num_ctx: int = NUM_CTX) -> dict:
    router = Router(index, embedder)
    budget = context_budget(num_ctx)
    rows = []
    for q in questions:
        graph = router.graphs.get(q.get("repo"))
        needs = [[need_span(alt, graph) for alt in (item if isinstance(item, list) else [item])]
                 for item in q.get("need", [])]
        row = {"question": q["question"], "type": q.get("type") or classify(q["question"]),
               "route": classify(q["question"]), "expect": q["expect"], "modes": {}}
        for mode in modes:
            hits = run_mode(mode, q["question"], embedder, index, router, k)
            paths = [hit_path(h) for h in hits]
            rank = next((i for i, p in enumerate(paths, 1) if matches(p, q["expect"])), None)
            text, used = build_context(hits, budget)
            result = {"rank": rank, "paths": paths, "hit": rank is not None and rank <= k,
                      "seen": rank is not None, "chars": len(text)}
            if needs:
                got = [covered(spans, used) for spans in needs]
                result["cover"] = sum(got) / len(got)
                result["missing"] = [q["need"][i] for i, ok in enumerate(got) if not ok]
            row["modes"][mode] = result
        rows.append(row)
    return {"k": k, "rows": rows, "summary": summarize(rows, modes)}


def summarize(rows: list[dict], modes) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[r["type"]].append(r)
    out = {}
    for name, rs in groups.items():
        out[name] = {"n": len(rs)}
        for mode in modes:
            ms = [r["modes"][mode] for r in rs]
            out[name][mode] = {
                "hit": sum(m["hit"] for m in ms) / len(ms),
                "mrr": sum(1 / m["rank"] for m in ms if m["rank"]) / len(ms),
                "seen": sum(m["seen"] for m in ms) / len(ms),
                "chars": sum(m["chars"] for m in ms) / len(ms),
            }
            with_need = [m for m in ms if "cover" in m]
            if with_need:
                out[name][mode]["cover"] = sum(m["cover"] for m in with_need) / len(with_need)
                out[name][mode]["full"] = sum(m["cover"] == 1 for m in with_need) / len(with_need)
                out[name]["n_need"] = len(with_need)
    return out


def format_report(result: dict, modes=MODES, details: bool = False) -> str:
    k = result["k"]
    lines = []
    if details:
        for r in result["rows"]:
            lines.append(f"[{r['type']}, routed as {r['route']}] {r['question']}")
            lines.append(f"    expect: {', '.join(r['expect'])}")
            for mode in modes:
                m = r["modes"][mode]
                mark = f"rank {m['rank']}" if m["rank"] else "MISS"
                cover = f" cover {m['cover']:.0%}" if "cover" in m else ""
                lines.append(f"    {mode:<7} {mark:<8}{cover} {', '.join(m['paths'][:k])}")
                if m.get("missing"):
                    lines.append(f"            missing: {', '.join(map(str, m['missing']))}")
            lines.append("")
    header = f"{'group':<10}{'n':>4}  " + "  ".join(f"{m + ' hit@' + str(k):>14}{'MRR':>6}{'seen':>6}"
                                                   for m in modes)
    lines.append(header)
    lines.append("-" * len(header))
    for name in ["all"] + sorted(g for g in result["summary"] if g != "all"):
        s = result["summary"][name]
        cells = "  ".join(f"{s[m]['hit']:>14.0%}{s[m]['mrr']:>6.2f}{s[m]['seen']:>6.0%}" for m in modes)
        lines.append(f"{name:<10}{s['n']:>4}  {cells}")
    groups = [g for g in ["all"] + sorted(g for g in result["summary"] if g != "all")
              if "n_need" in result["summary"][g]]
    if groups:
        lines += ["", "Questions that need several pieces (cover: share of the needed code the model reads):"]
        header = f"{'group':<10}{'n':>4}  " + "  ".join(f"{m + ' cover':>14}{'full':>6}{'chars':>7}" for m in modes)
        lines += [header, "-" * len(header)]
        for name in groups:
            s = result["summary"][name]
            cells = "  ".join(f"{s[m]['cover']:>14.0%}{s[m]['full']:>6.0%}{s[m]['chars']:>7.0f}" for m in modes)
            lines.append(f"{name:<10}{s['n_need']:>4}  {cells}")
    return "\n".join(lines)


def main() -> None:
    from cei.embed.models import DEFAULT_MODEL, MODELS, get_embedder

    ap = argparse.ArgumentParser(description="Measure retrieval quality on a set of questions (no LLM).")
    ap.add_argument("questions", nargs="+", help="JSONL question file(s)")
    ap.add_argument("-d", "--data", default="rag_data", help="cei-ingest output folder (default: rag_data)")
    ap.add_argument("-m", "--model", default=DEFAULT_MODEL, choices=list(MODELS), help="Embedding model")
    ap.add_argument("-k", "--top-k", type=int, default=6, help="Results per question (default: 6)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--details", action="store_true", help="Show the files found for every question")
    ap.add_argument("--json", metavar="FILE", help="Also write the full results as JSON")
    args = ap.parse_args()

    embedder = get_embedder(args.model, device=args.device)
    all_results = {}
    for qfile in args.questions:
        questions = load_questions(Path(qfile))
        by_repo: dict[str, list[dict]] = defaultdict(list)
        for q in questions:
            by_repo[q["repo"]].append(q)
        for repo, qs in by_repo.items():
            index = SimpleIndex.load(Path(args.data), embedder.key, repo)
            if not index.chunks:
                print(f"{repo}: no embeddings for {args.model} in {args.data}; run cei-ingest and cei-embed",
                      file=sys.stderr)
                continue
            if not any(is_summary(c) for c in index.chunks):
                print(f"{repo}: no summaries embedded; run cei-analyze then cei-embed for the full comparison",
                      file=sys.stderr)
            result = evaluate(qs, embedder, index, args.top_k)
            all_results[f"{qfile}:{repo}"] = result
            print(f"\n== {repo} ({qfile}, model {args.model}, k={args.top_k})\n")
            print(format_report(result, details=args.details))
    if args.json:
        Path(args.json).write_text(json.dumps(all_results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
