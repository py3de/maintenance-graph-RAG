"""Command-line interface.

  python ask.py "leak test failing after welding"
  python ask.py --method bm25 "E2103"
  python ask.py            (interactive)
"""
import argparse

from src.pipeline import MaintenanceRAG


def show(rag: MaintenanceRAG, q: str, method: str, k: int) -> None:
    res = rag.ask(q, k=k, method=method)
    print(f"\nEntities found: {', '.join(res['entities']) or 'none'}")
    print(f"Answer ({res['provider']}):\n{res['answer']}\n")
    print("Sources:")
    for d in res["sources"]:
        mark = "*" if d["id"] in res["cited"] else " "
        print(f" {mark} {d['id']:<12} {d['score']:.3f}  {d['title'][:70]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--method", default="hybrid", choices=["bm25", "dense", "graph", "hybrid"])
    ap.add_argument("-k", type=int, default=6)
    a = ap.parse_args()
    rag = MaintenanceRAG()
    if a.question:
        show(rag, " ".join(a.question), a.method, a.k)
        return
    print("Maintenance assistant - type a question, empty line to quit.")
    while (q := input("\n> ").strip()):
        show(rag, q, a.method, a.k)


if __name__ == "__main__":
    main()
