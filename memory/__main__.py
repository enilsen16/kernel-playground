import argparse
import json
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description="Fast weight memory on MLX")
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write")
    write.add_argument("document", type=Path)
    write.add_argument("output", type=Path)
    write.add_argument("--append-from", type=Path)
    ask = commands.add_parser("ask")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--store", type=Path)
    ask.add_argument("--reader", type=Path)
    ask.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.command == "ask" and args.compare and not args.store:
        parser.error("--compare requires --store")
    if args.command == "ask" and args.reader and not args.store:
        parser.error("--reader requires --store")
    if args.command == "write" and args.output.exists():
        parser.error("Choose a new output path")
    from .runtime import Memory, mx
    model = Memory()
    if args.command == "write":
        ids = model.encode(args.document.read_text())
        old = model.restore(args.append_from) if args.append_from else None
        start = perf_counter()
        store = model.write(ids, old)
        elapsed = perf_counter() - start
        model.save(args.output, store)
        print(json.dumps(dict(tokens=len(ids), write_seconds=elapsed,
                              peak_bytes=mx.get_peak_memory(), bytes=args.output.stat().st_size)))
    else:
        if args.reader:
            model.load_reader(args.reader)
        store = model.restore(args.store) if args.store else None
        for question in args.question:
            for state in ([None, store] if args.compare else [store]):
                start = perf_counter()
                result = model.ask(question, state)
                print(json.dumps(dict(question=question, memory=state is not None,
                                      seconds=perf_counter() - start, **result)), flush=True)


if __name__ == "__main__":
    main()
