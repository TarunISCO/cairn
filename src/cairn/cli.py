from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cairn.config import Settings, get_settings


def _service(s: Settings):
    from cairn.service import RetrievalService

    return RetrievalService(s)


def _admin_principal(svc, tenant: str):
    from cairn.models import Principal

    t = svc.meta.get_tenant(tenant) or svc.meta.get_tenant_by_name(tenant)
    if not t:
        raise SystemExit(f"tenant '{tenant}' not found")
    return Principal(tenant_id=t["id"], user_id="cli", role="admin")


def cmd_serve(args: argparse.Namespace, s: Settings) -> None:
    import uvicorn

    from cairn.api import create_app

    uvicorn.run(create_app(settings=s), host=args.host, port=args.port, log_level="info")


def cmd_worker(args: argparse.Namespace, s: Settings) -> None:
    import signal
    import threading

    svc = _service(s)
    if not svc.queue.durable:
        raise SystemExit("`cairn worker` needs a broker queue: set CAIRN_QUEUE_PROVIDER to redis, sqs or azure-servicebus")
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        svc.run_worker(stop, args.concurrency)
    finally:
        svc.close()


def cmd_migrate(args: argparse.Namespace, s: Settings) -> None:
    from cairn.connectors import build_metadata_store

    meta = build_metadata_store(s)  # creates / upgrades the schema
    meta.close()
    print("metadata schema is up to date")


def cmd_requeue(args: argparse.Namespace, s: Settings) -> None:
    svc = _service(s)
    n = svc.recover_stale_jobs(include_pending=args.pending)
    print(f"re-queued {n} documents")
    svc.close()


def cmd_tenant_create(args: argparse.Namespace, s: Settings) -> None:
    svc = _service(s)
    if svc.meta.get_tenant_by_name(args.name):
        raise SystemExit(f"tenant '{args.name}' already exists")
    t = svc.meta.create_tenant(args.name)
    raw, _ = svc.meta.create_api_key(t["id"], "admin", [], "admin", "bootstrap admin key")
    print(json.dumps({"tenant": t, "admin_api_key": raw}, indent=2))


def cmd_key_create(args: argparse.Namespace, s: Settings) -> None:
    svc = _service(s)
    p = _admin_principal(svc, args.tenant)
    groups = [g.strip() for g in (args.groups or "").split(",") if g.strip()]
    raw, info = svc.meta.create_api_key(p.tenant_id, args.user, groups, args.role, args.name)
    print(json.dumps({"api_key": raw, **info}, indent=2))


def cmd_ingest(args: argparse.Namespace, s: Settings) -> None:
    from cairn.ingestion import SUPPORTED_EXTENSIONS

    svc = _service(s)
    p = _admin_principal(svc, args.tenant)
    acl = [a.strip() for a in (args.acl or "*").split(",")]
    options = json.loads(args.options) if args.options else None
    files: list[Path] = []
    for raw in args.paths:
        path = Path(raw)
        files += sorted(f for f in path.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS) if path.is_dir() else [path]
    for f in files:
        doc = svc.ingest(
            p, f.name, f.read_bytes(), acl=acl, external_id=f.stem if args.external_id_from_name else None, options=options
        )
        figs = f" figures={doc.figure_count}" if doc.figure_count else ""
        figs += f" brands={','.join(doc.detected_brands)}" if doc.detected_brands else ""
        print(f"{doc.status:8} {doc.id}  chunks={doc.chunk_count:<4}{figs} {f}" + (f"  ERROR: {doc.error}" if doc.error else ""))


def _print_eval(result: dict) -> None:
    rows = result["summary"]
    print(f"\nEvaluation run {result['run_id']}  dataset={result['dataset']}  k={result['k']}")
    print(f"{'config':<16}{'hit@k':>8}{'recall':>8}{'MRR':>8}{'nDCG':>8}{'p50 ms':>9}")
    for label, m in rows.items():
        print(f"{label:<16}{m['hit_rate']:>8.3f}{m['recall']:>8.3f}{m['mrr']:>8.3f}{m['ndcg']:>8.3f}{(m['latency_ms_p50'] or 0):>9.1f}")
    if result.get("skipped"):
        print("skipped:", "; ".join(result["skipped"]))
    if result.get("regressions"):
        print("REGRESSIONS:", "; ".join(result["regressions"]))
    print(f"best: {result['best_config']}")


def cmd_eval(args: argparse.Namespace, s: Settings) -> None:
    from cairn.models import EvalRequest

    svc = _service(s)
    p = _admin_principal(svc, args.tenant)
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if isinstance(data, list):
        data = {"cases": data}
    if args.k:
        data["k"] = args.k
    result = svc.evaluate(p, EvalRequest(**data))
    _print_eval(result)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.fail_on_regression and result["regressions"]:
        sys.exit(2)


def cmd_demo(args: argparse.Namespace, s: Settings) -> None:
    from cairn.demo import DEMO_USERS, generate_samples, write_eval_dataset
    from cairn.models import EvalRequest, Principal

    svc = _service(s)
    tenant = svc.meta.get_tenant_by_name(args.tenant) or svc.meta.create_tenant(args.tenant)
    admin = Principal(tenant_id=tenant["id"], user_id="admin", role="admin")
    keys: dict[str, str] = {}
    keys["admin"], _ = svc.meta.create_api_key(tenant["id"], "admin", [], "admin", "demo admin")
    for u in DEMO_USERS:
        keys[u["user_id"]], _ = svc.meta.create_api_key(tenant["id"], u["user_id"], u["groups"], u["role"], u["name"])

    sample_dir = Path(args.dir) if args.dir else s.data_dir / "samples" / "docs"
    print(f"Generating sample documents in {sample_dir} ...")
    for d in generate_samples(sample_dir):
        doc = svc.ingest(admin, d.path.name, d.path.read_bytes(), acl=d.acl, external_id=d.external_id)
        print(f"  {doc.status:8} {doc.title[:60]:<60} chunks={doc.chunk_count:<3} acl={','.join(doc.acl)}")
    dataset = write_eval_dataset(sample_dir.parent / "eval" / "medical_eval.json")
    result = svc.evaluate(admin, EvalRequest(**json.loads(dataset.read_text(encoding="utf-8"))))
    _print_eval(result)

    keys_file = s.data_dir / "demo_keys.json"
    keys_file.parent.mkdir(parents=True, exist_ok=True)
    keys_file.write_text(json.dumps({"tenant": tenant, "keys": keys}, indent=2), encoding="utf-8")
    print(f"\nTenant: {tenant['name']} ({tenant['id']})")
    print(f"API keys written to {keys_file} (keep private). Users:")
    for u in [{"user_id": "admin", "groups": [], "role": "admin"}, *DEMO_USERS]:
        print(f"  {u['user_id']:<16} role={u['role']:<8} groups={','.join(u['groups']) or '-'}")
    print("\nNext: `cairn serve` and open http://localhost:8010/ui")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="cairn", description="Cairn knowledge platform")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="run the REST API + web UI")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8010)
    sp.set_defaults(fn=cmd_serve)

    sp = sub.add_parser("worker", help="consume ingestion jobs from the queue (redis / sqs / azure-servicebus)")
    sp.add_argument("--concurrency", type=int, help="consumer threads (default CAIRN_WORKER_CONCURRENCY)")
    sp.set_defaults(fn=cmd_worker)

    sp = sub.add_parser("migrate", help="create / upgrade the metadata database schema")
    sp.set_defaults(fn=cmd_migrate)

    sp = sub.add_parser("requeue", help="re-queue documents whose ingestion job was lost")
    sp.add_argument("--pending", action="store_true", help="also re-queue every 'pending' document")
    sp.set_defaults(fn=cmd_requeue)

    sp = sub.add_parser("mcp", help="run the MCP server (uses CAIRN_API_URL / CAIRN_API_KEY)")
    sp.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.set_defaults(fn=None)

    sp = sub.add_parser("tenant-create", help="create a tenant and print its admin API key")
    sp.add_argument("name")
    sp.set_defaults(fn=cmd_tenant_create)

    sp = sub.add_parser("key-create", help="create an API key for a tenant user")
    sp.add_argument("--tenant", required=True, help="tenant id or name")
    sp.add_argument("--user", required=True)
    sp.add_argument("--groups", default="")
    sp.add_argument("--role", choices=["admin", "writer", "reader", "service"], default="reader")
    sp.add_argument("--name")
    sp.set_defaults(fn=cmd_key_create)

    sp = sub.add_parser("ingest", help="ingest files/folders directly through the configured connectors")
    sp.add_argument("--tenant", required=True)
    sp.add_argument("--acl", default="*", help="comma list, e.g. group:biomed,user:alice")
    sp.add_argument("--external-id-from-name", action="store_true", help="use file stem as external id (enables re-sync)")
    sp.add_argument("--options", help='ingestion options as JSON, e.g. \'{"images": "describe"}\'')
    sp.add_argument("paths", nargs="+")
    sp.set_defaults(fn=cmd_ingest)

    sp = sub.add_parser("eval", help="run a retrieval evaluation dataset")
    sp.add_argument("--tenant", required=True)
    sp.add_argument("dataset")
    sp.add_argument("--k", type=int)
    sp.add_argument("--output")
    sp.add_argument("--fail-on-regression", action="store_true", help="exit code 2 if metrics regress (for CI)")
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("demo", help="bootstrap a demo tenant with sample medical-equipment docs")
    sp.add_argument("--tenant", default="demo-medtech")
    sp.add_argument("--dir", help="where to write the sample files (default <data_dir>/samples/docs)")
    sp.set_defaults(fn=cmd_demo)

    args = parser.parse_args(argv)
    if args.cmd == "mcp":
        from cairn.mcp_server import main as mcp_main

        mcp_main(["--transport", args.transport, "--host", args.host, "--port", str(args.port)])
        return
    args.fn(args, get_settings())


if __name__ == "__main__":
    main()
