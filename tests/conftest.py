"""Test fixtures. Every stateful dependency is an external container (see docker-compose.test.yml) reached through the
same connectors production uses; each service instance gets its own database, collection prefix, object-key prefix
and cache namespace so tests never share state."""

from __future__ import annotations

import os
import socket
import uuid
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest
from sqlalchemy import create_engine, text

from cairn.config import Settings
from cairn.demo import generate_samples
from cairn.models import Principal
from cairn.providers.embeddings import HashEmbedder
from cairn.service import RetrievalService

INFRA = {
    "postgres": os.environ.get("CAIRN_TEST_POSTGRES_URL", "postgresql+psycopg://cairn:cairn@127.0.0.1:55432/cairn"),
    "mysql": os.environ.get("CAIRN_TEST_MYSQL_URL", "mysql+pymysql://root:cairn@127.0.0.1:53306/cairn"),
    "qdrant": os.environ.get("CAIRN_TEST_QDRANT_URL", "http://127.0.0.1:56333"),
    "qdrant_key": os.environ.get("CAIRN_TEST_QDRANT_API_KEY", "qdrant-test-key"),
    "opensearch": os.environ.get("CAIRN_TEST_OPENSEARCH_URL", "http://127.0.0.1:59200"),
    "minio": os.environ.get("CAIRN_TEST_S3_ENDPOINT", "http://127.0.0.1:59000"),
    "azurite": os.environ.get(
        "CAIRN_TEST_AZURE_STORAGE",
        "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
        "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
        "BlobEndpoint=http://127.0.0.1:50000/devstoreaccount1;",
    ),
    "redis": os.environ.get("CAIRN_TEST_REDIS_URL", "redis://127.0.0.1:56379/0"),
    "elasticmq": os.environ.get("CAIRN_TEST_SQS_ENDPOINT", "http://127.0.0.1:59324"),
    "servicebus": os.environ.get(
        "CAIRN_TEST_SERVICEBUS",
        "Endpoint=sb://127.0.0.1:55672;SharedAccessKeyName=RootManageSharedAccessKey;"
        "SharedAccessKey=SAS_KEY_VALUE;UseDevelopmentEmulator=true;",
    ),
    "tei_embed": os.environ.get("CAIRN_TEST_TEI_EMBED_URL", "http://127.0.0.1:58080"),
    "tei_rerank": os.environ.get("CAIRN_TEST_TEI_RERANK_URL", "http://127.0.0.1:58081"),
    "mock_openai": os.environ.get("CAIRN_TEST_MOCK_OPENAI_URL", "http://127.0.0.1:58090/v1"),
    "litellm": os.environ.get("CAIRN_TEST_LITELLM_URL", "http://127.0.0.1:54000"),
}
CORE = ("postgres", "qdrant", "minio", "redis", "mock_openai")


def _host_port(name: str) -> tuple[str, int]:
    raw = INFRA[name]
    if raw.startswith("DefaultEndpoints"):
        raw = next(p.split("=", 1)[1] for p in raw.split(";") if p.startswith("BlobEndpoint"))
    if raw.startswith("Endpoint=sb://"):
        raw = raw.split(";")[0].replace("Endpoint=sb://", "amqp://")
    u = urlparse(raw)
    return u.hostname or "127.0.0.1", u.port or 80


def reachable(name: str) -> bool:
    try:
        with socket.create_connection(_host_port(name), timeout=1.5):
            return True
    except OSError:
        return False


def require(*names: str) -> None:
    """Skip the calling test when an extended-profile container is not running."""
    missing = [n for n in names if not reachable(n)]
    if missing:
        pytest.skip(f"needs {', '.join(missing)} (docker compose -f docker-compose.test.yml --profile full up -d)")


def pytest_sessionstart(session):
    missing = [n for n in CORE if not reachable(n)]
    if missing:
        pytest.exit(
            f"test infrastructure is not running ({', '.join(missing)} unreachable). Start it with:\n"
            "    docker compose -f docker-compose.test.yml up -d --wait",
            returncode=4,
        )


# ---------------------------------------------------------------- per-test isolated resources
_CREATED_DBS: list[tuple[str, str]] = []


def fresh_database(kind: str = "postgres") -> str:
    """Create an empty database on the shared server and return its URL (dropped at session end)."""
    base = INFRA[kind]
    name = f"t_{uuid.uuid4().hex[:12]}"
    engine = create_engine(base, isolation_level="AUTOCOMMIT")
    with engine.connect() as conn:
        conn.execute(text(f"CREATE DATABASE {name}"))
    engine.dispose()
    _CREATED_DBS.append((kind, name))
    return base.rsplit("/", 1)[0] + f"/{name}"


def unique_suffix() -> str:
    return uuid.uuid4().hex[:10]


def make_settings(data_dir: Path, **overrides) -> Settings:
    uid = unique_suffix()
    values = dict(
        _env_file=None,
        data_dir=data_dir,
        metadata_provider="sql",
        database_url=fresh_database("postgres"),
        vector_provider="qdrant",
        qdrant_url=INFRA["qdrant"],
        qdrant_api_key=INFRA["qdrant_key"],
        collection_prefix=f"ct{uid}",
        storage_provider="s3",
        s3_endpoint_url=INFRA["minio"],
        s3_bucket="cairn-test",
        s3_region="us-east-1",
        s3_access_key_id="cairn",
        s3_secret_access_key="cairn-minio-secret",
        s3_create_bucket=True,
        storage_prefix=f"{uid}/",
        cache_provider="redis",
        redis_url=INFRA["redis"],
        cache_prefix=f"cairn-test:{uid}:",
        queue_provider="inline",
        embedding_provider="hash",
        llm_provider="none",
        reranker_provider="none",
        vision_provider="none",
        admin_api_key="platform-secret",
    )
    values.update(overrides)
    return Settings(**values)


def make_service(data_dir: Path, settings: Settings | None = None, **kwargs) -> RetrievalService:
    return RetrievalService(
        settings or make_settings(data_dir), embedder=kwargs.pop("embedder", HashEmbedder()), build_missing_providers=False, **kwargs
    )


@pytest.fixture(scope="session", autouse=True)
def _cleanup_infra():
    yield
    for kind, name in _CREATED_DBS:
        try:
            engine = create_engine(INFRA[kind], isolation_level="AUTOCOMMIT")
            with engine.connect() as conn:
                force = " WITH (FORCE)" if kind == "postgres" else ""
                conn.execute(text(f"DROP DATABASE IF EXISTS {name}{force}"))
            engine.dispose()
        except Exception:
            pass
    try:
        headers = {"api-key": INFRA["qdrant_key"]}
        cols = httpx.get(f"{INFRA['qdrant']}/collections", headers=headers, timeout=5).json()["result"]["collections"]
        for c in cols:
            if c["name"].startswith("ct"):
                httpx.delete(f"{INFRA['qdrant']}/collections/{c['name']}", headers=headers, timeout=10)
    except Exception:
        pass


# ---------------------------------------------------------------- corpus fixtures
@pytest.fixture(scope="session")
def samples(tmp_path_factory) -> dict:
    docs = generate_samples(tmp_path_factory.mktemp("samples"))
    return {d.external_id: d for d in docs}


class Corpus:
    def __init__(self, service: RetrievalService, tenant_id: str, docs: dict[str, str]):
        self.service = service
        self.tenant_id = tenant_id
        self.docs = docs  # external_id -> doc_id

    def user(self, user_id: str, *groups: str, role: str = "reader") -> Principal:
        return Principal(tenant_id=self.tenant_id, user_id=user_id, groups=list(groups), role=role)

    @property
    def admin(self) -> Principal:
        return self.user("admin", role="admin")


def build_corpus(service: RetrievalService, samples: dict, tenant_name: str = "acme-med") -> Corpus:
    tenant = service.meta.create_tenant(tenant_name)
    corpus = Corpus(service, tenant["id"], {})
    for ext_id, sample in samples.items():
        doc = service.ingest(corpus.admin, sample.path.name, sample.path.read_bytes(), acl=sample.acl, external_id=ext_id)
        assert doc.status == "ready", doc.error
        corpus.docs[ext_id] = doc.id
    return corpus


@pytest.fixture(scope="module")
def corpus(tmp_path_factory, samples) -> Corpus:
    service = make_service(tmp_path_factory.mktemp("data"))
    yield build_corpus(service, samples)
    service.close()


@pytest.fixture()
def fresh_service(tmp_path):
    service = make_service(tmp_path)
    yield service
    service.close()
