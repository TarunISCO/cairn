from __future__ import annotations

from pathlib import Path

import pytest

from cairn.config import Settings
from cairn.demo import generate_samples
from cairn.models import Principal
from cairn.providers.embeddings import HashEmbedder
from cairn.service import RetrievalService


def make_settings(data_dir: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=data_dir,
        qdrant_location=":memory:",
        qdrant_url=None,
        embedding_provider="hash",
        llm_provider="none",
        reranker_provider="none",
        admin_api_key="platform-secret",
    )


def make_service(data_dir: Path, **kwargs) -> RetrievalService:
    return RetrievalService(make_settings(data_dir), embedder=HashEmbedder(), build_missing_providers=False, **kwargs)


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
