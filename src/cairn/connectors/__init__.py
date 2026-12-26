"""Pluggable connectors for every external dependency (metadata DB, vector store, object storage, cache, queue).

Model connectors (embeddings, LLM, reranker, vision) live in :mod:`cairn.providers` and use the same registry.
"""

from cairn.connectors.cache import CACHE, Cache, build_cache
from cairn.connectors.metadata import METADATA, MetadataStore, build_metadata_store
from cairn.connectors.queue import QUEUES, JobQueue, build_queue
from cairn.connectors.registry import Registry
from cairn.connectors.storage import STORAGE, ObjectStore, build_object_store
from cairn.connectors.vector import VECTOR, VectorHit, VectorStore, build_vector_store

__all__ = [
    "CACHE", "METADATA", "QUEUES", "STORAGE", "VECTOR",
    "Cache", "JobQueue", "MetadataStore", "ObjectStore", "Registry", "VectorHit", "VectorStore",
    "build_cache", "build_metadata_store", "build_object_store", "build_queue", "build_vector_store",
]
