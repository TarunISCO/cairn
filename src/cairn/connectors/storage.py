"""Object storage connectors for original files and extracted images.

Keys are ``{tenant}/{doc}/source{ext}`` and ``{tenant}/{doc}/images/{ref}``; ``storage_prefix`` is prepended so several
deployments can share a bucket.
"""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path

from cairn.config import Settings
from cairn.connectors.registry import Registry


class ObjectStore(ABC):
    provider: str = "base"

    def __init__(self, s: Settings):
        p = s.storage_prefix.strip("/")
        self.prefix = f"{p}/" if p else ""

    def _k(self, key: str) -> str:
        if ".." in key.split("/") or key.startswith("/"):
            raise ValueError("invalid object key")
        return self.prefix + key

    @abstractmethod
    def put(self, key: str, data: bytes, content_type: str | None = None) -> None: ...

    @abstractmethod
    def get(self, key: str) -> bytes | None:
        """Object bytes, or ``None`` when it does not exist."""

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete_prefix(self, prefix: str) -> None: ...

    @abstractmethod
    def list(self, prefix: str) -> list[str]:
        """Keys (without the deployment prefix) under ``prefix``."""

    @abstractmethod
    def ping(self) -> None: ...

    def close(self) -> None:
        return None


STORAGE: Registry[ObjectStore] = Registry("storage")


@STORAGE.register("local", "filesystem", "nfs")
class LocalObjectStore(ObjectStore):
    """A directory — a mounted volume, NFS / SMB / EFS / Azure Files share. Not for multi-node without a shared mount."""

    provider = "local"

    def __init__(self, s: Settings):
        super().__init__(s)
        self.root = s.local_storage_root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        p = (self.root / self._k(key)).resolve()
        if self.root not in p.parents and p != self.root:
            raise ValueError("invalid object key")
        return p

    def put(self, key: str, data: bytes, content_type: str | None = None) -> None:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)

    def get(self, key: str) -> bytes | None:
        p = self._p(key)
        return p.read_bytes() if p.is_file() else None

    def exists(self, key: str) -> bool:
        return self._p(key).is_file()

    def delete_prefix(self, prefix: str) -> None:
        p = self._p(prefix.rstrip("/"))
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file():
            p.unlink(missing_ok=True)

    def list(self, prefix: str) -> list[str]:
        base = self.root / self.prefix if self.prefix else self.root
        p = self._p(prefix.rstrip("/"))
        if not p.is_dir():
            return []
        return sorted(f.relative_to(base).as_posix() for f in p.rglob("*") if f.is_file())

    def ping(self) -> None:
        if not self.root.is_dir():
            raise RuntimeError(f"storage root {self.root} is not available")


@STORAGE.register("s3", "minio", "r2", "gcs")
class S3ObjectStore(ObjectStore):
    """Amazon S3 and S3-compatible stores (MinIO, Cloudflare R2, Ceph, GCS interoperability, Wasabi...)."""

    provider = "s3"

    def __init__(self, s: Settings):
        super().__init__(s)
        try:
            import boto3
            from botocore.config import Config
        except ImportError as e:  # pragma: no cover
            raise ImportError("the s3 storage connector needs `pip install cairn[aws]`") from e
        self.bucket = s.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=s.s3_endpoint_url,
            region_name=s.s3_region or s.aws_region,
            aws_access_key_id=s.s3_access_key_id or s.aws_access_key_id,
            aws_secret_access_key=s.s3_secret_access_key or s.aws_secret_access_key,
            config=Config(retries={"max_attempts": 5, "mode": "standard"}, signature_version="s3v4",
                          s3={"addressing_style": "path"} if s.s3_endpoint_url else None),
        )
        if s.s3_create_bucket:
            self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError

        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            try:
                self.client.create_bucket(Bucket=self.bucket)
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                    raise

    def put(self, key: str, data: bytes, content_type: str | None = None) -> None:
        extra = {"ContentType": content_type} if content_type else {}
        self.client.put_object(Bucket=self.bucket, Key=self._k(key), Body=data, **extra)

    def get(self, key: str) -> bytes | None:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read()
        except self.client.exceptions.NoSuchKey:
            return None

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def _iter(self, prefix: str):
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self._k(prefix)):
            yield from (o["Key"] for o in page.get("Contents", []))

    def delete_prefix(self, prefix: str) -> None:
        keys = list(self._iter(prefix.rstrip("/") + "/")) + ([self._k(prefix)] if self.exists(prefix) else [])
        for i in range(0, len(keys), 1000):
            self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in keys[i : i + 1000]], "Quiet": True})

    def list(self, prefix: str) -> list[str]:
        return sorted(k[len(self.prefix):] for k in self._iter(prefix))

    def ping(self) -> None:
        self.client.head_bucket(Bucket=self.bucket)

    def close(self) -> None:
        self.client.close()


@STORAGE.register("azure", "azure-blob")
class AzureBlobObjectStore(ObjectStore):
    """Azure Blob Storage / ADLS Gen2 — connection string, or account URL + DefaultAzureCredential (managed identity)."""

    provider = "azure"

    def __init__(self, s: Settings):
        super().__init__(s)
        try:
            from azure.storage.blob import BlobServiceClient
        except ImportError as e:  # pragma: no cover
            raise ImportError("the azure storage connector needs `pip install cairn[azure]`") from e
        if s.azure_storage_connection_string:
            svc = BlobServiceClient.from_connection_string(s.azure_storage_connection_string)
        elif s.azure_storage_account_url:
            from azure.identity import DefaultAzureCredential  # type: ignore[import-not-found]

            svc = BlobServiceClient(s.azure_storage_account_url, credential=DefaultAzureCredential())
        else:
            raise ValueError("set CAIRN_AZURE_STORAGE_CONNECTION_STRING or CAIRN_AZURE_STORAGE_ACCOUNT_URL")
        self.svc = svc
        self.container = svc.get_container_client(s.azure_storage_container)
        if s.azure_storage_create_container and not self.container.exists():
            from azure.core.exceptions import ResourceExistsError

            try:
                self.container.create_container()
            except ResourceExistsError:
                pass

    def put(self, key: str, data: bytes, content_type: str | None = None) -> None:
        from azure.storage.blob import ContentSettings

        self.container.upload_blob(self._k(key), data, overwrite=True,
                                   content_settings=ContentSettings(content_type=content_type) if content_type else None)

    def get(self, key: str) -> bytes | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return self.container.download_blob(self._k(key)).readall()
        except ResourceNotFoundError:
            return None

    def exists(self, key: str) -> bool:
        return self.container.get_blob_client(self._k(key)).exists()

    def delete_prefix(self, prefix: str) -> None:
        names = [b.name for b in self.container.list_blobs(name_starts_with=self._k(prefix.rstrip("/") + "/"))]
        if self.exists(prefix):
            names.append(self._k(prefix))
        for i in range(0, len(names), 256):
            self.container.delete_blobs(*names[i : i + 256])

    def list(self, prefix: str) -> list[str]:
        return sorted(b.name[len(self.prefix):] for b in self.container.list_blobs(name_starts_with=self._k(prefix)))

    def ping(self) -> None:
        self.container.get_container_properties()

    def close(self) -> None:
        self.svc.close()


def build_object_store(s: Settings) -> ObjectStore:
    return STORAGE.create(s.storage_provider, s)
