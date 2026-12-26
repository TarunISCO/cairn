"""Ingestion job queue connectors.

A job is a small JSON dict (``{"type": "process_document", "tenant_id", "doc_id", ...}``). Consumers call
``handler(job, attempt, final)``; raising means "retry later" — after ``queue_max_attempts`` deliveries the job is
dead-lettered. Brokers are at-least-once, so handlers must be idempotent (document processing is).

* ``inline``           — in-process thread pool (single-node dev; jobs lost on restart, re-queued at startup)
* ``redis``            — Redis / Valkey Streams + consumer group, crash recovery via XAUTOCLAIM, dead-letter stream
* ``sqs``              — Amazon SQS (or ElasticMQ / LocalStack), receive-count based retries + DLQ
* ``azure-servicebus`` — Azure Service Bus queue, abandon / native dead-lettering
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from cairn.config import Settings
from cairn.connectors.registry import Registry

log = logging.getLogger("cairn.queue")
Job = dict[str, Any]
Handler = Callable[[Job, int, bool], None]


def _consumer_name() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}"


class JobQueue(ABC):
    provider: str = "base"
    durable: bool = True  # survives an API / worker restart

    def __init__(self, s: Settings):
        self.max_attempts = max(1, s.queue_max_attempts)

    @abstractmethod
    def enqueue(self, job: Job) -> None: ...

    @abstractmethod
    def consume(self, handler: Handler, stop: threading.Event) -> None:
        """Process jobs until ``stop`` is set. Run one call per consumer thread."""

    def attach(self, handler: Handler) -> None:
        """In-process queues execute jobs with this handler; broker queues ignore it (workers consume instead)."""

    def stats(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def ping(self) -> None: ...

    def close(self) -> None:
        return None

    def _run(self, handler: Handler, job: Job, attempt: int) -> bool:
        final = attempt >= self.max_attempts
        try:
            handler(job, attempt, final)
            return True
        except Exception as e:
            log.warning("job %s attempt %d/%d failed: %s", job.get("doc_id"), attempt, self.max_attempts, e)
            return False


QUEUES: Registry[JobQueue] = Registry("queue")


@QUEUES.register("inline", "memory")
class InlineQueue(JobQueue):
    provider = "inline"
    durable = False

    def __init__(self, s: Settings):
        super().__init__(s)
        self.pool = ThreadPoolExecutor(max_workers=max(1, s.worker_concurrency), thread_name_prefix="cairn-job")
        self.handler: Handler | None = None
        self.backoff_s = 1.0
        self._pending = 0
        self._cv = threading.Condition()
        self.dead: list[Job] = []

    def attach(self, handler: Handler) -> None:
        self.handler = handler

    def _work(self, job: Job) -> None:
        try:
            for attempt in range(1, self.max_attempts + 1):
                if self._run(self.handler, job, attempt):  # type: ignore[arg-type]
                    return
                if attempt < self.max_attempts:
                    time.sleep(self.backoff_s * attempt)
            self.dead.append(job)
        finally:
            with self._cv:
                self._pending -= 1
                self._cv.notify_all()

    def enqueue(self, job: Job) -> None:
        if self.handler is None:
            raise RuntimeError("inline queue has no handler attached")
        with self._cv:
            self._pending += 1
        self.pool.submit(self._work, job)

    def wait_idle(self, timeout: float = 60.0) -> bool:
        with self._cv:
            return self._cv.wait_for(lambda: self._pending == 0, timeout)

    def consume(self, handler: Handler, stop: threading.Event) -> None:
        self.attach(handler)
        stop.wait()

    def stats(self) -> dict[str, Any]:
        return {"pending": self._pending, "dead": len(self.dead)}

    def ping(self) -> None:
        return None

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


@QUEUES.register("redis", "valkey", "redis-streams")
class RedisStreamQueue(JobQueue):
    provider = "redis"
    GROUP = "cairn-workers"

    def __init__(self, s: Settings):
        super().__init__(s)
        import redis

        self.r = redis.Redis.from_url(s.redis_url, socket_timeout=30, socket_connect_timeout=5, health_check_interval=30)
        self.stream = f"{s.cache_prefix}queue:{s.queue_name}"
        self.dead_stream = self.stream + ":dead"
        self.visibility_ms = s.queue_visibility_timeout_s * 1000
        self.block_ms = 2000
        self._ensure_group()

    def _ensure_group(self) -> None:
        import redis

        try:
            self.r.xgroup_create(self.stream, self.GROUP, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    def enqueue(self, job: Job, attempt: int = 1) -> None:
        self.r.xadd(self.stream, {"job": json.dumps(job), "attempt": attempt, "enqueued_at": time.time()})

    def _handle(self, handler: Handler, msg_id: bytes, fields: dict[bytes, bytes], attempt: int) -> None:
        job = json.loads(fields[b"job"])
        ok = self._run(handler, job, attempt)
        pipe = self.r.pipeline()
        if not ok:
            if attempt >= self.max_attempts:
                pipe.xadd(self.dead_stream, {"job": json.dumps(job), "attempts": attempt, "failed_at": time.time()})
            else:
                pipe.xadd(self.stream, {"job": json.dumps(job), "attempt": attempt + 1, "enqueued_at": time.time()})
        pipe.xack(self.stream, self.GROUP, msg_id)
        pipe.xdel(self.stream, msg_id)
        pipe.execute()

    def _reclaim(self, handler: Handler, consumer: str) -> None:
        """Take over jobs whose consumer died (not acknowledged within the visibility timeout)."""
        res = self.r.xautoclaim(self.stream, self.GROUP, consumer, min_idle_time=self.visibility_ms, start_id="0-0", count=10)
        for msg_id, fields in res[1]:
            if fields:
                # the crashed delivery counts as an attempt
                self._handle(handler, msg_id, fields, int(fields.get(b"attempt", b"1")) + 1)

    def consume(self, handler: Handler, stop: threading.Event) -> None:
        consumer = _consumer_name()
        last_reclaim = 0.0
        while not stop.is_set():
            try:
                if time.monotonic() - last_reclaim > min(30.0, self.visibility_ms / 4000):
                    last_reclaim = time.monotonic()
                    self._reclaim(handler, consumer)
                res = self.r.xreadgroup(self.GROUP, consumer, {self.stream: ">"}, count=1, block=self.block_ms)
                for _stream, messages in res or []:
                    for msg_id, fields in messages:
                        self._handle(handler, msg_id, fields, int(fields.get(b"attempt", b"1")))
            except Exception:
                log.exception("redis queue consumer error; retrying")
                stop.wait(2)
        try:
            self.r.xgroup_delconsumer(self.stream, self.GROUP, consumer)
        except Exception:
            pass

    def stats(self) -> dict[str, Any]:
        pending = self.r.xpending(self.stream, self.GROUP)
        groups = {g["name"].decode(): g for g in self.r.xinfo_groups(self.stream)}
        g = groups.get(self.GROUP, {})
        return {"in_flight": pending.get("pending", 0), "waiting": g.get("lag") or 0, "dead": self.r.xlen(self.dead_stream)}

    def ping(self) -> None:
        self.r.ping()

    def close(self) -> None:
        self.r.close()


@QUEUES.register("sqs", "aws-sqs", "elasticmq")
class SqsQueue(JobQueue):
    provider = "sqs"

    def __init__(self, s: Settings):
        super().__init__(s)
        try:
            import boto3
        except ImportError as e:  # pragma: no cover
            raise ImportError("the sqs queue connector needs `pip install cairn[aws]`") from e
        self.client = boto3.client(
            "sqs", region_name=s.aws_region or "us-east-1", endpoint_url=s.aws_endpoint_url,
            aws_access_key_id=s.aws_access_key_id, aws_secret_access_key=s.aws_secret_access_key,
        )
        self.visibility_s = s.queue_visibility_timeout_s
        self.url = s.sqs_queue_url or self._resolve(s.queue_name)
        self.dlq_url = s.sqs_dead_letter_queue_url or (None if s.sqs_queue_url else self._resolve(s.queue_name + "-dead"))

    def _resolve(self, name: str) -> str:
        try:
            return self.client.get_queue_url(QueueName=name)["QueueUrl"]
        except self.client.exceptions.QueueDoesNotExist:
            return self.client.create_queue(QueueName=name, Attributes={"VisibilityTimeout": str(self.visibility_s)})["QueueUrl"]

    def enqueue(self, job: Job) -> None:
        self.client.send_message(QueueUrl=self.url, MessageBody=json.dumps(job))

    def consume(self, handler: Handler, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                res = self.client.receive_message(
                    QueueUrl=self.url, MaxNumberOfMessages=1, WaitTimeSeconds=5, VisibilityTimeout=self.visibility_s,
                    MessageSystemAttributeNames=["ApproximateReceiveCount"],
                )
                for m in res.get("Messages", []):
                    attempt = int(m.get("Attributes", {}).get("ApproximateReceiveCount", "1"))
                    job = json.loads(m["Body"])
                    if self._run(handler, job, attempt):
                        self.client.delete_message(QueueUrl=self.url, ReceiptHandle=m["ReceiptHandle"])
                    elif attempt >= self.max_attempts:
                        if self.dlq_url:
                            self.client.send_message(QueueUrl=self.dlq_url, MessageBody=m["Body"])
                        self.client.delete_message(QueueUrl=self.url, ReceiptHandle=m["ReceiptHandle"])
                    else:  # make it visible again after a short backoff instead of the full visibility timeout
                        self.client.change_message_visibility(
                            QueueUrl=self.url, ReceiptHandle=m["ReceiptHandle"], VisibilityTimeout=min(5 * attempt, self.visibility_s)
                        )
            except Exception:
                log.exception("sqs consumer error; retrying")
                stop.wait(2)

    def stats(self) -> dict[str, Any]:
        a = self.client.get_queue_attributes(
            QueueUrl=self.url, AttributeNames=["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"]
        )["Attributes"]
        out = {"waiting": int(a.get("ApproximateNumberOfMessages", 0)), "in_flight": int(a.get("ApproximateNumberOfMessagesNotVisible", 0))}
        if self.dlq_url:
            d = self.client.get_queue_attributes(QueueUrl=self.dlq_url, AttributeNames=["ApproximateNumberOfMessages"])["Attributes"]
            out["dead"] = int(d.get("ApproximateNumberOfMessages", 0))
        return out

    def ping(self) -> None:
        self.client.get_queue_attributes(QueueUrl=self.url, AttributeNames=["QueueArn"])

    def close(self) -> None:
        self.client.close()


@QUEUES.register("azure-servicebus", "servicebus", "azure")
class ServiceBusQueue(JobQueue):
    """Azure Service Bus. Set the queue's MaxDeliveryCount above ``queue_max_attempts`` so Cairn controls dead-lettering."""

    provider = "azure-servicebus"

    def __init__(self, s: Settings):
        super().__init__(s)
        try:
            from azure.servicebus import ServiceBusClient
        except ImportError as e:  # pragma: no cover
            raise ImportError("the azure-servicebus queue connector needs `pip install cairn[azure]`") from e
        if not s.azure_servicebus_connection_string:
            raise ValueError("CAIRN_AZURE_SERVICEBUS_CONNECTION_STRING is required for the azure-servicebus queue")
        self._conn = s.azure_servicebus_connection_string
        self.queue = s.azure_servicebus_queue or s.queue_name
        self._client_cls = ServiceBusClient
        self._send_client = ServiceBusClient.from_connection_string(self._conn)
        self._sender = self._send_client.get_queue_sender(self.queue)
        self._send_lock = threading.Lock()
        self.lock_renew_s = s.queue_visibility_timeout_s

    def enqueue(self, job: Job) -> None:
        from azure.servicebus import ServiceBusMessage

        msg = ServiceBusMessage(json.dumps(job), content_type="application/json", message_id=str(uuid.uuid4()))
        with self._send_lock:
            self._sender.send_messages(msg)

    def consume(self, handler: Handler, stop: threading.Event) -> None:
        from azure.servicebus import AutoLockRenewer

        renewer = AutoLockRenewer(max_lock_renewal_duration=self.lock_renew_s)
        client = self._client_cls.from_connection_string(self._conn)  # SDK clients are not thread-safe: one per consumer
        try:
            with client, client.get_queue_receiver(self.queue, max_wait_time=5) as receiver:
                while not stop.is_set():
                    try:
                        for m in receiver.receive_messages(max_message_count=1, max_wait_time=5):
                            renewer.register(receiver, m)
                            # delivery_count is 0 on the first delivery in the AMQP header used by the Python SDK
                            attempt = int(m.delivery_count or 0) + 1
                            job = json.loads(str(m))
                            if self._run(handler, job, attempt):
                                receiver.complete_message(m)
                            elif attempt >= self.max_attempts:
                                receiver.dead_letter_message(m, reason="max-attempts", error_description=f"failed {attempt} times")
                            else:
                                receiver.abandon_message(m)
                    except Exception:
                        log.exception("service bus consumer error; retrying")
                        stop.wait(2)
        finally:
            renewer.close()

    def ping(self) -> None:
        with self._send_lock:
            self._sender.create_message_batch()

    def close(self) -> None:
        try:
            self._sender.close()
            self._send_client.close()
        except Exception:
            pass


def build_queue(s: Settings) -> JobQueue:
    return QUEUES.create(s.queue_provider, s)
