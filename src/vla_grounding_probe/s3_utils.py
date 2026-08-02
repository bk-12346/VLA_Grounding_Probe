import json
import io
from pathlib import Path

import boto3

from .config import S3_BUCKET_NAME, AWS_DEFAULT_REGION

_s3_client = None


def get_s3_client():
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3", region_name=AWS_DEFAULT_REGION)
    return _s3_client


def upload_json(data: dict, key: str) -> None:
    """Upload a dict as JSON to S3 at the given key (e.g. 'raw-episodes/baseline/task0_ep0.json')."""
    client = get_s3_client()
    body = json.dumps(data).encode("utf-8")
    client.put_object(Bucket=S3_BUCKET_NAME, Key=key, Body=body, ContentType="application/json")


def download_json(key: str) -> dict:
    client = get_s3_client()
    obj = client.get_object(Bucket=S3_BUCKET_NAME, Key=key)
    return json.loads(obj["Body"].read().decode("utf-8"))


def upload_bytes(data: bytes, key: str, content_type: str = "application/octet-stream") -> None:
    """For binary payloads like numpy activation arrays or video files."""
    client = get_s3_client()
    client.put_object(Bucket=S3_BUCKET_NAME, Key=key, Body=data, ContentType=content_type)


def download_bytes(key: str) -> bytes:
    client = get_s3_client()
    obj = client.get_object(Bucket=S3_BUCKET_NAME, Key=key)
    return obj["Body"].read()


def upload_file(local_path: str | Path, key: str) -> None:
    client = get_s3_client()
    client.upload_file(str(local_path), S3_BUCKET_NAME, key)


def download_file(key: str, local_path: str | Path) -> None:
    client = get_s3_client()
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    client.download_file(S3_BUCKET_NAME, key, str(local_path))


def list_keys(prefix: str) -> list[str]:
    client = get_s3_client()
    paginator = client.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=S3_BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def key_exists(key: str) -> bool:
    client = get_s3_client()
    try:
        client.head_object(Bucket=S3_BUCKET_NAME, Key=key)
        return True
    except client.exceptions.ClientError:
        return False