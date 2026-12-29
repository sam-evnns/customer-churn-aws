import boto3
import json
import os

AWS_REGION = os.getenv("AWS_REGION", "us-east-2")

BUCKET_NAME = os.getenv(
    "S3_BUCKET",
    "sam-evnns-churn-data"
)


def upload_json(data, key):

    s3 = boto3.client("s3", region_name=AWS_REGION)

    s3.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=json.dumps(data, indent=2).encode("utf-8"),
        ContentType="application/json"
    )

    return f"s3://{BUCKET_NAME}/{key}"


def download_json(key):

    s3 = boto3.client("s3", region_name=AWS_REGION)

    response = s3.get_object(
        Bucket=BUCKET_NAME,
        Key=key
    )

    return json.loads(response["Body"].read())


def list_files(prefix=""):

    s3 = boto3.client("s3", region_name=AWS_REGION)

    paginator = s3.get_paginator("list_objects_v2")

    files = []

    for page in paginator.paginate(
        Bucket=BUCKET_NAME,
        Prefix=prefix
    ):
        for obj in page.get("Contents", []):
            files.append(obj["Key"])

    return files