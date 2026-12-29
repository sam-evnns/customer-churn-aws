import boto3
import os
from decimal import Decimal

AWS_REGION = os.getenv("AWS_REGION", "us-east-2")

TABLE_NAME = os.getenv(
    "DYNAMODB_TABLE",
    "churn-predictions"
)


def convert_decimals(value):
    if isinstance(value, float):
        return Decimal(str(value))

    if isinstance(value, dict):
        return {
            k: convert_decimals(v)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [convert_decimals(v) for v in value]

    return value


def get_table():
    dynamodb = boto3.resource(
        "dynamodb",
        region_name=AWS_REGION
    )

    return dynamodb.Table(TABLE_NAME)


def save_prediction(record):
    table = get_table()

    table.put_item(
        Item=convert_decimals(record)
    )


def get_prediction(prediction_id):
    table = get_table()

    response = table.get_item(
        Key={"prediction_id": prediction_id},
        ConsistentRead=True
    )

    return response.get("Item")


def get_all_predictions():
    table = get_table()

    records = []
    response = table.scan()

    records.extend(response.get("Items", []))

    while "LastEvaluatedKey" in response:
        response = table.scan(
            ExclusiveStartKey=response["LastEvaluatedKey"]
        )

        records.extend(response.get("Items", []))

    return records


def save_batch_predictions(records):
    table = get_table()

    with table.batch_writer(
        overwrite_by_pkeys=["prediction_id"]
    ) as batch:

        for record in records:
            batch.put_item(
                Item=convert_decimals(record)
            )

    return len(records)