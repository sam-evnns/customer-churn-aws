import boto3
import json
import re
import os

ssm = boto3.client(
    "ssm",
    region_name="us-east-2"
)

INSTANCE_ID = os.environ["INSTANCE_ID"]

DOCUMENT_NAME = "ChurnRunExperiment"


def lambda_handler(event, context):

    day = event.get("day")
    experiment_id = event.get("experiment_id")

    if type(day) is not int or not 1 <= day <= 7:
        raise ValueError(
            "Experiment day must be an integer from 1 to 7"
        )

    if not isinstance(experiment_id, str):
        raise ValueError("Experiment ID is required")

    if not re.fullmatch(
        r"[a-zA-Z0-9-]{1,40}",
        experiment_id
    ):
        raise ValueError("Invalid experiment ID")

    response = ssm.send_command(
        InstanceIds=[INSTANCE_ID],
        DocumentName=DOCUMENT_NAME,
        DocumentVersion="$DEFAULT",
        Parameters={
            "ExperimentDay": [str(day)],
            "ExperimentId": [experiment_id]
        },
        TimeoutSeconds=600,
        CloudWatchOutputConfig={
            "CloudWatchLogGroupName": "/churn/experiment-pipeline",
            "CloudWatchOutputEnabled": True
        },
        Comment=f"Churn experiment day {day}"
    )

    result = {
        "status": "dispatched",
        "experiment_id": experiment_id,
        "experiment_day": day,
        "command_id": response["Command"]["CommandId"]
    }

    print(json.dumps(result))

    return result