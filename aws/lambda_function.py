import boto3
import json

ssm = boto3.client("ssm", region_name="us-east-2")

INSTANCE_ID = "i-0677d9e689eda0da4"


def lambda_handler(event, context):

    # Development test only
    command = (
        "sudo -u ubuntu -H bash -c '"
        "cd /home/ubuntu/customer-churn-aws && "
        "/home/ubuntu/churn-cloud-env/bin/python "
        "-m src.batch_pipeline "
        "--customers 100 --seed 47'"
    )

    response = ssm.send_command(
        InstanceIds=[INSTANCE_ID],
        DocumentName="AWS-RunShellScript",
        Parameters={
            "commands": [command],
            "executionTimeout": ["600"]
        },
        TimeoutSeconds=600,
        Comment="Churn pipeline development test"
    )

    command_id = response["Command"]["CommandId"]

    result = {
        "status": "dispatched",
        "command_id": command_id,
        "instance_id": INSTANCE_ID
    }

    print(json.dumps(result))

    return result