"""Tests of deploy/deploy.py: the pipeline definition files and the create-or-update logic."""

import importlib.util
import json
from pathlib import Path

import boto3
import pytest
from botocore.stub import Stubber

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
VALUES = {
    "IMAGE_URI": "123456789012.dkr.ecr.us-west-2.amazonaws.com/iris-demo:abc1234",
    "ROLE_ARN": "arn:aws:iam::123456789012:role/iris-demo-sagemaker-execution",
    "BUCKET": "iris-demo-sagemaker-123456789012-us-west-2",
    "REGION": "us-west-2",
}


@pytest.fixture(scope="module")
def deploy():
    spec = importlib.util.spec_from_file_location("deploy", DEPLOY / "deploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["train", "evaluate", "inference"])
def test_each_definition_is_one_processing_step_that_runs_the_kedro_pipeline(deploy, name):
    definition = deploy.render(DEPLOY / f"iris-demo-{name}.json", VALUES)
    assert "${" not in json.dumps(definition)
    assert [p["Name"] for p in definition["Parameters"]] == ["KedroParams"]
    (step,) = definition["Steps"]
    assert step["Type"] == "Processing"
    arguments = step["Arguments"]
    assert arguments["AppSpecification"]["ImageUri"] == VALUES["IMAGE_URI"]
    assert arguments["AppSpecification"]["ContainerArguments"] == ["--pipeline", name, "--params", {"Get": "Parameters.KedroParams"}]
    assert arguments["RoleArn"] == VALUES["ROLE_ARN"]
    assert arguments["Environment"] == {"IRIS_BUCKET": VALUES["BUCKET"], "AWS_DEFAULT_REGION": "us-west-2"}
    assert "ProcessingInputs" not in arguments and "ProcessingOutputConfig" not in arguments


def test_upsert_creates_the_pipeline_when_update_finds_none(deploy):
    client = boto3.client("sagemaker", region_name="us-west-2", aws_access_key_id="test", aws_secret_access_key="test")
    definition = deploy.render(DEPLOY / "iris-demo-train.json", VALUES)
    with Stubber(client) as stubber:
        stubber.add_client_error("update_pipeline", service_error_code="ResourceNotFound", service_message="no pipeline")
        stubber.add_response(
            "create_pipeline",
            {"PipelineArn": "arn:aws:sagemaker:us-west-2:123456789012:pipeline/iris-demo-train"},
            {"PipelineName": "iris-demo-train", "PipelineDefinition": json.dumps(definition), "RoleArn": VALUES["ROLE_ARN"]},
        )
        assert deploy.upsert_pipeline(client, "iris-demo-train", definition, VALUES["ROLE_ARN"]) == "created"
        stubber.assert_no_pending_responses()


def test_tag_latest_points_the_tag_at_the_version(deploy):
    client = boto3.client("ecr", region_name="us-west-2", aws_access_key_id="test", aws_secret_access_key="test")
    with Stubber(client) as stubber:
        stubber.add_response(
            "batch_get_image",
            {"images": [{"imageId": {"imageDigest": "sha256:feed", "imageTag": "abc1234"}, "imageManifest": "{manifest}"}], "failures": []},
            {"repositoryName": "iris-demo", "imageIds": [{"imageTag": "abc1234"}]},
        )
        stubber.add_response(
            "put_image",
            {"image": {"imageId": {"imageDigest": "sha256:feed", "imageTag": "latest"}}},
            {"repositoryName": "iris-demo", "imageManifest": "{manifest}", "imageTag": "latest"},
        )
        assert deploy.tag_latest(client, "iris-demo", "abc1234") == "sha256:feed"
        stubber.assert_no_pending_responses()
