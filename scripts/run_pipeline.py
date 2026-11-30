"""Start a SageMaker pipeline and wait for it.

    python scripts/run_pipeline.py train
    python scripts/run_pipeline.py train -p KedroParams=model.n_estimators=200,model.max_depth=4
    python scripts/run_pipeline.py train -p KedroParams=model_tag=challenger
    python scripts/run_pipeline.py evaluate
    python scripts/run_pipeline.py inference
"""

from __future__ import annotations

import argparse
import sys
import time

from common import CHAMPION, PIPELINES, get_names, get_session


def champion(sagemaker, names) -> tuple:
    """Return the champion version and its registry entry, or (None, {})."""
    tags = {tag["Key"]: tag["Value"] for tag in sagemaker.list_tags(ResourceArn=names.model_group_arn)["Tags"]}
    version = tags.get(CHAMPION)
    if not version:
        return None, {}
    return version, sagemaker.describe_model_package(ModelPackageName=f"{names.model_package_arn_prefix}/{version}")


def print_result(sagemaker, names, which: str) -> None:
    version, package = champion(sagemaker, names)
    if which == "inference":
        print(f"output   s3://{names.bucket}/data/07_model_output/predictions.csv")
        return
    if not version:
        print("champion (none)")
        return
    print(f"champion version {version}  {package['ModelApprovalStatus']}  {package.get('SourceUri', '')}")
    for key, value in sorted(package.get("CustomerMetadataProperties", {}).items()):
        print(f"  {key:<14} {value}")


def run(sagemaker, names, which: str, parameters: dict, wait: bool) -> None:
    arn = sagemaker.start_pipeline_execution(
        PipelineName=names.pipelines[which],
        PipelineParameters=[{"Name": key, "Value": value} for key, value in parameters.items()],
    )["PipelineExecutionArn"]
    print(f"started  {arn}", flush=True)
    if not wait:
        return

    seen: dict = {}
    while True:
        status = sagemaker.describe_pipeline_execution(PipelineExecutionArn=arn)["PipelineExecutionStatus"]
        steps = sagemaker.list_pipeline_execution_steps(PipelineExecutionArn=arn, SortOrder="Ascending")["PipelineExecutionSteps"]
        for step in steps:
            if seen.get(step["StepName"]) == step["StepStatus"]:
                continue
            seen[step["StepName"]] = step["StepStatus"]
            print(f"  {step['StepName']:<24} {step['StepStatus']:<10} {step.get('FailureReason', '')}".rstrip(), flush=True)
        if status not in ("Executing", "Stopping"):
            break
        time.sleep(15)
    print(f"finished {status}")
    if status != "Succeeded":
        sys.exit(1)
    print_result(sagemaker, names, which)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pipeline", choices=PIPELINES)
    parser.add_argument("-p", "--param", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()

    session = get_session()
    names = get_names(session)
    run(session.client("sagemaker"), names, args.pipeline, dict(item.split("=", 1) for item in args.param), not args.no_wait)


if __name__ == "__main__":
    main()
