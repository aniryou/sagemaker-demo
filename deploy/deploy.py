"""Deploy the SageMaker pipelines: point the image tag `latest` at a version, and
create or update the pipelines with that image.

    python deploy/deploy.py <version>      # <version>: a tag of the image in ECR, for example a git SHA

The pipeline definitions are the JSON files next to this script, one per
pipeline. Each is a SageMaker pipeline with one Processing step that runs the
project image: `kedro run --env sagemaker --pipeline <name>`. The script fills
in the image, the role, the bucket and the region, then creates or updates each
pipeline. The CD workflow (.github/workflows/cd.yml) runs it after the image build.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from string import Template

from botocore.exceptions import ClientError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import get_names, get_session, role_arn  # noqa: E402


def tag_latest(ecr, repository: str, version: str) -> str:
    """Point the tag `latest` at the image `version`. Return the digest of the image."""
    images = ecr.batch_get_image(repositoryName=repository, imageIds=[{"imageTag": version}])["images"]
    if not images:
        sys.exit(f"No image {repository}:{version} in ECR. Build and push it first.")
    try:
        ecr.put_image(repositoryName=repository, imageManifest=images[0]["imageManifest"], imageTag="latest")
    except ecr.exceptions.ImageAlreadyExistsException:
        pass  # latest already points at this version
    return images[0]["imageId"]["imageDigest"]


def render(path: Path, values: dict) -> dict:
    """Fill the placeholders of a pipeline definition file."""
    return json.loads(Template(path.read_text()).substitute(values))


def upsert_pipeline(sagemaker, name: str, definition: dict, role: str) -> str:
    body = json.dumps(definition)
    try:
        sagemaker.update_pipeline(PipelineName=name, PipelineDefinition=body, RoleArn=role)
        return "updated"
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("ResourceNotFound", "ResourceNotFoundException"):
            raise
    sagemaker.create_pipeline(PipelineName=name, PipelineDefinition=body, RoleArn=role)
    return "created"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", help="tag of the image in ECR")
    args = parser.parse_args()

    session = get_session()
    names = get_names(session)
    digest = tag_latest(session.client("ecr"), names.ecr_repository, args.version)
    values = {
        "IMAGE_URI": f"{names.image_repository}:{args.version}",
        "ROLE_ARN": role_arn(names, names.execution_role),
        "BUCKET": names.bucket,
        "REGION": names.region,
    }
    print(f"image    {values['IMAGE_URI']}  {digest}  (latest -> {args.version})")
    sagemaker = session.client("sagemaker")
    for path in sorted(HERE.glob("*.json")):
        result = upsert_pipeline(sagemaker, path.stem, render(path, values), values["ROLE_ARN"])
        print(f"pipeline {path.stem} {result}")


if __name__ == "__main__":
    main()
