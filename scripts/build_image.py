"""Build the project image on this computer and push it to ECR.

    python scripts/build_image.py              # tag: a hash of the image content
    python scripts/build_image.py --tag v1.0.0

Then `python deploy/deploy.py <tag>` points `latest` at the image and updates
the pipelines. The CD workflow (.github/workflows/cd.yml) does the same for a
git tag, without this script.

The script needs Docker. On a computer without Docker, the package
sagemaker-studio-image-build builds the same Dockerfile in AWS CodeBuild:

    pip install sagemaker-studio-image-build
    sm-docker build . --repository iris-demo:<tag>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import subprocess

from common import ROOT, get_names, get_session

IMAGE_FILES = ("Dockerfile", "requirements.txt", "pyproject.toml", "conf/base", "conf/sagemaker", "src/iris_demo")


def content_tag() -> str:
    """A tag that changes when a file of the image changes."""
    digest = hashlib.sha256()
    for entry in IMAGE_FILES:
        base = ROOT / entry
        for path in sorted([base] if base.is_file() else base.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                digest.update(path.relative_to(ROOT).as_posix().encode() + path.read_bytes())
    return digest.hexdigest()[:12]


def docker(*args: str, **kwargs) -> None:
    subprocess.run(["docker", *args], check=True, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default=None, help="image tag (default: a hash of the image content)")
    args = parser.parse_args()

    session = get_session()
    names = get_names(session)
    ecr = session.client("ecr")
    try:
        ecr.create_repository(repositoryName=names.ecr_repository, imageScanningConfiguration={"scanOnPush": True})
    except ecr.exceptions.RepositoryAlreadyExistsException:
        pass

    auth = ecr.get_authorization_token()["authorizationData"][0]
    user, password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
    docker("login", "--username", user, "--password-stdin", auth["proxyEndpoint"].removeprefix("https://"), input=password.encode())

    tag = args.tag or content_tag()
    image = f"{names.image_repository}:{tag}"
    # SageMaker Processing instances are x86_64. The platform flag matters on an ARM computer.
    docker("build", "--platform", "linux/amd64", "-t", image, str(ROOT))
    docker("push", image)
    print(f"image    {image}")
    print(f"next     python deploy/deploy.py {tag}")


if __name__ == "__main__":
    main()
