"""Upload the merged GemmaSQL-26B model from Modal Volume `halo-gemma-ft` (private by default)."""

import os

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
app = modal.App("gemmasql-upload")
vol = modal.Volume.from_name("halo-gemma-ft", version=2)
image = modal.Image.debian_slim().pip_install("huggingface_hub").add_local_file(
    "competition/ft_sql/cards/model.md", "/card/README.md", copy=False
)


@app.function(image=image, volumes={"/vol": vol}, secrets=[modal.Secret.from_name("hf-token")], timeout=3600)
def push(user: str, private: bool = True):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = f"{user}/gemmasql-26b"
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_file(path_or_fileobj="/card/README.md", path_in_repo="README.md", repo_id=repo)
    api.upload_folder(folder_path="/vol/ckpt/gemmasql-merged", repo_id=repo, repo_type="model")
    print("uploaded", repo)


@app.local_entrypoint()
def main(user: str = "zereraz"):
    push.remote(user)
