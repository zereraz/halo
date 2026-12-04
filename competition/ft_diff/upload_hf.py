"""Upload the merged model from the Modal volume (needs Modal secret `hf-token` with HF_TOKEN), private by default.

    modal run competition/ft_diff/upload_hf.py --user zereraz
The two small datasets are uploaded from the local machine with huggingface_hub (see the commands in SUBMISSION notes).
"""

import os

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
app = modal.App("glimmerdiff-upload")
vol = modal.Volume.from_name("halo-glimmer-ft", version=2)
image = modal.Image.debian_slim().pip_install("huggingface_hub").add_local_file(
    "competition/ft_diff/cards/model.md", "/card/README.md", copy=False
)


@app.function(image=image, volumes={"/vol": vol}, secrets=[modal.Secret.from_name("hf-token")], timeout=3600)
def push(user: str, private: bool = True):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = f"{user}/glimmerdiff-30b"
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_file(path_or_fileobj="/card/README.md", path_in_repo="README.md", repo_id=repo)
    api.upload_folder(folder_path="/vol/ckpt/glimmerdiff-merged", repo_id=repo, repo_type="model")
    print("uploaded", repo)


@app.local_entrypoint()
def main(user: str = "zereraz"):
    push.remote(user)
