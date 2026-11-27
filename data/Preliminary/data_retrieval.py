import kagglehub
from huggingface_hub import snapshot_download

# Download latest version
path = kagglehub.dataset_download("christopherlemke/philosophical-texts")

print("Path to dataset files:", path)



snapshot_download(
    repo_id="yjkim27/The-Philosophy-Data-Project",
    repo_type="dataset",
    local_dir="../data/The-Philosophy-Data-Project"
)