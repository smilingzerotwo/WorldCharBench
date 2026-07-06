from datasets import load_dataset
from PIL import Image
import os

from huggingface_hub import snapshot_download

snapshot_download(
     repo_id="yiren98/Sref",
    repo_type="dataset",
     local_dir="Sref_repo"
 )
out_dir = r"D:\Datasets\IPref"  # 改成你想保存的位置
os.makedirs(out_dir, exist_ok=True)
# print("下载完成，路径：", local_path)
# print("目录下文件：", os.listdir(local_path)[:20])
