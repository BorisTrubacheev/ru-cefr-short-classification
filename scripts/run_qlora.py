"""Загрузка проверенных весов и последовательный запуск QLoRA на пяти фолдах."""
import hashlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import model_info, snapshot_download

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
RESULTS = ROOT / "results"
REVISIONS = {
    4: "906bfd4b4dc7f14ee4320094d8b41684abff8539",
    8: "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
}


def download_weights(size):
    repo = f"Qwen/Qwen3-{size}B-Base"
    revision = REVISIONS[size]
    directory = ROOT / "models" / f"qwen{size}"
    info = model_info(repo, revision=revision, files_metadata=True)
    snapshot_download(repo, revision=revision, local_dir=directory,
                      allow_patterns=["*.json", "merges.txt"])
    for file in info.siblings:
        if not file.rfilename.endswith(".safetensors"):
            continue
        path = directory / file.rfilename
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{file.rfilename}"
        if not path.exists():
            # Скачиваем блоками, чтобы при сетевой ошибке повторять только один запрос.
            tmp = path.with_suffix(".partial")
            block = 16 * 1024**2

            def fetch(start):
                end = min(start + block, file.size) - 1
                for attempt in range(6):
                    try:
                        with requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                                          timeout=(30, 180), stream=True) as response:
                            response.raise_for_status()
                            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{file.size}":
                                raise ValueError(f"Unexpected range: {response.headers.get('Content-Range')}")
                            data = response.content
                        if len(data) != end - start + 1:
                            raise ValueError("Incomplete block")
                        with tmp.open("r+b") as out:
                            out.seek(start)
                            out.write(data)
                        return len(data)
                    except (requests.RequestException, ValueError) as error:
                        print(file.rfilename, start, type(error).__name__, attempt, flush=True)
                        if attempt == 5:
                            raise RuntimeError(f"Download failed at {start}") from None
                        time.sleep(2**attempt)

            tmp.touch()
            with tmp.open("r+b") as out:
                out.truncate(file.size)
            with ThreadPoolExecutor(max_workers=6) as pool:
                total = 0
                for i, count in enumerate(pool.map(fetch, range(0, file.size, block))):
                    total += count
                    if i % 16 == 0 or total == file.size:
                        print(repo, file.rfilename, total, "/", file.size, flush=True)
        candidate = path if path.exists() else tmp
        with candidate.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != file.lfs.sha256:
                raise ValueError(f"SHA256 mismatch: {candidate}")
        if candidate != path:
            candidate.rename(path)
        print("Verified", repo, file.rfilename, flush=True)


def train(size):
    name = f"qwen{size}"
    with (RESULTS / f"{name}_ce.log").open("a", encoding="utf-8") as log:
        for flag in ["--smoke", "--resume"]:
            code = subprocess.call([sys.executable, "-u", SCRIPTS / "train.py", name, flag],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if code:
                break
    (RESULTS / f"{name}_exit_code.txt").write_text(str(code))
    print(name, "exit", code, flush=True)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    download_weights(4)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(download_weights, 8)
        train(4)
        pending.result()
    train(8)
