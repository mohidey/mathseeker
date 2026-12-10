"""Download the fixed public math-model GGUF and verify its file hash."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import time

import requests

URL = "https://huggingface.co/lmstudio-community/Qwen2.5-Math-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Math-1.5B-Instruct-Q4_K_M.gguf"
SIZE = 986048544
SHA256 = "336d6f6973034fea14fae3164649dd8d81fb1df06dee3aa12de26cfb04715759"
BLOCK = 16 * 1024**2


def fetch(destination, start):
    end = min(start + BLOCK, SIZE) - 1
    target = destination / f"part-{start:012d}"
    if target.exists() and target.stat().st_size == end - start + 1:
        return target
    for attempt in range(4):
        try:
            with requests.get(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                              stream=True, timeout=(22, 80)) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise OSError(f"Invalid HTTP range for bytes {start}-{end}: {response.status_code}")
                with target.open("wb") as out:
                    for block in response.iter_content(1024**2):
                        out.write(block)
            if target.stat().st_size != end - start + 1:
                raise OSError(f"Incomplete transfer for range {start}-{end}")
            return target
        except (OSError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def main():
    tools = Path(__file__).resolve().parent.parent / "tools"
    chunks = tools / "qwen-math-v2-parts"
    chunks.mkdir(exist_ok=True)
    assembled = tools / "qwen-math-v2.partial"
    final = tools / "qwen-math-v2.gguf"
    with ThreadPoolExecutor(max_workers=6) as pool, assembled.open("wb") as output:
        for index, segment in enumerate(pool.map(lambda start: fetch(chunks, start), range(0, SIZE, BLOCK)), 1):
            with segment.open("rb") as source:
                shutil.copyfileobj(source, output, BLOCK)
            if index % 8 == 0:
                print(f"Verified size of {index} ranges", flush=True)
    with assembled.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != SHA256:
        raise OSError(f"Checksum mismatch: {actual}")
    assembled.replace(final)
    print(f"Verified {final.name}: {actual}", flush=True)


if __name__ == "__main__":
    main()
