"""Read a fixed FineWeb sample from public Parquet byte ranges."""

import argparse
from collections import OrderedDict
import hashlib
import io
import json
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
ROOT = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/{REVISION}/sample/10BT"
COLUMNS = ["id", "text", "url", "dump", "language", "token_count"]
BLOCK = 8 * 1024 * 1024
CACHED_BLOCKS = 16


class HttpParquet(io.RawIOBase):
    def __init__(self, session, url):
        super().__init__()
        self.session = session
        self.url = url
        self.position = 0
        self.bytes_read = 0
        self.cache = OrderedDict()
        with self.request(0, 0) as response:
            self.size = int(response.headers["Content-Range"].split("/")[-1])

    def request(self, start, end):
        response = self.session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            stream=True,
            timeout=(25, 100),
        )
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status_code != 206 or not match or (int(match[1]), int(match[2])) != (start, end):
            status = response.status_code
            received = response.headers.get("Content-Range", "no Content-Range")
            response.close()
            raise OSError(f"Expected HTTP 206 for {start}-{end}, got HTTP {status} ({received})")
        return response

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        if offset < 0:
            raise ValueError("Negative Parquet seek")
        self.position = offset
        return offset

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        size = remaining if size is None or size < 0 else min(size, remaining)
        stop = self.position + size
        chunks = []
        while self.position < stop:
            start = self.position // BLOCK * BLOCK
            if start in self.cache:
                block = self.cache.pop(start)
            else:
                end = min(start + BLOCK, self.size) - 1
                for attempt in range(5):
                    try:
                        with self.request(start, end) as response:
                            block = response.content
                        if len(block) != end - start + 1:
                            raise OSError(f"Incomplete Parquet block at {start}")
                        break
                    except (OSError, requests.RequestException):
                        if attempt == 4:
                            raise
                        time.sleep(0.5 + attempt)
                self.bytes_read += len(block)
            self.cache[start] = block
            if len(self.cache) > CACHED_BLOCKS:
                self.cache.popitem(last=False)
            next_position = min(stop, start + len(block))
            chunks.append(block[self.position - start : next_position - start])
            self.position = next_position
        return b"".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shards", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--rows-per-shard", type=int, default=40000)
    args = parser.parse_args()
    if args.rows_per_shard <= 0 or any(shard < 0 for shard in args.shards):
        parser.error("row budget must be positive and shard numbers must be nonnegative")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    fingerprints = hashlib.sha256()
    provenance = []
    with requests.Session() as session, partial.open("wb") as output:
        retry = Retry(total=3, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504])
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for shard in args.shards:
            url = f"{ROOT}/{shard:03}_00000.parquet"
            count = 0
            with HttpParquet(session, url) as remote:
                parquet = pq.ParquetFile(remote)
                print(f"Shard {shard}: {parquet.metadata.num_rows:,} rows in {parquet.num_row_groups} row groups", flush=True)
                for batch in parquet.iter_batches(batch_size=2048, columns=COLUMNS, use_threads=False):
                    for record in batch.to_pylist()[: args.rows_per_shard - count]:
                        data = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                        output.write(data)
                        fingerprints.update(data)
                        count += 1
                    if count >= args.rows_per_shard:
                        break
                print(f"Shard {shard}: wrote {count:,} rows, transferred {remote.bytes_read / 2**20:.1f} MiB", flush=True)
                provenance.append({"url": url, "first_row": 0, "rows": count, "remote_bytes_read": remote.bytes_read})
    partial.replace(args.output)
    args.output.with_suffix(".source.json").write_text(
        json.dumps(
            {
                "dataset": "HuggingFaceFW/fineweb",
                "config": "sample-10BT",
                "revision": REVISION,
                "shards": provenance,
                "raw_jsonl_sha256": fingerprints.hexdigest(),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
