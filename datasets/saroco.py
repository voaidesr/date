"""SaRoCo's official CSV release and the matching Romanian WordPiece vocabulary."""
import csv
import hashlib
from pathlib import Path
import random
import subprocess


ROOT = Path(__file__).resolve().with_name("saroco")
REVISION = "1fcc99451aac65b2f1509184b13c3faa3d041d5e"
TOKENIZER = "dumitrescustefan/bert-base-romanian-cased-v1"
TOKENIZER_REVISION = "37fb0ffb4bc4f7c4cde429626775685fb18f234f"
FILES = {
    "train.csv": "1d3b6f929120000d3b8a2108fdb7520a6f87fb7091cff8a4953b4aa3372d0d76",
    "validation.csv": "012f4225387d82979b64551f2a3407878d5c0a4ba98ce133fb1392d58ea2bc37",
    "test.csv": "0b165b04a9a00fa059317f93b26897519f45c21b51d739fc0c6f9741c4f6a9ad",
    "vocab.txt": "1c8630d8abddcb7d36a51f32a25b72084dd12439bb223ee25cca7e81643acef9",
}
FIELDS = {"headlines": "title", "bodies": "content"}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare():
    ROOT.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        path = ROOT / name
        if not path.exists():
            base = f"https://raw.githubusercontent.com/MihaelaGaman/SaRoCo/{REVISION}/data"
            if name == "vocab.txt":
                base = f"https://huggingface.co/{TOKENIZER}/resolve/{TOKENIZER_REVISION}"
            temporary = path.with_suffix(".download")
            subprocess.run(["curl", "-fLsS", "--retry", "3", f"{base}/{name}",
                            "-o", str(temporary)], check=True)
            if checksum(temporary) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            temporary.replace(path)
        elif checksum(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def load_split(split, text):
    """Return original row IDs and text grouped by official label, plus missing counts."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split {split}")
    groups = {0: [], 1: []}
    missing = {0: 0, 1: 0}
    with (ROOT / f"{split}.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            label = int(row["label"])
            value = row[FIELDS[text]].strip()
            if value:
                groups[label].append((int(row["index"]), value))
            else:
                missing[label] += 1
    return groups, missing


def training_rows(groups, contamination, seed, smoke=False):
    """Keep regular rows and add a seeded prefix of training satire."""
    regular = groups[0][:32] if smoke else groups[0]
    if not regular:
        raise ValueError("No regular training headlines in SaRoCo. Use --train-text bodies.")
    count = round(len(regular) * contamination / (100 - contamination))
    if count > len(groups[1]):
        raise ValueError("Insufficient training anomalies")
    anomalies = groups[1].copy()
    random.Random(seed).shuffle(anomalies)
    return regular + anomalies[:count]


if __name__ == "__main__":
    prepare()
    for split in ("train", "validation", "test"):
        for text in FIELDS:
            groups, missing = load_split(split, text)
            print(split, text, "usable", {k: len(v) for k, v in groups.items()}, "missing", missing)
