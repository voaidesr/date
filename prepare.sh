set -eu
uv run --locked python -c '
import nltk
for package in ("punkt", "stopwords"):
    if not nltk.download(package, raise_on_error=True):
        raise SystemExit(1)
'
mkdir -p datasets/bert-base-uncased
vocab=datasets/bert-base-uncased/vocab.txt
if [ ! -s "$vocab" ]; then
    curl -fLsS --retry 3 https://huggingface.co/bert-base-uncased/resolve/main/vocab.txt -o "$vocab.tmp"
    mv "$vocab.tmp" "$vocab"
fi
echo "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3  $vocab" | shasum -a 256 -c -

prepare() {
    local dataset=$1
    shift
    for class in "$@"; do
        if [ ! -s "datasets/${dataset}_od/train/$class.txt" ] ||
           [ ! -s "datasets/${dataset}_od/test/$class.txt" ]; then
            (cd datasets && uv run --locked python "$dataset.py")
            break
        fi
    done
    bash "experiments/generate_outliers_$dataset.sh"
}

prepare 20ng comp rec sci misc pol rel
prepare ag business sci sports world
