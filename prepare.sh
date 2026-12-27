set -eu
uv run --locked python -m nltk.downloader punkt stopwords
mkdir -p datasets/bert-base-uncased
curl -fLsS --retry 3 https://huggingface.co/bert-base-uncased/resolve/main/vocab.txt -o datasets/bert-base-uncased/vocab.txt
echo '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3  datasets/bert-base-uncased/vocab.txt' | sha256sum -c -
(cd datasets && uv run --locked python ag.py)
bash experiments/generate_outliers_ag.sh
(cd datasets && uv run --locked python 20ng.py)
bash experiments/generate_outliers_20ng.sh
