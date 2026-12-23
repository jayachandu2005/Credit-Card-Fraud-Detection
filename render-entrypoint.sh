#!/bin/sh
set -eu

mkdir -p /app/data /root/.kaggle

if [ ! -s /app/data/creditcard.csv ]; then
    echo "Downloading the Kaggle credit card fraud dataset..."

    : "${KAGGLE_USERNAME:?KAGGLE_USERNAME is required}"
    : "${KAGGLE_KEY:?KAGGLE_KEY is required}"

    python -c 'import json, os; p="/root/.kaggle/kaggle.json"; json.dump({"username":os.environ["KAGGLE_USERNAME"],"key":os.environ["KAGGLE_KEY"]},open(p,"w"))'

    chmod 600 /root/.kaggle/kaggle.json

    kaggle datasets download -d mlg-ulb/creditcardfraud -p /app/data --unzip

    rm -f /root/.kaggle/kaggle.json
fi

test -s /app/data/creditcard.csv

echo "Dataset is ready."

gunicorn --bind 127.0.0.1:5000 --workers 1 --threads 4 --timeout 120 backend.wsgi:app &
exec nginx -g 'daemon off;'
