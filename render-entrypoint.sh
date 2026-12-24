#!/bin/sh
set -eu

mkdir -p /app/data

if [ ! -s /app/data/creditcard.csv ]; then
    echo "Extracting the credit card fraud dataset..."

    test -s /app/data/creditcard.zip

    python - <<'PY'
import zipfile
import shutil

archive = "/app/data/creditcard.zip"
destination = "/app/data/creditcard.csv"

with zipfile.ZipFile(archive, "r") as z:
    matches = [
        name for name in z.namelist()
        if name.rsplit("/", 1)[-1] == "creditcard.csv"
    ]

    if len(matches) != 1:
        raise RuntimeError("Expected exactly one creditcard.csv in ZIP")

    with z.open(matches[0]) as source:
        with open(destination, "wb") as target:
            shutil.copyfileobj(source, target)

print("Dataset extraction completed.")
PY
fi

test -s /app/data/creditcard.csv

echo "Dataset is ready."

gunicorn --bind 127.0.0.1:5000 --workers 1 --threads 4 --timeout 120 backend.wsgi:app &
exec nginx -g 'daemon off;'
