#!/bin/sh
set -eu

# Compose bind-mounts ./data here. Docker creates that host folder as root,
# which blocks the VM user from writing persona.db.
mkdir -p /app/data

# Cloud Run can keep the durable copy in a bucket mounted outside /app/data.
# Copy SQLite files onto local disk so queries do not run over Cloud Storage.
if [ -d /mnt/gcs-data ]; then
    for db in /mnt/gcs-data/*.db; do
        [ -f "$db" ] || continue
        dest="/app/data/$(basename "$db")"
        # A leftover /app/data bucket mount makes source and dest the same file.
        if [ "$db" -ef "$dest" ]; then
            continue
        fi
        cp "$db" "$dest"
    done
fi

chmod -R a+rwX /app/data

exec "$@"
