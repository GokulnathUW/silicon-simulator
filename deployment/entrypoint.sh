#!/bin/sh
set -eu

# Compose bind-mounts ./data here. Docker creates that host folder as root,
# which blocks the VM user from writing persona.db.
mkdir -p /app/data
chmod -R a+rwX /app/data

exec "$@"
