#!/bin/sh
# Starts stemd with the word written in token.txt, or else in STEMD_TOKEN. On macOS, open it from Finder or add it
# to the Login Items. Its log goes to this window and to stemd.log in the repository. More options can follow.
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/stemd serve --token-file token.txt --log stemd.log "$@"
