#!/usr/bin/env bash
# Build the static dashboard and publish it to the gh-pages branch (GitHub Pages).
#   ./scripts/deploy_pages.sh            # repo "Bosch" -> https://<owner>.github.io/Bosch/
#   BASE_PATH=/other ./scripts/deploy_pages.sh
# Needs: trained models + outputs (committed), Python requirements, Node 20+.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE_PATH="${BASE_PATH:-/Bosch}"

python3 scripts/export_static.py
(cd web && rm -rf out && STATIC_EXPORT=1 NEXT_PUBLIC_STATIC=1 NEXT_PUBLIC_BASE_PATH="$BASE_PATH" npx next build)
touch web/out/.nojekyll   # serve the _next/ folder

tmp=$(mktemp -d)
cp -r web/out/. "$tmp"
cd "$tmp"
git init -q -b gh-pages
git add -A
git -c user.name="$(git -C "$OLDPWD" config user.name)" -c user.email="$(git -C "$OLDPWD" config user.email)" \
  commit -q -m "Deploy dashboard to GitHub Pages"
git push -f "$(git -C "$OLDPWD" remote get-url origin)" gh-pages
echo "Published. Pages URL: https://<owner>.github.io${BASE_PATH}/"
