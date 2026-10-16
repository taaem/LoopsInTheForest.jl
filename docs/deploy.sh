#!/usr/bin/env sh
set -e

echo "==> Building documentation..."
julia --project=docs docs/make.jl

echo "==> Deploying to pages branch..."
PAGES_REPO="git@codeberg.org:taaem/pages.git"
git clone --depth=1 "$PAGES_REPO" /tmp/lc-pages \
    || git clone --depth=1 "$PAGES_REPO" /tmp/lc-pages

rsync -a --delete docs/build/ /tmp/lc-pages/projects/LoopsInTheForest.jl/

cd /tmp/lc-pages
git add -A
git diff-index --quiet HEAD 2>/dev/null \
    || git commit -m "LoopsInTheForest.jl docs: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
git push origin
cd -
rm -rf /tmp/lc-pages
