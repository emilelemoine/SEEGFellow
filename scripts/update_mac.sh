#!/bin/bash
# Pulls the latest version, builds the Mac app, and puts it in Applications.
set -euo pipefail

APP_NAME="SEEGFellow.app"
BUNDLE_ID="org.seegfellow.app"
INSTALLED="/Applications/$APP_NAME"

fail() {
  echo "$1" >&2
  exit 1
}

# In a function, so bash has read all of it before the pull changes this file.
main() {
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
  local built="release/mac-arm64/$APP_NAME"

  [[ "$(uname -sm)" == "Darwin arm64" ]] || fail "This script is for a Mac with Apple silicon."
  [[ "$(git branch --show-current)" == "main" ]] || fail "Switch the repository to main first."
  if pgrep -qf "$APP_NAME/Contents/MacOS/"; then fail "Quit SEEGFellow first."; fi
  if [[ -e "$INSTALLED" ]]; then
    local installed_id
    installed_id=$(defaults read "$INSTALLED/Contents/Info.plist" CFBundleIdentifier)
    [[ "$installed_id" == "$BUNDLE_ID" ]] || fail "$INSTALLED is another app."
  fi

  git pull --ff-only origin main
  uv sync --frozen
  npm --prefix app ci
  npm --prefix app run app # without the zip, which takes longest and is only for other computers
  [[ -d "$built" ]] || fail "The build left no app in $built."

  rm -rf "$INSTALLED"
  mv "$built" "$INSTALLED" # moved, not copied, so there is one app to open
  echo "Installed $(git rev-parse --short HEAD) in $INSTALLED"
  open "$INSTALLED"
}

main "$@"; exit # on one line, so bash never reads on in a changed file
