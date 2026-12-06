#!/usr/bin/env bash
# Downloads the RFC 8251 Opus test vectors into $1 (default: corpus/rfc8251) and prints the
# directory; use it as OXOPUS_RFC_VECTORS. The archive is 75 MB.
set -euo pipefail
DIR="${1:-corpus/rfc8251}"
URL=https://opus-codec.org/static/testvectors/opus_testvectors-rfc8251.tar.gz
SHA=6b26a22f9ba87b2b836906a9bb7afec5f8e54d49553b1200382520ee6fedfa55
mkdir -p "$DIR"
[ -f "$DIR/testvector12.dec" ] || {
  curl -fsSL "$URL" -o "$DIR/vectors.tar.gz"
  echo "$SHA  $DIR/vectors.tar.gz" | sha256sum -c --quiet -
  tar -xzf "$DIR/vectors.tar.gz" -C "$DIR" --strip-components=1
  rm "$DIR/vectors.tar.gz"
}
echo "$DIR"
