#!/usr/bin/env bash
# Download the male CNS v1.0 flat-connectome files we need and verify MD5
# against the bucket listing. Re-running skips files whose MD5 already matches.
set -uo pipefail
cd "$(dirname "$0")/.."
BASE="https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
OUT="data/male_cns/v1.0"
mkdir -p "$OUT"
FILES=(
  body-annotations-male-cns-v1.0-minconf-0.5.feather
  body-neurotransmitters-male-cns-v1.0.feather
  connectome-weights-male-cns-v1.0-minconf-0.5-significant-only.feather
  connectome-weights-male-cns-v1.0-minconf-0.5.feather
  body-stats-male-cns-v1.0-minconf-0.5.feather
)
LIST=$(curl -s "https://storage.googleapis.com/storage/v1/b/flyem-male-cns/o?prefix=v1.0/connectome-data/flat-connectome/&fields=items(name,size,md5Hash)")
md5b64() { python -c "import hashlib,base64,sys; h=hashlib.md5(); f=open(sys.argv[1],'rb'); [h.update(c) for c in iter(lambda: f.read(1<<24), b'')]; print(base64.b64encode(h.digest()).decode())" "$1"; }
want() { echo "$LIST" | python -c "import json,sys; d=json.load(sys.stdin); n=sys.argv[1]; print(next(i[sys.argv[2]] for i in d['items'] if i['name'].endswith('/'+n)))" "$1" "$2"; }
fail=0
for f in "${FILES[@]}"; do
  exp=$(want "$f" md5Hash); size=$(want "$f" size)
  if [ -f "$OUT/$f" ] && [ "$(md5b64 "$OUT/$f")" = "$exp" ]; then echo "skip  $f (md5 ok)"; continue; fi
  echo "get   $f ($size bytes)"
  curl -sS --fail --retry 3 -C - -o "$OUT/$f" "$BASE/$f" || { echo "FAIL download $f"; fail=1; continue; }
  got=$(md5b64 "$OUT/$f")
  if [ "$got" = "$exp" ]; then echo "ok    $f md5=$got"; else echo "FAIL md5 $f got=$got want=$exp"; fail=1; fi
done
# Manifest for provenance
( echo "file,bytes,md5_b64,source,downloaded"
  for f in "${FILES[@]}"; do [ -f "$OUT/$f" ] && echo "$f,$(stat -c %s "$OUT/$f"),$(md5b64 "$OUT/$f"),$BASE/$f,$(date -u +%Y-%m-%d)"; done ) > "$OUT/MANIFEST.csv"
echo "exit $fail"
