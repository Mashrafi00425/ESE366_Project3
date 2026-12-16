#!/usr/bin/env bash
# Official CIFAR-10 binary data; 50,000 training + 10,000 test images.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
archive=data/cifar-10-binary.tar.gz
url=https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
if [[ ! -s "$archive" ]]; then
  if command -v wget >/dev/null; then wget -O "$archive" "$url";
  else curl -fL "$url" -o "$archive"; fi
fi
printf 'c32a1d4ab5d03f1284b67883e8d87530  %s\n' "$archive" | md5sum -c -
tar -xzf "$archive" -C data
for n in 1 2 3 4 5; do test -s "data/cifar-10-batches-bin/data_batch_${n}.bin"; done
test -s data/cifar-10-batches-bin/test_batch.bin
echo 'CIFAR-10 ready: data/cifar-10-batches-bin/'
