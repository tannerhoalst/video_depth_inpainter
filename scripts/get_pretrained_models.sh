#!/usr/bin/env bash
# Copyright (C) 2024 Apple Inc. All Rights Reserved.
# M2SVid is Copyright 2026 Google LLC and distributed under Apache-2.0.

set -euo pipefail

readonly CHECKPOINT_ROOT="checkpoints"

download_verified() {
  local url="$1"
  local destination="$2"
  local expected_sha256="$3"

  mkdir -p "$(dirname "${destination}")"
  if [[ -f "${destination}" ]]; then
    local existing_sha256
    existing_sha256="$(sha256sum "${destination}" | cut -d ' ' -f 1)"
    if [[ "${existing_sha256}" == "${expected_sha256}" ]]; then
      echo "verified ${destination}"
      return
    fi
    echo "error: checksum mismatch for existing ${destination}" >&2
    echo "remove the corrupt file and rerun this script" >&2
    return 1
  fi

  local temporary="${destination}.part"
  curl --fail --location --retry 5 --continue-at - --output "${temporary}" "${url}"
  local actual_sha256
  actual_sha256="$(sha256sum "${temporary}" | cut -d ' ' -f 1)"
  if [[ "${actual_sha256}" != "${expected_sha256}" ]]; then
    echo "error: checksum mismatch for ${destination}" >&2
    echo "expected ${expected_sha256}, got ${actual_sha256}" >&2
    return 1
  fi
  mv "${temporary}" "${destination}"
  echo "installed ${destination}"
}

download_verified \
  "https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt" \
  "${CHECKPOINT_ROOT}/depth_pro.pt" \
  "3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce"

download_verified \
  "https://storage.googleapis.com/gresearch/m2svid/m2svid_weights.pt" \
  "${CHECKPOINT_ROOT}/m2svid/m2svid_weights.pt" \
  "c4c03852bfda7f0823229126a6c7818371135dc87e01995e0551546936efdbbd"

download_verified \
  "https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/resolve/main/open_clip_pytorch_model.bin" \
  "${CHECKPOINT_ROOT}/m2svid/open_clip_pytorch_model.bin" \
  "9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4"
