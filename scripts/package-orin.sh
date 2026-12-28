#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

root=seppia-v086-orin-sm87
binary=$root/bin/seppia
archive=$root-linux-aarch64.tar.gz
sums=SHA256SUMS.txt

verify_package() (
    cd -- "$1"
    local manifest=$PWD/$sums work
    sha256sum -- "$archive" | cmp - "$archive.sha256"
    tar -xOzf "$archive" -- "$sums" | cmp - "$manifest"
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    mkdir -p -- "$work/$root/bin"
    tar -xOzf "$archive" -- "$binary" > "$work/$binary"
    cd -- "$work"
    sha256sum -- "$binary" | cmp - "$manifest"
)

pack() (
    local repo dist stage epoch
    repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
    mkdir -p -- "$2"
    dist=$(cd -- "$2" && pwd)
    epoch=$(git -C "$repo" show -s --format=%ct HEAD)
    stage=$(mktemp -d "$dist/.package.XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT

    install -d -m 0755 "$stage/$root/bin" "$stage/$root/deploy"
    chmod 0755 "$stage/$root"
    install -m 0755 -- "$1" "$stage/$binary"
    install -m 0644 -- "$repo/deploy/seppia-serve.service" "$stage/$root/deploy/"
    install -m 0644 -- "$repo/BASE_COMMIT.txt" "$repo/README.md" "$repo/LICENSE" "$stage/$root/"

    cd -- "$stage"
    sha256sum -- "$binary" > "$sums"
    chmod 0644 "$sums"
    tar --format=gnu --sort=name --mtime="@$epoch" --owner=0 --group=0 --numeric-owner \
        -cf - -- "$root" "$sums" | gzip -n > "$archive"
    sha256sum -- "$archive" > "$archive.sha256"
    verify_package "$stage"
    mv -f -- "$archive" "$archive.sha256" "$sums" "$dist/"
)

case "${1:-}:$#" in
    pack:3) pack "$2" "$3" ;;
    verify:2) verify_package "$2" ;;
    *)
        printf 'Usage: %s pack <binary> <dist> | verify <dist>\n' "$0" >&2
        exit 2
        ;;
esac
