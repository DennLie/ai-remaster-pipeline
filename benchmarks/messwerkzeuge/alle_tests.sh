#!/usr/bin/env bash
# Alle Tests in vier Gruppen zugleich, jede in einer eigenen Kopie des Arbeitsstandes (auch mit nicht gesicherten
# Änderungen; neue Dateien vorher mit "git add -N" anmelden). Dauert auf vier Kernen etwa 7 Minuten.
#   benchmarks/messwerkzeuge/alle_tests.sh [Python]
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
python=${1:-python3}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$root" || exit 1
git diff --binary HEAD > "$work/stand.patch"
# Die größten Dateien zuerst und reihum verteilen; neue Dateien kommen von selbst dazu.
ls -S tests/test_*.py | awk '{ print > ("'"$work"'/gruppe" (NR % 8 < 4 ? NR % 4 : 3 - NR % 4)) }'
for i in 0 1 2 3; do
  (
    copy=$work/kopie$i
    git clone -q --shared "$root" "$copy" && git -C "$copy" checkout -q "$(git rev-parse HEAD)" && git -C "$copy" apply --allow-empty "$work/stand.patch" && cd "$copy" || exit 1
    [ "$i" = 0 ] && node --test tests/*.test.cjs > "$work/oberflaeche.log" 2>&1
    # shellcheck disable=SC2046
    OMP_NUM_THREADS=1 "$python" -m pytest -q -p no:cacheprovider $(cat "$work/gruppe$i") > "$work/$i.log" 2>&1
  ) &
done
wait
for i in 0 1 2 3; do grep -E "^(FAILED|ERROR)" "$work/$i.log"; tail -n 1 "$work/$i.log"; done
grep -E "^(# (pass|fail)|ℹ (pass|fail)|not ok|✖)" "$work/oberflaeche.log"
! grep -qE "^(FAILED|ERROR)|no tests ran" "$work"/[0-3].log && [ "$(grep -lE "[0-9]+ passed" "$work"/[0-3].log | wc -l)" = 4 ] && ! grep -qE "^(not ok|✖)" "$work/oberflaeche.log"
