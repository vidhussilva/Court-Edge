#!/usr/bin/env bash
# Fetch Jeff Sackmann's tennis data into data/raw/ (git-ignored).
#
# Sackmann's own GitHub repos (tennis_slam_pointbypoint, tennis_atp, tennis_wta) were
# taken down in autumn 2026. This uses an archival mirror of them instead:
#   https://github.com/Aneeshers/tennis-sackmann-archive
# Its README says the slam point-by-point snapshot is from upstream commit 6febb77
# (October 2024) and the ATP/WTA snapshots from June 2026. Same licence as the
# originals (CC BY-NC-SA 4.0); credit Jeff Sackmann.
#
# Singles coverage in the mirror: all four slams 2011-2019, then Wimbledon and the
# US Open only for 2022-2024.
#
# Betfair BASIC files need an account: download them from https://historicdata.betfair.com
# and put the .tar files in data/raw/betfair/.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"

MIRROR=https://github.com/Aneeshers/tennis-sackmann-archive
if [ -d sackmann-archive/.git ]; then
  git -C sackmann-archive pull --ff-only
else
  git clone --depth 1 "$MIRROR" sackmann-archive
fi

# The pipeline expects Sackmann's original folder names; link them to the mirror.
for pair in "tennis_slam_pointbypoint:slam_pointbypoint" "tennis_atp:atp" "tennis_wta:wta"; do
  link=${pair%%:*}
  target=sackmann-archive/${pair##*:}
  if [ -e "$link" ] && [ ! -L "$link" ]; then
    echo "skipping $link: a real folder with that name already exists" >&2
    continue
  fi
  ln -sfn "$target" "$link"
done

mkdir -p betfair
echo "Sackmann data ready in data/raw/ (mirror snapshot)."
echo "Slam singles files available:"
ls tennis_slam_pointbypoint/ | grep -E '^[0-9]{4}-[a-z]+-points\.csv$' | sed 's/-points.csv//' | tr '\n' ' '
echo
echo "Next: put Betfair BASIC .tar files for one of those slams in data/raw/betfair/."
