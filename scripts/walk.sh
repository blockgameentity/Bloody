#!/usr/bin/env bash
# scripts/walk.sh <out-dir> <pad-file> [secs]
#
# Screen-driven first-run walk for a soak that runs with
#   VICTORY_PAD=off VICTORY_PAD_FILE=<pad-file> --screenshot last --out <out-dir>
# `VICTORY_PAD` is a script on a clock and misses its screens when the boot is
# slow; this one looks at `<out-dir>/current.png` (rewritten ~1/s) and presses
# after looking: A every 1.4 s while the screen is bright (NAVIGATION ..
# BRIGHTNESS), MENU every 1.4 s once FINISH SETUP? is up (it is the one nearly
# black screen: mean luma < 0.06), which opens Settings. It stops pressing when
# the picture after the MENU is bright again (Settings is up) and exits at
# <secs> (default 60) or when the soak's report appears.
#
#   WALK_FINISH=A    press A on FINISH SETUP? instead (to reach the legal screen)
out=$1 pad=$2 secs=${3:-60}
finish=${WALK_FINISH:-MENU}
: > "$pad"
t0=$SECONDS
seen_finish=0
while [ $((SECONDS - t0)) -lt "$secs" ] && [ ! -f "$out/report.json" ]; do
    sleep 1.4
    [ -f "$out/current.png" ] || continue
    luma=$(magick "$out/current.png[0]" -background black -alpha remove -resize 1x1\! \
        -format '%[fx:luma]' info: 2>/dev/null) || continue
    [ -n "$luma" ] || continue
    dark=$(awk -v l="$luma" 'BEGIN { print (l < 0.06 && l > 0.0005) ? 1 : 0 }')
    if [ "$dark" = 1 ]; then
        seen_finish=1
        echo "$finish 0.3" >> "$pad"
        echo "[$((SECONDS - t0)) s] FINISH SETUP? (luma $luma): $finish"
    elif [ "$seen_finish" = 0 ]; then
        echo "A 0.3" >> "$pad"
        echo "[$((SECONDS - t0)) s] luma $luma: A"
    else
        echo "[$((SECONDS - t0)) s] luma $luma: past FINISH SETUP?, idle"
    fi
done
