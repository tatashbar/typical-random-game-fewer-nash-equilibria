#!/bin/bash
# Regenerate the raw counts of Appendix B: games id first..first+count-1 at size n, seed 20261211.
# usage: ./run_enum.sh n first count     (writes raw/nNN_FFFFFF.txt; build first: gcc -O2 -o nashcount nashcount.c -lm)
cd "$(dirname "$0")"; mkdir -p raw
out=raw/n$(printf %02d $1)_$(printf %06d $2).txt
${NASHCOUNT:-./nashcount} rand $1 $2 $3 20261211 > "$out"
