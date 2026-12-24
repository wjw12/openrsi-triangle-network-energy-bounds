#!/bin/sh
# exact check of cert_ring9 in ten parts, two at a time
cd "$(dirname "$0")"; O=cert_ring9/check_output.txt; L=cert_ring9/part
half() { for k in "$@"; do T=1 ./run.sh check.py cert_ring9 $k/10 > $L$k.txt 2>&1; done; }
half 0 2 4 6 8 & half 1 3 5 7 9; wait
cat $L?.txt > $O; rm $L?.txt; python3 count_ring9.py $O >> $O; tail -1 $O
