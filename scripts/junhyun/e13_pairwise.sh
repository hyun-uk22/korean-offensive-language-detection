#!/bin/sh
# E13: one binary model per boundary: hate-offensive, hate-none, offensive-none (1, 12 layers).
. "$(dirname "$0")/../_common.sh"
for L in 1 12; do exp $L pair_ho; exp $L pair_hn; exp $L pair_on; done
