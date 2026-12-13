#!/bin/sh
# E9: focal loss, gamma 2 (1, 12 layers).
. "$(dirname "$0")/../_common.sh"
exp 1 focal; exp 12 focal
