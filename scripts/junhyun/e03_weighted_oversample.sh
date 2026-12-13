#!/bin/sh
# E3: class-weighted CE (1, 12 layers) and True-row oversampling (1 layer).
. "$(dirname "$0")/../_common.sh"
exp 1 weighted; exp 1 oversample; exp 12 weighted
