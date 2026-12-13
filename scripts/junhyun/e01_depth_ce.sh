#!/bin/sh
# E1: 1 vs 12 layers, plain CE, seeds 42-46, 30 epochs. These runs also feed the E2, E4, E5 and E7 analyses.
. "$(dirname "$0")/../_common.sh"
exp 1 ce; exp 12 ce
