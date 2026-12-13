#!/bin/sh
# E10: 3-class CE (none/offensive/hate), scored hate vs rest; also rescored for E16.
. "$(dirname "$0")/../_common.sh"
exp 1 ce3; exp 12 ce3
