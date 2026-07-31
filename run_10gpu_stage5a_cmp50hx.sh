#!/bin/bash
set -e
cd "$(dirname "$0")"
exec ./btcw_opencl_miner 1-10
