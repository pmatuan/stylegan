#!/bin/bash

salloc -N 4 --partition getp --exclusive --gres=gpu:4   \
	mpirun --bind-to none -mca btl ^openib -npernode 1 \
		--oversubscribe -quiet \
		./main -w -n 1024 "$@"
