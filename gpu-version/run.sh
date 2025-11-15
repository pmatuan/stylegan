#!/bin/bash

salloc -N 4 --partition getp --gres=gpu:4 --exclusive \
	mpirun --bind-to none -mca btl ^openib -npernode 4 \
	-x OMP_PROC_BIND=true \
	numactl --physcpubind=0-31 \
	./main -w -n 1024 "$@"
