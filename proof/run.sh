#!/bin/sh
export OMP_NUM_THREADS="${T:-2}" VECLIB_MAXIMUM_THREADS="${T:-2}" OPENBLAS_NUM_THREADS="${T:-2}"
exec uv run -q --no-project --python 3.13 --with numpy==2.5.5 --with scipy==1.18.1 python -u "$@"
