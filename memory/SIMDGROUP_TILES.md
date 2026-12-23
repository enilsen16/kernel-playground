# Simdgroup tile prototype

`benchmark_simdgroup_tile.py` validates a 32x32 QK score tile using a 4x4 grid of Metal 8x8 `simdgroup_matrix` fragments. Q is loaded row-major and K is staged transposed in threadgroup memory. The tile matches the MLX reference exactly for dimension 64.

This is the building block for tiled dV and dK. The next integration step is to use the score tile inside a key-tile threadgroup, perform row-wise softmax, and feed the resulting probabilities to P-transpose-times-dO and dS-transpose-times-Q.
