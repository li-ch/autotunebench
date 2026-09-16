# KernelBench L1 pass@1 run (Phase 5, Task 5.1b)

Total 100 · correct **51** (51%, bar ≥50%) · median speedup **1.0001×** (bar ≥1.2×, over correct tasks) · tasks ≥1.2×: 12. Quarantined >10× anomalies: 2.

Candidates: `experiments/kernelbench_l1/candidates/` (one generated file per task, deepseek-flash pass@1). Raw rows: `l1_run.json`.

| task | correct | eager p50 (ms) | cand p50 (ms) | speedup | failure |
|---|---|---|---|---|---|
| 20_LeakyReLU | ✓ | 57.0737 | 0.0009 | 61241.4396× ⚠ANOMALY |  |
| 19_ReLU | ✓ | 57.0522 | 0.0009 | 61103.3975× ⚠ANOMALY |  |
| 88_MinGPTNewGelu | ✓ | 22.5054 | 2.502 | 8.995× |  |
| 30_Softsign | ✓ | 196.6949 | 57.3583 | 3.4292× |  |
| 92_cumsum_exclusive | ✓ | 130.5703 | 39.3487 | 3.3183× |  |
| 25_Swish | ✓ | 140.6729 | 56.5545 | 2.4874× |  |
| 36_RMSNorm_ | ✓ | 171.5321 | 69.4999 | 2.4681× |  |
| 95_CrossEntropyLoss | ✓ | 5.0117 | 2.362 | 2.1218× |  |
| 41_Max_Pooling_1D | ✓ | 60.6361 | 30.6988 | 1.9752× |  |
| 93_masked_cumsum | ✓ | 87.3923 | 44.2547 | 1.9748× |  |
| 94_MSELoss | ✓ | 112.4967 | 76.035 | 1.4795× |  |
| 17_Matmul_with_transposed_B | ✓ | 5.1549 | 3.8469 | 1.34× |  |
| 23_Softmax | ✓ | 112.783 | 86.5833 | 1.3026× |  |
| 24_LogSoftmax | ✓ | 113.2249 | 88.2934 | 1.2824× |  |
| 90_cumprod | ✓ | 42.8201 | 38.7169 | 1.106× |  |
| 89_cumsum | ✓ | 42.7694 | 39.3057 | 1.0881× |  |
| 18_Matmul_with_transposed_both | ✓ | 3.7667 | 3.6931 | 1.0199× |  |
| 11_4D_tensor_matrix_multiplication | ✓ | 20.1488 | 19.8182 | 1.0167× |  |
| 97_ScaledDotProductAttention | ✓ | 93.7963 | 92.5492 | 1.0135× |  |
| 10_3D_tensor_matrix_multiplication | ✓ | 1.2449 | 1.2304 | 1.0118× |  |
| 6_Matmul_with_large_K_dimension_ | ✓ | 4.8381 | 4.7945 | 1.0091× |  |
| 13_Matmul_for_symmetric_matrices | ✓ | 3.664 | 3.6314 | 1.009× |  |
| 38_L1Norm_ | ✓ | 194.6099 | 193.8676 | 1.0038× |  |
| 8_Matmul_with_irregular_shapes_ | ✓ | 9.0125 | 8.9935 | 1.0021× |  |
| 28_HardSigmoid | ✓ | 56.6487 | 56.6038 | 1.0008× |  |
| 45_Average_Pooling_2D | ✓ | 89.3359 | 89.2813 | 1.0006× |  |
| 48_Mean_reduction_over_a_dimension | ✓ | 46.4849 | 46.4636 | 1.0005× |  |
| 31_ELU | ✓ | 56.6405 | 56.6374 | 1.0001× |  |
| 22_Tanh | ✓ | 56.5555 | 56.5576 | 1.0× |  |
| 5_Matrix_scalar_multiplication | ✓ | 37.719 | 37.7329 | 0.9996× |  |
| 4_Matrix_vector_multiplication_ | ✓ | 36.0801 | 36.1139 | 0.9991× |  |
| 91_cumsum_reverse | ✓ | 116.3295 | 116.4421 | 0.999× |  |
| 26_GELU_ | ✓ | 56.411 | 56.4973 | 0.9985× |  |
| 34_InstanceNorm | ✓ | 107.0981 | 107.3347 | 0.9978× |  |
| 99_TripletMarginLoss | ✓ | 56.9004 | 57.0947 | 0.9966× |  |
| 98_KLDivLoss | ✓ | 52.8702 | 53.0658 | 0.9963× |  |
| 53_Min_reduction_over_a_dimension | ✓ | 46.1198 | 46.3952 | 0.9941× |  |
| 43_Max_Pooling_3D | ✓ | 26.1201 | 26.3412 | 0.9916× |  |
| 16_Matmul_with_transposed_A | ✓ | 3.3582 | 3.3909 | 0.9904× |  |
| 29_Softplus | ✓ | 56.6395 | 57.2601 | 0.9892× |  |
| 1_Square_matrix_multiplication_ | ✓ | 3.5227 | 3.5722 | 0.9861× |  |
| 21_Sigmoid | ✓ | 56.5279 | 57.471 | 0.9836× |  |
| 9_Tall_skinny_matrix_multiplication_ | ✓ | 21.7372 | 22.2237 | 0.9781× |  |
| 52_Argmin_over_a_dimension | ✓ | 46.3307 | 47.8362 | 0.9685× |  |
| 2_Standard_matrix_multiplication_ | ✓ | 3.921 | 4.1028 | 0.9557× |  |
| 39_L2Norm_ | ✓ | 118.4499 | 138.1992 | 0.8571× |  |
| 33_BatchNorm | ✓ | 61.6878 | 95.4298 | 0.6464× |  |
| 96_HuberLoss | ✓ | 75.6606 | 117.582 | 0.6435× |  |
| 37_FrobeniusNorm_ | ✓ | 100.7255 | 166.864 | 0.6036× |  |
| 44_Average_Pooling_1D | ✓ | 22.8156 | 39.1115 | 0.5833× |  |
| 12_Matmul_with_diagonal_matrices_ | ✓ | 0.6344 | 1.2404 | 0.5115× |  |
| 27_SELU_ | ✓ | 56.6589 | 116.1211 | 0.4879× |  |
| 3_Batched_matrix_multiplication | ✓ | 9.1828 | 21.581 | 0.4255× |  |
| 100_HingeLoss | ✗ | — | — | 0.0× | timeout/crash rc=1: s/module.py", line 399, in _forward_unim |
| 14_Matmul_for_upper_triangular_matrices | ✗ | — | — | 0.0× | timeout/crash rc=1: gular_matrices.py", line 15, in forward
 |
| 15_Matmul_for_lower_triangular_matrices | ✗ | — | — | 0.0× | timeout/crash rc=1: 
triton.runtime.errors.OutOfResources: o |
| 32_HardTanh | ✗ | — | — | 0.0× | timeout/crash rc=1: range(0, BLOCK_SIZE)
    mask = offsets  |
| 35_GroupNorm_ | ✗ | — | — | 0.0× | timeout/crash rc=1: s/35_GroupNorm_.py", line 18, in forward |
| 40_LayerNorm | ✗ | — | — | 0.0× | timeout/crash rc=1: in forward
    _ln_partial_reduce[grid1] |
| 42_Max_Pooling_2D | ✗ | — | — | 0.0× | no candidate generated |
| 46_Average_Pooling_3D | ✗ | — | — | 0.0× | timeout/crash rc=1: s/module.py", line 399, in _forward_unim |
| 47_Sum_reduction_over_a_dimension | ✗ | — | — | 0.0× | no candidate generated |
| 49_Max_reduction_over_a_dimension | ✗ | — | — | 0.0× | no candidate generated |
| 50_conv_standard_2D__square_input__square_kernel | ✗ | — | — | 0.0× |  |
| 51_Argmax_over_a_dimension | ✗ | — | — | 0.0× | timeout/crash rc=1: ernel[grid](x, out, B, I, J, x.stride(0) |
| 54_conv_standard_3D__square_input__square_kernel | ✗ | — | — | 0.0× |  |
| 55_conv_standard_2D__asymmetric_input__square_kernel | ✗ | — | — | 0.0× |  |
| 56_conv_standard_2D__asymmetric_input__asymmetric_kernel | ✗ | — | — | 0.0× |  |
| 57_conv_transposed_2D__square_input__square_kernel | ✗ | — | — | 0.0× | timeout/crash rc=1: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ |
| 58_conv_transposed_3D__asymmetric_input__asymmetric_kernel | ✗ | — | — | 0.0× |  |
| 59_conv_standard_3D__asymmetric_input__square_kernel | ✗ | — | — | 0.0× |  |
| 60_conv_standard_3D__square_input__asymmetric_kernel | ✗ | — | — | 0.0× |  |
| 61_conv_transposed_3D__square_input__square_kernel | ✗ | — | — | 0.0× |  |
| 62_conv_standard_2D__square_input__asymmetric_kernel | ✗ | — | — | 0.0× | timeout/crash rc=1: "/workspace/candidates/62_conv_standard_ |
| 63_conv_standard_2D__square_input__square_kernel | ✗ | — | — | 0.0× | timeout/crash rc=1: ile "/workspace/candidates/63_conv_stand |
| 64_conv_transposed_1D | ✗ | — | — | 0.0× | timeout/crash rc=1:                                          |
| 65_conv_transposed_2D__square_input__asymmetric_kernel | ✗ | — | — | 0.0× |  |
| 66_conv_standard_3D__asymmetric_input__asymmetric_kernel | ✗ | — | — | 0.0× |  |
| 67_conv_standard_1D | ✗ | — | — | 0.0× |  |
| 68_conv_transposed_3D__square_input__asymmetric_kernel | ✗ | — | — | 0.0× |  |
| 69_conv_transposed_2D__asymmetric_input__asymmetric_kernel | ✗ | — | — | 0.0× | timeout/crash rc=1:                         ^^^^^^^^^^^^^^^^ |
| 70_conv_transposed_3D__asymmetric_input__square_kernel | ✗ | — | — | 0.0× |  |
| 71_conv_transposed_2D__asymmetric_input__square_kernel | ✗ | — | — | 0.0× |  |
| 72_conv_transposed_3D_asymmetric_input_asymmetric_kernel___strided_padded_grouped_ | ✗ | — | — | 0.0× | timeout/crash rc=1: D_asymmetric_input_asymmetric_kernel___s |
| 73_conv_transposed_3D_asymmetric_input_square_kernel__strided_padded__grouped | ✗ | — | — | 0.0× |  |
| 74_conv_transposed_1D_dilated | ✗ | — | — | 0.0× |  |
| 75_conv_transposed_2D_asymmetric_input_asymmetric_kernel_strided__grouped____padded____dilated__ | ✗ | — | — | 0.0× |  |
| 76_conv_standard_1D_dilated_strided__ | ✗ | — | — | 0.0× | no candidate generated |
| 77_conv_transposed_3D_square_input_square_kernel___padded____dilated____strided__ | ✗ | — | — | 0.0× |  |
| 78_conv_transposed_2D_asymmetric_input_asymmetric_kernel___padded__ | ✗ | — | — | 0.0× |  |
| 79_conv_transposed_1D_asymmetric_input_square_kernel___padded____strided____dilated__ | ✗ | — | — | 0.0× |  |
| 7_Matmul_with_small_K_dimension_ | ✗ | — | — | 0.0× | timeout/crash rc=1: 
triton.runtime.errors.OutOfResources: o |
| 80_conv_standard_2D_square_input_asymmetric_kernel___dilated____padded__ | ✗ | — | — | 0.0× |  |
| 81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__ | ✗ | — | — | 0.0× |  |
| 82_conv_depthwise_2D_square_input_square_kernel | ✗ | — | — | 0.0× |  |
| 83_conv_depthwise_2D_square_input_asymmetric_kernel | ✗ | — | — | 0.0× | timeout/crash rc=1: , self.conv2d.weight, self.conv2d.bias,  |
| 84_conv_depthwise_2D_asymmetric_input_square_kernel | ✗ | — | — | 0.0× | timeout/crash rc=1:  "/workspace/candidates/84_conv_depthwis |
| 85_conv_depthwise_2D_asymmetric_input_asymmetric_kernel | ✗ | — | — | 0.0× | timeout/crash rc=1: orkspace/candidates/85_conv_depthwise_2D |
| 86_conv_depthwise_separable_2D | ✗ | — | — | 0.0× |  |
| 87_conv_pointwise_2D | ✗ | — | — | 0.0× | no candidate generated |
