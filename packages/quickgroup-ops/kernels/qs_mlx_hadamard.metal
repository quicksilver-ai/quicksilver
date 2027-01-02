// Copyright © 2024 Apple Inc.
// MLX v0.33.0 kernels/hadamard.h (MIT), verbatim from packages/mlx_stock_metal (#1369).
// MLX generates this unit's source at run time, one library per transform size
// (backend/metal/hadamard.cpp). Every size it accepts is a finite set of templates, so all of them
// are instantiated here and built with the library:
//   hadamard_n_<type>_<N>_<radix>_<stride>        its n2 stage (stride 1) and n1 stage (stride n2)
//   hadamard_m_<type>_<N>_<M>_<read width>        its m stage
#include "mlx/backend/metal/kernels/utils.h"

// The text gen_hadamard_codelet(m) makes for m = 12, 20 and 28. MLX has one m per library; the
// overloads on the array size let one library hold the three.
METAL_FUNC void hadamard_radix_m(thread float (&x)[12]) {
  float tmp[12];
  tmp[0] =  + x[0] - x[1] + x[2] + x[3] + x[4] + x[5] + x[6] + x[7] + x[8] + x[9] + x[10] + x[11];
  tmp[1] =  - x[0] - x[1] + x[2] - x[3] + x[4] - x[5] + x[6] - x[7] + x[8] - x[9] + x[10] - x[11];
  tmp[2] =  + x[0] + x[1] + x[2] - x[3] + x[4] + x[5] - x[6] - x[7] - x[8] - x[9] + x[10] + x[11];
  tmp[3] =  + x[0] - x[1] - x[2] - x[3] + x[4] - x[5] - x[6] + x[7] - x[8] + x[9] + x[10] - x[11];
  tmp[4] =  + x[0] + x[1] + x[2] + x[3] + x[4] - x[5] + x[6] + x[7] - x[8] - x[9] - x[10] - x[11];
  tmp[5] =  + x[0] - x[1] + x[2] - x[3] - x[4] - x[5] + x[6] - x[7] - x[8] + x[9] - x[10] + x[11];
  tmp[6] =  + x[0] + x[1] - x[2] - x[3] + x[4] + x[5] + x[6] - x[7] + x[8] + x[9] - x[10] - x[11];
  tmp[7] =  + x[0] - x[1] - x[2] + x[3] + x[4] - x[5] - x[6] - x[7] + x[8] - x[9] - x[10] + x[11];
  tmp[8] =  + x[0] + x[1] - x[2] - x[3] - x[4] - x[5] + x[6] + x[7] + x[8] - x[9] + x[10] + x[11];
  tmp[9] =  + x[0] - x[1] - x[2] + x[3] - x[4] + x[5] + x[6] - x[7] - x[8] - x[9] + x[10] - x[11];
  tmp[10] =  + x[0] + x[1] + x[2] + x[3] - x[4] - x[5] - x[6] - x[7] + x[8] + x[9] + x[10] - x[11];
  tmp[11] =  + x[0] - x[1] + x[2] - x[3] - x[4] + x[5] - x[6] + x[7] + x[8] - x[9] - x[10] - x[11];
  for (int i = 0; i < 12; i++) { x[i] = tmp[i]; }
}
METAL_FUNC void hadamard_radix_m(thread float (&x)[20]) {
  float tmp[20];
  tmp[0] =  + x[0] - x[1] - x[2] - x[3] - x[4] + x[5] - x[6] - x[7] - x[8] - x[9] + x[10] + x[11] - x[12] - x[13] + x[14] + x[15] - x[16] + x[17] + x[18] - x[19];
  tmp[1] =  - x[0] + x[1] - x[2] - x[3] - x[4] - x[5] + x[6] - x[7] - x[8] - x[9] + x[10] + x[11] + x[12] - x[13] - x[14] - x[15] + x[16] - x[17] + x[18] + x[19];
  tmp[2] =  - x[0] - x[1] + x[2] - x[3] - x[4] - x[5] - x[6] + x[7] - x[8] - x[9] - x[10] + x[11] + x[12] + x[13] - x[14] + x[15] - x[16] + x[17] - x[18] + x[19];
  tmp[3] =  - x[0] - x[1] - x[2] + x[3] - x[4] - x[5] - x[6] - x[7] + x[8] - x[9] - x[10] - x[11] + x[12] + x[13] + x[14] + x[15] + x[16] - x[17] + x[18] - x[19];
  tmp[4] =  - x[0] - x[1] - x[2] - x[3] + x[4] - x[5] - x[6] - x[7] - x[8] + x[9] + x[10] - x[11] - x[12] + x[13] + x[14] - x[15] + x[16] + x[17] - x[18] + x[19];
  tmp[5] =  - x[0] + x[1] + x[2] + x[3] + x[4] + x[5] - x[6] - x[7] - x[8] - x[9] - x[10] + x[11] - x[12] - x[13] + x[14] + x[15] + x[16] - x[17] - x[18] + x[19];
  tmp[6] =  + x[0] - x[1] + x[2] + x[3] + x[4] - x[5] + x[6] - x[7] - x[8] - x[9] + x[10] - x[11] + x[12] - x[13] - x[14] + x[15] + x[16] + x[17] - x[18] - x[19];
  tmp[7] =  + x[0] + x[1] - x[2] + x[3] + x[4] - x[5] - x[6] + x[7] - x[8] - x[9] - x[10] + x[11] - x[12] + x[13] - x[14] - x[15] + x[16] + x[17] + x[18] - x[19];
  tmp[8] =  + x[0] + x[1] + x[2] - x[3] + x[4] - x[5] - x[6] - x[7] + x[8] - x[9] - x[10] - x[11] + x[12] - x[13] + x[14] - x[15] - x[16] + x[17] + x[18] + x[19];
  tmp[9] =  + x[0] + x[1] + x[2] + x[3] - x[4] - x[5] - x[6] - x[7] - x[8] + x[9] + x[10] - x[11] - x[12] + x[13] - x[14] + x[15] - x[16] - x[17] + x[18] + x[19];
  tmp[10] =  - x[0] - x[1] + x[2] + x[3] - x[4] + x[5] - x[6] + x[7] + x[8] - x[9] + x[10] - x[11] - x[12] - x[13] - x[14] - x[15] + x[16] + x[17] + x[18] + x[19];
  tmp[11] =  - x[0] - x[1] - x[2] + x[3] + x[4] - x[5] + x[6] - x[7] + x[8] + x[9] - x[10] + x[11] - x[12] - x[13] - x[14] + x[15] - x[16] + x[17] + x[18] + x[19];
  tmp[12] =  + x[0] - x[1] - x[2] - x[3] + x[4] + x[5] - x[6] + x[7] - x[8] + x[9] - x[10] - x[11] + x[12] - x[13] - x[14] + x[15] + x[16] - x[17] + x[18] + x[19];
  tmp[13] =  + x[0] + x[1] - x[2] - x[3] - x[4] + x[5] + x[6] - x[7] + x[8] - x[9] - x[10] - x[11] - x[12] + x[13] - x[14] + x[15] + x[16] + x[17] - x[18] + x[19];
  tmp[14] =  - x[0] + x[1] + x[2] - x[3] - x[4] - x[5] + x[6] + x[7] - x[8] + x[9] - x[10] - x[11] - x[12] - x[13] + x[14] + x[15] + x[16] + x[17] + x[18] - x[19];
  tmp[15] =  - x[0] + x[1] - x[2] - x[3] + x[4] - x[5] - x[6] + x[7] + x[8] - x[9] + x[10] - x[11] - x[12] - x[13] - x[14] + x[15] - x[16] - x[17] - x[18] - x[19];
  tmp[16] =  + x[0] - x[1] + x[2] - x[3] - x[4] - x[5] - x[6] - x[7] + x[8] + x[9] - x[10] + x[11] - x[12] - x[13] - x[14] - x[15] + x[16] - x[17] - x[18] - x[19];
  tmp[17] =  - x[0] + x[1] - x[2] + x[3] - x[4] + x[5] - x[6] - x[7] - x[8] + x[9] - x[10] - x[11] + x[12] - x[13] - x[14] - x[15] - x[16] + x[17] - x[18] - x[19];
  tmp[18] =  - x[0] - x[1] + x[2] - x[3] + x[4] + x[5] + x[6] - x[7] - x[8] - x[9] - x[10] - x[11] - x[12] + x[13] - x[14] - x[15] - x[16] - x[17] + x[18] - x[19];
  tmp[19] =  + x[0] - x[1] - x[2] + x[3] - x[4] - x[5] + x[6] + x[7] - x[8] - x[9] - x[10] - x[11] - x[12] - x[13] + x[14] - x[15] - x[16] - x[17] - x[18] + x[19];
  for (int i = 0; i < 20; i++) { x[i] = tmp[i]; }
}
METAL_FUNC void hadamard_radix_m(thread float (&x)[28]) {
  float tmp[28];
  tmp[0] =  + x[0] - x[1] - x[2] - x[3] - x[4] - x[5] - x[6] + x[7] + x[8] - x[9] - x[10] - x[11] - x[12] + x[13] + x[14] - x[15] + x[16] - x[17] - x[18] + x[19] - x[20] + x[21] - x[22] - x[23] + x[24] + x[25] - x[26] - x[27];
  tmp[1] =  - x[0] + x[1] - x[2] - x[3] - x[4] - x[5] - x[6] + x[7] + x[8] + x[9] - x[10] - x[11] - x[12] - x[13] - x[14] + x[15] - x[16] + x[17] - x[18] - x[19] + x[20] - x[21] + x[22] - x[23] - x[24] + x[25] + x[26] - x[27];
  tmp[2] =  - x[0] - x[1] + x[2] - x[3] - x[4] - x[5] - x[6] - x[7] + x[8] + x[9] + x[10] - x[11] - x[12] - x[13] + x[14] - x[15] + x[16] - x[17] + x[18] - x[19] - x[20] - x[21] - x[22] + x[23] - x[24] - x[25] + x[26] + x[27];
  tmp[3] =  - x[0] - x[1] - x[2] + x[3] - x[4] - x[5] - x[6] - x[7] - x[8] + x[9] + x[10] + x[11] - x[12] - x[13] - x[14] + x[15] - x[16] + x[17] - x[18] + x[19] - x[20] + x[21] - x[22] - x[23] + x[24] - x[25] - x[26] + x[27];
  tmp[4] =  - x[0] - x[1] - x[2] - x[3] + x[4] - x[5] - x[6] - x[7] - x[8] - x[9] + x[10] + x[11] + x[12] - x[13] - x[14] - x[15] + x[16] - x[17] + x[18] - x[19] + x[20] + x[21] + x[22] - x[23] - x[24] + x[25] - x[26] - x[27];
  tmp[5] =  - x[0] - x[1] - x[2] - x[3] - x[4] + x[5] - x[6] - x[7] - x[8] - x[9] - x[10] + x[11] + x[12] + x[13] + x[14] - x[15] - x[16] + x[17] - x[18] + x[19] - x[20] - x[21] + x[22] + x[23] - x[24] - x[25] + x[26] - x[27];
  tmp[6] =  - x[0] - x[1] - x[2] - x[3] - x[4] - x[5] + x[6] + x[7] - x[8] - x[9] - x[10] - x[11] + x[12] + x[13] - x[14] + x[15] - x[16] - x[17] + x[18] - x[19] + x[20] - x[21] - x[22] + x[23] + x[24] - x[25] - x[26] + x[27];
  tmp[7] =  - x[0] - x[1] + x[2] + x[3] + x[4] + x[5] - x[6] + x[7] - x[8] - x[9] - x[10] - x[11] - x[12] - x[13] - x[14] + x[15] + x[16] - x[17] - x[18] + x[19] + x[20] + x[21] - x[22] + x[23] - x[24] - x[25] + x[26] - x[27];
  tmp[8] =  - x[0] - x[1] - x[2] + x[3] + x[4] + x[5] + x[6] - x[7] + x[8] - x[9] - x[10] - x[11] - x[12] - x[13] + x[14] - x[15] + x[16] + x[17] - x[18] - x[19] + x[20] - x[21] + x[22] - x[23] + x[24] - x[25] - x[26] + x[27];
  tmp[9] =  + x[0] - x[1] - x[2] - x[3] + x[4] + x[5] + x[6] - x[7] - x[8] + x[9] - x[10] - x[11] - x[12] - x[13] + x[14] + x[15] - x[16] + x[17] + x[18] - x[19] - x[20] + x[21] - x[22] + x[23] - x[24] + x[25] - x[26] - x[27];
  tmp[10] =  + x[0] + x[1] - x[2] - x[3] - x[4] + x[5] + x[6] - x[7] - x[8] - x[9] + x[10] - x[11] - x[12] - x[13] - x[14] + x[15] + x[16] - x[17] + x[18] + x[19] - x[20] - x[21] + x[22] - x[23] + x[24] - x[25] + x[26] - x[27];
  tmp[11] =  + x[0] + x[1] + x[2] - x[3] - x[4] - x[5] + x[6] - x[7] - x[8] - x[9] - x[10] + x[11] - x[12] - x[13] - x[14] - x[15] + x[16] + x[17] - x[18] + x[19] + x[20] - x[21] - x[22] + x[23] - x[24] + x[25] - x[26] + x[27];
  tmp[12] =  + x[0] + x[1] + x[2] + x[3] - x[4] - x[5] - x[6] - x[7] - x[8] - x[9] - x[10] - x[11] + x[12] - x[13] + x[14] - x[15] - x[16] + x[17] + x[18] - x[19] + x[20] + x[21] - x[22] - x[23] + x[24] - x[25] + x[26] - x[27];
  tmp[13] =  - x[0] + x[1] + x[2] + x[3] + x[4] - x[5] - x[6] - x[7] - x[8] - x[9] - x[10] - x[11] - x[12] + x[13] + x[14] + x[15] - x[16] - x[17] + x[18] + x[19] - x[20] - x[21] + x[22] - x[23] - x[24] + x[25] - x[26] + x[27];
  tmp[14] =  - x[0] + x[1] - x[2] + x[3] + x[4] - x[5] + x[6] + x[7] - x[8] - x[9] + x[10] + x[11] - x[12] - x[13] + x[14] - x[15] - x[16] - x[17] - x[18] - x[19] - x[20] - x[21] - x[22] + x[23] + x[24] + x[25] + x[26] - x[27];
  tmp[15] =  + x[0] - x[1] + x[2] - x[3] + x[4] + x[5] - x[6] - x[7] + x[8] - x[9] - x[10] + x[11] + x[12] - x[13] - x[14] + x[15] - x[16] - x[17] - x[18] - x[19] - x[20] - x[21] - x[22] - x[23] + x[24] + x[25] + x[26] + x[27];
  tmp[16] =  - x[0] + x[1] - x[2] + x[3] - x[4] + x[5] + x[6] - x[7] - x[8] + x[9] - x[10] - x[11] + x[12] + x[13] - x[14] - x[15] + x[16] - x[17] - x[18] - x[19] - x[20] + x[21] - x[22] - x[23] - x[24] + x[25] + x[26] + x[27];
  tmp[17] =  + x[0] - x[1] + x[2] - x[3] + x[4] - x[5] + x[6] + x[7] - x[8] - x[9] + x[10] - x[11] - x[12] + x[13] - x[14] - x[15] - x[16] + x[17] - x[18] - x[19] - x[20] + x[21] + x[22] - x[23] - x[24] - x[25] + x[26] + x[27];
  tmp[18] =  + x[0] + x[1] - x[2] + x[3] - x[4] + x[5] - x[6] + x[7] + x[8] - x[9] - x[10] + x[11] - x[12] - x[13] - x[14] - x[15] - x[16] - x[17] + x[18] - x[19] - x[20] + x[21] + x[22] + x[23] - x[24] - x[25] - x[26] + x[27];
  tmp[19] =  - x[0] + x[1] + x[2] - x[3] + x[4] - x[5] + x[6] - x[7] + x[8] + x[9] - x[10] - x[11] + x[12] - x[13] - x[14] - x[15] - x[16] - x[17] - x[18] + x[19] - x[20] + x[21] + x[22] + x[23] + x[24] - x[25] - x[26] - x[27];
  tmp[20] =  + x[0] - x[1] + x[2] + x[3] - x[4] + x[5] - x[6] - x[7] - x[8] + x[9] + x[10] - x[11] - x[12] + x[13] - x[14] - x[15] - x[16] - x[17] - x[18] - x[19] + x[20] - x[21] + x[22] + x[23] + x[24] + x[25] - x[26] - x[27];
  tmp[21] =  - x[0] + x[1] + x[2] - x[3] - x[4] + x[5] + x[6] - x[7] + x[8] - x[9] + x[10] + x[11] - x[12] + x[13] + x[14] + x[15] - x[16] - x[17] - x[18] - x[19] + x[20] + x[21] - x[22] - x[23] - x[24] - x[25] - x[26] - x[27];
  tmp[22] =  + x[0] - x[1] + x[2] + x[3] - x[4] - x[5] + x[6] + x[7] - x[8] + x[9] - x[10] + x[11] + x[12] - x[13] + x[14] + x[15] + x[16] - x[17] - x[18] - x[19] - x[20] - x[21] + x[22] - x[23] - x[24] - x[25] - x[26] - x[27];
  tmp[23] =  + x[0] + x[1] - x[2] + x[3] + x[4] - x[5] - x[6] - x[7] + x[8] - x[9] + x[10] - x[11] + x[12] + x[13] - x[14] + x[15] + x[16] + x[17] - x[18] - x[19] - x[20] - x[21] - x[22] + x[23] - x[24] - x[25] - x[26] - x[27];
  tmp[24] =  - x[0] + x[1] + x[2] - x[3] + x[4] + x[5] - x[6] + x[7] - x[8] + x[9] - x[10] + x[11] - x[12] + x[13] - x[14] - x[15] + x[16] + x[17] + x[18] - x[19] - x[20] - x[21] - x[22] - x[23] + x[24] - x[25] - x[26] - x[27];
  tmp[25] =  - x[0] - x[1] + x[2] + x[3] - x[4] + x[5] + x[6] + x[7] + x[8] - x[9] + x[10] - x[11] + x[12] - x[13] - x[14] - x[15] - x[16] + x[17] + x[18] + x[19] - x[20] - x[21] - x[22] - x[23] - x[24] + x[25] - x[26] - x[27];
  tmp[26] =  + x[0] - x[1] - x[2] + x[3] + x[4] - x[5] + x[6] - x[7] + x[8] + x[9] - x[10] + x[11] - x[12] + x[13] - x[14] - x[15] - x[16] - x[17] + x[18] + x[19] + x[20] - x[21] - x[22] - x[23] - x[24] - x[25] + x[26] - x[27];
  tmp[27] =  + x[0] + x[1] - x[2] - x[3] + x[4] + x[5] - x[6] + x[7] - x[8] + x[9] + x[10] - x[11] + x[12] - x[13] + x[14] - x[15] - x[16] - x[17] - x[18] + x[19] + x[20] - x[21] - x[22] - x[23] - x[24] - x[25] - x[26] + x[27];
  for (int i = 0; i < 28; i++) { x[i] = tmp[i]; }
}

#include "mlx/backend/metal/kernels/hadamard.h"

// clang-format off
#define instantiate_hadamard_n(tname, type, n, radix, stride) \
  instantiate_kernel("hadamard_n_" #tname "_" #n "_" #radix "_" #stride, hadamard_n, type, n, radix, stride)
#define instantiate_hadamard_m(tname, type, n, m, width) \
  instantiate_kernel("hadamard_m_" #tname "_" #n "_" #m "_" #width, hadamard_m, type, n, m, width)

#define instantiate_hadamard(tname, type) \
  instantiate_hadamard_n(tname, type, 2, 2, 1) \
  instantiate_hadamard_n(tname, type, 4, 4, 1) \
  instantiate_hadamard_n(tname, type, 8, 8, 1) \
  instantiate_hadamard_n(tname, type, 16, 16, 1) \
  instantiate_hadamard_n(tname, type, 32, 16, 1) \
  instantiate_hadamard_n(tname, type, 64, 16, 1) \
  instantiate_hadamard_n(tname, type, 128, 16, 1) \
  instantiate_hadamard_n(tname, type, 256, 16, 1) \
  instantiate_hadamard_n(tname, type, 512, 16, 1) \
  instantiate_hadamard_n(tname, type, 1024, 16, 1) \
  instantiate_hadamard_n(tname, type, 2048, 16, 1) \
  instantiate_hadamard_n(tname, type, 4096, 16, 1) \
  instantiate_hadamard_n(tname, type, 8192, 16, 1) \
  instantiate_hadamard_n(tname, type, 128, 16, 128) \
  instantiate_hadamard_n(tname, type, 128, 16, 256) \
  instantiate_hadamard_n(tname, type, 256, 16, 256) \
  instantiate_hadamard_n(tname, type, 256, 16, 512) \
  instantiate_hadamard_n(tname, type, 512, 16, 512) \
  instantiate_hadamard_n(tname, type, 512, 16, 1024) \
  instantiate_hadamard_n(tname, type, 1024, 16, 1024) \
  instantiate_hadamard_n(tname, type, 1024, 16, 2048) \
  instantiate_hadamard_n(tname, type, 2048, 16, 2048) \
  instantiate_hadamard_n(tname, type, 2048, 16, 4096) \
  instantiate_hadamard_n(tname, type, 4096, 16, 4096) \
  instantiate_hadamard_n(tname, type, 4096, 16, 8192) \
  instantiate_hadamard_n(tname, type, 8192, 16, 8192) \
  instantiate_hadamard_m(tname, type, 1, 12, 1) \
  instantiate_hadamard_m(tname, type, 2, 12, 2) \
  instantiate_hadamard_m(tname, type, 4, 12, 4) \
  instantiate_hadamard_m(tname, type, 8, 12, 4) \
  instantiate_hadamard_m(tname, type, 16, 12, 4) \
  instantiate_hadamard_m(tname, type, 32, 12, 4) \
  instantiate_hadamard_m(tname, type, 64, 12, 4) \
  instantiate_hadamard_m(tname, type, 128, 12, 4) \
  instantiate_hadamard_m(tname, type, 256, 12, 4) \
  instantiate_hadamard_m(tname, type, 512, 12, 4) \
  instantiate_hadamard_m(tname, type, 1024, 12, 4) \
  instantiate_hadamard_m(tname, type, 2048, 12, 4) \
  instantiate_hadamard_m(tname, type, 4096, 12, 4) \
  instantiate_hadamard_m(tname, type, 8192, 12, 4) \
  instantiate_hadamard_m(tname, type, 16384, 12, 4) \
  instantiate_hadamard_m(tname, type, 32768, 12, 4) \
  instantiate_hadamard_m(tname, type, 65536, 12, 4) \
  instantiate_hadamard_m(tname, type, 131072, 12, 4) \
  instantiate_hadamard_m(tname, type, 262144, 12, 4) \
  instantiate_hadamard_m(tname, type, 524288, 12, 4) \
  instantiate_hadamard_m(tname, type, 1048576, 12, 4) \
  instantiate_hadamard_m(tname, type, 2097152, 12, 4) \
  instantiate_hadamard_m(tname, type, 4194304, 12, 4) \
  instantiate_hadamard_m(tname, type, 8388608, 12, 4) \
  instantiate_hadamard_m(tname, type, 16777216, 12, 4) \
  instantiate_hadamard_m(tname, type, 33554432, 12, 4) \
  instantiate_hadamard_m(tname, type, 67108864, 12, 4) \
  instantiate_hadamard_m(tname, type, 1, 20, 1) \
  instantiate_hadamard_m(tname, type, 2, 20, 2) \
  instantiate_hadamard_m(tname, type, 4, 20, 4) \
  instantiate_hadamard_m(tname, type, 8, 20, 4) \
  instantiate_hadamard_m(tname, type, 16, 20, 4) \
  instantiate_hadamard_m(tname, type, 32, 20, 4) \
  instantiate_hadamard_m(tname, type, 64, 20, 4) \
  instantiate_hadamard_m(tname, type, 128, 20, 4) \
  instantiate_hadamard_m(tname, type, 256, 20, 4) \
  instantiate_hadamard_m(tname, type, 512, 20, 4) \
  instantiate_hadamard_m(tname, type, 1024, 20, 4) \
  instantiate_hadamard_m(tname, type, 2048, 20, 4) \
  instantiate_hadamard_m(tname, type, 4096, 20, 4) \
  instantiate_hadamard_m(tname, type, 8192, 20, 4) \
  instantiate_hadamard_m(tname, type, 16384, 20, 4) \
  instantiate_hadamard_m(tname, type, 32768, 20, 4) \
  instantiate_hadamard_m(tname, type, 65536, 20, 4) \
  instantiate_hadamard_m(tname, type, 131072, 20, 4) \
  instantiate_hadamard_m(tname, type, 262144, 20, 4) \
  instantiate_hadamard_m(tname, type, 524288, 20, 4) \
  instantiate_hadamard_m(tname, type, 1048576, 20, 4) \
  instantiate_hadamard_m(tname, type, 2097152, 20, 4) \
  instantiate_hadamard_m(tname, type, 4194304, 20, 4) \
  instantiate_hadamard_m(tname, type, 8388608, 20, 4) \
  instantiate_hadamard_m(tname, type, 16777216, 20, 4) \
  instantiate_hadamard_m(tname, type, 33554432, 20, 4) \
  instantiate_hadamard_m(tname, type, 67108864, 20, 4) \
  instantiate_hadamard_m(tname, type, 1, 28, 1) \
  instantiate_hadamard_m(tname, type, 2, 28, 2) \
  instantiate_hadamard_m(tname, type, 4, 28, 2) \
  instantiate_hadamard_m(tname, type, 8, 28, 2) \
  instantiate_hadamard_m(tname, type, 16, 28, 2) \
  instantiate_hadamard_m(tname, type, 32, 28, 2) \
  instantiate_hadamard_m(tname, type, 64, 28, 2) \
  instantiate_hadamard_m(tname, type, 128, 28, 2) \
  instantiate_hadamard_m(tname, type, 256, 28, 2) \
  instantiate_hadamard_m(tname, type, 512, 28, 2) \
  instantiate_hadamard_m(tname, type, 1024, 28, 2) \
  instantiate_hadamard_m(tname, type, 2048, 28, 2) \
  instantiate_hadamard_m(tname, type, 4096, 28, 2) \
  instantiate_hadamard_m(tname, type, 8192, 28, 2) \
  instantiate_hadamard_m(tname, type, 16384, 28, 2) \
  instantiate_hadamard_m(tname, type, 32768, 28, 2) \
  instantiate_hadamard_m(tname, type, 65536, 28, 2) \
  instantiate_hadamard_m(tname, type, 131072, 28, 2) \
  instantiate_hadamard_m(tname, type, 262144, 28, 2) \
  instantiate_hadamard_m(tname, type, 524288, 28, 2) \
  instantiate_hadamard_m(tname, type, 1048576, 28, 2) \
  instantiate_hadamard_m(tname, type, 2097152, 28, 2) \
  instantiate_hadamard_m(tname, type, 4194304, 28, 2) \
  instantiate_hadamard_m(tname, type, 8388608, 28, 2) \
  instantiate_hadamard_m(tname, type, 16777216, 28, 2) \
  instantiate_hadamard_m(tname, type, 33554432, 28, 2) \
  instantiate_hadamard_m(tname, type, 67108864, 28, 2)

instantiate_hadamard(float32, float)
instantiate_hadamard(float16, half)
instantiate_hadamard(bfloat16, bfloat16_t) // clang-format on
