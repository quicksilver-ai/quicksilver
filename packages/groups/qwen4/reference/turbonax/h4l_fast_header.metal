constant float HINT4_LUT_G16_F32[256] = {
  -36.0f, -27.0f, -21.0f, -16.0f, -12.0f,  -9.0f,  -5.0f,  -2.0f,   2.0f,   5.0f,   9.0f,  12.0f,  16.0f,  21.0f,  27.0f,  36.0f,
  -42.0f, -32.0f, -25.0f, -19.0f, -14.0f, -10.0f,  -6.0f,  -2.0f,   2.0f,   6.0f,  10.0f,  14.0f,  19.0f,  25.0f,  32.0f,  42.0f,
  -48.0f, -36.0f, -28.0f, -22.0f, -16.0f, -11.0f,  -7.0f,  -2.0f,   2.0f,   7.0f,  11.0f,  16.0f,  22.0f,  28.0f,  36.0f,  48.0f,
  -54.0f, -41.0f, -32.0f, -25.0f, -19.0f, -13.0f,  -8.0f,  -3.0f,   3.0f,   8.0f,  13.0f,  19.0f,  25.0f,  32.0f,  41.0f,  54.0f,
  -60.0f, -45.0f, -35.0f, -28.0f, -21.0f, -14.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  14.0f,  21.0f,  28.0f,  35.0f,  45.0f,  60.0f,
  -66.0f, -50.0f, -39.0f, -30.0f, -23.0f, -16.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  16.0f,  23.0f,  30.0f,  39.0f,  50.0f,  66.0f,
  -72.0f, -55.0f, -43.0f, -33.0f, -25.0f, -17.0f, -10.0f,  -3.0f,   3.0f,  10.0f,  17.0f,  25.0f,  33.0f,  43.0f,  55.0f,  72.0f,
  -78.0f, -59.0f, -46.0f, -36.0f, -27.0f, -19.0f, -11.0f,  -4.0f,   4.0f,  11.0f,  19.0f,  27.0f,  36.0f,  46.0f,  59.0f,  78.0f,
  -83.0f, -64.0f, -50.0f, -39.0f, -29.0f, -20.0f, -12.0f,  -4.0f,   4.0f,  12.0f,  20.0f,  29.0f,  39.0f,  50.0f,  64.0f,  83.0f,
  -90.0f, -68.0f, -54.0f, -42.0f, -31.0f, -22.0f, -13.0f,  -4.0f,   4.0f,  13.0f,  22.0f,  31.0f,  42.0f,  54.0f,  68.0f,  90.0f,
 -100.0f, -71.0f, -57.0f, -44.0f, -33.0f, -23.0f, -14.0f,  -5.0f,   5.0f,  14.0f,  23.0f,  33.0f,  44.0f,  57.0f,  71.0f, 100.0f,
  -94.0f, -78.0f, -61.0f, -47.0f, -35.0f, -25.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  25.0f,  35.0f,  47.0f,  61.0f,  78.0f,  94.0f,
 -110.0f, -76.0f, -64.0f, -50.0f, -37.0f, -26.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  26.0f,  37.0f,  50.0f,  64.0f,  76.0f, 110.0f,
 -104.0f, -84.0f, -68.0f, -53.0f, -40.0f, -28.0f, -16.0f,  -5.0f,   5.0f,  16.0f,  28.0f,  40.0f,  53.0f,  68.0f,  84.0f, 104.0f,
 -117.0f, -88.0f, -73.0f, -56.0f, -42.0f, -29.0f, -17.0f,  -6.0f,   6.0f,  17.0f,  29.0f,  42.0f,  56.0f,  73.0f,  88.0f, 117.0f,
 -127.0f, -91.0f, -75.0f, -58.0f, -44.0f, -31.0f, -18.0f,  -6.0f,   6.0f,  18.0f,  31.0f,  44.0f,  58.0f,  75.0f,  91.0f, 127.0f
};

template <typename XT_T>
inline float h4_dot16_const_f32_dev(uint2 pw, uint m4, const device XT_T* xp) {
  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
  const uint w0 = pw.x;
  const uint w1 = pw.y;
  float d0, d1;
  if constexpr (sizeof(XT_T) == 2) {
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
  } else {
    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), float4(xf[0]))
       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), float4(xf[1]));
    d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), float4(xf[2]))
       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), float4(xf[3]));
  }
  return d0 + d1;
}

template <typename XT_T>
inline float h4_dot16_const_f32_tg(uint2 pw, uint m4, const threadgroup XT_T* xp) {
  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
  const uint w0 = pw.x;
  const uint w1 = pw.y;
  float d0, d1;
  if constexpr (sizeof(XT_T) == 2) {
    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
  } else {
    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), float4(xf[0]))
       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), float4(xf[1]));
    d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), float4(xf[2]))
       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), float4(xf[3]));
  }
  return d0 + d1;
}

template <typename XT_T>
inline float h4_dot16_i8_dev(uint4 wq, const device XT_T* xp) {
  const float4 w0 = float4(as_type<char4>(wq.x));
  const float4 w1 = float4(as_type<char4>(wq.y));
  const float4 w2 = float4(as_type<char4>(wq.z));
  const float4 w3 = float4(as_type<char4>(wq.w));
  if constexpr (sizeof(XT_T) == 2) {
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    return (metal::dot(w0, float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
          + metal::dot(w1, float4(as_type<metal::vec<XT_T, 4>>(u0.zw))))
         + (metal::dot(w2, float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
          + metal::dot(w3, float4(as_type<metal::vec<XT_T, 4>>(u1.zw))));
  } else {
    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    return (metal::dot(w0, float4(xf[0])) + metal::dot(w1, float4(xf[1])))
         + (metal::dot(w2, float4(xf[2])) + metal::dot(w3, float4(xf[3])));
  }
}

template <typename XT_T>
inline float h4_dot16_i8_tg(uint4 wq, const threadgroup XT_T* xp) {
  const float4 w0 = float4(as_type<char4>(wq.x));
  const float4 w1 = float4(as_type<char4>(wq.y));
  const float4 w2 = float4(as_type<char4>(wq.z));
  const float4 w3 = float4(as_type<char4>(wq.w));
  if constexpr (sizeof(XT_T) == 2) {
    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    return (metal::dot(w0, float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
          + metal::dot(w1, float4(as_type<metal::vec<XT_T, 4>>(u0.zw))))
         + (metal::dot(w2, float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
          + metal::dot(w3, float4(as_type<metal::vec<XT_T, 4>>(u1.zw))));
  } else {
    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    return (metal::dot(w0, float4(xf[0])) + metal::dot(w1, float4(xf[1])))
         + (metal::dot(w2, float4(xf[2])) + metal::dot(w3, float4(xf[3])));
  }
}

template <typename XT_T>
inline void h4_load_x16_dev(const device XT_T* xp, thread float4& x0, thread float4& x1, thread float4& x2, thread float4& x3) {
  if constexpr (sizeof(XT_T) == 2) {
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
  } else {
    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    x0 = float4(xf[0]);
    x1 = float4(xf[1]);
    x2 = float4(xf[2]);
    x3 = float4(xf[3]);
  }
}

template <typename XT_T>
inline void h4_load_x16_tg(const threadgroup XT_T* xp, thread float4& x0, thread float4& x1, thread float4& x2, thread float4& x3) {
  if constexpr (sizeof(XT_T) == 2) {
    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
  } else {
    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    x0 = float4(xf[0]);
    x1 = float4(xf[1]);
    x2 = float4(xf[2]);
    x3 = float4(xf[3]);
  }
}

inline float h4_dot16_const_f32_regs(uint2 pw, uint m4, float4 x0, float4 x1, float4 x2, float4 x3) {
  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
  const uint w0 = pw.x;
  const uint w1 = pw.y;
  const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
                 + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
  const float d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
                 + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
  return d0 + d1;
}

inline void h4_decode16_const_f32(uint2 pw, uint m4, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3) {
  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
  const uint u0 = pw.x;
  const uint u1 = pw.y;
  w0 = float4(row[u0 & 0xFu], row[(u0 >> 4) & 0xFu], row[(u0 >> 8) & 0xFu], row[(u0 >> 12) & 0xFu]);
  w1 = float4(row[(u0 >> 16) & 0xFu], row[(u0 >> 20) & 0xFu], row[(u0 >> 24) & 0xFu], row[u0 >> 28]);
  w2 = float4(row[u1 & 0xFu], row[(u1 >> 4) & 0xFu], row[(u1 >> 8) & 0xFu], row[(u1 >> 12) & 0xFu]);
  w3 = float4(row[(u1 >> 16) & 0xFu], row[(u1 >> 20) & 0xFu], row[(u1 >> 24) & 0xFu], row[u1 >> 28]);
}

inline float h4_dot16_wregs_f32(float4 w0, float4 w1, float4 w2, float4 w3, float4 x0, float4 x1, float4 x2, float4 x3) {
  const float d0 = metal::dot(w0, x0) + metal::dot(w1, x1);
  const float d1 = metal::dot(w2, x2) + metal::dot(w3, x3);
  return d0 + d1;
}

template <typename XT_T>
inline void h4_load_x8_dev(const device XT_T* xp, thread float4& x0, thread float4& x1) {
  if constexpr (sizeof(XT_T) == 2) {
    const uint4 u0 = *(const device uint4*)xp;
    x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
  } else {
    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    x0 = float4(xf[0]);
    x1 = float4(xf[1]);
  }
}

inline void h4_decode8_const_f32(uint w_u32, uint m4, thread float4& w0, thread float4& w1) {
  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
  w0 = float4(row[w_u32 & 0xFu], row[(w_u32 >> 4) & 0xFu], row[(w_u32 >> 8) & 0xFu], row[(w_u32 >> 12) & 0xFu]);
  w1 = float4(row[(w_u32 >> 16) & 0xFu], row[(w_u32 >> 20) & 0xFu], row[(w_u32 >> 24) & 0xFu], row[w_u32 >> 28]);
}

inline float h4_dot8_wregs_f32(float4 w0, float4 w1, float4 x0, float4 x1) {
  return metal::dot(w0, x0) + metal::dot(w1, x1);
}

template <typename XT_T>
inline float h4_dot16_i8_lowreg_dev(uint4 wq, const device XT_T* xp) {
  float d = 0.0f;
  if constexpr (sizeof(XT_T) == 2) {
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    d = metal::dot(float4(as_type<char4>(wq.x)), float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
      + metal::dot(float4(as_type<char4>(wq.y)), float4(as_type<metal::vec<XT_T, 4>>(u0.zw)));
    const uint4 u1 = xu[1];
    d += metal::dot(float4(as_type<char4>(wq.z)), float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
       + metal::dot(float4(as_type<char4>(wq.w)), float4(as_type<metal::vec<XT_T, 4>>(u1.zw)));
  } else {
    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    d = metal::dot(float4(as_type<char4>(wq.x)), float4(xf[0]))
      + metal::dot(float4(as_type<char4>(wq.y)), float4(xf[1]));
    d += metal::dot(float4(as_type<char4>(wq.z)), float4(xf[2]))
       + metal::dot(float4(as_type<char4>(wq.w)), float4(xf[3]));
  }
  return d;
}

template <typename XT_T>
inline float h4_dot16_i8_lowreg_tg(uint4 wq, const threadgroup XT_T* xp) {
  float d = 0.0f;
  if constexpr (sizeof(XT_T) == 2) {
    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    const uint4 u0 = xu[0];
    d = metal::dot(float4(as_type<char4>(wq.x)), float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
      + metal::dot(float4(as_type<char4>(wq.y)), float4(as_type<metal::vec<XT_T, 4>>(u0.zw)));
    const uint4 u1 = xu[1];
    d += metal::dot(float4(as_type<char4>(wq.z)), float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
       + metal::dot(float4(as_type<char4>(wq.w)), float4(as_type<metal::vec<XT_T, 4>>(u1.zw)));
  } else {
    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    d = metal::dot(float4(as_type<char4>(wq.x)), float4(xf[0]))
      + metal::dot(float4(as_type<char4>(wq.y)), float4(xf[1]));
    d += metal::dot(float4(as_type<char4>(wq.z)), float4(xf[2]))
       + metal::dot(float4(as_type<char4>(wq.w)), float4(xf[3]));
  }
  return d;
}

template <typename XT_T>
inline void h4_dot16_i8_2row_lowreg_dev(uint4 wq0, uint4 wq1, const device XT_T* xp, thread float& d0, thread float& d1) {
  if constexpr (sizeof(XT_T) == 2) {
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
    d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
    const uint4 u1 = xu[1];
    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
    d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
  } else {
    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    const float4 x0 = float4(xf[0]);
    const float4 x1 = float4(xf[1]);
    d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
    d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
    const float4 x2 = float4(xf[2]);
    const float4 x3 = float4(xf[3]);
    d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
    d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
  }
}

template <typename XT_T>
inline void h4_dot16_i8_2row_lowreg_tg(uint4 wq0, uint4 wq1, const threadgroup XT_T* xp, thread float& d0, thread float& d1) {
  if constexpr (sizeof(XT_T) == 2) {
    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    const uint4 u0 = xu[0];
    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
    d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
    const uint4 u1 = xu[1];
    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
    d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
  } else {
    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    const float4 x0 = float4(xf[0]);
    const float4 x1 = float4(xf[1]);
    d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
    d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
    const float4 x2 = float4(xf[2]);
    const float4 x3 = float4(xf[3]);
    d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
    d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
  }
}

inline half h4_lut_sym32_f16(uint nib, uint pos_lo, uint pos_hi) {
  const bool is_pos = (nib & 8u) != 0u;
  const uint idx = is_pos ? nib : ~nib;
  const uint w = ((idx & 4u) != 0u) ? pos_hi : pos_lo;
  const half mag = half((w >> ((idx & 3u) << 3)) & 0xFFu);
  return is_pos ? mag : -mag;
}

inline half4 h4_decode4_sym32_h4(uint w16, uint pos_lo, uint pos_hi) {
  return half4(
      h4_lut_sym32_f16(w16 & 0xFu, pos_lo, pos_hi),
      h4_lut_sym32_f16((w16 >> 4) & 0xFu, pos_lo, pos_hi),
      h4_lut_sym32_f16((w16 >> 8) & 0xFu, pos_lo, pos_hi),
      h4_lut_sym32_f16((w16 >> 12) & 0xFu, pos_lo, pos_hi));
}

inline void h4_decode16_sym32_h4(
    uint2 pw, uint pos_lo, uint pos_hi,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3) {
  const uint a = pw.x;
  const uint b = pw.y;
  w0 = h4_decode4_sym32_h4(a, pos_lo, pos_hi);
  w1 = h4_decode4_sym32_h4(a >> 16, pos_lo, pos_hi);
  w2 = h4_decode4_sym32_h4(b, pos_lo, pos_hi);
  w3 = h4_decode4_sym32_h4(b >> 16, pos_lo, pos_hi);
}

template <typename XT_T>
inline float h4_dot16_h4_dev(half4 w0, half4 w1, half4 w2, half4 w3, const device XT_T* xp) {
  if constexpr (sizeof(XT_T) == 2) {
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    return (metal::dot(float4(w0), float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
          + metal::dot(float4(w1), float4(as_type<metal::vec<XT_T, 4>>(u0.zw))))
         + (metal::dot(float4(w2), float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
          + metal::dot(float4(w3), float4(as_type<metal::vec<XT_T, 4>>(u1.zw))));
  } else {
    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    return (metal::dot(float4(w0), float4(xf[0])) + metal::dot(float4(w1), float4(xf[1])))
         + (metal::dot(float4(w2), float4(xf[2])) + metal::dot(float4(w3), float4(xf[3])));
  }
}

template <typename XT_T>
inline void h4_dot16_h4_2row_dev(
    half4 w00, half4 w01, half4 w02, half4 w03,
    half4 w10, half4 w11, half4 w12, half4 w13,
    const device XT_T* xp, thread float& d0, thread float& d1) {
  if constexpr (sizeof(XT_T) == 2) {
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    d0 = metal::dot(float4(w00), x0) + metal::dot(float4(w01), x1);
    d1 = metal::dot(float4(w10), x0) + metal::dot(float4(w11), x1);
    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    d0 += metal::dot(float4(w02), x2) + metal::dot(float4(w03), x3);
    d1 += metal::dot(float4(w12), x2) + metal::dot(float4(w13), x3);
  } else {
    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    const float4 x0 = float4(xf[0]);
    const float4 x1 = float4(xf[1]);
    const float4 x2 = float4(xf[2]);
    const float4 x3 = float4(xf[3]);
    d0 = (metal::dot(float4(w00), x0) + metal::dot(float4(w01), x1))
       + (metal::dot(float4(w02), x2) + metal::dot(float4(w03), x3));
    d1 = (metal::dot(float4(w10), x0) + metal::dot(float4(w11), x1))
       + (metal::dot(float4(w12), x2) + metal::dot(float4(w13), x3));
  }
}

