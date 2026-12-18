const int lane = int(thread_position_in_threadgroup.x);
const int t = int(threadgroup_position_in_grid.y);
const int gh = int(threadgroup_position_in_grid.z);
const int B_len = pos_arr_shape[0];
const int total_dim = 2 * HKV * D;
const device T* in_row = kv + size_t(t) * total_dim + size_t(gh) * D;
if (gh >= HKV) {
  const int vh = gh - HKV;
  device T* dst = v_out + (size_t(vh) * B_len + size_t(t)) * D;
  for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
  return;
}
device T* dst = k_out + (size_t(gh) * B_len + size_t(t)) * D;
float ss = 0.0f;
for (int i = lane; i < D; i += 32) {
  const float v = float(in_row[i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = metal::rsqrt(ss / float(D) + fmeta[0]);
const int pos = pos_arr[t];
const float log_theta = fmeta[1];
constexpr int HALF = D / 2;
if (TRAD == 0) {
  for (int i = lane; i < HALF; i += 32) {
    const float a = float(in_row[i]) * inv * float(k_norm[i]);
    const float b = float(in_row[i + HALF]) * inv * float(k_norm[i + HALF]);
    const float freq = metal::exp(-log_theta * (2.0f * float(i) / float(D)));
    const float ang = float(pos) * freq;
    const float ca = metal::cos(ang);
    const float sa = metal::sin(ang);
    dst[i] = T(a * ca - b * sa);
    dst[i + HALF] = T(b * ca + a * sa);
  }
} else {
  for (int p = lane; p < HALF; p += 32) {
    const float a = float(in_row[2 * p]) * inv * float(k_norm[2 * p]);
    const float b = float(in_row[2 * p + 1]) * inv * float(k_norm[2 * p + 1]);
    const float freq = metal::exp(-log_theta * (2.0f * float(p) / float(D)));
    const float ang = float(pos) * freq;
    const float ca = metal::cos(ang);
    const float sa = metal::sin(ang);
    dst[2 * p] = T(a * ca - b * sa);
    dst[2 * p + 1] = T(b * ca + a * sa);
  }
}
