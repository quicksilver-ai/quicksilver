const int d = int(thread_position_in_threadgroup.x);
const int kh = int(threadgroup_position_in_grid.y);
const int m = int(threadgroup_position_in_grid.z);
const int write_start = meta[0];
const int p_rows = meta[1];
const int cap = meta[2];
if (d >= D || kh >= 2 * HKV || m >= p_rows) return;
const int kv_idx = kh / HKV;
const int h = kh - kv_idx * HKV;
int dst_pos = write_start + m;
if (dst_pos >= cap) dst_pos -= cap;
if (dst_pos >= 0 && dst_pos < cap) {
  const size_t src_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(p_rows) + size_t(m)) * size_t(D) + size_t(d);
  const size_t dst_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(cap) + size_t(dst_pos)) * size_t(D) + size_t(d);
  ((device T*)kv_buf)[dst_off] = kv_in[src_off];
}
if (m == 0 && kh == 0 && d == 0) {
  dep_out[0] = int(uint(dep_in[0]) + 1u);
}
