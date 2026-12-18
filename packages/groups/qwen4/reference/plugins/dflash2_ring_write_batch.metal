const int d = int(thread_position_in_threadgroup.x);
const int kh = int(threadgroup_position_in_grid.y);
const int m = int(threadgroup_position_in_grid.z);
const int m_acc = kv_all_shape[2];
if (d >= D || m >= m_acc) return;
const int kv_idx = kh / HKV;
const int h = kh - kv_idx * HKV;
const int dst_row = dst_meta[m * 2 + 0];
const int dst_pos = dst_meta[m * 2 + 1];
if (dst_row >= 0 && dst_pos >= 0 && dst_pos < RING_CAP) {
  const size_t src_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(m_acc) + size_t(m)) * size_t(D) + size_t(d);
  const size_t dst_off = ((((size_t(dst_row) * 2ul + size_t(kv_idx)) * size_t(HKV) + size_t(h)) * size_t(RING_CAP) + size_t(dst_pos)) * size_t(D)) + size_t(d);
  ((device T*)pool_kv)[dst_off] = kv_all[src_off];
}
if (m == 0 && kh == 0 && d == 0) {
  sync_out[0] = dep[0] + 1;
}
