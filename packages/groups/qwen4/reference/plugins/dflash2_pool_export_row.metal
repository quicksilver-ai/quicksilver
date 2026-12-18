const int d = int(thread_position_in_threadgroup.x);
const int kh = int(threadgroup_position_in_grid.y);
const int t = int(threadgroup_position_in_grid.z);
const int src_row = meta[0];
const int src_head = meta[1];
const int src_len = meta[2];
const int ring_cap = meta[3];
if (d >= D || t >= ring_cap) return;
const int kv_idx = kh / HKV;
const int h = kh - kv_idx * HKV;
const size_t dst_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(ring_cap) + size_t(t)) * size_t(D) + size_t(d);
if (t < src_len) {
  const int sp = src_head + t;
  const int src_pos = (sp >= ring_cap) ? (sp - ring_cap) : sp;
  const size_t src_off = ((((size_t(src_row) * 2ul + size_t(kv_idx)) * size_t(HKV) + size_t(h)) * size_t(ring_cap) + size_t(src_pos)) * size_t(D)) + size_t(d);
  out_kv[dst_off] = pool_kv[src_off];
} else {
  out_kv[dst_off] = T(0);
}
if (d == 0x7fffffff) out_kv[0] = T(float(dep[0]));
