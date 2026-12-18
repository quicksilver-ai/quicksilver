const int d = int(thread_position_in_threadgroup.x);
const int kh = int(threadgroup_position_in_grid.y);
const int t = int(threadgroup_position_in_grid.z);
const int dst_row = meta[0];
const int src_head = meta[1];
const int src_len = meta[2];
const int src_cap = meta[3];
const int ring_cap = meta[4];
if (d >= D || t >= src_len) return;
const int kv_idx = kh / HKV;
const int h = kh - kv_idx * HKV;
const int sp = src_head + t;
const int src_pos = (sp >= src_cap) ? (sp - src_cap) : sp;
const size_t src_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(src_cap) + size_t(src_pos)) * size_t(D) + size_t(d);
const size_t dst_off = ((((size_t(dst_row) * 2ul + size_t(kv_idx)) * size_t(HKV) + size_t(h)) * size_t(ring_cap) + size_t(t)) * size_t(D)) + size_t(d);
((device T*)pool_kv)[dst_off] = src_kv[src_off];
if (t == 0 && kh == 0 && d == 0) {
  sync_out[0] = dep[0] + 1;
}
