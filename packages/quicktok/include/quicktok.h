/* SPDX-License-Identifier: Apache-2.0 */
#ifndef QUICKSILVER_QUICKTOK_H
#define QUICKSILVER_QUICKTOK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QT_ABI_VERSION 3u

typedef enum QtStatus {
    QT_OK = 0,
    QT_ERR_INVALID_ARG = 1,
    QT_ERR_INVALID_UTF8 = 2,
    QT_ERR_LOAD_FAILED = 3,
    QT_ERR_ENCODE_FAILED = 4,
    QT_ERR_DECODE_FAILED = 5,
    QT_ERR_NOT_FOUND = 6,
    QT_ERR_PANIC = 7,
    QT_ERR_TEMPLATE_NOT_ALLOWLISTED = 8,
    QT_ERR_TEMPLATE_UNSUPPORTED = 9,
    QT_ERR_TEMPLATE_ERROR = 10,
    QT_ERR_UNSUPPORTED_FEATURE = 11,
    QT_ERR_UNSUPPORTED_CONTENT_PART = 12
} QtStatus;

typedef struct QtInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* tokenizers_version;
    const char* regex_backend;
    const char* minijinja_version;
} QtInfo;

typedef struct QtTokenizer QtTokenizer;
typedef struct QtDecodeStream QtDecodeStream;
typedef struct QtTemplate QtTemplate;

uint32_t qt_abi_version(void);
QtStatus qt_info(QtInfo* out);
size_t qt_last_error(uint8_t* out, size_t cap);

QtStatus qt_tok_open_json(
    const uint8_t* json_bytes,
    size_t json_len,
    QtTokenizer** out_handle
);
void qt_tok_free(QtTokenizer* handle);
uint32_t qt_tok_vocab_size(const QtTokenizer* handle, bool with_added_tokens);

QtStatus qt_tok_encode(
    const QtTokenizer* handle,
    const uint8_t* text,
    size_t text_len,
    bool add_special_tokens,
    bool encode_special_tokens,
    uint32_t** out_ids,
    size_t* out_len
);
void qt_u32_free(uint32_t* ptr_ids, size_t len);
void qt_bytes_free(uint8_t* ptr_bytes, size_t len);

QtStatus qt_tok_decode(
    const QtTokenizer* handle,
    const uint32_t* ids,
    size_t ids_len,
    bool skip_special_tokens,
    uint8_t** out_bytes,
    size_t* out_len
);
QtStatus qt_tok_id_to_token(
    const QtTokenizer* handle,
    uint32_t id,
    uint8_t** out_bytes,
    size_t* out_len
);

QtStatus qt_decode_stream_new(
    const QtTokenizer* handle,
    bool skip_special_tokens,
    QtDecodeStream** out_stream
);
QtStatus qt_decode_stream_step(
    QtDecodeStream* stream,
    uint32_t id,
    const uint8_t** out_ptr,
    size_t* out_len
);
void qt_decode_stream_free(QtDecodeStream* stream);

QtStatus qt_normalize_chat_request(
    const uint8_t* req_json,
    size_t req_len,
    uint8_t** out_bytes,
    size_t* out_len
);

size_t qt_tpl_allowlist_count(void);
QtStatus qt_tpl_allowlist_sha256(size_t index, uint8_t* out_sha256_hex);

bool qt_tpl_is_allowlisted(
    const uint8_t* tpl_bytes,
    size_t tpl_len,
    uint8_t* out_sha256_hex
);

QtStatus qt_tpl_open(
    const uint8_t* tpl_bytes,
    size_t tpl_len,
    const uint8_t* special_tokens_json,
    size_t special_len,
    QtTemplate** out_handle
);

QtStatus qt_tpl_render(
    const QtTemplate* handle,
    const uint8_t* req_json,
    size_t req_len,
    int64_t now_unix_secs,
    bool has_now_unix,
    uint8_t** out_bytes,
    size_t* out_len
);

void qt_tpl_free(QtTemplate* handle);

#ifdef __cplusplus
}
#endif

#endif /* QUICKSILVER_QUICKTOK_H */
