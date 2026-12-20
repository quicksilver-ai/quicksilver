// SPDX-License-Identifier: Apache-2.0

//! C-ABI runtime dylib (`libquicktok`) binding pinned HuggingFace `tokenizers` (`=0.22.1`)
//! with the `onig` regex backend and stateful `DecodeStream`.
//!
//! Every exported `extern "C"` entry point catches Rust panics at the FFI boundary and
//! records diagnostics in thread-local storage (`qt_last_error`).

#[cfg(not(feature = "onig"))]
compile_error!("quicktok must be built with the `onig` regex backend enabled");

use std::cell::RefCell;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::Arc;

use tokenizers::{DecodeStream, Tokenizer};

pub const QT_ABI_VERSION: u32 = 1;
static TOKENIZERS_VERSION_CSTR: &[u8] = concat!(env!("QT_TOKENIZERS_VERSION"), "\0").as_bytes();
static REGEX_BACKEND_CSTR: &[u8] = concat!(env!("QT_REGEX_BACKEND"), "\0").as_bytes();

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QtStatus {
    Ok = 0,
    InvalidArg = 1,
    InvalidUtf8 = 2,
    LoadFailed = 3,
    EncodeFailed = 4,
    DecodeFailed = 5,
    NotFound = 6,
    Panic = 7,
}

#[repr(C)]
pub struct QtInfo {
    pub struct_size: u32,
    pub abi_version: u32,
    pub tokenizers_version: *const c_char,
    pub regex_backend: *const c_char,
}

/// Immutable, thread-safe (`Send + Sync`) tokenizer handle holding both
/// `encode_special_tokens` modes so concurrent HTTP workers encode lock-free.
/// Holding two `Tokenizer` instances doubles vocabulary memory in exchange for
/// lock-free concurrent encoding across both modes.
pub struct QtTokenizer {
    /// `encode_special_tokens = false` (matches special tokens in input; e.g. rendered chat prompts).
    /// Wrapped in `Arc` so active `QtDecodeStream` instances pin its address safely across FFI.
    tok_match_special: Arc<Tokenizer>,
    /// `encode_special_tokens = true` (encodes special-token text as ordinary text; e.g. raw `/v1/completions`).
    tok_encode_special: Tokenizer,
}

const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    let _ = assert_send_sync::<QtTokenizer>;
};

/// Per-request stateful decode stream wrapping `tokenizers::DecodeStream`.
/// Field order is load-bearing: `inner` borrows `_owner` and MUST be declared first
/// so Rust drops `inner` before dropping `_owner`.
pub struct QtDecodeStream {
    inner: DecodeStream<
        'static,
        tokenizers::ModelWrapper,
        tokenizers::NormalizerWrapper,
        tokenizers::PreTokenizerWrapper,
        tokenizers::PostProcessorWrapper,
        tokenizers::DecoderWrapper,
    >,
    last_bytes: Vec<u8>,
    _owner: Arc<Tokenizer>,
}

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| slot.borrow_mut().clear());
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into();
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = s;
    });
}

fn ffi_guard<F>(f: F) -> QtStatus
where
    F: FnOnce() -> QtStatus,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("rust panic: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("rust panic: {s}")
            } else {
                "rust panic: unknown payload".to_string()
            };
            set_last_error(msg);
            QtStatus::Panic
        }
    }
}

#[no_mangle]
pub extern "C" fn qt_abi_version() -> u32 {
    QT_ABI_VERSION
}

/// Populate `out` with ABI revision, pinned `tokenizers` version, and regex backend (`"onig"`).
///
/// # Safety
/// `out` must be null or point to a writable `QtInfo` with `struct_size` initialized.
#[no_mangle]
pub unsafe extern "C" fn qt_info(out: *mut QtInfo) -> QtStatus {
    ffi_guard(|| {
        if out.is_null() {
            set_last_error("qt_info: null output pointer");
            return QtStatus::InvalidArg;
        }
        let info = unsafe { &mut *out };
        if (info.struct_size as usize) < std::mem::size_of::<QtInfo>() {
            set_last_error("qt_info: struct_size smaller than sizeof(QtInfo)");
            return QtStatus::InvalidArg;
        }
        info.abi_version = QT_ABI_VERSION;
        info.tokenizers_version =
            CStr::from_bytes_with_nul(TOKENIZERS_VERSION_CSTR).unwrap().as_ptr();
        info.regex_backend = CStr::from_bytes_with_nul(REGEX_BACKEND_CSTR).unwrap().as_ptr();
        QtStatus::Ok
    })
}

/// Copies the thread-local last error diagnostic into `out` (NUL-terminated when `cap > 0`)
/// and returns the full byte length excluding NUL.
///
/// # Safety
/// When `out` is non-null, it must be valid for writes of at least `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn qt_last_error(out: *mut u8, cap: usize) -> usize {
    LAST_ERROR.with(|slot| {
        let s = slot.borrow();
        let bytes = s.as_bytes();
        if !out.is_null() && cap > 0 {
            let copy_len = bytes.len().min(cap - 1);
            if copy_len > 0 {
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), out, copy_len);
                }
            }
            unsafe {
                *out.add(copy_len) = 0;
            }
        }
        bytes.len()
    })
}

/// Load a HuggingFace `tokenizer.json` buffer with truncation and padding disabled.
///
/// # Safety
/// `json_bytes` must be valid for reads of `json_len` bytes and `out_handle` must be writable.
#[no_mangle]
pub unsafe extern "C" fn qt_tok_open_json(
    json_bytes: *const u8,
    json_len: usize,
    out_handle: *mut *mut QtTokenizer,
) -> QtStatus {
    ffi_guard(|| {
        if json_bytes.is_null() || json_len == 0 || out_handle.is_null() {
            set_last_error("qt_tok_open_json: invalid null or empty input");
            return QtStatus::InvalidArg;
        }
        unsafe {
            *out_handle = ptr::null_mut();
        }
        let bytes = unsafe { slice::from_raw_parts(json_bytes, json_len) };

        let mut tok_match = match Tokenizer::from_bytes(bytes) {
            Ok(t) => t,
            Err(e) => {
                set_last_error(format!("failed to load tokenizer.json: {e}"));
                return QtStatus::LoadFailed;
            }
        };
        // Match transformers reference call: disable truncation and padding at load.
        let _ = tok_match.with_truncation(None);
        tok_match.with_padding(None);
        tok_match.set_encode_special_tokens(false);

        let mut tok_encode = tok_match.clone();
        tok_encode.set_encode_special_tokens(true);

        let boxed = Box::new(QtTokenizer {
            tok_match_special: Arc::new(tok_match),
            tok_encode_special: tok_encode,
        });
        unsafe {
            *out_handle = Box::into_raw(boxed);
        }
        QtStatus::Ok
    })
}

/// Free a `QtTokenizer` previously returned by `qt_tok_open_json` (null-safe).
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `qt_tok_open_json` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn qt_tok_free(handle: *mut QtTokenizer) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(handle) });
    }));
}

/// Return the tokenizer vocabulary size (optionally including added tokens).
///
/// # Safety
/// `handle` must be null or a valid live pointer returned by `qt_tok_open_json`.
#[no_mangle]
pub unsafe extern "C" fn qt_tok_vocab_size(
    handle: *const QtTokenizer,
    with_added_tokens: bool,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| {
        let tok = unsafe { &*handle };
        tok.tok_match_special
            .get_vocab_size(with_added_tokens)
            .try_into()
            .unwrap_or(u32::MAX)
    })) {
        Ok(n) => n,
        Err(_) => {
            set_last_error("rust panic in qt_tok_vocab_size");
            0
        }
    }
}

/// Encode valid UTF-8 `text` into an owned buffer of token IDs freed with `qt_u32_free`.
///
/// - `add_special_tokens`: apply the tokenizer's post-processor (e.g. BOS/EOS).
/// - `encode_special_tokens`: when `false`, special tokens in `text` match as special IDs;
///   when `true`, special-token text is encoded as ordinary text (no control-token injection).
///
/// # Safety
/// `handle` must be a valid `QtTokenizer`; `text` must be readable for `text_len` bytes when
/// `text_len > 0`; `out_ids` and `out_len` must be valid writable pointers.
#[no_mangle]
pub unsafe extern "C" fn qt_tok_encode(
    handle: *const QtTokenizer,
    text: *const u8,
    text_len: usize,
    add_special_tokens: bool,
    encode_special_tokens: bool,
    out_ids: *mut *mut u32,
    out_len: *mut usize,
) -> QtStatus {
    ffi_guard(|| {
        if handle.is_null() || out_ids.is_null() || out_len.is_null() {
            set_last_error("qt_tok_encode: null handle or output pointer");
            return QtStatus::InvalidArg;
        }
        unsafe {
            *out_ids = ptr::null_mut();
            *out_len = 0;
        }
        if text_len > 0 && text.is_null() {
            set_last_error("qt_tok_encode: null text pointer with non-zero length");
            return QtStatus::InvalidArg;
        }
        let raw = if text_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(text, text_len) }
        };
        let s = match std::str::from_utf8(raw) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 input: {e}"));
                return QtStatus::InvalidUtf8;
            }
        };

        let qt = unsafe { &*handle };
        let tok: &Tokenizer = if encode_special_tokens {
            &qt.tok_encode_special
        } else {
            &qt.tok_match_special
        };

        let encoding = match tok.encode_fast(s, add_special_tokens) {
            Ok(enc) => enc,
            Err(e) => {
                set_last_error(format!("encode failed: {e}"));
                return QtStatus::EncodeFailed;
            }
        };

        let mut ids: Box<[u32]> = encoding.get_ids().to_vec().into_boxed_slice();
        let len = ids.len();
        if len > 0 {
            let ptr = ids.as_mut_ptr();
            std::mem::forget(ids);
            unsafe {
                *out_ids = ptr;
                *out_len = len;
            }
        }
        QtStatus::Ok
    })
}

/// Free a `u32` buffer previously returned by `qt_tok_encode` (null-safe).
///
/// # Safety
/// `(ptr_ids, len)` must be null/0 or the exact pair returned by `qt_tok_encode` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn qt_u32_free(ptr_ids: *mut u32, len: usize) {
    if ptr_ids.is_null() || len == 0 {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr_ids, len);
        drop(unsafe { Box::from_raw(slice_ptr) });
    }));
}

/// Free a byte buffer previously returned by `qt_tok_decode` or `qt_tok_id_to_token` (null-safe).
///
/// # Safety
/// `(ptr_bytes, len)` must be null/0 or an exact pair returned by `qt_tok_decode` / `qt_tok_id_to_token`.
#[no_mangle]
pub unsafe extern "C" fn qt_bytes_free(ptr_bytes: *mut u8, len: usize) {
    if ptr_bytes.is_null() || len == 0 {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr_bytes, len);
        drop(unsafe { Box::from_raw(slice_ptr) });
    }));
}

/// Batch-decode a slice of token IDs into an owned UTF-8 byte buffer freed with `qt_bytes_free`.
///
/// # Safety
/// `handle` must be a valid `QtTokenizer`; `ids` must be readable for `ids_len` elements when
/// `ids_len > 0`; `out_bytes` and `out_len` must be valid writable pointers.
#[no_mangle]
pub unsafe extern "C" fn qt_tok_decode(
    handle: *const QtTokenizer,
    ids: *const u32,
    ids_len: usize,
    skip_special_tokens: bool,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> QtStatus {
    ffi_guard(|| {
        if handle.is_null() || out_bytes.is_null() || out_len.is_null() {
            set_last_error("qt_tok_decode: null handle or output pointer");
            return QtStatus::InvalidArg;
        }
        unsafe {
            *out_bytes = ptr::null_mut();
            *out_len = 0;
        }
        if ids_len > 0 && ids.is_null() {
            set_last_error("qt_tok_decode: null ids pointer with non-zero length");
            return QtStatus::InvalidArg;
        }
        let id_slice = if ids_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(ids, ids_len) }
        };
        let qt = unsafe { &*handle };
        let decoded = match qt.tok_match_special.decode(id_slice, skip_special_tokens) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("decode failed: {e}"));
                return QtStatus::DecodeFailed;
            }
        };
        let mut boxed: Box<[u8]> = decoded.into_bytes().into_boxed_slice();
        let len = boxed.len();
        if len > 0 {
            let p = boxed.as_mut_ptr();
            std::mem::forget(boxed);
            unsafe {
                *out_bytes = p;
                *out_len = len;
            }
        }
        QtStatus::Ok
    })
}

/// Look up the vocabulary token string for `id` (owned buffer freed with `qt_bytes_free`).
/// Returns `QT_ERR_NOT_FOUND` if `id` is out of range.
///
/// # Safety
/// `handle` must be a valid `QtTokenizer`; `out_bytes` and `out_len` must be writable pointers.
#[no_mangle]
pub unsafe extern "C" fn qt_tok_id_to_token(
    handle: *const QtTokenizer,
    id: u32,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> QtStatus {
    ffi_guard(|| {
        if handle.is_null() || out_bytes.is_null() || out_len.is_null() {
            set_last_error("qt_tok_id_to_token: null handle or output pointer");
            return QtStatus::InvalidArg;
        }
        unsafe {
            *out_bytes = ptr::null_mut();
            *out_len = 0;
        }
        let qt = unsafe { &*handle };
        let Some(tok_str) = qt.tok_match_special.id_to_token(id) else {
            return QtStatus::NotFound;
        };
        let mut boxed: Box<[u8]> = tok_str.into_bytes().into_boxed_slice();
        let len = boxed.len();
        if len > 0 {
            let p = boxed.as_mut_ptr();
            std::mem::forget(boxed);
            unsafe {
                *out_bytes = p;
                *out_len = len;
            }
        }
        QtStatus::Ok
    })
}

/// Create a stateful `DecodeStream` for incremental token-by-token decoding.
/// Holds an `Arc` reference to the underlying tokenizer so it stays memory-safe even if
/// `qt_tok_free` is called before `qt_decode_stream_free`.
///
/// # Safety
/// `handle` must be a valid `QtTokenizer` and `out_stream` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn qt_decode_stream_new(
    handle: *const QtTokenizer,
    skip_special_tokens: bool,
    out_stream: *mut *mut QtDecodeStream,
) -> QtStatus {
    ffi_guard(|| {
        if handle.is_null() || out_stream.is_null() {
            set_last_error("qt_decode_stream_new: null handle or output pointer");
            return QtStatus::InvalidArg;
        }
        unsafe {
            *out_stream = ptr::null_mut();
        }
        let qt = unsafe { &*handle };
        let owner = Arc::clone(&qt.tok_match_special);
        // SAFETY: `owner` keeps the heap-allocated `Tokenizer` alive at a stable address,
        // and `inner` is declared before `_owner` so `inner` is dropped first.
        let tok_ref: &'static Tokenizer = unsafe { &*(Arc::as_ptr(&owner)) };
        let inner = tok_ref.decode_stream(skip_special_tokens);
        let stream = Box::new(QtDecodeStream {
            inner,
            last_bytes: Vec::with_capacity(64),
            _owner: owner,
        });
        unsafe {
            *out_stream = Box::into_raw(stream);
        }
        QtStatus::Ok
    })
}

/// Push one token ID into `stream`.
/// Sets `*out_ptr` / `*out_len` to a slice owned by `stream` valid until the next
/// `qt_decode_stream_step` or `qt_decode_stream_free` call (`*out_len == 0` when buffering).
///
/// # Safety
/// `stream` must be a valid live `QtDecodeStream`; `out_ptr` and `out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn qt_decode_stream_step(
    stream: *mut QtDecodeStream,
    id: u32,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
) -> QtStatus {
    ffi_guard(|| {
        if stream.is_null() || out_ptr.is_null() || out_len.is_null() {
            set_last_error("qt_decode_stream_step: null argument");
            return QtStatus::InvalidArg;
        }
        unsafe {
            *out_ptr = ptr::null();
            *out_len = 0;
        }
        let st = unsafe { &mut *stream };
        st.last_bytes.clear();

        match st.inner.step(id) {
            Ok(Some(piece)) => {
                st.last_bytes.extend_from_slice(piece.as_bytes());
                unsafe {
                    *out_ptr = st.last_bytes.as_ptr();
                    *out_len = st.last_bytes.len();
                }
                QtStatus::Ok
            }
            Ok(None) => QtStatus::Ok,
            Err(e) => {
                set_last_error(format!("decode stream step failed: {e}"));
                QtStatus::DecodeFailed
            }
        }
    })
}

/// Free a `QtDecodeStream` previously returned by `qt_decode_stream_new` (null-safe).
///
/// # Safety
/// `stream` must be null or a valid pointer returned by `qt_decode_stream_new` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn qt_decode_stream_free(stream: *mut QtDecodeStream) {
    if stream.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(stream) });
    }));
}
