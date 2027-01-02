//! Opaque handles used only by the original Highway LeMac tests.

use core::{ffi::c_void, slice};
use fairway::hash::lemac::{LeMacKey, LeMacState};

#[derive(Clone)]
enum Key {
    Full1(LeMacKey<1>),
    Full2(LeMacKey<2>),
    Fingerprint1(LeMacKey<1, true>),
    Fingerprint2(LeMacKey<2, true>),
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)] // The FFI handle already boxes the enum.
enum State {
    One(LeMacState<1>),
    Two(LeMacState<2>),
}

/// # Safety
/// A non-null `raw` points to 16 initialized bytes. Null selects the public
/// fingerprint key. The returned key must be freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_lemac_key_new(
    stripes: usize,
    fingerprint: bool,
    raw: *const [u8; 16],
) -> *mut c_void {
    // SAFETY: the original fixture supplies a full block or null.
    let raw = unsafe { raw.as_ref() }.copied();
    let key = match (stripes, fingerprint) {
        (1, false) => Key::Full1(LeMacKey::new(raw.expect("secret key"))),
        (2, false) => Key::Full2(LeMacKey::new(raw.expect("secret key"))),
        (1, true) => Key::Fingerprint1(raw.map_or_else(LeMacKey::public, LeMacKey::new)),
        (2, true) => Key::Fingerprint2(raw.map_or_else(LeMacKey::public, LeMacKey::new)),
        _ => unreachable!("original stripe count"),
    };
    Box::into_raw(Box::new(key)).cast()
}

/// # Safety
/// `key` points to a live opaque key.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_lemac_key_clone(key: *const c_void) -> *mut c_void {
    // SAFETY: caller retains the key for this call.
    Box::into_raw(Box::new(unsafe { &*key.cast::<Key>() }.clone())).cast()
}

/// # Safety
/// `key` is an owned opaque key returned by this adapter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_lemac_key_drop(key: *mut c_void) {
    // SAFETY: ownership transfers back from the C++ key wrapper.
    drop(unsafe { Box::from_raw(key.cast::<Key>()) });
}

/// # Safety
/// `key` points to a live opaque key.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_lemac_state_new(key: *const c_void) -> *mut c_void {
    // SAFETY: caller retains the opaque key for this call.
    let state = match unsafe { &*key.cast::<Key>() } {
        Key::Full1(key) => State::One(key.state()),
        Key::Full2(key) => State::Two(key.state()),
        Key::Fingerprint1(key) => State::One(key.state()),
        Key::Fingerprint2(key) => State::Two(key.state()),
    };
    Box::into_raw(Box::new(state)).cast()
}

/// # Safety
/// `state` points to a live opaque state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_lemac_state_clone(state: *const c_void) -> *mut c_void {
    // SAFETY: caller retains the opaque state for this call.
    Box::into_raw(Box::new(unsafe { &*state.cast::<State>() }.clone())).cast()
}

/// # Safety
/// `state` is an owned opaque state returned by this adapter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_lemac_state_drop(state: *mut c_void) {
    // SAFETY: ownership transfers back from the C++ state wrapper.
    drop(unsafe { Box::from_raw(state.cast::<State>()) });
}

/// # Safety
/// `state` is live and exclusive. `data` points to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_lemac_update(state: *mut c_void, data: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: valid original test buffer and exclusive state.
    let data = unsafe { slice::from_raw_parts(data, len) };
    match unsafe { &mut *state.cast::<State>() } {
        State::One(state) => state.update(data),
        State::Two(state) => state.update(data),
    }
}

/// # Safety
/// `key` and non-null `state` are live matching handles; null state selects
/// one-shot hashing. `nonce` and `out` are valid 16-byte blocks, and `data`
/// points to `len` readable bytes (or may be null if empty).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_lemac_hash(
    key: *const c_void,
    state: *const c_void,
    nonce: *const [u8; 16],
    data: *const u8,
    len: usize,
    out: *mut [u8; 16],
) {
    // SAFETY: the fixture owns and retains the buffers and handles.
    let data = if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(data, len) }
    };
    let nonce = unsafe { *nonce };
    let state = unsafe { state.cast::<State>().as_ref() };
    let key = unsafe { &*key.cast::<Key>() };
    let hash = match (key, state) {
        (Key::Full1(key), Some(State::One(state))) => state.finalize(key, nonce, data),
        (Key::Full2(key), Some(State::Two(state))) => state.finalize(key, nonce, data),
        (Key::Fingerprint1(key), Some(State::One(state))) => state.finalize(key, nonce, data),
        (Key::Fingerprint2(key), Some(State::Two(state))) => state.finalize(key, nonce, data),
        (Key::Full1(key), None) => key.hash(nonce, data),
        (Key::Full2(key), None) => key.hash(nonce, data),
        (Key::Fingerprint1(key), None) => key.hash(nonce, data),
        (Key::Fingerprint2(key), None) => key.hash(nonce, data),
        _ => unreachable!("original uses the key's stripe count"),
    };
    unsafe { *out = hash };
}
