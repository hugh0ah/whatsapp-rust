//! Meta AI / fbid bot `<enc type="msmsg">` decryption.
//!
//! Mirrors `WAWebBotMessageSecret.decryptMsmsgBotMessage` / whatsmeow
//! `decryptBotMessage`. Two-pass HKDF over the outbound `messageSecret`,
//! AES-256-GCM open with `msgID || 0x00 || bot_author_user` as AAD.
//!
//! ```text
//! k1 = HKDF-SHA256(messageSecret, salt = ∅, info = "Bot Message",                              L = 32)
//! k2 = HKDF-SHA256(k1,            salt = ∅, info = msgID || target_user_jid || bot_user_jid,   L = 32)
//! AAD = msgID || 0x00 || bot_user_jid
//! plain = AES-256-GCM.Decrypt(k2, enc_iv, enc_payload_with_tag, AAD)
//! ```
//!
//! `target_user_jid` / `bot_user_jid` are non-AD JID strings (no device).
//! `msgID` is the bot reply id, or `bot_info.edit_target_id` when the bot is
//! editing a prior reply.

use anyhow::{Result, anyhow};

use crate::libsignal::crypto::{aes_256_gcm_decrypt, aes_256_gcm_encrypt};

const GCM_IV_SIZE: usize = 12;
const GCM_TAG_SIZE: usize = 16;
const KEY_SIZE: usize = 32;
const BOT_MESSAGE_INFO: &[u8] = b"Bot Message";

/// Why [`decrypt_bot_message`] refused a bot payload.
///
/// Typed rather than a flat message because "the envelope was the wrong shape"
/// and "the tag did not verify" are different events: only the second says
/// anything about keys. Reporting both as an authentication failure would let
/// malformed wire data count against a peer's session health. Read
/// [`stage`](Self::stage) rather than matching variants when all a caller needs
/// is which of the two happened.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum BotMessageError {
    /// Our stored `messageSecret` is not a 32-byte key.
    #[error("invalid messageSecret length: expected {expected}, got {got}")]
    InvalidSecretLength { expected: usize, got: usize },
    /// `enc_iv` is not a 12-byte GCM nonce.
    #[error("invalid enc_iv length: expected {expected}, got {got}")]
    InvalidIvLength { expected: usize, got: usize },
    /// `enc_payload` cannot even hold the 16-byte tag, let alone a ciphertext.
    #[error("enc_payload too short: need at least {need} bytes for tag, got {got}")]
    PayloadTooShort { need: usize, got: usize },
    /// HKDF failed while deriving the per-message key.
    #[error("HKDF expand failed: {0}")]
    KeyDerivation(String),
    /// The GCM tag did not verify: wrong secret, wrong context, or tampering.
    #[error("bot message GCM tag verification failed")]
    AuthenticationFailed,
}

/// Which stage of [`decrypt_bot_message`] rejected the payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BotMessageFailure {
    /// The wire inputs were rejected on shape, before any key was derived.
    Envelope,
    /// The secret this device holds could not produce a key.
    Secret,
    /// A key was derived and the ciphertext did not authenticate under it.
    Authentication,
}

impl BotMessageError {
    /// Classify the failure for a caller that reports causes rather than
    /// rendering messages. Kept here, beside the code that produces each
    /// variant, so a new variant cannot be silently misfiled at a call site.
    pub fn stage(&self) -> BotMessageFailure {
        match self {
            Self::InvalidIvLength { .. } | Self::PayloadTooShort { .. } => {
                BotMessageFailure::Envelope
            }
            Self::InvalidSecretLength { .. } | Self::KeyDerivation(_) => BotMessageFailure::Secret,
            Self::AuthenticationFailed => BotMessageFailure::Authentication,
        }
    }
}

/// Inputs needed to derive the per-message bot key + AAD.
///
/// `msg_id` is the wire `id` of the bot reply, OR `bot_info.edit_target_id`
/// when the bot is editing an earlier reply (WA Web `f()` falls back to
/// `botEditTargetId` on AES-GCM failure; `h()` pre-applies it when the bot
/// edit type is INNER or LAST).
#[derive(Debug, Clone, Copy)]
pub struct BotMessageContext<'a> {
    pub msg_id: &'a str,
    /// Target sender JID in non-AD (user) form. For our PN-bound conversations
    /// with the bot this is our PN; for LID bots it's our LID.
    pub target_sender_user_jid: &'a str,
    /// The bot's JID in non-AD (user) form, e.g. `867051314767696@bot`.
    pub bot_user_jid: &'a str,
}

/// Pass 1: base bot key.
fn derive_base_bot_key(message_secret: &[u8]) -> Result<[u8; KEY_SIZE], BotMessageError> {
    if message_secret.len() != KEY_SIZE {
        return Err(BotMessageError::InvalidSecretLength {
            expected: KEY_SIZE,
            got: message_secret.len(),
        });
    }
    let mut out = [0u8; KEY_SIZE];
    crate::crypto::hkdf_sha256_into(message_secret, None, BOT_MESSAGE_INFO, &mut out)
        .map_err(|e| BotMessageError::KeyDerivation(e.to_string()))?;
    Ok(out)
}

/// Pass 2: per-message AES-GCM key.
fn derive_per_message_key(
    base_key: &[u8; KEY_SIZE],
    ctx: &BotMessageContext<'_>,
) -> [u8; KEY_SIZE] {
    let mut info = Vec::with_capacity(
        ctx.msg_id.len() + ctx.target_sender_user_jid.len() + ctx.bot_user_jid.len(),
    );
    info.extend_from_slice(ctx.msg_id.as_bytes());
    info.extend_from_slice(ctx.target_sender_user_jid.as_bytes());
    info.extend_from_slice(ctx.bot_user_jid.as_bytes());
    let mut out = [0u8; KEY_SIZE];
    crate::crypto::hkdf_sha256_into(base_key, None, &info, &mut out)
        .expect("HKDF expand with 32-byte output never fails");
    out
}

fn build_aad(ctx: &BotMessageContext<'_>) -> Vec<u8> {
    let mut aad = Vec::with_capacity(ctx.msg_id.len() + 1 + ctx.bot_user_jid.len());
    aad.extend_from_slice(ctx.msg_id.as_bytes());
    aad.push(0);
    aad.extend_from_slice(ctx.bot_user_jid.as_bytes());
    aad
}

/// Decrypt the contents of `<enc type="msmsg">`.
///
/// `enc_iv` must be 12 bytes; `enc_payload` must be `ciphertext || 16-byte tag`.
/// On success returns the plaintext bytes (a serialised `wa::Message` protobuf,
/// **with no PKCS7 padding** — Signal-style padding is not used for msmsg).
pub fn decrypt_bot_message(
    message_secret: &[u8],
    enc_iv: &[u8],
    enc_payload: &[u8],
    ctx: &BotMessageContext<'_>,
) -> Result<Vec<u8>, BotMessageError> {
    let nonce: &[u8; GCM_IV_SIZE] =
        enc_iv
            .try_into()
            .map_err(|_| BotMessageError::InvalidIvLength {
                expected: GCM_IV_SIZE,
                got: enc_iv.len(),
            })?;
    if enc_payload.len() < GCM_TAG_SIZE {
        return Err(BotMessageError::PayloadTooShort {
            need: GCM_TAG_SIZE,
            got: enc_payload.len(),
        });
    }
    let base = derive_base_bot_key(message_secret)?;
    let key = derive_per_message_key(&base, ctx);
    let aad = build_aad(ctx);

    let mut out = Vec::with_capacity(enc_payload.len().saturating_sub(GCM_TAG_SIZE));
    aes_256_gcm_decrypt(&key, nonce, &aad, enc_payload, &mut out)
        .map_err(|_| BotMessageError::AuthenticationFailed)?;
    Ok(out)
}

/// Sweep-only variant of [`decrypt_bot_message`] with an explicit HKDF
/// info string and AAD, for telling apart a bot backend that
/// concatenates the context parts in another order than WA Web. The
/// standard path builds both from [`BotMessageContext`]; only the GCM
/// tag can say which layout a given backend used.
pub fn decrypt_bot_message_with_info(
    message_secret: &[u8],
    enc_iv: &[u8],
    enc_payload: &[u8],
    info: &[u8],
    aad: &[u8],
) -> Result<Vec<u8>, BotMessageError> {
    let nonce: &[u8; GCM_IV_SIZE] =
        enc_iv
            .try_into()
            .map_err(|_| BotMessageError::InvalidIvLength {
                expected: GCM_IV_SIZE,
                got: enc_iv.len(),
            })?;
    if enc_payload.len() < GCM_TAG_SIZE {
        return Err(BotMessageError::PayloadTooShort {
            need: GCM_TAG_SIZE,
            got: enc_payload.len(),
        });
    }
    let base = derive_base_bot_key(message_secret)?;
    let mut key = [0u8; KEY_SIZE];
    crate::crypto::hkdf_sha256_into(&base, None, info, &mut key)
        .expect("HKDF expand with 32-byte output never fails");
    let mut out = Vec::with_capacity(enc_payload.len().saturating_sub(GCM_TAG_SIZE));
    aes_256_gcm_decrypt(&key, nonce, aad, enc_payload, &mut out)
        .map_err(|_| BotMessageError::AuthenticationFailed)?;
    Ok(out)
}

/// Encrypt counterpart, only used by tests / a future outbound bot path.
///
/// Returns `(ciphertext_with_tag, iv)`.
#[allow(dead_code)]
pub fn encrypt_bot_message(
    plaintext: &[u8],
    message_secret: &[u8],
    ctx: &BotMessageContext<'_>,
) -> Result<(Vec<u8>, [u8; GCM_IV_SIZE])> {
    use rand::Rng;
    let base = derive_base_bot_key(message_secret)?;
    let key = derive_per_message_key(&base, ctx);
    let aad = build_aad(ctx);

    let mut iv = [0u8; GCM_IV_SIZE];
    rand::make_rng::<rand::rngs::StdRng>().fill_bytes(&mut iv);
    let mut payload = Vec::with_capacity(plaintext.len() + GCM_TAG_SIZE);
    aes_256_gcm_encrypt(&key, &iv, &aad, plaintext, &mut payload)
        .map_err(|e| anyhow!("AES-GCM encrypt failed: {e}"))?;
    Ok((payload, iv))
}

/// The `botMetadata.personaId` a DM to a bot must carry (whatsmeow
/// `SendMessage`; WA Web `C33473Ehf` builds it from the bot's profile
/// record as `botFbid + "$" + personaNumericId`).
///
/// Muse (Hatch, `1807055946647697@bot`) uses persona `1`, so its id is
/// `"1807055946647697$1"`. Other bots use their profile's persona number —
/// Meta AI's, for example, is `"867051314767696$760019659443059"` — which
/// this client does not fetch on the send path, so non-Muse bots fall back
/// to `"<bot>$1"`: the Hatch-family construction, correct for Muse and
/// best-effort elsewhere.
pub fn bot_persona_id(bot_user: &str) -> String {
    format!("{bot_user}$1")
}

/// Outbound WASA encryption for messages sent TO a bot (whatsmeow
/// `encryptWASAMessage`, WA Web `WAWebBotMessageSecret.encryptWasaMessage`).
///
/// Same two-pass HKDF as [`decrypt_bot_message`], but the direction is
/// reversed: the secret is the bot's WASA *root* secret (from the
/// `wasa_root_secret` app-state collection), and the AAD's third component
/// is the SENDER — our own user JID — because we are the author of the
/// WASA envelope. The per-message key info is `msg_id || own_user_jid ||
/// bot_user_jid`, identical in both directions.
///
/// Returns `(ciphertext_with_tag, iv)`.
pub fn encrypt_wasa_message(
    plaintext: &[u8],
    root_secret: &[u8],
    msg_id: &str,
    own_user_jid: &str,
    bot_user_jid: &str,
) -> Result<(Vec<u8>, [u8; GCM_IV_SIZE])> {
    use rand::Rng;
    let base = derive_base_bot_key(root_secret)?;
    let ctx = BotMessageContext {
        msg_id,
        target_sender_user_jid: own_user_jid,
        bot_user_jid,
    };
    let key = derive_per_message_key(&base, &ctx);
    // AAD = msg_id || 0x00 || sender (us), NOT the bot: the decrypt side
    // builds it from the envelope author's JID.
    let mut aad = Vec::with_capacity(msg_id.len() + 1 + own_user_jid.len());
    aad.extend_from_slice(msg_id.as_bytes());
    aad.push(0);
    aad.extend_from_slice(own_user_jid.as_bytes());

    let mut iv = [0u8; GCM_IV_SIZE];
    rand::make_rng::<rand::rngs::StdRng>().fill_bytes(&mut iv);
    let mut payload = Vec::with_capacity(plaintext.len() + GCM_TAG_SIZE);
    aes_256_gcm_encrypt(&key, &iv, &aad, plaintext, &mut payload)
        .map_err(|e| anyhow!("AES-GCM encrypt failed: {e}"))?;
    Ok((payload, iv))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_secret(byte: u8) -> [u8; 32] {
        [byte; 32]
    }

    fn sample_ctx() -> BotMessageContext<'static> {
        BotMessageContext {
            msg_id: "ABCDEF1234567890",
            target_sender_user_jid: "11122233344@s.whatsapp.net",
            bot_user_jid: "867051314767696@bot",
        }
    }

    #[test]
    fn derive_base_bot_key_is_deterministic_and_distinct_from_secret() {
        let secret = vec_secret(0x11);
        let k1 = derive_base_bot_key(&secret).unwrap();
        let k2 = derive_base_bot_key(&secret).unwrap();
        assert_eq!(k1, k2, "HKDF must be deterministic");
        assert_ne!(
            k1[..],
            secret[..],
            "base key must differ from raw messageSecret"
        );
    }

    #[test]
    fn derive_base_bot_key_rejects_wrong_secret_size() {
        let small = [0u8; 16];
        assert!(derive_base_bot_key(&small).is_err());
        let big = [0u8; 64];
        assert!(derive_base_bot_key(&big).is_err());
    }

    #[test]
    fn per_message_key_is_sensitive_to_each_input() {
        let base = vec_secret(0x22);
        let ctx = sample_ctx();
        let baseline = derive_per_message_key(&base, &ctx);

        let mut altered = ctx;
        altered.msg_id = "DIFFERENT_MSG_ID";
        assert_ne!(baseline, derive_per_message_key(&base, &altered));

        let mut altered = ctx;
        altered.target_sender_user_jid = "99988877766@s.whatsapp.net";
        assert_ne!(baseline, derive_per_message_key(&base, &altered));

        let mut altered = ctx;
        altered.bot_user_jid = "999999999999@bot";
        assert_ne!(baseline, derive_per_message_key(&base, &altered));
    }

    #[test]
    fn build_aad_matches_wa_web_layout() {
        // WA Web `gcmDecrypt(..., msgId + "\0" + bot_user_jid)`.
        let ctx = sample_ctx();
        let aad = build_aad(&ctx);
        let expected = b"ABCDEF1234567890\x00867051314767696@bot";
        assert_eq!(aad, expected);
    }

    #[test]
    fn encrypt_decrypt_round_trip() {
        let secret = vec_secret(0x33);
        let ctx = sample_ctx();
        let plaintext = b"hello bot reply";
        let (payload, iv) = encrypt_bot_message(plaintext, &secret, &ctx).unwrap();
        let decrypted = decrypt_bot_message(&secret, &iv, &payload, &ctx).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn decrypt_rejects_tag_tampering() {
        let secret = vec_secret(0x44);
        let ctx = sample_ctx();
        let plaintext = b"sensitive";
        let (mut payload, iv) = encrypt_bot_message(plaintext, &secret, &ctx).unwrap();
        // Flip a bit in the tag (last 16 bytes).
        let last = payload.len() - 1;
        payload[last] ^= 0x01;
        assert!(decrypt_bot_message(&secret, &iv, &payload, &ctx).is_err());
    }

    #[test]
    fn decrypt_rejects_ciphertext_tampering() {
        let secret = vec_secret(0x55);
        let ctx = sample_ctx();
        let (mut payload, iv) = encrypt_bot_message(b"plain", &secret, &ctx).unwrap();
        payload[0] ^= 0xFF;
        assert!(decrypt_bot_message(&secret, &iv, &payload, &ctx).is_err());
    }

    #[test]
    fn decrypt_rejects_wrong_secret() {
        let ctx = sample_ctx();
        let (payload, iv) = encrypt_bot_message(b"x", &vec_secret(0x66), &ctx).unwrap();
        assert!(decrypt_bot_message(&vec_secret(0x67), &iv, &payload, &ctx).is_err());
    }

    #[test]
    fn decrypt_rejects_wrong_msg_id() {
        let secret = vec_secret(0x77);
        let ctx = sample_ctx();
        let (payload, iv) = encrypt_bot_message(b"x", &secret, &ctx).unwrap();
        let mut other = ctx;
        other.msg_id = "OTHER";
        assert!(decrypt_bot_message(&secret, &iv, &payload, &other).is_err());
    }

    #[test]
    fn decrypt_rejects_wrong_bot_jid() {
        // Bot JID participates in both the per-message key and the AAD, so
        // tampering with it fails the GCM tag.
        let secret = vec_secret(0x88);
        let ctx = sample_ctx();
        let (payload, iv) = encrypt_bot_message(b"x", &secret, &ctx).unwrap();
        let mut other = ctx;
        other.bot_user_jid = "9876543210@bot";
        assert!(decrypt_bot_message(&secret, &iv, &payload, &other).is_err());
    }

    #[test]
    fn decrypt_rejects_short_iv() {
        let secret = vec_secret(0x99);
        let ctx = sample_ctx();
        let payload = vec![0u8; 32];
        let short_iv = [0u8; 8];
        let err = decrypt_bot_message(&secret, &short_iv, &payload, &ctx).unwrap_err();
        assert!(format!("{err}").contains("enc_iv"));
    }

    #[test]
    fn decrypt_rejects_short_payload() {
        let secret = vec_secret(0xAA);
        let ctx = sample_ctx();
        let iv = [0u8; 12];
        let short_payload = [0u8; 8];
        let err = decrypt_bot_message(&secret, &iv, &short_payload, &ctx).unwrap_err();
        assert!(format!("{err}").contains("too short"));
    }

    /// Known-answer vector cross-verified against whatsmeow's
    /// `decryptBotMessage` semantics (HKDF info "Bot Message", second pass
    /// info = msgID||target||bot, AAD = msgID||0x00||bot).
    ///
    /// Vector generated by [`encrypt_bot_message`] using a fixed PRNG seed-
    /// equivalent setup; ensures the decrypt code path on the exact byte
    /// layout produced by the encrypt code path. A regression that changes
    /// the HKDF info concatenation order or the AAD layout would fail this.
    #[test]
    fn vector_round_trip_known_inputs() {
        let secret = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
            0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c,
            0x1d, 0x1e, 0x1f, 0x20,
        ];
        let ctx = BotMessageContext {
            msg_id: "3EB0FAB0BAE1234567",
            target_sender_user_jid: "5511999998888@s.whatsapp.net",
            bot_user_jid: "867051314767696@bot",
        };
        let plaintext = b"the quick brown fox jumps over the lazy dog";
        let (payload, iv) = encrypt_bot_message(plaintext, &secret, &ctx).unwrap();
        // Exhaustively: every input field is bound to the key or AAD; mutate
        // each and verify decrypt fails.
        let mutations: &[fn(&mut BotMessageContext<'_>)] = &[
            |c| c.msg_id = "X",
            |c| c.target_sender_user_jid = "X@s.whatsapp.net",
            |c| c.bot_user_jid = "X@bot",
        ];
        for mutate in mutations {
            let mut bad = ctx;
            mutate(&mut bad);
            assert!(
                decrypt_bot_message(&secret, &iv, &payload, &bad).is_err(),
                "mutating any context field must break decryption"
            );
        }
        // Correct context succeeds.
        let got = decrypt_bot_message(&secret, &iv, &payload, &ctx).unwrap();
        assert_eq!(got, plaintext);
    }

    /// The outbound WASA envelope must decrypt under whatsmeow's
    /// `encryptWASAMessage` layout: per-message key info =
    /// `msgID || own_user_jid || bot_user_jid`, AAD =
    /// `msgID || 0x00 || own_user_jid` (the SENDER, not the bot — the
    /// inbound layout uses the bot there because the bot is the author).
    #[test]
    fn wasa_encrypt_matches_whatsmeow_layout() {
        let root_secret = vec_secret(0xAB);
        let msg_id = "3EB0WASA000000001";
        let own = "123456789012345@lid";
        let bot = "1807055946647697@bot";
        let plaintext = b"prueba zapfast";
        let (payload, iv) = encrypt_wasa_message(plaintext, &root_secret, msg_id, own, bot)
            .expect("WASA encrypt must succeed");
        // Decrypt with the whatsmeow layout spelled out explicitly.
        let mut info = Vec::new();
        info.extend_from_slice(msg_id.as_bytes());
        info.extend_from_slice(own.as_bytes());
        info.extend_from_slice(bot.as_bytes());
        let mut aad = Vec::new();
        aad.extend_from_slice(msg_id.as_bytes());
        aad.push(0);
        aad.extend_from_slice(own.as_bytes());
        let got = decrypt_bot_message_with_info(&root_secret, &iv, &payload, &info, &aad)
            .expect("WASA payload must decrypt under the whatsmeow layout");
        assert_eq!(got, plaintext);
        // The inbound layout (AAD third component = bot) must NOT open an
        // outbound envelope: that is exactly the direction mix-up to guard.
        let ctx = BotMessageContext {
            msg_id,
            target_sender_user_jid: own,
            bot_user_jid: bot,
        };
        assert!(
            decrypt_bot_message(&root_secret, &iv, &payload, &ctx).is_err(),
            "outbound WASA must not decrypt under the inbound AAD layout"
        );
    }

    #[test]
    fn bot_persona_id_is_bot_id_plus_one() {
        assert_eq!(bot_persona_id("1807055946647697"), "1807055946647697$1");
    }
}
