//! Streaming JSON object-key decoder for schema property matching.

use super::json::Utf8State;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeyState {
    Normal(Utf8State),
    Escape,
    Unicode { rem: u8, value: u16 },
    HighBackslash(u16),
    HighU(u16),
    LowUnicode { high: u16, rem: u8, value: u16 },
}

impl KeyState {
    pub(crate) const START: Self = Self::Normal(Utf8State::GROUND);

    pub(crate) const fn is_closing_quote(self, byte: u8) -> bool {
        matches!(self, Self::Normal(utf8) if utf8.is_ground()) && byte == b'"'
    }

    pub(crate) fn step(self, byte: u8, out: &mut Vec<u8>) -> Option<Self> {
        match self {
            Self::Normal(utf8) => {
                if utf8.is_ground() && byte == b'\\' {
                    return Some(Self::Escape);
                }
                if byte < 0x20 {
                    return None;
                }
                let next = utf8.step(byte)?;
                out.push(byte);
                Some(Self::Normal(next))
            }
            Self::Escape => {
                let decoded = match byte {
                    b'"' => b'"',
                    b'\\' => b'\\',
                    b'/' => b'/',
                    b'b' => 0x08,
                    b'f' => 0x0C,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'u' => return Some(Self::Unicode { rem: 4, value: 0 }),
                    _ => return None,
                };
                out.push(decoded);
                Some(Self::Normal(Utf8State::GROUND))
            }
            Self::Unicode { rem, value } => {
                let next = (value << 4) | u16::from(hex_value(byte)?);
                if rem > 1 {
                    return Some(Self::Unicode { rem: rem - 1, value: next });
                }
                if (0xD800..=0xDBFF).contains(&next) {
                    return Some(Self::HighBackslash(next));
                }
                push_scalar(u32::from(next), out)?;
                Some(Self::Normal(Utf8State::GROUND))
            }
            Self::HighBackslash(high) => (byte == b'\\').then_some(Self::HighU(high)),
            Self::HighU(high) => (byte == b'u').then_some(Self::LowUnicode { high, rem: 4, value: 0 }),
            Self::LowUnicode { high, rem, value } => {
                let next = (value << 4) | u16::from(hex_value(byte)?);
                if rem > 1 {
                    return Some(Self::LowUnicode { high, rem: rem - 1, value: next });
                }
                if !(0xDC00..=0xDFFF).contains(&next) {
                    return None;
                }
                let scalar = 0x1_0000
                    + ((u32::from(high) - 0xD800) << 10)
                    + (u32::from(next) - 0xDC00);
                push_scalar(scalar, out)?;
                Some(Self::Normal(Utf8State::GROUND))
            }
        }
    }

    /// Whether some valid continuation can keep the decoded key a prefix of
    /// `candidate`; `key_buf` is the decoded prefix and `key_buf` bytes are
    /// already complete characters whenever an escape is pending.
    pub(crate) fn can_extend_to(self, key_buf: &[u8], candidate: &[u8]) -> bool {
        let Some(rest) = candidate.strip_prefix(key_buf) else {
            return false;
        };
        match self {
            Self::Normal(_) => true,
            Self::Escape => !rest.is_empty(),
            Self::Unicode { rem, value } => {
                let Some(scalar) = next_scalar(rest) else {
                    return false;
                };
                let shift = u32::from(rem) * 4;
                let low = u32::from(value) << shift;
                let high = low | ((1_u32 << shift) - 1);
                if scalar <= 0xFFFF {
                    (low..=high).contains(&scalar)
                } else {
                    required_high(scalar).is_some_and(|high| (low..=high).contains(&high))
                }
            }
            Self::HighBackslash(high) | Self::HighU(high) => next_scalar(rest)
                .and_then(required_high)
                .is_some_and(|needed| needed == u32::from(high)),
            Self::LowUnicode { high, rem, value } => {
                let Some(scalar) = next_scalar(rest) else {
                    return false;
                };
                if required_high(scalar) != Some(u32::from(high)) {
                    return false;
                }
                let shift = u32::from(rem) * 4;
                let low = u32::from(value) << shift;
                let high = low | ((1_u32 << shift) - 1);
                required_low(scalar).is_some_and(|needed| (low..=high).contains(&needed))
            }
        }
    }

    pub(crate) fn encode(self, out: &mut Vec<u8>) {
        match self {
            Self::Normal(utf8) => out.extend_from_slice(&[0, utf8.to_byte()]),
            Self::Escape => out.push(1),
            Self::Unicode { rem, value } => {
                out.extend_from_slice(&[2, rem]);
                out.extend_from_slice(&value.to_le_bytes());
            }
            Self::HighBackslash(high) => {
                out.push(3);
                out.extend_from_slice(&high.to_le_bytes());
            }
            Self::HighU(high) => {
                out.push(4);
                out.extend_from_slice(&high.to_le_bytes());
            }
            Self::LowUnicode { high, rem, value } => {
                out.push(5);
                out.extend_from_slice(&high.to_le_bytes());
                out.extend_from_slice(&[rem]);
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
}

fn next_scalar(rest: &[u8]) -> Option<u32> {
    std::str::from_utf8(rest).ok()?.chars().next().map(u32::from)
}

fn required_high(scalar: u32) -> Option<u32> {
    (0x1_0000..=0x0010_FFFF)
        .contains(&scalar)
        .then(|| 0xD800 + ((scalar - 0x1_0000) >> 10))
}

fn required_low(scalar: u32) -> Option<u32> {
    (0x1_0000..=0x0010_FFFF)
        .contains(&scalar)
        .then(|| 0xDC00 + ((scalar - 0x1_0000) & 0x3FF))
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn push_scalar(scalar: u32, out: &mut Vec<u8>) -> Option<()> {
    let ch = char::from_u32(scalar)?;
    let mut buf = [0_u8; 4];
    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
    Some(())
}
