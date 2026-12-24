//! Model input: plain text, or text with pictures, documents, sound or video in between.

use serde::{Deserialize, Serialize};

/// A picture, PDF, sound or video, base64 encoded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Media {
    pub mime_type: String,
    pub data: String,
    /// How finely the model reads the picture: `"low"`, `"medium"`, `"high"`. Its default if unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<String>,
}

impl Media {
    pub fn from_bytes(mime_type: impl Into<String>, bytes: &[u8]) -> Self {
        Self { mime_type: mime_type.into(), data: base64(bytes), resolution: None }
    }

    /// The media type for a file extension, or `None` if models read it as text or not at all.
    pub fn mime_for_extension(ext: &str) -> Option<&'static str> {
        match ext.to_ascii_lowercase().as_str() {
            "png" => Some("image/png"),
            "jpg" | "jpeg" => Some("image/jpeg"),
            "webp" => Some("image/webp"),
            "gif" => Some("image/gif"),
            "pdf" => Some("application/pdf"),
            "mp3" => Some("audio/mp3"),
            "wav" => Some("audio/wav"),
            "ogg" => Some("audio/ogg"),
            "flac" => Some("audio/flac"),
            "mp4" => Some("video/mp4"),
            "mov" => Some("video/mov"),
            "webm" => Some("video/webm"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text { text: String },
    Image(Media),
    Document(Media),
    Audio(Media),
    Video(Media),
}

/// Input without pictures is always `Text` and serializes as a plain string, so requests and
/// cache keys for text are the same as before pictures were supported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Input {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

impl Input {
    pub fn push_text(&mut self, more: &str) {
        match self {
            Input::Text(t) => t.push_str(more),
            Input::Blocks(blocks) => match blocks.last_mut() {
                Some(ContentBlock::Text { text }) => text.push_str(more),
                _ => blocks.push(ContentBlock::Text { text: more.to_string() }),
            },
        }
    }

    pub fn push_media(&mut self, media: Media) {
        if let Input::Text(t) = self {
            let text = std::mem::take(t);
            *self = Input::Blocks(if text.is_empty() { Vec::new() } else { vec![ContentBlock::Text { text }] });
        }
        if let Input::Blocks(blocks) = self {
            blocks.push(match media.mime_type.split('/').next() {
                Some("application") => ContentBlock::Document(media),
                Some("audio") => ContentBlock::Audio(media),
                Some("video") => ContentBlock::Video(media),
                _ => ContentBlock::Image(media),
            });
        }
    }

    pub fn append(&mut self, other: Input) {
        match other {
            Input::Text(t) => self.push_text(&t),
            Input::Blocks(blocks) => {
                for b in blocks {
                    match b {
                        ContentBlock::Text { text } => self.push_text(&text),
                        ContentBlock::Image(m) | ContentBlock::Document(m) | ContentBlock::Audio(m) | ContentBlock::Video(m) => self.push_media(m),
                    }
                }
            }
        }
    }

    /// The text alone.
    pub fn text(&self) -> String {
        match self {
            Input::Text(t) => t.clone(),
            Input::Blocks(blocks) => blocks
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect(),
        }
    }
}

impl From<String> for Input {
    fn from(s: String) -> Self {
        Input::Text(s)
    }
}

impl From<&str> for Input {
    fn from(s: &str) -> Self {
        Input::Text(s.to_string())
    }
}

fn base64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            out.push(if i <= c.len() { ABC[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_is_a_plain_string_on_the_wire() {
        let mut i = Input::from("a");
        i.push_text("b");
        i.append(Input::from("c"));
        assert_eq!(serde_json::to_value(&i).unwrap(), json!("abc"));
    }

    #[test]
    fn pictures_keep_their_place_between_the_text() {
        let mut i = Input::from("before");
        i.push_media(Media::from_bytes("image/png", b"x"));
        i.push_text("af");
        i.push_text("ter");
        let v = serde_json::to_value(&i).unwrap();
        assert_eq!(
            v,
            json!([
                {"type": "text", "text": "before"},
                {"type": "image", "mime_type": "image/png", "data": "eA=="},
                {"type": "text", "text": "after"},
            ])
        );
        assert_eq!(serde_json::from_value::<Input>(v).unwrap(), i);
        assert_eq!(i.text(), "beforeafter");
    }

    #[test]
    fn base64_matches_the_rfc_vectors() {
        for (raw, enc) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foobar", "Zm9vYmFy")] {
            assert_eq!(base64(raw.as_bytes()), enc);
        }
    }

    #[test]
    fn each_kind_of_file_has_its_own_type_on_the_wire() {
        for (ext, kind) in [("PNG", "image"), ("pdf", "document"), ("mp3", "audio"), ("mov", "video")] {
            let mut i = Input::from("");
            i.push_media(Media::from_bytes(Media::mime_for_extension(ext).unwrap(), b"x"));
            assert_eq!(serde_json::to_value(&i).unwrap()[0]["type"], kind);
        }
    }
}
