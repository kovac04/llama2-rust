//! Byte-pair encoding for the llama2.c tokenizer.bin format.

use crate::checkpoint::invalid;
use std::collections::HashMap;
use std::io::{self, Read, Write};

pub(crate) const BOS: usize = 1;
pub(crate) const EOS: usize = 2;

pub(crate) struct Tokenizer {
    pieces: Vec<Vec<u8>>,
    scores: Vec<f32>,
    lookup: HashMap<Vec<u8>, usize>,
    byte_ids: [Option<usize>; 256],
    max_piece: usize,
}

fn read_word(data: &mut &[u8]) -> io::Result<[u8; 4]> {
    let mut word = [0; 4];
    data.read_exact(&mut word)?;
    Ok(word)
}

fn byte_piece(piece: &[u8]) -> Option<u8> {
    let [b'<', b'0', b'x', a, b, b'>'] = *piece else {
        return None;
    };
    let high = (a as char).to_digit(16)? as u8;
    let low = (b as char).to_digit(16)? as u8;
    Some(high * 16 + low)
}

impl Tokenizer {
    pub fn parse(mut data: &[u8], vocab: usize) -> io::Result<Self> {
        let max_piece = u32::from_le_bytes(read_word(&mut data)?) as usize;
        if max_piece == 0 || vocab > data.len() / 8 {
            return Err(invalid(
                "tokenizer header does not match checkpoint vocabulary",
            ));
        }
        let mut pieces = Vec::with_capacity(vocab);
        let mut scores = Vec::with_capacity(vocab);
        let mut lookup = HashMap::with_capacity(vocab);
        let mut byte_ids = [None; 256];
        for id in 0..vocab {
            let score = f32::from_le_bytes(read_word(&mut data)?);
            let len = u32::from_le_bytes(read_word(&mut data)?) as usize;
            if !score.is_finite() || len == 0 || len > max_piece {
                return Err(invalid("invalid token score or piece length"));
            }
            let (piece, rest) = data
                .split_at_checked(len)
                .ok_or_else(|| invalid("truncated tokenizer piece"))?;
            data = rest;
            if id > EOS {
                lookup.entry(piece.to_vec()).or_insert(id);
                if let Some(byte) = byte_piece(piece) {
                    byte_ids[usize::from(byte)] = Some(id);
                }
            }
            pieces.push(piece.to_vec());
            scores.push(score);
        }
        if !data.is_empty() {
            return Err(invalid(
                "extra tokenizer data; check that it matches the checkpoint",
            ));
        }
        Ok(Self {
            pieces,
            scores,
            lookup,
            byte_ids,
            max_piece,
        })
    }

    pub fn encode(&self, text: &str, context: usize) -> io::Result<Vec<usize>> {
        // Each final piece can represent at most max_piece bytes. Reject obviously
        // oversized prompts before running the simple quadratic merge loop.
        if text.len() > context.saturating_sub(1).saturating_mul(self.max_piece) {
            return Err(invalid("prompt exceeds the model context"));
        }
        let mut ids = vec![BOS];
        if text.is_empty() {
            return Ok(ids);
        }
        ids.push(
            *self
                .lookup
                .get(&b" "[..])
                .ok_or_else(|| invalid("tokenizer is missing the dummy space token"))?,
        );
        for ch in text.chars() {
            let mut utf8 = [0; 4];
            let bytes = ch.encode_utf8(&mut utf8).as_bytes();
            if let Some(&id) = self.lookup.get(bytes) {
                ids.push(id);
            } else {
                for &byte in bytes {
                    ids.push(self.byte_ids[usize::from(byte)].ok_or_else(|| {
                        invalid(format!("tokenizer cannot encode byte 0x{byte:02X}"))
                    })?);
                }
            }
        }

        // Merge the highest-scoring adjacent pair, with ties going left to right.
        let mut pair = Vec::new();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for (i, pair_ids) in ids.windows(2).enumerate().skip(1) {
                let left = &self.pieces[pair_ids[0]];
                let right = &self.pieces[pair_ids[1]];
                if left.len() + right.len() > self.max_piece {
                    continue;
                }
                pair.clear();
                pair.extend_from_slice(left);
                pair.extend_from_slice(right);
                if let Some(&id) = self.lookup.get(pair.as_slice()) {
                    if best.is_none_or(|(_, old)| self.scores[id] > self.scores[old]) {
                        best = Some((i, id));
                    }
                }
            }
            let Some((i, id)) = best else { break };
            ids[i] = id;
            ids.remove(i + 1);
        }
        Ok(ids)
    }

    pub fn decode(
        &self,
        previous: usize,
        token: usize,
        mut write: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut piece = self.pieces[token].as_slice();
        if previous == BOS {
            piece = piece.strip_prefix(b" ").unwrap_or(piece);
        }
        match byte_piece(piece) {
            Some(byte) => write(&[byte]),
            None => write(piece),
        }
    }
}

/// Byte fallback pieces may split one Unicode scalar across multiple tokens.
pub(crate) struct TextStream<W> {
    pub writer: W,
    pending: Vec<u8>,
}

impl<W: Write> TextStream<W> {
    pub fn new(writer: W) -> Self {
        Self {
            writer,
            pending: Vec::new(),
        }
    }

    pub fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.pending.extend_from_slice(bytes);
        let mut rest = self.pending.as_slice();
        while !rest.is_empty() {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    write_text(&mut self.writer, text)?;
                    rest = &[];
                }
                Err(error) => {
                    let (valid, tail) = rest.split_at(error.valid_up_to());
                    write_text(&mut self.writer, std::str::from_utf8(valid).unwrap())?;
                    rest = tail;
                    let Some(len) = error.error_len() else { break };
                    self.writer.write_all("\u{FFFD}".as_bytes())?;
                    rest = &rest[len..];
                }
            }
        }
        let consumed = self.pending.len() - rest.len();
        self.pending.drain(..consumed);
        self.writer.flush()
    }

    pub fn finish(mut self) -> io::Result<()> {
        if !self.pending.is_empty() {
            self.writer.write_all("\u{FFFD}".as_bytes())?;
        }
        self.writer.write_all(b"\n")?;
        self.writer.flush()
    }
}

fn write_text(writer: &mut impl Write, text: &str) -> io::Result<()> {
    let mut start = 0;
    for (i, ch) in text.char_indices() {
        if ch.is_control() && !matches!(ch, '\n' | '\t') {
            writer.write_all(&text.as_bytes()[start..i])?;
            start = i + ch.len_utf8();
        }
    }
    writer.write_all(&text.as_bytes()[start..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_merges_by_score_and_falls_back_to_utf8_bytes() {
        let mut data = 6_u32.to_le_bytes().to_vec();
        let pieces = [
            "<unk>", "<s>", "</s>", " ", "h", "i", " h", "hi", " hi", "<0xC3>", "<0xA9>",
        ];
        for (id, piece) in pieces.iter().enumerate() {
            data.extend_from_slice(&(id as f32).to_le_bytes());
            data.extend_from_slice(&(piece.len() as u32).to_le_bytes());
            data.extend_from_slice(piece.as_bytes());
        }
        let tokenizer = Tokenizer::parse(&data, pieces.len()).unwrap();
        assert_eq!(tokenizer.encode("hié", 10).unwrap(), [BOS, 8, 9, 10]);
        let mut decoded = Vec::new();
        let mut stream = TextStream::new(&mut decoded);
        let tokens = [BOS, 8, 9, 10];
        for pair in tokens.windows(2) {
            tokenizer
                .decode(pair[0], pair[1], |part| stream.write(part))
                .unwrap();
        }
        stream.finish().unwrap();
        assert_eq!(decoded, "hié\n".as_bytes());
        assert!(Tokenizer::parse(&data[..data.len() - 1], pieces.len()).is_err());
    }

    #[test]
    fn streams_unicode_without_terminal_controls() {
        let mut decoded = Vec::new();
        let mut stream = TextStream::new(&mut decoded);
        stream.write(b"ok\x1b\xC3").unwrap();
        stream.write(b"\xA9\xff\xF0").unwrap();
        stream.finish().unwrap();
        assert_eq!(decoded, "oké��\n".as_bytes());
    }
}
