//! Reader for the original (v0) little-endian float32 llama2.c checkpoint.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::ops::Range;
use std::path::Path;

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(crate) fn product(shape: &[usize]) -> io::Result<usize> {
    shape.iter().try_fold(1_usize, |n, &extent| {
        n.checked_mul(extent)
            .ok_or_else(|| invalid("tensor shape is too large"))
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub dim: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub context: usize,
    pub tied: bool,
}

impl Config {
    fn parse(bytes: [u8; 28]) -> io::Result<Self> {
        let fields: [i32; 7] =
            std::array::from_fn(|i| i32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap()));
        let [dim, hidden, layers, heads, kv_heads, vocab, context] = fields;
        if [dim, hidden, layers, heads, kv_heads, context]
            .into_iter()
            .any(|n| n <= 0)
            || vocab.unsigned_abs() < 3
            || vocab == i32::MIN
        {
            return Err(invalid("invalid v0 checkpoint dimensions"));
        }
        if dim % heads != 0 || heads % kv_heads != 0 || (dim / heads) % 2 != 0 {
            return Err(invalid("incompatible query/key head dimensions for RoPE"));
        }
        Ok(Self {
            dim: dim as usize,
            hidden: hidden as usize,
            layers: layers as usize,
            heads: heads as usize,
            kv_heads: kv_heads as usize,
            vocab: vocab.unsigned_abs() as usize,
            context: context as usize,
            tied: vocab > 0,
        })
    }

    pub fn head_size(self) -> usize {
        self.dim / self.heads
    }

    pub fn kv_dim(self) -> usize {
        self.head_size() * self.kv_heads
    }
}

pub(crate) struct Layout {
    pub embedding: Range<usize>,
    pub attention_norm: Range<usize>,
    pub query: Range<usize>,
    pub key: Range<usize>,
    pub value: Range<usize>,
    pub attention_out: Range<usize>,
    pub ffn_norm: Range<usize>,
    pub gate: Range<usize>,
    pub down: Range<usize>,
    pub up: Range<usize>,
    pub final_norm: Range<usize>,
    pub classifier: Range<usize>,
}

impl Layout {
    fn from_config(config: Config) -> io::Result<(Self, usize)> {
        let Config {
            dim,
            hidden,
            layers,
            vocab,
            context,
            tied,
            ..
        } = config;
        let kv = config.kv_dim();
        let mut end = 0_usize;
        let mut take = |shape: &[usize]| -> io::Result<Range<usize>> {
            let start = end;
            end = start
                .checked_add(product(shape)?)
                .ok_or_else(|| invalid("checkpoint layout is too large"))?;
            Ok(start..end)
        };

        let embedding = take(&[vocab, dim])?;
        let attention_norm = take(&[layers, dim])?;
        let query = take(&[layers, dim, dim])?;
        let key = take(&[layers, kv, dim])?;
        let value = take(&[layers, kv, dim])?;
        let attention_out = take(&[layers, dim, dim])?;
        let ffn_norm = take(&[layers, dim])?;
        let gate = take(&[layers, hidden, dim])?;
        let down = take(&[layers, dim, hidden])?;
        let up = take(&[layers, hidden, dim])?;
        let final_norm = take(&[dim])?;
        // Old real/imaginary RoPE tables are stored on disk but recomputed at runtime.
        take(&[context, config.head_size()])?;
        let classifier = if tied {
            embedding.clone()
        } else {
            take(&[vocab, dim])?
        };
        Ok((
            Self {
                embedding,
                attention_norm,
                query,
                key,
                value,
                attention_out,
                ffn_norm,
                gate,
                down,
                up,
                final_norm,
                classifier,
            },
            end,
        ))
    }
}

pub(crate) struct Checkpoint {
    pub config: Config,
    pub layout: Layout,
    pub weights: Vec<f32>,
}

impl Checkpoint {
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Self::read(BufReader::new(file), len)
    }

    fn read(mut data: impl Read, len: u64) -> io::Result<Self> {
        let mut header = [0_u8; 28];
        data.read_exact(&mut header)?;
        // Versioned llama2.c exports, GGUF and other containers are not weight-compatible.
        if &header[..4] == b"ak42" || &header[..4] == b"GGUF" {
            return Err(invalid(
                "unsupported checkpoint format; expected llama2.c v0 float32",
            ));
        }
        let config = Config::parse(header)?;
        let (layout, count) = Layout::from_config(config)?;
        let expected = product(&[count, 4])?
            .checked_add(header.len())
            .ok_or_else(|| invalid("checkpoint length overflow"))? as u64;
        if len != expected {
            return Err(invalid(format!(
                "checkpoint size mismatch: expected {expected} bytes, found {len}"
            )));
        }

        // Read in blocks instead of retaining a second checkpoint-sized byte buffer.
        let mut weights = Vec::new();
        weights.try_reserve_exact(count).map_err(io::Error::other)?;
        let mut block = [0_u8; 64 * 1024];
        let mut remaining = count * 4;
        while remaining > 0 {
            let n = remaining.min(block.len());
            data.read_exact(&mut block[..n])?;
            for bytes in block[..n].chunks_exact(4) {
                let value = f32::from_le_bytes(bytes.try_into().unwrap());
                if !value.is_finite() {
                    return Err(invalid("checkpoint contains a non-finite weight"));
                }
                weights.push(value);
            }
            remaining -= n;
        }
        Ok(Self {
            config,
            layout,
            weights,
        })
    }

    pub fn tensor(&self, range: &Range<usize>) -> &[f32] {
        &self.weights[range.clone()]
    }

    pub fn layer(&self, range: &Range<usize>, index: usize) -> &[f32] {
        let size = range.len() / self.config.layers;
        let start = range.start + index * size;
        &self.weights[start..start + size]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_header_and_payload_size() {
        let mut bytes: Vec<u8> = [4_i32, 8, 1, 2, 1, 3, 4]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        assert!(Checkpoint::read(&bytes[..], bytes.len() as u64).is_err());
        let config = Config::parse(bytes[..28].try_into().unwrap()).unwrap();
        let (layout, count) = Layout::from_config(config).unwrap();
        assert_eq!(layout.embedding, layout.classifier);
        bytes.resize(28 + count * 4, 0);
        assert!(Checkpoint::read(&bytes[..], bytes.len() as u64).is_ok());
        bytes[16..20].copy_from_slice(&3_i32.to_le_bytes());
        assert!(Checkpoint::read(&bytes[..], bytes.len() as u64).is_err());
    }

    #[test]
    fn locates_separate_classifier_after_rotary_tables() {
        let header: Vec<u8> = [4_i32, 8, 2, 2, 1, -7, 4]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let config = Config::parse(header.try_into().unwrap()).unwrap();
        let (layout, count) = Layout::from_config(config).unwrap();
        assert_eq!(layout.key.len(), 2 * 2 * 4);
        assert_eq!(layout.classifier, layout.final_norm.end + 8..count);
        assert_eq!(layout.classifier.len(), layout.embedding.len());
    }
}
