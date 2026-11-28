//! Byte-level Byte-Pair Encoding (`BpeTokenizer`) for training and running LLMs on raw UTF-8 text.
//!
//! Uses a byte-level base vocabulary (`0..256`) plus 4 reserved special tokens
//! (`<pad>=256`, `<bos>=257`, `<eos>=258`, `<unk>=259`), followed by learned merge rules
//! (`260..vocab_size`), guaranteeing lossless encoding and decoding of any UTF-8 string.

pub mod omni_tokenizer;
pub mod auto;
pub mod chat_template;
pub mod hf;
pub mod json;
pub mod regex;
pub mod sentencepiece;
pub mod tiktoken;
pub mod unicode;
#[allow(clippy::unreadable_literal)]
pub mod unicode_data;

pub use omni_tokenizer::{ModalityKind, OmniSequence, OmniTokenSegment, OmniTokenizer};

use std::collections::HashMap;

use crate::error::Result;
use crate::tensor::Tensor;

pub const PAD_TOKEN_ID: usize = 256;
pub const BOS_TOKEN_ID: usize = 257;
pub const EOS_TOKEN_ID: usize = 258;
pub const UNK_TOKEN_ID: usize = 259;
pub const BASE_VOCAB_SIZE: usize = 260;

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// Ordered list of learned merge rules `((left_id, right_id), merged_id)`.
    pub merges: Vec<((usize, usize), usize)>,
    merge_map: HashMap<(usize, usize), usize>,
    /// Byte sequences corresponding to each token ID (`0..vocab_size`).
    vocab_bytes: Vec<Vec<u8>>,
}

impl Default for BpeTokenizer {
    fn default() -> Self {
        Self::new_byte_level()
    }
}

impl BpeTokenizer {
    /// Creates a byte-level tokenizer with the 256 base byte tokens and 4 special tokens.
    pub fn new_byte_level() -> Self {
        let mut vocab_bytes = Vec::with_capacity(BASE_VOCAB_SIZE);
        for b in 0..=255u8 {
            vocab_bytes.push(vec![b]);
        }
        // Special tokens: 256=<pad>, 257=<bos>, 258=<eos>, 259=<unk>
        vocab_bytes.push(Vec::new());
        vocab_bytes.push(Vec::new());
        vocab_bytes.push(Vec::new());
        vocab_bytes.push(Vec::new());

        Self {
            merges: Vec::new(),
            merge_map: HashMap::new(),
            vocab_bytes,
        }
    }

    /// Trains a byte-level BPE tokenizer on `corpus` up to `target_vocab_size`.
    pub fn train(corpus: &str, target_vocab_size: usize) -> Self {
        let mut tok = Self::new_byte_level();
        if target_vocab_size <= BASE_VOCAB_SIZE || corpus.is_empty() {
            return tok;
        }
        let num_merges = target_vocab_size - BASE_VOCAB_SIZE;
        let mut ids: Vec<usize> = corpus.as_bytes().iter().map(|&b| b as usize).collect();

        for i in 0..num_merges {
            if ids.len() < 2 {
                break;
            }
            let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
            for pair in ids.windows(2) {
                *counts.entry((pair[0], pair[1])).or_insert(0) += 1;
            }
            // Pick highest-frequency pair (tie-breaking deterministically by pair tuple)
            let best_pair = counts
                .into_iter()
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)));

            let Some((pair, count)) = best_pair else {
                break;
            };
            if count < 2 {
                break;
            }

            let new_id = BASE_VOCAB_SIZE + i;
            let mut merged_bytes = tok.vocab_bytes[pair.0].clone();
            merged_bytes.extend_from_slice(&tok.vocab_bytes[pair.1]);
            tok.vocab_bytes.push(merged_bytes);
            tok.merges.push((pair, new_id));
            tok.merge_map.insert(pair, new_id);

            ids = apply_single_merge(&ids, pair, new_id);
        }
        tok
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_bytes.len()
    }

    /// Encodes a UTF-8 string into token IDs.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids: Vec<usize> = text.as_bytes().iter().map(|&b| b as usize).collect();
        for &(pair, new_id) in &self.merges {
            if ids.len() < 2 {
                break;
            }
            ids = apply_single_merge(&ids, pair, new_id);
        }
        ids
    }

    /// Encodes `text` with optional `<bos>` and `<eos>` tokens.
    pub fn encode_with_special(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<usize> {
        let mut out = Vec::new();
        if add_bos {
            out.push(BOS_TOKEN_ID);
        }
        out.extend(self.encode(text));
        if add_eos {
            out.push(EOS_TOKEN_ID);
        }
        out
    }

    /// Decodes a slice of token IDs back into a UTF-8 `String` (ignoring special tokens).
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id < 256 || (id >= BASE_VOCAB_SIZE && id < self.vocab_bytes.len()) {
                bytes.extend_from_slice(&self.vocab_bytes[id]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Encodes `text` directly into a `[1, seq_len]` `I64` [`Tensor`].
    pub fn encode_tensor(&self, text: &str) -> Result<Tensor> {
        let ids: Vec<i64> = self.encode(text).into_iter().map(|x| x as i64).collect();
        let len = ids.len().max(1);
        let ids = if ids.is_empty() {
            vec![PAD_TOKEN_ID as i64]
        } else {
            ids
        };
        Tensor::from_vec(ids, &[1, len])
    }

    /// Encodes a batch of strings with right-padding (`PAD_TOKEN_ID`), returning
    /// `(input_ids: [batch, max_len] (I64), attention_mask: [batch, max_len] (F32))`.
    pub fn encode_batch_padded(
        &self,
        texts: &[&str],
        max_len: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        let encoded: Vec<Vec<usize>> = texts.iter().map(|t| self.encode(t)).collect();
        let target_len = max_len
            .unwrap_or_else(|| encoded.iter().map(Vec::len).max().unwrap_or(1))
            .max(1);
        let b = texts.len();
        // Refuse overflowing/giant `batch * max_len` before the two allocs below.
        let n = crate::limits::check_elements("encode_batch_padded", &[b, target_len])?;

        let mut batch_ids = vec![PAD_TOKEN_ID as i64; n];
        let mut mask = vec![0.0f32; n];

        for (row, seq) in encoded.iter().enumerate() {
            let take = seq.len().min(target_len);
            for col in 0..take {
                batch_ids[row * target_len + col] = seq[col] as i64;
                mask[row * target_len + col] = 1.0;
            }
        }

        let ids_t = Tensor::from_vec(batch_ids, &[b, target_len])?;
        let mask_t = Tensor::from_vec(mask, &[b, target_len])?;
        Ok((ids_t, mask_t))
    }
}

fn apply_single_merge(ids: &[usize], pair: (usize, usize), new_id: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == pair.0 && ids[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

/// Learns character-level BPE merges over a word-frequency table (the Python `BPETokenizer.train` loop).
///
/// `words` holds each distinct word as its symbol list with its corpus count, in first-occurrence order.
/// `vocab` is the current vocabulary; merges stop once it reaches `max_vocab_size` (a merge whose result is
/// already in the vocabulary adds no entry). Each round takes the pair with the highest count, ties going to
/// the pair seen first when scanning words in order and positions left to right, and requires
/// `count >= min_freq`. Returns the merges in order.
// ponytail: recounts every pair each round, O(merges * total symbols); incremental pair counts if this is
// ever the bottleneck (the tie order must then be tracked explicitly).
pub fn train_word_merges(
    words: &[(Vec<String>, u64)],
    vocab: &[String],
    max_vocab_size: usize,
    min_freq: u64,
) -> Vec<(String, String)> {
    let mut sym_ids: HashMap<String, u32> = HashMap::new();
    let mut syms: Vec<String> = Vec::new();
    let intern = |s: &str, sym_ids: &mut HashMap<String, u32>, syms: &mut Vec<String>| -> u32 {
        if let Some(&id) = sym_ids.get(s) {
            return id;
        }
        let id = syms.len() as u32;
        syms.push(s.to_string());
        sym_ids.insert(s.to_string(), id);
        id
    };
    let mut splits: Vec<(Vec<u32>, u64)> = words
        .iter()
        .map(|(w, c)| (w.iter().map(|s| intern(s, &mut sym_ids, &mut syms)).collect(), *c))
        .collect();
    let mut in_vocab: std::collections::HashSet<String> = vocab.iter().cloned().collect();
    let mut merges = Vec::new();

    while in_vocab.len() < max_vocab_size {
        // pair -> (count, first-seen order)
        let mut counts: HashMap<(u32, u32), (u64, usize)> = HashMap::new();
        for (w, c) in &splits {
            for pair in w.windows(2) {
                let next = counts.len();
                counts.entry((pair[0], pair[1])).or_insert((0, next)).0 += c;
            }
        }
        let best = counts
            .iter()
            .filter(|(_, v)| v.0 >= min_freq)
            .max_by(|(_, x), (_, y)| x.0.cmp(&y.0).then(y.1.cmp(&x.1)));
        let Some((&(a, b), _)) = best else {
            break;
        };
        let merged = format!("{}{}", syms[a as usize], syms[b as usize]);
        merges.push((syms[a as usize].clone(), syms[b as usize].clone()));
        let new_id = intern(&merged, &mut sym_ids, &mut syms);
        in_vocab.insert(merged);
        for (w, _) in &mut splits {
            if w.len() < 2 {
                continue;
            }
            let mut out = Vec::with_capacity(w.len());
            let mut i = 0;
            while i < w.len() {
                if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(w[i]);
                    i += 1;
                }
            }
            *w = out;
        }
    }
    merges
}

#[cfg(test)]
mod word_merge_tests {
    use super::train_word_merges;

    fn chars(w: &str) -> Vec<String> {
        w.chars().map(|c| c.to_string()).collect()
    }

    #[test]
    fn word_merges_follow_count_then_first_seen_order() {
        let words = vec![(chars("abab"), 2), (chars("ba"), 3)];
        let vocab: Vec<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
        // round 1: (a,b)=4 seen first, (b,a)=2+3=5 wins; round 2 on [a,ba,b] / [ba]: (a,ba)=2 before (ba,b)=2
        let m = train_word_merges(&words, &vocab, 4, 1);
        assert_eq!(m, vec![("b".into(), "a".into()), ("a".into(), "ba".into())]);
        // min_freq above every count stops immediately
        assert!(train_word_merges(&words, &vocab, 10, 6).is_empty());
    }
}
