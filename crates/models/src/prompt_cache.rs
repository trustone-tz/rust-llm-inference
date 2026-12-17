//! Evaluated prompts kept on disk (`--prompt-cache`), so a long prefix that every conversation
//! starts with (an agent's instructions and tools) is evaluated once, not once per process and
//! conversation. A prompt is stored in blocks of [`BLOCK`] tokens, a file each, named by the hash
//! of every token up to the block's end: prompts that share only a beginning share those blocks.
//! A block holds its own positions' cache rows and, as a recurrent state (Qwen4's) can't be cut
//! back to an earlier position, that state as it was at the block's end.
//!
//! Beside them a small file says which parts of the model the prompts and replies used, such as an
//! MoE model's experts where they don't all fit in memory, for [`Model::warm`] in a later process.
//!
//! Files only ever match the model file, backend split and options they were written under. They
//! are as sensitive as the prompts they hold, so only their owner may read them.

use crate::model::{Model, Session};
use std::fs::{self, File};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Tokens per block, a multiple of every prompt slice. Qwen4-35B-A3B's recurrent state is 63 MB,
/// nearly all of a block's size, so shorter ones would cost disk for little.
const BLOCK: usize = 1024;
const MAGIC: &[u8; 8] = b"rliblk1\n";
const EXT: &str = "rliblk";

pub struct PromptCache {
    dir: PathBuf,
    max_bytes: u64,
    /// Hash of what a block's contents depend on besides the tokens.
    model: u64,
    block: usize,
}

/// Appends `b` with its length, for [`Reader::bytes`].
pub(crate) fn put(out: &mut Vec<u8>, b: &[u8]) {
    out.extend((b.len() as u64).to_le_bytes());
    out.extend(b);
}

pub(crate) fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    out.extend((4 * v.len() as u64).to_le_bytes());
    out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
}

/// Reads back what [`put`] and [`put_f32s`] wrote; `None` when the bytes aren't that.
pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let (n, rest) = self.0.split_first_chunk::<8>()?;
        let n = usize::try_from(u64::from_le_bytes(*n)).ok()?;
        let (b, rest) = rest.split_at_checked(n)?;
        self.0 = rest;
        Some(b)
    }

    /// Fills `to`, which must be as long as what was written.
    pub fn f32s(&mut self, to: &mut [f32]) -> Option<()> {
        let b = self.bytes()?;
        if b.len() != 4 * to.len() {
            return None;
        }
        for (x, b) in to.iter_mut().zip(b.as_chunks::<4>().0) {
            *x = f32::from_le_bytes(*b);
        }
        Some(())
    }
}

impl PromptCache {
    /// A cache in `dir` (made if missing) of at most `max_bytes`, for `model` loaded from
    /// `file`, with its backend attached and options set. An error if the backend can't save
    /// its state.
    pub fn open(
        dir: impl Into<PathBuf>,
        max_bytes: u64,
        model: &Model,
        file: impl AsRef<Path>,
    ) -> Result<Self, String> {
        if !model.saves_state() {
            return Err("this backend can't save a prompt's state".into());
        }
        let dir = dir.into();
        let fail = |e: io::Error| format!("{}: {e}", dir.display());
        fs::create_dir_all(&dir).map_err(fail)?;
        let file = fs::canonicalize(file).map_err(fail)?;
        let meta = fs::metadata(&file).map_err(fail)?;
        let mut h = DefaultHasher::new();
        (env!("CARGO_PKG_VERSION"), &file, meta.len()).hash(&mut h);
        meta.modified().ok().hash(&mut h);
        model.accelerator().hash(&mut h);
        (model.precise, model.coarse_acts, model.fp4_acts).hash(&mut h);
        let cache = Self {
            dir,
            max_bytes,
            model: h.finish(),
            block: BLOCK,
        };
        if let Ok(b) = fs::read(cache.usage_path()) {
            let usage: Vec<f32> =
                (b.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b))).collect();
            model.set_usage(&usage);
        }
        Ok(cache)
    }

    /// Stores blocks of `n` tokens instead.
    pub fn with_block(mut self, n: usize) -> Self {
        assert!(n > 0);
        self.block = n;
        self
    }

    fn path(&self, tokens: &[u32]) -> PathBuf {
        let mut h = DefaultHasher::new();
        (self.model, self.block, tokens).hash(&mut h);
        self.dir
            .join(format!("{:016x}-{:016x}.{EXT}", self.model, h.finish()))
    }

    fn usage_path(&self) -> PathBuf {
        self.dir.join(format!("{:016x}.usage", self.model))
    }

    /// Stores what the model's parts were used for so far, if it counts that.
    pub(crate) fn save_usage(&self, model: &Model) {
        let usage = model.usage();
        if usage.is_empty() {
            return;
        }
        let bytes: Vec<u8> = usage.iter().flat_map(|u| u.to_le_bytes()).collect();
        if let Err(e) = write_whole(&self.usage_path(), &[&bytes]) {
            eprintln!("warning: prompt cache: {}: {e}", self.dir.display());
        }
    }

    /// Loads the longest stored beginning of `prompt` into `sess` if that is more than it could
    /// go on from by itself, having `common` tokens of the prompt.
    pub(crate) fn restore(&self, model: &Model, sess: &mut Session, prompt: &[u32], common: usize) {
        // The last token is always evaluated, for its logits.
        let most = prompt.len().saturating_sub(1) / self.block;
        let paths: Vec<PathBuf> = (1..=most)
            .map(|i| self.path(&prompt[..i * self.block]))
            .take_while(|p| p.exists())
            .collect();
        if paths.len() * self.block <= sess.resume_at(common) {
            return;
        }
        model.reset_session(sess);
        if let Err(e) = self.load(model, sess, prompt, &paths) {
            eprintln!("warning: prompt cache: {e}; evaluating the prompt");
            model.reset_session(sess);
            for p in &paths {
                let _ = fs::remove_file(p);
            }
        }
    }

    fn load(
        &self,
        model: &Model,
        sess: &mut Session,
        prompt: &[u32],
        paths: &[PathBuf],
    ) -> io::Result<()> {
        let bad = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "a block doesn't hold its prompt",
            )
        };
        // Latest first, so that eviction takes a prompt's end before its beginning, without
        // which the rest is of no use.
        for p in paths.iter().rev() {
            File::options()
                .append(true)
                .open(p)?
                .set_modified(SystemTime::now())?;
        }
        for (i, p) in paths.iter().enumerate() {
            let (from, to) = (i * self.block, (i + 1) * self.block);
            let mut f = File::open(p)?;
            let mut head = vec![0; MAGIC.len() + 4 * to + 8];
            f.read_exact(&mut head)?;
            let (tokens, n) = head[MAGIC.len()..].split_at(4 * to);
            if !head.starts_with(MAGIC) || !tokens.iter().eq(&token_bytes(&prompt[..to])) {
                return Err(bad());
            }
            let n = u64::from_le_bytes(n.try_into().expect("8 bytes"));
            let mut rows = Vec::new();
            (&mut f).take(n).read_to_end(&mut rows)?;
            model.load_rows(sess, from..to, &rows).ok_or_else(bad)?;
            if i + 1 == paths.len() {
                let mut state = Vec::new();
                f.read_to_end(&mut state)?;
                model
                    .load_recurrent(sess, &prompt[..to], &state)
                    .ok_or_else(bad)?;
            }
        }
        Ok(())
    }

    /// Tokens to evaluate from position `at` before [`save`](Self::save) has a block to store.
    pub(crate) fn to_boundary(&self, at: usize) -> usize {
        self.block - at % self.block
    }

    pub(crate) fn block(&self) -> usize {
        self.block
    }

    /// Stores the block that ends at position `to`, if one does: where `sess` ends, or where its last
    /// pass had a mark ([`Model::forward_marked`]).
    pub(crate) fn save(&self, model: &Model, sess: &Session, to: usize) {
        if to == 0 || !to.is_multiple_of(self.block) {
            return;
        }
        let tokens = &sess.tokens[..to];
        let path = self.path(tokens);
        if path.exists() {
            return;
        }
        let rows = model.save_rows(sess, to - self.block..to);
        let state = model.save_recurrent(sess, to);
        let (tokens, n) = (token_bytes(tokens), (rows.len() as u64).to_le_bytes());
        let written = write_whole(&path, &[MAGIC, &tokens, &n, &rows, &state]);
        if let Err(e) = written.and_then(|()| self.evict()) {
            eprintln!("warning: prompt cache: {}: {e}", self.dir.display());
        }
    }

    /// Deletes the blocks unused for longest until the rest fit in `max_bytes`.
    fn evict(&self) -> io::Result<()> {
        let mut files = Vec::new();
        for e in fs::read_dir(&self.dir)? {
            let path = e?.path();
            if path.extension().is_some_and(|x| x == EXT) {
                let m = fs::metadata(&path)?;
                files.push((m.modified()?, m.len(), path));
            }
        }
        files.sort();
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        for (_, len, path) in files {
            if total <= self.max_bytes {
                break;
            }
            fs::remove_file(path)?;
            total -= len;
        }
        Ok(())
    }
}

fn token_bytes(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().flat_map(|t| t.to_le_bytes()).collect()
}

/// Writes the `parts` to a file that is renamed when whole, so one cut short is never read.
fn write_whole(path: &Path, parts: &[&[u8]]) -> io::Result<()> {
    let part = path.with_extension("part");
    let mut f = private(&part)?;
    parts.iter().try_for_each(|p| f.write_all(p))?;
    fs::rename(&part, path)
}

/// A new file only its owner may read.
fn private(path: &Path) -> io::Result<File> {
    let mut o = File::options();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}
