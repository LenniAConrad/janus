//! SHA-256 (FIPS 180-4) for identifying the files the engine loads.
//!
//! Stockfish names each network after its digest, `nn-` and the first twelve
//! hexadecimal digits of the file's SHA-256, so a digest is how a user
//! confirms that the file given as `Eval File` is the network its name claims.
//! [`Sha256`](crate::sha256::Sha256) hashes a stream in pieces,
//! [`digest`](crate::sha256::digest) a slice, and
//! [`file_digest`](crate::sha256::file_digest) a file read in bounded chunks.
//! Standard library only: the workspace has no dependencies.

use std::io::{self, Read};
use std::path::Path;

use crate::regular_file::open_regular_file;

/// A reader that hashes and counts every byte it passes on, for checking an
/// stream's identity or verifying its trailer.
pub(crate) struct HashingReader<R> {
    /// Used for the stream the bytes come from.
    inner: R,
    /// Used for the digest of every byte read so far.
    hasher: Sha256,
    /// Used for how many bytes have been read, for reporting a short image.
    consumed: u64,
}

impl<R> HashingReader<R> {
    /// Used for starting to hash what is read from `inner`.
    ///
    /// # Arguments
    ///
    /// * `inner` - the stream positioned at the first byte to hash
    ///
    /// # Returns
    ///
    /// A reader that has hashed nothing.
    pub(crate) const fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            consumed: 0,
        }
    }

    /// Returns a digest of the bytes delivered so far without consuming the reader.
    ///
    /// # Returns
    ///
    /// The SHA-256 of every byte read so far.
    pub(crate) fn digest(&self) -> [u8; 32] {
        self.hasher.clone().finalize()
    }

    /// Used for saying how long a short or overlong image was.
    ///
    /// # Returns
    ///
    /// Every byte read so far, hashed or not.
    #[cfg(janus_research_tools)]
    pub(crate) const fn consumed(&self) -> u64 {
        self.consumed
    }
}

impl<R: Read> Read for HashingReader<R> {
    /// Used for reading on, hashing and counting what was read.
    ///
    /// # Arguments
    ///
    /// * `buffer` - destination
    ///
    /// # Returns
    ///
    /// How many bytes were read; zero at the end of the stream.
    ///
    /// # Errors
    ///
    /// Returns the inner stream's error, having read nothing.
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let read = self.inner.read(buffer)?;
        self.hasher.update(&buffer[..read]);
        self.consumed += read as u64;
        Ok(read)
    }
}

/// Used for the initial hash value: the first 32 bits of the fractional parts of the
/// square roots of the first eight primes (FIPS 180-4, 5.3.3).
const INITIAL_STATE: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Used for the round constants: the first 32 bits of the fractional parts of the cube
/// roots of the first sixty-four primes (FIPS 180-4, 4.2.2).
const ROUND_CONSTANTS: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Used for the bytes in one SHA-256 message block.
const BLOCK_BYTES: usize = 64;

/// Used for the bytes read from a file per call while hashing it, bounding the buffer
/// whatever the file's size.
const FILE_CHUNK_BYTES: usize = 1 << 20;

/// Used for hashing a message that arrives in pieces.
///
/// Feeding the same bytes in any split gives the same digest as [`digest`]
/// over the whole message. The message may be at most `2^64 - 1` bits long, the
/// standard's limit.
#[derive(Clone, Debug)]
pub struct Sha256 {
    /// Used for the chaining value after every complete block absorbed so far.
    state: [u32; 8],
    /// Used for the bytes of the current partial block; only the first `buffered` count.
    block: [u8; BLOCK_BYTES],
    /// Used for the number of bytes waiting in `block`, always below [`BLOCK_BYTES`].
    buffered: usize,
    /// Used for the total message length so far, in bytes.
    length: u64,
}

impl Default for Sha256 {
    /// Used for a hasher that has absorbed nothing, the same as [`Sha256::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Used for starting a digest of an empty message.
    ///
    /// # Returns
    ///
    /// A hasher in the standard's initial state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            block: [0; BLOCK_BYTES],
            buffered: 0,
            length: 0,
        }
    }

    /// Used for absorbing the next piece of the message.
    ///
    /// # Arguments
    ///
    /// * `data` - bytes that follow everything absorbed so far
    pub fn update(&mut self, mut data: &[u8]) {
        self.length = self.length.wrapping_add(data.len() as u64);
        if self.buffered > 0 {
            let taken = data.len().min(BLOCK_BYTES - self.buffered);
            self.block[self.buffered..self.buffered + taken].copy_from_slice(&data[..taken]);
            self.buffered += taken;
            data = &data[taken..];
            if self.buffered < BLOCK_BYTES {
                return;
            }
            compress(&mut self.state, &self.block);
            self.buffered = 0;
        }
        let mut blocks = data.chunks_exact(BLOCK_BYTES);
        for block in &mut blocks {
            let mut whole = [0_u8; BLOCK_BYTES];
            whole.copy_from_slice(block);
            compress(&mut self.state, &whole);
        }
        let rest = blocks.remainder();
        self.block[..rest.len()].copy_from_slice(rest);
        self.buffered = rest.len();
    }

    /// Used for consuming the hasher, appending standard padding and returning its digest.
    ///
    /// Capture the message's bit length before padding extends the internal
    /// byte count. The padded state is discarded after encoding the digest.
    ///
    /// # Returns
    ///
    /// The 32-byte digest, big-endian as the standard writes it.
    #[must_use]
    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.length.wrapping_mul(8);
        let mut padding = [0_u8; 2 * BLOCK_BYTES];
        padding[0] = 0x80;
        // The padded message ends 8 bytes short of a block boundary, where
        // the 64-bit length goes; one or two blocks are left to absorb.
        let zeros = (BLOCK_BYTES + BLOCK_BYTES - 8 - 1 - self.buffered) % BLOCK_BYTES;
        let end = 1 + zeros;
        padding[end..end + 8].copy_from_slice(&bits.to_be_bytes());
        self.update(&padding[..end + 8]);
        debug_assert_eq!(self.buffered, 0);
        let mut digest = [0_u8; 32];
        for (bytes, word) in digest.chunks_exact_mut(4).zip(self.state) {
            bytes.copy_from_slice(&word.to_be_bytes());
        }
        digest
    }
}

/// Used for absorbing one 64-byte block into the chaining value
/// (FIPS 180-4, 6.2.2).
///
/// The message schedule is kept as a rolling window of sixteen words, and the
/// rounds are unrolled eight at a time with the working variables renamed
/// instead of shifted, which saves the eight moves a round would otherwise
/// make. Loading a network hashes some ninety megabytes, so this is the one
/// loop here that is worth the care.
///
/// # Arguments
///
/// * `state` - chaining value, updated in place
/// * `block` - the next message block
// `a` to `h` are the standard's names for the eight working variables, and
// the round macro is easiest to check against FIPS 180-4 with them.
#[allow(clippy::many_single_char_names)]
fn compress(state: &mut [u32; 8], block: &[u8; BLOCK_BYTES]) {
    let mut window = [0_u32; 16];
    for (word, bytes) in window.iter_mut().zip(block.chunks_exact(4)) {
        *word = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    // One round. From round 16 on, the schedule word it needs replaces the
    // window slot sixteen rounds old; `d` and `h` are the only variables a
    // round changes once the names have rotated.
    macro_rules! round {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $round:expr) => {
            let round: usize = $round;
            if round >= 16 {
                let early = window[(round + 1) % 16];
                let late = window[(round + 14) % 16];
                let s0 = early.rotate_right(7) ^ early.rotate_right(18) ^ (early >> 3);
                let s1 = late.rotate_right(17) ^ late.rotate_right(19) ^ (late >> 10);
                window[round % 16] = window[round % 16]
                    .wrapping_add(s0)
                    .wrapping_add(window[(round + 9) % 16])
                    .wrapping_add(s1);
            }
            let first = $h
                .wrapping_add($e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25))
                .wrapping_add(($e & $f) ^ (!$e & $g))
                .wrapping_add(ROUND_CONSTANTS[round])
                .wrapping_add(window[round % 16]);
            let second = ($a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22))
                .wrapping_add(($a & $b) ^ ($a & $c) ^ ($b & $c));
            $d = $d.wrapping_add(first);
            $h = first.wrapping_add(second);
        };
    }
    for base in (0..64).step_by(8) {
        round!(a, b, c, d, e, f, g, h, base);
        round!(h, a, b, c, d, e, f, g, base + 1);
        round!(g, h, a, b, c, d, e, f, base + 2);
        round!(f, g, h, a, b, c, d, e, base + 3);
        round!(e, f, g, h, a, b, c, d, base + 4);
        round!(d, e, f, g, h, a, b, c, base + 5);
        round!(c, d, e, f, g, h, a, b, base + 6);
        round!(b, c, d, e, f, g, h, a, base + 7);
    }
    for (value, added) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *value = value.wrapping_add(added);
    }
}

/// Used for hashing a whole message held in memory.
///
/// # Arguments
///
/// * `data` - the message
///
/// # Returns
///
/// Its 32-byte SHA-256 digest.
#[must_use]
pub fn digest(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

/// Used for hashing a file without holding it in memory.
///
/// The path must name a regular file (see [`open_regular_file`]); it is read
/// in one-mebibyte chunks.
///
/// # Arguments
///
/// * `path` - the file to hash
///
/// # Returns
///
/// The file's 32-byte SHA-256 digest.
///
/// # Errors
///
/// Returns the error of opening or reading the file, including the refusal of
/// a path that is not a regular file.
pub fn file_digest(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = open_regular_file(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = vec![0_u8; FILE_CHUNK_BYTES];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(hasher.finalize()),
            Ok(read) => hasher.update(&chunk[..read]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// Used for writing a digest the way `sha256sum` and network names do.
///
/// # Arguments
///
/// * `digest` - the digest bytes
///
/// # Returns
///
/// Sixty-four lowercase hexadecimal digits.
#[must_use]
pub fn hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut text = String::with_capacity(64);
    for byte in digest {
        // Writing to a `String` cannot fail.
        let _ = write!(text, "{byte:02x}");
    }
    text
}

// Test code asserts with unwrap and expect.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{digest, file_digest, hex, Sha256};

    /// Used for the FIPS 180-4 example messages and their digests, plus the empty message.
    const VECTORS: [(&[u8], &str); 4] = [
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
        ),
    ];

    #[test]
    fn the_standard_examples_hash_to_their_published_digests() {
        for (message, expected) in VECTORS {
            assert_eq!(hex(&digest(message)), expected);
        }
    }

    #[test]
    fn a_million_letters_a_hash_to_the_published_digest() {
        let mut hasher = Sha256::new();
        for _ in 0..1000 {
            hasher.update(&[b'a'; 1000]);
        }
        assert_eq!(
            hex(&hasher.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    /// Used for verifying that every split of a message, including at and around block and
    /// padding boundaries (55, 56, 63, 64 and 65 bytes), gives the one-shot digest.
    #[test]
    fn any_split_of_the_input_gives_the_same_digest() {
        let message: Vec<u8> = (0..200_u8).collect();
        for length in [0, 1, 55, 56, 63, 64, 65, 119, 120, 127, 128, 200] {
            let whole = digest(&message[..length]);
            for split in 0..=length {
                let mut hasher = Sha256::new();
                hasher.update(&message[..split]);
                hasher.update(&message[split..length]);
                assert_eq!(hasher.finalize(), whole, "length {length} split {split}");
            }
        }
    }

    #[test]
    fn a_file_hashes_like_its_bytes_and_a_directory_is_refused() {
        let directory = std::env::temp_dir().join(format!("janus-sha256-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("network.nnue");
        let bytes: Vec<u8> = (0..3_000_000_u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(file_digest(&path).unwrap(), digest(&bytes));
        assert!(file_digest(&directory).is_err());
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
