use crate::types::{top_rank, Card, Player, ShapeSet, SuitMask};

/// Sentinel value in `TTEntry::best_move` indicating no move is stored.
pub const NO_MOVE: u8 = 255;

/// Deterministic SplitMix64 state step (const-compatible).
#[inline]
const fn splitmix64_next(state: u64) -> (u64, u64) {
    let next_state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (next_state, splitmix64_mix(next_state))
}

/// SplitMix64 finalizer / avalanche mixer.
#[inline]
const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Precomputed Zobrist keys for DDS-style partition bucket hashing.
pub struct ZobristKeys {
    /// Side to lead the current trick (`Player::index()` in `0..4`).
    pub lead: [u64; 4],
    /// Remaining card count per suit for each owner bucket: `[owner][suit][len]`.
    /// - `0` = North
    /// - `1` = South
    /// - `2` = Pinned East
    /// - `3` = Pinned West
    /// - `4` = Floating (unassigned opponent cards)
    pub owner_len: [[[u64; 16]; 4]; 5],
    /// East's played card count per suit: `[suit][count]` (`count` in `0..=13`, padded to 16 for mask indexing).
    pub played_e: [[u64; 16]; 4],
    /// Per-word salts for mixing the 5 `u64` words of `ShapeSet`.
    pub shape_salt: [u64; 5],
    /// Per-word odd multipliers for mixing the 5 `u64` words of `ShapeSet`.
    pub shape_mult: [u64; 5],
}

impl ZobristKeys {
    const SEED: u64 = 0x5355_5245_5452_4943; // "SURETRIC"

    const fn generate() -> Self {
        let mut s = Self::SEED;

        let mut lead = [0u64; 4];
        let mut i = 0;
        while i < 4 {
            let (ns, v) = splitmix64_next(s);
            s = ns;
            lead[i] = v;
            i += 1;
        }

        let mut owner_len = [[[0u64; 16]; 4]; 5];
        let mut owner = 0;
        while owner < 5 {
            let mut suit = 0;
            while suit < 4 {
                let mut len = 0;
                while len < 14 {
                    let (ns, v) = splitmix64_next(s);
                    s = ns;
                    owner_len[owner][suit][len] = v;
                    len += 1;
                }
                suit += 1;
            }
            owner += 1;
        }

        let mut played_e = [[0u64; 16]; 4];
        let mut suit = 0;
        while suit < 4 {
            let mut cnt = 0;
            while cnt < 14 {
                let (ns, v) = splitmix64_next(s);
                s = ns;
                played_e[suit][cnt] = v;
                cnt += 1;
            }
            suit += 1;
        }

        let mut shape_salt = [0u64; 5];
        let mut shape_mult = [0u64; 5];
        let mut w = 0;
        while w < 5 {
            let (ns1, salt) = splitmix64_next(s);
            let (ns2, mult) = splitmix64_next(ns1);
            s = ns2;
            shape_salt[w] = salt;
            // Ensure multiplier is odd so multiplication is bijective mod 2^64.
            shape_mult[w] = mult | 1;
            w += 1;
        }

        Self {
            lead,
            owner_len,
            played_e,
            shape_salt,
            shape_mult,
        }
    }
}

/// Global compile-time Zobrist key table.
pub static ZOBRIST: ZobristKeys = ZobristKeys::generate();

#[inline(always)]
pub(crate) fn hash_shape_set(shapes: &ShapeSet) -> u64 {
    const ROTATIONS: [u32; 5] = [7, 19, 31, 43, 55];
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < 5 {
        let w = (shapes.0[i] ^ ZOBRIST.shape_salt[i]).wrapping_mul(ZOBRIST.shape_mult[i]);
        acc ^= (w ^ (w >> 31)).rotate_left(ROTATIONS[i]);
        i += 1;
    }
    splitmix64_mix(acc)
}

/// Hashes two-branch conditional metadata (`cond_shapes` plus exact per-suit cardinalities of
/// all 6 disjoint conditional-pin owner codes `5..=10`) so winning-ranks TT hits preserve exact
/// owner-code multisets below `min_rank[s]`.
#[inline]
pub(crate) fn hash_cond_state(
    cond_shapes: &ShapeSet,
    alt_e: &[SuitMask; 4],
    alt_w: &[SuitMask; 4],
    cond_e: &[SuitMask; 4],
    cond_w: &[SuitMask; 4],
) -> u64 {
    let mut acc = hash_shape_set(cond_shapes).rotate_left(17);
    let mut s = 0usize;
    while s < 4 {
        let ae = alt_e[s];
        let aw = alt_w[s];
        let ce = cond_e[s];
        let cw = cond_w[s];
        let packed = ((ce & !aw).count_ones() as u64)
            | (((cw & !ae).count_ones() as u64) << 4)
            | (((ae & !cw).count_ones() as u64) << 8)
            | (((aw & !ce).count_ones() as u64) << 12)
            | (((ae & cw).count_ones() as u64) << 16)
            | (((aw & ce).count_ones() as u64) << 20);
        if packed != 0 {
            acc ^= splitmix64_mix(packed ^ (s as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
        s += 1;
    }
    acc
}

/// Compute a 64-bit partition bucket hash for a trick-boundary state.
///
/// Individual card ranks are deliberately excluded so states with identical suit lengths,
/// shape sets, and HCP constraints share the same bucket and can match via winning-ranks
/// relative ownership.
///
/// The returned key is guaranteed to be non-zero so `0` can serve as an empty sentinel.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn compute_bucket_hash(
    lead: Player,
    ns_len: &[[u8; 4]; 2],
    pinned_e_len: &[u8; 4],
    pinned_w_len: &[u8; 4],
    floating_len: &[u8; 4],
    played_e: &[u8; 4],
    valid_shapes: &ShapeSet,
) -> u64 {
    let mut h = ZOBRIST.lead[lead.index()];

    let mut suit = 0usize;
    while suit < 4 {
        h ^= ZOBRIST.owner_len[0][suit][(ns_len[0][suit] as usize) & 15];
        h ^= ZOBRIST.owner_len[1][suit][(ns_len[1][suit] as usize) & 15];
        h ^= ZOBRIST.owner_len[2][suit][(pinned_e_len[suit] as usize) & 15];
        h ^= ZOBRIST.owner_len[3][suit][(pinned_w_len[suit] as usize) & 15];
        h ^= ZOBRIST.owner_len[4][suit][(floating_len[suit] as usize) & 15];
        h ^= ZOBRIST.played_e[suit][(played_e[suit] as usize) & 15];
        suit += 1;
    }

    h ^= hash_shape_set(valid_shapes);

    if h == 0 {
        1
    } else {
        h
    }
}

/// Pack relative-rank owners for all 4 suits (highest remaining rank at LSB, 4 bits per card,
/// `13 * 4 = 52 <= 64` bits per suit).
///
/// Owner codes:
/// - `0` = North
/// - `1` = South
/// - `2` = Pinned East (both branches)
/// - `3` = Pinned West (both branches)
/// - `4` = Floating (both branches)
/// - `5` = Branch-2 East only (`cond_e & !alt_w`)
/// - `6` = Branch-2 West only (`cond_w & !alt_e`)
/// - `7` = Branch-1 East only (`alt_e & !cond_w`)
/// - `8` = Branch-1 West only (`alt_w & !cond_e`)
/// - `9` = Branch-1 East & Branch-2 West (`alt_e & cond_w`)
/// - `10` = Branch-1 West & Branch-2 East (`alt_w & cond_e`)
///
/// Returns `(rel_owners, live)` where `live[s]` is the union of all remaining cards in suit `s`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn encode_rel_owners_with_cond(
    ns_cards: &[[SuitMask; 4]; 2],
    pinned_e: &[SuitMask; 4],
    pinned_w: &[SuitMask; 4],
    floating: &[SuitMask; 4],
    has_cond: bool,
    alt_e: &[SuitMask; 4],
    alt_w: &[SuitMask; 4],
    cond_e: &[SuitMask; 4],
    cond_w: &[SuitMask; 4],
) -> ([u64; 4], [SuitMask; 4]) {
    let (mut rel_owners, live) = encode_rel_owners(ns_cards, pinned_e, pinned_w, floating);
    if has_cond {
        for s in 0..4 {
            let live_s = live[s];
            let ae = alt_e[s];
            let aw = alt_w[s];
            let ce = cond_e[s];
            let cw = cond_w[s];
            debug_assert_eq!(ae & aw, 0, "alt_e and alt_w must be disjoint");
            debug_assert_eq!(ce & cw, 0, "cond_e and cond_w must be disjoint");
            debug_assert_eq!(ae & ce, 0, "shared East pin belongs in pinned_e");
            debug_assert_eq!(aw & cw, 0, "shared West pin belongs in pinned_w");
            let mut m = (ae | aw | ce | cw) & live_s;
            while m != 0 {
                let r = m.trailing_zeros() as u8;
                let bit = 1u16 << r;
                m &= !bit;
                let higher_mask = !((1u16 << (r + 1)) - 1);
                let idx = (live_s & higher_mask).count_ones();
                let shift = idx * 4;
                let code: u64 = if (ae & bit) != 0 {
                    if (cw & bit) != 0 { 9 } else { 7 }
                } else if (aw & bit) != 0 {
                    if (ce & bit) != 0 { 10 } else { 8 }
                } else if (ce & bit) != 0 {
                    5
                } else {
                    6
                };
                rel_owners[s] = (rel_owners[s] & !(0xFu64 << shift)) | (code << shift);
            }
        }
    }
    (rel_owners, live)
}

#[inline]
pub fn encode_rel_owners(
    ns_cards: &[[SuitMask; 4]; 2],
    pinned_e: &[SuitMask; 4],
    pinned_w: &[SuitMask; 4],
    floating: &[SuitMask; 4],
) -> ([u64; 4], [SuitMask; 4]) {
    let mut rel_owners = [0u64; 4];
    let mut live = [0u16; 4];

    let mut s = 0usize;
    while s < 4 {
        let n = ns_cards[0][s];
        let so = ns_cards[1][s];
        let pe = pinned_e[s];
        let pw = pinned_w[s];
        let fl = floating[s];
        let m = n | so | pe | pw | fl;
        live[s] = m;
        if m == 0 || m == n {
            s += 1;
            continue;
        }
        // Single-owner suit fast path (common once one side is void in a suit): 2 ops, no loop.
        let single_rep: u64 = if m == fl {
            0x4444_4444_4444_4444
        } else if m == so {
            0x1111_1111_1111_1111
        } else if m == pe {
            0x2222_2222_2222_2222
        } else if m == pw {
            0x3333_3333_3333_3333
        } else {
            0
        };
        if single_rep != 0 {
            let bits = m.count_ones() * 4;
            rel_owners[s] = single_rep & ((1u64 << bits) - 1);
            s += 1;
            continue;
        }

        // Scan lowest-to-highest while shifting left by 4 so the highest rank sits at bits 0..3
        // (avoids 15-op software `reverse_bits` on both x86-64 and wasm32).
        let b0 = so | pw;
        let b1 = pe | pw;
        let mut cur = m;
        let mut packed = 0u64;
        while cur != 0 {
            let bit = cur & cur.wrapping_neg();
            cur &= cur - 1;
            let owner = (((b0 & bit) != 0) as u64)
                | ((((b1 & bit) != 0) as u64) << 1)
                | ((((fl & bit) != 0) as u64) << 2);
            packed = (packed << 4) | owner;
        }
        rel_owners[s] = packed;
        s += 1;
    }

    (rel_owners, live)
}

/// Fast O(#pins) relative-owner specialization for multi-state unions sharing `ns_cards` and
/// `live`: given `base_ro` encoded with all opponent cards floating (owner code `4`), flips each
/// bit in `pinned_e` from `4 -> 2` (`^ 6`) and each bit in `pinned_w` from `4 -> 3` (`^ 7`).
#[inline]
pub(crate) fn patch_rel_owners_pins(
    base_ro: &[u64; 4],
    live: &[SuitMask; 4],
    pinned_e: &[SuitMask; 4],
    pinned_w: &[SuitMask; 4],
) -> [u64; 4] {
    let mut ro = *base_ro;
    let mut s = 0usize;
    while s < 4 {
        let mut pe = pinned_e[s];
        let mut pw = pinned_w[s];
        if (pe | pw) != 0 {
            let lv = live[s];
            while pe != 0 {
                let r = pe.trailing_zeros() as u8;
                pe &= pe - 1;
                let higher = !(((1u32 << (r + 1)) - 1) as u16);
                let shift = (lv & higher).count_ones() * 4;
                ro[s] ^= 6u64 << shift;
            }
            while pw != 0 {
                let r = pw.trailing_zeros() as u8;
                pw &= pw - 1;
                let higher = !(((1u32 << (r + 1)) - 1) as u16);
                let shift = (lv & higher).count_ones() * 4;
                ro[s] ^= 7u64 << shift;
            }
        }
        s += 1;
    }
    ro
}

/// Convert absolute `min_rank: [u8; 4]` (lowest rank in `0..=12` that mattered, or `13` if none)
/// into `rel_k: [u8; 4]` (number of top relative ranks in `live[s]` that must match).
///
/// When `hcp_active` is true, all live honors (`J, Q, K, A`) are conservatively included.
#[inline]
pub fn min_rank_to_rel_k(min_rank: &[u8; 4], live: &[SuitMask; 4]) -> [u8; 4] {
    let mut rel_k = [0u8; 4];
    let mut s = 0usize;
    while s < 4 {
        let k = if min_rank[s] >= 13 {
            0u8
        } else {
            let high_mask = !((1u16 << min_rank[s]) - 1);
            (live[s] & high_mask).count_ones() as u8
        };
        rel_k[s] = k;
        s += 1;
    }
    rel_k
}

/// Convert `rel_k: [u8; 4]` from a partition TT hit back into absolute `min_rank: [u8; 4]`
/// for the current state's `live[s]` cards.
#[inline]
pub fn rel_k_to_min_rank(rel_k: &[u8; 4], live: &[SuitMask; 4]) -> [u8; 4] {
    let mut min_rank = [13u8; 4];
    let mut s = 0usize;
    while s < 4 {
        let k = rel_k[s];
        if k > 0 {
            let mut m = live[s];
            let mut rem = k;
            let mut r = 0u8;
            while rem > 0 && m != 0 {
                r = top_rank(m);
                m &= !(1u16 << r);
                rem -= 1;
            }
            min_rank[s] = if rem == 0 { r } else { 0 };
        }
        s += 1;
    }
    min_rank
}

#[inline(always)]
fn rel_owners_match(a: &[u64; 4], b: &[u64; 4], rel_k: &[u8; 4]) -> bool {
    let mut s = 0usize;
    while s < 4 {
        let mask = (1u64 << (4 * (rel_k[s] as u32))) - 1;
        if ((a[s] ^ b[s]) & mask) != 0 {
            return false;
        }
        s += 1;
    }
    true
}

/// Partition transposition table entry storing winning-ranks ownership and proved bounds.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TTEntry {
    pub bucket_key: u64,
    /// Packed 4-bit relative-rank owners for each suit (highest rank at LSB, `<= 52` bits).
    pub rel_owners: [u64; 4],
    /// Number of top relative ranks in each suit that mattered (`0..=13`).
    pub rel_k: [u8; 4],
    /// Proved lower bound on remaining NS tricks from this partition (`0..=13`).
    /// Packed `(lower & 0xF) | (upper << 4)` remaining NS trick bounds (`0..=13` each).
    bounds: u8,
    /// Best move as `Card.0`, or `NO_MOVE` (`255`) if none.
    pub best_move: u8,
    /// Remaining tricks (search depth) used for replacement policy.
    pub rem_tricks: u8,
    /// Table generation stamp (`0` = empty) for O(1) `TranspositionTable::clear()`.
    epoch: u8,
}

impl TTEntry {
    pub const EMPTY: Self = Self {
        bucket_key: 0,
        rel_owners: [0; 4],
        rel_k: [0; 4],
        bounds: 13 << 4,
        best_move: NO_MOVE,
        rem_tricks: 0,
        epoch: 0,
    };

    #[inline(always)]
    const fn pack_bounds(lower: u8, upper: u8) -> u8 {
        (lower & 0x0F) | (upper << 4)
    }

    #[inline(always)]
    pub const fn lower(self) -> u8 {
        self.bounds & 0x0F
    }

    #[inline(always)]
    pub const fn upper(self) -> u8 {
        self.bounds >> 4
    }

    #[inline]
    pub const fn best_card(self) -> Option<Card> {
        if self.best_move == NO_MOVE {
            None
        } else {
            Some(Card(self.best_move))
        }
    }
}

/// Result of probing the partition transposition table.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TTProbeResult {
    /// `Some((can_make, best_card, rel_k))` if a matching partition proved a cutoff for `need_rem`.
    pub cutoff: Option<(bool, Option<Card>, [u8; 4])>,
    /// Move-ordering hint from any matching partition (even if its bounds didn't cut off).
    pub best_move: Option<Card>,
}

const WAYS: usize = 8;

/// 8-way set-associative winning-ranks partition transposition table.
pub struct TranspositionTable {
    entries: Vec<TTEntry>,
    /// Bitmask `(len - 1) & !(WAYS - 1)` indexing the first slot of each 8-entry bucket.
    mask: usize,
    epoch: u8,
    pub probes: u64,
    pub hits: u64,
}

impl TranspositionTable {
    /// Allocate the largest power-of-two table fitting in `mb` megabytes,
    /// with at least 1024 entries (128 eight-way buckets).
    pub fn new_mb(mb: usize) -> Self {
        let entry_size = std::mem::size_of::<TTEntry>();
        let max_bytes = mb.saturating_mul(1024 * 1024);
        let max_entries = max_bytes / entry_size;

        let len = if max_entries <= 1024 {
            1024
        } else {
            1usize << (usize::BITS - 1 - max_entries.leading_zeros())
        };

        Self {
            entries: vec![TTEntry::EMPTY; len],
            mask: (len - 1) & !(WAYS - 1),
            epoch: 1,
            probes: 0,
            hits: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Reset all entries and probe/hit counters in O(1) via generation stamp (full-zeroing only
    /// once every 255 clears when `epoch` wraps).
    pub fn clear(&mut self) {
        if self.epoch == u8::MAX {
            self.entries.fill(TTEntry::EMPTY);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
        self.probes = 0;
        self.hits = 0;
    }

    /// Probe the 8-way bucket for `bucket_key` and `cur_rel_owners` against `need_rem`.
    #[inline]
    pub fn probe(
        &mut self,
        bucket_key: u64,
        cur_rel_owners: &[u64; 4],
        need_rem: u8,
    ) -> TTProbeResult {
        self.probes += 1;
        if bucket_key == 0 {
            return TTProbeResult {
                cutoff: None,
                best_move: None,
            };
        }

        let base = (bucket_key as usize) & self.mask;
        let epoch = self.epoch;
        let mut best_move: Option<Card> = None;

        let bucket = &self.entries[base..base + WAYS];
        for slot in bucket {
            if slot.epoch != epoch || slot.bucket_key != bucket_key {
                continue;
            }
            let lo = slot.lower();
            let hi = slot.upper();
            if lo < need_rem && hi >= need_rem && best_move.is_some() {
                continue;
            }
            if !rel_owners_match(cur_rel_owners, &slot.rel_owners, &slot.rel_k) {
                continue;
            }
            let bc = slot.best_card();
            if lo >= need_rem {
                self.hits += 1;
                return TTProbeResult {
                    cutoff: Some((true, bc, slot.rel_k)),
                    best_move: bc,
                };
            }
            if hi < need_rem {
                self.hits += 1;
                return TTProbeResult {
                    cutoff: Some((false, bc, slot.rel_k)),
                    best_move: bc,
                };
            }
            best_move = bc;
        }

        TTProbeResult {
            cutoff: None,
            best_move,
        }
    }

    /// Read-only fast check: returns `true` iff an active entry in this bucket already proves
    /// `upper < need_rem` for a matching relative-owner pattern.
    #[inline]
    pub fn probe_proven_loss(
        &self,
        bucket_key: u64,
        cur_rel_owners: &[u64; 4],
        need_rem: u8,
    ) -> bool {
        if bucket_key == 0 {
            return false;
        }
        let base = (bucket_key as usize) & self.mask;
        let epoch = self.epoch;
        for slot in &self.entries[base..base + WAYS] {
            if slot.epoch != epoch || slot.bucket_key != bucket_key || slot.upper() >= need_rem {
                continue;
            }
            if rel_owners_match(cur_rel_owners, &slot.rel_owners, &slot.rel_k) {
                return true;
            }
        }
        false
    }

    /// Store or merge a partition entry in the 8-way bucket for `bucket_key`,
    /// with generality-aware subsumption.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn store(
        &mut self,
        bucket_key: u64,
        cur_rel_owners: &[u64; 4],
        rel_k: [u8; 4],
        lower: u8,
        upper: u8,
        best_move: Option<Card>,
        rem_tricks: u8,
    ) {
        let _ = self.store_with_undo(
            bucket_key,
            cur_rel_owners,
            rel_k,
            lower,
            upper,
            best_move,
            rem_tricks,
        );
    }

    /// Like `store`, returning the overwritten `(slot_index, prev_entry)` for transactional undo.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn store_with_undo(
        &mut self,
        bucket_key: u64,
        cur_rel_owners: &[u64; 4],
        rel_k: [u8; 4],
        lower: u8,
        upper: u8,
        best_move: Option<Card>,
        rem_tricks: u8,
    ) -> Option<(usize, TTEntry)> {
        if bucket_key == 0 {
            return None;
        }

        let base = (bucket_key as usize) & self.mask;
        let epoch = self.epoch;
        let mut empty_slot: Option<usize> = None;
        let start = (self.probes as usize) & (WAYS - 1);
        let mut victim_slot = base + start;
        let mut victim_rem = u8::MAX;

        let bucket = &mut self.entries[base..base + WAYS];
        for offset in 0..WAYS {
            let rel = (start + offset) & (WAYS - 1);
            let idx = base + rel;
            let slot = &mut bucket[rel];
            if slot.epoch != epoch || slot.bucket_key == 0 {
                if empty_slot.is_none() {
                    empty_slot = Some(idx);
                }
                continue;
            }
            if slot.bucket_key == bucket_key {
                let s_lo = slot.lower();
                let s_hi = slot.upper();
                if slot.rel_k == rel_k
                    && rel_owners_match(cur_rel_owners, &slot.rel_owners, &rel_k)
                {
                    let prev = *slot;
                    slot.bounds = TTEntry::pack_bounds(s_lo.max(lower), s_hi.min(upper));
                    if let Some(c) = best_move {
                        slot.best_move = c.0;
                    }
                    slot.rem_tricks = slot.rem_tricks.max(rem_tricks);
                    return Some((idx, prev));
                }
                // Generality-aware subsumption: if our new entry is at least as general
                // (rel_k <= slot.rel_k in every suit), agrees on our rel_k, and subsumes
                // the old bound, replace that slot directly.
                if rel_k[0] <= slot.rel_k[0]
                    && rel_k[1] <= slot.rel_k[1]
                    && rel_k[2] <= slot.rel_k[2]
                    && rel_k[3] <= slot.rel_k[3]
                    && lower >= s_lo
                    && upper <= s_hi
                    && rel_owners_match(cur_rel_owners, &slot.rel_owners, &rel_k)
                {
                    let prev = *slot;
                    *slot = TTEntry {
                        bucket_key,
                        rel_owners: *cur_rel_owners,
                        rel_k,
                        bounds: TTEntry::pack_bounds(lower, upper),
                        best_move: best_move.map_or(NO_MOVE, |c| c.0),
                        rem_tricks,
                        epoch,
                    };
                    return Some((idx, prev));
                }
            }
            if slot.rem_tricks < victim_rem {
                victim_rem = slot.rem_tricks;
                victim_slot = idx;
            }
        }

        let new_entry = TTEntry {
            bucket_key,
            rel_owners: *cur_rel_owners,
            rel_k,
            bounds: TTEntry::pack_bounds(lower, upper),
            best_move: best_move.map_or(NO_MOVE, |c| c.0),
            rem_tricks,
            epoch,
        };

        let idx = empty_slot.unwrap_or(victim_slot);
        let prev = self.entries[idx];
        self.entries[idx] = new_entry;
        Some((idx, prev))
    }

    #[inline]
    pub(crate) fn restore_slot(&mut self, idx: usize, prev: TTEntry) {
        self.entries[idx] = prev;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Suit;

    fn sample_bucket() -> (
        Player,
        [[u8; 4]; 2],
        [u8; 4],
        [u8; 4],
        [u8; 4],
        [u8; 4],
        ShapeSet,
        u8,
        u8,
        [u8; 4],
        bool,
    ) {
        let lead = Player::North;
        let ns_len = [[2, 1, 0, 1], [1, 1, 1, 0]];
        let pe_len = [1, 0, 1, 0];
        let pw_len = [0, 1, 0, 1];
        let fl_len = [4, 4, 2, 1];
        let played_e = [1, 2, 0, 3];
        let mut shapes = ShapeSet::EMPTY;
        shapes.set(0);
        shapes.set(73);
        shapes.set(279);
        let fl_honors = [0b1010, 0b0001, 0b0100, 0b0000];
        (
            lead, ns_len, pe_len, pw_len, fl_len, played_e, shapes, 5, 14, fl_honors, true,
        )
    }

    #[test]
    fn bucket_hash_is_deterministic_nonzero_and_sensitive() {
        let (lead, ns, pe, pw, fl, played_e, shapes, _hmin, _hmax, _flh, _active) = sample_bucket();
        let base = compute_bucket_hash(lead, &ns, &pe, &pw, &fl, &played_e, &shapes);
        assert_ne!(base, 0);
        assert_eq!(
            base,
            compute_bucket_hash(lead, &ns, &pe, &pw, &fl, &played_e, &shapes)
        );

        // Lead change
        assert_ne!(
            base,
            compute_bucket_hash(Player::South, &ns, &pe, &pw, &fl, &played_e, &shapes)
        );

        // Suit length change
        let mut ns2 = ns;
        ns2[0][0] += 1;
        assert_ne!(
            base,
            compute_bucket_hash(lead, &ns2, &pe, &pw, &fl, &played_e, &shapes)
        );
    }

    #[test]
    fn rel_owners_encoding_and_conversion_roundtrip() {
        // Spades: A(12)=N, K(11)=Floating, Q(10)=S, 5(3)=PinnedE, 2(0)=PinnedW
        let ns = [[(1 << 12), 0, 0, 0], [(1 << 10), 0, 0, 0]];
        let pe = [(1 << 3), 0, 0, 0];
        let pw = [(1 << 0), 0, 0, 0];
        let fl = [(1 << 11), 0, 0, 0];

        let (rel, live) = encode_rel_owners(&ns, &pe, &pw, &fl);
        assert_eq!(live[0], (1 << 12) | (1 << 11) | (1 << 10) | (1 << 3) | (1 << 0));
        // Owners from highest to lowest: N(0), Fl(4), S(1), PE(2), PW(3)
        let expected = 0u64 | (4u64 << 4) | (1u64 << 8) | (2u64 << 12) | (3u64 << 16);
        assert_eq!(rel[0], expected);

        let rk = min_rank_to_rel_k(&[10, 13, 13, 13], &live);
        assert_eq!(rk, [3, 0, 0, 0]);
        let mr = rel_k_to_min_rank(&rk, &live);
        assert_eq!(mr, [10, 13, 13, 13]);
    }

    #[test]
    fn partition_tt_matches_prefix_and_4way_coexistence() {
        let mut tt = TranspositionTable::new_mb(0);
        let key = 0x1234_5678_9ABC_DEF1u64;
        let ace_spades = Card::new(Suit::Spades, 12);

        // Top 2 cards in suit 0 are N(0), S(1); lower cards differ!
        let owners_a = [0u64 | (1u64 << 4) | (2u64 << 8), 0, 0, 0];
        let owners_b = [0u64 | (1u64 << 4) | (3u64 << 8), 0, 0, 0];
        let owners_c = [1u64 | (0u64 << 4) | (2u64 << 8), 0, 0, 0];

        tt.store(key, &owners_a, [2, 0, 0, 0], 5, 13, Some(ace_spades), 7);

        // owners_b matches top-2 prefix -> cutoff hit!
        let res_b = tt.probe(key, &owners_b, 5);
        assert_eq!(res_b.cutoff, Some((true, Some(ace_spades), [2, 0, 0, 0])));

        // owners_c differs in top-2 prefix -> miss!
        let res_c = tt.probe(key, &owners_c, 5);
        assert_eq!(res_c.cutoff, None);

        // Store 3 more distinct partitions in the same 4-way bucket: all 4 coexist!
        let owners_d = [2u64 | (0u64 << 4), 0, 0, 0];
        let owners_e = [3u64 | (0u64 << 4), 0, 0, 0];
        tt.store(key, &owners_c, [2, 0, 0, 0], 0, 4, None, 7);
        tt.store(key, &owners_d, [2, 0, 0, 0], 6, 13, None, 7);
        tt.store(key, &owners_e, [2, 0, 0, 0], 0, 3, None, 7);

        assert_eq!(
            tt.probe(key, &owners_a, 5).cutoff,
            Some((true, Some(ace_spades), [2, 0, 0, 0]))
        );
        assert_eq!(
            tt.probe(key, &owners_c, 5).cutoff,
            Some((false, None, [2, 0, 0, 0]))
        );
        assert_eq!(
            tt.probe(key, &owners_d, 6).cutoff,
            Some((true, None, [2, 0, 0, 0]))
        );
        assert_eq!(
            tt.probe(key, &owners_e, 4).cutoff,
            Some((false, None, [2, 0, 0, 0]))
        );
    }

    #[test]
    fn partition_tt_8way_coexistence_and_generality_subsumption() {
        let mut tt = TranspositionTable::new_mb(0);
        let key = 0xCAFE_BABE_1234_5679u64;

        // Store 8 distinct partitions in the same 8-way bucket: all 8 coexist!
        for i in 0..8u64 {
            let owners = [(i & 3) | (((i >> 2) & 1) << 4), 0, 0, 0];
            tt.store(key, &owners, [2, 0, 0, 0], (i as u8) + 1, 13, None, 6);
        }
        for i in 0..8u64 {
            let owners = [(i & 3) | (((i >> 2) & 1) << 4), 0, 0, 0];
            assert_eq!(
                tt.probe(key, &owners, (i as u8) + 1).cutoff,
                Some((true, None, [2, 0, 0, 0]))
            );
        }

        // Now test generality-aware subsumption: a more general entry (rel_k = [1, 0, 0, 0])
        // with a subsuming bound replaces a matching more specific entry (rel_k = [2, 0, 0, 0]).
        let mut tt2 = TranspositionTable::new_mb(0);
        let specific = [0u64 | (1u64 << 4), 0, 0, 0];
        let general_other = [0u64 | (2u64 << 4), 0, 0, 0];
        tt2.store(key, &specific, [2, 0, 0, 0], 5, 13, None, 6);
        assert_eq!(tt2.probe(key, &general_other, 5).cutoff, None);

        // Store more general entry with lower=6 >= 5, upper=13 <= 13 -> subsumes `specific`.
        tt2.store(key, &specific, [1, 0, 0, 0], 6, 13, None, 6);
        assert_eq!(
            tt2.probe(key, &general_other, 6).cutoff,
            Some((true, None, [1, 0, 0, 0]))
        );
    }

    #[test]
    fn epoch_clear_wraparound_and_two_branch_owner_codes() {
        // Verify 48-byte entry size and zero stale entries across >255 O(1) epoch clears (u8 wrap).
        assert_eq!(std::mem::size_of::<TTEntry>(), 48);
        let mut tt = TranspositionTable::new_mb(0);
        let owners = [0u64 | (2u64 << 4), 0, 0, 0];
        for i in 0..520u64 {
            let key = 0x9E37_79B9_7F4A_7C15u64.wrapping_add(i & 3);
            assert_eq!(tt.probe(key, &owners, 1).cutoff, None, "stale hit after clear {i}");
            tt.store(key, &owners, [2, 0, 0, 0], 4, 4, None, 5);
            assert_eq!(tt.probe(key, &owners, 4).cutoff, Some((true, None, [2, 0, 0, 0])));
            assert_eq!(tt.probe(key, &owners, 5).cutoff, Some((false, None, [2, 0, 0, 0])));
            tt.clear();
        }

        // Verify all 6 disjoint 2-branch conditional owner codes 5..=10 and patch_rel_owners_pins.
        let ns = [[0u16; 4]; 2];
        let fl = [0x3F, 0, 0, 0]; // ranks 5..=0 from highest to lowest
        let alt_e = [(1 << 3) | (1 << 1), 0, 0, 0];  // rank 3: B1-E only (7), rank 1: B1-E & B2-W (9)
        let alt_w = [(1 << 2) | (1 << 0), 0, 0, 0];  // rank 2: B1-W only (8), rank 0: B1-W & B2-E (10)
        let cond_e = [(1 << 5) | (1 << 0), 0, 0, 0]; // rank 5: B2-E only (5), rank 0: (10)
        let cond_w = [(1 << 4) | (1 << 1), 0, 0, 0]; // rank 4: B2-W only (6), rank 1: (9)
        let (ro, live) =
            encode_rel_owners_with_cond(&ns, &[0; 4], &[0; 4], &fl, true, &alt_e, &alt_w, &cond_e, &cond_w);
        let expected =
            5u64 | (6 << 4) | (7 << 8) | (8 << 12) | (9 << 16) | (10 << 20);
        assert_eq!(ro[0], expected);
        let (base, _) = encode_rel_owners(&ns, &[0; 4], &[0; 4], &fl);
        let pe = [(1 << 5) | (1 << 1), 0, 0, 0];
        let pw = [(1 << 3) | (1 << 0), 0, 0, 0];
        let fl_rem = [fl[0] & !(pe[0] | pw[0]), 0, 0, 0];
        assert_eq!(
            patch_rel_owners_pins(&base, &live, &pe, &pw),
            encode_rel_owners(&ns, &pe, &pw, &fl_rem).0
        );
    }
}
