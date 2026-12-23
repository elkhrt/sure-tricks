use crate::state::{RootContext, State};
use crate::tt::NO_MOVE;
use crate::types::{top_rank, Card, Player, Suit, SuitMask};

/// Compact concrete-deal state for fast Double-Dummy solving (all 4 hands known).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DdState {
    /// Remaining cards per player: 0=N, 1=E, 2=S, 3=W.
    pub hands: [[SuitMask; 4]; 4],
    pub trump: Option<Suit>,
    pub lead: Player,
    pub trick_cards: [Card; 4],
    pub trick_len: u8,
    pub tricks_ns: u8,
    pub tricks_played: u8,
    pub cards_per_hand: u8,
}

impl DdState {
    /// Create a fresh concrete double-dummy state at trick 0.
    pub fn new(hands: [[SuitMask; 4]; 4], trump: Option<Suit>, lead: Player) -> Self {
        let cards_per_hand: u8 = hands[0].iter().map(|m| m.count_ones() as u8).sum();
        Self {
            hands,
            trump,
            lead,
            trick_cards: [Card(0); 4],
            trick_len: 0,
            tricks_ns: 0,
            tricks_played: 0,
            cards_per_hand,
        }
    }

    /// Build a `DdState` from a Sure-Tricks `State` and concrete remaining East/West hands.
    pub fn from_concrete(
        state: &State,
        ctx: &RootContext,
        east_rem: [SuitMask; 4],
        west_rem: [SuitMask; 4],
    ) -> Self {
        Self {
            hands: [state.ns_cards[0], east_rem, state.ns_cards[1], west_rem],
            trump: ctx.trump,
            lead: state.lead,
            trick_cards: state.trick_cards,
            trick_len: state.trick_len,
            tricks_ns: state.tricks_ns,
            tricks_played: state.tricks_played,
            cards_per_hand: ctx.cards_per_hand,
        }
    }

    /// Player whose turn it is to play next.
    #[inline(always)]
    pub fn current_player(&self) -> Player {
        Player::from_usize(self.lead.index() + self.trick_len as usize)
    }

    /// Number of tricks remaining to be completed (including any in-progress trick).
    #[inline(always)]
    pub fn remaining_tricks(&self) -> u8 {
        self.cards_per_hand.saturating_sub(self.tricks_played)
    }

    /// Play `card` for `self.current_player()`, resolving the trick if `trick_len` reaches 4.
    /// Returns `None` if the player does not hold `card` or fails to follow suit.
    #[inline]
    pub fn apply_move(&self, card: Card) -> Option<Self> {
        let p = self.current_player().index();
        let s = card.suit_idx();
        let bit = card.bit();

        if (self.hands[p][s] & bit) == 0 {
            return None;
        }
        if self.trick_len > 0 {
            let ls = self.trick_cards[0].suit_idx();
            if s != ls && self.hands[p][ls] != 0 {
                return None;
            }
        }

        Some(self.apply_move_unchecked(p, s, bit, card))
    }

    #[inline(always)]
    fn apply_move_unchecked(&self, p: usize, s: usize, bit: SuitMask, card: Card) -> Self {
        let mut next = *self;
        next.hands[p][s] &= !bit;
        let tl = next.trick_len as usize;
        next.trick_cards[tl] = card;
        if tl == 3 {
            let winner = trick_winner(next.lead, &next.trick_cards, next.trump);
            next.lead = winner;
            next.trick_len = 0;
            next.tricks_played += 1;
            next.tricks_ns += winner.is_declarer_side() as u8;
        } else {
            next.trick_len = (tl + 1) as u8;
        }
        next
    }

    /// Generate all legal moves for `self.current_player()` without equivalence collapsing.
    pub fn legal_moves_all(&self, out: &mut Vec<Card>) {
        out.clear();
        let p = self.current_player().index();
        let hand = &self.hands[p];

        if self.trick_len > 0 {
            let ls = self.trick_cards[0].suit_idx();
            if hand[ls] != 0 {
                push_all_cards(ls, hand[ls], out);
                return;
            }
        }
        for (s, &mask) in hand.iter().enumerate() {
            if mask != 0 {
                push_all_cards(s, mask, out);
            }
        }
    }

    /// Generate legal moves with 1-hand touching-rank equivalence collapsing relative to all
    /// live cards in each suit (including cards already played in the current trick).
    pub fn legal_moves_equiv(&self, out: &mut Vec<Card>) {
        out.clear();
        let mut buf = [Card(0); 13];
        let mut run_tops = [0u8; 13];
        let n = self.legal_moves_equiv_buf(&mut buf, &mut run_tops);
        out.extend_from_slice(&buf[..n]);
    }

    /// Stack-allocated equivalence-collapsed legal move generator (zero heap allocations).
    ///
    /// Emits the **lowest** rank of each touching run in `hand[s]` relative to all other
    /// live cards (including cards already played in the current trick), and writes the
    /// **highest** rank of each touching run into `run_tops`.
    ///
    /// When an all-moves node (failing OR node or succeeding AND node) relies on skipping
    /// higher touching cards `(c.rank()..=run_top]`, if `child_min_rank[s] <= run_top`
    /// then at least one skipped card was relevant to the proof, so `child_min_rank[s]`
    /// must be lowered to `c.rank()` to preserve touching-run soundness in the partition TT.
    #[inline]
    fn legal_moves_equiv_buf(&self, buf: &mut [Card; 13], run_tops: &mut [u8; 13]) -> usize {
        let p = self.current_player().index();
        let hand = &self.hands[p];
        let mut len = 0usize;

        if self.trick_len > 0 {
            let ls = self.trick_cards[0].suit_idx();
            if hand[ls] != 0 {
                let others = self.others_live_in_suit(p, ls);
                push_equiv_suit_buf(ls, hand[ls], others, buf, run_tops, &mut len);
                return len;
            }
        }

        for s in 0..4 {
            let mask = hand[s];
            if mask != 0 {
                let others = self.others_live_in_suit(p, s);
                push_equiv_suit_buf(s, mask, others, buf, run_tops, &mut len);
            }
        }
        len
    }

    #[inline(always)]
    fn others_live_in_suit(&self, p: usize, s: usize) -> SuitMask {
        let mut others = (self.hands[0][s]
            | self.hands[1][s]
            | self.hands[2][s]
            | self.hands[3][s])
            & !self.hands[p][s];
        for i in 0..self.trick_len as usize {
            let tc = self.trick_cards[i];
            if tc.suit_idx() == s {
                others |= tc.bit();
            }
        }
        others
    }
}

#[inline]
fn push_all_cards(s: usize, mut mask: SuitMask, out: &mut Vec<Card>) {
    let suit = Suit::from_usize(s);
    while mask != 0 {
        let r = top_rank(mask);
        mask &= !(1u16 << r);
        out.push(Card::new(suit, r));
    }
}

/// Emit the lowest rank of each touching run in `hand_s` relative to `others`,
/// recording the highest rank of each run in `run_tops`.
#[inline]
fn push_equiv_suit_buf(
    s: usize,
    mut hand_s: SuitMask,
    others: SuitMask,
    buf: &mut [Card; 13],
    run_tops: &mut [u8; 13],
    len: &mut usize,
) {
    let suit = Suit::from_usize(s);
    let mut prev_r = 13u8;

    while hand_s != 0 {
        let r = hand_s.trailing_zeros() as u8;
        hand_s &= hand_s - 1;

        if prev_r == 13 {
            buf[*len] = Card::new(suit, r);
            run_tops[*len] = r;
            *len += 1;
        } else {
            let between = ((1u16 << r) - 1) & !((1u16 << (prev_r + 1)) - 1);
            if (others & between) != 0 {
                buf[*len] = Card::new(suit, r);
                run_tops[*len] = r;
                *len += 1;
            } else {
                // `r` is touching `prev_r` (no card of any other player lies between them).
                run_tops[*len - 1] = r;
            }
        }
        prev_r = r;
    }
}

// ============================================================================
// Dynamic Pooled-Arena Partition Transposition Table (Haglund TransTableL-style)
// ============================================================================

const TT_EMPTY: u32 = u32::MAX;
const TT_MAX_CHAIN: usize = 512;

#[derive(Copy, Clone)]
struct DdTTNode {
    bucket_key: u64,
    /// 2-bit relative-rank owner per live card (highest rank at LSB; max 13*2 = 26 bits).
    /// Owner codes: `0=N, 1=E, 2=S, 3=W`.
    rel_owners: [u32; 4],
    /// Number of top relative ranks in each suit that mattered (`0..=13`).
    rel_k: [u8; 4],
    lower: u8,
    upper: u8,
    best_move: u8,
    rem_tricks: u8,
    next: u32,
}

const _: () = assert!(std::mem::size_of::<DdTTNode>() == 40);

impl DdTTNode {
    const EMPTY: Self = Self {
        bucket_key: 0,
        rel_owners: [0; 4],
        rel_k: [0; 4],
        lower: 0,
        upper: 13,
        best_move: NO_MOVE,
        rem_tricks: 0,
        next: TT_EMPTY,
    };

    #[inline(always)]
    const fn best_card(self) -> Option<Card> {
        if self.best_move == NO_MOVE {
            None
        } else {
            Some(Card(self.best_move))
        }
    }
}

struct DdTTProbe {
    cutoff: Option<(bool, Option<Card>, [u8; 4])>,
    best_move: Option<Card>,
}

struct DdTranspositionTable {
    buckets: Vec<u32>,
    bucket_epoch: Vec<u16>,
    mask: usize,
    epoch: u16,
    pool: Vec<DdTTNode>,
    len: usize,
}

impl DdTranspositionTable {
    fn new_mb(mb: usize) -> Self {
        let max_bytes = mb.max(1).saturating_mul(1024 * 1024);
        let node_size = std::mem::size_of::<DdTTNode>();

        // Reserve ~1/16 of budget for the power-of-two bucket directory.
        let target_buckets = (max_bytes / 16 / std::mem::size_of::<u32>()).max(1024);
        let num_buckets = 1usize << (usize::BITS - 1 - target_buckets.leading_zeros());
        let dir_bytes = num_buckets * (std::mem::size_of::<u32>() + std::mem::size_of::<u16>());
        let pool_cap = ((max_bytes.saturating_sub(dir_bytes)) / node_size).max(4096);

        Self {
            buckets: vec![TT_EMPTY; num_buckets],
            bucket_epoch: vec![0; num_buckets],
            mask: num_buckets - 1,
            epoch: 1,
            pool: vec![DdTTNode::EMPTY; pool_cap],
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.epoch == u16::MAX {
            self.bucket_epoch.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
        self.len = 0;
    }

    #[inline]
    fn probe(&self, bucket_key: u64, cur_rel_owners: &[u32; 4], need_rem: u8) -> DdTTProbe {
        let b_idx = (bucket_key as usize) & self.mask;
        let mut cur = if self.bucket_epoch[b_idx] == self.epoch {
            self.buckets[b_idx]
        } else {
            TT_EMPTY
        };
        let mut best_move: Option<Card> = None;

        while cur != TT_EMPTY {
            let node = &self.pool[cur as usize];
            if node.bucket_key == bucket_key {
                let lo_cut = node.lower >= need_rem;
                let hi_cut = node.upper < need_rem;
                if (lo_cut || hi_cut || (best_move.is_none() && node.best_move != NO_MOVE))
                    && dd_rel_owners_match(cur_rel_owners, &node.rel_owners, &node.rel_k)
                {
                    if lo_cut || hi_cut {
                        let bc = node.best_card();
                        return DdTTProbe {
                            cutoff: Some((lo_cut, bc, node.rel_k)),
                            best_move: bc,
                        };
                    }
                    best_move = node.best_card();
                }
            }
            cur = node.next;
        }

        DdTTProbe {
            cutoff: None,
            best_move,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn store(
        &mut self,
        bucket_key: u64,
        cur_rel_owners: &[u32; 4],
        rel_k: [u8; 4],
        lower: u8,
        upper: u8,
        best_move: Option<Card>,
        rem_tricks: u8,
    ) {
        let b_idx = (bucket_key as usize) & self.mask;
        let mut cur = if self.bucket_epoch[b_idx] == self.epoch {
            self.buckets[b_idx]
        } else {
            TT_EMPTY
        };
        let mut chain_len = 0usize;
        let mut victim_idx = cur;
        let mut victim_rem = u8::MAX;

        while cur != TT_EMPTY {
            let idx = cur as usize;
            let node = &mut self.pool[idx];
            if node.bucket_key == bucket_key {
                if node.rel_k == rel_k
                    && dd_rel_owners_match(cur_rel_owners, &node.rel_owners, &rel_k)
                {
                    node.lower = node.lower.max(lower);
                    node.upper = node.upper.min(upper);
                    if let Some(c) = best_move {
                        node.best_move = c.0;
                    }
                    node.rem_tricks = node.rem_tricks.max(rem_tricks);
                    return;
                }
                // Generality-aware subsumption: if our new entry is at least as general
                // (rel_k <= node.rel_k in every suit), agrees on our rel_k, and subsumes
                // the old bound, replace that node in-place.
                if rel_k[0] <= node.rel_k[0]
                    && rel_k[1] <= node.rel_k[1]
                    && rel_k[2] <= node.rel_k[2]
                    && rel_k[3] <= node.rel_k[3]
                    && lower >= node.lower
                    && upper <= node.upper
                    && dd_rel_owners_match(cur_rel_owners, &node.rel_owners, &rel_k)
                {
                    node.rel_owners = *cur_rel_owners;
                    node.rel_k = rel_k;
                    node.lower = lower;
                    node.upper = upper;
                    node.best_move = best_move.map_or(NO_MOVE, |c| c.0);
                    node.rem_tricks = rem_tricks;
                    return;
                }
            }
            if node.rem_tricks <= victim_rem {
                victim_rem = node.rem_tricks;
                victim_idx = cur;
            }
            chain_len += 1;
            cur = node.next;
        }

        if chain_len >= TT_MAX_CHAIN {
            let v = &mut self.pool[victim_idx as usize];
            v.bucket_key = bucket_key;
            v.rel_owners = *cur_rel_owners;
            v.rel_k = rel_k;
            v.lower = lower;
            v.upper = upper;
            v.best_move = best_move.map_or(NO_MOVE, |c| c.0);
            v.rem_tricks = rem_tricks;
            return;
        }

        if self.len >= self.pool.len() {
            // Fast O(1) epoch reset when arena is full.
            self.clear();
        }

        let new_idx = self.len as u32;
        self.len += 1;
        let head = if self.bucket_epoch[b_idx] == self.epoch {
            self.buckets[b_idx]
        } else {
            self.bucket_epoch[b_idx] = self.epoch;
            TT_EMPTY
        };
        self.pool[new_idx as usize] = DdTTNode {
            bucket_key,
            rel_owners: *cur_rel_owners,
            rel_k,
            lower,
            upper,
            best_move: best_move.map_or(NO_MOVE, |c| c.0),
            rem_tricks,
            next: head,
        };
        self.buckets[b_idx] = new_idx;
    }
}

/// Super-fast bucket hash over `(trump, lead, hand_lengths[4][4])` packed into 16 nibbles.
#[inline(always)]
fn dd_bucket_hash(trump: Option<Suit>, lead: Player, hands: &[[SuitMask; 4]; 4]) -> u64 {
    const LEAD_SALTS: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xBF58_476D_1CE4_E5B9,
        0x94D0_49BB_1331_11EB,
        0x517C_C1B7_2722_0A95,
    ];
    const TRUMP_SALTS: [u64; 5] = [
        0x243F_6A88_85A3_08D3,
        0x1319_8A2E_0370_7344,
        0xA409_3822_299F_31D0,
        0x082E_FA98_EC4E_6C89,
        0x4528_21E6_38D0_1377,
    ];

    let packed: u64 = (hands[0][0].count_ones() as u64)
        | ((hands[0][1].count_ones() as u64) << 4)
        | ((hands[0][2].count_ones() as u64) << 8)
        | ((hands[0][3].count_ones() as u64) << 12)
        | ((hands[1][0].count_ones() as u64) << 16)
        | ((hands[1][1].count_ones() as u64) << 20)
        | ((hands[1][2].count_ones() as u64) << 24)
        | ((hands[1][3].count_ones() as u64) << 28)
        | ((hands[2][0].count_ones() as u64) << 32)
        | ((hands[2][1].count_ones() as u64) << 36)
        | ((hands[2][2].count_ones() as u64) << 40)
        | ((hands[2][3].count_ones() as u64) << 44)
        | ((hands[3][0].count_ones() as u64) << 48)
        | ((hands[3][1].count_ones() as u64) << 52)
        | ((hands[3][2].count_ones() as u64) << 56)
        | ((hands[3][3].count_ones() as u64) << 60);

    let trump_idx = match trump {
        None => 4,
        Some(t) => t.index(),
    };

    let mut z = packed ^ LEAD_SALTS[lead.index()] ^ TRUMP_SALTS[trump_idx];
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z == 0 {
        1
    } else {
        z
    }
}

/// Encode each suit's live cards highest-to-lowest with 2 bits per card (`0=N, 1=E, 2=S, 3=W`).
#[inline(always)]
fn encode_dd_rel_owners(hands: &[[SuitMask; 4]; 4]) -> ([u32; 4], [SuitMask; 4]) {
    let mut rel_owners = [0u32; 4];
    let mut live = [0u16; 4];

    let mut s = 0usize;
    while s < 4 {
        let h0 = hands[0][s];
        let h1 = hands[1][s];
        let h2 = hands[2][s];
        let h3 = hands[3][s];
        let mut m = h0 | h1 | h2 | h3;
        live[s] = m;
        if m == 0 || m == h0 {
            s += 1;
            continue;
        }
        let single_rep: u32 = if m == h1 {
            0x5555_5555
        } else if m == h2 {
            0xAAAA_AAAA
        } else if m == h3 {
            0xFFFF_FFFF
        } else {
            0
        };
        if single_rep != 0 {
            rel_owners[s] = single_rep & ((1u32 << (m.count_ones() * 2)) - 1);
            s += 1;
            continue;
        }
        let odd = h1 | h3;
        let hi2 = h2 | h3;

        // Scan lowest-to-highest while shifting left by 2 so the highest card sits at bits 0..1.
        let mut packed = 0u32;
        while m != 0 {
            let bit = m & m.wrapping_neg();
            m &= m - 1;
            let owner = (((odd & bit) != 0) as u32) | ((((hi2 & bit) != 0) as u32) << 1);
            packed = (packed << 2) | owner;
        }
        rel_owners[s] = packed;
        s += 1;
    }

    (rel_owners, live)
}

#[inline(always)]
fn dd_rel_owners_match(a: &[u32; 4], b: &[u32; 4], rel_k: &[u8; 4]) -> bool {
    let mut s = 0usize;
    while s < 4 {
        let bits = (rel_k[s] as u32) << 1;
        let mask = (1u32 << bits) - 1;
        if (a[s] & mask) != (b[s] & mask) {
            return false;
        }
        s += 1;
    }
    true
}

#[inline(always)]
fn dd_min_rank_to_rel_k(min_rank: &[u8; 4], live: &[SuitMask; 4]) -> [u8; 4] {
    let mut rel_k = [0u8; 4];
    let mut s = 0usize;
    while s < 4 {
        rel_k[s] = if min_rank[s] >= 13 {
            0
        } else {
            (live[s] >> min_rank[s]).count_ones() as u8
        };
        s += 1;
    }
    rel_k
}

#[inline]
fn dd_rel_k_to_min_rank(rel_k: &[u8; 4], live: &[SuitMask; 4]) -> [u8; 4] {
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

// ============================================================================
// Fast Concrete QuickTricks (100% Sound)
// ============================================================================

#[inline(always)]
fn count_top_winners(winner_mask: SuitMask, other_mask: SuitMask) -> u8 {
    if winner_mask == 0 {
        return 0;
    }
    if other_mask == 0 {
        return winner_mask.count_ones() as u8;
    }
    let threshold = top_rank(other_mask);
    (winner_mask >> (threshold + 1)).count_ones() as u8
}

#[inline]
fn remove_top_k(mut m: SuitMask, k: u8) -> SuitMask {
    for _ in 0..k {
        let r = top_rank(m);
        m &= !(1u16 << r);
    }
    m
}

#[inline]
fn remove_low_k(mut m: SuitMask, k: u8) -> SuitMask {
    for _ in 0..k {
        m &= m - 1;
    }
    m
}

#[inline(always)]
fn nth_top_rank(mut m: SuitMask, mut k: u8) -> u8 {
    let mut r = 13u8;
    while k > 0 && m != 0 {
        r = top_rank(m);
        m &= !(1u16 << r);
        k -= 1;
    }
    r
}

#[inline]
fn cash_leader_only(
    leader: &[SuitMask; 4],
    partner: &[SuitMask; 4],
    opp: &[SuitMask; 4],
    safe: &[u8; 4],
    trump: Option<Suit>,
    need_tricks: u8,
) -> (u8, [u8; 4], [u8; 4]) {
    let mut c = [0u8; 4];
    let mut has_others = [false; 4];
    for s in 0..4 {
        let others = partner[s] | opp[s];
        has_others[s] = others != 0;
        c[s] = count_top_winners(leader[s], others).min(safe[s]);
    }
    let tricks = match trump {
        None => c[0] + c[1] + c[2] + c[3],
        Some(t) => {
            let ti = t.index();
            let mut side_sum = 0u8;
            let mut p_non_trump = 0u8;
            for s in 0..4 {
                if s != ti {
                    side_sum += c[s];
                    p_non_trump += partner[s].count_ones() as u8;
                }
            }
            let c_t = c[ti];
            if side_sum <= p_non_trump {
                side_sum + c_t
            } else {
                p_non_trump + c_t.max(1)
            }
        }
    };

    // Build a minimal `min_rank` witness covering at most `need_tricks` winners
    // (preferring rank-free suits where `others == 0` first to keep `rel_k` tiny).
    let mut mr = [13u8; 4];
    if tricks == 0 || need_tricks == 0 {
        return (tricks, mr, c);
    }

    let mut rem_need = need_tricks.min(tricks);

    // First consume rank-free winners (`!has_others[s]`), which require `mr[s] = 13`.
    match trump {
        None => {
            for s in 0..4 {
                if !has_others[s] && c[s] > 0 {
                    let take = c[s].min(rem_need);
                    rem_need -= take;
                    if rem_need == 0 {
                        return (tricks, mr, c);
                    }
                }
            }
            for s in 0..4 {
                if has_others[s] && c[s] > 0 {
                    let take = c[s].min(rem_need);
                    mr[s] = nth_top_rank(leader[s], take);
                    rem_need -= take;
                    if rem_need == 0 {
                        return (tricks, mr, c);
                    }
                }
            }
        }
        Some(t) => {
            let ti = t.index();
            // Trumps can always be cashed first without partner ruffing them.
            if c[ti] > 0 {
                let take = c[ti].min(rem_need);
                if has_others[ti] {
                    mr[ti] = nth_top_rank(leader[ti], take);
                }
                rem_need -= take;
                if rem_need == 0 {
                    return (tricks, mr, c);
                }
            }
            // Side-suit cashers (partner may ruff the (p_non_trump+1)-th if c[ti] == 0).
            for s in 0..4 {
                if s != ti && !has_others[s] && c[s] > 0 {
                    let take = c[s].min(rem_need);
                    rem_need -= take;
                    if rem_need == 0 {
                        return (tricks, mr, c);
                    }
                }
            }
            for s in 0..4 {
                if s != ti && has_others[s] && c[s] > 0 {
                    let take = c[s].min(rem_need);
                    mr[s] = nth_top_rank(leader[s], take);
                    rem_need -= take;
                    if rem_need == 0 {
                        return (tricks, mr, c);
                    }
                }
            }
        }
    }

    (tricks, mr, c)
}

/// Computes a provably sound lower bound on immediate tricks the side on lead can take
/// at trick start (`state.trick_len == 0`), together with the exact `min_rank` witness
/// for partition TT soundness.
///
/// Accounts for:
/// 1. Leader's safe top cashers (in NT, trump, and side suits where neither opponent can ruff).
/// 2. Safe pre-cashers + crossing to partner + partner's safe top cashers.
/// 3. Immediate safe ruffs and alternating cross-ruffs in trump contracts.
fn quick_tricks(state: &DdState, rem: u8, need_tricks: u8) -> (u8, [u8; 4]) {
    let l_idx = state.lead.index();
    let p_idx = (l_idx + 2) & 3;
    let o1_idx = (l_idx + 1) & 3;
    let o2_idx = (l_idx + 3) & 3;

    let leader = &state.hands[l_idx];
    let partner = &state.hands[p_idx];
    let opp1 = &state.hands[o1_idx];
    let opp2 = &state.hands[o2_idx];

    let opp = [
        opp1[0] | opp2[0],
        opp1[1] | opp2[1],
        opp1[2] | opp2[2],
        opp1[3] | opp2[3],
    ];

    // Fast O(1) upper bound before scanning safe rounds, cashers, entries, and cross-ruffs.
    match state.trump {
        None => {
            let mut any_master = false;
            let mut ceil = 0u8;
            for s in 0..4 {
                let l_s = leader[s];
                let p_s = partner[s];
                if (l_s | p_s) > opp[s] {
                    any_master |= l_s != 0;
                    ceil += (l_s.count_ones() as u8).max(p_s.count_ones() as u8);
                }
            }
            if !any_master || ceil < need_tricks {
                return (0, [13; 4]);
            }
        }
        Some(t) => {
            let ti = t.index();
            let l_t = leader[ti];
            let p_t = partner[ti];
            let mut ceil = if p_t != 0 {
                (l_t.count_ones() + p_t.count_ones()) as u8
            } else if l_t > opp[ti] {
                l_t.count_ones() as u8
            } else {
                0
            };
            for s in 0..4 {
                if s != ti {
                    let l_s = leader[s];
                    let p_s = partner[s];
                    if (l_s | p_s) > opp[s] {
                        ceil += (l_s.count_ones() as u8).max(p_s.count_ones() as u8);
                    }
                }
            }
            if ceil < need_tricks {
                return (0, [13; 4]);
            }
        }
    }

    // Safe rounds per suit before either opponent holding a trump could ruff.
    let mut safe = [13u8; 4];
    if let Some(t) = state.trump {
        let ti = t.index();
        let o1_t = opp1[ti] != 0;
        let o2_t = opp2[ti] != 0;
        if o1_t || o2_t {
            for s in 0..4 {
                if s == ti {
                    continue;
                }
                let len1 = opp1[s].count_ones() as u8;
                let len2 = opp2[s].count_ones() as u8;
                safe[s] = match (o1_t, o2_t) {
                    (true, true) => len1.min(len2),
                    (true, false) => len1,
                    (false, true) => len2,
                    (false, false) => 13,
                };
            }
        }
    }

    // 1. Leader cashes top winners directly.
    let (mut best, mut best_mr, leader_top) =
        cash_leader_only(leader, partner, &opp, &safe, state.trump, need_tricks);
    if best >= need_tricks {
        return (best.min(rem), best_mr);
    }

    // 2. Leader cashes top winners in suits `s != e` where partner follows suit,
    //    then crosses to partner in suit `e` and partner cashes their top winners.

    for e in 0..4 {
        let le = leader[e];
        if le == 0 || safe[e] == 0 {
            continue;
        }
        let low_bit = le & le.wrapping_neg();
        // Since `partner[e]`, `opp[e]`, and `low_bit` are disjoint, unsigned `>` holds iff
        // `partner[e]` is non-empty and its top card strictly beats both `low_bit` and `opp[e]`.
        if partner[e] <= (opp[e] | low_bit) {
            continue;
        }
        let p_top = top_rank(partner[e]);

        let mut l_after = *leader;
        let mut p_after = *partner;
        let mut safe_after = safe;
        let mut pre_tricks = 0u8;
        let mut mr = [13u8; 4];

        for s in 0..4 {
            if s == e {
                continue;
            }
            let k_s = leader_top[s].min(partner[s].count_ones() as u8);
            if k_s > 0 {
                if (partner[s] | opp[s]) != 0 {
                    mr[s] = nth_top_rank(leader[s], k_s);
                }
                l_after[s] = remove_top_k(l_after[s], k_s);
                p_after[s] = remove_low_k(p_after[s], k_s);
                if safe_after[s] < 13 {
                    safe_after[s] -= k_s;
                }
                pre_tricks += k_s;
            }
        }

        mr[e] = p_top;
        l_after[e] &= !low_bit;
        p_after[e] &= !(1u16 << p_top);
        if safe_after[e] < 13 {
            safe_after[e] -= 1;
        }

        let post_need = need_tricks.saturating_sub(pre_tricks + 1);
        let (post_tricks, post_mr, _) = cash_leader_only(
            &p_after,
            &l_after,
            &opp,
            &safe_after,
            state.trump,
            post_need,
        );
        let total = pre_tricks + 1 + post_tricks;
        if total > best {
            for s in 0..4 {
                mr[s] = mr[s].min(post_mr[s]);
            }
            best = total;
            best_mr = mr;
            if best >= need_tricks {
                return (best.min(rem), best_mr);
            }
        }
    }

    // 3. Immediate safe ruffs and alternating cross-ruffs (trump contracts only).
    //    Uses only suit lengths (already encoded in bucket_key), so min_rank = [13; 4].
    if let Some(t) = state.trump {
        let ti = t.index();
        let p_t = partner[ti].count_ones() as u8;
        if p_t > 0 {
            let l_t = leader[ti].count_ones() as u8;
            for s1 in 0..4 {
                if s1 == ti || partner[s1] != 0 || safe[s1] == 0 {
                    continue;
                }
                let a = (leader[s1].count_ones() as u8).min(p_t).min(safe[s1]);
                if a == 0 {
                    continue;
                }
                if best < 1 {
                    best = 1;
                    best_mr = [13; 4];
                    if best >= need_tricks {
                        return (best.min(rem), best_mr);
                    }
                }
                if l_t == 0 {
                    continue;
                }
                for s2 in 0..4 {
                    if s2 == ti || s2 == s1 || leader[s2] != 0 || safe[s2] == 0 {
                        continue;
                    }
                    let b = (partner[s2].count_ones() as u8).min(l_t).min(safe[s2]);
                    if b == 0 {
                        continue;
                    }
                    let cross = if a > b { 2 * b + 1 } else { 2 * a };
                    if cross > best {
                        best = cross;
                        best_mr = [13; 4];
                        if best >= need_tricks {
                            return (best.min(rem), best_mr);
                        }
                    }
                }
            }
        }
    }

    (best.min(rem), best_mr)
}

/// Computes a provably sound lower bound on tricks the NON-leading side (`opp_side`)
/// is guaranteed to win from `state` at trick start (`state.trick_len == 0 && rem >= 2`),
/// together with a minimal `min_rank` witness for `opp_need` tricks (for partition TT soundness).
fn later_tricks_opp(state: &DdState, rem: u8, opp_need: u8) -> (u8, [u8; 4]) {
    let l_idx = state.lead.index();
    let p_idx = (l_idx + 2) & 3;
    let o1_idx = (l_idx + 1) & 3;
    let o2_idx = (l_idx + 3) & 3;

    let leader = &state.hands[l_idx];
    let partner = &state.hands[p_idx];
    let opp1 = &state.hands[o1_idx];
    let opp2 = &state.hands[o2_idx];

    match state.trump {
        Some(t) => {
            let ti = t.index();
            let o1_t = opp1[ti];
            let o2_t = opp2[ti];
            let opp_t = o1_t | o2_t;
            let lead_t = leader[ti] | partner[ti];

            let mut best = 0u8;
            let mut mr = [13u8; 4];

            // 1. Unconditional contiguous master trumps above `lead_t`: every card in `top_mask`
            //    strictly beats every `lead_side` trump and can only crash with a partner card in
            //    `top_mask`, so whichever opponent holds more cards in `top_mask` wins at least
            //    that many distinct trump tricks.
            let top_mask = if lead_t == 0 {
                opp_t
            } else {
                opp_t & !((1u16 << (top_rank(lead_t) + 1)) - 1)
            };
            if top_mask != 0 {
                let m1 = o1_t & top_mask;
                let m2 = o2_t & top_mask;
                let a1 = m1.count_ones() as u8;
                let a2 = m2.count_ones() as u8;
                let (win_cnt, win_m) = if a1 >= a2 { (a1, m1) } else { (a2, m2) };
                best = win_cnt;
                if lead_t != 0 {
                    mr[ti] = nth_top_rank(win_m, win_cnt.min(opp_need));
                }
                if best >= opp_need {
                    return (best.min(rem), mr);
                }
            }

            // 2. If both opponent hands have >= 2 trumps and together hold the top 2
            //    remaining trumps (1 in each hand), they cannot crash on the same trick => >= 2.
            if best < 2
                && (top_mask.count_ones() as u8) >= 2
                && o1_t.count_ones() >= 2
                && o2_t.count_ones() >= 2
            {
                best = 2;
                mr = [13; 4];
                if lead_t != 0 {
                    mr[ti] = nth_top_rank(top_mask, 2);
                }
                if best >= opp_need {
                    return (best.min(rem), mr);
                }
            }

            // 3. If lead_side has 0 trumps:
            //    (a) Any trump played by opp1 (or opp2) wins a distinct trick for opp_side,
            //        so opp_side is guaranteed at least max(len(o1_t), len(o2_t)) tricks
            //        (depends only on suit lengths in bucket_key => mr = [13; 4]).
            //    (b) Because lead_side has 0 trumps, opp_side can NEVER be ruffed in side
            //        suits. If for every suit s where leader has a card, opp_side wins trick 1
            //        (either by ruffing s or holding the strictly highest card in s), then
            //        opp_side wins trick 1 plus any immediate top cashers from the winning
            //        hand (accounting for partner's non-trump cards if partner holds trumps).
            if lead_t == 0 {
                let max_opp_t = (o1_t.count_ones() as u8).max(o2_t.count_ones() as u8);
                if max_opp_t > best {
                    best = max_opp_t;
                    mr = [13; 4];
                    if best >= opp_need {
                        return (best.min(rem), mr);
                    }
                }

                let mut min_total = u8::MAX;
                let mut lead_mr = [13u8; 4];
                let mut opp_wins_all_leads = true;
                let extra_need = opp_need.saturating_sub(1);

                for s in 0..4 {
                    if leader[s] == 0 {
                        continue;
                    }
                    let o1_ruff = s != ti && opp1[s] == 0 && o1_t != 0;
                    let o2_ruff = s != ti && opp2[s] == 0 && o2_t != 0;

                    let (w_after, other_opp) = if o1_ruff && !o2_ruff {
                        let mut w = *opp1;
                        w[ti] = remove_low_k(w[ti], 1);
                        (w, opp2)
                    } else if o2_ruff && !o1_ruff {
                        let mut w = *opp2;
                        w[ti] = remove_low_k(w[ti], 1);
                        (w, opp1)
                    } else if o1_ruff && o2_ruff {
                        if 1 < min_total {
                            min_total = 1;
                        }
                        continue;
                    } else {
                        let opp_s = opp1[s] | opp2[s];
                        let lead_s = leader[s] | partner[s];
                        if opp_s == 0 || top_rank(opp_s) <= top_rank(lead_s) {
                            opp_wins_all_leads = false;
                            break;
                        }
                        let top_r = top_rank(opp_s);
                        lead_mr[s] = lead_mr[s].min(top_r);
                        let top_bit = 1u16 << top_r;
                        if (opp1[s] & top_bit) != 0 {
                            let mut w = *opp1;
                            w[s] &= !top_bit;
                            (w, opp2)
                        } else {
                            let mut w = *opp2;
                            w[s] &= !top_bit;
                            (w, opp1)
                        }
                    };

                    if extra_need == 0 {
                        if 1 < min_total {
                            min_total = 1;
                        }
                        continue;
                    }

                    let mut c = [0u8; 4];
                    let mut has_others = [false; 4];
                    for s2 in 0..4 {
                        let others = leader[s2] | partner[s2] | other_opp[s2];
                        has_others[s2] = others != 0;
                        c[s2] = count_top_winners(w_after[s2], others);
                    }
                    let extra = if other_opp[ti] == 0 {
                        c[0] + c[1] + c[2] + c[3]
                    } else {
                        let mut side_sum = 0u8;
                        let mut other_non_trump = 0u8;
                        for s2 in 0..4 {
                            if s2 != ti {
                                side_sum += c[s2];
                                other_non_trump += other_opp[s2].count_ones() as u8;
                            }
                        }
                        let other_nt_after = other_non_trump.saturating_sub(1);
                        let c_t = c[ti];
                        if side_sum <= other_nt_after {
                            side_sum + c_t
                        } else {
                            other_nt_after + c_t.max(1)
                        }
                    };
                    let total = 1u8.saturating_add(extra);
                    if total < min_total {
                        min_total = total;
                    }

                    // Minimal witness for `extra_need.min(extra)` extra tricks.
                    let mut rem_e = extra_need.min(extra);
                    if rem_e > 0 && c[ti] > 0 {
                        let take = c[ti].min(rem_e);
                        if has_others[ti] {
                            lead_mr[ti] = lead_mr[ti].min(nth_top_rank(w_after[ti], take));
                        }
                        rem_e -= take;
                    }
                    if rem_e > 0 {
                        for s2 in 0..4 {
                            if s2 != ti && !has_others[s2] && c[s2] > 0 {
                                let take = c[s2].min(rem_e);
                                rem_e -= take;
                                if rem_e == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    if rem_e > 0 {
                        for s2 in 0..4 {
                            if s2 != ti && has_others[s2] && c[s2] > 0 {
                                let take = c[s2].min(rem_e);
                                lead_mr[s2] = lead_mr[s2].min(nth_top_rank(w_after[s2], take));
                                rem_e -= take;
                                if rem_e == 0 {
                                    break;
                                }
                            }
                        }
                    }
                }

                if opp_wins_all_leads && min_total != u8::MAX && min_total > best {
                    best = min_total;
                    mr = lead_mr;
                }
            }

            (best.min(rem), mr)
        }
        None => {
            // No-Trump: check if for EVERY suit s where leader has a card, opp_side holds
            // the strictly highest remaining card in s.
            // If so, opp_side must win trick 1, and whoever holds top_rank(s) can immediately
            // cash any remaining top consecutive winners in their own hand.
            let mut min_total = u8::MAX;
            let mut mr = [13u8; 4];
            let extra_need = opp_need.saturating_sub(1);
            for s in 0..4 {
                if leader[s] == 0 {
                    continue;
                }
                let opp_s = opp1[s] | opp2[s];
                let lead_s = leader[s] | partner[s];
                if opp_s <= lead_s {
                    return (0, [13; 4]);
                }
                let top_r = top_rank(opp_s);
                mr[s] = mr[s].min(top_r);
                if extra_need == 0 {
                    if 1 < min_total {
                        min_total = 1;
                    }
                    continue;
                }
                let top_bit = 1u16 << top_r;
                let (w_hand, other_opp_hand) = if (opp1[s] & top_bit) != 0 {
                    (opp1, opp2)
                } else {
                    (opp2, opp1)
                };

                let mut c = [0u8; 4];
                let mut has_others = [false; 4];
                let mut w_masks = [0u16; 4];
                let mut extra = 0u8;
                for s2 in 0..4 {
                    let others = leader[s2] | partner[s2] | other_opp_hand[s2];
                    has_others[s2] = others != 0;
                    let w_mask = if s2 == s {
                        w_hand[s2] & !top_bit
                    } else {
                        w_hand[s2]
                    };
                    w_masks[s2] = w_mask;
                    let k2 = count_top_winners(w_mask, others);
                    c[s2] = k2;
                    extra += k2;
                }
                let mut rem_e = extra_need.min(extra);
                if rem_e > 0 {
                    for s2 in 0..4 {
                        if !has_others[s2] && c[s2] > 0 {
                            let take = c[s2].min(rem_e);
                            rem_e -= take;
                            if rem_e == 0 {
                                break;
                            }
                        }
                    }
                }
                if rem_e > 0 {
                    for s2 in 0..4 {
                        if has_others[s2] && c[s2] > 0 {
                            let take = c[s2].min(rem_e);
                            mr[s2] = mr[s2].min(nth_top_rank(w_masks[s2], take));
                            rem_e -= take;
                            if rem_e == 0 {
                                break;
                            }
                        }
                    }
                }
                let total = 1u8.saturating_add(extra);
                if total < min_total {
                    min_total = total;
                }
            }

            if min_total == u8::MAX {
                (0, [13; 4])
            } else {
                (min_total.min(rem), mr)
            }
        }
    }
}

// ============================================================================
// Dedicated Concrete Double-Dummy Solver
// ============================================================================

/// Fast concrete-deal Double-Dummy Solver with DDS-style winning-ranks partition TT,
/// concrete QuickTricks, touching-rank equivalence collapsing, and zero-window alpha-beta.
pub struct DdSolver {
    tt: DdTranspositionTable,
    killers: [[[Option<Card>; 2]; 4]; 52],
    max_nodes: Option<u64>,
    nodes: u64,
    aborted: bool,
}

impl DdSolver {
    /// Create a new `DdSolver` with a transposition table of approximately `tt_mb` megabytes.
    pub fn new(tt_mb: usize) -> Self {
        Self {
            tt: DdTranspositionTable::new_mb(tt_mb),
            killers: [[[None; 2]; 4]; 52],
            max_nodes: None,
            nodes: 0,
            aborted: false,
        }
    }

    /// Clear transposition table, killers, and counters.
    pub fn clear(&mut self) {
        self.tt.clear();
        self.killers = [[[None; 2]; 4]; 52];
        self.nodes = 0;
        self.aborted = false;
    }

    /// Set or clear an optional hard node limit.
    pub fn set_max_nodes(&mut self, max_nodes: Option<u64>) {
        self.max_nodes = max_nodes;
    }

    /// Reset node counter, abort flag, and node limit while preserving the transposition table.
    pub fn reset_search_limits(&mut self, max_nodes: Option<u64>) {
        self.nodes = 0;
        self.aborted = false;
        self.max_nodes = max_nodes;
    }

    /// Total search nodes visited in the most recent `solve` (or accumulated across `can_make`).
    #[inline]
    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    /// Whether the most recent search aborted due to `max_nodes`.
    #[inline]
    pub fn aborted(&self) -> bool {
        self.aborted
    }

    /// Zero-window alpha-beta search returning `(can_ns_make_target, best_move)`.
    pub fn can_make(&mut self, state: &DdState, target_total_ns: u8) -> (bool, Option<Card>) {
        let (ok, mv, _) = self.can_make_inner(state, target_total_ns);
        let legal_mv = mv.filter(|&c| state.apply_move(c).is_some());
        (ok, legal_mv)
    }

    /// Zero-window alpha-beta search returning `(can_ns_make_target, min_rank)` where `min_rank[s]`
    /// is Ginsberg's exact partition relevance threshold for suit `s` (`13` = no ranks in suit `s`
    /// were relevant to the proof; any card strictly below `min_rank[s]` is a proven don't-care).
    pub fn can_make_with_min_rank(
        &mut self,
        state: &DdState,
        target_total_ns: u8,
    ) -> (bool, [u8; 4]) {
        let (ok, _, mr) = self.can_make_inner(state, target_total_ns);
        (ok, mr)
    }

    /// Zero-window alpha-beta search returning `(can_ns_make_target, best_move, min_rank)`.
    pub fn can_make_full(
        &mut self,
        state: &DdState,
        target_total_ns: u8,
    ) -> (bool, Option<Card>, [u8; 4]) {
        let (ok, mv, mr) = self.can_make_inner(state, target_total_ns);
        let legal_mv = mv.filter(|&c| state.apply_move(c).is_some());
        (ok, legal_mv, mr)
    }

    /// Like `can_make`, but guarantees a concrete legal move when `ok` matches the current player's
    /// goal (winning move for declarer when `ok == true`, refuting move for defense when `ok == false`)
    /// even if TT or QuickTricks cut off at the root without returning a move.
    pub fn can_make_with_move(
        &mut self,
        state: &DdState,
        target_total_ns: u8,
    ) -> (bool, Option<Card>) {
        let (ok, mv) = self.can_make(state, target_total_ns);
        if self.aborted || mv.is_some() {
            return (ok, mv);
        }
        if state.tricks_ns >= target_total_ns
            || state.tricks_ns + state.remaining_tricks() < target_total_ns
        {
            return (ok, None);
        }
        let player = state.current_player();
        if (player.is_declarer_side() && ok) || (player.is_defender() && !ok) {
            let recovered = self.find_root_move(state, target_total_ns, ok);
            return (ok, recovered);
        }
        (ok, None)
    }

    /// Solve `state` for exact double-dummy NS tricks using binary search over zero-window probes.
    ///
    /// Returns `(total_ns_tricks, best_move_for_current_player)`.
    pub fn solve(&mut self, state: &DdState) -> (u8, Option<Card>) {
        self.nodes = 0;
        self.aborted = false;

        let rem = state.remaining_tricks();
        if rem == 0 {
            return (state.tricks_ns, None);
        }

        let max_possible = state.tricks_ns + rem;
        let mut lo = state.tricks_ns;
        let mut hi = max_possible;
        let mut best_win_for_target: Option<(u8, Card)> = None;
        let mut best_refute_for_target: Option<(u8, Card)> = None;

        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2;
            let (ok, mv) = self.can_make(state, mid);
            if self.aborted {
                let fallback = best_win_for_target.map(|(_, c)| c);
                return (lo, fallback);
            }
            if ok {
                lo = mid;
                if let Some(c) = mv {
                    best_win_for_target = Some((mid, c));
                }
            } else {
                hi = mid - 1;
                if let Some(c) = mv {
                    best_refute_for_target = Some((mid, c));
                }
            }
        }

        let player = state.current_player();
        let best_move = if player.is_declarer_side() {
            if lo > state.tricks_ns {
                best_win_for_target
                    .filter(|&(t, _)| t == lo)
                    .map(|(_, c)| c)
                    .or_else(|| self.find_root_move(state, lo, true))
                    .or_else(|| first_legal_move(state))
            } else {
                first_legal_move(state)
            }
        } else if lo < max_possible {
            best_refute_for_target
                .filter(|&(t, _)| t == lo + 1)
                .map(|(_, c)| c)
                .or_else(|| self.find_root_move(state, lo + 1, false))
                .or_else(|| first_legal_move(state))
        } else {
            first_legal_move(state)
        };

        (lo, best_move)
    }

    fn can_make_inner(
        &mut self,
        state: &DdState,
        target_total_ns: u8,
    ) -> (bool, Option<Card>, [u8; 4]) {
        // Instant bounds check (before node counting).
        if state.tricks_ns >= target_total_ns {
            return (true, None, [13; 4]);
        }
        let rem = state.remaining_tricks();
        if state.tricks_ns + rem < target_total_ns {
            return (false, None, [13; 4]);
        }

        if self.aborted {
            return (false, None, [0; 4]);
        }
        self.nodes += 1;
        if let Some(limit) = self.max_nodes {
            if self.nodes > limit {
                self.aborted = true;
                return (false, None, [0; 4]);
            }
        }

        let need_rem = target_total_ns - state.tricks_ns;
        let mut tt_info: Option<(u64, [u32; 4], [SuitMask; 4])> = None;
        let mut tt_best: Option<Card> = None;

        if state.trick_len == 0 {
            // Direct O(1) last-trick evaluator: each player holds exactly 1 card.
            if rem == 1 {
                let l = state.lead.index();
                let cards = [
                    sole_card(&state.hands[l]),
                    sole_card(&state.hands[(l + 1) & 3]),
                    sole_card(&state.hands[(l + 2) & 3]),
                    sole_card(&state.hands[(l + 3) & 3]),
                ];
                let winner = trick_winner(state.lead, &cards, state.trump);
                let mut min_rank = [13u8; 4];
                let win_offset = (winner.index() + 4 - l) & 3;
                let w_card = cards[win_offset];
                let ws = w_card.suit_idx();
                let mut count = 0u8;
                for tc in &cards {
                    if tc.suit_idx() == ws {
                        count += 1;
                    }
                }
                if count >= 2 {
                    min_rank[ws] = w_card.rank();
                }
                return (winner.is_declarer_side(), Some(cards[0]), min_rank);
            }

            // Concrete QuickTricks cutoff at rem >= 2 (before TT probe so ultra-general
            // quick-tricks `min_rank` witnesses are never shadowed by narrower TT entries).
            let lead_need = if state.lead.is_declarer_side() {
                need_rem
            } else {
                rem - need_rem + 1
            };
            let (qt, qt_mr) = quick_tricks(state, rem, lead_need);
            if qt >= lead_need {
                return (state.lead.is_declarer_side(), None, qt_mr);
            }

            // Sound LaterTricks cutoff (for the non-leading side) at rem >= 2.
            let opp_need = if state.lead.is_declarer_side() {
                rem - need_rem + 1
            } else {
                need_rem
            };
            let (lt, lt_mr) = later_tricks_opp(state, rem, opp_need);
            if lt >= opp_need {
                return (!state.lead.is_declarer_side(), None, lt_mr);
            }

            // Skip TT at rem <= 2 for speed.
            if rem >= 3 {
                let key = dd_bucket_hash(state.trump, state.lead, &state.hands);
                let (rel_owners, live) = encode_dd_rel_owners(&state.hands);

                let probe = self.tt.probe(key, &rel_owners, need_rem);
                if let Some((can, best, hit_rel_k)) = probe.cutoff {
                    let hit_min_rank = dd_rel_k_to_min_rank(&hit_rel_k, &live);
                    return (can, best, hit_min_rank);
                }
                tt_best = probe.best_move;
                tt_info = Some((key, rel_owners, live));
            }
        }

        let player = state.current_player();
        let p_idx = player.index();
        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);

        // Forced single-card follow fast path (~45% of mid-trick nodes): bypasses buffer init,
        // touching-run scanning, and move ordering.
        if state.trick_len > 0 {
            let ls = state.trick_cards[0].suit_idx();
            let m = state.hands[p_idx][ls];
            if m != 0 && (m & (m - 1)) == 0 {
                let c = Card::new(Suit::from_usize(ls), m.trailing_zeros() as u8);
                let next = state.apply_move_unchecked(p_idx, ls, m, c);
                let (ok, _, mut child_mr) = self.can_make_inner(&next, target_total_ns);
                if self.aborted {
                    return (false, None, [0; 4]);
                }
                if state.trick_len == 3 {
                    update_trick_min_rank(state.lead, &next, &mut child_mr);
                }
                if ok == player.is_declarer_side() {
                    self.record_killer(ply, p_idx, c);
                    return (ok, Some(c), child_mr);
                }
                return (ok, None, child_mr);
            }
        }

        let mut moves = [Card(0); 13];
        let mut run_tops = [0u8; 13];
        let n_moves = state.legal_moves_equiv_buf(&mut moves, &mut run_tops);

        if n_moves == 0 {
            return (player.is_defender(), None, [0; 4]);
        }

        if n_moves > 1 {
            self.order_moves(state, ply, tt_best, &mut moves[..n_moves], &mut run_tops[..n_moves]);
        }

        let trick_best = if state.trick_len > 0 && n_moves >= 2 {
            let (_, best_card) = current_trick_best(state);
            Some((state.trick_cards[0].suit(), best_card))
        } else {
            None
        };

        if player.is_declarer_side() {
            // OR node: first winning move cuts off.
            // Exact universal witness-rank sibling pruning (`tl = 0..=3`, Haglund rank-winner
            // equivalence): once `c_1` in `(beats_cat, suit)` fails with `child_min_rank[s] >
            // run_top(c_1)`, every sibling `c_2` in `(beats_cat, suit)` with `run_top(c_2) <
            // child_min_rank[s]` produces a rank-equivalent loss strictly below `child_min_rank[s]`.
            let mut acc_min_rank = [13u8; 4];
            let mut sib_mr = [[0u8; 4]; 2];
            for i in 0..n_moves {
                let c = moves[i];
                let cs = c.suit_idx();
                let rtop = run_tops[i];
                let cat = match trick_best {
                    Some((ls, bc)) => card_beats(c, bc, ls, state.trump) as usize,
                    None => 0,
                };
                if rtop < sib_mr[cat][cs] {
                    continue;
                }
                let next = state.apply_move_unchecked(p_idx, cs, c.bit(), c);
                let (ok, _, mut child_min_rank) = self.can_make_inner(&next, target_total_ns);
                if self.aborted {
                    return (false, None, [0; 4]);
                }
                if state.trick_len == 3 {
                    update_trick_min_rank(state.lead, &next, &mut child_min_rank);
                }
                if ok {
                    self.record_killer(ply, p_idx, c);
                    if let Some((key, rel_owners, live)) = tt_info {
                        let rel_k = dd_min_rank_to_rel_k(&child_min_rank, &live);
                        self.tt
                            .store(key, &rel_owners, rel_k, need_rem, rem, Some(c), rem);
                    }
                    return (true, Some(c), child_min_rank);
                }
                // All-moves failure relies on skipping higher touching cards `(c.rank()..=rtop]`.
                // If any skipped card in this run mattered (`child_min_rank[s] <= rtop`),
                // we must pin down to `c.rank()` so those cards stay touching in any TT-matched position.
                if rtop > c.rank() && child_min_rank[cs] <= rtop {
                    child_min_rank[cs] = child_min_rank[cs].min(c.rank());
                } else if rtop < child_min_rank[cs] {
                    sib_mr[cat][cs] = sib_mr[cat][cs].max(child_min_rank[cs]);
                }
                for s in 0..4 {
                    acc_min_rank[s] = acc_min_rank[s].min(child_min_rank[s]);
                }
            }
            if let Some((key, rel_owners, live)) = tt_info {
                let rel_k = dd_min_rank_to_rel_k(&acc_min_rank, &live);
                self.tt
                    .store(key, &rel_owners, rel_k, 0, need_rem - 1, None, rem);
            }
            (false, None, acc_min_rank)
        } else {
            // AND node: first refuting move cuts off (symmetric universal witness-rank pruning).
            let mut acc_min_rank = [13u8; 4];
            let mut sib_mr = [[0u8; 4]; 2];
            for i in 0..n_moves {
                let c = moves[i];
                let cs = c.suit_idx();
                let rtop = run_tops[i];
                let cat = match trick_best {
                    Some((ls, bc)) => card_beats(c, bc, ls, state.trump) as usize,
                    None => 0,
                };
                if rtop < sib_mr[cat][cs] {
                    continue;
                }
                let next = state.apply_move_unchecked(p_idx, cs, c.bit(), c);
                let (ok, _, mut child_min_rank) = self.can_make_inner(&next, target_total_ns);
                if self.aborted {
                    return (false, None, [0; 4]);
                }
                if state.trick_len == 3 {
                    update_trick_min_rank(state.lead, &next, &mut child_min_rank);
                }
                if !ok {
                    self.record_killer(ply, p_idx, c);
                    if let Some((key, rel_owners, live)) = tt_info {
                        let rel_k = dd_min_rank_to_rel_k(&child_min_rank, &live);
                        self.tt
                            .store(key, &rel_owners, rel_k, 0, need_rem - 1, Some(c), rem);
                    }
                    return (false, Some(c), child_min_rank);
                }
                // All-moves success relies on skipping higher touching cards `(c.rank()..=rtop]`.
                if rtop > c.rank() && child_min_rank[cs] <= rtop {
                    child_min_rank[cs] = child_min_rank[cs].min(c.rank());
                } else if rtop < child_min_rank[cs] {
                    sib_mr[cat][cs] = sib_mr[cat][cs].max(child_min_rank[cs]);
                }
                for s in 0..4 {
                    acc_min_rank[s] = acc_min_rank[s].min(child_min_rank[s]);
                }
            }
            if let Some((key, rel_owners, live)) = tt_info {
                let rel_k = dd_min_rank_to_rel_k(&acc_min_rank, &live);
                self.tt
                    .store(key, &rel_owners, rel_k, need_rem, rem, None, rem);
            }
            (true, None, acc_min_rank)
        }
    }

    /// 1-ply root scan to recover a concrete optimal move when TT or QuickTricks cut off at root.
    fn find_root_move(&mut self, state: &DdState, target_total_ns: u8, want_ok: bool) -> Option<Card> {
        let mut moves = [Card(0); 13];
        let mut run_tops = [0u8; 13];
        let n_moves = state.legal_moves_equiv_buf(&mut moves, &mut run_tops);
        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        if n_moves > 1 {
            self.order_moves(state, ply, None, &mut moves[..n_moves], &mut run_tops[..n_moves]);
        }
        for &c in &moves[..n_moves] {
            let Some(next) = state.apply_move(c) else {
                continue;
            };
            let (ok, _) = self.can_make(&next, target_total_ns);
            if self.aborted {
                return None;
            }
            if ok == want_ok {
                return Some(c);
            }
        }
        if n_moves > 0 {
            Some(moves[0])
        } else {
            None
        }
    }

    #[inline(always)]
    fn record_killer(&mut self, ply: usize, player_idx: usize, card: Card) {
        let slot = &mut self.killers[ply][player_idx];
        if slot[0] != Some(card) {
            slot[1] = slot[0];
            slot[0] = Some(card);
        }
    }

    fn order_moves(
        &self,
        state: &DdState,
        ply: usize,
        tt_best: Option<Card>,
        moves: &mut [Card],
        run_tops: &mut [u8],
    ) {
        let n = moves.len();
        let player = state.current_player();
        let p_idx = player.index();
        let k0 = self.killers[ply][p_idx][0];
        let k1 = self.killers[ply][p_idx][1];
        let partner_idx = (p_idx + 2) & 3;
        let opp1_idx = (p_idx + 1) & 3;
        let opp2_idx = (p_idx + 3) & 3;

        let mut fourth_led = 0u16;
        let mut fourth_t = 0u16;
        let mut fourth_can_ruff = false;
        let mut fourth_can_beat_best = false;
        let mut third_led = 0u16;
        let mut third_t = 0u16;
        let mut third_can_ruff = false;
        let mut partner_covers = false;
        let trick_info = if state.trick_len > 0 {
            let (winner, best_card) = current_trick_best(state);
            let partner_winning = winner == player.partner();
            let led_suit = state.trick_cards[0].suit();
            let ls = led_suit.index();
            if state.trick_len == 2 {
                let fourth_idx = (state.lead.index() + 3) & 3;
                fourth_led = state.hands[fourth_idx][ls];
                if let Some(t) = state.trump {
                    fourth_t = state.hands[fourth_idx][t.index()];
                    fourth_can_ruff = t != led_suit && fourth_led == 0 && fourth_t != 0;
                }
                fourth_can_beat_best = if fourth_led != 0 {
                    best_card.suit() == led_suit && fourth_led > (1u16 << best_card.rank())
                } else if let Some(t) = state.trump {
                    fourth_t != 0
                        && (best_card.suit() != t || fourth_t > (1u16 << best_card.rank()))
                } else {
                    false
                };
            } else if state.trick_len == 1 {
                let third_idx = (state.lead.index() + 2) & 3;
                third_led = state.hands[third_idx][ls];
                let fl = state.hands[partner_idx][ls];
                if let Some(t) = state.trump {
                    third_t = state.hands[third_idx][t.index()];
                    third_can_ruff = t != led_suit && third_led == 0 && third_t != 0;
                }
                partner_covers =
                    !third_can_ruff && fl > (third_led | (1u16 << best_card.rank()));
            }
            Some((led_suit, best_card, partner_winning))
        } else {
            None
        };

        let mut scores = [0i32; 13];
        for (i, &c) in moves.iter().enumerate() {
            let killer_bonus = if Some(c) == k0 {
                2_500
            } else if Some(c) == k1 {
                1_200
            } else {
                0
            };
            let score = if Some(c) == tt_best {
                100_000
            } else if let Some((led_suit, best_card, partner_winning)) = trick_info {
                let beats = card_beats(c, best_card, led_suit, state.trump);
                if c.suit() == led_suit {
                    if state.trick_len == 3 {
                        // 4th hand:
                        // - Partner winning: lowest card first.
                        // - Opponent winning: lowest winning card first, else lowest losing card.
                        if partner_winning {
                            3_200 - c.rank() as i32
                        } else if beats {
                            3_200 - c.rank() as i32
                        } else {
                            1_000 - c.rank() as i32
                        }
                    } else if state.trick_len == 2 {
                        if partner_winning && !fourth_can_beat_best {
                            // Partner's trick is already safe: play lowest card first.
                            3_000 - c.rank() as i32
                        } else if beats {
                            let beats_fourth = if fourth_led != 0 {
                                c.bit() > fourth_led
                            } else {
                                !fourth_can_ruff
                            };
                            if beats_fourth {
                                2_800 - c.rank() as i32
                            } else {
                                2_400 + c.rank() as i32
                            }
                        } else {
                            1_000 - c.rank() as i32
                        }
                    } else if partner_covers {
                        3_000 - c.rank() as i32
                    } else if beats && !third_can_ruff && c.bit() > third_led {
                        // Beats both 1st hand and 3rd hand's highest card: lowest such card.
                        2_600 - c.rank() as i32
                    } else {
                        // 2nd hand low.
                        1_600 - c.rank() as i32
                    }
                } else {
                    // Void in led suit.
                    let is_tr = Some(c.suit()) == state.trump;
                    let trump_pen = if is_tr { 600 } else { 0 };
                    if state.trick_len == 3 {
                        if !partner_winning && beats {
                            3_200 - c.rank() as i32
                        } else {
                            1_000 - trump_pen - c.rank() as i32
                        }
                    } else if state.trick_len == 2 {
                        let fourth_can_overruff = is_tr && fourth_led == 0 && fourth_t > c.bit();
                        if !partner_winning && beats {
                            if !fourth_can_overruff {
                                2_800 - c.rank() as i32
                            } else {
                                1_200 - c.rank() as i32
                            }
                        } else if partner_winning && !fourth_can_beat_best {
                            2_200 - trump_pen - c.rank() as i32
                        } else if partner_winning && fourth_can_beat_best && beats {
                            2_400 - c.rank() as i32
                        } else {
                            500 - trump_pen - c.rank() as i32
                        }
                    } else if beats {
                        // 2nd hand void: winning ruff (penalized if 3rd hand can overruff).
                        let third_can_overruff = is_tr && third_led == 0 && third_t > c.bit();
                        if !third_can_overruff {
                            2_500 - c.rank() as i32
                        } else {
                            800 - c.rank() as i32
                        }
                    } else {
                        400 - trump_pen - c.rank() as i32
                    }
                }
            } else {
                // Leading to a new trick (trick_len == 0):
                let s = c.suit_idx();
                let my_s = state.hands[p_idx][s];
                let p_s = state.hands[partner_idx][s];
                let o1_s = state.hands[opp1_idx][s];
                let o2_s = state.hands[opp2_idx][s];
                let opp_s = o1_s | o2_s;
                let others = p_s | opp_s;
                let is_top = others == 0 || c.rank() > top_rank(others);
                let suit_len = my_s.count_ones() as i32;

                let opp_can_ruff = match state.trump {
                    None => false,
                    Some(t) => {
                        let ti = t.index();
                        s != ti
                            && ((o1_s == 0 && state.hands[opp1_idx][ti] != 0)
                                || (o2_s == 0 && state.hands[opp2_idx][ti] != 0))
                    }
                };

                // 1. Safe top cashers FIRST.
                if is_top && !opp_can_ruff {
                    18_000 + suit_len * 40 + c.rank() as i32
                } else if let Some(t) = state.trump {
                    let ti = t.index();
                    let my_t = state.hands[p_idx][ti];
                    let p_t = state.hands[partner_idx][ti];
                    let o1_t = state.hands[opp1_idx][ti];
                    let o2_t = state.hands[opp2_idx][ti];

                    let safe_partner_ruff = s != ti
                        && p_s == 0
                        && p_t != 0
                        && (o1_s != 0 || o1_t == 0 || top_rank(o1_t) <= top_rank(p_t))
                        && (o2_s != 0 || o2_t == 0 || top_rank(o2_t) <= top_rank(p_t));

                    if safe_partner_ruff {
                        // 2. Safe partner ruff lead (strictly below safe top cashers).
                        13_000 - c.rank() as i32
                    } else if opp_can_ruff {
                        // Strongly penalize handing opponents a free ruff!
                        -10_000 + if is_top { 200 } else { 0 } - c.rank() as i32
                    } else if p_s != 0
                        && (opp_s == 0 || top_rank(p_s) > top_rank(opp_s))
                        && top_rank(p_s) > c.rank()
                    {
                        // Lead low to partner's safe top card.
                        9_000 - c.rank() as i32
                    } else {
                        // Avoid leading away from tenaces (e.g. AQ, KJ) into opponents.
                        let my_top = top_rank(my_s);
                        let is_tenace_lead = suit_len >= 2
                            && c.rank() < my_top
                            && opp_s != 0
                            && {
                                let lower_my = my_s & !(1u16 << my_top);
                                let my_second = top_rank(lower_my);
                                let between =
                                    ((1u16 << my_top) - 1) & !((1u16 << (my_second + 1)) - 1);
                                (opp_s & between) != 0
                            };
                        let tenace_pen = if is_tenace_lead { -2_000 } else { 0 };

                        if s == ti {
                            let our_t_cnt = my_t.count_ones() + p_t.count_ones();
                            let opp_t_cnt = o1_t.count_ones() + o2_t.count_ones();
                            let opp_t = o1_t | o2_t;
                            let our_t = my_t | p_t;
                            let has_top_trump = opp_t == 0 || top_rank(our_t) > top_rank(opp_t);
                            let trump_bonus = if our_t_cnt > opp_t_cnt && has_top_trump {
                                5_000
                            } else {
                                -400
                            };
                            4_000 + trump_bonus + tenace_pen - suit_len * 30
                                + (c.rank() as i32) * 8
                        } else {
                            let singleton_bonus = if suit_len == 1 && my_t != 0 {
                                1_500
                            } else {
                                0
                            };
                            // Count our side's master cards strictly above opponents' top card in `s`
                            // (rank-isomorphism invariant, no absolute honor threshold).
                            let below_eq_opp = if opp_s == 0 {
                                0u16
                            } else {
                                ((1u32 << (top_rank(opp_s) + 1)) - 1) as u16
                            };
                            let side_masters = ((my_s | p_s) & !below_eq_opp).count_ones() as i32;
                            4_000 + singleton_bonus + tenace_pen + side_masters * 100
                                - suit_len * 40
                                + (c.rank() as i32) * 8
                        }
                    }
                } else {
                    // No-Trump non-top leads:
                    if p_s != 0
                        && (opp_s == 0 || top_rank(p_s) > top_rank(opp_s))
                        && top_rank(p_s) > c.rank()
                    {
                        // Lead low to partner's top card.
                        9_000 - c.rank() as i32
                    } else {
                        let my_top = top_rank(my_s);
                        let is_tenace_lead = suit_len >= 2
                            && c.rank() < my_top
                            && opp_s != 0
                            && {
                                let lower_my = my_s & !(1u16 << my_top);
                                let my_second = top_rank(lower_my);
                                let between =
                                    ((1u16 << my_top) - 1) & !((1u16 << (my_second + 1)) - 1);
                                (opp_s & between) != 0
                            };
                        let tenace_pen = if is_tenace_lead { -2_000 } else { 0 };
                        let below_eq_opp = if opp_s == 0 {
                            0u16
                        } else {
                            ((1u32 << (top_rank(opp_s) + 1)) - 1) as u16
                        };
                        let side_masters = ((my_s | p_s) & !below_eq_opp).count_ones() as i32;
                        4_000 + tenace_pen + side_masters * 120 - suit_len * 30
                            + (c.rank() as i32) * 8
                    }
                }
            };
            scores[i] = score + if state.trick_len == 0 { killer_bonus } else { 0 };
        }

        // Insertion sort descending by score (n <= 13).
        for i in 1..n {
            let key_card = moves[i];
            let key_top = run_tops[i];
            let key_score = scores[i];
            let mut j = i;
            while j > 0 && scores[j - 1] < key_score {
                moves[j] = moves[j - 1];
                run_tops[j] = run_tops[j - 1];
                scores[j] = scores[j - 1];
                j -= 1;
            }
            moves[j] = key_card;
            run_tops[j] = key_top;
            scores[j] = key_score;
        }
    }
}

#[inline]
fn first_legal_move(state: &DdState) -> Option<Card> {
    let mut moves = [Card(0); 13];
    let mut run_tops = [0u8; 13];
    let n = state.legal_moves_equiv_buf(&mut moves, &mut run_tops);
    if n > 0 {
        Some(moves[0])
    } else {
        None
    }
}

#[inline(always)]
fn sole_card(hand: &[SuitMask; 4]) -> Card {
    if hand[0] != 0 {
        Card::new(Suit::Spades, hand[0].trailing_zeros() as u8)
    } else if hand[1] != 0 {
        Card::new(Suit::Hearts, hand[1].trailing_zeros() as u8)
    } else if hand[2] != 0 {
        Card::new(Suit::Diamonds, hand[2].trailing_zeros() as u8)
    } else {
        Card::new(Suit::Clubs, hand[3].trailing_zeros() as u8)
    }
}

#[inline(always)]
fn card_beats(c: Card, best: Card, led_suit: Suit, trump: Option<Suit>) -> bool {
    if Some(c.suit()) == trump {
        if Some(best.suit()) == trump {
            c.rank() > best.rank()
        } else {
            true
        }
    } else if Some(best.suit()) == trump {
        false
    } else {
        c.suit() == led_suit && c.rank() > best.rank()
    }
}

#[inline]
fn current_trick_best(state: &DdState) -> (Player, Card) {
    debug_assert!(state.trick_len > 0);
    let led_suit = state.trick_cards[0].suit();
    let mut best_offset = 0usize;
    let mut best_card = state.trick_cards[0];
    for i in 1..state.trick_len as usize {
        let c = state.trick_cards[i];
        if card_beats(c, best_card, led_suit, state.trump) {
            best_offset = i;
            best_card = c;
        }
    }
    (Player::from_usize(state.lead.index() + best_offset), best_card)
}

#[inline]
fn trick_winner(lead: Player, cards: &[Card; 4], trump: Option<Suit>) -> Player {
    let led_suit = cards[0].suit();
    let mut best_offset = 0usize;
    let mut best_card = cards[0];
    for i in 1..4 {
        let c = cards[i];
        if card_beats(c, best_card, led_suit, trump) {
            best_offset = i;
            best_card = c;
        }
    }
    Player::from_usize(lead.index() + best_offset)
}

/// Update `min_rank` for a just-completed 4-card trick.
#[inline(always)]
fn update_trick_min_rank(trick_lead: Player, next: &DdState, min_rank: &mut [u8; 4]) {
    let win_offset = (next.lead.index() + 4 - trick_lead.index()) & 3;
    let winner_card = next.trick_cards[win_offset];
    let ws = winner_card.suit_idx();
    let mut count = 0u8;
    for tc in &next.trick_cards {
        if tc.suit_idx() == ws {
            count += 1;
        }
    }
    if count >= 2 {
        min_rank[ws] = min_rank[ws].min(winner_card.rank());
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{SolveConfig, Solver};
    use crate::types::DealProblem;
    use std::time::Instant;

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() as usize) % bound
        }
    }

    fn deal_random_hands(rng: &mut Rng, cards_per_hand: usize) -> [[SuitMask; 4]; 4] {
        let mut deck: [u8; 52] = core::array::from_fn(|i| i as u8);
        for i in (1..52).rev() {
            let j = rng.next_usize(i + 1);
            deck.swap(i, j);
        }

        let mut hands = [[0u16; 4]; 4];
        for p in 0..4 {
            for k in 0..cards_per_hand {
                let c = Card(deck[p * cards_per_hand + k]);
                hands[p][c.suit_idx()] |= c.bit();
            }
        }
        hands
    }

    fn concrete_deal_problem(
        hands: [[SuitMask; 4]; 4],
        trump: Option<Suit>,
        lead: Player,
    ) -> DealProblem {
        let mut opp_cards = [0u16; 4];
        for s in 0..4 {
            opp_cards[s] = hands[1][s] | hands[3][s];
        }
        DealProblem {
            north: hands[0],
            south: hands[2],
            opp_cards,
            trump,
            lead,
            pinned_east: hands[1],
            pinned_west: hands[3],
            allowed_east_shapes: None,
        }
    }

    #[test]
    fn dd_solver_matches_main_solver_on_100_random_deals() {
        let mut rng = Rng::new(0xDEAD_BEEF_CAFE_BABE);
        let trumps = [
            None,
            Some(Suit::Spades),
            Some(Suit::Hearts),
            Some(Suit::Diamonds),
            Some(Suit::Clubs),
        ];

        let mut dd_solver = DdSolver::new(4);
        let mut main_solver = Solver::new(SolveConfig {
            tt_mb: 4,
            max_nodes: None,
            use_quick_tricks: true,
            use_dd_upper_bound: false,
        });

        for case in 0..100 {
            let n_cards = 3 + (case % 5); // 3..=7 cards per hand
            let trump = trumps[case % 5];
            let lead = Player::from_usize(case % 4);
            let hands = deal_random_hands(&mut rng, n_cards);

            let dd_state = DdState::new(hands, trump, lead);
            dd_solver.clear();
            let (dd_tricks, dd_mv) = dd_solver.solve(&dd_state);
            assert!(
                !dd_solver.aborted(),
                "DdSolver unexpectedly aborted on case {}",
                case
            );
            assert!(
                dd_mv.is_some(),
                "DdSolver returned no move on case {}",
                case
            );
            assert!(
                dd_state.apply_move(dd_mv.unwrap()).is_some(),
                "DdSolver returned illegal move on case {}",
                case
            );

            let prob = concrete_deal_problem(hands, trump, lead);
            let (ctx, state) = RootContext::build(&prob).unwrap();
            main_solver.clear();
            let main_res = main_solver.solve(&state, &ctx);

            assert_eq!(
                dd_tricks, main_res.sure_tricks,
                "Mismatch on case {} (n_cards={}, trump={:?}, lead={:?}): dd={} vs main={}",
                case, n_cards, trump, lead, dd_tricks, main_res.sure_tricks
            );
        }
    }

    #[test]
    fn dd_solver_from_concrete_mid_trick_matches_main_solver() {
        let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
        let hands = deal_random_hands(&mut rng, 5);
        let prob = concrete_deal_problem(hands, Some(Suit::Spades), Player::North);
        let (ctx, mut state) = RootContext::build(&prob).unwrap();

        // Advance 2 plies into trick 0.
        for _ in 0..2 {
            let mut moves = Vec::new();
            state.legal_moves_all(&ctx, &mut moves);
            state = state.apply_move(&ctx, moves[0]).unwrap();
        }
        assert_eq!(state.trick_len, 2);

        let dd_state = DdState::from_concrete(&state, &ctx, state.pinned_e, state.pinned_w);
        let mut dd_solver = DdSolver::new(2);
        let (dd_tricks, dd_mv) = dd_solver.solve(&dd_state);
        assert!(dd_mv.is_some());

        let mut main_solver = Solver::new(SolveConfig {
            tt_mb: 2,
            max_nodes: None,
            use_quick_tricks: true,
            use_dd_upper_bound: false,
        });
        let main_res = main_solver.solve(&state, &ctx);
        assert_eq!(dd_tricks, main_res.sure_tricks);
    }

    #[test]
    fn touching_run_min_rank_regression_4_card_unblock() {
        // Exact 4-card endgame where South's ♠8/♠7 touching run at rem=3 (after S5-D7-SK-ST)
        // must pin down to ♠7 (rank 5) so the partition TT does not falsely match S7-D7-SK-ST
        // (where South can unblock ♠8 under ♠Q to keep ♠5 below North's ♠6).
        // N: ♠KQ63, E: ♠JT ♦A9, S: ♠875 ♣9, W: ♦JT7 ♣T; South to lead, ♥ trump.
        let parse_suit = |s: &str| -> SuitMask {
            let mut m = 0u16;
            for ch in s.chars() {
                let r = match ch {
                    '2' => 0, '3' => 1, '4' => 2, '5' => 3, '6' => 4, '7' => 5,
                    '8' => 6, '9' => 7, 'T' => 8, 'J' => 9, 'Q' => 10, 'K' => 11, 'A' => 12,
                    _ => panic!(),
                };
                m |= 1u16 << r;
            }
            m
        };
        let hands = [
            [parse_suit("KQ63"), 0, 0, 0],
            [parse_suit("JT"), 0, parse_suit("A9"), 0],
            [parse_suit("875"), 0, 0, parse_suit("9")],
            [0, 0, parse_suit("JT7"), parse_suit("T")],
        ];
        let dd_state = DdState::new(hands, Some(Suit::Hearts), Player::South);
        let mut dd_solver = DdSolver::new(4);
        let (dd_tricks, dd_mv) = dd_solver.solve(&dd_state);
        assert_eq!(
            dd_tricks, 4,
            "South must take all 4 tricks (unblocking ♠8/♠7), got {} (mv={:?})",
            dd_tricks, dd_mv
        );

        let prob = concrete_deal_problem(hands, Some(Suit::Hearts), Player::South);
        let (ctx, state) = RootContext::build(&prob).unwrap();
        let mut main_solver = Solver::new(SolveConfig {
            tt_mb: 4,
            max_nodes: None,
            use_quick_tricks: true,
            use_dd_upper_bound: false,
        });
        let main_res = main_solver.solve(&state, &ctx);
        assert_eq!(main_res.sure_tricks, 4);
    }

    #[test]
    fn later_tricks_split_master_trumps_and_rel_owners() {
        use crate::types::parse_hand;
        // East holds ♠A,Q,T and West holds ♠K,J above N/S's ♠9: E/W guarantee 3 trump tricks
        // (and min_rank pins down to ♠Q for opp_need=2, ♠T for opp_need=3).
        let hands = [
            parse_hand("9.AKQ..").unwrap(),
            parse_hand("AQT.2..").unwrap(),
            parse_hand("8.543..").unwrap(),
            parse_hand("KJ.76..").unwrap(),
        ];
        let st = DdState::new(hands, Some(Suit::Spades), Player::North);
        let (lt2, mr2) = later_tricks_opp(&st, 4, 2);
        assert_eq!(lt2, 3);
        assert_eq!(mr2, [10, 13, 13, 13]); // ♠Q = rank 10
        let (lt3, mr3) = later_tricks_opp(&st, 4, 3);
        assert_eq!(lt3, 3);
        assert_eq!(mr3, [8, 13, 13, 13]); // ♠T = rank 8

        let (ro, live) = encode_dd_rel_owners(&hands);
        // Spades high-to-low: A(E=1), K(W=3), Q(E=1), J(W=3), T(E=1), 9(N=0), 8(S=2).
        assert_eq!(live[0].count_ones(), 7);
        let expected_s0: u32 = 1 | (3 << 2) | (1 << 4) | (3 << 6) | (1 << 8) | (0 << 10) | (2 << 12);
        assert_eq!(ro[0], expected_s0);

        let mut dd = DdSolver::new(2);
        assert_eq!(dd.solve(&st).0, 1);
    }

    #[test]
    #[ignore] // Slow 5-deal full 13-card DD benchmark; run with `-- --ignored --nocapture`
    fn dd_solver_benchmark_5_full_13_card_deals() {
        let mut rng = Rng::new(0x2026_1207_0000_0001);
        let trumps = [
            None,
            Some(Suit::Spades),
            Some(Suit::Hearts),
            Some(Suit::Diamonds),
            Some(Suit::Clubs),
        ];

        let mut dd_solver = DdSolver::new(16);
        let mut total_ms = 0.0f64;

        for i in 0..5 {
            let hands = deal_random_hands(&mut rng, 13);
            let trump = trumps[i];
            let lead = Player::from_usize(i % 4);
            let state = DdState::new(hands, trump, lead);

            dd_solver.clear();
            let t0 = Instant::now();
            let (tricks, best_mv) = dd_solver.solve(&state);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            total_ms += elapsed_ms;

            assert!(tricks <= 13);
            assert!(best_mv.is_some());
            assert!(state.apply_move(best_mv.unwrap()).is_some());

            println!(
                "13-card deal #{} (trump={:?}, lead={:?}): tricks={}, best={:?}, nodes={}, time={:.2} ms",
                i + 1,
                trump,
                lead,
                tricks,
                best_mv.unwrap(),
                dd_solver.nodes(),
                elapsed_ms
            );
        }

        println!("Average 13-card DD solve time: {:.2} ms", total_ms / 5.0);
    }
}
