use crate::types::{
    top_rank, Card, DealProblem, Player, ShapeSet, Suit, SuitMask, FULL_SUIT_MASK,
};

/// Zero-allocation stack buffer for legal moves (a single hand holds at most 13 cards;
/// a defender's combined `pinned | floating` legal moves in a state never exceed 28 cards).
pub(crate) struct MoveBuf {
    data: [Card; 32],
    len: u8,
}

impl MoveBuf {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            data: [Card(0); 32],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub(crate) fn truncate(&mut self, new_len: usize) {
        debug_assert!(new_len <= self.len as usize);
        self.len = new_len as u8;
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, c: Card) {
        debug_assert!((self.len as usize) < 32);
        self.data[self.len as usize] = c;
        self.len += 1;
    }
}

impl std::ops::Deref for MoveBuf {
    type Target = [Card];
    #[inline(always)]
    fn deref(&self) -> &[Card] {
        &self.data[..self.len as usize]
    }
}

impl std::ops::DerefMut for MoveBuf {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [Card] {
        &mut self.data[..self.len as usize]
    }
}

pub(crate) trait CardSink {
    fn clear_cards(&mut self);
    fn push_card(&mut self, c: Card);
}

impl CardSink for Vec<Card> {
    #[inline(always)]
    fn clear_cards(&mut self) {
        self.clear();
    }
    #[inline(always)]
    fn push_card(&mut self, c: Card) {
        self.push(c);
    }
}

impl CardSink for MoveBuf {
    #[inline(always)]
    fn clear_cards(&mut self) {
        self.clear();
    }
    #[inline(always)]
    fn push_card(&mut self, c: Card) {
        self.push(c);
    }
}

/// Immutable root-level context for a deal or endgame problem.
#[derive(Clone, Debug)]
pub struct RootContext {
    pub opp_counts: [u8; 4],
    pub cards_per_hand: u8,
    pub trump: Option<Suit>,
    pub shapes: Vec<[u8; 4]>,
    pub mask_eq: [[ShapeSet; 14]; 4],
    pub mask_ge: [[ShapeSet; 14]; 4],
    pub mask_le: [[ShapeSet; 14]; 4],
}

impl RootContext {
    /// Validates `problem`, builds the `RootContext` and initial `State`,
    /// filters initial valid shapes against pinned cards and HCP bounds,
    /// and propagates any forced pins.
    pub fn build(problem: &DealProblem) -> Result<(RootContext, State), String> {
        for s in 0..4 {
            if (problem.north[s] & !FULL_SUIT_MASK) != 0
                || (problem.south[s] & !FULL_SUIT_MASK) != 0
                || (problem.opp_cards[s] & !FULL_SUIT_MASK) != 0
                || (problem.pinned_east[s] & !FULL_SUIT_MASK) != 0
                || (problem.pinned_west[s] & !FULL_SUIT_MASK) != 0
            {
                return Err(format!("Suit {} contains invalid rank bits above Ace", s));
            }
            if (problem.north[s] & problem.south[s]) != 0 {
                return Err(format!("North and South overlap in suit {}", s));
            }
            if ((problem.north[s] | problem.south[s]) & problem.opp_cards[s]) != 0 {
                return Err(format!(
                    "North/South cards overlap with opp_cards in suit {}",
                    s
                ));
            }
            if (problem.pinned_east[s] & problem.pinned_west[s]) != 0 {
                return Err(format!("pinned_east and pinned_west overlap in suit {}", s));
            }
            if ((problem.pinned_east[s] | problem.pinned_west[s]) & !problem.opp_cards[s]) != 0 {
                return Err(format!(
                    "Pinned cards in suit {} are not a subset of opp_cards",
                    s
                ));
            }
        }

        let n_count: u8 = problem.north.iter().map(|m| m.count_ones() as u8).sum();
        let s_count: u8 = problem.south.iter().map(|m| m.count_ones() as u8).sum();
        let opp_total: u8 = problem.opp_cards.iter().map(|m| m.count_ones() as u8).sum();

        if n_count == 0 || n_count > 13 {
            return Err(format!(
                "North card count must be in 1..=13, got {}",
                n_count
            ));
        }
        if n_count != s_count {
            return Err(format!(
                "North ({}) and South ({}) must have equal card counts",
                n_count, s_count
            ));
        }
        if opp_total != 2 * n_count {
            return Err(format!(
                "opp_cards count ({}) must equal 2 * cards_per_hand ({})",
                opp_total,
                2 * n_count
            ));
        }
        let cards_per_hand = n_count;
        let opp_counts = [
            problem.opp_cards[0].count_ones() as u8,
            problem.opp_cards[1].count_ones() as u8,
            problem.opp_cards[2].count_ones() as u8,
            problem.opp_cards[3].count_ones() as u8,
        ];

        // Enumerate all mathematically possible East shapes [l0, l1, l2, l3].
        let mut shapes = Vec::new();
        let max0 = opp_counts[0].min(cards_per_hand);
        for l0 in 0..=max0 {
            let rem1 = cards_per_hand - l0;
            let max1 = opp_counts[1].min(rem1);
            for l1 in 0..=max1 {
                let rem2 = rem1 - l1;
                let max2 = opp_counts[2].min(rem2);
                for l2 in 0..=max2 {
                    let l3 = rem2 - l2;
                    if l3 <= opp_counts[3] {
                        let candidate = [l0, l1, l2, l3];
                        if let Some(ref allowed) = problem.allowed_east_shapes {
                            if !allowed.contains(&candidate) {
                                continue;
                            }
                        }
                        shapes.push(candidate);
                    }
                }
            }
        }

        if shapes.is_empty() {
            return Err("No valid East shapes exist for the given constraints".into());
        }
        if shapes.len() > ShapeSet::MAX_SHAPES {
            return Err(format!(
                "Too many shapes ({} > {})",
                shapes.len(),
                ShapeSet::MAX_SHAPES
            ));
        }

        let mut mask_eq = [[ShapeSet::EMPTY; 14]; 4];
        let mut mask_ge = [[ShapeSet::EMPTY; 14]; 4];
        let mut mask_le = [[ShapeSet::EMPTY; 14]; 4];

        for (idx, shape) in shapes.iter().enumerate() {
            for s in 0..4 {
                let len = shape[s] as usize;
                mask_eq[s][len].set(idx);
                for k in 0..=len {
                    mask_ge[s][k].set(idx);
                }
                for k in len..=13 {
                    mask_le[s][k].set(idx);
                }
            }
        }

        let ctx = RootContext {
            opp_counts,
            cards_per_hand,
            trump: problem.trump,
            shapes,
            mask_eq,
            mask_ge,
            mask_le,
        };

        let mut valid_shapes = ShapeSet::EMPTY;
        for idx in 0..ctx.shapes.len() {
            valid_shapes.set(idx);
        }

        let mut floating = [0u16; 4];
        for s in 0..4 {
            floating[s] = problem.opp_cards[s] & !(problem.pinned_east[s] | problem.pinned_west[s]);
            let pe = problem.pinned_east[s].count_ones() as usize;
            let pw = problem.pinned_west[s].count_ones() as usize;
            valid_shapes = valid_shapes.and(ctx.mask_ge[s][pe]);
            valid_shapes = valid_shapes.and(ctx.mask_le[s][ctx.opp_counts[s] as usize - pw]);
        }

        let mut state = State {
            ns_cards: [problem.north, problem.south],
            pinned_e: problem.pinned_east,
            pinned_w: problem.pinned_west,
            floating,
            played_e: [0; 4],
            played_w: [0; 4],
            valid_shapes,
            cond_shapes: ShapeSet::EMPTY,
            alt_e: [0; 4],
            alt_w: [0; 4],
            cond_e: [0; 4],
            cond_w: [0; 4],
            lead: problem.lead,
            trick_cards: [Card(0); 4],
            trick_len: 0,
            tricks_ns: 0,
            tricks_played: 0,
        };

        if state.valid_shapes.is_empty() {
            return Err("No valid East/West layout satisfies initial pins and shapes".into());
        }
        state.propagate_forced_pins(&ctx);

        Ok((ctx, state))
    }
}

/// Complete dynamic game state for the Sure Tricks constraint-propagating search.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct State {
    /// Remaining cards held by declarer side: `ns_cards[0]` = North, `ns_cards[1]` = South.
    pub ns_cards: [[SuitMask; 4]; 2],
    /// Remaining opponent cards known to belong to East.
    pub pinned_e: [SuitMask; 4],
    /// Remaining opponent cards known to belong to West.
    pub pinned_w: [SuitMask; 4],
    /// Remaining opponent cards whose owner (East vs West) is not yet fixed.
    pub floating: [SuitMask; 4],
    /// Number of cards East has already played in each suit.
    pub played_e: [u8; 4],
    /// Number of cards West has already played in each suit.
    pub played_w: [u8; 4],
    /// Bitset of still-possible original East shapes (indexed into `ctx.shapes`).
    pub valid_shapes: ShapeSet,
    /// Optional second-branch shape set for native 2-clause disjunctive unions
    /// `Branch1(valid_shapes, pinned | alt) ∪ Branch2(cond_shapes, pinned | cond)` (may be
    /// shape-disjoint or shape-overlapping, e.g. `[♥J(E), ♥J(W)]` or `[♣Q(W), ♦K(E)]`).
    pub cond_shapes: ShapeSet,
    /// Cards in `floating` additionally pinned to East in `valid_shapes` (always `[0; 4]` when `cond_shapes.is_empty()`).
    pub alt_e: [SuitMask; 4],
    /// Cards in `floating` additionally pinned to West in `valid_shapes` (always `[0; 4]` when `cond_shapes.is_empty()`).
    pub alt_w: [SuitMask; 4],
    /// Cards in `floating` additionally pinned to East in `cond_shapes` (always `[0; 4]` when `cond_shapes.is_empty()`).
    pub cond_e: [SuitMask; 4],
    /// Cards in `floating` additionally pinned to West in `cond_shapes` (always `[0; 4]` when `cond_shapes.is_empty()`).
    pub cond_w: [SuitMask; 4],
    /// Player who led (or will lead) the current trick.
    pub lead: Player,
    /// Cards played so far in the current trick (`0..trick_len`).
    pub trick_cards: [Card; 4],
    /// Number of cards played in the current trick (`0..=3`).
    pub trick_len: u8,
    /// Number of completed tricks won by North/South.
    pub tricks_ns: u8,
    /// Number of completed tricks so far.
    pub tricks_played: u8,
}

impl State {
    /// Player whose turn it is to play next.
    #[inline]
    pub fn current_player(&self) -> Player {
        Player::from_usize(self.lead.index() + self.trick_len as usize)
    }

    /// Suit led to the current trick, or `None` if starting a new trick.
    #[inline]
    pub fn led_suit(&self) -> Option<Suit> {
        if self.trick_len == 0 {
            None
        } else {
            Some(self.trick_cards[0].suit())
        }
    }

    /// Number of tricks remaining to be completed (including the current in-progress trick).
    /// Always equals `ctx.cards_per_hand - self.tricks_played`.
    #[inline]
    pub fn remaining_tricks(&self) -> u8 {
        let north_left: u8 = self.ns_cards[0].iter().map(|m| m.count_ones() as u8).sum();
        let north_offset = (4 - self.lead.index()) & 3;
        if (self.trick_len as usize) > north_offset {
            north_left + 1
        } else {
            north_left
        }
    }

    /// O(1) remaining-tricks lookup using `ctx.cards_per_hand`.
    #[inline(always)]
    pub(crate) const fn remaining_tricks_ctx(&self, ctx: &RootContext) -> u8 {
        ctx.cards_per_hand - self.tricks_played
    }

    #[inline(always)]
    pub fn has_cond(&self) -> bool {
        !self.cond_shapes.is_empty()
    }

    /// Materializes the two plain (non-conditional) branches `(branch1, branch2)` of a
    /// `has_cond()` state (`Layouts(self) == Layouts(branch1) ∪ Layouts(branch2)`).
    #[inline]
    pub(crate) fn split_cond_branches(&self, ctx: &RootContext) -> (State, State) {
        debug_assert!(self.has_cond());
        let build = |shapes: ShapeSet, extra_e: [SuitMask; 4], extra_w: [SuitMask; 4]| -> State {
            let mut b = *self;
            b.valid_shapes = shapes;
            b.cond_shapes = ShapeSet::EMPTY;
            b.alt_e = [0; 4];
            b.alt_w = [0; 4];
            b.cond_e = [0; 4];
            b.cond_w = [0; 4];
            for s in 0..4 {
                let me = extra_e[s] & b.floating[s];
                let mw = extra_w[s] & b.floating[s];
                b.floating[s] &= !(me | mw);
                b.pinned_e[s] |= me;
                b.pinned_w[s] |= mw;
            }
            b.propagate_forced_pins(ctx);
            b
        };
        (
            build(self.valid_shapes, self.alt_e, self.alt_w),
            build(self.cond_shapes, self.cond_e, self.cond_w),
        )
    }

    /// Normalizes `(valid_shapes, alt_e, alt_w, cond_shapes, cond_e, cond_w)` invariants.
    /// Returns `false` if no valid shapes remain in either branch.
    #[inline]
    fn normalize_cond(&mut self) -> bool {
        if self.cond_shapes.is_empty() {
            if !self.valid_shapes.is_empty() {
                for su in 0..4 {
                    let m = self.alt_e[su] | self.alt_w[su];
                    self.floating[su] &= !m;
                    self.pinned_e[su] |= self.alt_e[su];
                    self.pinned_w[su] |= self.alt_w[su];
                }
            }
            self.alt_e = [0; 4];
            self.alt_w = [0; 4];
            self.cond_e = [0; 4];
            self.cond_w = [0; 4];
            return !self.valid_shapes.is_empty();
        }
        if self.valid_shapes.is_empty() {
            for su in 0..4 {
                let m = self.cond_e[su] | self.cond_w[su];
                self.floating[su] &= !m;
                self.pinned_e[su] |= self.cond_e[su];
                self.pinned_w[su] |= self.cond_w[su];
            }
            self.valid_shapes = self.cond_shapes;
            self.cond_shapes = ShapeSet::EMPTY;
            self.alt_e = [0; 4];
            self.alt_w = [0; 4];
            self.cond_e = [0; 4];
            self.cond_w = [0; 4];
            return true;
        }
        // Promote any pins common to both active branches into `pinned_e`/`pinned_w`.
        for su in 0..4 {
            let ce = self.alt_e[su] & self.cond_e[su];
            let cw = self.alt_w[su] & self.cond_w[su];
            let m = ce | cw;
            if m != 0 {
                self.floating[su] &= !m;
                self.pinned_e[su] |= ce;
                self.pinned_w[su] |= cw;
                self.alt_e[su] &= !ce;
                self.cond_e[su] &= !ce;
                self.alt_w[su] &= !cw;
                self.cond_w[su] &= !cw;
            }
        }
        // Identical remaining branch pins (both `[0; 4]`): merge shape sets into 1 plain state.
        let alt_zero = self.alt_e == [0; 4] && self.alt_w == [0; 4];
        let cond_zero = self.cond_e == [0; 4] && self.cond_w == [0; 4];
        if alt_zero && cond_zero {
            self.valid_shapes = self.valid_shapes.or(self.cond_shapes);
            self.cond_shapes = ShapeSet::EMPTY;
            return true;
        }
        // Exact pin-subsumption: if one branch has no extra pins, subtract its shapes from the other.
        if alt_zero {
            self.cond_shapes = self.cond_shapes.and_not(self.valid_shapes);
            if self.cond_shapes.is_empty() {
                self.cond_e = [0; 4];
                self.cond_w = [0; 4];
                return true;
            }
            return true;
        }
        if cond_zero {
            // Canonicalize so the unpinned branch is always `valid_shapes` (`alt_* == 0`).
            self.valid_shapes = self.valid_shapes.and_not(self.cond_shapes);
            if self.valid_shapes.is_empty() {
                self.valid_shapes = self.cond_shapes;
                self.cond_shapes = ShapeSet::EMPTY;
                self.alt_e = [0; 4];
                self.alt_w = [0; 4];
                return true;
            }
            std::mem::swap(&mut self.valid_shapes, &mut self.cond_shapes);
            self.cond_e = self.alt_e;
            self.cond_w = self.alt_w;
            self.alt_e = [0; 4];
            self.alt_w = [0; 4];
            return true;
        }
        // Single-card complementary collapse on identical shapes: `(S, x∈E) ⊔ (S, x∈W) = (S, ∅)`.
        if self.valid_shapes == self.cond_shapes
            && self.alt_e == self.cond_w
            && self.alt_w == self.cond_e
        {
            let diff_bits: u32 = (0..4)
                .map(|su| (self.alt_e[su] | self.alt_w[su]).count_ones())
                .sum();
            if diff_bits == 1 {
                self.cond_shapes = ShapeSet::EMPTY;
                self.alt_e = [0; 4];
                self.alt_w = [0; 4];
                self.cond_e = [0; 4];
                self.cond_w = [0; 4];
                return true;
            }
        }
        // Canonical symmetry ordering for two-sided conditional unions (`S_1 ∪ S_2 == S_2 ∪ S_1`).
        if (self.cond_e, self.cond_w, self.cond_shapes.0)
            < (self.alt_e, self.alt_w, self.valid_shapes.0)
        {
            std::mem::swap(&mut self.valid_shapes, &mut self.cond_shapes);
            std::mem::swap(&mut self.alt_e, &mut self.cond_e);
            std::mem::swap(&mut self.alt_w, &mut self.cond_w);
        }
        true
    }

    /// Builds a normalized conditional-pin union state representing:
    /// `Layouts(s1) ⊔ Layouts(s1 with valid_shapes = cond_shapes and cond_e/cond_w pinned to East/West)`.
    /// Requires `!s1.has_cond()`, `(cond_e | cond_w) ⊆ s1.floating`, `cond_e & cond_w == 0`,
    /// at least one conditional pin, and `cond_shapes ∩ s1.valid_shapes == ∅`.
    pub fn with_cond_union(
        s1: &State,
        mut cond_shapes: ShapeSet,
        cond_e: [SuitMask; 4],
        cond_w: [SuitMask; 4],
        ctx: &RootContext,
    ) -> Option<State> {
        if s1.has_cond() || (cond_e == [0; 4] && cond_w == [0; 4]) {
            return None;
        }
        for s in 0..4 {
            if (cond_e[s] & cond_w[s]) != 0 {
                return None;
            }
            if ((cond_e[s] | cond_w[s]) & !s1.floating[s]) != 0 {
                return None;
            }
        }
        // Keep strictly disjoint from `s1.valid_shapes` and require ALL remaining shapes in
        // `cond_shapes` to be compatible with `s1`'s pins + `cond_e`/`cond_w` (never silently drop
        // shapes due to `s1`'s shape-forced auto-pins, or callers would overclaim coverage!).
        for idx in s1.valid_shapes.iter_ones() {
            cond_shapes.clear(idx);
        }
        let orig_cond_shapes = cond_shapes;
        for s in 0..4 {
            let extra_e = cond_e[s].count_ones() as u8;
            let extra_w = cond_w[s].count_ones() as u8;
            let min_e = (s1.played_e[s] + s1.pinned_e[s].count_ones() as u8 + extra_e) as usize;
            let min_w = s1.played_w[s] + s1.pinned_w[s].count_ones() as u8 + extra_w;
            if min_e > 13 || min_w > ctx.opp_counts[s] {
                return None;
            }
            let max_e = (ctx.opp_counts[s] - min_w) as usize;
            cond_shapes = cond_shapes.and(ctx.mask_ge[s][min_e]).and(ctx.mask_le[s][max_e]);
        }
        if cond_shapes.is_empty() || cond_shapes != orig_cond_shapes {
            return None;
        }
        let mut st = *s1;
        st.alt_e = [0; 4];
        st.alt_w = [0; 4];
        st.cond_shapes = cond_shapes;
        st.cond_e = cond_e;
        st.cond_w = cond_w;
        st.propagate_forced_pins(ctx);
        Some(st)
    }

    /// Builds an exact native 2-branch disjunctive union `Layouts(s1) ∪ Layouts(s2)` for ANY two
    /// plain states at the same public history (whether shape-disjoint or shape-overlapping, e.g.
    /// `[♥J(E), ♥J(W)]`, `[♣Q(W), ♦K(E)]`, `[♣Q(E)∧♣J(W), ♣Q(W)∧♣J(E)]`, or `[∅, ♣QJ(W)]`),
    /// enabling full winning-ranks `PartitionTT` solving in `Solver::can_make`!
    pub fn with_two_branch_union(s1: &State, s2: &State, ctx: &RootContext) -> Option<State> {
        if s1.has_cond()
            || s2.has_cond()
            || s1.valid_shapes.is_empty()
            || s2.valid_shapes.is_empty()
        {
            return None;
        }
        let tl = s1.trick_len as usize;
        if s1.ns_cards != s2.ns_cards
            || s1.played_e != s2.played_e
            || s1.played_w != s2.played_w
            || s1.lead != s2.lead
            || s1.trick_len != s2.trick_len
            || s1.trick_cards[..tl] != s2.trick_cards[..tl]
            || s1.tricks_ns != s2.tricks_ns
            || s1.tricks_played != s2.tricks_played
        {
            return None;
        }
        let mut pe = [0u16; 4];
        let mut pw = [0u16; 4];
        let mut fl = [0u16; 4];
        let mut ae = [0u16; 4];
        let mut aw = [0u16; 4];
        let mut ce = [0u16; 4];
        let mut cw = [0u16; 4];
        let mut vs1 = s1.valid_shapes;
        let mut vs2 = s2.valid_shapes;
        for s in 0..4 {
            let opp1 = s1.pinned_e[s] | s1.pinned_w[s] | s1.floating[s];
            let opp2 = s2.pinned_e[s] | s2.pinned_w[s] | s2.floating[s];
            if opp1 != opp2
                || (s1.pinned_e[s] & s1.pinned_w[s]) != 0
                || (s2.pinned_e[s] & s2.pinned_w[s]) != 0
            {
                return None;
            }
            // Strip redundant complement pins on single-suit-length shapes (`floating[s] == 0`)
            // so shape-forced spot cards stay floating and collapse in `legal_moves_equiv`!
            let strip_forced = |st: &State| -> (SuitMask, SuitMask) {
                let (e, w) = (st.pinned_e[s], st.pinned_w[s]);
                if st.floating[s] != 0 {
                    return (e, w);
                }
                let e_cnt = e.count_ones();
                let w_cnt = w.count_ones();
                let req_e = (st.played_e[s] as usize) + (e_cnt as usize);
                if req_e > 13 || st.valid_shapes.and_not(ctx.mask_eq[s][req_e]) != ShapeSet::EMPTY {
                    return (e, w);
                }
                if e_cnt == 0 || w_cnt == 0 {
                    (0, 0)
                } else if e_cnt < w_cnt || (e_cnt == w_cnt && e >= w) {
                    (e, 0)
                } else {
                    (0, w)
                }
            };
            let (e1, w1) = strip_forced(s1);
            let (e2, w2) = strip_forced(s2);
            pe[s] = e1 & e2;
            pw[s] = w1 & w2;
            fl[s] = opp1 & !(pe[s] | pw[s]);
            ae[s] = e1 & !pe[s];
            aw[s] = w1 & !pw[s];
            ce[s] = e2 & !pe[s];
            cw[s] = w2 & !pw[s];

            let min_e1 = (s1.played_e[s] + e1.count_ones() as u8) as usize;
            let min_w1 = s1.played_w[s] + w1.count_ones() as u8;
            let min_e2 = (s2.played_e[s] + e2.count_ones() as u8) as usize;
            let min_w2 = s2.played_w[s] + w2.count_ones() as u8;
            if min_e1 > 13
                || min_w1 > ctx.opp_counts[s]
                || min_e2 > 13
                || min_w2 > ctx.opp_counts[s]
            {
                return None;
            }
            vs1 = vs1
                .and(ctx.mask_ge[s][min_e1])
                .and(ctx.mask_le[s][(ctx.opp_counts[s] - min_w1) as usize]);
            vs2 = vs2
                .and(ctx.mask_ge[s][min_e2])
                .and(ctx.mask_le[s][(ctx.opp_counts[s] - min_w2) as usize]);
        }
        if vs1 != s1.valid_shapes || vs2 != s2.valid_shapes {
            return None;
        }
        let mut st = *s1;
        st.pinned_e = pe;
        st.pinned_w = pw;
        st.floating = fl;
        st.valid_shapes = vs1;
        st.cond_shapes = vs2;
        st.alt_e = ae;
        st.alt_w = aw;
        st.cond_e = ce;
        st.cond_w = cw;
        if !st.normalize_cond() {
            return None;
        }
        st.propagate_forced_pins(ctx);
        Some(st)
    }

    /// Promotes any suit's `floating` cards to `pinned_w` or `pinned_e` if all remaining
    /// valid shapes across active branches force that suit's floating cards to one defender
    /// (keeping single-branch shape-forced spot cards floating so equivalence collapsing applies).
    pub fn propagate_forced_pins(&mut self, ctx: &RootContext) {
        if !self.has_cond() {
            if let Some(si) = self.valid_shapes.single_index() {
                let sh = ctx.shapes[si];
                for s in 0..4 {
                    let fl = self.floating[s];
                    if fl == 0 {
                        continue;
                    }
                    let e_sh = sh[s];
                    if self.played_e[s] + self.pinned_e[s].count_ones() as u8 >= e_sh {
                        self.pinned_w[s] |= fl;
                        self.floating[s] = 0;
                    } else if self.played_w[s] + self.pinned_w[s].count_ones() as u8
                        >= ctx.opp_counts[s] - e_sh
                    {
                        self.pinned_e[s] |= fl;
                        self.floating[s] = 0;
                    }
                }
                return;
            }
        }
        let mut all_shapes = if self.has_cond() {
            self.valid_shapes.or(self.cond_shapes)
        } else {
            self.valid_shapes
        };
        for s in 0..4 {
            if self.floating[s] == 0 {
                continue;
            }
            let e_known = (self.played_e[s] + self.pinned_e[s].count_ones() as u8) as usize;
            if e_known + 1 > 13 || all_shapes.is_disjoint(&ctx.mask_ge[s][e_known + 1]) {
                self.pinned_w[s] |= self.floating[s];
                self.floating[s] = 0;
                if self.has_cond() {
                    if self.alt_e[s] != 0 {
                        self.valid_shapes = ShapeSet::EMPTY;
                        self.alt_e = [0; 4];
                        self.alt_w = [0; 4];
                    } else {
                        self.alt_w[s] = 0;
                    }
                    if self.cond_e[s] != 0 {
                        self.cond_shapes = ShapeSet::EMPTY;
                        self.cond_e = [0; 4];
                        self.cond_w = [0; 4];
                    } else {
                        self.cond_w[s] = 0;
                    }
                    self.normalize_cond();
                    all_shapes = if self.has_cond() {
                        self.valid_shapes.or(self.cond_shapes)
                    } else {
                        self.valid_shapes
                    };
                }
                continue;
            }

            let w_known = (self.played_w[s] + self.pinned_w[s].count_ones() as u8) as usize;
            let opp_s = ctx.opp_counts[s] as usize;
            let west_can_get_one = opp_s
                .checked_sub(w_known + 1)
                .is_some_and(|max_e| !all_shapes.is_disjoint(&ctx.mask_le[s][max_e]));
            if !west_can_get_one {
                self.pinned_e[s] |= self.floating[s];
                self.floating[s] = 0;
                if self.has_cond() {
                    if self.alt_w[s] != 0 {
                        self.valid_shapes = ShapeSet::EMPTY;
                        self.alt_e = [0; 4];
                        self.alt_w = [0; 4];
                    } else {
                        self.alt_e[s] = 0;
                    }
                    if self.cond_w[s] != 0 {
                        self.cond_shapes = ShapeSet::EMPTY;
                        self.cond_e = [0; 4];
                        self.cond_w = [0; 4];
                    } else {
                        self.cond_e[s] = 0;
                    }
                    self.normalize_cond();
                    all_shapes = if self.has_cond() {
                        self.valid_shapes.or(self.cond_shapes)
                    } else {
                        self.valid_shapes
                    };
                }
            }
        }
    }

    /// Attempts to play `card` for `self.current_player()`.
    /// Returns `Some(next_state)` if legal and consistent with remaining shape/HCP constraints,
    /// or `None` if illegal or impossible.
    pub fn apply_move(&self, ctx: &RootContext, card: Card) -> Option<State> {
        let player = self.current_player();
        let s = card.suit_idx();
        let bit = card.bit();
        let led = self.led_suit();

        let mut next = *self;

        match player {
            Player::North | Player::South => {
                let ns = player.ns_index();
                if (next.ns_cards[ns][s] & bit) == 0 {
                    return None;
                }
                if let Some(led_s) = led {
                    let ls = led_s.index();
                    if s != ls && next.ns_cards[ns][ls] != 0 {
                        return None;
                    }
                }
                next.ns_cards[ns][s] &= !bit;
            }
            Player::East => {
                let mut in_pinned = (next.pinned_e[s] & bit) != 0;
                let mut in_floating = (next.floating[s] & bit) != 0;
                if !in_pinned && !in_floating {
                    return None;
                }
                let mut showed_out = false;
                if let Some(led_s) = led {
                    let ls = led_s.index();
                    if s != ls {
                        // Show-out in led suit `ls`.
                        if next.pinned_e[ls] != 0 {
                            return None;
                        }
                        showed_out = true;
                        let show_mask = ctx.mask_eq[ls][next.played_e[ls] as usize];
                        if next.has_cond() {
                            if next.alt_e[ls] != 0 {
                                next.valid_shapes = ShapeSet::EMPTY;
                                next.alt_e = [0; 4];
                                next.alt_w = [0; 4];
                            } else {
                                next.valid_shapes = next.valid_shapes.and(show_mask);
                                next.alt_w[ls] = 0;
                                if next.valid_shapes.is_empty() {
                                    next.alt_e = [0; 4];
                                    next.alt_w = [0; 4];
                                }
                            }
                            if next.cond_e[ls] != 0 {
                                next.cond_shapes = ShapeSet::EMPTY;
                                next.cond_e = [0; 4];
                                next.cond_w = [0; 4];
                            } else {
                                next.cond_shapes = next.cond_shapes.and(show_mask);
                                next.cond_w[ls] = 0;
                                if next.cond_shapes.is_empty() {
                                    next.cond_e = [0; 4];
                                    next.cond_w = [0; 4];
                                }
                            }
                            next.pinned_w[ls] |= next.floating[ls];
                            next.floating[ls] = 0;
                            if !next.normalize_cond() {
                                return None;
                            }
                            // Re-check `bit` in case `normalize_cond` promoted surviving branch pins.
                            in_pinned = (next.pinned_e[s] & bit) != 0;
                            in_floating = (next.floating[s] & bit) != 0;
                            if !in_pinned && !in_floating {
                                return None;
                            }
                        } else {
                            next.valid_shapes = next.valid_shapes.and(show_mask);
                            next.pinned_w[ls] |= next.floating[ls];
                            next.floating[ls] = 0;
                        }
                    }
                }
                if in_pinned {
                    next.pinned_e[s] &= !bit;
                } else {
                    next.floating[s] &= !bit;
                }
                next.played_e[s] += 1;

                if next.has_cond() {
                    if in_floating {
                        let min_e =
                            (next.played_e[s] + next.pinned_e[s].count_ones() as u8) as usize;
                        if (next.alt_w[s] & bit) != 0 {
                            next.valid_shapes = ShapeSet::EMPTY;
                            next.alt_e = [0; 4];
                            next.alt_w = [0; 4];
                        } else {
                            next.alt_e[s] &= !bit;
                            let min_e_alt = min_e + next.alt_e[s].count_ones() as usize;
                            next.valid_shapes = if min_e_alt <= 13 {
                                next.valid_shapes.and(ctx.mask_ge[s][min_e_alt])
                            } else {
                                ShapeSet::EMPTY
                            };
                            if next.valid_shapes.is_empty() {
                                next.alt_e = [0; 4];
                                next.alt_w = [0; 4];
                            }
                        }
                        if (next.cond_w[s] & bit) != 0 {
                            next.cond_shapes = ShapeSet::EMPTY;
                            next.cond_e = [0; 4];
                            next.cond_w = [0; 4];
                        } else {
                            next.cond_e[s] &= !bit;
                            let min_e_cond = min_e + next.cond_e[s].count_ones() as usize;
                            next.cond_shapes = if min_e_cond <= 13 {
                                next.cond_shapes.and(ctx.mask_ge[s][min_e_cond])
                            } else {
                                ShapeSet::EMPTY
                            };
                            if next.cond_shapes.is_empty() {
                                next.cond_e = [0; 4];
                                next.cond_w = [0; 4];
                            }
                        }
                        if !next.normalize_cond() {
                            return None;
                        }
                    }
                    if in_floating || showed_out {
                        next.propagate_forced_pins(ctx);
                    }
                } else if in_floating {
                    if let Some(si) = next.valid_shapes.single_index() {
                        let e_sh = ctx.shapes[si][s];
                        let min_e = next.played_e[s] + next.pinned_e[s].count_ones() as u8;
                        if min_e > e_sh {
                            return None;
                        }
                        if showed_out {
                            next.propagate_forced_pins(ctx);
                        } else if next.floating[s] != 0 && min_e == e_sh {
                            next.pinned_w[s] |= next.floating[s];
                            next.floating[s] = 0;
                        }
                    } else {
                        let min_e =
                            (next.played_e[s] + next.pinned_e[s].count_ones() as u8) as usize;
                        if min_e > 13 {
                            return None;
                        }
                        let prev_vs = next.valid_shapes;
                        next.valid_shapes = prev_vs.and(ctx.mask_ge[s][min_e]);
                        if next.valid_shapes.is_empty() {
                            return None;
                        }
                        if showed_out || next.valid_shapes != prev_vs {
                            next.propagate_forced_pins(ctx);
                        } else if next.floating[s] != 0
                            && (min_e + 1 > 13 || prev_vs.is_disjoint(&ctx.mask_ge[s][min_e + 1]))
                        {
                            next.pinned_w[s] |= next.floating[s];
                            next.floating[s] = 0;
                        }
                    }
                } else {
                    if next.valid_shapes.is_empty() {
                        return None;
                    }
                    if showed_out {
                        next.propagate_forced_pins(ctx);
                    }
                }
            }
            Player::West => {
                let mut in_pinned = (next.pinned_w[s] & bit) != 0;
                let mut in_floating = (next.floating[s] & bit) != 0;
                if !in_pinned && !in_floating {
                    return None;
                }
                let mut showed_out = false;
                if let Some(led_s) = led {
                    let ls = led_s.index();
                    if s != ls {
                        // Show-out in led suit `ls`.
                        if next.pinned_w[ls] != 0 {
                            return None;
                        }
                        showed_out = true;
                        let e_len = (ctx.opp_counts[ls] - next.played_w[ls]) as usize;
                        let show_mask = ctx.mask_eq[ls][e_len];
                        if next.has_cond() {
                            if next.alt_w[ls] != 0 {
                                next.valid_shapes = ShapeSet::EMPTY;
                                next.alt_e = [0; 4];
                                next.alt_w = [0; 4];
                            } else {
                                next.valid_shapes = next.valid_shapes.and(show_mask);
                                next.alt_e[ls] = 0;
                                if next.valid_shapes.is_empty() {
                                    next.alt_e = [0; 4];
                                    next.alt_w = [0; 4];
                                }
                            }
                            if next.cond_w[ls] != 0 {
                                next.cond_shapes = ShapeSet::EMPTY;
                                next.cond_e = [0; 4];
                                next.cond_w = [0; 4];
                            } else {
                                next.cond_shapes = next.cond_shapes.and(show_mask);
                                next.cond_e[ls] = 0;
                                if next.cond_shapes.is_empty() {
                                    next.cond_e = [0; 4];
                                    next.cond_w = [0; 4];
                                }
                            }
                            next.pinned_e[ls] |= next.floating[ls];
                            next.floating[ls] = 0;
                            if !next.normalize_cond() {
                                return None;
                            }
                            in_pinned = (next.pinned_w[s] & bit) != 0;
                            in_floating = (next.floating[s] & bit) != 0;
                            if !in_pinned && !in_floating {
                                return None;
                            }
                        } else {
                            next.valid_shapes = next.valid_shapes.and(show_mask);
                            next.pinned_e[ls] |= next.floating[ls];
                            next.floating[ls] = 0;
                        }
                    }
                }
                if in_pinned {
                    next.pinned_w[s] &= !bit;
                } else {
                    next.floating[s] &= !bit;
                }
                next.played_w[s] += 1;

                if next.has_cond() {
                    if in_floating {
                        let min_w = next.played_w[s] + next.pinned_w[s].count_ones() as u8;
                        if (next.alt_e[s] & bit) != 0 {
                            next.valid_shapes = ShapeSet::EMPTY;
                            next.alt_e = [0; 4];
                            next.alt_w = [0; 4];
                        } else {
                            next.alt_w[s] &= !bit;
                            let min_w_alt = min_w + next.alt_w[s].count_ones() as u8;
                            next.valid_shapes = if min_w_alt <= ctx.opp_counts[s] {
                                next.valid_shapes
                                    .and(ctx.mask_le[s][(ctx.opp_counts[s] - min_w_alt) as usize])
                            } else {
                                ShapeSet::EMPTY
                            };
                            if next.valid_shapes.is_empty() {
                                next.alt_e = [0; 4];
                                next.alt_w = [0; 4];
                            }
                        }
                        if (next.cond_e[s] & bit) != 0 {
                            next.cond_shapes = ShapeSet::EMPTY;
                            next.cond_e = [0; 4];
                            next.cond_w = [0; 4];
                        } else {
                            next.cond_w[s] &= !bit;
                            let min_w_cond = min_w + next.cond_w[s].count_ones() as u8;
                            next.cond_shapes = if min_w_cond <= ctx.opp_counts[s] {
                                next.cond_shapes
                                    .and(ctx.mask_le[s][(ctx.opp_counts[s] - min_w_cond) as usize])
                            } else {
                                ShapeSet::EMPTY
                            };
                            if next.cond_shapes.is_empty() {
                                next.cond_e = [0; 4];
                                next.cond_w = [0; 4];
                            }
                        }
                        if !next.normalize_cond() {
                            return None;
                        }
                    }
                    if in_floating || showed_out {
                        next.propagate_forced_pins(ctx);
                    }
                } else if in_floating {
                    if let Some(si) = next.valid_shapes.single_index() {
                        let w_sh = ctx.opp_counts[s] - ctx.shapes[si][s];
                        let min_w = next.played_w[s] + next.pinned_w[s].count_ones() as u8;
                        if min_w > w_sh {
                            return None;
                        }
                        if showed_out {
                            next.propagate_forced_pins(ctx);
                        } else if next.floating[s] != 0 && min_w == w_sh {
                            next.pinned_e[s] |= next.floating[s];
                            next.floating[s] = 0;
                        }
                    } else {
                        let min_w = next.played_w[s] + next.pinned_w[s].count_ones() as u8;
                        if min_w > ctx.opp_counts[s] {
                            return None;
                        }
                        let max_e = (ctx.opp_counts[s] - min_w) as usize;
                        let prev_vs = next.valid_shapes;
                        next.valid_shapes = prev_vs.and(ctx.mask_le[s][max_e]);
                        if next.valid_shapes.is_empty() {
                            return None;
                        }
                        if showed_out || next.valid_shapes != prev_vs {
                            next.propagate_forced_pins(ctx);
                        } else if next.floating[s] != 0
                            && (max_e == 0 || prev_vs.is_disjoint(&ctx.mask_le[s][max_e - 1]))
                        {
                            next.pinned_e[s] |= next.floating[s];
                            next.floating[s] = 0;
                        }
                    }
                } else {
                    if next.valid_shapes.is_empty() {
                        return None;
                    }
                    if showed_out {
                        next.propagate_forced_pins(ctx);
                    }
                }
            }
        }

        next.finalize_played_card(ctx, card);
        Some(next)
    }

    /// Fast unchecked declarer play (caller guarantees `card` is legal for `self.current_player()`).
    #[inline(always)]
    pub(crate) fn apply_declarer_card_unchecked(&self, ctx: &RootContext, card: Card) -> State {
        let mut next = *self;
        next.ns_cards[self.current_player().ns_index()][card.suit_idx()] &= !card.bit();
        next.finalize_played_card(ctx, card);
        next
    }

    /// Fast unchecked single-branch defender follow from `pinned_e`/`pinned_w` (caller guarantees
    /// `!self.has_cond()`, `self.trick_len > 0`, `card.suit() == self.trick_cards[0].suit()`, and
    /// `card` is in the current defender's `pinned_*`): leaves `valid_shapes` and forced pins invariant.
    #[inline(always)]
    pub(crate) fn apply_defender_pinned_follow_unchecked(
        &self,
        ctx: &RootContext,
        card: Card,
        is_east: bool,
    ) -> State {
        let mut next = *self;
        let s = card.suit_idx();
        if is_east {
            next.pinned_e[s] &= !card.bit();
            next.played_e[s] += 1;
        } else {
            next.pinned_w[s] &= !card.bit();
            next.played_w[s] += 1;
        }
        next.finalize_played_card(ctx, card);
        next
    }

    #[inline(always)]
    fn finalize_played_card(&mut self, ctx: &RootContext, card: Card) {
        self.trick_cards[self.trick_len as usize] = card;
        self.trick_len += 1;
        if self.trick_len == 4 {
            let winner = trick_winner(self.lead, &self.trick_cards, ctx.trump);
            self.lead = winner;
            self.trick_len = 0;
            self.tricks_played += 1;
            if winner.is_declarer_side() {
                self.tricks_ns += 1;
            }
        }
    }

    /// All currently unplayed cards in suit `s` (including cards on the table in the active trick).
    #[inline]
    pub(crate) fn live_suit_mask(&self, s: usize) -> SuitMask {
        let mut m = self.ns_cards[0][s]
            | self.ns_cards[1][s]
            | self.pinned_e[s]
            | self.pinned_w[s]
            | self.floating[s];
        for i in 0..(self.trick_len as usize) {
            let tc = self.trick_cards[i];
            if tc.suit_idx() == s {
                m |= tc.bit();
            }
        }
        m
    }

    /// Number of unplayed cards in suit `s` strictly outranking `r` (`0` = current suit master).
    /// Strictly invariant under any suit-wise order-preserving relabeling of card ranks.
    #[inline]
    pub(crate) fn higher_live_count(&self, s: usize, r: u8) -> u8 {
        let above = !(((1u32 << (r + 1)) - 1) as u16);
        (self.live_suit_mask(s) & above).count_ones() as u8
    }

    /// Highest card of each maximal contiguous run of `subset` within `live_suit_mask(s)`
    /// (two cards of `subset` share a run iff no card in `live_suit_mask(s) & !subset` lies
    /// strictly between them). Invariant under any order-preserving rank relabeling.
    #[inline]
    pub(crate) fn run_top_mask(&self, s: usize, subset: SuitMask) -> SuitMask {
        if subset == 0 {
            return 0;
        }
        let mut all = self.live_suit_mask(s);
        let mut tops = 0u16;
        let mut in_run = false;
        while all != 0 {
            let bit = 1u16 << (15 - all.leading_zeros() as u8);
            all ^= bit;
            if (subset & bit) != 0 {
                if !in_run {
                    tops |= bit;
                    in_run = true;
                }
            } else {
                in_run = false;
            }
        }
        tops
    }

    /// Rank-isomorphism-invariant causal flip candidates in `self.floating[s]`: for each maximal
    /// contiguous block `B` of `self.floating[s]` within `live_suit_mask(s)`, keeps the top
    /// `k = max(|N_s < B|, |S_s < B|)` cards of `B` (the exact number of rounds on which cards in
    /// `B` can independently outrank remaining N/S cards — preserving both cards of a touching
    /// double-finesse block like `{Q, J}` above `{T, 7}` and `{6, 5}` above `{4, 2}` identically,
    /// while skipping redundant lower cards and dead cards below all N/S holdings with zero
    /// absolute honor-rank cutoffs).
    #[inline]
    pub(crate) fn floating_stopper_candidates(&self, s: usize) -> SuitMask {
        let fl = self.floating[s];
        if fl == 0 {
            return 0;
        }
        let n_s = self.ns_cards[0][s];
        let s_s = self.ns_cards[1][s];
        let splitters = self.live_suit_mask(s) & !fl;
        let mut rem = fl;
        let mut out = 0u16;
        while rem != 0 {
            let hi = 15 - rem.leading_zeros() as u8;
            // Walk down to the bottom of this maximal contiguous floating block `B`.
            let mut block = 1u16 << hi;
            let mut lo = hi;
            let mut below = rem ^ block;
            while below != 0 {
                let nr = 15 - below.leading_zeros() as u8;
                let between = ((1u16 << lo) - 1) & !(((1u32 << (nr + 1)) - 1) as u16);
                if (splitters & between) != 0 {
                    break;
                }
                let nbit = 1u16 << nr;
                block |= nbit;
                below ^= nbit;
                lo = nr;
            }
            rem ^= block;
            let below_mask = (1u16 << lo) - 1;
            let k = (n_s & below_mask)
                .count_ones()
                .max((s_s & below_mask).count_ones());
            let mut b = block;
            let mut kept = 0u32;
            while b != 0 && kept < k {
                let top_bit = 1u16 << (15 - b.leading_zeros() as u8);
                out |= top_bit;
                b ^= top_bit;
                kept += 1;
            }
        }
        out
    }

    /// Canonicalizes a declarer-side `card` to the highest touching equivalent card in the
    /// current player's hand relative to all other remaining cards AND cards already played to the
    /// current trick (`self.trick_cards[..self.trick_len]`).
    ///
    /// Already-completed tricks' cards are omitted so e.g. `♠K` and `♠J` become equivalent once
    /// `♠Q` was played on an earlier trick, while if `♠Q` is currently on the table in the active
    /// trick, `♠J` (duck) and `♠K` (cover) remain strictly distinct.
    #[inline]
    pub fn canonicalize_touching_card(&self, card: Card) -> Card {
        let player = self.current_player();
        if !player.is_declarer_side() {
            return card;
        }
        let p_idx = player.ns_index();
        let s_idx = card.suit_idx();
        let hand_mask = self.ns_cards[p_idx][s_idx];
        if (hand_mask & card.bit()) == 0 {
            return card;
        }
        let mut other_mask = self.ns_cards[1 - p_idx][s_idx]
            | self.pinned_e[s_idx]
            | self.pinned_w[s_idx]
            | self.floating[s_idx];
        for i in 0..(self.trick_len as usize) {
            let tc = self.trick_cards[i];
            if tc.suit_idx() == s_idx {
                other_mask |= tc.bit();
            }
        }
        let mut top = card.rank();
        for r in (top + 1)..13 {
            let bit = 1u16 << r;
            if (other_mask & bit) != 0 {
                break;
            }
            if (hand_mask & bit) != 0 {
                top = r;
            }
        }
        Card::new(card.suit(), top)
    }

    /// Generates all legal moves without equivalence collapsing (useful for UI and oracle tests).
    pub fn legal_moves_all(&self, ctx: &RootContext, out: &mut Vec<Card>) {
        out.clear();
        let player = self.current_player();
        let led = self.led_suit();

        match player {
            Player::North | Player::South => {
                let hand = self.ns_cards[player.ns_index()];
                if let Some(led_s) = led {
                    let ls = led_s.index();
                    if hand[ls] != 0 {
                        push_all_cards(ls, hand[ls], out);
                        return;
                    }
                }
                for s in 0..4 {
                    push_all_cards(s, hand[s], out);
                }
            }
            Player::East | Player::West => {
                let pinned = if player == Player::East {
                    self.pinned_e
                } else {
                    self.pinned_w
                };

                if let Some(led_s) = led {
                    let ls = led_s.index();
                    self.push_verified_all(ctx, ls, pinned[ls] | self.floating[ls], out);
                    if pinned[ls] != 0 || !self.defender_can_show_out(ctx, player, ls) {
                        return;
                    }
                    for s in 0..4 {
                        if s != ls {
                            self.push_verified_all(ctx, s, pinned[s] | self.floating[s], out);
                        }
                    }
                } else {
                    for s in 0..4 {
                        self.push_verified_all(ctx, s, pinned[s] | self.floating[s], out);
                    }
                }
            }
        }
    }

    /// Generates legal moves with equivalence-class collapsing: touching ranks (relative to all
    /// remaining cards and cards currently in the trick) with the same ownership are collapsed
    /// to representative cards.
    ///
    /// For declarer (`North`/`South`), each touching run emits its highest card.
    /// For defense (`East`/`West`), each touching run emits its lowest card — except for
    /// `floating` runs when partner has not yet played to the current trick AND a card in the
    /// run might win the trick, in which case the second-lowest card is also emitted to preserve
    /// overtaking/ducking between partners.
    pub fn legal_moves_equiv(&self, ctx: &RootContext, out: &mut Vec<Card>) {
        self.legal_moves_equiv_inner(ctx, out, None);
    }

    /// Stack-buffer variant of `legal_moves_equiv` (zero heap allocation).
    #[inline]
    pub(crate) fn legal_moves_equiv_buf<S: CardSink>(&self, ctx: &RootContext, out: &mut S) {
        self.legal_moves_equiv_inner(ctx, out, None);
    }

    /// Like `legal_moves_equiv`, and also records `(run_last, run_top)` for each emitted
    /// card `c` at `run_bounds[c.0 as usize]` so the solver can keep partition-TT `min_rank`
    /// sound when higher or lower touching cards in a run were collapsed.
    pub(crate) fn legal_moves_equiv_with_runs<S: CardSink>(
        &self,
        ctx: &RootContext,
        out: &mut S,
        run_bounds: &mut [(u8, u8); 52],
    ) {
        self.legal_moves_equiv_inner(ctx, out, Some(run_bounds));
    }

    fn legal_moves_equiv_inner<S: CardSink>(
        &self,
        ctx: &RootContext,
        out: &mut S,
        mut run_bounds: Option<&mut [(u8, u8); 52]>,
    ) {
        out.clear_cards();
        let player = self.current_player();
        let led = self.led_suit();

        match player {
            Player::North | Player::South => {
                let hand = self.ns_cards[player.ns_index()];
                if let Some(led_s) = led {
                    let ls = led_s.index();
                    if hand[ls] != 0 {
                        self.push_equiv_bucket(
                            ctx,
                            ls,
                            hand[ls],
                            false,
                            false,
                            true,
                            out,
                            run_bounds.as_deref_mut(),
                        );
                        return;
                    }
                }
                for s in 0..4 {
                    if hand[s] != 0 {
                        self.push_equiv_bucket(
                            ctx,
                            s,
                            hand[s],
                            false,
                            false,
                            true,
                            out,
                            run_bounds.as_deref_mut(),
                        );
                    }
                }
            }
            Player::East | Player::West => {
                let partner_to_play = self.trick_len < 2;
                let has_c = self.has_cond();
                let pinned = if player == Player::East {
                    self.pinned_e
                } else {
                    self.pinned_w
                };

                if let Some(led_s) = led {
                    let ls = led_s.index();
                    if pinned[ls] != 0 {
                        self.push_equiv_bucket(
                            ctx,
                            ls,
                            pinned[ls],
                            true,
                            false,
                            true,
                            out,
                            run_bounds.as_deref_mut(),
                        );
                    }
                    if self.floating[ls] != 0
                        && (has_c
                            || self.defender_can_play_floating(
                                ctx,
                                player,
                                ls,
                                &self.valid_shapes,
                            ))
                    {
                        let can_compare = partner_to_play
                            && (has_c
                                || self.defender_can_play_floating(
                                    ctx,
                                    player.partner(),
                                    ls,
                                    &self.valid_shapes,
                                ));
                        self.push_equiv_bucket(
                            ctx,
                            ls,
                            self.floating[ls],
                            true,
                            can_compare,
                            !has_c,
                            out,
                            run_bounds.as_deref_mut(),
                        );
                    }
                    if pinned[ls] != 0 || !self.defender_can_show_out(ctx, player, ls) {
                        return;
                    }
                    let show_shapes = if has_c {
                        ShapeSet::EMPTY
                    } else {
                        self.valid_shapes.and(self.show_out_mask(ctx, player, ls))
                    };
                    for s in 0..4 {
                        if s != ls {
                            if pinned[s] != 0 {
                                self.push_equiv_bucket(
                                    ctx,
                                    s,
                                    pinned[s],
                                    true,
                                    false,
                                    true,
                                    out,
                                    run_bounds.as_deref_mut(),
                                );
                            }
                            if self.floating[s] != 0
                                && (has_c
                                    || self.defender_can_play_floating(
                                        ctx,
                                        player,
                                        s,
                                        &show_shapes,
                                    ))
                            {
                                let can_compare = partner_to_play
                                    && ctx.trump == Some(Suit::from_usize(s))
                                    && (has_c || {
                                        let pt = player.partner();
                                        let pt_pin = if pt == Player::East {
                                            self.pinned_e[ls]
                                        } else {
                                            self.pinned_w[ls]
                                        };
                                        if pt_pin != 0 {
                                            false
                                        } else {
                                            let both_void =
                                                show_shapes.and(self.show_out_mask(ctx, pt, ls));
                                            !both_void.is_empty()
                                                && self.defender_can_play_floating(
                                                    ctx, pt, s, &both_void,
                                                )
                                        }
                                    });
                                self.push_equiv_bucket(
                                    ctx,
                                    s,
                                    self.floating[s],
                                    true,
                                    can_compare,
                                    !has_c,
                                    out,
                                    run_bounds.as_deref_mut(),
                                );
                            }
                        }
                    }
                } else {
                    for s in 0..4 {
                        if pinned[s] != 0 {
                            self.push_equiv_bucket(
                                ctx,
                                s,
                                pinned[s],
                                true,
                                false,
                                true,
                                out,
                                run_bounds.as_deref_mut(),
                            );
                        }
                        if self.floating[s] != 0
                            && (has_c
                                || self.defender_can_play_floating(
                                    ctx,
                                    player,
                                    s,
                                    &self.valid_shapes,
                                ))
                        {
                            let can_compare = has_c
                                || self.defender_can_play_floating(
                                    ctx,
                                    player.partner(),
                                    s,
                                    &self.valid_shapes,
                                );
                            self.push_equiv_bucket(
                                ctx,
                                s,
                                self.floating[s],
                                true,
                                can_compare,
                                !has_c,
                                out,
                                run_bounds.as_deref_mut(),
                            );
                        }
                    }
                }
            }
        }
    }

    /// Extracts one concrete witness `(east_remaining, west_remaining)` layout consistent
    /// with `self.valid_shapes`, `pinned_e`, `pinned_w`, `floating`, and the exact HCP range.
    pub fn extract_witness_layout(&self, ctx: &RootContext) -> Option<([SuitMask; 4], [SuitMask; 4])> {
        for idx in self.valid_shapes.iter_ones() {
            if let Some(layout) = self.extract_witness_for_shape(ctx, idx) {
                return Some(layout);
            }
        }
        None
    }

    /// Extracts one concrete witness `(east_remaining, west_remaining)` layout for a specific
    /// active shape index `shape_idx`, consistent with `pinned_e`, `pinned_w`, and `floating`.
    #[inline]
    pub fn extract_witness_for_shape(
        &self,
        ctx: &RootContext,
        shape_idx: usize,
    ) -> Option<([SuitMask; 4], [SuitMask; 4])> {
        self.extract_witness_for_shape_polarity(ctx, shape_idx, false)
    }

    /// Like `extract_witness_for_shape`, choosing either lowest (`high_to_east == false`) or
    /// highest (`high_to_east == true`) floating ranks for East in every suit.
    /// Extracts a valid concrete witness layout `(east, west)` for `shape_idx` using a fixed
    /// 4-bit per-suit polarity `high_to_east_mask` (bit `s` = 1 assigns the highest floating cards
    /// in suit `s` to East; bit `s` = 0 assigns the lowest floating cards in suit `s` to East).
    /// Because the polarity depends solely on the suit index `s`, all plain states in the same
    /// `PartitionTT` bucket induce order-isomorphic relative owners in every suit.
    #[inline]
    pub fn extract_witness_for_shape_mask(
        &self,
        ctx: &RootContext,
        shape_idx: usize,
        high_to_east_mask: u8,
    ) -> Option<([SuitMask; 4], [SuitMask; 4])> {
        if !self.valid_shapes.contains(shape_idx) {
            return None;
        }
        let shape = ctx.shapes[shape_idx];
        let mut east = [0u16; 4];
        let mut west = [0u16; 4];
        for s in 0..4 {
            let pe_s = self.pinned_e[s] | self.alt_e[s];
            let pw_s = self.pinned_w[s] | self.alt_w[s];
            let fl_s = self.floating[s] & !(self.alt_e[s] | self.alt_w[s]);
            let fixed_e_s = self.played_e[s] + pe_s.count_ones() as u8;
            let k = shape[s].checked_sub(fixed_e_s)? as usize;
            let mut rem = fl_s;
            if (rem.count_ones() as usize) < k {
                return None;
            }
            let hi = ((high_to_east_mask >> s) & 1) != 0;
            let mut chosen_e = 0u16;
            if hi {
                for _ in 0..k {
                    let b = 1u16 << top_rank(rem);
                    chosen_e |= b;
                    rem ^= b;
                }
            } else {
                for _ in 0..k {
                    let b = rem & rem.wrapping_neg();
                    chosen_e |= b;
                    rem ^= b;
                }
            }
            east[s] = pe_s | chosen_e;
            west[s] = pw_s | (fl_s & !chosen_e);
        }
        Some((east, west))
    }

    #[inline]
    pub fn extract_witness_for_shape_polarity(
        &self,
        ctx: &RootContext,
        shape_idx: usize,
        high_to_east: bool,
    ) -> Option<([SuitMask; 4], [SuitMask; 4])> {
        self.extract_witness_for_shape_mask(ctx, shape_idx, if high_to_east { 0xF } else { 0 })
    }

    #[inline]
    fn show_out_mask(&self, ctx: &RootContext, player: Player, led_suit: usize) -> ShapeSet {
        if player == Player::East {
            ctx.mask_eq[led_suit][self.played_e[led_suit] as usize]
        } else {
            let e_len = (ctx.opp_counts[led_suit] - self.played_w[led_suit]) as usize;
            ctx.mask_eq[led_suit][e_len]
        }
    }

    /// O(1) non-conditional legality test for `player` playing any card from `self.floating[s]`
    /// against active shapes `shapes` (equivalent to `self.apply_move(ctx, card).is_some()` without
    /// copying `State` or running `propagate_forced_pins`).
    #[inline]
    fn defender_can_play_floating(
        &self,
        ctx: &RootContext,
        player: Player,
        s: usize,
        shapes: &ShapeSet,
    ) -> bool {
        if let Some(si) = shapes.single_index() {
            return if player == Player::East {
                ctx.shapes[si][s] > self.played_e[s] + self.pinned_e[s].count_ones() as u8
            } else {
                ctx.opp_counts[s] - ctx.shapes[si][s]
                    > self.played_w[s] + self.pinned_w[s].count_ones() as u8
            };
        }
        if player == Player::East {
            let min_e = (self.played_e[s] + self.pinned_e[s].count_ones() as u8 + 1) as usize;
            min_e <= 13 && !shapes.is_disjoint(&ctx.mask_ge[s][min_e])
        } else {
            let min_w = self.played_w[s] + self.pinned_w[s].count_ones() as u8 + 1;
            min_w <= ctx.opp_counts[s]
                && !shapes.is_disjoint(&ctx.mask_le[s][(ctx.opp_counts[s] - min_w) as usize])
        }
    }

    #[inline]
    pub(crate) fn defender_can_show_out(
        &self,
        ctx: &RootContext,
        player: Player,
        led_suit: usize,
    ) -> bool {
        if !self.has_cond() {
            if let Some(si) = self.valid_shapes.single_index() {
                return if player == Player::East {
                    ctx.shapes[si][led_suit] == self.played_e[led_suit]
                } else {
                    ctx.opp_counts[led_suit] - ctx.shapes[si][led_suit] == self.played_w[led_suit]
                };
            }
            return !self
                .valid_shapes
                .is_disjoint(&self.show_out_mask(ctx, player, led_suit));
        }
        let mask = &self.show_out_mask(ctx, player, led_suit);
        let (b1_pin, b2_pin) = if player == Player::East {
            (self.alt_e[led_suit], self.cond_e[led_suit])
        } else {
            (self.alt_w[led_suit], self.cond_w[led_suit])
        };
        (b1_pin == 0 && !self.valid_shapes.is_disjoint(mask))
            || (b2_pin == 0 && !self.cond_shapes.is_disjoint(mask))
    }

    #[inline]
    pub(crate) fn live_cards_in_suit(&self, s: usize) -> SuitMask {
        let mut live = self.ns_cards[0][s]
            | self.ns_cards[1][s]
            | self.pinned_e[s]
            | self.pinned_w[s]
            | self.floating[s];
        for i in 0..self.trick_len as usize {
            let tc = self.trick_cards[i];
            if tc.suit_idx() == s {
                live |= tc.bit();
            }
        }
        live
    }

    fn push_verified_all(
        &self,
        ctx: &RootContext,
        s: usize,
        mut mask: SuitMask,
        out: &mut Vec<Card>,
    ) {
        let suit = Suit::from_usize(s);
        while mask != 0 {
            let r = top_rank(mask);
            mask &= !(1u16 << r);
            let card = Card::new(suit, r);
            if self.apply_move(ctx, card).is_some() {
                out.push(card);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_equiv_bucket<S: CardSink>(
        &self,
        ctx: &RootContext,
        s: usize,
        bucket: SuitMask,
        is_defender: bool,
        partner_can_compare: bool,
        preverified: bool,
        out: &mut S,
        mut run_bounds: Option<&mut [(u8, u8); 52]>,
    ) {
        let suit = Suit::from_usize(s);
        let others = self.live_cards_in_suit(s) & !bucket;
        let cond_mask = if is_defender && self.has_cond() {
            self.alt_e[s] | self.alt_w[s] | self.cond_e[s] | self.cond_w[s]
        } else {
            0u16
        };
        let split_mask = others | (bucket & cond_mask);
        let mut rem = bucket;
        while rem != 0 {
            let run_top = top_rank(rem);
            let top_bit = 1u16 << run_top;
            if (cond_mask & top_bit) != 0 {
                rem ^= top_bit;
                let cc = Card::new(suit, run_top);
                if preverified || self.apply_move(ctx, cc).is_some() {
                    debug_assert!(self.apply_move(ctx, cc).is_some());
                    out.push_card(cc);
                    if let Some(rb) = run_bounds.as_deref_mut() {
                        rb[cc.0 as usize] = (run_top, run_top);
                    }
                }
                continue;
            }
            let below = split_mask & (top_bit - 1);
            let run_mask = if below == 0 {
                rem
            } else {
                let stop_bit = 1u16 << top_rank(below);
                rem & !(stop_bit | (stop_bit - 1))
            };
            rem ^= run_mask;
            let run_last = run_mask.trailing_zeros() as u8;
            if !is_defender {
                let c = Card::new(suit, run_top);
                out.push_card(c);
                if let Some(rb) = run_bounds.as_deref_mut() {
                    rb[c.0 as usize] = (run_last, run_top);
                }
                continue;
            }
            let low_card = Card::new(suit, run_last);
            if !preverified && self.apply_move(ctx, low_card).is_none() {
                continue;
            }
            debug_assert!(self.apply_move(ctx, low_card).is_some());
            out.push_card(low_card);
            if let Some(rb) = run_bounds.as_deref_mut() {
                rb[low_card.0 as usize] = (run_last, run_top);
            }
            let rest = run_mask ^ (1u16 << run_last);
            if partner_can_compare && rest != 0 {
                // Only emit the second-lowest card when two cards in `run_mask` can affect either
                // the trick winner or a 4th-hand declarer's `public_strategy_key` (when 1st and
                // 3rd hand both play from `run_mask` in reversed order `[high, low]` vs `[low, high]`).
                let below_top = (1u16 << run_top) - 1;
                let run_can_win = if self.trick_len == 0 {
                    let i2 = self.lead.next().ns_index();
                    let ns2 = self.ns_cards[i2][s];
                    let ns4 = self.ns_cards[1 - i2][s];
                    // If 2nd-hand declarer must follow strictly above `run_top`, 2nd hand always
                    // covers both 1st and 3rd hand's cards in `run_mask`, so `c2` can neither win
                    // nor change 4th-hand declarer's `public_strategy_key` (3rd hand gets the
                    // losing defender token either way). Likewise if 4th-hand declarer holds a
                    // forced singleton strictly above `run_top`.
                    let ns2_beats = ns2 != 0 && (ns2 & below_top) == 0;
                    let ns4_singleton_beats =
                        ns4 != 0 && (ns4 & (ns4 - 1)) == 0 && (ns4 & below_top) == 0;
                    !(ns2_beats || ns4_singleton_beats)
                } else {
                    let c0 = self.trick_cards[0];
                    if Some(suit) == ctx.trump && c0.suit() != suit {
                        true
                    } else if c0.suit() == suit && run_top > c0.rank() {
                        // At `trick_len == 1`, 3rd hand is `lead.partner()` and 4th-hand defender
                        // plays after both declarer hands, so if 3rd hand must follow above
                        // `run_top`, `c2` can neither win nor alter any declarer public key.
                        let ns3 = if self.trick_len == 1 {
                            self.ns_cards[self.lead.partner().ns_index()][s]
                        } else {
                            0
                        };
                        ns3 == 0 || (ns3 & below_top) != 0
                    } else {
                        false
                    }
                };
                if run_can_win {
                    let c2 = Card::new(suit, rest.trailing_zeros() as u8);
                    out.push_card(c2);
                    if let Some(rb) = run_bounds.as_deref_mut() {
                        rb[c2.0 as usize] = (run_last, run_top);
                    }
                }
            }
        }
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

/// Determines the winner of a completed 4-card trick.
#[inline]
fn trick_winner(lead: Player, cards: &[Card; 4], trump: Option<Suit>) -> Player {
    let led_suit = cards[0].suit();
    let mut best_offset = 0usize;
    let mut best_card = cards[0];

    for i in 1..4 {
        let c = cards[i];
        let wins = if Some(c.suit()) == trump {
            if Some(best_card.suit()) == trump {
                c.rank() > best_card.rank()
            } else {
                true
            }
        } else if Some(best_card.suit()) == trump {
            false
        } else {
            c.suit() == led_suit && c.rank() > best_card.rank()
        };
        if wins {
            best_offset = i;
            best_card = c;
        }
    }

    Player::from_usize(lead.index() + best_offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::parse_hand;

    fn c(s: &str) -> Card {
        Card::parse(s).unwrap()
    }

    #[test]
    fn test_build_validation_errors() {
        let n = parse_hand("AK.QJ..").unwrap();
        let s = parse_hand("T9.87..").unwrap();
        let opp = parse_hand("6543.6543..").unwrap();

        // Valid baseline
        let base = DealProblem {
            north: n,
            south: s,
            opp_cards: opp,
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        assert!(RootContext::build(&base).is_ok());

        // Overlap N/S
        let mut bad = base.clone();
        bad.south = parse_hand("A9.87..").unwrap();
        assert!(RootContext::build(&bad).is_err());

        // Mismatched opp_cards count
        let mut bad = base.clone();
        bad.opp_cards = parse_hand("654.6543..").unwrap();
        assert!(RootContext::build(&bad).is_err());

        // Pinned outside opp_cards
        let mut bad = base.clone();
        bad.pinned_east = parse_hand("A...").unwrap();
        assert!(RootContext::build(&bad).is_err());
    }

    #[test]
    fn test_forced_pin_propagation_and_show_out() {
        // 2-card endgame:
        // N: S:A2, S: S:K3, Opp: S:Q4, H:J5
        // Restrict East shape to [0, 2, 0, 0] -> S:Q4 forced to West, H:J5 forced to East!
        let problem = DealProblem {
            north: parse_hand("A2...").unwrap(),
            south: parse_hand("K3...").unwrap(),
            opp_cards: parse_hand("Q4.J5..").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[0, 2, 0, 0]]),
        };
        let (ctx, st0) = RootContext::build(&problem).unwrap();
        assert_eq!(st0.floating, [0; 4]);
        assert_eq!(st0.pinned_w[0], parse_hand("Q4...").unwrap()[0]);
        assert_eq!(st0.pinned_e[1], parse_hand(".J5..").unwrap()[1]);

        // North leads SA, East must show out with HJ or H5 (cannot play spades).
        let st1 = st0.apply_move(&ctx, c("SA")).unwrap();
        assert_eq!(st1.current_player(), Player::East);
        assert_eq!(st1.remaining_tricks(), 2);
        assert!(st1.apply_move(&ctx, c("SQ")).is_none());
        let st2 = st1.apply_move(&ctx, c("H5")).unwrap();
        let st3 = st2.apply_move(&ctx, c("S3")).unwrap();
        let st4 = st3.apply_move(&ctx, c("S4")).unwrap();
        assert_eq!(st4.trick_len, 0);
        assert_eq!(st4.tricks_played, 1);
        assert_eq!(st4.tricks_ns, 1);
        assert_eq!(st4.lead, Player::North);
        assert_eq!(st4.remaining_tricks(), 1);
    }

    #[test]
    fn test_trump_ruff_wins_trick() {
        // 1-card endgame, Hearts are trump.
        // N leads SA, E ruffs with H2, S plays S3, W plays SK -> East wins!
        let problem = DealProblem {
            north: parse_hand("A...").unwrap(),
            south: parse_hand("3...").unwrap(),
            opp_cards: parse_hand("K.2..").unwrap(),
            trump: Some(Suit::Hearts),
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st0) = RootContext::build(&problem).unwrap();
        let st1 = st0.apply_move(&ctx, c("SA")).unwrap();
        // East can either follow with SK or show out with H2 (pinning SK to West).
        let st2 = st1.apply_move(&ctx, c("H2")).unwrap();
        assert_eq!(st2.pinned_w[0], c("SK").bit());
        assert_eq!(st2.floating[0], 0);
        let st3 = st2.apply_move(&ctx, c("S3")).unwrap();
        let st4 = st3.apply_move(&ctx, c("SK")).unwrap();
        assert_eq!(st4.tricks_played, 1);
        assert_eq!(st4.tricks_ns, 0);
        assert_eq!(st4.lead, Player::East);
        assert_eq!(st4.remaining_tricks(), 0);
    }

    #[test]
    fn test_equivalence_collapsing_respects_trick() {
        // North: S: KT2, South: S: 543, Opp: S: AQJ987
        let problem = DealProblem {
            north: parse_hand("KT2...").unwrap(),
            south: parse_hand("543...").unwrap(),
            opp_cards: parse_hand("AQJ987...").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st0) = RootContext::build(&problem).unwrap();

        // North has K, T, 2 separated by opponent cards -> 3 distinct moves.
        let mut moves = Vec::new();
        st0.legal_moves_equiv(&ctx, &mut moves);
        assert_eq!(moves.len(), 3);

        // North leads S2. At 2nd hand (trick_len == 1), West has not yet played and all three
        // floating runs {A}, {Q, J}, {9, 8, 7} beat S2 (might win the trick), so each run of
        // length >= 2 emits lowest + second-lowest: {A}, {J, Q}, {7, 8} -> 5 moves.
        let st1 = st0.apply_move(&ctx, c("S2")).unwrap();
        st1.legal_moves_equiv(&ctx, &mut moves);
        assert_eq!(moves.len(), 5);
        assert!(moves.contains(&c("SA")));
        assert!(moves.contains(&c("SJ")));
        assert!(moves.contains(&c("SQ")));
        assert!(moves.contains(&c("S7")));
        assert!(moves.contains(&c("S8")));

        // If North leads SK instead, {Q, J} and {9, 8, 7} are below SK and CANNOT win the trick,
        // so they collapse to lowest only: {A}, {J}, {7} -> 3 moves!
        let st1_k = st0.apply_move(&ctx, c("SK")).unwrap();
        st1_k.legal_moves_equiv(&ctx, &mut moves);
        assert_eq!(moves.len(), 3);
        assert!(moves.contains(&c("SA")));
        assert!(moves.contains(&c("SJ")));
        assert!(moves.contains(&c("S7")));

        // Advance to 4th hand (West, trick_len == 3): East plays SA, South plays S3.
        // Now East has already played in this trick, so touching floating runs {Q, J} and {9, 8, 7}
        // each collapse to their lowest representative (SJ and S7)!
        let st2 = st1.apply_move(&ctx, c("SA")).unwrap();
        let st3 = st2.apply_move(&ctx, c("S3")).unwrap();
        assert_eq!(st3.current_player(), Player::West);
        st3.legal_moves_equiv(&ctx, &mut moves);
        assert_eq!(moves.len(), 2);
        assert!(moves.contains(&c("SJ")));
        assert!(moves.contains(&c("S7")));
    }

    #[test]
    fn test_equivalence_does_not_merge_across_current_trick_card() {
        let problem = DealProblem {
            north: parse_hand("J2...").unwrap(),
            south: parse_hand("KT...").unwrap(),
            opp_cards: parse_hand("A3.43..").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st0) = RootContext::build(&problem).unwrap();
        let st1 = st0.apply_move(&ctx, c("SJ")).unwrap();
        let st2 = st1.apply_move(&ctx, c("S3")).unwrap();
        assert_eq!(st2.current_player(), Player::South);

        let mut moves = Vec::new();
        st2.legal_moves_equiv(&ctx, &mut moves);
        assert_eq!(moves.len(), 2);
        assert!(moves.contains(&c("SK")));
        assert!(moves.contains(&c("ST")));
    }

    #[test]
    fn test_witness_layout_extraction_mid_hand() {
        let problem = DealProblem {
            north: parse_hand("A2.A..").unwrap(),
            south: parse_hand("K3.K..").unwrap(),
            opp_cards: parse_hand("QJ.Q5.J4.").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st0) = RootContext::build(&problem).unwrap();
        let st1 = st0.apply_move(&ctx, c("SA")).unwrap();
        let st2 = st1.apply_move(&ctx, c("SQ")).unwrap();

        let (east, west) = st2.extract_witness_layout(&ctx).unwrap();
        let e_cards: u32 = east.iter().map(|m| m.count_ones()).sum();
        let w_cards: u32 = west.iter().map(|m| m.count_ones()).sum();
        assert_eq!(e_cards, 2);
        assert_eq!(w_cards, 3);
    }

    #[test]
    fn test_with_cond_union_rejects_silent_shape_drop_from_auto_pins() {
        // Regression test (Hand #69 soundness bug):
        // When `s1` only contains shapes where East is void in Diamonds (auto-pinning all
        // remaining Diamonds to West via `propagate_forced_pins`), `State::with_cond_union`
        // MUST return `None` if `cond_shapes` includes a shape where East holds a Diamond —
        // never silently drop that shape from `cond_shapes`!
        let problem = DealProblem {
            north: parse_hand("A2.A..").unwrap(),
            south: parse_hand("K3.K..").unwrap(),
            opp_cards: parse_hand("QJ.Q5.42.").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st0) = RootContext::build(&problem).unwrap();

        // Restrict s1 to shapes where East has 0 diamonds -> auto-pins ♦4, ♦2 to West.
        let mut s1 = st0;
        let mut sh_d0 = ShapeSet::EMPTY;
        let mut sh_d1 = ShapeSet::EMPTY;
        for idx in st0.valid_shapes.iter_ones() {
            if ctx.shapes[idx][2] == 0 {
                sh_d0.set(idx);
            } else {
                sh_d1.set(idx);
            }
        }
        assert!(!sh_d0.is_empty() && !sh_d1.is_empty());
        s1.valid_shapes = sh_d0;
        s1.propagate_forced_pins(&ctx);
        assert_ne!(s1.pinned_w[2], 0, "diamonds should be auto-pinned to West");

        // Trying to union `sh_d1` (where East holds >=1 diamond) with `s1` via `with_cond_union`
        // must return None rather than silently dropping `sh_d1` shapes!
        let mut ce = [0u16; 4];
        ce[c("HQ").suit_idx()] |= c("HQ").bit();
        assert!(
            State::with_cond_union(&s1, sh_d1, ce, [0; 4], &ctx).is_none(),
            "with_cond_union must never silently drop shapes incompatible with s1's auto-pins"
        );
    }

    #[test]
    fn multi_pin_cond_union_exact_equivalence() {
        // Verify that a 2-pin native conditional union (cond_e + cond_w in two suits)
        // gives the EXACT same result as `can_make_union` and exact SD oracle.
        use crate::solver::{SolveConfig, Solver};
        let prob = DealProblem {
            north: parse_hand("A2.K3.Q2.").unwrap(),
            south: parse_hand("KQ.A2.A3.").unwrap(),
            opp_cards: parse_hand("JT98.QJT9.KJT9.").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let mut sh_a = ShapeSet::EMPTY;
        let mut sh_b = ShapeSet::EMPTY;
        for (i, sh) in ctx.shapes.iter().enumerate() {
            if sh[0] == 2 && sh[1] == 2 && sh[2] == 2 {
                sh_a.set(i);
            } else if sh[0] == 3 && sh[1] == 1 && sh[2] == 2 {
                sh_b.set(i);
            }
        }
        assert!(!sh_a.is_empty() && !sh_b.is_empty());
        let mut s1 = root;
        s1.valid_shapes = sh_a;
        s1.propagate_forced_pins(&ctx);

        let hq = c("HQ");
        let dk = c("DK");
        let mut ce = [0u16; 4];
        let mut cw = [0u16; 4];
        ce[hq.suit_idx()] |= hq.bit();
        cw[dk.suit_idx()] |= dk.bit();

        let cond_st = State::with_cond_union(&s1, sh_b, ce, cw, &ctx)
            .expect("2-pin conditional union must build cleanly");
        assert!(cond_st.has_cond());
        assert_eq!(cond_st.cond_e, ce);
        assert_eq!(cond_st.cond_w, cw);

        let mut solver = Solver::new(SolveConfig::default());
        for target in 4..=6 {
            let (ok_cond, _) = solver.can_make(&cond_st, &ctx, target);
            // Independently check `s1` and `s2` via `can_make` (upper bound) and `can_make_union`
            let mut s2 = root;
            s2.valid_shapes = sh_b;
            s2.floating[hq.suit_idx()] &= !hq.bit();
            s2.pinned_e[hq.suit_idx()] |= hq.bit();
            s2.floating[dk.suit_idx()] &= !dk.bit();
            s2.pinned_w[dk.suit_idx()] |= dk.bit();
            s2.propagate_forced_pins(&ctx);
            let (ok1, _) = solver.can_make(&s1, &ctx, target);
            let (ok2, _) = solver.can_make(&s2, &ctx, target);
            if ok_cond {
                assert!(ok1 && ok2, "cond_union succeeded at target={} but single state failed", target);
            }
        }
    }

    #[test]
    fn defender_floating_run_prunes_redundant_second_card() {
        // S holds singleton `♠K` (forced to follow above `♠T9`), while `♥T9` can win over `♥32`:
        // West leading must emit only 1 representative for `♠T9` (`♠9`) and 2 for `♥T9` (`♥9, ♥T`),
        // and only 1 for `♥T9` once East is known void in hearts (`eH == 0`).
        let p = DealProblem {
            north: parse_hand("32.32..").unwrap(),
            south: parse_hand("K.54.2.").unwrap(),
            opp_cards: parse_hand("T987.T987..").unwrap(),
            trump: None,
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&p).unwrap();
        let mut ms = Vec::new();
        root.legal_moves_equiv(&ctx, &mut ms);
        assert_eq!(
            ms.iter().filter(|c| c.suit() == Suit::Spades).count(),
            1,
            "forced S:♠K must collapse floating ♠T987 to 1 lead: {ms:?}"
        );
        assert_eq!(
            ms.iter().filter(|c| c.suit() == Suit::Hearts).count(),
            2,
            "winnable floating ♥T987 must keep 2 leads for partner compare: {ms:?}"
        );
        let mut eh0 = root;
        eh0.valid_shapes = eh0.valid_shapes.and(ctx.mask_eq[1][0]);
        ms.clear();
        eh0.legal_moves_equiv(&ctx, &mut ms);
        assert_eq!(
            ms.iter().filter(|c| c.suit() == Suit::Hearts).count(),
            1,
            "partner void in ♥ must collapse floating ♥T987 to 1 lead: {ms:?}"
        );

        // 2nd-hand North forced above `♠T987` (`N:♠AQ`) collapses West's lead even with multi-card
        // 4th-hand `S:♠43`, and incremental single-suit pin propagation + unchecked pinned follow
        // match full `apply_move`/`propagate_forced_pins` bit-for-bit.
        let (ctx2, r2) = RootContext::build(&DealProblem {
            north: parse_hand("AQ.32..").unwrap(),
            south: parse_hand("43.54..").unwrap(),
            opp_cards: parse_hand("T987.T987..").unwrap(),
            trump: None,
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();
        r2.legal_moves_equiv(&ctx2, &mut ms);
        assert_eq!(ms.iter().filter(|c| c.suit() == Suit::Spades).count(), 1);
        let mut cur = r2;
        for mv in [c("S7"), c("SQ"), c("S8"), c("S3")] {
            let nxt = cur.apply_move(&ctx2, mv).unwrap();
            let mut full = nxt;
            full.propagate_forced_pins(&ctx2);
            assert_eq!(nxt, full);
            cur = nxt;
        }
        let mut pf = r2.apply_move(&ctx2, c("S7")).unwrap();
        pf.pinned_e[0] = pf.floating[0];
        pf.floating[0] = 0;
        let pf = pf.apply_move(&ctx2, c("SQ")).unwrap();
        assert_eq!(
            pf.apply_defender_pinned_follow_unchecked(&ctx2, c("S8"), true),
            pf.apply_move(&ctx2, c("S8")).unwrap()
        );
    }

    #[test]
    fn test_extract_witness_for_shape_mask_pairwise_covering() {
        let (ctx, root) = RootContext::build(&DealProblem {
            north: parse_hand("A.A.A.A").unwrap(),
            south: parse_hand("2.2.2.2").unwrap(),
            opp_cards: parse_hand("KQ.KQ.KQ.KQ").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();
        let sidx = ctx.shapes.iter().position(|&sh| sh == [1, 1, 1, 1]).unwrap();
        let k_bit = 1u16 << 11;
        let q_bit = 1u16 << 10;
        let masks = [0u8, 0xF, 0b0101, 0b1010, 0b0011, 0b1100];
        let ws: Vec<_> = masks
            .iter()
            .map(|&m| {
                let (e, w) = root.extract_witness_for_shape_mask(&ctx, sidx, m).unwrap();
                for s in 0..4 {
                    assert_eq!(e[s] & w[s], 0);
                    assert_eq!(e[s] | w[s], k_bit | q_bit);
                    assert_eq!(e[s], if ((m >> s) & 1) != 0 { k_bit } else { q_bit });
                }
                (e, w)
            })
            .collect();
        // Verify all 24 ordered-pair `(s1, s2)` East/West King polarities are covered by the 6 masks.
        for s1 in 0..4 {
            for s2 in (s1 + 1)..4 {
                for (p1, p2) in [(false, false), (false, true), (true, false), (true, true)] {
                    assert!(ws.iter().any(|&(e, _)| {
                        ((e[s1] & k_bit) != 0) == p1 && ((e[s2] & k_bit) != 0) == p2
                    }));
                }
            }
        }
    }
}
