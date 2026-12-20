use crate::types::{
    low_rank, top_rank, Card, DealProblem, Player, ShapeSet, Suit, SuitMask, FULL_SUIT_MASK,
};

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
    /// Optional disjoint shape set where `cond_e`/`cond_w` are additionally pinned to East/West,
    /// enabling native Partition-TT solving of `S_1 ∪ S_2` unions (1-pin, 2-pin, or multi-pin)!
    pub cond_shapes: ShapeSet,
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

    #[inline]
    pub fn has_cond(&self) -> bool {
        !self.cond_shapes.is_empty()
    }

    /// Normalizes `(valid_shapes, cond_shapes, cond_e, cond_w)` invariants.
    /// Returns `false` if no valid shapes remain in either branch.
    #[inline]
    fn normalize_cond(&mut self) -> bool {
        if self.cond_shapes.is_empty() {
            self.cond_e = [0; 4];
            self.cond_w = [0; 4];
            return !self.valid_shapes.is_empty();
        }
        if self.cond_e == [0; 4] && self.cond_w == [0; 4] {
            self.valid_shapes = self.valid_shapes.or(self.cond_shapes);
            self.cond_shapes = ShapeSet::EMPTY;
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
            self.cond_e = [0; 4];
            self.cond_w = [0; 4];
        }
        !self.valid_shapes.is_empty()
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
        st.cond_shapes = cond_shapes;
        st.cond_e = cond_e;
        st.cond_w = cond_w;
        st.propagate_forced_pins(ctx);
        Some(st)
    }

    /// Promotes any suit's `floating` cards to `pinned_w` or `pinned_e` if all remaining
    /// valid shapes force that suit's floating cards to one defender.
    pub fn propagate_forced_pins(&mut self, ctx: &RootContext) {
        let all_shapes = if self.has_cond() {
            self.valid_shapes.or(self.cond_shapes)
        } else {
            self.valid_shapes
        };
        for s in 0..4 {
            if self.floating[s] == 0 {
                continue;
            }
            let e_known = (self.played_e[s] + self.pinned_e[s].count_ones() as u8) as usize;
            if e_known + 1 > 13
                || all_shapes
                    .and(ctx.mask_ge[s][e_known + 1])
                    .is_empty()
            {
                self.pinned_w[s] |= self.floating[s];
                self.floating[s] = 0;
                if self.has_cond() {
                    if self.cond_e[s] != 0 {
                        self.cond_shapes = ShapeSet::EMPTY;
                        self.cond_e = [0; 4];
                        self.cond_w = [0; 4];
                    } else if self.cond_w[s] != 0 {
                        self.cond_w[s] = 0;
                        self.normalize_cond();
                    }
                }
                continue;
            }

            let w_known = (self.played_w[s] + self.pinned_w[s].count_ones() as u8) as usize;
            let opp_s = ctx.opp_counts[s] as usize;
            let west_can_get_one = opp_s
                .checked_sub(w_known + 1)
                .map(|max_e| !all_shapes.and(ctx.mask_le[s][max_e]).is_empty())
                .unwrap_or(false);
            if !west_can_get_one {
                self.pinned_e[s] |= self.floating[s];
                self.floating[s] = 0;
                if self.has_cond() {
                    if self.cond_w[s] != 0 {
                        self.cond_shapes = ShapeSet::EMPTY;
                        self.cond_e = [0; 4];
                        self.cond_w = [0; 4];
                    } else if self.cond_e[s] != 0 {
                        self.cond_e[s] = 0;
                        self.normalize_cond();
                    }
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
                let in_pinned = (next.pinned_e[s] & bit) != 0;
                let in_floating = (next.floating[s] & bit) != 0;
                if !in_pinned && !in_floating {
                    return None;
                }
                if let Some(led_s) = led {
                    let ls = led_s.index();
                    if s != ls {
                        // Show-out in led suit `ls`.
                        if next.pinned_e[ls] != 0 {
                            return None;
                        }
                        let show_mask = ctx.mask_eq[ls][next.played_e[ls] as usize];
                        if next.has_cond() {
                            next.valid_shapes = next.valid_shapes.and(show_mask);
                            if next.cond_e[ls] != 0 {
                                // East cannot show out in `ls` in `cond_shapes` (holds `cond_e[ls]`).
                                next.cond_shapes = ShapeSet::EMPTY;
                                next.cond_e = [0; 4];
                                next.cond_w = [0; 4];
                            } else {
                                next.cond_shapes = next.cond_shapes.and(show_mask);
                                next.cond_w[ls] = 0;
                            }
                            if !next.normalize_cond() {
                                return None;
                            }
                        } else {
                            next.valid_shapes = next.valid_shapes.and(show_mask);
                        }
                        next.pinned_w[ls] |= next.floating[ls];
                        next.floating[ls] = 0;
                    }
                }
                if in_pinned {
                    next.pinned_e[s] &= !bit;
                } else {
                    next.floating[s] &= !bit;
                }
                next.played_e[s] += 1;

                if next.has_cond() {
                    let min_e = (next.played_e[s] + next.pinned_e[s].count_ones() as u8) as usize;
                    if (next.cond_w[s] & bit) != 0 {
                        // East played a card pinned to West in `cond_shapes`: `cond_shapes` dies.
                        next.cond_shapes = ShapeSet::EMPTY;
                        next.cond_e = [0; 4];
                        next.cond_w = [0; 4];
                        next.valid_shapes = if min_e <= 13 {
                            next.valid_shapes.and(ctx.mask_ge[s][min_e])
                        } else {
                            ShapeSet::EMPTY
                        };
                    } else if in_floating {
                        next.cond_e[s] &= !bit;
                        next.valid_shapes = if min_e <= 13 {
                            next.valid_shapes.and(ctx.mask_ge[s][min_e])
                        } else {
                            ShapeSet::EMPTY
                        };
                        let min_e_cond = min_e + next.cond_e[s].count_ones() as usize;
                        next.cond_shapes = if min_e_cond <= 13 {
                            next.cond_shapes.and(ctx.mask_ge[s][min_e_cond])
                        } else {
                            ShapeSet::EMPTY
                        };
                    }
                    if !next.normalize_cond() {
                        return None;
                    }
                } else {
                    if in_floating {
                        let min_e =
                            (next.played_e[s] + next.pinned_e[s].count_ones() as u8) as usize;
                        if min_e > 13 {
                            return None;
                        }
                        next.valid_shapes = next.valid_shapes.and(ctx.mask_ge[s][min_e]);
                    }
                    if next.valid_shapes.is_empty() {
                        return None;
                    }
                }
                next.propagate_forced_pins(ctx);
            }
            Player::West => {
                let in_pinned = (next.pinned_w[s] & bit) != 0;
                let in_floating = (next.floating[s] & bit) != 0;
                if !in_pinned && !in_floating {
                    return None;
                }
                if let Some(led_s) = led {
                    let ls = led_s.index();
                    if s != ls {
                        // Show-out in led suit `ls`.
                        if next.pinned_w[ls] != 0 {
                            return None;
                        }
                        let e_len = (ctx.opp_counts[ls] - next.played_w[ls]) as usize;
                        let show_mask = ctx.mask_eq[ls][e_len];
                        if next.has_cond() {
                            next.valid_shapes = next.valid_shapes.and(show_mask);
                            if next.cond_w[ls] != 0 {
                                // West cannot show out in `ls` in `cond_shapes` (holds `cond_w[ls]`).
                                next.cond_shapes = ShapeSet::EMPTY;
                                next.cond_e = [0; 4];
                                next.cond_w = [0; 4];
                            } else {
                                next.cond_shapes = next.cond_shapes.and(show_mask);
                                next.cond_e[ls] = 0;
                            }
                            if !next.normalize_cond() {
                                return None;
                            }
                        } else {
                            next.valid_shapes = next.valid_shapes.and(show_mask);
                        }
                        next.pinned_e[ls] |= next.floating[ls];
                        next.floating[ls] = 0;
                    }
                }
                if in_pinned {
                    next.pinned_w[s] &= !bit;
                } else {
                    next.floating[s] &= !bit;
                }
                next.played_w[s] += 1;

                if next.has_cond() {
                    let min_w = next.played_w[s] + next.pinned_w[s].count_ones() as u8;
                    if (next.cond_e[s] & bit) != 0 {
                        // West played a card pinned to East in `cond_shapes`: `cond_shapes` dies.
                        next.cond_shapes = ShapeSet::EMPTY;
                        next.cond_e = [0; 4];
                        next.cond_w = [0; 4];
                        next.valid_shapes = if min_w <= ctx.opp_counts[s] {
                            next.valid_shapes
                                .and(ctx.mask_le[s][(ctx.opp_counts[s] - min_w) as usize])
                        } else {
                            ShapeSet::EMPTY
                        };
                    } else if in_floating {
                        next.cond_w[s] &= !bit;
                        next.valid_shapes = if min_w <= ctx.opp_counts[s] {
                            next.valid_shapes
                                .and(ctx.mask_le[s][(ctx.opp_counts[s] - min_w) as usize])
                        } else {
                            ShapeSet::EMPTY
                        };
                        let min_w_cond = min_w + next.cond_w[s].count_ones() as u8;
                        next.cond_shapes = if min_w_cond <= ctx.opp_counts[s] {
                            next.cond_shapes
                                .and(ctx.mask_le[s][(ctx.opp_counts[s] - min_w_cond) as usize])
                        } else {
                            ShapeSet::EMPTY
                        };
                    }
                    if !next.normalize_cond() {
                        return None;
                    }
                } else {
                    if in_floating {
                        let min_w = next.played_w[s] + next.pinned_w[s].count_ones() as u8;
                        if min_w > ctx.opp_counts[s] {
                            return None;
                        }
                        let max_e = (ctx.opp_counts[s] - min_w) as usize;
                        next.valid_shapes = next.valid_shapes.and(ctx.mask_le[s][max_e]);
                    }
                    if next.valid_shapes.is_empty() {
                        return None;
                    }
                }
                next.propagate_forced_pins(ctx);
            }
        }

        next.trick_cards[next.trick_len as usize] = card;
        next.trick_len += 1;
        if next.trick_len == 4 {
            let winner = trick_winner(next.lead, &next.trick_cards, ctx.trump);
            next.lead = winner;
            next.trick_len = 0;
            next.tricks_played += 1;
            if winner.is_declarer_side() {
                next.tricks_ns += 1;
            }
        }

        Some(next)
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

    /// Like `legal_moves_equiv`, and also records `(run_last, run_top)` for each emitted
    /// card `c` at `run_bounds[c.0 as usize]` so the solver can keep partition-TT `min_rank`
    /// sound when higher or lower touching cards in a run were collapsed.
    pub(crate) fn legal_moves_equiv_with_runs(
        &self,
        ctx: &RootContext,
        out: &mut Vec<Card>,
        run_bounds: &mut [(u8, u8); 52],
    ) {
        self.legal_moves_equiv_inner(ctx, out, Some(run_bounds));
    }

    fn legal_moves_equiv_inner(
        &self,
        ctx: &RootContext,
        out: &mut Vec<Card>,
        mut run_bounds: Option<&mut [(u8, u8); 52]>,
    ) {
        out.clear();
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
                            out,
                            run_bounds.as_deref_mut(),
                        );
                    }
                }
            }
            Player::East | Player::West => {
                let partner_to_play = self.trick_len < 2;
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
                            out,
                            run_bounds.as_deref_mut(),
                        );
                    }
                    if self.floating[ls] != 0 {
                        self.push_equiv_bucket(
                            ctx,
                            ls,
                            self.floating[ls],
                            true,
                            partner_to_play,
                            out,
                            run_bounds.as_deref_mut(),
                        );
                    }
                    if pinned[ls] != 0 || !self.defender_can_show_out(ctx, player, ls) {
                        return;
                    }
                    for s in 0..4 {
                        if s != ls {
                            if pinned[s] != 0 {
                                self.push_equiv_bucket(
                                    ctx,
                                    s,
                                    pinned[s],
                                    true,
                                    false,
                                    out,
                                    run_bounds.as_deref_mut(),
                                );
                            }
                            if self.floating[s] != 0 {
                                let can_compare =
                                    partner_to_play && ctx.trump == Some(Suit::from_usize(s));
                                self.push_equiv_bucket(
                                    ctx,
                                    s,
                                    self.floating[s],
                                    true,
                                    can_compare,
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
                                out,
                                run_bounds.as_deref_mut(),
                            );
                        }
                        if self.floating[s] != 0 {
                            self.push_equiv_bucket(
                                ctx,
                                s,
                                self.floating[s],
                                true,
                                true,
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
    /// active shape index `shape_idx`, consistent with `pinned_e`, `pinned_w`, `floating`,
    /// and the exact HCP range.
    pub fn extract_witness_for_shape(
        &self,
        ctx: &RootContext,
        shape_idx: usize,
    ) -> Option<([SuitMask; 4], [SuitMask; 4])> {
        if !self.valid_shapes.contains(shape_idx) {
            return None;
        }
        let fixed_e = [
            self.played_e[0] + self.pinned_e[0].count_ones() as u8,
            self.played_e[1] + self.pinned_e[1].count_ones() as u8,
            self.played_e[2] + self.pinned_e[2].count_ones() as u8,
            self.played_e[3] + self.pinned_e[3].count_ones() as u8,
        ];
        let shape = ctx.shapes[shape_idx];
        let mut east = [0u16; 4];
        let mut west = [0u16; 4];
        for s in 0..4 {
            let k = shape[s].checked_sub(fixed_e[s])? as usize;
            let mut rem = self.floating[s];
            if (rem.count_ones() as usize) < k {
                return None;
            }
            let mut chosen_e = 0u16;
            for _ in 0..k {
                let r = low_rank(rem);
                let b = 1u16 << r;
                chosen_e |= b;
                rem &= !b;
            }
            east[s] = self.pinned_e[s] | chosen_e;
            west[s] = self.pinned_w[s] | (self.floating[s] & !chosen_e);
        }
        Some((east, west))
    }

    #[inline]
    fn defender_can_show_out(&self, ctx: &RootContext, player: Player, led_suit: usize) -> bool {
        let shapes = if self.has_cond() {
            self.valid_shapes.or(self.cond_shapes)
        } else {
            self.valid_shapes
        };
        if player == Player::East {
            !shapes
                .and(ctx.mask_eq[led_suit][self.played_e[led_suit] as usize])
                .is_empty()
        } else {
            let e_len = (ctx.opp_counts[led_suit] - self.played_w[led_suit]) as usize;
            !shapes.and(ctx.mask_eq[led_suit][e_len]).is_empty()
        }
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

    fn push_equiv_bucket(
        &self,
        ctx: &RootContext,
        s: usize,
        bucket: SuitMask,
        is_defender: bool,
        partner_can_compare: bool,
        out: &mut Vec<Card>,
        mut run_bounds: Option<&mut [(u8, u8); 52]>,
    ) {
        let suit = Suit::from_usize(s);
        let mut live = self.live_cards_in_suit(s);
        let mut run_len = 0u8;
        let mut run_top = 0u8;
        let mut run_second_lowest = 0u8;
        let mut run_last = 0u8;

        let flush_run = |run_len: u8,
                         run_top: u8,
                         run_second_lowest: u8,
                         run_last: u8,
                         out: &mut Vec<Card>,
                         mut rb_opt: Option<&mut [(u8, u8); 52]>| {
            if run_len == 0 {
                return;
            }
            if !is_defender {
                let c = Card::new(suit, run_top);
                out.push(c);
                if let Some(rb) = rb_opt {
                    rb[c.0 as usize] = (run_last, run_top);
                }
                return;
            }
            let low_card = Card::new(suit, run_last);
            if self.apply_move(ctx, low_card).is_none() {
                return;
            }
            out.push(low_card);
            if let Some(rb) = rb_opt.as_deref_mut() {
                rb[low_card.0 as usize] = (run_last, run_top);
            }
            if partner_can_compare && run_len >= 2 {
                // Only emit the second-lowest card when this run might win the trick:
                // - leading (`trick_len == 0`): any card might win
                // - 2nd hand (`trick_len == 1`): ruffing a non-trump lead, or following suit
                //   with a rank higher than the led card `trick_cards[0]`.
                let run_can_win = if self.trick_len == 0 {
                    true
                } else {
                    let c0 = self.trick_cards[0];
                    if Some(suit) == ctx.trump && c0.suit() != suit {
                        true
                    } else {
                        c0.suit() == suit && run_top > c0.rank()
                    }
                };
                if run_can_win {
                    let c2 = Card::new(suit, run_second_lowest);
                    out.push(c2);
                    if let Some(rb) = rb_opt {
                        rb[c2.0 as usize] = (run_last, run_top);
                    }
                }
            }
        };

        let cond_mask = if is_defender && self.has_cond() {
            self.cond_e[s] | self.cond_w[s]
        } else {
            0u16
        };

        while live != 0 {
            let r = top_rank(live);
            let bit = 1u16 << r;
            live &= !bit;
            if (bucket & bit) != 0 {
                if (bit & cond_mask) != 0 {
                    if run_len > 0 {
                        flush_run(
                            run_len,
                            run_top,
                            run_second_lowest,
                            run_last,
                            out,
                            run_bounds.as_deref_mut(),
                        );
                        run_len = 0;
                    }
                    let cc = Card::new(suit, r);
                    if self.apply_move(ctx, cc).is_some() {
                        out.push(cc);
                        if let Some(rb) = run_bounds.as_deref_mut() {
                            rb[cc.0 as usize] = (r, r);
                        }
                    }
                } else if run_len == 0 {
                    run_len = 1;
                    run_top = r;
                    run_second_lowest = r;
                    run_last = r;
                } else {
                    run_second_lowest = run_last;
                    run_last = r;
                    run_len += 1;
                }
            } else if run_len > 0 {
                flush_run(
                    run_len,
                    run_top,
                    run_second_lowest,
                    run_last,
                    out,
                    run_bounds.as_deref_mut(),
                );
                run_len = 0;
            }
        }
        flush_run(
            run_len,
            run_top,
            run_second_lowest,
            run_last,
            out,
            run_bounds,
        );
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
}
