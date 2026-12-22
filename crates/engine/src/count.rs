use crate::state::{RootContext, State};

/// Precomputed binomial coefficients `BINOM[n][k] = C(n, k)` for `0 <= n, k <= 13`.
const BINOM: [[u16; 14]; 14] = build_binom_table();

const fn build_binom_table() -> [[u16; 14]; 14] {
    let mut table = [[0u16; 14]; 14];
    let mut n = 0usize;
    while n <= 13 {
        table[n][0] = 1;
        let mut k = 1usize;
        while k <= n {
            table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    table
}

/// Computes the exact number of concrete `(east_remaining, west_remaining)` layouts
/// consistent with `state.pinned_e`, `state.pinned_w`, `state.floating`, and `state.valid_shapes`.
pub fn count_layouts(state: &State, ctx: &RootContext) -> u128 {
    if state.has_cond() {
        let (b0, b1) = state.split_cond_branches(ctx);
        let c0 = count_layouts(&b0, ctx);
        let c1 = count_layouts(&b1, ctx);
        let common = b0.valid_shapes.and(b1.valid_shapes);
        if common.is_empty() {
            return c0 + c1;
        }
        let mut inter = b0;
        inter.valid_shapes = common;
        for s in 0..4 {
            inter.pinned_e[s] |= b1.pinned_e[s];
            inter.pinned_w[s] |= b1.pinned_w[s];
            if (inter.pinned_e[s] & inter.pinned_w[s]) != 0 {
                return c0 + c1;
            }
            inter.floating[s] &= !(inter.pinned_e[s] | inter.pinned_w[s]);
        }
        return (c0 + c1).saturating_sub(count_layouts(&inter, ctx));
    }
    if state.valid_shapes.is_empty() {
        return 0;
    }

    let fixed_e = [
        state.played_e[0] + state.pinned_e[0].count_ones() as u8,
        state.played_e[1] + state.pinned_e[1].count_ones() as u8,
        state.played_e[2] + state.pinned_e[2].count_ones() as u8,
        state.played_e[3] + state.pinned_e[3].count_ones() as u8,
    ];
    let fl_cnt = [
        state.floating[0].count_ones() as usize,
        state.floating[1].count_ones() as usize,
        state.floating[2].count_ones() as usize,
        state.floating[3].count_ones() as usize,
    ];

    let mut total = 0u64;
    for idx in state.valid_shapes.iter_ones() {
        let shape = ctx.shapes[idx];
        if shape[0] < fixed_e[0]
            || shape[1] < fixed_e[1]
            || shape[2] < fixed_e[2]
            || shape[3] < fixed_e[3]
        {
            continue;
        }
        let k0 = (shape[0] - fixed_e[0]) as usize;
        let k1 = (shape[1] - fixed_e[1]) as usize;
        let k2 = (shape[2] - fixed_e[2]) as usize;
        let k3 = (shape[3] - fixed_e[3]) as usize;
        if k0 > fl_cnt[0] || k1 > fl_cnt[1] || k2 > fl_cnt[2] || k3 > fl_cnt[3] {
            continue;
        }
        let ways = (BINOM[fl_cnt[0]][k0] as u64)
            * (BINOM[fl_cnt[1]][k1] as u64)
            * (BINOM[fl_cnt[2]][k2] as u64)
            * (BINOM[fl_cnt[3]][k3] as u64);
        total += ways;
    }
    total as u128
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Card, DealProblem, Player, Suit, SuitMask};

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    fn brute_force_count(state: &State, ctx: &RootContext) -> u128 {
        let mut floating_cards = Vec::new();
        for s in 0..4 {
            for r in 0..13u8 {
                if (state.floating[s] & (1u16 << r)) != 0 {
                    floating_cards.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }
        let total_fl = floating_cards.len();
        let mut count = 0u128;
        for mask in 0usize..(1usize << total_fl) {
            let mut east = state.pinned_e;
            for (i, &c) in floating_cards.iter().enumerate() {
                if (mask & (1 << i)) != 0 {
                    east[c.suit_idx()] |= c.bit();
                }
            }
            let orig_shape = [
                state.played_e[0] + east[0].count_ones() as u8,
                state.played_e[1] + east[1].count_ones() as u8,
                state.played_e[2] + east[2].count_ones() as u8,
                state.played_e[3] + east[3].count_ones() as u8,
            ];
            let Some(sidx) = ctx.shapes.iter().position(|&s| s == orig_shape) else {
                continue;
            };
            if !state.valid_shapes.contains(sidx) {
                continue;
            }
            count += 1;
        }
        count
    }

    #[test]
    fn test_count_layouts_120_random_deals_with_pins_shapes_and_play() {
        let mut rng = Rng(0xC001_CAFE_DEAD_BEEF);
        for trial in 0..120 {
            let cards_per_hand = 3 + rng.gen_range(4);
            let mut deck: Vec<u8> = (0..52).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let mut pinned_east: [SuitMask; 4] = [0; 4];
            let mut pinned_west: [SuitMask; 4] = [0; 4];
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                let roll = rng.gen_range(10);
                if roll == 0 {
                    pinned_east[(id / 13) as usize] |= 1 << (id % 13);
                } else if roll == 1 {
                    pinned_west[(id / 13) as usize] |= 1 << (id % 13);
                }
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east,
                pinned_west,
                allowed_east_shapes: None,
            };
            let Ok((ctx, mut state)) = RootContext::build(&problem) else {
                continue;
            };
            assert_eq!(count_layouts(&state, &ctx), brute_force_count(&state, &ctx));
            let mut legal = Vec::new();
            for _ in 0..3 {
                state.legal_moves_all(&ctx, &mut legal);
                if legal.is_empty() {
                    break;
                }
                let mv = legal[rng.gen_range(legal.len())];
                if let Some(next) = state.apply_move(&ctx, mv) {
                    state = next;
                    assert_eq!(count_layouts(&state, &ctx), brute_force_count(&state, &ctx));
                } else {
                    break;
                }
            }
        }
    }

    #[test]
    fn test_full_13card_deal_unconstrained_count() {
        let north = crate::types::parse_hand("AKQ.AKQ.AKQ.AKQJ").unwrap();
        let south = crate::types::parse_hand("JT9.JT9.JT9.T987").unwrap();
        let prob = DealProblem::full_deal(north, south, None, Player::South);
        let (ctx, state) = RootContext::build(&prob).unwrap();
        // C(26, 13) = 10,400,600
        assert_eq!(count_layouts(&state, &ctx), 10_400_600);
    }

    #[test]
    fn test_two_branch_cond_inclusion_exclusion_count() {
        let north = crate::types::parse_hand("A5.A5.-.-").unwrap();
        let south = crate::types::parse_hand("32.32.-.-").unwrap();
        let prob = DealProblem {
            north,
            south,
            opp_cards: crate::types::parse_hand("KQ98.KQ98.-.-").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let (mut s1, mut s2) = (root, root);
        // Overlapping disjunctive pins: ♠K(W) ∪ ♥K(E) -> |A| + |B| - |A ∩ B| = 35 + 35 - C(6,3) = 50.
        let sk = 1u16 << 11;
        s1.pinned_w[0] |= sk;
        s1.floating[0] &= !sk;
        s1.valid_shapes = s1.valid_shapes.and(ctx.mask_le[0][3]);
        s2.pinned_e[1] |= sk;
        s2.floating[1] &= !sk;
        s2.valid_shapes = s2.valid_shapes.and(ctx.mask_ge[1][1]);
        let u = State::with_two_branch_union(&s1, &s2, &ctx).unwrap();
        assert_eq!(count_layouts(&s1, &ctx), 35);
        assert_eq!(count_layouts(&s2, &ctx), 35);
        assert_eq!(count_layouts(&u, &ctx), 50);
    }
}
