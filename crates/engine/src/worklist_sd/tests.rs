    use super::*;
    use crate::exact_sd::{solve_exact_sd, ExactSdConfig};
    use crate::types::{parse_hand, DealProblem, Player, Suit};

    #[test]
    fn test_worklist_sd_exact_and_monotonic_on_combined_chances() {
        // 4-card NT combined chances: North has ♠AQ ♥AK, South has ♠32 ♥43.
        // Missing: ♠KJ54 ♥QJ52. Making 4 tricks requires ♥3-3 OR ♠K in West (finesse).
        let north = parse_hand("AQ.AK..").unwrap();
        let south = parse_hand("32.43..").unwrap();
        let opp_cards = parse_hand("KJ54.QJ52..").unwrap();
        let prob = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let exact = solve_exact_sd(&root, &ctx, 4, &ExactSdConfig::default());

        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 4, AnytimeSuitPlayConfig::default());
        let mut prev_lb = 0u128;
        let mut steps = 0u32;
        while !wl.is_done() && steps < 400 {
            wl.step();
            steps += 1;
            let snap = wl.snapshot();
            assert!(
                snap.best_combination.layouts >= prev_lb,
                "LB decreased: {} -> {}",
                prev_lb,
                snap.best_combination.layouts
            );
            prev_lb = snap.best_combination.layouts;
        }
        let snap = wl.snapshot();
        assert_eq!(
            snap.best_combination.layouts, exact.best_win_layouts,
            "Worklist SD ({}) must match exact SD oracle ({})",
            snap.best_combination.layouts, exact.best_win_layouts
        );
    }

    #[test]
    fn test_worklist_sd_keeps_non_strictly_dominated_two_way_finesse_lines() {
        // Classic two-way finesse: North ♠AJ2, South ♠KT3, opp ♠Q98765 (6 cards, 3 tricks).
        // Line A (finesse West for ♠Q) wins 50%; Line B (finesse East for ♠Q) wins the OTHER 50%.
        // Neither strictly dominates the other, so both must survive!
        let north = parse_hand("AJ2...").unwrap();
        let south = parse_hand("KT3...").unwrap();
        let opp_cards = parse_hand("Q98765...").unwrap();
        let prob = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 3, AnytimeSuitPlayConfig::default());
        let mut steps = 0u32;
        while !wl.is_done() && steps < 400 {
            wl.step();
            steps += 1;
        }
        let snap = wl.snapshot();
        let total = count_layouts(&root, &ctx);
        assert_eq!(snap.best_combination.layouts * 2, total);
        // Must have kept at least 2 distinct non-strictly-dominated lines!
        assert!(
            wl.lines_summary().len() >= 2,
            "Expected both two-way finesse lines to survive, got {:?}",
            wl.lines_summary()
        );
        let _ = Suit::Spades;
    }

    #[test]
    fn test_worklist_sd_head_to_head_asymmetric_lines_diverging_at_trick_4() {
        // 7-card NT deal (1,716 layouts):
        //   N: ♠A ♥543 ♣AJ2   |   S: ♥AKQ2 ♣KT3
        //   Missing: ♠K (pinned in East -> East has 6 vacant spaces, West has 7),
        //            ♥JT9876 (6 hearts), ♣Q987654 (7 clubs).
        // Both Line A and Line B lead ♥A, ♥K, ♥Q first (identical Tricks 1-3!) and make on
        // ♥3-3 (700/1716 = 40.79%). On ♥ not 3-3 (1016 layouts), they diverge at Trick 4:
        //   - Line A (finesse West for ♣Q): 700 + 524 = 1224/1716 = 71.33%
        //   - Line B (finesse East for ♣Q): 700 + 492 = 1192/1716 = 69.46%
        // Line B has UB(B) < LB(A), yet is NOT strictly dominated (wins 492 layouts A loses),
        // so WorklistSymbolicSuitPlay must find & keep BOTH lines and solve both to exactness!
        let north = parse_hand("A.543..AJ2").unwrap();
        let south = parse_hand(".AKQ2..KT3").unwrap();
        let opp_cards = parse_hand("K.JT9876..Q987654").unwrap();
        let pinned_east = parse_hand("K...").unwrap();
        let prob = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east,
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        assert_eq!(count_layouts(&root, &ctx), 1716);

        let exact = solve_exact_sd(&root, &ctx, 7, &ExactSdConfig::default());

        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 7, AnytimeSuitPlayConfig::default());
        let mut steps = 0u32;
        while !wl.is_done() && steps < 8000 {
            wl.step();
            steps += 1;
        }
        let summary = wl.lines_summary();
        let snap = wl.snapshot();
        assert!(
            wl.is_done(),
            "Expected head-to-head deal to converge to done=true within 8000 steps, got lines={:?}",
            summary
        );
        assert!(
            snap.best_combination.layouts >= 1236
                && snap.best_combination.layouts <= exact.best_win_layouts,
            "Best line must be >= 1236 and <= exact SD optimum ({}/1716), got {}/1716; lines={:?}",
            exact.best_win_layouts,
            snap.best_combination.layouts,
            summary
        );
        // Best line must also prove exact UB == LB (zero unknown remaining)!
        assert!(
            (summary[0].1 - summary[0].2).abs() < 0.05,
            "Expected best line to prove exact LB == UB, got {:?}",
            summary[0]
        );
        // Either the solver reaches the exact SD optimum on `♥A` (1365/1716 = 79.55%, discovering
        // East's ♥ length on Tricks 1–3 and finessing ♣Q against the hand with more vacant spaces,
        // which legitimately B&B-prunes the same-lead `!forbidden.is_empty()` 1230/1716 branch),
        // or both fixed-direction lines (1236/1716 and 1230/1716) survive with exact LB == UB.
        // In all cases, independently certify the best line is 100% zero-fusion.
        let mut verify = Solver::new(SolveConfig {
            tt_mb: 8,
            max_nodes: None,
            use_quick_tricks: false,
            use_dd_upper_bound: false,
        });
        let c0 = snap.best_combination.leads[0];
        let after: Vec<State> = snap
            .best_combination
            .states
            .iter()
            .map(|s| s.apply_move(&ctx, c0).unwrap())
            .collect();
        assert_eq!(
            can_make_union(&after, &ctx, 7, &mut verify, 5_000_000),
            Some(true),
            "best line must be certified zero-fusion by a fresh solver"
        );
        let reached_exact_opt = snap.best_combination.layouts == exact.best_win_layouts;
        let has_line_b = summary.iter().any(|&(_, lb, ub, _, _)| {
            (lb - (1230.0 / 1716.0 * 100.0)).abs() < 0.05
                && (ub - (1230.0 / 1716.0 * 100.0)).abs() < 0.05
        });
        assert!(
            reached_exact_opt || has_line_b,
            "Expected exact SD optimum ({}/1716) or non-dominated Line B (1230/1716) to survive, got {:?}",
            exact.best_win_layouts,
            summary
        );
    }

    #[test]
    fn test_worklist_disjunctive_two_finesse_and_determinism() {
        // Opposite-direction disjunctive 2-finesse deal: South can succeed whenever ♠K(W) OR ♥K(E)
        // (`1 - P(♠K∈E ∧ ♥K∈W)`), testing dual LOSS->WIN causal discovery, monotonicity, and
        // deterministic step-by-step replay.
        let prob = DealProblem {
            north: parse_hand("AQ.54.-.-").unwrap(),
            south: parse_hand("32.AQ.-.-").unwrap(),
            opp_cards: parse_hand("K98.K98.32.-").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let exact = solve_exact_sd(&root, &ctx, 3, &ExactSdConfig::default());
        assert!(!exact.aborted && exact.best_win_layouts > 0);
        let run = || {
            let mut wl =
                WorklistSymbolicSuitPlay::new(&root, &ctx, 3, AnytimeSuitPlayConfig::default());
            let (mut prev_lb, mut prev_dead) = (0u128, 0u128);
            let mut hist = Vec::new();
            for _ in 0..200 {
                if wl.is_done() {
                    break;
                }
                wl.step();
                let s = wl.snapshot();
                assert!(s.best_combination.layouts >= prev_lb);
                assert!(s.dd_dead_layouts >= prev_dead);
                assert!(s.best_combination.layouts + s.dd_dead_layouts <= s.total_layouts);
                prev_lb = s.best_combination.layouts;
                prev_dead = s.dd_dead_layouts;
                hist.push((prev_lb, prev_dead));
            }
            (wl.snapshot().best_combination.layouts, hist)
        };
        let (lb1, h1) = run();
        let (lb2, h2) = run();
        assert_eq!((lb1, h1), (lb2, h2), "WorklistSymbolicSuitPlay must be bit-for-bit deterministic");
        assert_eq!(lb1, exact.best_win_layouts, "must reach exact disjunctive SD optimum");
    }

    #[test]
    fn test_monotone_sliver_upgrade_preserves_zero_fusion_and_exact_ub() {
        // 6-card NT: North ♠AK5 ♥AJ9, South ♠432 ♥KT2, opp ♠QJT9 ♥Q8765 ♦432, target 5.
        // Unpinned `eS=2` (`s0`, 4 shapes) makes 5 unconditionally (3♠ + ♥AK); `[3,3,0,0] ∧ ♥Q(E)`
        // (`sliver`, 24 layouts) and `[3,2,1,0] ∧ ♥Q(W)` (`cand`, 72 layouts) share the exact
        // same 3-1 spade show-out after ♠AK and need opposite ♥Q finesses (♥T vs ♥J).
        let prob = DealProblem {
            north: parse_hand("AK5.AJ9.-.-").unwrap(),
            south: parse_hand("432.KT2.-.-").unwrap(),
            opp_cards: parse_hand("QJT9.Q8765.432.-").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let c0 = Card::new(Suit::Spades, 0); // ♠2
        let root_after = root.apply_move(&ctx, c0).unwrap();
        let hq = 1u16 << 10; // ♥Q

        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 5, AnytimeSuitPlayConfig::default());
        let mut s0_sh = ShapeSet::EMPTY;
        let mut sliver_sh = ShapeSet::EMPTY;
        let mut cand_sh = ShapeSet::EMPTY;
        for (si, sh) in ctx.shapes.iter().enumerate() {
            if sh[0] == 2 {
                s0_sh.set(si);
            } else if *sh == [3, 3, 0, 0] {
                sliver_sh.set(si);
            } else if *sh == [3, 2, 1, 0] {
                cand_sh.set(si);
            }
        }
        assert!(s0_sh.count_ones() >= 2);
        let s0 = build_state_with_explicit_pins(&root, &ctx, s0_sh, &[0; 4], &[0; 4]).unwrap();
        let pe_hq = [0, hq, 0, 0];
        let pw_hq = [0, hq, 0, 0];
        let sliver =
            build_state_with_explicit_pins(&root, &ctx, sliver_sh, &pe_hq, &[0; 4]).unwrap();
        let cand = build_state_with_explicit_pins(&root, &ctx, cand_sh, &[0; 4], &pw_hq).unwrap();
        let sliver_w = count_layouts(&sliver, &ctx);
        let cand_w = count_layouts(&cand, &ctx);
        assert!(sliver_w > 0 && cand_w > sliver_w);

        wl.spawn_line(s0, vec![c0]);
        assert_eq!(wl.lines.len(), 1);
        insert_merged_state_into_combo(
            &root,
            &ctx,
            wl.total_layouts,
            &mut wl.lines[0].combo,
            sliver,
        );
        wl.lines[0].subtract_from_pending(&root, &ctx, &sliver);
        let old_lb = wl.lines[0].lb();
        let old_ub = wl.lines[0].ub();
        assert_eq!(old_ub, wl.total_layouts);

        // When `has_vc_unmergeable` is true, any upgrade requiring a non-zero drop is rejected.
        let cand_after = cand.apply_move(&ctx, c0).unwrap();
        wl.lines[0].has_vc_unmergeable = true;
        assert!(!wl.try_monotone_sliver_upgrade(
            0, Some(c0), &root_after, cand, cand_after, cand_w, cand_w, 400_000, false,
        ));
        assert_eq!(wl.lines[0].lb(), old_lb);
        assert_eq!(wl.lines[0].ub(), old_ub);

        // With no `C`-conditional exclusions, the upgrade drops `sliver` back to `pending_live`,
        // absorbs `cand` (+ compatible `♥Q(W)` siblings), strictly increases `LB`, keeps `UB`
        // exact, and maintains a single universal zero-fusion strategy.
        wl.lines[0].has_vc_unmergeable = false;
        assert!(wl.try_monotone_sliver_upgrade(
            0, Some(c0), &root_after, cand, cand_after, cand_w, cand_w, 400_000, false,
        ));
        assert!(wl.lines[0].lb() > old_lb);
        assert_eq!(wl.lines[0].ub(), old_ub);
        let sum_w: u128 = wl.lines[0]
            .combo
            .states
            .iter()
            .map(|s| count_layouts(s, &ctx))
            .sum();
        assert_eq!(sum_w, wl.lines[0].lb());
        let after_states: Vec<State> = wl.lines[0]
            .combo
            .states
            .iter()
            .map(|s| s.apply_move(&ctx, c0).unwrap())
            .collect();
        let mut fresh = Solver::new(SolveConfig::default());
        assert_eq!(
            can_make_union(&after_states, &ctx, 5, &mut fresh, 2_000_000),
            Some(true),
            "upgraded combination must have a single zero-fusion strategy"
        );

        // Continuing `wl` monotonically preserves strict LB/UB invariants across subsequent steps.
        let mut prev_lb = wl.best_layouts();
        let mut prev_ub = wl.lines[0].ub();
        for _ in 0..32 {
            if wl.is_done() {
                break;
            }
            wl.step();
            assert!(wl.best_layouts() >= prev_lb);
            if let Some(l0) = wl.lines.iter().find(|l| l.id == 0) {
                assert!(l0.ub() <= prev_ub);
                prev_ub = l0.ub();
            }
            prev_lb = wl.best_layouts();
        }
    }

    #[test]
    fn incremental_alt_leads_preserve_all_suits_and_exact_convergence() {
        // 5-card NT deal with 4 distinct winning opening-lead suits (`♠2, ♥2, ♦2, ♣A` all win 5
        // whenever West holds ♦K, with zero strict dominance among them): incremental
        // `pending_alt_leads` must discover all 4 suits and converge to exact `solve_exact_sd`.
        let prob = DealProblem {
            north: parse_hand("A.A.AQ.2").unwrap(),
            south: parse_hand("2.2.32.A").unwrap(),
            opp_cards: parse_hand("KQJ.KQ.KJ9.KQ").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let exact = crate::exact_sd::solve_exact_sd(
            &root,
            &ctx,
            5,
            &crate::exact_sd::ExactSdConfig::default(),
        );
        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 5, AnytimeSuitPlayConfig::default());
        let mut prev_lb = 0u128;
        while !wl.is_done() {
            let progressed = wl.step();
            assert!(progressed || wl.is_done());
            assert!(wl.best_layouts() >= prev_lb);
            prev_lb = wl.best_layouts();
        }
        assert!(wl.pending_alt_leads.is_empty());
        assert!(exact.best_win_layouts > 0);
        assert_eq!(wl.best_layouts(), exact.best_win_layouts);
        let snap = wl.snapshot();
        let mut suit_mask = 0u8;
        for combo in std::iter::once(&snap.best_combination).chain(&snap.alt_combinations) {
            assert_eq!(combo.layouts, exact.best_win_layouts);
            if let Some(&c0) = combo.leads.first() {
                suit_mask |= 1u8 << c0.suit_idx();
            }
        }
        assert_eq!(suit_mask, 0b1111);
    }

    #[test]
    fn strategy_causal_split_and_midtrick_root_exact_zero_fusion() {
        // Mid-trick T1.2 (`trick_len == 1`) deal combining a disjunctive rescue (`E:♣Q ∨ W:♦K`)
        // with multiple legal dummy plays: verify strict LB/UB monotonicity, exact disjoint state
        // sum, and zero strategy fusion against a fresh exact solver + `solve_exact_sd`.
        let n = parse_hand("A.AQ.J6.K").unwrap();
        let s = parse_hand("K.K2.A5.J").unwrap();
        let mut opp = [0u16; 4];
        opp[0] = parse_hand("Q98...").unwrap()[0];
        opp[1] = parse_hand(".J9..").unwrap()[1];
        opp[2] = parse_hand("..KQ8.").unwrap()[2];
        opp[3] = parse_hand("...AQT9").unwrap()[3];
        let (ctx, mut root) = RootContext::build(&DealProblem {
            north: n,
            south: s,
            opp_cards: opp,
            trump: None,
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();
        root = root.apply_move(&ctx, Card::parse("D8").unwrap()).unwrap();
        let mut wl = WorklistSymbolicSuitPlay::new(
            &root,
            &ctx,
            5,
            AnytimeSuitPlayConfig::default(),
        );
        let mut prev_lb = 0u128;
        let mut prev_dead = 0u128;
        for _ in 0..80 {
            if !wl.step() {
                break;
            }
            assert!(wl.best_layouts() >= prev_lb);
            assert!(wl.dd_dead_layouts() >= prev_dead);
            prev_lb = wl.best_layouts();
            prev_dead = wl.dd_dead_layouts();
        }
        assert!(wl.best_layouts() > 0);
        let mut verify = Solver::new(SolveConfig {
            use_quick_tricks: false,
            use_dd_upper_bound: false,
            ..SolveConfig::default()
        });
        for line in &wl.lines {
            let c0 = line.combo.leads[0];
            let sum_w: u128 = line.combo.states.iter().map(|st| count_layouts(st, &ctx)).sum();
            assert_eq!(sum_w, line.lb());
            let after: Vec<State> = line
                .combo
                .states
                .iter()
                .map(|st| st.apply_move(&ctx, c0).unwrap())
                .collect();
            assert_eq!(
                can_make_union(&after, &ctx, 5, &mut verify, 2_000_000),
                Some(true),
                "lead {c0} line must be backed by a single zero-fusion strategy"
            );
        }
        // `extract_line_leads` must also populate a valid winning first lead on 0-node quick-tricks wins.
        let (qt_ctx, qt_root) = RootContext::build(&DealProblem {
            north: parse_hand("AK.2..").unwrap(),
            south: parse_hand("32.A..").unwrap(),
            opp_cards: parse_hand("65.54.32.").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();
        let mut qt_sv = Solver::new(SolveConfig::default());
        let lds = crate::exact_sd::extract_line_leads(&qt_root, &qt_ctx, 3, &mut qt_sv, 50_000);
        assert!(!lds.is_empty(), "0-node quick-tricks win must return a winning lead");
    }

    #[test]
    fn test_same_family_chunked_core_upgrade_preserves_exact_ub_and_zero_fusion() {
        // Multi-break trump safety-play position: leading a low trump caters simultaneously to
        // `2-2`, `3-1`, and `1-3` breaks as a single unpinned `State`, upgrading past a partial
        // `2-2`-only core while keeping `LB + pending == UB` exact and zero-fusion certified.
        let north = parse_hand("A2.A982..").unwrap();
        let south = parse_hand("3.K763.A.").unwrap();
        let opp_cards = parse_hand("KQ54.QJT4.5432.").unwrap();
        let (ctx, root) = RootContext::build(&DealProblem {
            north,
            south,
            opp_cards,
            trump: Some(Suit::Hearts),
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();

        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 5, AnytimeSuitPlayConfig::default());
        wl.step();
        wl.step();
        assert!(!wl.lines.is_empty());

        // Seed the first line covering only two `♥2-2` shapes plus a tiny pinned sliver, then
        // invoke `try_same_family_chunked_core_upgrade` directly with an uncovered `♥3-1` shape.
        let mut s22 = ShapeSet::EMPTY;
        let mut r31 = ShapeSet::EMPTY;
        let mut s_pin = ShapeSet::EMPTY;
        for (si, sh) in ctx.shapes.iter().enumerate() {
            if !root.valid_shapes.contains(si) {
                continue;
            }
            if sh[1] == 2 && s22.count_ones() < 2 {
                s22.set(si);
            } else if sh[1] == 3 && r31.is_empty() {
                r31.set(si);
            } else if sh[1] == 1 && s_pin.is_empty() {
                s_pin.set(si);
            }
        }
        let base_st = build_state_with_explicit_pins(&root, &ctx, s22, &[0; 4], &[0; 4]).unwrap();
        let r_st = build_state_with_explicit_pins(&root, &ctx, r31, &[0; 4], &[0; 4]).unwrap();
        let mut pe_q = [0u16; 4];
        pe_q[1] = 1u16 << 10; // ♥Q in East
        let pin_st = build_state_with_explicit_pins(&root, &ctx, s_pin, &pe_q, &[0; 4]).unwrap();

        let idx = 0;
        let c0 = wl.lines[0].combo.leads[0];
        // Reset line `idx` cleanly to `combo = {base_st, pin_st}` with exact complement pending.
        let mut fresh_pending = vec![root];
        let mut combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads: vec![c0],
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_states_into_combo(&root, &ctx, wl.total_layouts, &mut combo, &[base_st, pin_st]);
        fresh_pending = fresh_pending
            .into_iter()
            .flat_map(|p| subtract_combo_from_state(&root, &ctx, &p, &combo))
            .collect();
        wl.lines[idx].combo = combo;
        wl.lines[idx].pending_live.clear();
        wl.lines[idx].pending_dead.clear();
        wl.lines[idx].pending_layouts = 0;
        wl.lines[idx].has_vc_unmergeable = false;
        wl.lines[idx].core_synth_fail_budget = 0;
        for p in fresh_pending {
            let pw = count_layouts(&p, &ctx);
            if pw > 0 {
                wl.lines[idx].push_item(1, pw, 200_000, p);
            }
        }
        let old_lb = wl.lines[idx].lb();
        let old_ub = wl.lines[idx].ub();
        assert_eq!(old_ub, wl.total_layouts);

        let r_w = count_layouts(&r_st, &ctx);
        let mut seed_sh = r31;
        seed_sh.set(s22.iter_ones().next().unwrap());
        let tx = wl.solver.begin_hint_tx();
        let upgraded = wl.try_same_family_chunked_core_upgrade(
            idx, Some(c0), [0; 4], [0; 4], seed_sh, &r_st, r_w, 300_000, old_lb, false, tx,
        );
        assert!(upgraded, "chunked core upgrade must expand across multi-break trump shapes");
        assert!(wl.lines[idx].lb() > old_lb, "LB must strictly increase");
        assert_eq!(wl.lines[idx].ub(), old_ub, "UB must stay bit-for-bit exact (including returned pin_st)");
        assert_eq!(wl.lines[idx].combo.states.len(), 1);
        assert_eq!(
            count_layouts(&wl.lines[idx].combo.states[0], &ctx),
            wl.lines[idx].lb()
        );
        // Verify zero overlap between `combo` and `pending` and exact zero-fusion strategy.
        let pending_sum: u128 = wl.lines[idx]
            .pending_live
            .iter()
            .chain(wl.lines[idx].pending_dead.iter())
            .map(|it| {
                let rem: u128 = subtract_combo_from_state(&root, &ctx, &it.state, &wl.lines[idx].combo)
                    .iter()
                    .map(|s| count_layouts(s, &ctx))
                    .sum();
                let w = count_layouts(&it.state, &ctx);
                assert_eq!(rem, w, "pending item must be disjoint from upgraded combo");
                w
            })
            .sum();
        assert_eq!(pending_sum, wl.lines[idx].pending_layouts);
        assert_eq!(wl.lines[idx].lb() + pending_sum, wl.total_layouts);

        let core_after = wl.lines[idx].combo.states[0].apply_move(&ctx, c0).unwrap();
        let mut fresh = Solver::new(SolveConfig::default());
        let (ok, _) = fresh.can_make(&core_after, &ctx, 5);
        assert!(ok && !fresh.aborted(), "upgraded single-State core must be 100% zero-fusion SD-winnable");
    }

    #[test]
    fn test_phase_b_rewrite_preserves_previously_merged_strict_shapes() {
        // Regression test: when Phase B merges shapes under `base_strict_ok` and a later shape
        // triggers a strategy-rewriting `can_make_union` (or pre-warm fallback), `base_c_cached`
        // must include every previously merged shape so zero strategy fusion can ever enter `combo`.
        let prob = crate::types::DealProblem {
            north: [1024, 4224, 64, 0],       // ♠Q ♥A9 ♦8
            south: [64, 256, 4608, 0],        // ♠8 ♥T ♦AJ
            opp_cards: [6272, 1600, 1152, 0], // ♠AK9 ♥QJ8 ♦Q9
            trump: None,
            lead: crate::types::Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let target = 3;
        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, target, AnytimeSuitPlayConfig::default());
        let mut chk = Solver::new(SolveConfig::default());
        for _ in 0..500 {
            if wl.is_done() {
                break;
            }
            wl.step();
            for line in &wl.lines {
                if line.combo.layouts == 0 {
                    continue;
                }
                let c0 = line.combo.leads[0];
                let after: Vec<State> = line
                    .combo
                    .states
                    .iter()
                    .map(|s| s.apply_move(&ctx, c0).unwrap())
                    .collect();
                assert_eq!(
                    can_make_union(&after, &ctx, target, &mut chk, 500_000),
                    Some(true),
                    "every line must have a valid zero-fusion union strategy at step {}",
                    wl.step_count()
                );
            }
        }
        assert!(wl.step_count() >= 100 || wl.is_done());
        let ex = crate::exact_sd::solve_exact_sd(
            &root,
            &ctx,
            target,
            &crate::exact_sd::ExactSdConfig {
                max_nodes: Some(50_000),
                ..crate::exact_sd::ExactSdConfig::default()
            },
        );
        assert!(!ex.aborted);
        assert_eq!(wl.best_layouts(), ex.best_win_layouts);
    }

    #[test]
    fn test_unpin_seed_breaks_full_suit_forced_pin_lock() {
        // When a single-shape seed pins all East and West cards in a suit (`floating[s] == 0`),
        // dropping one card at a time is undone by `propagate_forced_pins`; `unpin_seed` must
        // collapse the suit to its minimal essential honor pin (or empty).
        let prob = crate::types::DealProblem {
            north: [0b1_0100_0000_0000, 0b1_0000_0000_0000, 0, 0],     // ♠AQ ♥A
            south: [0b0_0000_0000_0101, 0b0_0000_0000_0010, 0, 0],     // ♠42 ♥3
            opp_cards: [0b0_1010_0011_1000, 0b0_0000_0000_0100, 0, 0], // ♠KJ765 ♥4
            trump: None,
            lead: crate::types::Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let sidx = root
            .valid_shapes
            .iter_ones()
            .find(|&si| ctx.shapes[si][0] == 3)
            .unwrap();
        let mut sh = ShapeSet::EMPTY;
        sh.set(sidx);
        let pe = [0b0010_0001_1000, 0, 0, 0]; // E:♠J65
        let pw = [0b1000_0010_0000, 0, 0, 0]; // W:♠K7
        let locked_seed = build_state_with_explicit_pins(&root, &ctx, sh, &pe, &pw).unwrap();
        assert_eq!(locked_seed.floating[0], 0);
        assert_eq!(count_layouts(&locked_seed, &ctx), 1);

        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 3, AnytimeSuitPlayConfig::default());
        let s2 = Card::new(crate::types::Suit::Spades, 0);
        let clean = wl.unpin_seed(locked_seed, Some(s2), 100_000);
        let (cpe, cpw) = explicit_pins_relative_to_root(&clean, &root, &ctx);
        assert_eq!(cpe, [0; 4]);
        assert_eq!(cpw, [0b1000_0000_0000, 0, 0, 0], "should collapse to pure W:♠K");
        assert!(count_layouts(&clean, &ctx) > 1);
    }

    #[test]
    fn test_exact_oracle_blocked_suit_need_all_matches_worklist() {
        // Blocked spades (`N: ♠K`, `S: ♠AJ`, `opp: ♠QT9`) with `target == rem == 4`:
        // only singleton `E: ♠Q` (`[1,0,3,0]`, 1 layout) drops under `♠AK` to establish `♠J`;
        // `E: ♠T` and `E: ♠9` fail, so `solve_exact_sd` must NOT merge `♠Q` with `♠T9`.
        let prob = DealProblem {
            north: [1 << 11, (1 << 12) | (1 << 7), 1 << 11, 0], // ♠K ♥A9 ♦K
            south: [(1 << 12) | (1 << 9), 1 << 11, 1 << 7, 0],  // ♠AJ ♥K ♦9
            opp_cards: [
                (1 << 10) | (1 << 8) | (1 << 7), // ♠QT9
                (1 << 10) | (1 << 6),            // ♥Q8
                (1 << 12) | (1 << 8) | (1 << 6), // ♦AT8
                0,
            ],
            trump: Some(Suit::Hearts),
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let exact = solve_exact_sd(
            &root,
            &ctx,
            4,
            &ExactSdConfig {
                max_nodes: None,
                tt_mb: 2,
            },
        );
        assert!(!exact.aborted);
        assert_eq!(exact.total_layouts, 70);
        assert_eq!(exact.best_win_layouts, 1);

        let mut wl = WorklistSymbolicSuitPlay::new(
            &root,
            &ctx,
            4,
            AnytimeSuitPlayConfig {
                tt_mb: 2,
                ..Default::default()
            },
        );
        while wl.step() {}
        let snap = wl.snapshot();
        assert!(snap.done);
        assert_eq!(snap.best_combination.layouts, 1);
        assert_eq!(snap.dd_dead_layouts, 69);
    }

    #[test]
    fn test_defender_on_lead_root_exact_ub_and_zero_fusion() {
        // Defender-on-lead roots must set `root_lead == None`, preserve monotonically non-increasing
        // `UB` on unforbidden lines without prematurely clearing pending shapes, and converge to the
        // exact zero-fusion `solve_exact_sd` optimum.
        let deals = [
            (
                DealProblem {
                    north: [(1 << 12) | (1 << 11) | (1 << 6), 0, 1 << 7, 0], // ♠AK8 ♦9
                    south: [1 << 7, (1 << 12) | (1 << 10), 1 << 12, 0], // ♠9 ♥AQ ♦A
                    opp_cards: [
                        (1 << 10) | (1 << 9) | (1 << 8),                 // ♠QJT
                        (1 << 11) | (1 << 9) | (1 << 8),                 // ♥KJT
                        (1 << 11) | (1 << 10),                           // ♦KQ
                        0,
                    ],
                    trump: None,
                    lead: Player::East,
                    pinned_east: [0; 4],
                    pinned_west: [0; 4],
                    allowed_east_shapes: None,
                },
                3u8,
            ),
            (
                DealProblem {
                    north: [(1 << 12) | (1 << 10), 1 << 11, 1 << 8, 0], // ♠AQ ♥K ♦T
                    south: [1 << 8, (1 << 12) | (1 << 9), 1 << 12, 0],  // ♠T ♥AJ ♦A
                    opp_cards: [
                        (1 << 11) | (1 << 9) | (1 << 7),                // ♠KJ9
                        (1 << 10) | (1 << 8) | (1 << 7),                // ♥QT9
                        (1 << 11) | (1 << 10),                          // ♦KQ
                        0,
                    ],
                    trump: Some(Suit::Spades),
                    lead: Player::West,
                    pinned_east: [0; 4],
                    pinned_west: [0; 4],
                    allowed_east_shapes: None,
                },
                4u8,
            ),
        ];

        for (di, (prob, target)) in deals.iter().enumerate() {
            let (ctx, root) = RootContext::build(prob).unwrap();
            let exact = solve_exact_sd(
                &root,
                &ctx,
                *target,
                &ExactSdConfig {
                    max_nodes: None,
                    tt_mb: 2,
                },
            );
            assert!(!exact.aborted && exact.best_win_layouts > 0);
            let mut wl = WorklistSymbolicSuitPlay::new(
                &root,
                &ctx,
                *target,
                AnytimeSuitPlayConfig {
                    tt_mb: 2,
                    ..Default::default()
                },
            );
            let mut prev_lb = 0u128;
            let mut line_ubs: FastHashMap<usize, u128> = FastHashMap::default();
            for _ in 0..200 {
                if !wl.step() {
                    break;
                }
                for l in &wl.lines {
                    assert_eq!(l.root_lead, None, "deal {di}: defender root must have None root_lead");
                    let prev_u = line_ubs.insert(l.id, l.ub()).unwrap_or(wl.total_layouts);
                    assert!(
                        l.ub() <= prev_u,
                        "deal {di} line {}: non-monotone UB {} > {}",
                        l.id,
                        l.ub(),
                        prev_u
                    );
                }
                let snap = wl.snapshot();
                assert!(snap.alt_combinations.is_empty());
                assert!(snap.best_combination.layouts >= prev_lb);
                prev_lb = snap.best_combination.layouts;
            }
            let snap = wl.snapshot();
            assert!(snap.done, "deal {di} should converge");
            assert_eq!(
                snap.best_combination.layouts, exact.best_win_layouts,
                "deal {di} exact defender-lead convergence"
            );
            let mut verify = Solver::new(SolveConfig {
                tt_mb: 2,
                max_nodes: None,
                use_quick_tricks: false,
                use_dd_upper_bound: false,
            });
            assert_eq!(
                can_make_union(&snap.best_combination.states, &ctx, *target, &mut verify, u64::MAX),
                Some(true),
                "deal {di} zero-fusion verification"
            );
        }
    }

    #[test]
    fn test_cross_lead_strict_dominance_respects_vc_and_retires_only_true_dd_dominated() {
        let prob = DealProblem {
            north: [1 << 12, 1 << 12, 0, 0], // ♠A ♥A
            south: [1 << 0, 1 << 11, 0, 0],  // ♠2 ♥K
            opp_cards: [(1 << 11) | (1 << 10), (1 << 1) | (1 << 0), 0, 0],
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 2, AnytimeSuitPlayConfig::default());
        let sa = Card::new(Suit::Spades, 12);
        let ha = Card::new(Suit::Hearts, 12);
        let mut sh0 = ShapeSet::EMPTY;
        let s0 = root.valid_shapes.iter_ones().next().unwrap();
        sh0.set(s0);
        let sub = build_state_with_explicit_pins(&root, &ctx, sh0, &[0; 4], &[0; 4]).unwrap();
        let sub_w = count_layouts(&sub, &ctx);

        wl.lines.push(CandidateLine {
            id: 0,
            root_lead: Some(sa),
            combo: SingleDummyCombination {
                layouts: wl.total_layouts,
                prob_pct: 100.0,
                leads: vec![sa],
                states: vec![root],
                clauses: Vec::new(),
            },
            forbidden: Vec::new(),
            pending_live: BinaryHeap::new(),
            pending_dead: BinaryHeap::new(),
            pending_layouts: 0,
            swept_pins: FastHashMap::default(),
            queued_2pins: std::collections::BTreeMap::new(),
            steps_taken: 1,
            live_steps: 1,
            dead_steps: 0,
            seq: 0,
            hint_overlay: FastHashMap::default(),
            vc_pruned_moves: FastHashSet::default(),
            has_vc_unmergeable: false,
            forb_refined: Vec::new(),
            core_synth_fail_budget: 0,
        });
        wl.lines.push(CandidateLine {
            id: 1,
            root_lead: Some(ha),
            combo: SingleDummyCombination {
                layouts: sub_w,
                prob_pct: 0.0,
                leads: vec![ha],
                states: vec![sub],
                clauses: Vec::new(),
            },
            forbidden: Vec::new(),
            pending_live: BinaryHeap::new(),
            pending_dead: BinaryHeap::new(),
            pending_layouts: 0,
            swept_pins: FastHashMap::default(),
            queued_2pins: std::collections::BTreeMap::new(),
            steps_taken: 1,
            live_steps: 1,
            dead_steps: 0,
            seq: 0,
            hint_overlay: FastHashMap::default(),
            vc_pruned_moves: FastHashSet::default(),
            has_vc_unmergeable: true,
            forb_refined: Vec::new(),
            core_synth_fail_budget: 0,
        });

        // With `has_vc_unmergeable == true`, `♥A` may have alternative strategies outside `sub`:
        // cross-lead strict dominance must NOT prune or retire `♥A`.
        wl.run_root_strict_dominance_pass();
        assert_eq!(wl.lines.len(), 2);
        assert!(!wl.retired_root_leads.contains(&ha));

        // With only unconditional DD-dead exclusions (`has_vc_unmergeable == false`), `♠A`
        // genuinely dominates `♥A` across all layouts, pruning and retiring `♥A`.
        wl.lines[1].has_vc_unmergeable = false;
        wl.run_root_strict_dominance_pass();
        assert_eq!(wl.lines.len(), 1);
        assert!(wl.retired_root_leads.contains(&ha));
    }

    #[test]
    fn test_split_region_strategy_causal_extreme_budget_no_oom() {
        assert_eq!(sat_u32(u64::MAX), u32::MAX);
        assert_eq!(sat_usize(u64::MAX), usize::MAX);

        let north = parse_hand("AQ.AK..").unwrap();
        let south = parse_hand("32.43..").unwrap();
        let opp_cards = parse_hand("KJ54.QJ52..").unwrap();
        let prob = DealProblem {
            north,
            south,
            opp_cards,
            lead: Player::South,
            trump: None,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 4, AnytimeSuitPlayConfig::default());
        while wl.lines.is_empty() && !wl.is_done() {
            wl.step();
        }
        assert!(!wl.lines.is_empty());
        let si = root.valid_shapes.iter_ones().next().unwrap();
        let mut single = root;
        single.valid_shapes = ShapeSet::EMPTY;
        single.valid_shapes.set(si);
        let lead = wl.lines[0].root_lead.unwrap();
        let after = single.apply_move(&ctx, lead).unwrap();
        // Previously attempted a multi-TB `Vec::with_capacity(max_ws)` allocation when
        // `sweep_b` escalated toward `u64::MAX / 2`.
        let _ = wl.split_region_strategy_causal(0, &single, &after, &[], u64::MAX / 2);
    }

    #[test]
    fn test_rank_isomorphism_invariance_high_vs_low_cards() {
        // Order-preserving downward shift by 5 ranks (`A..7` -> `9..2`, zero `T..A` honors):
        // `unpin_seed`, `discover_causal_pins`, and `split_dd_region_guided` must treat
        // relative ranks identically with no special honor cutoffs.
        let hi_n = parse_hand("AQ.AQ..").unwrap();
        let hi_s = parse_hand("98.98..").unwrap();
        let hi_o = [
            (1 << 11) | (1 << 9) | (1 << 8) | (1 << 5), // K, J, T, 7
            (1 << 11) | (1 << 9) | (1 << 8) | (1 << 5), // K, J, T, 7
            0,
            0,
        ];
        let shift5 = |h: [u16; 4]| -> [u16; 4] { [h[0] >> 5, h[1] >> 5, h[2] >> 5, h[3] >> 5] };
        let prob_hi = DealProblem {
            north: hi_n,
            south: hi_s,
            opp_cards: hi_o,
            lead: Player::South,
            trump: None,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let prob_lo = DealProblem {
            north: shift5(hi_n),
            south: shift5(hi_s),
            opp_cards: shift5(hi_o),
            lead: Player::South,
            trump: None,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_hi, root_hi) = RootContext::build(&prob_hi).unwrap();
        let (ctx_lo, root_lo) = RootContext::build(&prob_lo).unwrap();

        // 1. `unpin_seed` collapses a 4-pin seed identically on high and shifted low ranks.
        let si = root_hi.valid_shapes.iter_ones().find(|&i| ctx_hi.shapes[i] == [2, 2, 0, 0]).unwrap();
        let mut one = ShapeSet::EMPTY;
        one.set(si);
        let pe_hi = [(1 << 9) | (1 << 5), 1 << 9, 0, 0];
        let pw_hi = [1 << 11, (1 << 11) | (1 << 5), 0, 0];
        let seed_hi = build_state_with_explicit_pins(&root_hi, &ctx_hi, one, &pe_hi, &pw_hi).unwrap();
        let seed_lo = build_state_with_explicit_pins(
            &root_lo,
            &ctx_lo,
            one,
            &shift5(pe_hi),
            &shift5(pw_hi),
        )
        .unwrap();
        let mut wl_hi = WorklistSymbolicSuitPlay::new(&root_hi, &ctx_hi, 3, AnytimeSuitPlayConfig::default());
        let mut wl_lo = WorklistSymbolicSuitPlay::new(&root_lo, &ctx_lo, 3, AnytimeSuitPlayConfig::default());
        let u_hi = wl_hi.unpin_seed(seed_hi, Some(Card::new(Suit::Spades, 7)), 150_000);
        let u_lo = wl_lo.unpin_seed(seed_lo, Some(Card::new(Suit::Spades, 2)), 150_000);
        assert_eq!(count_layouts(&u_hi, &ctx_hi), count_layouts(&u_lo, &ctx_lo));
        assert_eq!(shift5(u_hi.pinned_e), u_lo.pinned_e);
        assert_eq!(shift5(u_hi.pinned_w), u_lo.pinned_w);

        // 2. Full `WorklistSymbolicSuitPlay` trajectory matches step-for-step.
        let mut s_hi = WorklistSymbolicSuitPlay::new(&root_hi, &ctx_hi, 3, AnytimeSuitPlayConfig::default());
        let mut s_lo = WorklistSymbolicSuitPlay::new(&root_lo, &ctx_lo, 3, AnytimeSuitPlayConfig::default());
        for _ in 0..30 {
            let a = s_hi.step();
            let b = s_lo.step();
            assert_eq!(a, b);
            assert_eq!(s_hi.best_layouts(), s_lo.best_layouts());
            assert_eq!(s_hi.dd_dead_layouts(), s_lo.dd_dead_layouts());
            if !a {
                break;
            }
        }
        assert_eq!(s_hi.is_done(), s_lo.is_done());
    }

    #[test]
    fn test_mid_trick_root_lead_ordering_unblock_and_cegar2_zero_fusion() {
        // 1. Mid-trick under-winner: N holds ♠Q93 under West's ♠A (S holds ♠62, not longer) ->
        //    ♠Q and ♠9 prefer ♠3, while exact `done` still retains full convergence.
        let p_under = DealProblem {
            north: parse_hand("Q93.A2..").unwrap(),
            south: parse_hand("62.K43..").unwrap(),
            opp_cards: parse_hand("AKJ87.QJT98..").unwrap(),
            lead: Player::West,
            trump: None,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_u, r_u) = RootContext::build(&p_under).unwrap();
        let after_sa = r_u.apply_move(&ctx_u, Card::new(Suit::Spades, 12)).unwrap();
        let wl_u =
            WorklistSymbolicSuitPlay::new(&after_sa, &ctx_u, 3, AnytimeSuitPlayConfig::default());
        assert_eq!(
            wl_u.preferred_lower_mid_trick_root_play(Card::new(Suit::Spades, 10)),
            Some(Card::new(Suit::Spades, 1))
        );
        assert_eq!(
            wl_u.preferred_lower_mid_trick_root_play(Card::new(Suit::Spades, 7)),
            Some(Card::new(Suit::Spades, 1))
        );
        assert_eq!(
            wl_u.preferred_lower_mid_trick_root_play(Card::new(Suit::Spades, 1)),
            None
        );

        // 2. Genuine doubleton unblock (N holds ♠K2 under West's ♠A facing S's ♠QJT53) stays primary.
        let p_unb = DealProblem {
            north: parse_hand("K2.6543..").unwrap(),
            south: parse_hand("QJT53.A..").unwrap(),
            opp_cards: parse_hand("A9874.KQJT987..").unwrap(),
            lead: Player::West,
            trump: None,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_b, r_b) = RootContext::build(&p_unb).unwrap();
        let after_b = r_b.apply_move(&ctx_b, Card::new(Suit::Spades, 12)).unwrap();
        let mut wl_b =
            WorklistSymbolicSuitPlay::new(&after_b, &ctx_b, 5, AnytimeSuitPlayConfig::default());
        assert_eq!(
            wl_b.preferred_lower_mid_trick_root_play(Card::new(Suit::Spades, 11)),
            None
        );
        while wl_b.step() {}
        assert!(wl_b.is_done());
        assert_eq!(
            wl_b.snapshot().best_combination.leads.first().copied(),
            Some(Card::new(Suit::Spades, 11))
        );

        // 3. CEGAR-2 overlapping 3-state union soundness & zero-fusion check (`[s33, W:♥K, W:♥J]`).
        let p_df = DealProblem {
            north: parse_hand("AK4.AQ3..").unwrap(),
            south: parse_hand("32.T92.A.").unwrap(),
            opp_cards: parse_hand("QJT987.KJ8765..").unwrap(),
            lead: Player::South,
            trump: None,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_d, r_d) = RootContext::build(&p_df).unwrap();
        let a_d = r_d.apply_move(&ctx_d, Card::new(Suit::Diamonds, 12)).unwrap();
        let si_33 = ctx_d.shapes.binary_search(&[3, 3, 0, 0]).unwrap();
        let si_42 = ctx_d.shapes.binary_search(&[4, 2, 0, 0]).unwrap();
        let mut sh33 = ShapeSet::EMPTY;
        sh33.set(si_33);
        let mut sh42 = ShapeSet::EMPTY;
        sh42.set(si_42);
        let mut s33 = a_d;
        s33.valid_shapes = sh33;
        let mut w_hk = a_d;
        w_hk.valid_shapes = sh42;
        w_hk.pinned_w[1] |= 1 << 11;
        w_hk.floating[1] &= !(1 << 11);
        let mut w_hj = a_d;
        w_hj.valid_shapes = sh42;
        w_hj.pinned_w[1] |= 1 << 9;
        w_hj.floating[1] &= !(1 << 9);
        let mut sv = Solver::new(SolveConfig::default());
        let mut sv_raw = Solver::new(SolveConfig {
            use_quick_tricks: false,
            ..SolveConfig::default()
        });
        for tgt in 3..=6u8 {
            sv.clear();
            sv.clear_hint_tt();
            let rf = can_make_union(&[s33, w_hk, w_hj], &ctx_d, tgt, &mut sv, 500_000);
            sv_raw.clear();
            sv_raw.clear_hint_tt();
            let rr = can_make_union(&[s33, w_hk, w_hj], &ctx_d, tgt, &mut sv_raw, 500_000);
            if let (Some(a), Some(b)) = (rf, rr) {
                assert_eq!(a, b, "CEGAR-2 union mismatch at target={tgt}");
            }
            if rf == Some(true) {
                let hull = sh33.or(sh42);
                assert!(
                    crate::exact_sd::can_make_union_strict_hints_with_hull(
                        &[s33, w_hk, w_hj],
                        hull,
                        &ctx_d,
                        tgt,
                        &sv,
                        200_000,
                    )
                    .0,
                    "CEGAR-2 certified hints must pass strict zero-fusion check at target={tgt}"
                );
            }
        }
    }

    /// Simulates the exact worst-case NS tricks achieved from concrete layout `st` (`floating == 0`)
    /// by ONE single universal public declarer strategy `(solver.hints, qt_locked_ns, σ_pstop, σ_hull)`
    /// against omniscient minimax defense checking ALL legal defender moves (no equiv collapsing).
    /// Every decision depends strictly on public observations — zero private pins/shapes or rung `k`.
    #[cfg(not(target_arch = "wasm32"))]
    fn sim_universal_public_strategy(
        st: &State,
        pub_void: u8,
        ctx: &RootContext,
        solver: &Solver,
        hull_oracle: &mut Solver,
        _unused: Option<()>,
    ) -> u8 {
        if st.remaining_tricks_ctx(ctx) == 0 {
            return st.tricks_ns;
        }
        let guard = solver.strict_profile_guard().unwrap();
        let hull = guard.hull;
        let p = st.current_player();
        // Strip all private pins & shapes to enforce 100% public-only inputs to all plan builders.
        let scrub_public = |s: &State| -> State {
            let mut ps = *s;
            for u in 0..4 {
                let o = s.pinned_e[u] | s.pinned_w[u] | s.floating[u];
                ps.pinned_e[u] = 0;
                ps.pinned_w[u] = 0;
                ps.floating[u] = o;
            }
            ps.valid_shapes = hull;
            ps
        };
        if p.is_declarer_side() {
            let pk = crate::solver::public_strategy_key(st, ctx.trump);
            let h = solver.probe_strategy_hint_key(pk);
            // 1a. Canonical shape-independent public stop-and-cash policy `σ_pstop` on locked
            //     input-free subtrees.
            if guard.is_in_pstop_domain(st) {
                let mut mvs = Vec::new();
                st.legal_moves_all(ctx, &mut mvs);
                if mvs.len() > 1 {
                    assert!(
                        h.is_none(),
                        "zero-fusion violation: hint present inside committed σ_pstop subtree!"
                    );
                    assert!(
                        !guard.is_in_hull_domain(st),
                        "zero-fusion violation: σ_pstop overlapped committed σ_hull subtree!"
                    );
                    assert!(
                        guard.probe_qt_only(&scrub_public(st)).is_none(),
                        "zero-fusion violation: qt_locked_ns overlapped committed σ_pstop subtree!"
                    );
                }
                let chosen =
                    crate::strict_profile::canonical_pub_stop_move(&scrub_public(st), ctx.trump);
                let next = st
                    .apply_move(ctx, chosen)
                    .expect("canonical_pub_stop_move must always be legal");
                return sim_universal_public_strategy(
                    &next,
                    pub_void,
                    ctx,
                    solver,
                    hull_oracle,
                    None,
                );
            }
            // 1b. Canonical public-hull sure-tricks policy `σ_hull(h)` on locked post-set subtrees.
            if guard.is_in_hull_domain(st) {
                let mut mvs = Vec::new();
                st.legal_moves_all(ctx, &mut mvs);
                // Forced 1-card follow is identical under every strategy; on any choice node, verify
                // strict disjointness from `solver.hints` and active cashout trajectories!
                if mvs.len() > 1 {
                    assert!(
                        h.is_none(),
                        "zero-fusion violation: hint present inside committed σ_hull subtree!"
                    );
                    assert!(
                        guard.probe_qt_only(&scrub_public(st)).is_none(),
                        "zero-fusion violation: qt_locked_ns overlapped committed σ_hull subtree!"
                    );
                }
                let ph = crate::strict_profile::canonical_pub_hull(
                    &scrub_public(st),
                    hull,
                    pub_void,
                    ctx,
                )
                .expect("public hull must be non-empty on every valid layout");
                let chosen = if mvs.len() == 1 {
                    mvs[0]
                } else {
                    let mut best_c = mvs[0];
                    let mut best_v = 0u8;
                    for &c in &mvs {
                        let ph_next = ph.apply_move(ctx, c).unwrap();
                        hull_oracle.reset_search_limits(None);
                        let v = hull_oracle.solve(&ph_next, ctx).sure_tricks;
                        if v > best_v {
                            best_v = v;
                            best_c = c;
                        }
                    }
                    best_c
                };
                let next = st.apply_move(ctx, chosen).unwrap();
                return sim_universal_public_strategy(
                    &next,
                    pub_void,
                    ctx,
                    solver,
                    hull_oracle,
                    None,
                );
            }
            // 2. Explicit public hint `H_final(pk)` and single-valued `qt_locked_ns` (which must
            //    agree bit-for-bit whenever both are defined!), else canonical `mvs[0]` fallback.
            let mut mvs = Vec::new();
            st.legal_moves_all(ctx, &mut mvs);
            let h_leg = h.filter(|&c| mvs.contains(&c));
            let q_leg = guard
                .probe_qt_only(&scrub_public(st))
                .filter(|&c| mvs.contains(&c));
            if let (Some(hc), Some(qc)) = (h_leg, q_leg) {
                assert_eq!(
                    hc, qc,
                    "zero-fusion violation: hint {hc} disagreed with qt_locked_ns {qc}!"
                );
            }
            let chosen = h_leg.or(q_leg).unwrap_or(mvs[0]);
            let next = st.apply_move(ctx, chosen).unwrap();
            sim_universal_public_strategy(&next, pub_void, ctx, solver, hull_oracle, None)
        } else {
            let mut mvs = Vec::new();
            st.legal_moves_all(ctx, &mut mvs);
            let mut worst = 13u8;
            for c in mvs {
                let npv = crate::strict_profile::advance_pub_void(pub_void, st, p, c);
                let next = st.apply_move(ctx, c).unwrap();
                worst = worst.min(sim_universal_public_strategy(
                    &next,
                    npv,
                    ctx,
                    solver,
                    hull_oracle,
                    None,
                ));
            }
            worst
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn enumerate_concrete_layouts(st: &State, ctx: &RootContext) -> Vec<State> {
        let mut out = Vec::new();
        for si in st.valid_shapes.iter_ones() {
            let shape = ctx.shapes[si];
            let mut one = ShapeSet::EMPTY;
            one.set(si);
            let mut cur = vec![([0u16; 4], [0u16; 4])];
            let mut ok = true;
            for s in 0..4 {
                let pe_cnt = st.played_e[s] + st.pinned_e[s].count_ones() as u8;
                if shape[s] < pe_cnt {
                    ok = false;
                    break;
                }
                let need_e = (shape[s] - pe_cnt) as u32;
                let fl = st.floating[s];
                if need_e > fl.count_ones() {
                    ok = false;
                    break;
                }
                let mut fl_bits = Vec::new();
                let mut m = fl;
                while m != 0 {
                    let b = m & m.wrapping_neg();
                    m ^= b;
                    fl_bits.push(b);
                }
                let total_sub = 1usize << fl_bits.len();
                let mut next = Vec::new();
                for mask in 0..total_sub {
                    if mask.count_ones() != need_e {
                        continue;
                    }
                    let mut add_e = 0u16;
                    for (bi, &b) in fl_bits.iter().enumerate() {
                        if (mask & (1 << bi)) != 0 {
                            add_e |= b;
                        }
                    }
                    let add_w = fl & !add_e;
                    for &(mut e, mut w) in &cur {
                        e[s] = st.pinned_e[s] | add_e;
                        w[s] = st.pinned_w[s] | add_w;
                        next.push((e, w));
                    }
                }
                cur = next;
            }
            if !ok {
                continue;
            }
            for (pe, pw) in cur {
                let mut c = *st;
                c.pinned_e = pe;
                c.pinned_w = pw;
                c.floating = [0; 4];
                c.valid_shapes = one;
                out.push(c);
            }
        }
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_certify_following_hints_profile_adversarial_and_edge_cases() {
        use crate::union_solver::{
            certify_following_hints_profile, certify_following_hints_profile_with_solver,
        };
        use std::time::{Duration, Instant};

        // 1. Adversarial risky finesse (no fake undertrick quick-tricks credit):
        //    4-card NT, South on lead:
        //      N: ♠A Q   ♥3 2
        //      S: ♠3 2   ♥A 4
        //      O: ♠K 4   ♥K Q   (fixed shape [1, 1, 0, 0])
        //    Top cashers (♠A, ♥A) make 2 cold tricks, so `quick_tricks_ns_makes(k=2)` is TRUE!
        //    But `hints` commits to the T=3 finesse `♠2 -> ♠Q`:
        //      - When W holds ♠K: makes 3 (♠Q, ♠A, ♥A).
        //      - When E holds ♠K: E wins ♠K, cashes ♥K/♥Q, and only ♥A + ♠A = 2? Give O `♥K Q J`!
        //    Use: N: ♠A Q ♥3 2, S: ♠3 2 ♥4 5, O: ♠K 4 ♥A K (shape [1, 1, 0, 0]):
        //      - Cash ♠A wins 1; finesse `♠2 -> ♠Q` wins 2 if W:♠K, 0 if E:♠K (E wins ♠K, cashes ♥A,K,
        //        wait N still wins ♠A = 1; give O `♥A K Q`: N: ♠A Q ♥2 ♦2, S: ♠3 ♥3 ♦A 3,
        //        O: ♠K ♥A K Q, shape [1, 2, 0, 0] + [0, 3, 0, 0]):
        //        Top cashers `♠A, ♦A` make 2 cold, while `♠3 -> ♠Q` loses to E:♠K who runs ♥A,K,Q = 4
        //        EW tricks (making ONLY 0 NS tricks!!)! `out[1]` and `out[2]` MUST BE EMPTY!
        let prob_finesse = DealProblem {
            north: parse_hand("AQ.2.2.").unwrap(),
            south: parse_hand("3.3.A3.").unwrap(),
            opp_cards: parse_hand("K.AKQ4.54.2").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_f, root_f) = RootContext::build(&prob_finesse).unwrap();
        let k_s0 = crate::solver::public_strategy_key(&root_f, None);
        let s3 = Card::parse("S3").unwrap();
        let sq = Card::parse("SQ").unwrap();
        // After S3, W follows (either SK or void discard), N finesses SQ!
        let mut finesse_hints = vec![(k_s0, s3)];
        let after_s3 = root_f.apply_move(&ctx_f, s3).unwrap();
        let mut wm = Vec::new();
        after_s3.legal_moves_all(&ctx_f, &mut wm);
        for wc in wm {
            if wc != Card::parse("SK").unwrap() {
                let n_turn = after_s3.apply_move(&ctx_f, wc).unwrap();
                finesse_hints.push((crate::solver::public_strategy_key(&n_turn, None), sq));
            }
        }
        finesse_hints.sort_by_key(|x| x.0);
        finesse_hints.dedup_by_key(|x| x.0);

        let dl = Instant::now() + Duration::from_secs(2);
        let (out_f, sv_f) =
            certify_following_hints_profile_with_solver(&root_f, &ctx_f, &finesse_hints, 0, 4, dl);
        assert_eq!(out_f[0], root_f.valid_shapes);
        // Any shape where East can hold ♠K + 4 hearts (`sh[0] == 1 && sh[1] == 4`) makes 0 tricks
        // when East wins ♠K and runs ♥AKQ4; shapes with `sh[0] == 0` force W:♠K and make 3 tricks!
        let mut saw_zero_shape = false;
        let mut saw_three_shape = false;
        for si in root_f.valid_shapes.iter_ones() {
            let sh = ctx_f.shapes[si];
            if sh[0] == 1 && sh[1] >= 3 {
                saw_zero_shape = true;
                assert!(
                    !out_f[2].contains(si),
                    "risky finesse received fake quick-tricks k=2 credit on shape {sh:?}"
                );
                if sh[1] == 4 {
                    assert!(
                        !out_f[1].contains(si),
                        "risky finesse received fake k=1 credit on shape {sh:?}"
                    );
                }
            } else if sh[0] == 0 {
                saw_three_shape = true;
                assert!(out_f[3].contains(si) && out_f[2].contains(si) && out_f[1].contains(si));
                if sh[2] != 1 {
                    // ♦ 2-0 or 0-2 keeps ♦54 guarded over ♦3, holding NS to 3 tricks.
                    assert!(!out_f[4].contains(si));
                }
            }
        }
        assert!(saw_zero_shape && saw_three_shape && !out_f[4].is_empty());
        // Empty hints on the exact same deal DOES cash ♠A + ♦A for cold `>= 2` across ALL shapes!
        let out_empty = certify_following_hints_profile(&root_f, &ctx_f, &[], 0, 4, dl);
        assert_eq!(out_empty[2], root_f.valid_shapes, "empty hints must certify cold k=2");
        let mut hull_oracle_f = Solver::new(SolveConfig {
            tt_mb: 1,
            ..SolveConfig::default()
        });
        for c_st in enumerate_concrete_layouts(&root_f, &ctx_f) {
            let si = c_st.valid_shapes.iter_ones().next().unwrap();
            let tr =
                sim_universal_public_strategy(&c_st, 0, &ctx_f, &sv_f, &mut hull_oracle_f, None);
            for k in 0..=4u8 {
                if out_f[k as usize].contains(si) {
                    assert!(tr >= k);
                }
            }
        }

        // 2. Adversarial safety-duck (no fake overtrick credit) + mid-cashout poisoned hint:
        //    N: ♠A K Q, S: ♠4 3 2, O: ♥6 5 4 3 2 ♦2 (3-card NT, South leads):
        //    If S leads `♠2` and N plays `♠A` (t=1), `♠K` (t=2), then poisoned hint ducks/throws on
        //    a side card: N: ♠A K ♥2, S: ♠3 2 ♥A, O: ♠5 4 ♥4 3 ♦3 2 (all 3 tricks cold by top cash,
        //    but `hints` plays `♥2` at `t=2, e=0` after `♠A, ♠K` instead of crossing, losing trick 3!).
        let prob_duck = DealProblem {
            north: parse_hand("AK.2..").unwrap(),
            south: parse_hand("32.3..").unwrap(),
            opp_cards: parse_hand(".54.43.43").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_d, root_d) = RootContext::build(&prob_duck).unwrap();
        // Leave trick 1 (`t = 0`) UNHINTED (so `canonical_hull_qt_plan` is tempted to claim `♠AK` = 2!)
        // and poison trick 2 (`t = 1, e = 0`) after BOTH `♠A` and `♠K` to lead `♥2` (losing to `♥54`)!
        let mut duck_hints = Vec::new();
        for t1_c in ["SA", "SK"] {
            let n1 = root_d.apply_move(&ctx_d, Card::parse(t1_c).unwrap()).unwrap();
            let mut em = Vec::new();
            n1.legal_moves_all(&ctx_d, &mut em);
            for ec in em {
                for sc in ["S2", "S3"] {
                    let s1 = n1
                        .apply_move(&ctx_d, ec)
                        .unwrap()
                        .apply_move(&ctx_d, Card::parse(sc).unwrap())
                        .unwrap();
                    let mut wm2 = Vec::new();
                    s1.legal_moves_all(&ctx_d, &mut wm2);
                    for wc in wm2 {
                        let t2 = s1.apply_move(&ctx_d, wc).unwrap();
                        duck_hints.push((
                            crate::solver::public_strategy_key(&t2, None),
                            Card::parse("H2").unwrap(),
                        ));
                    }
                }
            }
        }
        duck_hints.sort_by_key(|x| x.0);
        duck_hints.dedup_by_key(|x| x.0);
        let dl2 = Instant::now() + Duration::from_secs(2);
        let (out_d, sv_d) =
            certify_following_hints_profile_with_solver(&root_d, &ctx_d, &duck_hints, 1, 3, dl2);
        assert!(
            out_d[2].is_empty() && out_d[3].is_empty(),
            "mid-cashout poisoned hint at trick 2 must never be bypassed by quick-tricks!"
        );
        assert_eq!(out_d[1], root_d.valid_shapes, "trick 1 ♠A still guarantees >= 1");
        for &(k, c) in &duck_hints {
            assert_eq!(sv_d.probe_strategy_hint_key(k), Some(c));
        }

        // 3. Edge cases & exact determinism:
        assert_eq!(
            certify_following_hints_profile(&root_d, &ctx_d, &duck_hints, 3, 1, dl2),
            [ShapeSet::EMPTY; 14]
        );
        let out_hi = certify_following_hints_profile(&root_d, &ctx_d, &[], 1, 99, dl2);
        assert_eq!(out_hi[2], root_d.valid_shapes);
        assert!(out_hi[3].is_empty());
        let out_hi2 = certify_following_hints_profile(&root_d, &ctx_d, &[], 1, 99, dl2);
        assert_eq!(out_hi, out_hi2);

        // 4. `certify_following_hints_profile_bounds` expired-deadline soundness (`poss_ub` covers
        //    all active shapes, `cert_lb` empty above `tricks_ns`) and `certify_following_hints_combo_top`
        //    exact pinned overtrick (`W:♠K` finesse makes all 3 tricks, full shapes only `<= 2`):
        let (lb_exp, ub_exp) = crate::certify_following_hints_profile_bounds(
            &root_d,
            &ctx_d,
            &duck_hints,
            1,
            3,
            Instant::now(),
        );
        for k in 1..=3usize {
            assert_eq!(lb_exp[k], ShapeSet::EMPTY);
            assert_eq!(ub_exp[k], root_d.valid_shapes);
        }
        assert_eq!(lb_exp[0], ShapeSet::EMPTY);
        assert_eq!(ub_exp[0], ShapeSet::EMPTY);

        let fin_prob = DealProblem {
            north: parse_hand("AQ.A..").unwrap(),
            south: parse_hand("32.2..").unwrap(),
            opp_cards: parse_hand("K54.543..").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx_f, root_f) = RootContext::build(&fin_prob).unwrap();
        let after_f = root_f.apply_move(&ctx_f, Card::parse("S2").unwrap()).unwrap();
        let (lb_f, ub_f) = crate::certify_following_hints_profile_bounds(
            &after_f,
            &ctx_f,
            &[],
            1,
            3,
            Instant::now() + Duration::from_secs(2),
        );
        assert_eq!(lb_f[2], after_f.valid_shapes);
        // Shape with East void in ♠ forces `W:♠K`, making 3; shapes where East may hold `♠K` drop from `ub_f[3]`.
        assert!(ub_f[3] != after_f.valid_shapes && lb_f[3].and_not(ub_f[3]).is_empty());
        // Pin `W:♠K` across all shapes where West holds >= 1 spade: `combo_top` must certify 3 (T+1 overtrick),
        // while leaving `♠K` unpinned makes only 2!
        let sk = Card::parse("SK").unwrap();
        let mut pinned_wk = after_f;
        pinned_wk.floating[0] &= !sk.bit();
        pinned_wk.pinned_w[0] |= sk.bit();
        pinned_wk.valid_shapes = pinned_wk.valid_shapes.and(ctx_f.mask_le[0][2]);
        pinned_wk.propagate_forced_pins(&ctx_f);
        assert_eq!(
            crate::certify_following_hints_combo_top(
                &[pinned_wk],
                after_f.valid_shapes,
                &ctx_f,
                &[],
                2,
                3,
                Instant::now() + Duration::from_secs(2),
            ),
            3
        );
        assert_eq!(
            crate::certify_following_hints_combo_top(
                &[after_f],
                after_f.valid_shapes,
                &ctx_f,
                &[],
                2,
                3,
                Instant::now() + Duration::from_secs(2),
            ),
            2
        );
        assert_eq!(
            crate::certify_following_hints_combo_top(
                &[],
                after_f.valid_shapes,
                &ctx_f,
                &[],
                2,
                3,
                Instant::now() + Duration::from_secs(2),
            ),
            0
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_certify_following_hints_profile_exhaustive_zero_fusion_random_deals() {
        use crate::union_solver::{
            can_make_union_following_hints, certify_following_hints_combo_top,
            certify_following_hints_combo_top_with_solver,
            certify_following_hints_profile_bounds_with_solver,
        };
        use std::time::{Duration, Instant};

        // Simple deterministic SplitMix64 PRNG (zero external deps, 100% reproducible).
        let mut seed = 0xC580_2026_D15C_A11Eu64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        let mut total_checked_layouts = 0usize;
        let mut total_nonempty_rungs = 0usize;
        for case in 0..300usize {
            let n_cards: usize = match case % 5 {
                0 => 3,
                4 => 5,
                _ => 4,
            };
            // Draw `4 * n_cards` random cards from 52 and assign N, S, O (`2 * n_cards`).
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in 0..(4 * n_cards) {
                let j = i + (next_u64() as usize) % (52 - i);
                deck.swap(i, j);
            }
            let to_hand = |sl: &[u8]| -> [u16; 4] {
                let mut h = [0u16; 4];
                for &idx in sl {
                    h[(idx / 13) as usize] |= 1u16 << (idx % 13);
                }
                h
            };
            let north = to_hand(&deck[..n_cards]);
            let south = to_hand(&deck[n_cards..2 * n_cards]);
            let opp = to_hand(&deck[2 * n_cards..4 * n_cards]);
            let trump = match case % 5 {
                0 => None,
                s => Some(Suit::from_usize(s - 1)),
            };
            let lead = match case % 4 {
                0 => Player::West,
                1 => Player::South,
                2 => Player::East,
                _ => Player::North,
            };
            let target = (1 + (next_u64() as usize % n_cards)) as u8;
            let prob = DealProblem {
                north,
                south,
                opp_cards: opp,
                trump,
                lead,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let (ctx, mut cur) = RootContext::build(&prob).unwrap();
            if cur.current_player().is_defender() {
                let mut dm = Vec::new();
                cur.legal_moves_equiv(&ctx, &mut dm);
                let dc = dm[(next_u64() as usize) % dm.len()];
                cur = cur.apply_move(&ctx, dc).unwrap();
            }

            let mut wl = WorklistSymbolicSuitPlay::new(
                &cur,
                &ctx,
                target,
                AnytimeSuitPlayConfig {
                    tt_mb: 2,
                    ..AnytimeSuitPlayConfig::default()
                },
            );
            for _ in 0..10 {
                if wl.is_done() {
                    break;
                }
                wl.step();
            }
            let lines = wl.lines_summary();
            let (after, hints, combo_after): (State, Vec<(u64, Card)>, Vec<State>) =
                if let Some(&(id, _, _, _, Some(c0))) = lines.first() {
                    let ov = wl.line_hint_overlay(id).unwrap();
                    let mut hv: Vec<(u64, Card)> = ov.iter().map(|(&k, &c)| (k, c)).collect();
                    hv.sort_by_key(|x| x.0);
                    let snap = wl.snapshot();
                    let sts: Vec<State> = snap
                        .best_combination
                        .states
                        .iter()
                        .filter_map(|s| s.apply_move(&ctx, c0))
                        .collect();
                    // Verify `apply_hint_overlay` + `apply_hint_slice` + `can_make_union_following_hints`!
                    if !sts.is_empty() {
                        let mut vsv = Solver::new(SolveConfig {
                            tt_mb: 2,
                            ..SolveConfig::default()
                        });
                        vsv.apply_hint_overlay(ov);
                        let _ = can_make_union_following_hints(&sts, &ctx, target, &mut vsv, 200_000);
                        vsv.apply_hint_slice(&hv);
                        assert!(
                            can_make_union_following_hints(&sts, &ctx, target, &mut vsv, 500_000),
                            "case={case}: line_hint_overlay failed self-verification on certified combo!"
                        );
                    }
                    // Also test joint pinned-combo + multi-rung zero-fusion: extending `hv` with
                    // `combo_after`'s cashout-tail hints (so `combo_after` is total on `dom(hints)`)
                    // must remain 100% intact across ALL layouts of `combo_after` after profiling!
                    if !sts.is_empty() {
                        let mut csv = Solver::new(SolveConfig {
                            tt_mb: 2,
                            use_quick_tricks: false,
                            use_dd_upper_bound: false,
                            max_nodes: Some(500_000),
                        });
                        csv.set_commit_empty_follow_hints(true);
                        csv.apply_hint_slice(&hv);
                        let c_tx = csv.begin_hint_tx();
                        let ok_tot =
                            can_make_union_following_hints(&sts, &ctx, target, &mut csv, 500_000);
                        csv.finish_hint_tx(c_tx, ok_tot);
                        assert!(
                            ok_tot,
                            "case={case}: raw no-shortcut verification of line_hint_overlay failed!"
                        );
                        let mut full_map: FastHashMap<u64, Card> = hv.iter().copied().collect();
                        csv.drain_hint_writes_into(&mut full_map);
                        // Also fill any remaining unhinted `PartitionTT`-cut tail keys on `sts`
                        // so `full_map` is a 100% total strategy on `sts` (testing strict locked-
                        // domain preservation jointly across `combo_after` AND all `prof[k]`!).
                        fn fill_tail(
                            st: &State,
                            ctx: &RootContext,
                            tgt: u8,
                            map: &mut FastHashMap<u64, Card>,
                            sv: &mut Solver,
                        ) {
                            if st.tricks_ns >= tgt || st.remaining_tricks_ctx(ctx) == 0 {
                                return;
                            }
                            if st.current_player().is_declarer_side() {
                                let pk = crate::solver::public_strategy_key(st, ctx.trump);
                                let mut mvs = Vec::new();
                                st.legal_moves_all(ctx, &mut mvs);
                                let c = if let Some(&hc) = map.get(&pk).filter(|c| mvs.contains(c)) {
                                    hc
                                } else {
                                    sv.apply_hint_overlay(map);
                                    let chosen = mvs
                                        .iter()
                                        .copied()
                                        .find(|&mc| {
                                            let nst = st.apply_move(ctx, mc).unwrap();
                                            sv.reset_search_limits(Some(200_000));
                                            sv.can_make_following_hints(&nst, ctx, tgt)
                                        })
                                        .unwrap_or(mvs[0]);
                                    map.insert(pk, chosen);
                                    chosen
                                };
                                fill_tail(&st.apply_move(ctx, c).unwrap(), ctx, tgt, map, sv);
                            } else {
                                let mut mvs = Vec::new();
                                st.legal_moves_equiv(ctx, &mut mvs);
                                for c in mvs {
                                    fill_tail(&st.apply_move(ctx, c).unwrap(), ctx, tgt, map, sv);
                                }
                            }
                        }
                        if case % 2 == 1 {
                            for pst in &sts {
                                fill_tail(pst, &ctx, target, &mut full_map, &mut csv);
                            }
                            let mut fv: Vec<(u64, Card)> = full_map.into_iter().collect();
                            fv.sort_by_key(|x| x.0);
                            (cur.apply_move(&ctx, c0).unwrap(), fv, sts)
                        } else {
                            (cur.apply_move(&ctx, c0).unwrap(), hv, Vec::new())
                        }
                    } else {
                        (cur.apply_move(&ctx, c0).unwrap(), hv, Vec::new())
                    }
                } else {
                    let mut mvs = Vec::new();
                    cur.legal_moves_equiv(&ctx, &mut mvs);
                    (cur.apply_move(&ctx, mvs[0]).unwrap(), Vec::new(), Vec::new())
                };

            let dl = Instant::now() + Duration::from_millis(500);
            let (prof, poss, sv) = certify_following_hints_profile_bounds_with_solver(
                &after,
                &ctx,
                &hints,
                1,
                n_cards as u8,
                dl,
            );
            // 1. Every input hint must be preserved verbatim (zero mutation of locked domain).
            for &(k, c) in &hints {
                assert_eq!(
                    sv.probe_strategy_hint_key(k),
                    Some(c),
                    "case={case}: input hint mutated!"
                );
            }
            // 2. Strict bounds & rung monotonicity: `prof[k] ⊆ poss[k] ⊆ after.valid_shapes`,
            //    `prof[k] ⊆ prof[k-1]`, `poss[k] ⊆ poss[k-1]`, and `prof[0] == poss[0] == EMPTY`.
            assert_eq!(prof[0], ShapeSet::EMPTY);
            assert_eq!(poss[0], ShapeSet::EMPTY);
            for k in 1..=(n_cards as u8) {
                assert_eq!(prof[k as usize].and_not(poss[k as usize]), ShapeSet::EMPTY);
                assert_eq!(
                    poss[k as usize].and_not(after.valid_shapes),
                    ShapeSet::EMPTY
                );
                if !prof[k as usize].is_empty() {
                    total_nonempty_rungs += 1;
                }
                if k > 1 {
                    assert_eq!(
                        prof[k as usize].and_not(prof[(k - 1) as usize]),
                        ShapeSet::EMPTY,
                        "case={case}: non-monotone cert_lb rung {k}"
                    );
                    assert_eq!(
                        poss[k as usize].and_not(poss[(k - 1) as usize]),
                        ShapeSet::EMPTY,
                        "case={case}: non-monotone poss_ub rung {k}"
                    );
                }
            }
            // 3. Exhaustive concrete-layout simulation under the SINGLE final public strategy `σ*`:
            //    - `si ∈ prof[k]` => `min_{ω ∈ si} tricks(σ*, ω) >= k` (zero fusion across shapes/rungs)!
            //    - `si ∉ poss[k]` => `min_{ω ∈ si} tricks(σ*, ω) < k` (zero false refutations in `poss_ub`)!
            //    - Every `ω ∈ combo_after` achieves `tricks(σ*, ω) >= target` under the SAME `σ*`!
            let mut hull_oracle = Solver::new(SolveConfig {
                tt_mb: 1,
                ..SolveConfig::default()
            });
            let mut shape_min = vec![u8::MAX; ctx.shapes.len()];
            for c_st in enumerate_concrete_layouts(&after, &ctx) {
                let si = c_st.valid_shapes.iter_ones().next().unwrap();
                total_checked_layouts += 1;
                let tr = sim_universal_public_strategy(&c_st, 0, &ctx, &sv, &mut hull_oracle, None);
                shape_min[si] = shape_min[si].min(tr);
                for k in (1..=(n_cards as u8)).rev() {
                    if prof[k as usize].contains(si) {
                        assert!(
                            tr >= k,
                            "case={case} (n={n_cards}, trump={trump:?}, target={target}): ZERO-FUSION FAILURE on shape {:?}: certified >={k}, actual tricks(σ*, ω)={tr}!",
                            ctx.shapes[si]
                        );
                        break;
                    }
                }
            }
            for (si, &smin) in shape_min.iter().enumerate() {
                if smin == u8::MAX {
                    continue;
                }
                for k in 1..=(n_cards as u8) {
                    if !poss[k as usize].contains(si) {
                        assert!(
                            smin < k,
                            "case={case} (n={n_cards}, trump={trump:?}, target={target}): FALSE REFUTATION in poss_ub[{k}] on shape {:?}: actual min tricks(σ*, ω)={smin} >= {k}!",
                            ctx.shapes[si]
                        );
                    }
                }
            }
            for pst in &combo_after {
                for c_st in enumerate_concrete_layouts(pst, &ctx) {
                    total_checked_layouts += 1;
                    let tr =
                        sim_universal_public_strategy(&c_st, 0, &ctx, &sv, &mut hull_oracle, None);
                    assert!(
                        tr >= target,
                        "case={case}: ZERO-FUSION FAILURE on pinned combo state: expected >={target}, got {tr}!"
                    );
                }
            }
            // 4. Exhaustive concrete-layout zero-fusion check on `certify_following_hints_combo_top`
            //    (including edge cases `target > k_max`, empty slice, and `k_max = 99`).
            if !combo_after.is_empty() {
                assert_eq!(
                    certify_following_hints_combo_top(
                        &combo_after,
                        after.valid_shapes,
                        &ctx,
                        &hints,
                        target + 1,
                        target,
                        Instant::now() + Duration::from_millis(50),
                    ),
                    0
                );
                assert_eq!(
                    certify_following_hints_combo_top(
                        &[],
                        after.valid_shapes,
                        &ctx,
                        &hints,
                        target,
                        n_cards as u8,
                        Instant::now() + Duration::from_millis(50),
                    ),
                    0
                );
                let (ctop, csv) = certify_following_hints_combo_top_with_solver(
                    &combo_after,
                    after.valid_shapes,
                    &ctx,
                    &hints,
                    target,
                    (n_cards as u8) + 2,
                    Instant::now() + Duration::from_millis(500),
                );
                assert!(
                    ctop >= target && ctop <= n_cards as u8,
                    "case={case}: combo_top={ctop} expected in {target}..={n_cards}"
                );
                for &(k, c) in &hints {
                    assert_eq!(csv.probe_strategy_hint_key(k), Some(c));
                }
                let mut union_min = u8::MAX;
                for pst in &combo_after {
                    for c_st in enumerate_concrete_layouts(pst, &ctx) {
                        let tr = sim_universal_public_strategy(
                            &c_st,
                            0,
                            &ctx,
                            &csv,
                            &mut hull_oracle,
                            None,
                        );
                        union_min = union_min.min(tr);
                        assert!(
                            tr >= ctop,
                            "case={case}: combo_top ZERO-FUSION FAILURE: certified >={ctop}, actual={tr}!"
                        );
                    }
                }
                // Verify `ctop` captures genuine pinned overtricks strictly above `target` across the suite!
                if ctop > target {
                    assert!(union_min >= ctop);
                }
            }
        }
        assert!(total_nonempty_rungs >= 150);
        assert!(total_checked_layouts >= 2_000);
    }

    #[test]
    fn worklist_step_return_matches_is_done_and_escalates_cleanly() {
        assert_eq!(escalate_budget(0), 1);
        assert_eq!(escalate_budget(250_000), 500_000);
        assert_eq!(escalate_budget(u64::MAX / 2), u64::MAX);
        assert_eq!(escalate_budget(u64::MAX), u64::MAX);

        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let cfg = AnytimeSuitPlayConfig {
            initial_dd_win_budget: 8_000,
            initial_dd_dead_budget: 4_000,
            initial_leaf_budget: 8_000,
            ..AnytimeSuitPlayConfig::default()
        };
        for case in 0..40usize {
            let n_cards = 4 + (case % 2);
            let mut deck: Vec<(usize, u8)> = (0..4)
                .flat_map(|s| ((13 - n_cards as u8 - 1)..13).map(move |r| (s, r)))
                .collect();
            for i in (1..deck.len()).rev() {
                let j = (next_u64() as usize) % (i + 1);
                deck.swap(i, j);
            }
            let (mut north, mut south, mut opp) = ([0u16; 4], [0u16; 4], [0u16; 4]);
            for &(s, r) in &deck[..n_cards] {
                north[s] |= 1 << r;
            }
            for &(s, r) in &deck[n_cards..2 * n_cards] {
                south[s] |= 1 << r;
            }
            for &(s, r) in &deck[2 * n_cards..4 * n_cards] {
                opp[s] |= 1 << r;
            }
            let trump = (case % 5 < 4).then(|| Suit::from_usize(case % 5));
            let lead = [Player::West, Player::North, Player::East, Player::South][case % 4];
            let full_dp = DealProblem {
                north,
                south,
                opp_cards: opp,
                trump,
                lead,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let allowed_east_shapes = if case % 3 == 0 {
                let (fctx, _) = RootContext::build(&full_dp).unwrap();
                Some(fctx.shapes.iter().copied().step_by(2).collect())
            } else {
                None
            };
            let (ctx, mut root) = RootContext::build(&DealProblem {
                allowed_east_shapes,
                ..full_dp
            })
            .unwrap();
            // Exercise p=0, p=1, p=2, and p=3 (4th-seat follow-suit) roots.
            for _ in 0..(case % 4) {
                let mut mvs = Vec::new();
                root.legal_moves_equiv(&ctx, &mut mvs);
                if let Some(&c) = mvs.first() {
                    root = root.apply_move(&ctx, c).unwrap();
                }
            }
            let target = ((n_cards as u8) / 2 + (case as u8 % 3)).clamp(1, n_cards as u8);
            let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, target, cfg.clone());
            let mut steps = 0u64;
            while !wl.is_done() {
                let did = wl.step();
                steps += 1;
                assert!(
                    did || wl.is_done(),
                    "case={case} step={steps}: step() returned false while !is_done()!"
                );
                assert!(steps < 5_000, "case={case}: non-terminating step() spin!");
            }
            assert!(!wl.step());
            assert_eq!(wl.step_count(), steps);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn solver_and_profile_respect_tight_wall_clock_deadlines() {
        use std::time::{Duration, Instant};

        // Full 13-card deal with iterative deepening active (`use_id` + `use_follow_id` + `σ_hull`):
        // every entry point must abort cleanly when the deadline expires without runaway retries.
        let north = parse_hand("J873.Q3.KQ.QT976").unwrap();
        let south = parse_hand("KQ2.KJ9872.A8.A3").unwrap();
        let mut opp = [0x1FFFu16; 4];
        for s in 0..4 {
            opp[s] &= !(north[s] | south[s]);
        }
        let (ctx, root0) = RootContext::build(&DealProblem {
            north,
            south,
            opp_cards: opp,
            trump: Some(Suit::Hearts),
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();
        let root = root0
            .apply_move(&ctx, Card::parse("C5").unwrap())
            .unwrap()
            .apply_move(&ctx, Card::parse("CQ").unwrap())
            .unwrap();

        let mut sv = Solver::new(SolveConfig {
            tt_mb: 2,
            ..SolveConfig::default()
        });
        let mut sub = root;
        sub.valid_shapes = root
            .valid_shapes
            .and(ctx.mask_ge[1][2])
            .and(ctx.mask_le[1][3])
            .and(ctx.mask_ge[3][2])
            .and(ctx.mask_le[3][3]);
        let t0 = Instant::now();
        sv.set_deadline(Some(t0 + Duration::from_millis(10)));
        sv.reset_search_limits(Some(50_000_000));
        let _ = sv.can_make(&sub, &ctx, 10);
        assert!(t0.elapsed() < Duration::from_millis(250));
        // Already-expired deadline must deterministically abort on entry.
        sv.set_deadline(Some(t0));
        sv.reset_search_limits(Some(50_000_000));
        assert!(!sv.can_make(&sub, &ctx, 10).0 && sv.aborted());

        // Build a 3-state overlapping union to exercise `can_make_union_inner` deadline guards.
        let mut sts = Vec::new();
        for (s, bit) in [(3usize, 1u16 << 11), (1, 1u16 << 12), (0, 1u16 << 12)] {
            let mut st = sub;
            st.floating[s] &= !bit;
            st.pinned_w[s] |= bit;
            st.propagate_forced_pins(&ctx);
            sts.push(st);
        }
        let t1 = Instant::now();
        sv.set_deadline(Some(t1 + Duration::from_millis(20)));
        let _ = can_make_union(&sts, &ctx, 10, &mut sv, 50_000_000);
        assert!(t1.elapsed() < Duration::from_millis(250));
        sv.set_deadline(Some(t1));
        assert_eq!(can_make_union(&sts, &ctx, 10, &mut sv, 50_000_000), None);
        sv.set_deadline(None);

        let t2 = Instant::now();
        let (lb, ub) = crate::certify_following_hints_profile_bounds(
            &root,
            &ctx,
            &[],
            7,
            11,
            t2 + Duration::from_millis(30),
        );
        assert!(t2.elapsed() < Duration::from_millis(250));
        for k in 7..=11usize {
            assert_eq!(lb[k].and_not(ub[k]), ShapeSet::EMPTY);
        }

        let t3 = Instant::now();
        let _ = crate::certify_following_hints_combo_top(
            &sts,
            root.valid_shapes,
            &ctx,
            &[],
            10,
            11,
            t3 + Duration::from_millis(30),
        );
        assert!(t3.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn club_trump_empty_hand_and_profile_bounds_never_oob() {
        // Exercises `pub_stop` cash-out verification (including `tr_idx = Some(3)` Clubs when a
        // hand's non-trump/trump reservation masks drain to `[0; 4]` under multiple defender
        // discards) across all five strains.
        for trump in [
            Some(Suit::Clubs),
            Some(Suit::Diamonds),
            Some(Suit::Hearts),
            Some(Suit::Spades),
            None,
        ] {
            let n = crate::parse_hand("AKQ.32.32.AKQJT9").unwrap();
            let s = crate::parse_hand("543.AK654.AK654.").unwrap();
            let mut o = [0u16; 4];
            for i in 0..4 {
                o[i] = 0x1FFF & !(n[i] | s[i]);
            }
            let (ctx, r0) = RootContext::build(&DealProblem {
                north: n,
                south: s,
                opp_cards: o,
                trump,
                lead: Player::North,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            })
            .unwrap();
            // Specifically stress `stop_r` + `drop_strict_idle` + `verify_bounded_cash_no_trump`
            // on a club-void partner hand where `r[p]` drains to `[0; 4]`.
            let (lb, ub) = crate::certify_following_hints_profile_bounds(
                &r0,
                &ctx,
                &[],
                1,
                13,
                std::time::Instant::now() + std::time::Duration::from_millis(80),
            );
            for k in 1..=13usize {
                assert_eq!(lb[k].and_not(ub[k]), ShapeSet::EMPTY);
                if k > 1 {
                    assert_eq!(lb[k].and_not(lb[k - 1]), ShapeSet::EMPTY);
                    assert_eq!(ub[k].and_not(ub[k - 1]), ShapeSet::EMPTY);
                }
            }
            // Small exact 5-card club-trump deal where South holds zero clubs and only top cards
            // (so `r[1]` after reserving top winners is `[0; 4]` while North pulls/runs winners).
            let (ctx2, rs) = RootContext::build(&DealProblem {
                north: [0b1_1000, 0, 0, 0b1_1100],
                south: [0, 0b1_1000, 0b1_1100, 0],
                opp_cards: [0b0_0111, 0b0_0111, 0b0_0011, 0b0_0011],
                trump,
                lead: Player::West,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            })
            .unwrap();
            let (lb2, ub2) = crate::certify_following_hints_profile_bounds(
                &rs,
                &ctx2,
                &[],
                1,
                5,
                std::time::Instant::now() + std::time::Duration::from_millis(80),
            );
            for k in 1..=5usize {
                assert_eq!(lb2[k].and_not(ub2[k]), ShapeSet::EMPTY);
                for si in lb2[k].iter_ones() {
                    let mut one = rs;
                    one.valid_shapes = ShapeSet::EMPTY;
                    one.valid_shapes.set(si);
                    one.propagate_forced_pins(&ctx2);
                    let mut sv = Solver::new(SolveConfig::default());
                    assert!(
                        sv.can_make(&one, &ctx2, k as u8).0,
                        "unsound lb[{k}] on strain {trump:?} shape {si}"
                    );
                }
            }
        }
    }

    #[test]
    fn lazy_forbidden_refinement_preserves_exact_optimum_and_ub_monotonicity() {
        // Coarse anti-cell exclusion in conflict branching used to prune the 38/70 optimal branch
        // via same-lead B&B `UB <= LB(36/70)`; lazy `V_C` refinement recovers `38/70 == exact_sd`
        // while keeping global LB, dead layouts, and per-`line_id` UB strictly monotone and sound.
        let prob = DealProblem {
            north: [0x1080, 0x0840, 0, 0],
            south: [0x0920, 0x0020, 0, 0],
            opp_cards: [0x0650, 0x0710, 0, 0],
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let ex = crate::exact_sd::solve_exact_sd(
            &root,
            &ctx,
            4,
            &crate::exact_sd::ExactSdConfig::default(),
        );
        assert!(!ex.aborted && ex.best_win_layouts == 38 && ex.total_layouts == 70);
        let mut wl =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 4, AnytimeSuitPlayConfig::default());
        let mut prev_ub = std::collections::HashMap::<usize, f64>::new();
        let (mut prev_lb, mut prev_dead) = (0u128, 0u128);
        for _ in 0..120 {
            if wl.is_done() {
                break;
            }
            wl.step();
            assert!(wl.best_layouts() >= prev_lb && wl.dd_dead_layouts() >= prev_dead);
            prev_lb = wl.best_layouts();
            prev_dead = wl.dd_dead_layouts();
            for (id, lb, ub, _, _) in wl.lines_summary() {
                assert!(lb <= ub + 1e-12);
                if let Some(&old_ub) = prev_ub.get(&id) {
                    assert!(ub <= old_ub + 1e-12, "line #{id} UB rose: {old_ub} -> {ub}");
                }
                prev_ub.insert(id, ub);
            }
        }
        assert!(wl.is_done());
        let snap = wl.snapshot();
        assert_eq!(snap.best_combination.layouts, ex.best_win_layouts);
        let lead = snap.best_combination.leads[0];
        let after: Vec<State> = snap
            .best_combination
            .states
            .iter()
            .map(|s| s.apply_move(&ctx, lead).unwrap())
            .collect();
        let mut sv = Solver::new(SolveConfig::default());
        assert_eq!(can_make_union(&after, &ctx, 4, &mut sv, 500_000), Some(true));
    }
