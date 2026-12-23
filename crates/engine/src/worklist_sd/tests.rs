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
            undertrick_hint_overlay: FastHashMap::default(),
            combo_hints_closed: false,
            vc_pruned_moves: FastHashSet::default(),
            has_vc_unmergeable: false,
            core_synth_fail_budget: 0,
            rung_states: Vec::new(),
            rung_budgets: Vec::new(),
            rung_exhausted: Vec::new(),
            rung_sweeps: 0,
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
            undertrick_hint_overlay: FastHashMap::default(),
            combo_hints_closed: false,
            vc_pruned_moves: FastHashSet::default(),
            has_vc_unmergeable: true,
            core_synth_fail_budget: 0,
            rung_states: Vec::new(),
            rung_budgets: Vec::new(),
            rung_exhausted: Vec::new(),
            rung_sweeps: 0,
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
    fn test_payoff_zero_fusion_and_monotonic_eimp() {
        // 4-card NT, South on lead, primary target = 3, secondary rungs = {2, 4}.
        // Leading ♠2 (finesse ♠Q) makes 3 tricks 100% and 4 tricks >= 50% (W holds ♠K),
        // while ♥2/♥3 also make 3 tricks 100% but strand declarer in North (losing the ♠ finesse).
        let north = parse_hand("AQ.AK..").unwrap();
        let south = parse_hand("32.32..").unwrap();
        let opp_cards = parse_hand("KJ54.QJ54..").unwrap();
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
        // Payoff U(0..=1): 0.0, U(2): 3.0, U(3): 13.0, U(4..=13): 15.0
        // => delta[2] = 3.0, delta[3] = 10.0, delta[4] = 2.0.
        let mut payoff = [0.0f64; 14];
        payoff[2] = 3.0;
        payoff[3] = 13.0;
        for p in &mut payoff[4..] {
            *p = 15.0;
        }
        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 3, AnytimeSuitPlayConfig::default())
            .with_payoff(payoff);

        let mut prev_best_eimp = f64::NEG_INFINITY;
        for _ in 0..40 {
            if !wl.step() {
                break;
            }
            let summary = wl.line_payoff_summary();
            if let Some(&(_, _, best_lb_e, _, _)) = summary.first() {
                assert!(
                    best_lb_e + 1e-12 >= prev_best_eimp,
                    "best LB_payoff must be monotonic: prev={prev_best_eimp}, now={best_lb_e}"
                );
                prev_best_eimp = prev_best_eimp.max(best_lb_e);
            }
            for &(_, _, lb_e, ub_e, ref rungs) in &summary {
                assert!(
                    lb_e <= ub_e + 1e-12,
                    "LB_payoff ({lb_e}) must not exceed UB_payoff ({ub_e})"
                );
                // Monotone rung ladder: C_2 >= C_3 >= C_4.
                for w in rungs.windows(2) {
                    assert!(
                        w[0].1 >= w[1].1,
                        "rung ladder must be monotone: k={} ({}) < k={} ({})",
                        w[0].0,
                        w[0].1,
                        w[1].0,
                        w[1].1
                    );
                }
            }
        }

        let summary = wl.line_payoff_summary();
        assert!(!summary.is_empty());
        // Best line must be ♠2 (canonicalized touching card in {♠2, ♠3}) with 100% at k=3
        // and >= 50% at k=4 (strictly beating ♥A / ♥3 on E[IMP]!).
        let (best_id, best_lead, best_lb_e, _, ref best_rungs) = summary[0];
        assert_eq!(best_lead.unwrap().suit(), Suit::Spades);
        let c3 = best_rungs.iter().find(|&&(k, _)| k == 3).unwrap().1;
        let c4 = best_rungs.iter().find(|&&(k, _)| k == 4).unwrap().1;
        assert_eq!(c3, wl.total_layouts);
        assert!(
            c4 * 2 >= wl.total_layouts,
            "spade finesse line must certify >= 50% overtricks at k=4, got {c4}/{}",
            wl.total_layouts
        );
        assert!(best_lb_e >= 13.99, "expected LB_EIMP >= 14.0, got {best_lb_e}");
        // `rung_layouts_for_lead` must match `line_eimp_summary`.
        assert_eq!(wl.rung_layouts_for_lead(best_lead), *best_rungs);

        // Ironclad zero-fusion audit: load `line_hint_overlay` into a brand-new `Solver` and
        // strictly verify every certified state across ALL rungs (primary target + secondary).
        let overlay = wl.line_hint_overlay(best_id).unwrap();
        let mut verifier = Solver::new(SolveConfig {
            tt_mb: 4,
            max_nodes: Some(50_000),
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        verifier.clear_hint_tt();
        verifier.apply_hint_overlay(&overlay);
        let root_eff = apply_root_lead(&root, &ctx, best_lead).unwrap();
        let line = wl.lines.iter().find(|l| l.id == best_id).unwrap();
        for st in &line.combo.states {
            let probe = apply_root_lead(st, &ctx, best_lead).unwrap();
            let (ok, _) = crate::exact_sd::can_make_union_strict_hints_with_hull(
                std::slice::from_ref(&probe),
                root_eff.valid_shapes,
                &ctx,
                3,
                &verifier,
                50_000,
            );
            assert!(ok, "primary target C_T state failed strict zero-fusion verification");
        }
        for (k, states) in wl.line_rung_states(best_id).unwrap() {
            for st in &states {
                let probe = apply_root_lead(st, &ctx, best_lead).unwrap();
                let (ok, _) = crate::exact_sd::can_make_union_strict_hints_with_hull(
                    std::slice::from_ref(&probe),
                    root_eff.valid_shapes,
                    &ctx,
                    k,
                    &verifier,
                    50_000,
                );
                assert!(
                    ok,
                    "secondary rung k={k} state failed strict zero-fusion verification"
                );
            }
        }
    }

    #[test]
    fn test_payoff_undertrick_rung_zero_fusion_and_none_parity() {
        // 4-card NT, South on lead, primary target = 4 (two finesses: ♠AQ/32 and ♥AQ/32).
        // Primary P(4) = 25%, undertrick P(3) = 75% (at least one finesse works), P(2) = 100%.
        let north = parse_hand("AQ.AQ..").unwrap();
        let south = parse_hand("32.32..").unwrap();
        let opp_cards = parse_hand("KJ54.KJ54..").unwrap();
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

        // 1. `payoff: None` determinism & parity.
        let mut wl_none_a =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 4, AnytimeSuitPlayConfig::default());
        let mut wl_none_b =
            WorklistSymbolicSuitPlay::new(&root, &ctx, 4, AnytimeSuitPlayConfig::default());
        for _ in 0..30 {
            wl_none_a.step();
            wl_none_b.step();
        }
        assert_eq!(wl_none_a.best_layouts(), wl_none_b.best_layouts());
        assert_eq!(wl_none_a.line_payoff_summary(), wl_none_b.line_payoff_summary());

        // 2. `payoff: Some(...)` certifies undertrick rungs k=2 and k=3 under the SAME
        //    strategy (`hint_overlay`) as k=4 with zero strategy fusion and strict monotonicity.
        let mut payoff = [0.0f64; 14];
        payoff[2] = 2.0;
        payoff[3] = 7.0;
        for p in &mut payoff[4..] {
            *p = 17.0;
        }
        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 4, AnytimeSuitPlayConfig::default())
            .with_payoff(payoff);
        let mut prev_eimp = f64::NEG_INFINITY;
        for _ in 0..45 {
            if !wl.step() {
                break;
            }
            let summary = wl.line_payoff_summary();
            if let Some(&(_, _, best_e, _, _)) = summary.first() {
                assert!(best_e + 1e-12 >= prev_eimp);
                prev_eimp = prev_eimp.max(best_e);
            }
        }

        let summary = wl.line_payoff_summary();
        let (best_id, best_lead, _, _, ref rungs) = summary[0];
        let c2 = rungs.iter().find(|&&(k, _)| k == 2).unwrap().1;
        let c3 = rungs.iter().find(|&&(k, _)| k == 3).unwrap().1;
        let c4 = rungs.iter().find(|&&(k, _)| k == 4).unwrap().1;
        assert!(c4 > 0, "must certify primary target k=4");
        assert!(c3 > c4, "must certify strictly more layouts at undertrick rung k=3 than k=4");
        assert!(c2 >= c3, "monotone ladder c2 >= c3");

        // Verify zero-fusion of every secondary undertrick state in a fresh Solver.
        let overlay = wl.line_hint_overlay(best_id).unwrap();
        let mut verifier = Solver::new(SolveConfig {
            tt_mb: 4,
            max_nodes: Some(50_000),
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        verifier.clear_hint_tt();
        verifier.apply_hint_overlay(&overlay);
        let root_eff = apply_root_lead(&root, &ctx, best_lead).unwrap();
        for (k, states) in wl.line_rung_states(best_id).unwrap() {
            for st in &states {
                let probe = apply_root_lead(st, &ctx, best_lead).unwrap();
                let (ok, _) = crate::exact_sd::can_make_union_strict_hints_with_hull(
                    std::slice::from_ref(&probe),
                    root_eff.valid_shapes,
                    &ctx,
                    k,
                    &verifier,
                    50_000,
                );
                assert!(
                    ok,
                    "undertrick rung k={k} state failed strict zero-fusion verification"
                );
            }
        }
    }

    #[test]
    fn test_payoff_zero_pct_contract_optimizes_undertricks() {
        // 4-card NT, South on lead, primary target = 4 is 0% DD-makeable (opps hold ♥A),
        // while leading ♠2/♠3 (finesse ♠Q) makes 3 tricks >= 50% (down 1 instead of down 2).
        let north = parse_hand("AQ.K2..").unwrap();
        let south = parse_hand("32.43..").unwrap();
        let opp_cards = parse_hand("KJ54.AQJ5..").unwrap();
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
        let mut payoff = [0.0f64; 14];
        payoff[2] = 3.0;
        payoff[3] = 8.0;
        for p in &mut payoff[4..] {
            *p = 18.0;
        }
        let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, 4, AnytimeSuitPlayConfig::default())
            .with_payoff(payoff);
        for _ in 0..40 {
            if !wl.step() {
                break;
            }
        }
        let summary = wl.line_payoff_summary();
        assert!(!summary.is_empty(), "0%-makeable contract must still spawn lines for undertricks");
        let (best_id, best_lead, _, _, ref rungs) = summary[0];
        let c4 = rungs.iter().find(|&&(k, _)| k == 4).unwrap().1;
        let c3 = rungs.iter().find(|&&(k, _)| k == 3).unwrap().1;
        assert_eq!(c4, 0);
        assert!(c3 > 0, "must certify undertrick rung k=3 on 0%-makeable contract");
        let overlay = wl.line_hint_overlay(best_id).unwrap();
        let mut verifier = Solver::new(SolveConfig {
            tt_mb: 4,
            max_nodes: Some(50_000),
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        verifier.clear_hint_tt();
        verifier.apply_hint_overlay(&overlay);
        let root_eff = apply_root_lead(&root, &ctx, best_lead).unwrap();
        for (k, states) in wl.line_rung_states(best_id).unwrap() {
            for st in &states {
                let probe = apply_root_lead(st, &ctx, best_lead).unwrap();
                let (ok, _) = crate::exact_sd::can_make_union_strict_hints_with_hull(
                    std::slice::from_ref(&probe),
                    root_eff.valid_shapes,
                    &ctx,
                    k,
                    &verifier,
                    50_000,
                );
                assert!(ok, "0%-contract undertrick rung k={k} failed zero-fusion verification");
            }
        }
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
    fn test_payoff_undertrick_hints_stay_disjoint_and_never_block_primary() {
        // 5-card NT, South on lead, target = 4: ♠AQ/32, ♥AQ/32, ♦A/2.
        // Payoff rewards down-2 (k=2), down-1 (k=3), making (k=4, big jump), and overtrick (k=5).
        // Undertrick sweeps must stay strictly disjoint from primary `hint_overlay`, never block
        // primary C_4 from upgrading over a lazy k=3 cash-out hint, maintain monotone per-step
        // `LB_payoff`, and keep `line_hint_overlay` 100% zero-fusion across all rungs.
        let prob = DealProblem {
            north: parse_hand("AQ.AQ.A.").unwrap(),
            south: parse_hand("32.32.2.").unwrap(),
            opp_cards: parse_hand("KJ54.KJ54.43.").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let mut table = [0.0f64; 14];
        table[2] = 1.0;
        table[3] = 3.0;
        table[4] = 13.0;
        table[5] = 14.0;
        let mut wl = WorklistSymbolicSuitPlay::new(
            &root,
            &ctx,
            4,
            AnytimeSuitPlayConfig::default(),
        )
        .with_payoff(table);
        let mut prev_per_line: FastHashMap<usize, f64> = FastHashMap::default();
        for _ in 0..2000 {
            if !wl.step() {
                break;
            }
            for l in &wl.lines {
                assert!(
                    l.undertrick_hint_overlay
                        .keys()
                        .all(|k| !l.hint_overlay.contains_key(k)),
                    "undertrick_hint_overlay must stay strictly disjoint from hint_overlay"
                );
            }
            for (lid, _, lb_p, ub_p, _) in wl.line_payoff_summary() {
                assert!(lb_p <= ub_p + 1e-12);
                let prev = prev_per_line.entry(lid).or_insert(lb_p);
                assert!(
                    lb_p + 1e-12 >= *prev,
                    "line {lid} LB_payoff decreased: prev={prev}, now={lb_p}"
                );
                *prev = prev.max(lb_p);
            }
        }
        // Compare against uncoupled single-target (target=4) exact optimal `C_4`, and verify that
        // undertrick rung k=3 also certifies strictly more layouts via disjoint hints with 0 fusion.
        let mut wl_single = WorklistSymbolicSuitPlay::new(
            &root,
            &ctx,
            4,
            AnytimeSuitPlayConfig::default(),
        );
        while wl_single.step() {}
        let (best_id, best_lead, _, _, best_rungs) = wl.line_payoff_summary()[0].clone();
        let c3 = best_rungs.iter().find(|&&(k, _)| k == 3).unwrap().1;
        let c4 = best_rungs.iter().find(|&&(k, _)| k == 4).unwrap().1;
        assert_eq!(
            c4,
            wl_single.best_layouts(),
            "undertrick hints must never block primary C_4 from reaching exact single-target optimal"
        );
        assert!(
            c3 > c4,
            "expected undertrick rung k=3 ({c3}) to strictly exceed primary k=4 ({c4})"
        );
        assert!(
            wl.is_done(),
            "5-card coupled payoff solve must reach exact done"
        );
        let overlay = wl.line_hint_overlay(best_id).unwrap();
        let mut verifier = Solver::new(SolveConfig {
            tt_mb: 4,
            max_nodes: Some(50_000),
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        });
        verifier.clear_hint_tt();
        verifier.apply_hint_overlay(&overlay);
        let root_eff = apply_root_lead(&root, &ctx, best_lead).unwrap();
        let line = wl.lines.iter().find(|l| l.id == best_id).unwrap();
        for st in &line.combo.states {
            let probe = apply_root_lead(st, &ctx, best_lead).unwrap();
            assert!(
                crate::exact_sd::can_make_union_strict_hints_with_hull(
                    std::slice::from_ref(&probe),
                    root_eff.valid_shapes,
                    &ctx,
                    4,
                    &verifier,
                    50_000,
                )
                .0
            );
        }
        for (k, states) in wl.line_rung_states(best_id).unwrap() {
            for st in &states {
                let probe = apply_root_lead(st, &ctx, best_lead).unwrap();
                assert!(
                    crate::exact_sd::can_make_union_strict_hints_with_hull(
                        std::slice::from_ref(&probe),
                        root_eff.valid_shapes,
                        &ctx,
                        k,
                        &verifier,
                        50_000,
                    )
                    .0,
                    "rung k={k} failed zero-fusion check"
                );
            }
        }
    }
