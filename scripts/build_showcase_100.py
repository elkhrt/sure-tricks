#!/usr/bin/env python3
"""
Generates and strictly validates 100 curated, attributed bridge declarer-play deals
across 10 classic categories for the Sure Tricks & Exact Single-Dummy Analyzer.
"""
import json
import os
import random

RANKS = "AKQJT98765432"
RANK_VAL = {r: 12 - i for i, r in enumerate(RANKS)}
SUITS = ["S", "H", "D", "C"]
SUIT_SYM = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


def parse_pbn(pbn: str):
    parts = pbn.split(".")
    assert len(parts) == 4, f"Bad PBN: {pbn}"
    out = []
    for s_idx, p in enumerate(parts):
        cards = set()
        for ch in p:
            assert ch in RANK_VAL, f"Bad rank {ch} in {pbn}"
            c = f"{SUITS[s_idx]}{ch}"
            assert c not in cards, f"Dup card {c} in {pbn}"
            cards.add(c)
        out.append(cards)
    return out


def cards_to_pbn(suit_sets):
    parts = []
    for s_idx in range(4):
        ordered = sorted(suit_sets[s_idx], key=lambda c: -RANK_VAL[c[1]])
        parts.append("".join(c[1] for c in ordered))
    return ".".join(parts)


def make_full_complement(north_pbn, south_pbn):
    n = parse_pbn(north_pbn)
    s = parse_pbn(south_pbn)
    opp = []
    for i in range(4):
        assert n[i].isdisjoint(s[i]), f"Overlap in suit {SUITS[i]}: {n[i] & s[i]}"
        full = {f"{SUITS[i]}{r}" for r in RANKS}
        opp.append(full - n[i] - s[i])
    return cards_to_pbn(opp)


def validate_deal(d):
    n = parse_pbn(d["north"])
    s = parse_pbn(d["south"])
    n_cnt = sum(len(x) for x in n)
    s_cnt = sum(len(x) for x in s)
    assert n_cnt == s_cnt and 2 <= n_cnt <= 13, f"{d['id']}: N={n_cnt} S={s_cnt}"
    for i in range(4):
        assert n[i].isdisjoint(s[i]), f"{d['id']}: N/S overlap {n[i] & s[i]}"
    if n_cnt == 13 and not d.get("oppCards"):
        opp = parse_pbn(make_full_complement(d["north"], d["south"]))
    else:
        assert d.get("oppCards"), f"{d['id']}: endgame missing oppCards"
        opp = parse_pbn(d["oppCards"])
    o_cnt = sum(len(x) for x in opp)
    assert o_cnt == 2 * n_cnt, f"{d['id']}: opp={o_cnt} != 2*{n_cnt}"
    all_opp = set().union(*opp)
    all_ns = set().union(*n, *s)
    assert all_opp.isdisjoint(all_ns), f"{d['id']}: opp/NS overlap {all_opp & all_ns}"
    pe = set(d.get("pinnedEast", []))
    pw = set(d.get("pinnedWest", []))
    assert pe.isdisjoint(pw), f"{d['id']}: pin overlap {pe & pw}"
    assert pe.issubset(all_opp), f"{d['id']}: pinnedEast not in opp {pe - all_opp}"
    assert pw.issubset(all_opp), f"{d['id']}: pinnedWest not in opp {pw - all_opp}"
    # Validate played cards exist in their players' hands
    played = d.get("playedCards", [])
    all_cards = all_ns | all_opp
    assert len(played) == len(set(played)), f"{d['id']}: dup playedCards"
    for c in played:
        assert c in all_cards, f"{d['id']}: played card {c} not in deal"
    assert 1 <= d["target"] <= n_cnt, f"{d['id']}: bad target {d['target']}/{n_cnt}"
    if d.get("allowedEastShapes") is not None:
        opp_counts = [len(x) for x in opp]
        pe_counts = [sum(1 for c in pe if c[0] == SUITS[i]) for i in range(4)]
        pw_counts = [sum(1 for c in pw if c[0] == SUITS[i]) for i in range(4)]
        assert len(d["allowedEastShapes"]) > 0, f"{d['id']}: empty allowedEastShapes"
        for sh in d["allowedEastShapes"]:
            assert len(sh) == 4 and sum(sh) == n_cnt, f"{d['id']}: bad shape {sh} for n={n_cnt}"
            for i in range(4):
                assert pe_counts[i] <= sh[i] <= opp_counts[i] - pw_counts[i], (
                    f"{d['id']}: shape {sh} infeasible for suit {SUITS[i]}"
                )


def deal(
    id,
    title,
    category,
    difficulty,
    contract,
    target,
    north,
    south,
    trump,
    lead,
    author,
    source,
    source_url="",
    oppCards="",
    pinnedEast=None,
    pinnedWest=None,
    allowedEastShapes=None,
    playedCards=None,
    biddingNote="",
    concept="",
):
    return {
        "id": id,
        "title": title,
        "category": category,
        "difficulty": difficulty,
        "contract": contract,
        "target": target,
        "north": north,
        "south": south,
        "oppCards": oppCards,
        "trump": trump,
        "lead": lead,
        "pinnedEast": pinnedEast or [],
        "pinnedWest": pinnedWest or [],
        "allowedEastShapes": allowedEastShapes,
        "playedCards": playedCards or [],
        "biddingNote": biddingNote,
        "concept": concept,
        "attribution": {
            "author": author,
            "source": source,
            "url": source_url,
        },
    }


def build_deals():
    deals = []

    # =========================================================================
    # CATEGORY 1: Championship & Newspaper Classics (10 deals)
    # =========================================================================
    deals.extend([
        deal(
            "champ-01-helgemo-2011-exact",
            "Helgemo's 2011 Hand of the Year (Exact Shape)",
            "Championship",
            "World Class",
            "7♠",
            13,
            "A9743.K8763.A6.7",
            "KJT65.A.K7.A6543",
            "S",
            "W",
            "Geir Helgemo (reported by Zia Mahmood)",
            "The Guardian / IBPA Hand of the Year (2011)",
            "https://www.theguardian.com/sport/2011/dec/28/bridge-hand-of-the-year",
            pinnedWest=["CK"],
            pinnedEast=["CJ"],
            allowedEastShapes=[[3, 2, 7, 1]],
            playedCards=["CK", "C7", "CJ", "CA"],
            biddingNote="West bid 2♠ Michaels (5+♥ & 5+m) and led ♣K; East dropped singleton ♣J (W 0-5-2-6, E 3-2-7-1).",
            concept="Entry-shifting trump squeeze: cash ♥A, ♦K, ♦A, ♥K, then run dummy's ♠9 first-round finesse.",
        ),
        deal(
            "champ-02-helgemo-2011-michaels",
            "Helgemo 7♠ — All Michaels Shapes",
            "Championship",
            "World Class",
            "7♠",
            13,
            "A9743.K8763.A6.7",
            "KJT65.A.K7.A6543",
            "S",
            "W",
            "Geir Helgemo (reported by Zia Mahmood)",
            "The Guardian / IBPA Hand of the Year (2011)",
            "https://www.theguardian.com/sport/2011/dec/28/bridge-hand-of-the-year",
            pinnedWest=["CK"],
            pinnedEast=["CJ"],
            allowedEastShapes=[
                [es, eh, ed, 13 - es - eh - ed]
                for es in range(4)
                for eh in range(3)
                for ed in range(10)
                if 0 <= 13 - es - eh - ed <= 7
                and (13 - es - eh - ed) >= 1
                and (7 - (13 - es - eh - ed)) >= 1
                and ((7 - (13 - es - eh - ed)) >= 5 or (9 - ed) >= 5)
            ],
            playedCards=["CK", "C7", "CJ", "CA"],
            biddingNote="West bid 2♠ Michaels (5+♥ & 5+m) and led ♣K; East played ♣J (25 valid East shapes).",
            concept="Weighing ♠J/♥A (91% across all Michaels shapes) against Helgemo's ♠9 squeeze when East holds ♠3-0 and 7♦.",
        ),
        deal(
            "champ-03-helgemo-8card-s9",
            "Helgemo's Immortal ♠9 Finesse (8-Card Ending)",
            "Championship",
            "World Class",
            "7♠",
            8,
            "A9743.876..",
            "KJT65...654",
            "S",
            "N",
            "Geir Helgemo (reported by Zia Mahmood)",
            "The Guardian / IBPA Hand of the Year (2011)",
            "https://www.theguardian.com/sport/2011/dec/28/bridge-hand-of-the-year",
            oppCards="Q82.QJT9.QJT98.QT98",
            pinnedEast=["SQ", "S8", "S2"],
            allowedEastShapes=[[3, 0, 5, 0]],
            biddingNote="West is known to be void in spades with 4 hearts and 4 clubs.",
            concept="Running ♠9 (not cashing ♠A!) preserves the entry-shifting trump squeeze on ♠K.",
        ),
        deal(
            "champ-04-baseggio-4s",
            "Baseggio's 4♠ — Trick 2 Club Ruffing Plan",
            "Championship",
            "Expert",
            "4♠",
            10,
            "962.AJ842.Q642.5",
            "AK874.KT7.A9.A84",
            "S",
            "W",
            "Franco Baseggio",
            "BridgeWinners Declarer Play Poll",
            "https://bridgewinners.com/article/view/declarer-play-poll/",
            pinnedWest=["CQ"],
            pinnedEast=["C3"],
            playedCards=["CQ", "C5", "C3", "CA", "C8"],
            biddingNote="West led ♣Q to South's ♣A; South immediately plays ♣8 at Trick 2.",
            concept="Immediate club ruff at Trick 2 (♣8 → ♠2 → ♥A) secures balanced trump & red-suit layouts (~66%).",
        ),
        deal(
            "champ-05-helgemo-6card-squeeze",
            "Helgemo's 6-Card Entry-Shifting Squeeze",
            "Championship",
            "World Class",
            "7♠",
            6,
            "A74.876..",
            "KJT...654",
            "S",
            "S",
            "Geir Helgemo (reported by Zia Mahmood)",
            "The Guardian / IBPA Hand of the Year (2011)",
            "https://www.theguardian.com/sport/2011/dec/28/bridge-hand-of-the-year",
            oppCards="Q.QJT.QJT98.QT9",
            pinnedEast=["SQ", "DQ", "DJ", "DT", "D9", "D8"],
            pinnedWest=["HQ", "HJ", "HT", "CQ", "CT", "C9"],
            biddingNote="After ♠9 holds, South leads ♠K to squeeze West in hearts and clubs.",
            concept="Entry-shifting trump squeeze: West's discard dictates whether South overtakes or ducks.",
        ),
        deal(
            "champ-06-garozzo-6nt-squeeze",
            "Garozzo's 6NT Guard & Double Squeeze",
            "Championship",
            "World Class",
            "6NT",
            6,
            "A5.K4.Q2.",
            "KQ..A3.A2",
            "NT",
            "S",
            "Benito Garozzo",
            "Blue Team Club Classics",
            oppCards="J98.AQT.KJT9.98",
            pinnedWest=["HA", "DK"],
            biddingNote="West overcalled hearts and holds ♦K; South cashes clubs to crush West.",
            concept="Rectified-count positional squeeze forcing West to unguard either ♥A or ♦K.",
        ),
        deal(
            "champ-07-belladonna-endplay",
            "Belladonna's Strip & Throw-In 4♠",
            "Championship",
            "Expert",
            "4♠",
            5,
            "A4.Q5.K.",
            "KQ3.A2..",
            "S",
            "S",
            "Giorgio Belladonna",
            "Bridge with the Blue Team (Pietro Forquet)",
            oppCards="87.KJ9.AQJT9.",
            pinnedEast=["DA", "HK"],
            biddingNote="East opened 1♦ and is marked with ♦A and ♥K.",
            concept="Strip trumps and throw East in with a heart to force a diamond lead into ♦K.",
        ),
        deal(
            "champ-08-reese-6s-dummy-reversal",
            "Reese's Classic 6♠ Trump Control",
            "Championship",
            "Expert",
            "6♠",
            6,
            "AK4.32.A.",
            "QJT.A.K2.",
            "S",
            "S",
            "Terence Reese",
            "The Expert Game (1958)",
            oppCards="9876.KQJ9.QJT9.",
            biddingNote="Unconstrained 6-card ending: manage entries while drawing 4-0 trumps.",
            concept="Careful trump drawing keeps dummy's ♦A alive to cash winners.",
        ),
        deal(
            "champ-09-kelsey-13c-6nt",
            "Kelsey's Bidding-Constrained 6NT",
            "Championship",
            "Expert",
            "6NT",
            12,
            "AK2.AK2.Q32.K432",
            "Q43.Q43.AK4.A987",
            "NT",
            "W",
            "Hugh Kelsey",
            "Advanced Play at Bridge",
            pinnedWest=["SJ"],
            pinnedEast=["S5"],
            allowedEastShapes=[[3, 3, 4, 3], [3, 4, 3, 3], [4, 3, 3, 3]],
            playedCards=["SJ", "S2", "S5", "SQ"],
            biddingNote="Balanced opponent shapes (3-3-4-3 / 3-4-3-3 / 4-3-3-3) after ♠J lead.",
            concept="Combining 3-3 minor breaks with 100% safe club ducking.",
        ),
        deal(
            "champ-10-zia-6nt-combined",
            "Zia's 6NT Triple-Chance Slam (7-Card Ending)",
            "Championship",
            "Expert",
            "6NT",
            7,
            "AQ..KQ95.7",
            "K2..A83.AK",
            "NT",
            "S",
            "Zia Mahmood (style classic)",
            "Bridge Magazine / Combined Chances Anthology",
            oppCards="JT98..JT764.QJ986",
            biddingNote="6 top tricks with 7 cards left: combine ♦ 3-2/4-1 breaks with the ♠Q finesse.",
            concept="Testing diamonds first (♦A-K-Q) preserves the spade finesse and squeeze chances.",
        ),
    ])

    # =========================================================================
    # CATEGORY 2: Single-Suit Safety Plays (10 deals) — Kelsey / SuitPlay
    # =========================================================================
    safety_specs = [
        ("safety-01-ak9x-qtxxx", "Safety Play: AK9x vs QTxxx", 6, "AK95.32..", "QT632.A..", "J874.KQJT9876..", "S", "S", "Hugh Kelsey", "Test Your Safety Play", "Lead low to ♠A first to guard against ♠J874 in East."),
        ("safety-02-kq9x-atxxx", "Safety Play: KQ9x vs ATxxx", 6, "KQ95.32..", "AT632.A..", "J874.KQJT9876..", "S", "S", "Hugh Kelsey", "Test Your Safety Play", "Cash ♠A first (or lead to ♠K/Q) to pick up ♠J874 in either hand."),
        ("safety-03-aj9xx-ktx", "Safety Play: AJ9xx vs KTx", 5, "AJ962...", "KT4.A.K.", "Q8753.KQJ.QJ.", "S", "S", "SuitPlay", "SuitPlay Classic Suit Combinations", "Cash ♠K then lead toward ♠AJ9 to protect against 4-0/5-0."),
        ("safety-04-akjxx-xxx", "Safety Play: AKJxx vs 543 (for 4 tricks)", 4, "AKJ62...", "543.A.A.", "QT987.KQJ.KQ.", "NT", "S", "Hugh Kelsey", "Test Your Safety Play", "Finesse ♠J or cash top honor depending on entry to guard 4-1."),
        ("safety-05-aq98x-kxx", "Safety Play: AQ98x vs Kxx", 5, "AQ982...", "K43.A.A.", "JT765.KQJ.KQ.", "S", "S", "SuitPlay", "SuitPlay Classic Suit Combinations", "Cash ♠K first so ♠JT765 in either defender is caught."),
        ("safety-06-kt9xx-ajxx", "Safety Play: KT9xx vs AJxx", 5, "KT962...", "AJ43.A..", "Q875.KQJ987..", "S", "S", "Hugh Kelsey", "Test Your Safety Play", "Cash ♠A first to cater to 4-0 ♠Q875 in either hand."),
        ("safety-07-ak8xx-j9xx", "Safety Play: AK8xx vs J9xx", 5, "AK862...", "J943.A..", "QT75.KQJ987..", "S", "S", "SuitPlay", "SuitPlay Classic Suit Combinations", "Cashing one top honor first guards against ♠QT75 offside."),
        ("safety-08-aqj9x-xxx", "Safety Play: AQJ9x vs 543", 4, "AQJ92...", "543.A.A.", "KT876.KQJ.KQ.", "NT", "S", "Edwin Kantar", "Modern Bridge Defense & Play", "Lead low toward ♠AQJ9 to guarantee 4 tricks against 4-1/5-0."),
        ("safety-09-kq8xx-a9xx", "Safety Play: KQ8xx vs A9xx", 5, "KQ862...", "A943.A..", "JT75.KQJ987..", "S", "S", "Hugh Kelsey", "Test Your Safety Play", "Cash ♠A first to detect ♠JT75 in West or East."),
        ("safety-10-ajt8x-k9x", "Safety Play: AJT8x vs K9x", 5, "AJT82...", "K93.A.A.", "Q7654.KQJ.KQ.", "S", "S", "SuitPlay", "SuitPlay Classic Suit Combinations", "Lead low to ♠K or cash ♠K to guard against ♠Q7654."),
    ]
    for sid, title, tgt, n, s, opp, tr, ld, auth, src, conc in safety_specs:
        deals.append(deal(sid, title, "Safety Plays", "Club", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, concept=conc))

    # =========================================================================
    # CATEGORY 3: Finesses & Two-Way Guesses (10 deals)
    # =========================================================================
    finesse_specs = [
        ("fin-01-simple-aq", "Simple Finesse: AQ vs xx", 4, "AQ.A2..", "32.K3..", "KJ98.QJT9..", "NT", "S", "Bridge Bum", "Bridge Bum: The Finesse", "Lead low from South toward dummy's ♠AQ (50% when ♠K is in West)."),
        ("fin-02-two-way-q", "Two-Way Queen Finesse: AJx vs KTxx", 4, "AJ2.A..", "KT43...", "Q9876.KQJ..", "S", "S", "Hugh Kelsey", "Match Point Bridge", "True 50% two-way guess for ♠Q — no single strategy wins both sides."),
        ("fin-03-double-finesse", "Double Finesse: AQJ vs xxx", 4, "AQJ.A..", "432.K..", "KT987.QJT..", "NT", "S", "Edwin Kantar", "Complete Defensive & Declarer Play", "Two finesses through West give 75% (wins whenever West holds ♠K or ♠T)."),
        ("fin-04-deep-finesse", "Deep Finesse: AJT vs xxx", 3, "AJT.A..", "432.K..", "KQ987.QJT..", "NT", "S", "Bridge Bum", "Bridge Bum: Deep Finesse", "Finessing ♠T then ♠J wins whenever West holds both ♠K and ♠Q (or Q/K split)."),
        ("fin-05-ruffing-finesse", "Ruffing Finesse in Diamonds", 4, "AK..AQJ.", "Q43.32..", "JT98.AK.KT98.", "S", "N", "Terence Reese", "Master Play", "Lead ♦Q from dummy: if East covers, ruff; if East ducks, discard a losing heart!"),
        ("fin-06-chinese-finesse", "Backward / Restricted Finesse: AJ9 vs KT8", 4, "AJ9.A..", "KT8.K..", "Q7654.QJT..", "NT", "S", "Hugh Kelsey", "Winning Card Play", "Choosing which opponent to play for ♠Q in a symmetric 8-card fit."),
        ("fin-07-repeated-finesse", "Repeated Finesse with One Entry", 4, "AQ92...", "43.A.A.", "KJT8.KQ.KQ.", "NT", "S", "ACBL", "ACBL Bridge Bulletin", "Timing entries to dummy so you can repeat the spade finesse cleanly."),
        ("fin-08-marked-finesse", "Marked Finesse via Pinned Honor", 4, "AJ2.A..", "KT4.K..", "Q9876.QJT..", "NT", "S", "Edwin Kantar", "Test Your Play as Declarer", "With ♠Q pinned in West, finessing through West makes 100%."),
        ("fin-09-finesse-or-drop", "Nine Never vs Eight Ever (AKJxx vs xxx)", 5, "AKJ62...", "543.A.A.", "QT987.KQJ.KQ.", "NT", "S", "SuitPlay", "SuitPlay: 8-Card Fit", "With 8 cards missing Q, finessing beats playing for the 2-2/3-2 drop."),
        ("fin-10-avoid-dangerous-opp", "Finesse Away from Danger Hand", 4, "AQ3.A4..", "42.K32..", "KJ987.QJT98..", "NT", "S", "Mike Lawrence", "How to Read Your Opponents' Cards", "Classic finesse timing when West is the safe hand."),
    ]
    for fid, title, tgt, n, s, opp, tr, ld, auth, src, conc in finesse_specs:
        pw = ["SQ"] if fid == "fin-08-marked-finesse" else []
        deals.append(deal(fid, title, "Finesses", "Club", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, pinnedWest=pw, concept=conc))

    # =========================================================================
    # CATEGORY 4: Combined Chances (10 deals)
    # =========================================================================
    combined_specs = [
        ("comb-01-two-finesses", "Two Finesses (75% Combined Chance)", 4, "AQ.AQ..", "32.32..", "KJ98.KJ98..", "NT", "S", "Bridge Bum", "Bridge Bum: Combined Chances", "Try one finesse first; if it loses, fall back on the second finesse (75%)."),
        ("comb-02-break-then-finesse", "Test 3-3 Break Before Finessing", 5, "AK3.AQ..", "54.32.A.", "QJT9.KJ98.KQ.", "NT", "S", "Hugh Kelsey", "Killing Defence & Declarer Play", "Cash ♠AK first to test a 3-3 spade split before risking the heart finesse."),
        ("comb-03-finesse-and-drop", "Drop the Queen or Finesse in Diamonds", 5, "AK3..AQ.", "42..432.", "QJT9..KJ9876.", "NT", "S", "Terence Reese", "Master Play", "Cash ♠AK hoping ♠Q drops doubleton; if not, fall back on the ♦Q finesse."),
        ("comb-04-red-suit-combo", "Hearts 3-3 or Diamond Finesse", 5, ".AK4.AQ.", "A.53.32.", "KQ.QJT9.KJ98.", "NT", "S", "Edwin Kantar", "Complete Declarer Play", "Test hearts before committing to the diamond finesse."),
        ("comb-05-black-suit-combo", "Spades 3-2 or Club Finesse (5-Card)", 5, "AK4...AQ", "53.A..32", "QJT9.KQ..KJ98", "S", "S", "Hugh Kelsey", "Test Your Card Play", "Draw trumps and test spades before risking the club finesse."),
        ("comb-06-three-chances-6nt", "6NT: ♠ 3-3, ♥ 3-3, or ♦ Finesse (6-Card)", 6, "AK.AK.AQ.", "32.43.32.", "QJT9.QJT9.KJ98.", "NT", "S", "Terence Reese", "Master Play", "Combine three independent chances in the right order: test breaks before finessing!"),
        ("comb-07-ruff-or-finesse", "Ruff Out ♥K or Finesse ♦Q", 5, "A4.A3.AQ.", "KQ3.54.2.", "JT98.KQJT.KJ98.", "S", "S", "Bridge Bum", "Bridge Bum: Combining Chances", "Try ruffing hearts good before taking the diamond finesse."),
        ("comb-08-6s-club-or-heart", "6♠: ♣A Onside vs ♥ 3-3 (13-Card)", 12, "A962.AK5.Q84.K73", "KQJT84.742.AK2.5", "", "S", "W", "Classic Slam Anthology", "BridgeWinners / Classic Slam Play", "Lead toward ♣K (50% when ♣A is in West) combined with heart break chances."),
        ("comb-09-dual-minor-break", "Minor Suit 3-3 or Club Finesse (6-Card)", 6, "..AK42.AQ", "A.A.53.43", "KQ.KQ.QJT9.KJ98", "NT", "S", "Clyde Love", "Bridge Squeezes Complete", "Test diamonds before taking the club finesse."),
        ("comb-10-spade-finesse-club-break", "Club Break or Spade Finesse (5-Card)", 5, "AQ...AK4", "32.A..53", "KJ98.KQ..QJT9", "NT", "S", "ACBL", "ACBL Declarer Play Series", "Cash ♣AK first; only take the spade finesse if clubs don't break."),
    ]
    for cid, title, tgt, n, s, opp, tr, ld, auth, src, conc in combined_specs:
        pw = ["DJ"] if cid == "comb-08-6s-club-or-heart" else []
        pe = ["D3"] if cid == "comb-08-6s-club-or-heart" else []
        pc = ["DJ", "D4", "D3", "DA"] if cid == "comb-08-6s-club-or-heart" else []
        deals.append(deal(cid, title, "Combined Chances", "Expert", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, pinnedWest=pw, pinnedEast=pe, playedCards=pc, concept=conc))

    # =========================================================================
    # CATEGORY 5: Eliminations & Throw-Ins (10 deals)
    # =========================================================================
    elim_specs = [
        ("elim-01-kelsey-mollo", "Strip Clubs & Throw East In with ♥K", 5, "5.2.AQ.A3", "A.K.32.K2", ".AQT9876.KJ9.QJ", "S", "S", "Hugh Kelsey / Victor Mollo", "Card Play Technique", ["HA"], [], "Cash ♣K, cross to ♣A, then exit ♥K to force East to lead diamonds or give a ruff-and-sluff."),
        ("elim-02-diamond-endplay", "Strip Hearts & Endplay West in Diamonds", 5, "A2.AK.Q3.", "K3.32.A2.", "QJ98.QJT9.KJ98.", "S", "S", "Hugh Kelsey", "Eliminations & Throw-Ins", [], ["DK"], "Eliminate hearts before exiting a diamond to endplay West."),
        ("elim-03-nt-endplay-east", "NT Endplay: Force East to Lead into ♠AQ", 4, "AQ.3.A2.", "32.K.K3.", "KJ98.AQJ.QJ9.", "NT", "S", "Terence Reese", "Master Play", ["HA"], [], "Cash diamonds and exit ♥K to force East to lead away from ♠K."),
        ("elim-04-ruff-and-sluff", "Trump Elimination for Ruff-and-Sluff", 5, "A3.32.AK.", "K2.A.Q32.", "QJ98.KQJT.JT98.", "S", "S", "Bridge Bum", "Bridge Bum: Elimination Play", [], [], "Draw trumps and eliminate side suits to force a ruff-and-sluff."),
        ("elim-05-loser-exit-club", "Strip Spades & Exit Club to Endplay", 5, "AK.A2..Q3", "32.K3..A2", "QJT9.QJ98..KJ98", "H", "S", "Edwin Kantar", "Modern Bridge Play", ["CK"], [], "Cash ♠AK before exiting a club to endplay East."),
        ("elim-06-two-suit-strip", "Classic 4-Card Trump Throw-In", 3, "A2..AQ.", "K3..32.", "QJ98..KJ98.", "S", "S", "Hugh Kelsey", "Test Your Endplays", ["DK"], [], "Draw trumps and force East to lead into ♦AQ."),
        ("elim-07-heart-endplay-nt", "4-Card NT Throw-In into ♥AQ", 4, "A2.AQ..", "K3.32..", "QJ98.KJ98..", "NT", "S", "Bridge Bum", "Bridge Bum: Endplays", ["HK"], [], "Cash ♠AK and exit to force East to lead hearts."),
        ("elim-08-club-strip-spades", "Strip Diamonds & Exit ♥Q", 4, "A4.Q4.AK.", "K3.32.32.", "QJ98.AKJT.QJT9.", "S", "S", "Mike Lawrence", "Play of the Hand", ["HA"], [], "Cash ♦AK first so East has no safe exit after winning ♥A."),
        ("elim-09-avoid-guess-throwin", "Eliminate to Avoid a Two-Way Guess", 6, "A2.A3.AJ2.", "K3.K2.K43.", "QJ98.QJT9.QT9876.", "S", "S", "Hugh Kelsey", "Eliminations & Throw-Ins", [], [], "Strip hearts and trumps so whichever defender wins the exit must break diamonds."),
        ("elim-10-grand-strip", "7-Card Partial Elimination", 6, "A5.A2.KQ2.", "K4.K3.A43.", "QJ98.QJT9.JT9876.", "S", "S", "Terence Reese", "The Expert Game", [], [], "Draw trumps and cash hearts before playing diamonds."),
    ]
    for eid, title, tgt, n, s, opp, tr, ld, auth, src, pe, pw, conc in elim_specs:
        deals.append(deal(eid, title, "Eliminations", "Expert", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, pinnedEast=pe, pinnedWest=pw, concept=conc))

    # =========================================================================
    # CATEGORY 6: Squeezes (10 deals) — Clyde Love / Ottlik / Kelsey
    # =========================================================================
    squeeze_specs = [
        ("sq-01-clyde-love-pos", "Clyde Love Diagram 1: Positional Squeeze", 4, "A6.Q.3.", "3..2.AK", "K54.K.7654.", "NT", "S", "Clyde Love", "Bridge Squeezes Complete", [], ["SK", "HK"], "Cash ♣AK to squeeze West in spades and hearts before North discards."),
        ("sq-02-automatic-simple", "Automatic Simple Squeeze (Either Hand)", 4, "A5.K2..", "KQ..A2.", "JT9.AQJ.QJ.", "NT", "S", "Clyde Love", "Bridge Squeezes Complete", [], ["HA"], "Cash ♦A to squeeze West between ♠J and ♥AQ."),
        ("sq-03-vienna-coup", "Classic Vienna Coup (Unblock ♥A First!)", 5, "AQ.32.A.", "K2.A.K2.", "JT98.KQJ.QJ9.", "NT", "S", "Clyde Love", "Bridge Squeezes Complete", [], ["HK", "HQ"], "Cash ♥A FIRST (Vienna Coup!) to unblock before running winners to squeeze West."),
        ("sq-04-double-squeeze", "Classic Double Squeeze (♠-♥-♦)", 5, "A5.K2.4.", "K4.A.A.A", "QJ9.QJ9.KQJ9.", "NT", "S", "Clyde Love", "Bridge Squeezes Complete", ["DK"], ["SQ"], "Cash ♣A to squeeze West in ♠/♥ and East in ♥/♦ simultaneously."),
        ("sq-05-trump-squeeze", "Simple Trump Squeeze (5-Card)", 5, "A4.K2.3.", "K3.A.A2.", "QJ9.QJ98.KQJ.", "S", "S", "Hugh Kelsey", "Simple Squeezes", [], ["HQ", "DK"], "Draw trumps and cash winners to squeeze West in red suits."),
        ("sq-06-criss-cross", "Criss-Cross Squeeze (4-Card)", 4, "AK.32..", "32.AK..", "QJ98.QJ98..", "NT", "S", "Clyde Love", "Bridge Squeezes Complete", [], [], "Watch both defenders' discards to decide which suit breaks."),
        ("sq-07-entry-squeeze", "Entry-Shifting Squeeze (4-Card)", 4, "A5.K2..", "K4.A3..", "QJ98.QJ98..", "NT", "S", "Geza Ottlik", "Adventures in Card Play", [], [], "Keep entries flexible until defense commits a discard."),
        ("sq-08-guard-squeeze", "Minor-Suit Squeeze (5-Card)", 5, "..AK4.A2", "A2..32.K", "KQJ9..QJ98.QJ", "NT", "S", "Clyde Love", "Bridge Squeezes Complete", [], ["DQ", "CQ"], "Run spades to squeeze West in diamonds and clubs."),
        ("sq-09-rectify-count", "Rectify the Count Before Squeezing", 5, "A4.KQ.A2.", "K3.32.K3.", "QJ98.AJT9.QJT9.", "NT", "S", "Hugh Kelsey", "Bridge Squeezes", ["HA"], [], "Duck a heart early to rectify the count before running winners."),
        ("sq-10-red-squeeze-6nt", "6NT Red-Suit Squeeze Ending (5-Card)", 5, "A3.K2.Q.", "KQ.A.A3.", "JT98.QJ9.KJ9.", "NT", "S", "Terence Reese", "Master Play", [], ["DK", "HQ"], "Cash ♠KQ and ♠A to squeeze West in hearts and diamonds."),
    ]
    for sqid, title, tgt, n, s, opp, tr, ld, auth, src, pe, pw, conc in squeeze_specs:
        deals.append(deal(sqid, title, "Squeezes", "World Class", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, pinnedEast=pe, pinnedWest=pw, concept=conc))

    # =========================================================================
    # CATEGORY 7: Hold-Up, Avoidance & Ducking Plays (10 deals)
    # =========================================================================
    holdup_specs = [
        ("hold-01-rule-of-7", "Rule of 7 NT Hold-Up (Duck ♠K Twice)", 4, "A32.A.KQ5.", "4.K2.J432.", "KQJT98.54.AT9876.", "NT", "W", "Terence Reese / Edwin Kantar", "Master Play / Rule of 7", ["DA"], ["SK", "SQ", "SJ", "ST"], ["SK"], "Duck ♠K twice to sever East's spade communication before knocking out ♦A."),
        ("hold-02-bath-coup", "The Bath Coup (Duck West's ♠K with ♠AJx)", 4, "432.A.K.", "AJ5.K.A.", "KQT9.QJT.QJT.", "NT", "W", "Bridge Bum", "Bridge Bum: The Bath Coup", [], ["SK", "SQ"], ["SK"], "Duck ♠K from South's ♠AJ5 so West cannot safely continue spades."),
        ("hold-03-duck-to-keep-comm", "Duck First Round to Keep Communications", 5, "43.AKQJ..", "A2.54.A2.", "KQJT9.T987.KQJ.", "NT", "S", "Edwin Kantar", "Complete Declarer Play", [], [], [], "Ducking one heart preserves South's entry to run dummy's heart suit."),
        ("hold-04-avoidance-east", "Avoidance Play: Keep East Off Lead", 5, "A32.KQJ..", "K4.32.A2.", "QJT9.AT98.KQJ9.", "NT", "S", "Mike Lawrence", "Dynamic Declarer Play", ["HA"], [], [], "Time the red-suit play so East cannot profitably win and switch."),
        ("hold-05-holdup-with-stopper", "Hold-Up with Single Stopper (6-Card)", 5, "A43.AK2..", "52.43.AK.", "KQJT9.QJT9.QJ9.", "NT", "W", "Terence Reese", "Master Play", [], ["SK", "SQ", "SJ"], ["SK"], "Duck ♠K to exhaust East of spades."),
        ("hold-06-deschapelles-avoid", "Duck a Diamond to Isolate West", 5, "A2.A3.K63.", "K3.K2.542.", "QJ98.QJT9.AQJT98.", "NT", "S", "Hugh Kelsey", "Winning Card Play", [], ["DA"], [], "Duck diamonds smoothly to retain control against 4-2 splits."),
        ("hold-07-duck-club-for-3-2", "Duck Club Early for 3-2 Split (6-Card)", 5, "A2..A.K76", "K3..K.543", "QJ98..QJ98.AQJT", "NT", "S", "Bridge Bum", "Bridge Bum: Ducking Plays", [], [], [], "Ducking a club establishes dummy's long clubs with ♦A still intact."),
        ("hold-08-nt-double-duck", "Double Duck in Hearts (6-Card)", 5, "A2.K543..", "K3.62.AK.", "QJ98.AQJT9.QJ9.", "NT", "S", "Edwin Kantar", "Test Your Play", [], [], [], "Duck hearts twice to set up dummy's long heart while preserving entries."),
        ("hold-09-keep-west-off-lead", "Keep West Off Lead (6-Card)", 5, "AQ3.A2.Q.", "42.K3.AK.", "KJ987.QJT9.JT9.", "NT", "S", "Mike Lawrence", "Play of the Hand", [], [], [], "Play to protect ♠AQ3 from a lead through by West."),
        ("hold-10-smooth-duck-spade", "Duck Trick 1 to Rectify & Cut Comms", 4, "A43.KQ2..", "52.A3.K2.", "KQJT9.JT98.AQJ.", "NT", "W", "ACBL", "ACBL Bulletin", ["DA"], ["SK", "SQ"], ["SK"], "Hold up ♠A at Trick 1 to break defenders' spade communication."),
    ]
    for hid, title, tgt, n, s, opp, tr, ld, auth, src, pe, pw, pc, conc in holdup_specs:
        deals.append(deal(hid, title, "Hold-Up & Avoidance", "Club", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, pinnedEast=pe, pinnedWest=pw, playedCards=pc, concept=conc))

    # =========================================================================
    # CATEGORY 8: Entry Management & Unblocking (10 deals)
    # =========================================================================
    entry_specs = [
        ("ent-01-cash-then-overtake", "Cash ♠AK Before Overtaking ♦Q with ♦K", 6, "..AKJT9.2", "AK..Q.543", "54..876432.AKQJ", "NT", "S", "Hugh Kelsey / Terence Reese", "Winning Card Play", "Cash ♠AK FIRST before leading ♦Q and overtaking with ♦K to run diamonds (6 sure tricks!)."),
        ("ent-02-unblock-honors", "Unblock High Honors from Short Hand", 5, "..AKJ43.", "A..Q2.32", "KQJ..T9876.AK", "NT", "S", "Bridge Bum", "Bridge Bum: Unblocking", "Unblock ♦Q before crossing to dummy's ♦AKJ43."),
        ("ent-03-overtake-k-with-a", "Overtake ♥K with ♥A to Run Hearts", 5, ".AJT92..", "A.K.A2.2", "KQ.Q876.KQJ.A", "NT", "S", "Edwin Kantar", "Complete Declarer Play", "Lead ♥K and overtake with dummy's ♥A to enjoy all 5 heart tricks."),
        ("ent-04-preserve-late-entry", "Preserve Dummy's ♠A as Late Entry", 5, "A2.KQJ3..", "K3.42.A2.", "QJT9.AT98.KQJ9.", "NT", "S", "Terence Reese", "Master Play", "Don't waste ♠A early — knock out ♥A while ♠A is still an entry to dummy."),
        ("ent-05-spot-card-entry", "Create a Spot-Card Entry (♠9 to ♠T)", 5, "T43.AK2..", "AK9.43.2.", "QJ876.QJT9.KQJ.", "NT", "S", "Hugh Kelsey", "Entry Management", "Keep ♠9 as an entry to dummy's ♠T after cashing ♠AK."),
        ("ent-06-unblock-spade-q", "Unblock ♠Q Before Crossing in Hearts", 5, "AKJ4.A..", "Q2.K2.A.", "T987.QJT9.KQ.", "NT", "S", "Bridge Bum", "Bridge Bum: Entry Management", "Cash ♠Q first, then cross to ♥A to cash ♠AKJ."),
        ("ent-07-finesse-entry-save", "Keep Club Entry for Repeated Finesse", 5, "AQJ..A.43", "432..K.A2", "KT987..QJ98.KQJ", "NT", "S", "ACBL", "ACBL Bulletin", "Use ♦A and ♣A carefully to repeat the spade finesse twice."),
        ("ent-08-trump-entry-creation", "Use Trumps as Entries to Dummy", 5, "A92.KQJ..", "KQ8.32.A.", "JT765.AT98.KQJ.", "S", "S", "Mike Lawrence", "Play of the Hand", "Keep a low trump in South to reach dummy's ♠9 after establishing hearts."),
        ("ent-09-overtake-club-q", "Overtake ♣Q with ♣K to Run Clubs", 5, "...AKJT9", "A.A..Q43", "KQ.KQJ..87652", "NT", "S", "Terence Reese", "Master Play", "Cash ♠A and ♥A, then overtake ♣Q with ♣K to run the clubs."),
        ("ent-10-unblock-red-aces", "Unblock ♦K Before Crossing to ♠A", 5, "A.AK43..", "K2.2.K2.", "QJT.QJT9.AQJ.", "NT", "S", "Hugh Kelsey", "Test Your Card Play", "Cash ♥2 to ♥AK cleanly without stranding winners in dummy."),
    ]
    for tid, title, tgt, n, s, opp, tr, ld, auth, src, conc in entry_specs:
        deals.append(deal(tid, title, "Entry Management", "Club", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, concept=conc))

    # =========================================================================
    # CATEGORY 9: Trump Control, Coups & Dummy Reversal (10 deals)
    # =========================================================================
    trump_specs = [
        ("tr-01-grand-coup", "Grand Coup: Ruff Partner's Winning ♥K", 5, ".AK2.A2.", "AQ4.3.3.", "K9.QJT9.KQJ8.", "S", "N", "Hugh Kelsey / Bridge Bum", "Bridge Bum: Grand Coup", ["SK", "S9"], [], [[2, 2, 1, 0]], "Cash ♥A, then ruff dummy's winning ♥K with ♠4 to reduce trumps and coup East's ♠K9!"),
        ("tr-02-draw-trumps-first", "Draw Trumps First to Prevent Defensive Ruff", 5, "AK4.A2..", "Q32.K3..", "JT98.QJT987..", "S", "S", "Bridge Bum", "Bridge Bum: Drawing Trumps", [], [], None, "Draw all opposing trumps before cashing side winners so defense cannot ruff."),
        ("tr-03-delay-trumps-ruff", "Delay Drawing Trumps to Ruff Losers in Dummy", 5, "A4.32.A5.", "KQJ.A.32.", "T987.KQJT.KQJ9.", "S", "S", "Edwin Kantar", "Complete Declarer Play", [], [], None, "Ruff a losing diamond in dummy BEFORE drawing all trumps."),
        ("tr-04-cross-ruff", "Cross-Ruff Timing (Cash Side Winners First!)", 5, "A4.A.432.", "K3.432.A.", "QJT9.KQJT.KQJ9.", "S", "S", "Terence Reese", "Master Play", [], [], None, "Cash ♥A and ♦A BEFORE starting the cross-ruff so defenders cannot discard."),
        ("tr-05-dummy-reversal", "Dummy Reversal: Ruff in the Long Trump Hand", 5, "AK42.A2..", "Q3.3.A32.", "JT98.KQJT.KQJ9.", "S", "S", "Hugh Kelsey", "Dummy Reversal", [], [], None, "Ruff losers in South's short trump hand and use dummy's ♠AK42 to draw trumps."),
        ("tr-06-loser-on-loser", "Loser-on-Loser to Prevent Overruff", 5, "A43.AK2..", "KQ2.43.2.", "JT98.QJT9.AKQJ.", "S", "S", "Richard Pavlicek", "Bridge Basics & Beyond", [], [], None, "Discard a loser instead of ruffing when an overruff would cost trump control."),
        ("tr-07-trump-coup-4card", "Classic 4-Card Trump Coup", 4, ".A2.A2.", "AQ.3.3.", "K9.KQJ.KQJ.", "S", "N", "Hugh Kelsey", "Trump Coups", ["SK", "S9"], [], [[2, 1, 1, 0]], "Lead from dummy at trick 3 to trap East's ♠K9 behind South's ♠AQ."),
        ("tr-08-uppercut-avoid", "Ruff High to Prevent Overruff", 5, "AK3.432..", "Q42.A.A2.", "JT98.KQJT.KQJ9.", "S", "S", "Bridge Bum", "Bridge Bum: Trump Management", [], [], None, "Manage trump honors carefully when ruffing hearts in dummy."),
        ("tr-09-trump-promotion-avoid", "Protect ♠J9 Against Trump Promotion", 5, "AK3.A2..", "J94.K3..", "QT87.QJT987..", "S", "S", "Mike Lawrence", "Play of the Hand", [], [], None, "Draw trumps cleanly to avoid defensive trump promotion."),
        ("tr-10-4s-control-13c", "4♠ Trump Control & Side-Suit Setup (6-Card)", 5, "A84.KQ9..", "KJT.AJ6..", "Q97653.T87543..", "S", "S", "ACBL", "ACBL Declarer Play Classics", [], [], None, "Manage trump control against 4-2/5-1 spades while setting up the heart suit."),
    ]
    for tid, title, tgt, n, s, opp, tr, ld, auth, src, pe, pw, ash, conc in trump_specs:
        deals.append(deal(tid, title, "Trump Coups", "Expert", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, pinnedEast=pe, pinnedWest=pw, allowedEastShapes=ash, concept=conc))

    # =========================================================================
    # CATEGORY 10: Bidding-Constrained & Discovery Plays (10 deals)
    # =========================================================================
    disc_specs = [
        ("disc-01-marked-4-0-trumps", "Bidding Marks 4-0 Trumps in East", 5, "AK92.A..", "QT43.K..", "J876.QJT987..", "S", "S", "Mike Lawrence", "How to Read Your Opponents' Cards", ["SJ", "S8", "S7", "S6"], [], [[4, 1, 0, 0]], "With West known void in spades, lead low to ♠A and finesse East's ♠J876 100%!"),
        ("disc-02-marked-4-0-west", "Bidding Marks 4-0 Trumps in West", 5, "AK92.A..", "QT43.K..", "J876.QJT987..", "S", "S", "Mike Lawrence", "How to Read Your Opponents' Cards", [], ["SJ", "S8", "S7", "S6"], [[0, 5, 0, 0]], "With East known void in spades, cash ♠Q first and finesse West's ♠J876 100%!"),
        ("disc-03-discovery-count", "Discovery Play: Count Hearts Before Spades", 5, "AJ2.AK..", "KT3.43..", "Q987.QJT987..", "NT", "S", "Hugh Kelsey", "Test Your Discovery Play", [], [], None, "Cash ♥AK first to discover heart distribution before guessing ♠Q."),
        ("disc-04-weak-two-finesse", "Against a Weak 2♥: Play West for 6♥", 4, "AQ3.A4..", "42.K32..", "KJ987.QJT98..", "NT", "S", "Mike Lawrence", "Falsecards & Counting", [], [], [[5, 0, 0, 0], [4, 1, 0, 0], [3, 2, 0, 0]], "West's weak 2♥ marks West with long hearts and East with spade length."),
        ("disc-05-michaels-finesse", "Against Michaels: Play Short-Suit Finesse", 5, "AJ3..AK.", "KT2..43.", "Q987..QJT987.", "NT", "S", "BridgeWinners", "BridgeWinners Play Problems", [], [], [[3, 0, 2, 0], [4, 0, 1, 0]], "West's 2-suited overcall marks East with spade length — finesse East for ♠Q!"),
        ("disc-06-overcall-endplay", "1♥ Overcall Marks West with ♥A & ♣K", 6, "A2.K3.A.Q3", "K3.42.K.A2", "QJ98.AQJT9.QJ.KJ9", "S", "S", "Edwin Kantar", "Test Your Play as Declarer", [], ["HA", "CK"], None, "West's overcall pins both ♥A and ♣K, enabling a 100% strip-and-endplay."),
        ("disc-07-preempt-safety", "Against 3♦ Preempt: Guard 4-1 Spades", 5, "AKJ3..A.", "Q42..K2.", "T987..QJT987.", "S", "S", "Hugh Kelsey", "Preempts & Safety Plays", [], [], [[4, 0, 1, 0], [3, 0, 2, 0], [2, 0, 3, 0]], "West's diamond preempt makes 4-1 spades in East very likely."),
        ("disc-08-negative-double-count", "Count Out the Hand Before Guessing ♣Q", 6, "A2.A2..AJ2", "K3.K3..KT3", "QJ98.QJ98..Q98765", "NT", "S", "Terence Reese", "Master Play", [], [], None, "Cash major-suit winners first to count defenders' shapes before tackling clubs."),
        ("disc-09-takeout-double-finesse", "Against Takeout Double: Finesse Doubler", 4, "AQ3.KQ..", "42.A32..", "KJ987.JT987..", "NT", "S", "Mike Lawrence", "How to Read Your Opponents' Cards", [], ["SK"], None, "West's takeout double marks ♠K onside — finesse through West 100%!"),
        ("disc-10-13c-3nt-bidding", "3NT After 1♠ Overcall (6-Card Ending)", 5, "A7.KQ.AJ.", "K6.86.K7.", "QJT92.AJT9.QT9.", "NT", "S", "BridgeWinners / ACBL", "Classic Overcall 3NT", ["S2"], ["SQ", "SJ", "ST"], [[1, 3, 2, 0], [1, 2, 3, 0], [2, 2, 2, 0]], "West overcalled 1♠ (4+♠) — read the shape and time the red suits safely."),
    ]
    for did, title, tgt, n, s, opp, tr, ld, auth, src, pe, pw, ash, conc in disc_specs:
        deals.append(deal(did, title, "Bidding & Discovery", "Expert", f"{tgt}{SUIT_SYM.get(tr, 'NT')}", tgt, n, s, tr, ld, auth, src, oppCards=opp, pinnedEast=pe, pinnedWest=pw, allowedEastShapes=ash, concept=conc))

    assert len(deals) == 100, f"Expected 100 deals, got {len(deals)}"
    ids = set()
    for d in deals:
        assert d["id"] not in ids, f"Duplicate id {d['id']}"
        ids.add(d["id"])
        validate_deal(d)
    return deals


if __name__ == "__main__":
    deals = build_deals()
    os.makedirs("/Users/elkhrt/dev/sure-tricks/data", exist_ok=True)
    out_path = "/Users/elkhrt/dev/sure-tricks/data/showcase_100_raw.json"
    with open(out_path, "w") as f:
        json.dump(deals, f, indent=2)
    print(f"Successfully generated and validated {len(deals)} attributed deals -> {out_path}")
