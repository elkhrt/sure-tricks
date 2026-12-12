#!/usr/bin/env python3
"""
Mine world-class championship PBN archives (Bermuda Bowl, Olympiad, European Champs,
USBC Trials, Vanderbilt, Spingold, Fall NABC, IOC Grand Prix, NEC Cup, Cavendish, Cap Gemini)
for boards where TWO tables:
  1. Reached the SAME contract from the SAME declarer side
  2. Had the SAME or substantially similar auction
  3. Achieved a DIFFERENT result (one MADE, the other WENT DOWN!)
  4. Played IDENTICALLY up to a crucial declarer/dummy decision point where
     Declarer A played Card X (and made) and Declarer B played Card Y != X (and went down)!

Outputs candidates to /Users/elkhrt/dev/sure-tricks/data/divergence_candidates.json
ready to be solved by the Rust exact single-dummy engine.
"""

import concurrent.futures
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path("/Users/elkhrt/dev/sure-tricks")
OUT_JSON = ROOT / "data/divergence_candidates.json"

SEATS = ["N", "E", "S", "W"]
RANKS = "23456789TJQKA"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}
SUITS = ["S", "H", "D", "C"]
SUIT_PRETTY = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}

WORLD_CLASS_DIRS = [
    "1996-10th_World_Bridge_Team_Olympiad",
    "1997-11th_Cap_Gemini_World_Top_Tournament",
    "1997-Cavendish_Invitational_Pairs_Tournament",
    "1997-European_Team_Championship",
    "1997-Generali_Euro_Team_Championships",
    "1997-Orbis_Bermuda_Bowl",
    "1997-Orbis_Venice_Cup",
    "1998-12th_Cap_Gemini_World_Top_Tournament",
    "1998-12th_Cap_Gemini_World_Top_Tournament-ANNOTATED",
    "1998-ACBL_Open_International_Team_Trials",
    "1998-CHICAGO_SUMMER_NA_Bridge_Championships_-_Spingold_Knockout_Teams",
    "1998-Cavendish_Invitational_Tournament",
    "1998-IOC_Grand_Prix",
    "1998-Spring_NABC_-_Reno",
    "1998-World_Bridge_Championships",
    "1999-13th_Cap_Gemini_World_Top_Tournament",
    "1999-ACBL_Open_International_Team_Trials",
    "1999-Cavendish_Invitational_Tournament",
    "1999-European_Team_Championships",
    "1999-IOC_Grand_Prix_-_Angelini_Group_Trophy",
    "2000-11th_World_Bridge_Team_Olympiad",
    "2000-3rd_IOC_Grand_Prix",
    "2000-74th_Fall_North_American_Bridge_Championships",
    "2000-ACBL_Open_International_Team_Trials",
    "2000-Cavendish_Invitational_Tournament",
    "2000-Orbis_Bermuda_Bowl",
    "2000-Orbis_Venice_Cup",
    "2001-11th_European_Open_Pairs_Championship",
    "2001-15th_Cap_Gemini_World_Top_Tournament",
    "2001-6th_NEC_Cup_Bridge_Festival",
    "2001-Cavendish_Invitational_Tournament",
    "2001-European_Team_Championships",
    "2001-Spring_NABC_-_74th_Vanderbilt_Cup_and_Open_Pairs",
    "2002-16th_Cap_Gemini_World_Top_Tournament",
    "comparisons",
]

EVENT_NICE_NAME = {
    "1996-10th_World_Bridge_Team_Olympiad": "World Olympiad 1996",
    "1997-11th_Cap_Gemini_World_Top_Tournament": "Cap Gemini 1997",
    "1997-Cavendish_Invitational_Pairs_Tournament": "Cavendish 1997",
    "1997-Orbis_Bermuda_Bowl": "Bermuda Bowl 1997",
    "1997-Orbis_Venice_Cup": "Venice Cup 1997",
    "1997-European_Team_Championship": "European Champs 1997",
    "1997-Generali_Euro_Team_Championships": "European Champs 1997",
    "1998-12th_Cap_Gemini_World_Top_Tournament": "Cap Gemini 1998",
    "1998-12th_Cap_Gemini_World_Top_Tournament-ANNOTATED": "Cap Gemini 1998",
    "1998-ACBL_Open_International_Team_Trials": "USBC Trials 1998",
    "1998-CHICAGO_SUMMER_NA_Bridge_Championships_-_Spingold_Knockout_Teams": "Spingold 1998",
    "1998-Cavendish_Invitational_Tournament": "Cavendish 1998",
    "1998-Spring_NABC_-_Reno": "Spring NABC 1998",
    "1998-World_Bridge_Championships": "World Championships 1998",
    "1998-IOC_Grand_Prix": "IOC Grand Prix 1998",
    "1999-13th_Cap_Gemini_World_Top_Tournament": "Cap Gemini 1999",
    "1999-ACBL_Open_International_Team_Trials": "USBC Trials 1999",
    "1999-Cavendish_Invitational_Tournament": "Cavendish 1999",
    "1999-European_Team_Championships": "European Champs 1999",
    "1999-IOC_Grand_Prix_-_Angelini_Group_Trophy": "IOC Grand Prix 1999",
    "2000-11th_World_Bridge_Team_Olympiad": "World Olympiad 2000",
    "2000-74th_Fall_North_American_Bridge_Championships": "Fall NABC 2000",
    "2000-ACBL_Open_International_Team_Trials": "USBC Trials 2000",
    "2000-Cavendish_Invitational_Tournament": "Cavendish 2000",
    "2000-Orbis_Bermuda_Bowl": "Bermuda Bowl 2000",
    "2000-Orbis_Venice_Cup": "Venice Cup 2000",
    "2000-3rd_IOC_Grand_Prix": "IOC Grand Prix 2000",
    "2001-11th_European_Open_Pairs_Championship": "European Open Pairs 2001",
    "2001-15th_Cap_Gemini_World_Top_Tournament": "Cap Gemini 2001",
    "2001-6th_NEC_Cup_Bridge_Festival": "NEC Cup 2001",
    "2001-Cavendish_Invitational_Tournament": "Cavendish 2001",
    "2001-European_Team_Championships": "European Champs 2001",
    "2001-Spring_NABC_-_74th_Vanderbilt_Cup_and_Open_Pairs": "Vanderbilt 2001",
    "2002-16th_Cap_Gemini_World_Top_Tournament": "Cap Gemini 2002",
    "comparisons": "Championship Match",
}


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "sure-tricks-curator/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("latin-1", errors="replace")


def parse_pbn_boards(text: str):
    boards = []
    tags = {}
    auction = []
    play = []
    section = None

    def flush():
        nonlocal tags, auction, play, section
        if tags.get("Deal") and tags.get("Contract") and tags.get("Declarer"):
            boards.append({"tags": tags, "auction": auction, "play": play})
        tags = {}
        auction = []
        play = []
        section = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        if line.startswith("["):
            m = re.match(r'^\[(\w+)\s+"(.*)"\]$', line)
            if m:
                k, v = m.group(1), m.group(2)
                if k == "Event" and tags:
                    flush()
                elif k == "Board" and "Board" in tags:
                    flush()
                tags[k] = v
                if k == "Auction":
                    section = "auction"
                elif k == "Play":
                    section = "play"
                else:
                    section = None
        elif section == "auction":
            clean = re.sub(r"\{[^}]*\}", "", line)
            clean = re.sub(r"=\d+=", "", clean)
            for tok in clean.split():
                if tok in ("*", "AP", "All"):
                    continue
                if tok.startswith("!") or tok.startswith("$"):
                    continue
                auction.append(tok)
        elif section == "play":
            if line.startswith("*"):
                section = None
                continue
            clean = re.sub(r"\{[^}]*\}", "", line).strip()
            if clean:
                toks = [t for t in clean.split() if not t.startswith("$")]
                if len(toks) == 4:
                    play.append(toks)
    flush()
    return boards


def parse_deal(deal_str: str):
    if ":" not in deal_str:
        return None
    first, rest = deal_str.split(":", 1)
    first = first.strip().upper()
    if first not in SEATS:
        return None
    parts = rest.strip().split()
    if len(parts) != 4:
        return None
    idx0 = SEATS.index(first)
    hands = {}
    for i, h in enumerate(parts):
        suits = h.strip().split(".")
        if len(suits) != 4:
            return None
        cards = set()
        for si, sstr in enumerate(suits):
            for ch in sstr.upper():
                if ch not in RANK_VAL:
                    return None
                cards.add(SUITS[si] + ch)
        if len(cards) != 13:
            return None
        hands[SEATS[(idx0 + i) % 4]] = {
            "pbn": ".".join("".join(sorted(s.upper(), key=lambda c: -RANK_VAL[c])) for s in suits),
            "cards": cards,
        }
    return hands


def trick_winner(plays, trump):
    """plays: list of (seat, card) of length 4. Returns winning seat."""
    led_suit = plays[0][1][0]
    best_seat, best_card = plays[0]
    for seat, card in plays[1:]:
        s, r = card[0], RANK_VAL[card[1]]
        bs, br = best_card[0], RANK_VAL[best_card[1]]
        if trump != "NT":
            if s == trump and bs != trump:
                best_seat, best_card = seat, card
            elif s == bs and r > br:
                best_seat, best_card = seat, card
        else:
            if s == led_suit and (bs != led_suit or r > br):
                best_seat, best_card = seat, card
    return best_seat


def simulate_pbn_play(play_rows, play_lead, hands, trump):
    """
    Convert PBN [Play] rows (fixed seat columns starting at play_lead) into
    chronological sequence of (seat, card), validating legality and card ownership.
    Returns list of (seat, card) or None if invalid/incomplete.
    """
    if play_lead not in SEATS or not play_rows:
        return None
    lead_idx = SEATS.index(play_lead)
    col_seats = [SEATS[(lead_idx + i) % 4] for i in range(4)]

    rem = {s: set(hands[s]["cards"]) for s in SEATS}
    cur_lead = play_lead
    seq = []

    for row in play_rows:
        if any(c == "-" or len(c) != 2 for c in row):
            break
        # Map seat -> card for this trick
        seat_card = {}
        for ci, c in enumerate(row):
            c = c.upper()
            if c[0] not in SUITS or c[1] not in RANK_VAL:
                return seq if len(seq) >= 4 else None
            seat_card[col_seats[ci]] = c
        # Walk trick in clockwise order from cur_lead
        l_idx = SEATS.index(cur_lead)
        trick_plays = []
        for offset in range(4):
            seat = SEATS[(l_idx + offset) % 4]
            card = seat_card[seat]
            if card not in rem[seat]:
                return seq if len(seq) >= 4 else None
            rem[seat].remove(card)
            trick_plays.append((seat, card))
            seq.append((seat, card))
        cur_lead = trick_winner(trick_plays, trump)
    return seq


def parse_contract(c_str: str):
    m = re.match(r"^([1-7])(NT|S|H|D|C)(X{0,2})$", c_str.strip().upper())
    if not m:
        return None
    level = int(m.group(1))
    trump = m.group(2)
    dbl = m.group(3)
    return level, trump, dbl


def rotate_seat(orig: str, declarer: str) -> str:
    d_idx = SEATS.index(declarer)
    o_idx = SEATS.index(orig)
    return SEATS[(o_idx + (2 - d_idx)) % 4]


def format_bid(b: str) -> str:
    b = b.strip()
    up = b.upper()
    if up in ("PASS", "P", "-"):
        return "Pass"
    if up == "X":
        return "X"
    if up == "XX":
        return "XX"
    m = re.match(r"^([1-7])(NT|N|S|H|D|C)$", up)
    if m:
        s = m.group(2)
        if s in ("N", "NT"):
            return f"{m.group(1)}NT"
        return f"{m.group(1)}{SUIT_PRETTY[s]}"
    return b


def normalize_auction(bids, dealer, declarer):
    """Return rotated dealer + cleaned bid list + opponent interference signature."""
    if dealer not in SEATS or not bids:
        return None
    rot_dealer = rotate_seat(dealer, declarer)
    cleaned = [format_bid(b) for b in bids]
    # Remove trailing passes? Keep full auction up to 3 trailing passes
    # Compute opponent suits bid (E or W after rotation)
    opp_bids = []
    d_idx = SEATS.index(rot_dealer)
    for i, b in enumerate(cleaned):
        seat = SEATS[(d_idx + i) % 4]
        if seat in ("E", "W") and b not in ("Pass", ""):
            opp_bids.append((seat, b))
    return rot_dealer, cleaned, opp_bids


def auction_similarity(a1, a2):
    """
    Score similarity between two rotated auctions (dealer, bids, opp_bids).
    Returns (is_similar, score, label).
    """
    if not a1 or not a2:
        return False, 0, "none"
    d1, b1, opp1 = a1
    d2, b2, opp2 = a2
    if b1 == b2:
        return True, 100, "identical"
    # Strip trailing Pass for comparison
    nb1 = [b for b in b1 if b != "Pass"]
    nb2 = [b for b in b2 if b != "Pass"]
    if nb1 == nb2:
        return True, 95, "identical"
    # Check opponent interference matches (both uncontested, or same opponent bid/suit)
    opp_suits1 = {re.sub(r"^[1-7]", "", b) for _, b in opp1}
    opp_suits2 = {re.sub(r"^[1-7]", "", b) for _, b in opp2}
    if opp_suits1 != opp_suits2:
        return False, 0, "different_interference"
    # Both have same interference (or both uncontested) -> check opening bid & length
    if nb1 and nb2 and nb1[0] == nb2[0]:
        return True, 80, "similar"
    # Both uncontested and similar opening level (e.g. 1NT vs 1C-1H-1NT)
    if not opp1 and not opp2:
        return True, 65, "similar_uncontested"
    return False, 0, "different"


def pretty_card(c: str) -> str:
    return f"{SUIT_PRETTY[c[0]]}{c[1]}"


def pretty_contract(level, trump, dbl):
    t = "NT" if trump == "NT" else SUIT_PRETTY[trump]
    return f"{level}{t}{dbl.lower()}"


def hand_skeleton(cards):
    """Exact remaining honors (>= 9) + exact 4-suit lengths — ignores inconsequential spot-card swaps (2 vs 3)."""
    honors = frozenset(c for c in cards if RANK_VAL[c[1]] >= RANK_VAL["9"])
    lens = tuple(sum(1 for c in cards if c[0] == s) for s in SUITS)
    return honors, lens


def position_snapshots(seq, hands, trump):
    """
    Walk a chronological sequence of (seat, card) plays and return a dict mapping
    the strategic position at every trick boundary (idx = 4, 8, 12, ...):
      (tricks_completed, ns_tricks, cur_lead, N_honors+lens, S_honors+lens, E_lens, W_lens) -> idx
    """
    rem = {s: set(hands[s]["cards"]) for s in SEATS}
    ns_tricks = 0
    snaps = {}
    for t in range(len(seq) // 4):
        trick = seq[t * 4 : (t + 1) * 4]
        for seat, card in trick:
            rem[seat].discard(card)
        w = trick_winner(trick, trump)
        if w in ("N", "S"):
            ns_tricks += 1
        idx = (t + 1) * 4
        if idx < len(seq):
            next_lead = seq[idx][0]
            n_sk = hand_skeleton(rem["N"])
            s_sk = hand_skeleton(rem["S"])
            e_lens = tuple(sum(1 for c in rem["E"] if c[0] == s) for s in SUITS)
            w_lens = tuple(sum(1 for c in rem["W"] if c[0] == s) for s in SUITS)
            sig = (t + 1, ns_tricks, next_lead, n_sk, s_sk, e_lens, w_lens)
            snaps[sig] = idx
    return snaps


def find_divergence(winner, loser, decl, trump):
    """
    Find the best declarer-side divergence point between winner and loser:
    1. Prefer an EXACT shared position at trick boundary t=4..9 (5..9 cards left),
       even if earlier tricks transposed or equivalent spots were played!
    2. Otherwise fall back to strict/spot-equivalent prefix divergence from Trick 1.
    Returns (div_idx_winner, div_idx_loser, match_kind) or None.
    """
    s1, s2 = winner["seq"], loser["seq"]
    dummy = SEATS[(SEATS.index(decl) + 2) % 4]

    # Method A: exact shared position at trick boundaries (same 4 hands, same trick count, same lead!)
    snaps1 = position_snapshots(s1, winner["hands"], trump)
    snaps2 = position_snapshots(s2, loser["hands"], trump)
    shared = []
    for sig, idx1 in snaps1.items():
        if sig in snaps2:
            idx2 = snaps2[sig]
            t_done = sig[0]
            cards_left = 13 - t_done
            if not (4 <= cards_left <= 10):
                continue
            # Check all 4 plays of this trick (lead, 2nd, 3rd, 4th hand!) for the first real declarer-side divergence
            for off in range(4):
                p1, p2 = idx1 + off, idx2 + off
                if p1 >= len(s1) or p2 >= len(s2):
                    break
                seat1, c1 = s1[p1]
                seat2, c2 = s2[p2]
                if seat1 != seat2:
                    break
                if c1 == c2:
                    continue
                if (
                    c1[0] == c2[0]
                    and RANK_VAL[c1[1]] < RANK_VAL["9"]
                    and RANK_VAL[c2[1]] < RANK_VAL["9"]
                ):
                    continue
                if seat1 in (decl, dummy):
                    shared.append((cards_left, p1, p2))
                break
    if shared:
        # Bias toward EARLY divergence (largest cards_left <= 11, i.e., earliest trick where declarers diverge!)
        shared.sort(key=lambda x: (-x[0], x[1]))
        _, idx1, idx2 = shared[0]
        return idx1, idx2, "exact_position"

    # Method B: prefix match from Trick 1 (allowing inconsequential spot-card diffs < 9)
    min_len = min(len(s1), len(s2))
    div_idx = 0
    while div_idx < min_len:
        seat1, c1 = s1[div_idx]
        seat2, c2 = s2[div_idx]
        if seat1 != seat2:
            break
        if c1 == c2:
            div_idx += 1
            continue
        if (
            c1[0] == c2[0]
            and RANK_VAL[c1[1]] < RANK_VAL["9"]
            and RANK_VAL[c2[1]] < RANK_VAL["9"]
            and (div_idx % 4 != 0)
        ):
            div_idx += 1
            continue
        break
    if 1 <= div_idx < min_len and div_idx <= 40:
        seat1, c1 = s1[div_idx]
        seat2, c2 = s2[div_idx]
        if seat1 == seat2 and seat1 in (decl, dummy) and c1 != c2:
            if not (
                c1[0] == c2[0]
                and RANK_VAL[c1[1]] < RANK_VAL["9"]
                and RANK_VAL[c2[1]] < RANK_VAL["9"]
            ):
                return div_idx, div_idx, "prefix"
    return None


def main():
    print("Listing ALL PBN files in ContractBridge/pbn-files...")
    tree = json.loads(fetch_text("https://api.github.com/repos/ContractBridge/pbn-files/git/trees/master?recursive=1"))
    skip_prefixes = ("1970-", "1980-", "1999-OKbridge", "1999-Fifth_Friday", "TheCommonGame")
    paths = [
        x["path"]
        for x in tree.get("tree", [])
        if x["path"].lower().endswith(".pbn")
        and not x["path"].split("/")[0].startswith(skip_prefixes)
    ]
    print(f"Found {len(paths)} championship PBN files. Downloading in parallel...")

    def load_file(path):
        url = "https://raw.githubusercontent.com/ContractBridge/pbn-files/master/" + urllib.parse.quote(path)
        try:
            txt = fetch_text(url)
            return path, parse_pbn_boards(txt)
        except Exception:
            return path, []

    all_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for path, boards in ex.map(load_file, paths):
            folder = path.split("/")[0]
            for b in boards:
                b["_path"] = path
                b["_folder"] = folder
                all_records.append(b)

    print(f"Parsed {len(all_records)} board records. Grouping by exact deal + contract + declarer...")

    # Group by (exact 4-hand deal fingerprint, contract_level, trump, declarer)
    groups = {}
    for b in all_records:
        tags = b["tags"]
        hands = parse_deal(tags.get("Deal", ""))
        if not hands:
            continue
        parsed_c = parse_contract(tags.get("Contract", ""))
        if not parsed_c:
            continue
        level, trump, dbl = parsed_c
        target = 6 + level
        if target < 7:
            continue
        decl = tags.get("Declarer", "").strip().upper()
        if decl not in SEATS:
            continue
        res_str = tags.get("Result", "").strip()
        if not res_str.isdigit():
            continue
        result = int(res_str)
        play_lead = tags.get("Play", "").strip().upper()
        if play_lead not in SEATS:
            continue
        seq = simulate_pbn_play(b["play"], play_lead, hands, trump)
        if not seq or len(seq) < 8:
            continue
        auc = normalize_auction(b["auction"], tags.get("Dealer", "").strip().upper(), decl)
        if not auc:
            continue

        fp = "|".join(hands[s]["pbn"] for s in SEATS)
        key = (b["_folder"], fp, level, trump, decl)
        groups.setdefault(key, []).append({
            "board": b,
            "hands": hands,
            "level": level,
            "trump": trump,
            "dbl": dbl,
            "target": target,
            "decl": decl,
            "result": result,
            "seq": seq,
            "auc": auc,
        })

    print(f"Formed {len(groups)} deal/contract groups. Searching for identical-prefix play divergences...")

    candidates = []
    seen_deal_fp = set()

    for key, recs in groups.items():
        if len(recs) < 2:
            continue
        folder, fp, level, trump, decl = key
        if fp in seen_deal_fp:
            continue

        best_pair = None
        best_pair_score = -1

        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                r1, r2 = recs[i], recs[j]
                if r1["result"] == r2["result"]:
                    continue
                winner, loser = (r1, r2) if r1["result"] > r2["result"] else (r2, r1)
                made_vs_down = (winner["result"] >= winner["target"]) and (loser["result"] < loser["target"])

                # Require same or substantially similar auction
                ok_auc, auc_score, auc_label = auction_similarity(winner["auc"], loser["auc"])
                if not ok_auc:
                    continue

                div = find_divergence(winner, loser, decl, trump)
                if not div:
                    continue
                div_idx, div_idx_loser, match_kind = div
                cards_left = 13 - (div_idx // 4)
                # For overtrick/undertrick swings (not made-vs-down), only keep crisp <=8-card endings
                if not made_vs_down and cards_left > 8:
                    continue
                # Overall, focus on <=11 cards left (Trick 3+) so we capture early divergences too!
                if cards_left > 11:
                    continue

                win_card = winner["seq"][div_idx][1]
                lose_card = loser["seq"][div_idx_loser][1]

                at_trick_start = (div_idx % 4 == 0)
                score = (
                    (40 if made_vs_down else 15)
                    + (35 if 5 <= cards_left <= 8 else 15 if cards_left == 9 else 5)
                    + (30 if auc_label == "identical" else 15 if auc_label == "similar" else 5)
                    + (25 if level >= 6 else 12 if target >= 9 else 4)
                    + (18 if at_trick_start else 8)
                    + (15 if match_kind == "exact_position" else 5)
                    + (winner["result"] - loser["result"]) * 5
                )
                if score > best_pair_score:
                    best_pair_score = score
                    best_pair = (winner, loser, div_idx, div_idx_loser, auc_label, auc_score, score, match_kind, made_vs_down)

        if not best_pair:
            continue

        seen_deal_fp.add(fp)
        winner, loser, div_idx, div_idx_loser, auc_label, auc_score, pair_score, match_kind, made_vs_down = best_pair

        # Rotate hands, players, played_cards, pins so declarer = South!
        hands = winner["hands"]
        dummy = SEATS[(SEATS.index(decl) + 2) % 4]
        north_pbn = hands[dummy]["pbn"]
        south_pbn = hands[decl]["pbn"]

        # Pinned East/West cards = cards already played by East/West before div_idx
        pinned_e = []
        pinned_w = []
        played_cards = []
        for seat, card in winner["seq"][:div_idx]:
            rot = rotate_seat(seat, decl)
            played_cards.append(card)
            if rot == "E":
                pinned_e.append(card)
            elif rot == "W":
                pinned_w.append(card)

        seat_to_tag = {"N": "North", "E": "East", "S": "South", "W": "West"}

        def get_players(rec):
            t = rec["board"]["tags"]
            out = {}
            for os in SEATS:
                rs = rotate_seat(os, decl)
                nm = t.get(seat_to_tag[os], "").strip()
                out[rs] = nm if nm and nm not in ("?", "-") else rs
            return out

        w_players = get_players(winner)
        l_players = get_players(loser)

        w_tags = winner["board"]["tags"]
        l_tags = loser["board"]["tags"]
        board_no = w_tags.get("Board", "?")
        event_nice = EVENT_NICE_NAME.get(folder, folder.replace("_", " "))
        # For overtrick/undertrick battles, target = winner's tricks achieved; for made-vs-down, target = contract target
        solve_target = winner["target"] if made_vs_down else winner["result"]
        contract_pretty = pretty_contract(winner["level"], winner["trump"], winner["dbl"])
        lead_rot = rotate_seat(w_tags.get("Play", "W").strip().upper(), decl)

        rot_dealer, auc_bids, _ = winner["auc"]
        l_rot_dealer, l_auc_bids, _ = loser["auc"]

        win_card = winner["seq"][div_idx][1]
        lose_card = loser["seq"][div_idx_loser][1]
        div_seat_rot = rotate_seat(winner["seq"][div_idx][0], decl)
        trick_no = (div_idx // 4) + 1

        candidates.append({
            "id": f"div-{folder[:18].lower()}-b{board_no}-{re.sub(r'[^a-z0-9]+', '', w_players['S'].lower())[:14]}",
            "event": event_nice,
            "folder": folder,
            "boardNo": board_no,
            "path": winner["board"]["_path"],
            "url": "https://github.com/ContractBridge/pbn-files/blob/master/" + winner["board"]["_path"],
            "contract": contract_pretty,
            "target": solve_target,
            "trump": winner["trump"],
            "isDoubled": bool(winner["dbl"]),
            "lead": lead_rot,
            "north": north_pbn,
            "south": south_pbn,
            "pinnedEast": sorted(set(pinned_e)),
            "pinnedWest": sorted(set(pinned_w)),
            "playedCards": played_cards,
            "divIdx": div_idx,
            "trickNo": trick_no,
            "cardsLeft": 13 - (div_idx // 4),
            "divSeat": div_seat_rot,
            "auction": {"dealer": rot_dealer, "bids": auc_bids},
            "otherAuction": {"dealer": l_rot_dealer, "bids": l_auc_bids},
            "auctionSimilarity": auc_label,
            "players": w_players,
            "otherPlayers": l_players,
            "winnerName": w_players["S"],
            "winnerPartner": w_players["N"],
            "winnerCard": win_card,
            "winnerCardPretty": pretty_card(win_card),
            "winnerResult": winner["result"],
            "loserName": l_players["S"],
            "loserPartner": l_players["N"],
            "loserCard": lose_card,
            "loserCardPretty": pretty_card(lose_card),
            "loserResult": loser["result"],
            "pairScore": pair_score,
        })

    candidates.sort(key=lambda c: (-c["pairScore"], c["cardsLeft"]))
    OUT_JSON.write_text(json.dumps(candidates, indent=2))
    print(f"\nFOUND {len(candidates)} world-class identical-prefix play-divergence deals!")
    print("Top 20 candidates:")
    for i, c in enumerate(candidates[:20], 1):
        print(
            f"  {i:2d}. [{c['event']} Bd {c['boardNo']}] {c['contract']:4s} T{c['trickNo']} ({c['cardsLeft']} left, auc={c['auctionSimilarity']}) "
            f"{c['winnerName']} played {c['winnerCardPretty']} ({c['winnerResult']}) vs "
            f"{c['loserName']} played {c['loserCardPretty']} ({c['loserResult']})"
        )


if __name__ == "__main__":
    main()
