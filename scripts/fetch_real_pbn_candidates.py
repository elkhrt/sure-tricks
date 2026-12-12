#!/usr/bin/env python3
"""
Scans ~120 real championship PBN files from ContractBridge/pbn-files on GitHub
(Bermuda Bowl 1997/2000, World Olympiad 1996/2000, Vanderbilt 2001, Spingold 1998,
Cap Gemini 1998-2002, Cavendish 1998-2001, European Championships, NEC Cup 2001).

Specifically targets EXCITING, HIGH-DRAMA real deals:
  - Captures full structured auction (dealer + bids) for the optional Auction viewer
  - Detects SWING BOARDS where the same contract was made at one table and defeated
    at the other (real declarer-play turning points!)
  - Extracts earlier, meatier decision points (Tricks 5-7, 6-8 tricks remaining)
  - Includes Helgemo's 2011 7S ONCE (with all 25 Michaels shapes — NOT exact shape!)
"""
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE_RAW = "https://raw.githubusercontent.com/ContractBridge/pbn-files/master/"
TREE_API = "https://api.github.com/repos/ContractBridge/pbn-files/git/trees/master?recursive=1"

TARGET_EVENTS = [
    ("2000-Orbis_Bermuda_Bowl/", "Bermuda Bowl 2000", 16),
    ("1997-Orbis_Bermuda_Bowl/", "Bermuda Bowl 1997", 16),
    ("2000-11th_World_Bridge_Team_Olympiad/", "World Olympiad 2000", 14),
    ("1996-10th_World_Bridge_Team_Olympiad/", "World Olympiad 1996", 12),
    ("2001-Spring_NABC_-_74th_Vanderbilt_Cup_and_Open_Pairs/", "Vanderbilt 2001", 12),
    ("1998-CHICAGO_SUMMER_NA_Bridge_Championships_-_Spingold_Knockout_Teams/", "Spingold 1998", 12),
    ("1998-12th_Cap_Gemini_World_Top_Tournament-ANNOTATED/", "Cap Gemini 1998", 10),
    ("2000-Cavendish_Invitational_Tournament/", "Cavendish 2000", 10),
    ("2001-6th_NEC_Cup_Bridge_Festival/", "NEC Cup 2001", 10),
    ("1999-European_Team_Championships/", "European Teams 1999", 10),
]

SEATS = ["N", "E", "S", "W"]
SUITS = ["S", "H", "D", "C"]
SUIT_SYM = {"S": "♠", "H": "♥", "D": "♦", "C": "♣", "NT": "NT"}
RANKS = "23456789TJQKA"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "sure-tricks-curator/2.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("latin-1", errors="replace")


def list_pbn_paths():
    data = json.loads(fetch_text(TREE_API))
    all_pbns = [x["path"] for x in data.get("tree", []) if x["path"].lower().endswith(".pbn")]
    selected = []
    for prefix, label, limit in TARGET_EVENTS:
        matches = [p for p in all_pbns if p.startswith(prefix)]
        matches.sort(key=lambda p: (0 if re.search(r"/(F|FF|SF|QF)", p, re.I) else 1, p))
        for p in matches[:limit]:
            selected.append((p, label))
    return selected


def parse_deal_tag(deal_str: str):
    if ":" not in deal_str:
        return None
    first_seat, rest = deal_str.split(":", 1)
    first_seat = first_seat.strip().upper()
    if first_seat not in SEATS:
        return None
    hands_raw = rest.strip().split()
    if len(hands_raw) != 4:
        return None
    start_idx = SEATS.index(first_seat)
    hands = {}
    all_cards = set()
    for i, h_str in enumerate(hands_raw):
        seat = SEATS[(start_idx + i) % 4]
        parts = h_str.split(".")
        if len(parts) != 4:
            return None
        cards = set()
        for s_idx, p in enumerate(parts):
            for ch in p.upper():
                if ch not in RANK_VAL:
                    return None
                c = f"{SUITS[s_idx]}{ch}"
                if c in all_cards:
                    return None
                all_cards.add(c)
                cards.add(c)
        if len(cards) != 13:
            return None
        hands[seat] = cards
    return hands if len(all_cards) == 52 else None


def cards_to_pbn(cards: set) -> str:
    by_suit = {s: [] for s in SUITS}
    for c in cards:
        by_suit[c[0]].append(c[1])
    parts = []
    for s in SUITS:
        by_suit[s].sort(key=lambda r: -RANK_VAL[r])
        parts.append("".join(by_suit[s]))
    return ".".join(parts)


def rotate_seat(seat: str, declarer: str) -> str:
    shift = (SEATS.index("S") - SEATS.index(declarer)) % 4
    return SEATS[(SEATS.index(seat) + shift) % 4]


def trick_winner(trick: list, trump: str) -> str:
    lead_suit = trick[0][1][0]
    best_seat, best_card = trick[0]
    for seat, card in trick[1:]:
        s_b, r_b = best_card[0], RANK_VAL[best_card[1]]
        s_c, r_c = card[0], RANK_VAL[card[1]]
        if trump != "NT":
            if s_c == trump and s_b != trump:
                best_seat, best_card = seat, card
            elif s_c == s_b and r_c > r_b:
                best_seat, best_card = seat, card
        else:
            if s_c == lead_suit and s_b == lead_suit and r_c > r_b:
                best_seat, best_card = seat, card
    return best_seat


def parse_contract(contract: str):
    m = re.match(r"^([1-7])(NT|N|S|H|D|C)(X{0,2})$", contract.strip().upper())
    if not m:
        return None
    level = int(m.group(1))
    denom = m.group(2)
    if denom == "N":
        denom = "NT"
    dbl = m.group(3)
    target = 6 + level
    pretty = f"{level}{SUIT_SYM[denom]}{dbl.lower()}"
    return level, denom, target, pretty, bool(dbl)


def is_game_or_slam(level: int, denom: str) -> bool:
    if level >= 6:
        return True
    if denom == "NT" and level >= 3:
        return True
    if denom in ("S", "H") and level >= 4:
        return True
    if denom in ("D", "C") and level >= 5:
        return True
    return False


def format_bid(tok: str) -> str:
    t = tok.upper()
    if t in ("PASS", "P", "-"):
        return "Pass"
    if t == "X":
        return "X"
    if t == "XX":
        return "XX"
    m = re.match(r"^([1-7])(NT|N|S|H|D|C)$", t)
    if m:
        d = "NT" if m.group(2) in ("N", "NT") else SUIT_SYM[m.group(2)]
        return f"{m.group(1)}{d}"
    return tok


def parse_pbn_file(text: str, rel_path: str, event_label: str):
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    prev_tags = {}
    raw_records = []

    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip() and not ln.strip().startswith("%")]
        if not lines:
            continue
        tags = {}
        play_lines = []
        auction_lines = []
        mode = None
        for ln in lines:
            if ln.startswith("[") and ln.endswith("]"):
                m = re.match(r'^\[(\w+)\s+"(.*)"\]$', ln)
                if m:
                    k, v = m.group(1), m.group(2)
                    if v == "#" and k in prev_tags:
                        v = prev_tags[k]
                    tags[k] = v
                    if k == "Play":
                        mode = "play"
                    elif k == "Auction":
                        mode = "auction"
                    else:
                        mode = None
            elif mode == "play":
                if ln.startswith("*"):
                    mode = None
                else:
                    play_lines.append(ln)
            elif mode == "auction":
                if ln.startswith("*"):
                    mode = None
                else:
                    auction_lines.append(ln)

        if not tags.get("Deal") or not tags.get("Declarer") or not tags.get("Contract"):
            continue
        prev_tags.update(tags)
        raw_records.append((tags, play_lines, auction_lines))

    # Detect swing boards: same board + same contract, made at one table and down at the other!
    board_outcomes = {}
    for tags, _, _ in raw_records:
        b = tags.get("Board", "")
        c = tags.get("Contract", "").upper()
        r = tags.get("Result", "")
        pc = parse_contract(c)
        if b and pc and r.isdigit():
            made = int(r) >= pc[2]
            board_outcomes.setdefault((b, pc[3]), set()).add(made)

    out = []
    for tags, play_lines, auction_lines in raw_records:
        decl = tags["Declarer"].strip().upper()
        if decl not in SEATS:
            continue
        parsed_c = parse_contract(tags["Contract"])
        if not parsed_c:
            continue
        level, trump, target, pretty_contract, is_doubled = parsed_c
        if not is_game_or_slam(level, trump):
            continue

        orig_hands = parse_deal_tag(tags["Deal"])
        if not orig_hands:
            continue

        hands = {rotate_seat(seat, decl): set(cards) for seat, cards in orig_hands.items()}
        play_col_start = tags.get("Play", "").strip().upper()
        if play_col_start not in SEATS:
            continue
        col_seats = [rotate_seat(SEATS[(SEATS.index(play_col_start) + i) % 4], decl) for i in range(4)]

        remaining = {s: set(hands[s]) for s in SEATS}
        leader = "W"
        played_chrono = []
        pinned_east = []
        pinned_west = []
        ns_tricks = 0
        decision_snapshots = []

        valid_play = True
        for t_idx, pline in enumerate(play_lines):
            pline_clean = re.sub(r"\{[^}]*\}", "", pline)
            tokens = [tok.upper() for tok in pline_clean.split() if tok and not tok.startswith("$")]
            if len(tokens) < 4:
                break
            tokens = tokens[:4]
            if any(tok == "-" or tok == "*" or len(tok) != 2 for tok in tokens):
                break
            seat_to_card = {col_seats[i]: tokens[i] for i in range(4)}
            order = [SEATS[(SEATS.index(leader) + i) % 4] for i in range(4)]

            # Snapshot at Tricks 6 or 7 (7 or 6 tricks left — meaty, non-trivial mid-hand decisions!)
            if t_idx in (5, 6, 7) and leader in ("N", "S"):
                decision_snapshots.append((
                    t_idx,
                    list(played_chrono),
                    list(pinned_east),
                    list(pinned_west),
                    leader,
                    ns_tricks,
                ))

            trick_pairs = []
            lead_suit = seat_to_card[order[0]][0]
            for s in order:
                c = seat_to_card[s]
                if c not in remaining[s]:
                    valid_play = False
                    break
                if c[0] != lead_suit and any(x[0] == lead_suit for x in remaining[s]):
                    valid_play = False
                    break
                remaining[s].remove(c)
                trick_pairs.append((s, c))
                played_chrono.append(c)
                if s == "E":
                    pinned_east.append(c)
                elif s == "W":
                    pinned_west.append(c)
            if not valid_play:
                break
            w = trick_winner(trick_pairs, trump)
            if w in ("N", "S"):
                ns_tricks += 1
            leader = w

        if not valid_play or not decision_snapshots:
            continue

        # Prefer Trick 6 (7 tricks remaining) for richer play, else Trick 7 (6 tricks remaining)
        chosen = None
        for pref in (6, 7, 5):
            for snap in decision_snapshots:
                if snap[0] == pref:
                    chosen = snap
                    break
            if chosen is not None:
                break
        if chosen is None:
            continue

        t_idx, played_cards, pe, pw, cur_leader, tricks_so_far = chosen
        tricks_left = 13 - t_idx
        need_from_here = target - tricks_so_far
        # Must need at least 2 tricks and lose at most tricks_left - 2 (avoids trivial 1-trick-left endings!)
        if need_from_here <= 1 or need_from_here > tricks_left:
            continue

        # Parse structured rotated auction (dealer rotated so South = Declarer)
        orig_dealer = tags.get("Auction", tags.get("Dealer", "N")).strip().upper()
        rot_dealer = rotate_seat(orig_dealer, decl) if orig_dealer in SEATS else "N"
        raw_bids = []
        for ln in auction_lines:
            cleaned = re.sub(r"\{[^}]*\}|=\d+=", " ", ln)
            for tok in cleaned.split():
                if tok.startswith("$") or tok in ("*", "AP"):
                    continue
                raw_bids.append(format_bid(tok))
        auction_obj = {"dealer": rot_dealer, "bids": raw_bids} if raw_bids else None

        decl_name = tags.get({"N": "North", "E": "East", "S": "South", "W": "West"}[decl], "Unknown")
        dummy_seat = SEATS[(SEATS.index(decl) + 2) % 4]
        dummy_name = tags.get({"N": "North", "E": "East", "S": "South", "W": "West"}[dummy_seat], "")
        event_name = tags.get("Event", event_label)
        site = tags.get("Site", "")
        date = tags.get("Date", "")
        board = tags.get("Board", "")
        actual_result = int(tags["Result"]) if tags.get("Result", "").isdigit() else None
        is_swing = len(board_outcomes.get((board, pretty_contract), set())) == 2

        opening_lead = played_cards[0] if played_cards else ""
        opening_lead_pretty = f"{SUIT_SYM.get(opening_lead[0], '')}{opening_lead[1]}" if len(opening_lead) == 2 else ""

        if level >= 6:
            cat = "Slams"
        elif is_swing:
            cat = "Match Swings"
        elif trump == "NT":
            cat = "3NT Contracts"
        elif trump in ("S", "H"):
            cat = "Major Games"
        else:
            cat = "Minor Games"

        author = f"{decl_name} ({dummy_name})" if dummy_name and dummy_name != decl_name else decl_name
        source_parts = [p for p in [event_name, f"Board {board}" if board else "", date[:4] if date else ""] if p]
        source = " · ".join(source_parts)
        url = f"https://github.com/ContractBridge/pbn-files/blob/master/{rel_path}"

        swing_tag = " [Match Swing: made at one table, down at the other!]" if is_swing else ""
        bidding_note = (
            f"{event_name}{f' ({site})' if site else ''}, Board {board}.{swing_tag} "
            f"Lead: {opening_lead_pretty}. Trick {t_idx + 1} ({cur_leader} on lead, {tricks_so_far} won, need {need_from_here}/{tricks_left})."
        )

        out.append({
            "id": f"real-{re.sub(r'[^a-z0-9]+', '-', (event_label + '-' + str(board) + '-' + decl_name).lower()).strip('-')}",
            "title": f"{pretty_contract} — {decl_name} ({event_label}, Bd {board})",
            "category": cat,
            "event": event_label,
            "difficulty": "World Class" if ("Bermuda" in event_label or "Olympiad" in event_label or "Cap Gemini" in event_label) else "Expert",
            "contract": pretty_contract,
            "target": target,
            "north": cards_to_pbn(hands["N"]),
            "south": cards_to_pbn(hands["S"]),
            "oppCards": "",
            "trump": trump,
            "lead": "W",
            "pinnedEast": sorted(set(pe)),
            "pinnedWest": sorted(set(pw)),
            "allowedEastShapes": None,
            "playedCards": played_cards,
            "auction": auction_obj,
            "isSwing": is_swing,
            "isDoubled": is_doubled,
            "actualResult": actual_result,
            "biddingNote": bidding_note,
            "concept": "",
            "attribution": {
                "author": author,
                "source": source,
                "url": url,
            },
        })
    return out


def main():
    pbn_list = list_pbn_paths()
    print(f"Downloading {len(pbn_list)} real championship PBN files...")

    def worker(item):
        rel_path, label = item
        try:
            txt = fetch_text(BASE_RAW + rel_path)
            return parse_pbn_file(txt, rel_path, label)
        except Exception as e:
            print(f"  skip {rel_path}: {e}")
            return []

    candidates = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(worker, pbn_list):
            candidates.extend(res)

    seen_deals = set()
    seen_ids = set()
    unique = []
    for d in candidates:
        key = (d["north"], d["south"], d["contract"])
        if key in seen_deals:
            continue
        seen_deals.add(key)
        base_id = d["id"]
        uid = base_id
        k = 2
        while uid in seen_ids:
            uid = f"{base_id}-{k}"
            k += 1
        d["id"] = uid
        seen_ids.add(uid)
        unique.append(d)

    # Include Helgemo 2011 7S ONCE (with all 25 Michaels shapes — NOT exact shape!)
    helgemo = {
        "id": "real-helgemo-2011-7s-michaels",
        "title": "7♠ — Geir Helgemo (2011 IBPA Hand of the Year)",
        "category": "Slams",
        "event": "2011 IBPA Hand of the Year",
        "difficulty": "World Class",
        "contract": "7♠",
        "target": 13,
        "north": "A9743.K8763.A6.7",
        "south": "KJT65.A.K7.A6543",
        "oppCards": "",
        "trump": "S",
        "lead": "W",
        "pinnedEast": ["CJ"],
        "pinnedWest": ["CK"],
        "allowedEastShapes": [
            [es, eh, ed, 13 - es - eh - ed]
            for es in range(4)
            for eh in range(3)
            for ed in range(10)
            if 0 <= 13 - es - eh - ed <= 7
            and (13 - es - eh - ed) >= 1
            and (7 - (13 - es - eh - ed)) >= 1
            and ((7 - (13 - es - eh - ed)) >= 5 or (9 - ed) >= 5)
        ],
        "playedCards": ["CK", "C7", "CJ", "CA"],
        "auction": {
            "dealer": "S",
            "bids": ["1♠", "2♠", "4♣", "Pass", "4NT", "Pass", "5NT", "Pass", "7♠", "Pass", "Pass", "Pass"],
        },
        "isSwing": True,
        "isDoubled": False,
        "actualResult": 13,
        "biddingNote": "West bid 2♠ Michaels (5+♥ & 5+ minor) and led ♣K; East played ♣J (all 25 Michaels shapes open).",
        "concept": "",
        "attribution": {
            "author": "Geir Helgemo (reported by Zia Mahmood)",
            "source": "The Guardian / IBPA Hand of the Year · 2011",
            "url": "https://www.theguardian.com/sport/2011/dec/28/bridge-hand-of-the-year",
        },
    }

    final_candidates = [helgemo] + unique
    os.makedirs("/Users/elkhrt/dev/sure-tricks/data", exist_ok=True)
    out_path = "/Users/elkhrt/dev/sure-tricks/data/real_candidates.json"
    with open(out_path, "w") as f:
        json.dump(final_candidates, f, indent=2)
    by_cat = {}
    swings = sum(1 for d in final_candidates if d.get("isSwing"))
    for d in final_candidates:
        by_cat[d["category"]] = by_cat.get(d["category"], 0) + 1
    print(f"Extracted {len(final_candidates)} unique real-play candidates ({swings} match swings!) -> {out_path}")
    print("By category:", by_cat)


if __name__ == "__main__":
    main()
