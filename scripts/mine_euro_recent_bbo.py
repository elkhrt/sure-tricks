#!/usr/bin/env python3
"""
Mine real, recent (2016-2025) European Team Championships (Budapest 2016,
Ostend 2018, Madeira 2022, Herning 2024), European Winter Games (2016, 2018, 2023),
European Champions' Cup (2016, 2021, 2022, 2025), Cavendish Monaco (2017, 2019),
and European Open Championships (2017, 2019, 2023, 2025) from BBO Vugraph LIN archives.

Outputs up to 150 validated, deduplicated divergence candidates in the exact schema
of data/divergence_candidates.json to:
  /Users/elkhrt/dev/sure-tricks/data/mined_euro_recent.json
"""

import concurrent.futures
import html
import json
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/Users/elkhrt/dev/sure-tricks")
OUT_JSON = ROOT / "data/mined_euro_recent.json"

SEATS = ["N", "E", "S", "W"]
RANKS = "23456789TJQKA"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}
SUITS = ["S", "H", "D", "C"]
SUIT_PRETTY = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}
ALL_52 = {s + r for s in SUITS for r in RANKS}

# LIN md| dealer digit -> seat
LIN_DEALER = {"1": "S", "2": "W", "3": "N", "4": "E"}

# Target BBO archive queries & event matching rules
# Each entry: (search_query, regex_on_event_name, canonical_event_name, folder_slug, max_matches)
EVENT_SOURCES = [
    # European Team Championships (2016, 2018, 2022, 2024)
    ("2024-06", r"2024ENTC-Herning", "European Team Champs Herning 2024", "2024-European_Team_Championships_Herning", 64),
    ("2024-07", r"2024ENTC-Herning", "European Team Champs Herning 2024", "2024-European_Team_Championships_Herning", 56),
    ("2022-06", r"2022EBTC", "European Team Champs Madeira 2022", "2022-European_Team_Championships_Madeira", 92),
    ("2018-06", r"2018EBTC", "European Team Champs Ostend 2018", "2018-European_Team_Championships_Ostend", 80),
    ("2016-06", r"2016EBTC", "European Team Champs Budapest 2016", "2016-European_Team_Championships_Budapest", 80),
    # European Winter Games (2016, 2018, 2023)
    ("2016-02", r"2016EWG", "European Winter Games 2016", "2016-European_Winter_Games_Monaco", 60),
    ("2018-02", r"2018EWG", "European Winter Games 2018", "2018-European_Winter_Games_Monaco", 60),
    ("2023EWG", r"2023EWG", "European Winter Games 2023", "2023-European_Winter_Games_Prague", 40),
    # European Champions' Cup (2016, 2021, 2022, 2025)
    ("2016-11", r"2016ECC", "European Champions' Cup 2016", "2016-European_Champions_Cup_Zagreb", 48),
    ("2021-11", r"19th ECC 2021", "European Champions' Cup 2021", "2021-European_Champions_Cup", 32),
    ("2022-11", r"European Champions", "European Champions' Cup 2022", "2022-European_Champions_Cup", 32),
    ("2025ECC-Jurmala", r"2025ECC-Jurmala", "European Champions' Cup 2025", "2025-European_Champions_Cup_Jurmala", 32),
    # Cavendish Monaco (2017, 2019)
    ("Cavendish 2017", r"2017 Cavendish", "Cavendish Monaco 2017", "2017-Cavendish_Monaco", 48),
    ("2019-02", r"2019Cavendish", "Cavendish Monaco 2019", "2019-Cavendish_Monaco", 48),
    # European Open Championships (2017, 2019, 2023, 2025)
    ("2025-06", r"2025EOC-Poznan", "European Open Champs Poznan 2025", "2025-European_Open_Championships_Poznan", 64),
    ("2023-06", r"2023EOC", "European Open Champs Strasbourg 2023", "2023-European_Open_Championships_Strasbourg", 64),
    ("2019-06", r"2019EOC", "European Open Champs Istanbul 2019", "2019-European_Open_Championships_Istanbul", 64),
    ("2017-06", r"2017EOC", "European Open Champs Montecatini 2017", "2017-European_Open_Championships_Montecatini", 56),
]


def fetch_post(url: str, data: dict, timeout: int = 25) -> str:
    encoded = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(
        url, data=encoded, headers={"User-Agent": "Mozilla/5.0 (compatible; sure-tricks-miner/1.0)"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("latin-1", errors="replace")


def fetch_get(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (compatible; sure-tricks-miner/1.0)"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("latin-1", errors="replace")


def query_bbo_matches():
    """Query BBO Vugraph Archives for all target events gently (avoiding rate limits), deduplicating by match ID."""
    import time
    by_id = {}

    def run_query(spec):
        q, pattern, event_name, folder, max_m = spec
        body = None
        for attempt in range(3):
            try:
                body = fetch_post(
                    "https://www.bridgebase.com/vugraph_archives/vugraph_archives.php?v3b=",
                    {"command": "search", "searchstring": q},
                    timeout=40,
                )
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  [WARN] Query {q!r} failed after 3 attempts: {e}")
                    return []
                time.sleep(1.5 * (attempt + 1))
        rows = re.findall(
            r'vugraph_linfetch\.php\?id=(\d+)">Download</a></td>\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>',
            body,
        )
        rx = re.compile(pattern, re.IGNORECASE)
        matched = []
        for mid, dt, ev, seg in rows:
            ev_clean = html.unescape(ev.strip())
            seg_clean = html.unescape(seg.strip())
            if rx.search(ev_clean):
                matched.append({
                    "id": mid,
                    "date": dt.strip(),
                    "raw_event": ev_clean,
                    "segment": seg_clean,
                    "event": event_name,
                    "folder": folder,
                })
        return matched[:max_m]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(run_query, EVENT_SOURCES):
            for m in res:
                if m["id"] not in by_id:
                    by_id[m["id"]] = m

    matches = list(by_id.values())
    print(f"Discovered {len(matches)} BBO vugraph matches across target 2016-2025 events:")
    for ev, cnt in Counter(m["event"] for m in matches).most_common():
        print(f"  - {ev}: {cnt} matches")
    return matches


def clean_player_name(raw: str) -> str:
    s = raw.strip().strip("_").strip()
    s = re.sub(r"\s+", " ", s)
    if not s or s.upper() in ("?", "-", "N", "S", "E", "W", "NORTH", "SOUTH", "EAST", "WEST", "TBA", "UNKNOWN"):
        return ""
    # If ALL CAPS (common in BBO vugraph), convert to clean Title Case
    if s.isupper() and len(s) >= 2:
        # Preserve initials like "A. MADALA" or "M. DI FRANC"
        parts = []
        for tok in s.split(" "):
            if "-" in tok:
                parts.append("-".join(p.capitalize() for p in tok.split("-")))
            else:
                parts.append(tok.capitalize())
        s = " ".join(parts)
    return s


def parse_lin_hand(hstr: str):
    """Parse LIN hand string like 'S532HK98DKQ52CQ82' -> (pbn_str, set_of_cards) or None."""
    hstr = hstr.strip().upper()
    m = re.match(r"^S([2-9TJQKA]*)H([2-9TJQKA]*)D([2-9TJQKA]*)C([2-9TJQKA]*)$", hstr)
    if not m:
        return None
    suits = list(m.groups())
    cards = set()
    for si, sstr in enumerate(suits):
        for ch in sstr:
            c = SUITS[si] + ch
            if c in cards:
                return None
            cards.add(c)
    if len(cards) != 13:
        return None
    pbn = ".".join("".join(sorted(s, key=lambda c: -RANK_VAL[c])) for s in suits)
    return {"pbn": pbn, "cards": cards}


def cards_to_pbn(cards) -> str:
    by_s = {s: [] for s in SUITS}
    for c in cards:
        by_s[c[0]].append(c[1])
    return ".".join("".join(sorted(by_s[s], key=lambda r: -RANK_VAL[r])) for s in SUITS)


def parse_lin_md(md_val: str):
    """Parse LIN md| tag -> (dealer_seat, hands_dict) or None."""
    md_val = md_val.strip()
    if len(md_val) < 10 or md_val[0] not in LIN_DEALER:
        return None
    dealer = LIN_DEALER[md_val[0]]
    parts = md_val[1:].split(",")
    if len(parts) < 3:
        return None
    s_hand = parse_lin_hand(parts[0])
    w_hand = parse_lin_hand(parts[1])
    n_hand = parse_lin_hand(parts[2])
    if not (s_hand and w_hand and n_hand):
        return None
    used = s_hand["cards"] | w_hand["cards"] | n_hand["cards"]
    if len(used) != 39:
        return None
    if len(parts) >= 4 and parts[3].strip():
        e_hand = parse_lin_hand(parts[3])
        if not e_hand or (e_hand["cards"] & used):
            return None
    else:
        e_cards = ALL_52 - used
        if len(e_cards) != 13:
            return None
        e_hand = {"pbn": cards_to_pbn(e_cards), "cards": e_cards}
    return dealer, {"S": s_hand, "W": w_hand, "N": n_hand, "E": e_hand}


def normalize_lin_bid(tok: str) -> str:
    t = tok.strip().rstrip("!").strip().upper()
    if t in ("P", "PASS", "-"):
        return "Pass"
    if t in ("D", "X", "DBL", "DOUBLE"):
        return "X"
    if t in ("R", "XX", "RDBL", "REDOUBLE"):
        return "XX"
    m = re.match(r"^([1-7])(NT|N|S|H|D|C)$", t)
    if m:
        s = "NT" if m.group(2) in ("N", "NT") else m.group(2)
        return f"{m.group(1)}{s}"
    return ""


def parse_auction_contract(bids_raw, dealer):
    """
    Walk normalized bids starting at dealer.
    Returns (level, trump, dbl, declarer, cleaned_pretty_bids) or None.
    """
    if dealer not in SEATS or len(bids_raw) < 4:
        return None
    d_idx = SEATS.index(dealer)
    last_contract = None  # (level, trump, seat)
    dbl = ""
    first_bidder = {}  # (partnership_idx, trump) -> seat
    passes_after = 0
    all_passes = 0
    pretty_bids = []

    for i, b in enumerate(bids_raw):
        seat = SEATS[(d_idx + i) % 4]
        side = SEATS.index(seat) % 2  # 0 for N/S, 1 for E/W
        if b == "Pass":
            pretty_bids.append("Pass")
            if last_contract is None:
                all_passes += 1
                if all_passes == 4:
                    return None  # Passed out
            else:
                passes_after += 1
                if passes_after == 3:
                    break
        elif b == "X":
            if last_contract is None or dbl != "" or (SEATS.index(last_contract[2]) % 2) == side:
                return None
            dbl = "X"
            passes_after = 0
            pretty_bids.append("X")
        elif b == "XX":
            if last_contract is None or dbl != "X" or (SEATS.index(last_contract[2]) % 2) != side:
                return None
            dbl = "XX"
            passes_after = 0
            pretty_bids.append("XX")
        else:
            m = re.match(r"^([1-7])(NT|S|H|D|C)$", b)
            if not m:
                return None
            lvl, strain = int(m.group(1)), m.group(2)
            # Validate strictly higher bid
            strain_order = {"C": 0, "D": 1, "H": 2, "S": 3, "NT": 4}
            if last_contract is not None:
                prev_lvl, prev_strain, _ = last_contract
                if (lvl, strain_order[strain]) <= (prev_lvl, strain_order[prev_strain]):
                    return None
            last_contract = (lvl, strain, seat)
            dbl = ""
            passes_after = 0
            if (side, strain) not in first_bidder:
                first_bidder[(side, strain)] = seat
            pretty_bids.append(f"{lvl}NT" if strain == "NT" else f"{lvl}{SUIT_PRETTY[strain]}")

    if last_contract is None or passes_after < 3:
        return None
    lvl, strain, final_seat = last_contract
    side = SEATS.index(final_seat) % 2
    declarer = first_bidder[(side, strain)]
    return lvl, strain, dbl, declarer, pretty_bids


def trick_winner(plays, trump):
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


def simulate_lin_play(pc_cards, opening_lead, hands, trump, decl):
    """
    Strictly simulate chronological LIN pc| cards with card-ownership AND follow-suit validation.
    Returns (seq, decl_tricks_won, completed_tricks) or (None, 0, 0).
    """
    if opening_lead not in SEATS or not pc_cards:
        return None, 0, 0
    dummy = SEATS[(SEATS.index(decl) + 2) % 4]
    rem = {s: set(hands[s]["cards"]) for s in SEATS}
    cur_lead = opening_lead
    seq = []
    trick_plays = []
    decl_tricks = 0
    completed_tricks = 0

    for raw_c in pc_cards:
        c = raw_c.strip().upper()
        if len(c) != 2 or c[0] not in SUITS or c[1] not in RANK_VAL:
            break
        offset = len(trick_plays)
        seat = SEATS[(SEATS.index(cur_lead) + offset) % 4]
        if c not in rem[seat]:
            # Operator typo / undo artifact -> stop cleanly before corrupt play
            break
        if offset > 0:
            led_suit = trick_plays[0][1][0]
            if c[0] != led_suit and any(x[0] == led_suit for x in rem[seat]):
                # Illegal revoke -> stop cleanly
                break
        rem[seat].remove(c)
        trick_plays.append((seat, c))
        seq.append((seat, c))
        if len(trick_plays) == 4:
            w = trick_winner(trick_plays, trump)
            if w in (decl, dummy):
                decl_tricks += 1
            completed_tricks += 1
            cur_lead = w
            trick_plays = []

    if len(seq) < 8:
        return None, 0, 0
    return seq, decl_tricks, completed_tricks


def parse_rs_entry(rs_tok: str):
    """Parse LIN rs| entry like '3DN-3', '4HW+2', '3NN=', '3NSx-2' -> (lvl, trump, decl, tricks) or None."""
    t = rs_tok.strip().upper()
    m = re.match(r"^([1-7])(N|S|H|D|C)([NESW])(X{0,2})(=|[+-]\d+)$", t)
    if not m:
        return None
    lvl = int(m.group(1))
    trump = "NT" if m.group(2) == "N" else m.group(2)
    decl = m.group(3)
    diff_str = m.group(5)
    diff = 0 if diff_str == "=" else int(diff_str)
    tricks = 6 + lvl + diff
    if not (0 <= tricks <= 13):
        return None
    return lvl, trump, decl, tricks


def parse_lin_file(text: str, match_meta: dict):
    """Parse a full BBO .lin file into validated board records (Open and Closed rooms)."""
    # Tokenize LIN tag|value| pairs
    tokens = re.findall(r"([a-zA-Z]{2})\|([^|]*)\|", text)
    if not tokens:
        return []

    start_board = 1
    rs_list = []
    cur_pn = ["", "", "", "", "", "", "", ""]  # Open S,W,N,E, Closed S,W,N,E

    boards_raw = []
    cur_board = None

    def flush():
        nonlocal cur_board
        if cur_board is not None:
            boards_raw.append(cur_board)
            cur_board = None

    for tag, val in tokens:
        t = tag.lower()
        if t == "vg":
            parts = val.split(",")
            if len(parts) >= 4 and parts[3].strip().isdigit():
                start_board = int(parts[3].strip())
        elif t == "rs":
            rs_list = [x.strip() for x in val.split(",")]
        elif t == "pn":
            names = [clean_player_name(x) for x in val.split(",")]
            for i in range(min(8, len(names))):
                if names[i]:
                    cur_pn[i] = names[i]
        elif t == "qx":
            flush()
            m = re.match(r"^([ocOC])(\d+)", val.strip())
            if m:
                room = m.group(1).lower()
                bno = m.group(2)
                # Snapshot current players for this room
                if room == "o":
                    pl = {"S": cur_pn[0], "W": cur_pn[1], "N": cur_pn[2], "E": cur_pn[3]}
                else:
                    pl = {"S": cur_pn[4], "W": cur_pn[5], "N": cur_pn[6], "E": cur_pn[7]}
                cur_board = {
                    "room": room,
                    "boardNo": bno,
                    "players": pl,
                    "md": None,
                    "bids": [],
                    "pcs": [],
                    "mc": None,
                }
        elif cur_board is not None:
            if t == "md":
                cur_board["md"] = val
            elif t == "mb":
                nb = normalize_lin_bid(val)
                if nb:
                    cur_board["bids"].append(nb)
            elif t == "ub":
                # Undo bid(s)
                n_undo = int(val.strip()) if val.strip().isdigit() else 1
                for _ in range(min(n_undo, len(cur_board["bids"]))):
                    cur_board["bids"].pop()
            elif t == "pc":
                cur_board["pcs"].append(val.strip())
            elif t == "up":
                n_undo = int(val.strip()) if val.strip().isdigit() else 1
                for _ in range(min(n_undo, len(cur_board["pcs"]))):
                    cur_board["pcs"].pop()
            elif t == "mc":
                if val.strip().isdigit():
                    cur_board["mc"] = int(val.strip())
    flush()

    records = []
    for b in boards_raw:
        if not b["md"] or not b["bids"] or not b["pcs"]:
            continue
        parsed_md = parse_lin_md(b["md"])
        if not parsed_md:
            continue
        dealer, hands = parsed_md
        parsed_auc = parse_auction_contract(b["bids"], dealer)
        if not parsed_auc:
            continue
        level, trump, dbl, decl, pretty_bids = parsed_auc
        target = 6 + level
        opening_lead = SEATS[(SEATS.index(decl) + 1) % 4]

        seq, decl_tricks, completed_tricks = simulate_lin_play(b["pcs"], opening_lead, hands, trump, decl)
        if not seq:
            continue

        # Look up matching rs| entry if available
        rs_tricks = None
        bno_int = int(b["boardNo"])
        rs_idx = (bno_int - start_board) * 2 + (0 if b["room"] == "o" else 1)
        if 0 <= rs_idx < len(rs_list) and rs_list[rs_idx]:
            parsed_rs = parse_rs_entry(rs_list[rs_idx])
            if parsed_rs and parsed_rs[0] == level and parsed_rs[1] == trump and parsed_rs[2] == decl:
                rs_tricks = parsed_rs[3]

        # Determine final declarer trick count
        result = None
        if b["mc"] is not None:
            mc = b["mc"]
            if decl_tricks <= mc <= decl_tricks + (13 - completed_tricks):
                if rs_tricks is None or rs_tricks == mc:
                    result = mc
        elif completed_tricks == 13:
            if rs_tricks is None or rs_tricks == decl_tricks:
                result = decl_tricks
        elif rs_tricks is not None:
            if decl_tricks <= rs_tricks <= decl_tricks + (13 - completed_tricks):
                result = rs_tricks

        if result is None:
            continue

        # Require real player name for declarer and partner
        dummy = SEATS[(SEATS.index(decl) + 2) % 4]
        if not b["players"].get(decl) or not b["players"].get(dummy):
            continue

        # Rotate auction to South=Declarer
        rot_dealer = rotate_seat(dealer, decl)
        opp_bids = []
        d_idx = SEATS.index(rot_dealer)
        for i, pb in enumerate(pretty_bids):
            seat = SEATS[(d_idx + i) % 4]
            if seat in ("E", "W") and pb not in ("Pass", ""):
                opp_bids.append((seat, pb))

        records.append({
            "match_id": match_meta["id"],
            "date": match_meta["date"],
            "raw_event": match_meta["raw_event"],
            "segment": match_meta["segment"],
            "event": match_meta["event"],
            "folder": match_meta["folder"],
            "room": b["room"],
            "boardNo": b["boardNo"],
            "players": b["players"],
            "hands": hands,
            "level": level,
            "trump": trump,
            "dbl": dbl,
            "target": target,
            "decl": decl,
            "opening_lead": opening_lead,
            "result": result,
            "seq": seq,
            "auc": (rot_dealer, pretty_bids, opp_bids),
        })
    return records


def rotate_seat(orig: str, declarer: str) -> str:
    d_idx = SEATS.index(declarer)
    o_idx = SEATS.index(orig)
    return SEATS[(o_idx + (2 - d_idx)) % 4]


def pretty_card(c: str) -> str:
    return f"{SUIT_PRETTY[c[0]]}{c[1]}"


def pretty_contract(level, trump, dbl):
    t = "NT" if trump == "NT" else SUIT_PRETTY[trump]
    return f"{level}{t}{dbl.lower()}"


def auction_similarity(a1, a2):
    if not a1 or not a2:
        return False, 0, "none"
    d1, b1, opp1 = a1
    d2, b2, opp2 = a2
    if b1 == b2:
        return True, 100, "identical"
    nb1 = [b for b in b1 if b != "Pass"]
    nb2 = [b for b in b2 if b != "Pass"]
    if nb1 == nb2:
        return True, 95, "identical"
    opp_suits1 = {re.sub(r"^[1-7]", "", b) for _, b in opp1}
    opp_suits2 = {re.sub(r"^[1-7]", "", b) for _, b in opp2}
    if opp_suits1 != opp_suits2:
        return False, 0, "different_interference"
    if nb1 and nb2 and nb1[0] == nb2[0]:
        return True, 80, "similar"
    if not opp1 and not opp2:
        return True, 65, "similar_uncontested"
    return False, 0, "different"


def hand_skeleton(cards):
    honors = frozenset(c for c in cards if RANK_VAL[c[1]] >= RANK_VAL["9"])
    lens = tuple(sum(1 for c in cards if c[0] == s) for s in SUITS)
    return honors, lens


def position_snapshots(seq, hands, trump):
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
    Find the best declarer/dummy divergence point between winner and loser:
    1. Prefer an exact shared position at trick boundary (4..10 cards left).
    2. Otherwise fall back to strict/spot-equivalent prefix divergence from Trick 1.
    """
    s1, s2 = winner["seq"], loser["seq"]
    dummy = SEATS[(SEATS.index(decl) + 2) % 4]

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
        # Prefer 5..10 cards remaining (specifically bias toward 6..9 cards left)
        shared.sort(key=lambda x: (0 if 5 <= x[0] <= 10 else 1, -x[0], x[1]))
        _, idx1, idx2 = shared[0]
        return idx1, idx2, "exact_position"

    # Method B: prefix match from Trick 1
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


def validate_candidate(c: dict) -> list:
    """Strict validator for every output candidate. Returns list of error strings (empty = valid)."""
    errs = []
    required_keys = {
        "id", "event", "folder", "boardNo", "path", "url", "contract", "target",
        "trump", "isDoubled", "lead", "north", "south", "pinnedEast", "pinnedWest",
        "playedCards", "divIdx", "trickNo", "cardsLeft", "divSeat", "auction",
        "otherAuction", "auctionSimilarity", "players", "otherPlayers",
        "winnerName", "winnerPartner", "winnerCard", "winnerCardPretty", "winnerResult",
        "loserName", "loserPartner", "loserCard", "loserCardPretty", "loserResult", "pairScore",
    }
    missing = required_keys - set(c.keys())
    if missing:
        errs.append(f"missing keys: {missing}")
        return errs

    def parse_pbn_hand(h):
        parts = h.split(".")
        if len(parts) != 4:
            return None
        cards = set()
        for si, sstr in enumerate(parts):
            for ch in sstr:
                if ch not in RANK_VAL:
                    return None
                cards.add(SUITS[si] + ch)
        return cards

    n_cards = parse_pbn_hand(c["north"])
    s_cards = parse_pbn_hand(c["south"])
    if n_cards is None or len(n_cards) != 13:
        errs.append(f"north hand invalid ({len(n_cards) if n_cards else 'None'})")
    if s_cards is None or len(s_cards) != 13:
        errs.append(f"south hand invalid ({len(s_cards) if s_cards else 'None'})")
    if n_cards and s_cards and (n_cards & s_cards):
        errs.append("N/S card overlap")
    if errs:
        return errs

    pe = set(c["pinnedEast"])
    pw = set(c["pinnedWest"])
    if (pe & pw) or (pe & n_cards) or (pe & s_cards) or (pw & n_cards) or (pw & s_cards):
        errs.append("pinned E/W overlaps with each other or N/S")

    played = c["playedCards"]
    if len(played) != c["divIdx"]:
        errs.append(f"len(playedCards)={len(played)} != divIdx={c['divIdx']}")
    if len(set(played)) != len(played):
        errs.append("duplicate card in playedCards")

    # Replay playedCards from lead="W" and check exact ownership + follow-suit for N/S
    rem_n = set(n_cards)
    rem_s = set(s_cards)
    seen_e = set()
    seen_w = set()
    cur_lead = c["lead"]
    if cur_lead != "W":
        errs.append(f"lead={cur_lead} != W")
    trick = []
    for idx, card in enumerate(played):
        if len(card) != 2 or card[0] not in SUITS or card[1] not in RANK_VAL:
            errs.append(f"invalid card {card} at {idx}")
            break
        seat = SEATS[(SEATS.index(cur_lead) + len(trick)) % 4]
        led_suit = trick[0][1][0] if trick else None
        if seat == "N":
            if card not in rem_n:
                errs.append(f"N played {card} not in N hand at {idx}")
            if led_suit and card[0] != led_suit and any(x[0] == led_suit for x in rem_n):
                errs.append(f"N revoked with {card} at {idx}")
            rem_n.discard(card)
        elif seat == "S":
            if card not in rem_s:
                errs.append(f"S played {card} not in S hand at {idx}")
            if led_suit and card[0] != led_suit and any(x[0] == led_suit for x in rem_s):
                errs.append(f"S revoked with {card} at {idx}")
            rem_s.discard(card)
        elif seat == "E":
            seen_e.add(card)
        elif seat == "W":
            seen_w.add(card)
        trick.append((seat, card))
        if len(trick) == 4:
            cur_lead = trick_winner(trick, c["trump"])
            trick = []

    if seen_e != pe:
        errs.append("pinnedEast mismatch with playedCards")
    if seen_w != pw:
        errs.append("pinnedWest mismatch with playedCards")

    # Check divSeat and legality of winnerCard & loserCard at divIdx
    expected_div_seat = SEATS[(SEATS.index(cur_lead) + len(trick)) % 4]
    if expected_div_seat != c["divSeat"]:
        errs.append(f"divSeat={c['divSeat']} != expected {expected_div_seat}")
    if c["divSeat"] not in ("N", "S"):
        errs.append(f"divSeat={c['divSeat']} not N/S")
    rem_div = rem_n if c["divSeat"] == "N" else rem_s
    led_suit = trick[0][1][0] if trick else None
    for label, card in [("winnerCard", c["winnerCard"]), ("loserCard", c["loserCard"])]:
        if card not in rem_div:
            errs.append(f"{label} {card} not in remaining {c['divSeat']} hand")
        elif led_suit and card[0] != led_suit and any(x[0] == led_suit for x in rem_div):
            errs.append(f"{label} {card} revokes against {led_suit}")
    if c["winnerCard"] == c["loserCard"]:
        errs.append("winnerCard == loserCard")
    if c["winnerResult"] <= c["loserResult"]:
        errs.append("winnerResult <= loserResult")
    if not c["winnerName"] or not c["loserName"] or c["winnerName"] in SEATS or c["loserName"] in SEATS:
        errs.append("missing real player names")
    if not c["url"].startswith("https://"):
        errs.append("invalid url")
    return errs


def main():
    matches = query_bbo_matches()
    print(f"\nDownloading and parsing {len(matches)} LIN files in parallel...")

    def load_match(m):
        url = f"https://www.bridgebase.com/tools/vugraph_linfetch.php?id={m['id']}"
        try:
            txt = fetch_get(url, timeout=20)
            return parse_lin_file(txt, m)
        except Exception:
            return []

    all_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for recs in ex.map(load_match, matches):
            all_records.extend(recs)

    print(f"Parsed {len(all_records)} valid board-play records across {len(matches)} matches.")

    # Group by (event, exact 4-hand deal fingerprint, level, trump, declarer)
    groups = defaultdict(list)
    for r in all_records:
        fp = "|".join(r["hands"][s]["pbn"] for s in SEATS)
        key = (r["event"], fp, r["level"], r["trump"], r["decl"])
        groups[key].append(r)

    multi_groups = sum(1 for v in groups.values() if len(v) >= 2)
    print(f"Formed {len(groups)} deal/contract groups ({multi_groups} with 2+ tables). Mining divergences...")

    raw_candidates = []
    seen_deal_fp = set()

    for key, recs in groups.items():
        if len(recs) < 2:
            continue
        event_name, fp, level, trump, decl = key
        if fp in seen_deal_fp:
            continue

        best_pair = None
        best_pair_score = -1

        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                r1, r2 = recs[i], recs[j]
                if r1["match_id"] == r2["match_id"] and r1["room"] == r2["room"]:
                    continue
                if r1["result"] == r2["result"]:
                    continue
                # Ensure distinct declarers (not a duplicate rebroadcast of same table)
                if r1["players"][decl].lower() == r2["players"][decl].lower():
                    continue
                winner, loser = (r1, r2) if r1["result"] > r2["result"] else (r2, r1)
                made_vs_down = (winner["result"] >= winner["target"]) and (loser["result"] < loser["target"])

                ok_auc, auc_score, auc_label = auction_similarity(winner["auc"], loser["auc"])
                if not ok_auc:
                    continue

                div = find_divergence(winner, loser, decl, trump)
                if not div:
                    continue
                div_idx, div_idx_loser, match_kind = div
                cards_left = 13 - (div_idx // 4)

                # Prefer 5..10 cards remaining; allow 4..11 for made_vs_down, 5..9 for overtricks
                if not made_vs_down and not (5 <= cards_left <= 9):
                    continue
                if not (4 <= cards_left <= 11):
                    continue

                at_trick_start = (div_idx % 4 == 0)
                same_match = (winner["match_id"] == loser["match_id"])
                score = (
                    (50 if made_vs_down else 10)
                    + (35 if 5 <= cards_left <= 10 else 10)
                    + (10 if 6 <= cards_left <= 8 else 0)
                    + (30 if auc_label == "identical" else 15 if auc_label == "similar" else 5)
                    + (25 if level >= 6 else 12 if winner["target"] >= 9 else 4)
                    + (18 if at_trick_start else 8)
                    + (15 if match_kind == "exact_position" else 5)
                    + (8 if same_match else 0)
                    + min(15, (winner["result"] - loser["result"]) * 5)
                )
                if score > best_pair_score:
                    best_pair_score = score
                    best_pair = (winner, loser, div_idx, div_idx_loser, auc_label, auc_score, score, match_kind, made_vs_down)

        if not best_pair:
            continue

        winner, loser, div_idx, div_idx_loser, auc_label, auc_score, pair_score, match_kind, made_vs_down = best_pair
        hands = winner["hands"]
        dummy = SEATS[(SEATS.index(decl) + 2) % 4]
        north_pbn = hands[dummy]["pbn"]
        south_pbn = hands[decl]["pbn"]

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

        def rot_players(rec):
            out = {}
            for os in SEATS:
                rs = rotate_seat(os, decl)
                nm = rec["players"].get(os, "").strip()
                out[rs] = nm if nm else rs
            return out

        w_players = rot_players(winner)
        l_players = rot_players(loser)

        board_no = str(winner["boardNo"])
        solve_target = winner["target"] if made_vs_down else winner["result"]
        contract_pretty = pretty_contract(winner["level"], winner["trump"], winner["dbl"])
        lead_rot = rotate_seat(winner["opening_lead"], decl)

        rot_dealer, auc_bids, _ = winner["auc"]
        l_rot_dealer, l_auc_bids, _ = loser["auc"]

        win_card = winner["seq"][div_idx][1]
        lose_card = loser["seq"][div_idx_loser][1]
        div_seat_rot = rotate_seat(winner["seq"][div_idx][0], decl)
        trick_no = (div_idx // 4) + 1
        folder = winner["folder"]
        slug_name = re.sub(r"[^a-z0-9]+", "", w_players["S"].lower())[:14] or "decl"

        cand = {
            "id": f"div-{folder[:20].lower()}-b{board_no}-{slug_name}-{winner['match_id']}",
            "event": winner["event"],
            "folder": folder,
            "boardNo": board_no,
            "path": f"bbo/{folder}/vugraph_{winner['match_id']}_{winner['room']}{board_no}.lin",
            "url": f"https://www.bridgebase.com/tools/vugraph_linfetch.php?id={winner['match_id']}",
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
        }

        errs = validate_candidate(cand)
        if errs:
            continue

        seen_deal_fp.add(fp)
        raw_candidates.append(cand)

    print(f"Total validated divergence candidates before capping: {len(raw_candidates)}")

    # Sort by pairScore desc, cardsLeft in [5..10] preferred
    raw_candidates.sort(key=lambda c: (-c["pairScore"], abs(c["cardsLeft"] - 7), c["id"]))

    # Select up to 150 with event diversity (cap per event first, then backfill top scores)
    selected = []
    seen_ids = set()
    seen_ns = set()
    per_event = Counter()

    def try_add(c, max_per_ev):
        ns_key = (c["north"], c["south"])
        if c["id"] in seen_ids or ns_key in seen_ns:
            return False
        if per_event[c["event"]] >= max_per_ev:
            return False
        seen_ids.add(c["id"])
        seen_ns.add(ns_key)
        per_event[c["event"]] += 1
        selected.append(c)
        return True

    # Pass 1: up to 14 per event for strong representation across all 2016-2025 events (prioritizing true make-vs-down + 5-10 cards left)
    def is_true_mvd(c):
        ct = 6 + int(c["contract"][0])
        return c["winnerResult"] >= ct and c["loserResult"] < ct

    raw_candidates.sort(
        key=lambda c: (
            0 if is_true_mvd(c) else 1,
            0 if 5 <= c["cardsLeft"] <= 10 else 1,
            -c["pairScore"],
            abs(c["cardsLeft"] - 7),
            c["id"],
        )
    )

    for c in raw_candidates:
        if len(selected) >= 150:
            break
        try_add(c, 14)

    # Pass 2: backfill up to 150 with highest-scoring remaining candidates
    if len(selected) < 150:
        for c in raw_candidates:
            if len(selected) >= 150:
                break
            try_add(c, 999)

    selected.sort(key=lambda c: (-c["pairScore"], c["cardsLeft"]))

    # Final validation sweep
    bad = 0
    for c in selected:
        errs = validate_candidate(c)
        if errs:
            bad += 1
            print(f"  [ERROR] {c['id']}: {errs}")
    assert bad == 0, f"{bad} candidates failed final validation!"
    assert len({c["id"] for c in selected}) == len(selected), "Duplicate IDs!"
    assert len({(c["north"], c["south"]) for c in selected}) == len(selected), "Duplicate N/S deals!"

    OUT_JSON.write_text(json.dumps(selected, indent=2))
    print(f"\nWROTE {len(selected)} validated, deduplicated candidates to {OUT_JSON}")

    mvd = sum(1 for c in selected if is_true_mvd(c))
    in_5_10 = sum(1 for c in selected if 5 <= c["cardsLeft"] <= 10)
    print(f"  True contract make-vs-down swings: {mvd}/{len(selected)}")
    print(f"  5-10 cards remaining: {in_5_10}/{len(selected)}")
    print("\nBreakdown by event:")
    for ev, cnt in Counter(c["event"] for c in selected).most_common():
        print(f"  - {ev}: {cnt}")
    print("\nTop 15 candidates:")
    for i, c in enumerate(selected[:15], 1):
        print(
            f"  {i:2d}. [{c['event']} Bd {c['boardNo']}] {c['contract']:4s} T{c['trickNo']} ({c['cardsLeft']} left, {c['auctionSimilarity']}) "
            f"{c['winnerName']} played {c['winnerCardPretty']} ({c['winnerResult']}) vs "
            f"{c['loserName']} played {c['loserCardPretty']} ({c['loserResult']})"
        )


if __name__ == "__main__":
    main()
