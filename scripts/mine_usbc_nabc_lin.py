#!/usr/bin/env python3
"""
Mine real, recent (2016–2025) USBC Trials, Vanderbilt, Spingold, and Reisinger
bridge deals from BBO Vugraph Archives (.lin format).

Extracts high-quality divergence deals where two tables (Open vs Closed or parallel
vugraph tables on the same board):
  1. Reached the SAME contract from the SAME declarer side (rotated: Declarer=South, Dummy=North)
  2. Had the SAME or substantially similar auction
  3. Achieved a DIFFERENT result (ideally one made and one went down, or swing >= 1 trick)
  4. Played IDENTICALLY up to a crucial declarer-side decision point (4..11 cards left;
     preferring 5..10 cards left) where Declarer A played Card X and Declarer B played Card Y != X.

Saves up to 120 deduplicated, verified candidate deals to:
  /Users/elkhrt/dev/sure-tricks/data/mined_usbc_nabc.json
matching the exact schema of data/divergence_candidates.json.
"""

import concurrent.futures
import json
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path("/Users/elkhrt/dev/sure-tricks")
OUT_JSON = ROOT / "data/mined_usbc_nabc.json"

SEATS = ["N", "E", "S", "W"]
RANKS = "23456789TJQKA"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}
SUITS = ["S", "H", "D", "C"]
SUIT_PRETTY = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}
FULL_DECK = {s + r for s in SUITS for r in RANKS}

# BBO md dealer digit -> seat: 1=S, 2=W, 3=N, 4=E
LIN_DEALER = {"1": "S", "2": "W", "3": "N", "4": "E"}

EXCLUDE_EVENT_RE = re.compile(
    r"\b(JUSBC|MSJUSBC|U16|U21|U26|U31|YOUTH|JUNIOR|GIRL|COLLEGIATE|CELEBRATION|MINI|0-5000|0-2500|0-6000|NLM)\b",
    re.IGNORECASE,
)


def fetch_url(url: str, data: bytes | None = None, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": "Mozilla/5.0 (compatible; sure-tricks-miner/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def search_bbo_vugraph(query: str):
    """Return list of (id, date, event, segment) from BBO Vugraph Archives."""
    payload = urllib.parse.urlencode({"searchstring": query, "command": "search"}).encode()
    last_err = None
    for attempt in range(3):
        try:
            html = fetch_url(
                "https://www.bridgebase.com/vugraph_archives/vugraph_archives.php",
                data=payload,
                timeout=30,
            )
            break
        except Exception as e:
            last_err = e
    else:
        raise last_err
    rows = re.findall(
        r'vugraph_linfetch\.php\?id=(\d+)".*?<td>(\d{4}-\d{2}-\d{2})</td>\s*<td>(.*?)</td>\s*<td>(.*?)</td>',
        html,
        re.S,
    )
    cleaned = []
    for vid, dt, ev, seg in rows:
        ev_clean = re.sub(r"<[^>]+>", "", ev).strip()
        seg_clean = re.sub(r"<[^>]+>", "", seg).strip()
        cleaned.append((vid, dt, ev_clean, seg_clean))
    return cleaned


def classify_event(ev: str, dt: str) -> tuple[str, str] | None:
    """Return (folder_slug, nice_event_name) if this is a target 2016-2025 USBC/NABC event."""
    yr = dt[:4]
    if not ("2016" <= yr <= "2025"):
        return None
    if EXCLUDE_EVENT_RE.search(ev):
        return None
    low = ev.lower()
    if "spingold" in low:
        return f"{yr}-Spingold", f"Spingold {yr}"
    if "vanderbilt" in low:
        return f"{yr}-Vanderbilt", f"Vanderbilt {yr}"
    if "reisinger" in low:
        return f"{yr}-Reisinger", f"Reisinger {yr}"
    if "usbc" in low:
        # Distinguish Women's / Senior / Mixed vs Open USBC
        if "wusbc" in low or "women" in low:
            return f"{yr}-WUSBC", f"Women's USBC {yr}"
        if "susbc" in low or "senior" in low:
            return f"{yr}-SUSBC", f"Senior USBC {yr}"
        if "musbc" in low or "mixed" in low:
            return f"{yr}-MUSBC", f"Mixed USBC {yr}"
        return f"{yr}-USBC", f"USBC Trials {yr}"
    return None


def parse_lin_hand(hstr: str):
    """Parse one BBO LIN hand string like 'S85HT6DAKQT765CT6' into (pbn_str, set_of_cards)."""
    hstr = hstr.strip().upper().replace("10", "T")
    if not hstr:
        return None
    # Extract suits S, H, D, C in any order (standard is S, H, D, C)
    suit_cards = {"S": [], "H": [], "D": [], "C": []}
    cur_suit = None
    for ch in hstr:
        if ch in suit_cards:
            cur_suit = ch
        elif ch in RANK_VAL and cur_suit is not None:
            suit_cards[cur_suit].append(ch)
        elif ch in (" ", "\t", "\r", "\n"):
            continue
        else:
            return None
    cards = set()
    pbn_parts = []
    for s in SUITS:
        ranks = sorted(set(suit_cards[s]), key=lambda r: -RANK_VAL[r])
        pbn_parts.append("".join(ranks))
        for r in ranks:
            cards.add(s + r)
    if len(cards) != 13:
        return None
    return {"pbn": ".".join(pbn_parts), "cards": cards}


def hand_from_cards(cards: set[str]):
    if len(cards) != 13:
        return None
    pbn_parts = []
    for s in SUITS:
        ranks = sorted((c[1] for c in cards if c[0] == s), key=lambda r: -RANK_VAL[r])
        pbn_parts.append("".join(ranks))
    return {"pbn": ".".join(pbn_parts), "cards": set(cards)}


def parse_lin_md(md_str: str):
    """Parse md|<dealer><S>,<W>,<N>,<E>| -> (dealer_seat, hands_dict) or None."""
    md_str = md_str.strip()
    if not md_str or md_str[0] not in LIN_DEALER:
        return None
    dealer = LIN_DEALER[md_str[0]]
    parts = md_str[1:].split(",")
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
    e_rem = FULL_DECK - used
    if len(parts) >= 4 and parts[3].strip():
        e_hand = parse_lin_hand(parts[3])
        if not e_hand or e_hand["cards"] != e_rem:
            return None
    else:
        e_hand = hand_from_cards(e_rem)
    if not e_hand:
        return None
    return dealer, {"N": n_hand, "E": e_hand, "S": s_hand, "W": w_hand}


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


def rotate_seat(orig: str, declarer: str) -> str:
    d_idx = SEATS.index(declarer)
    o_idx = SEATS.index(orig)
    return SEATS[(o_idx + (2 - d_idx)) % 4]


def format_bid(b: str) -> str:
    b = b.strip().rstrip("!").upper()
    if b in ("PASS", "P", "-"):
        return "Pass"
    if b in ("X", "D", "DBL"):
        return "X"
    if b in ("XX", "R", "RDBL"):
        return "XX"
    m = re.match(r"^([1-7])(NT|N|S|H|D|C)$", b)
    if m:
        s = m.group(2)
        if s in ("N", "NT"):
            return f"{m.group(1)}NT"
        return f"{m.group(1)}{SUIT_PRETTY[s]}"
    return b


def resolve_contract_and_declarer(raw_bids: list[str], dealer: str):
    """
    Walk auction bids from dealer. Return (level, trump, dbl, declarer, cleaned_bids) or None.
    """
    if dealer not in SEATS or not raw_bids:
        return None
    d_idx = SEATS.index(dealer)
    cleaned = []
    last_contract = None  # (level, trump, side_idx) where side_idx: 0=NS, 1=EW
    dbl = ""
    passes_after = 0
    first_bidder = {}  # (side_idx, trump) -> seat

    for i, raw in enumerate(raw_bids):
        fb = format_bid(raw)
        cleaned.append(fb)
        seat = SEATS[(d_idx + i) % 4]
        side = 0 if seat in ("N", "S") else 1
        if fb == "Pass":
            if last_contract is not None:
                passes_after += 1
        elif fb == "X":
            if last_contract is None or last_contract[2] == side or dbl:
                return None
            dbl = "X"
            passes_after = 0
        elif fb == "XX":
            if last_contract is None or last_contract[2] != side or dbl != "X":
                return None
            dbl = "XX"
            passes_after = 0
        else:
            m = re.match(r"^([1-7])(NT|♠|♥|♦|♣)$", fb)
            if not m:
                return None
            lvl = int(m.group(1))
            sym = m.group(2)
            tr = "NT" if sym == "NT" else {"♠": "S", "♥": "H", "♦": "D", "♣": "C"}[sym]
            last_contract = (lvl, tr, side)
            dbl = ""
            passes_after = 0
            if (side, tr) not in first_bidder:
                first_bidder[(side, tr)] = seat

    if last_contract is None or passes_after < 3:
        return None
    lvl, tr, side = last_contract
    decl = first_bidder[(side, tr)]
    return lvl, tr, dbl, decl, cleaned


def normalize_auction(cleaned_bids, dealer, declarer):
    if dealer not in SEATS or not cleaned_bids:
        return None
    rot_dealer = rotate_seat(dealer, declarer)
    opp_bids = []
    d_idx = SEATS.index(rot_dealer)
    for i, b in enumerate(cleaned_bids):
        seat = SEATS[(d_idx + i) % 4]
        if seat in ("E", "W") and b not in ("Pass", ""):
            opp_bids.append((seat, b))
    return rot_dealer, cleaned_bids, opp_bids


def auction_similarity(a1, a2):
    if not a1 or not a2:
        return False, 0, "none"
    _, b1, opp1 = a1
    _, b2, opp2 = a2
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


def simulate_lin_play(raw_cards: list[str], decl: str, hands: dict, trump: str):
    """
    Validate chronological card plays in LIN format.
    Returns (seq, decl_tricks_won, def_tricks_won) or (None, 0, 0) on illegal play.
    """
    if not raw_cards:
        return None, 0, 0
    rem = {s: set(hands[s]["cards"]) for s in SEATS}
    cur_lead = SEATS[(SEATS.index(decl) + 1) % 4]
    dummy = SEATS[(SEATS.index(decl) + 2) % 4]
    decl_side = {decl, dummy}

    seq = []
    decl_won = 0
    def_won = 0
    trick_plays = []
    led_suit = None

    for raw in raw_cards:
        c = raw.strip().upper().replace("10", "T")
        if len(c) != 2 or c[0] not in SUITS or c[1] not in RANK_VAL:
            break
        offset = len(trick_plays)
        seat = SEATS[(SEATS.index(cur_lead) + offset) % 4]
        if c not in rem[seat]:
            # Operator misclick / corrupt play record: reject board
            return None, 0, 0
        if offset == 0:
            led_suit = c[0]
        else:
            # Enforce following suit
            if c[0] != led_suit and any(x[0] == led_suit for x in rem[seat]):
                return None, 0, 0
        rem[seat].remove(c)
        trick_plays.append((seat, c))
        seq.append((seat, c))
        if len(trick_plays) == 4:
            w = trick_winner(trick_plays, trump)
            if w in decl_side:
                decl_won += 1
            else:
                def_won += 1
            cur_lead = w
            trick_plays = []
            led_suit = None

    return seq, decl_won, def_won


def parse_lin_file(text: str, meta: dict):
    """Parse a BBO vugraph .lin file into a list of board records."""
    # Tokenize tag|val| pairs across the whole file
    tokens = re.findall(r"([a-zA-Z]{2})\|([^|]*)\|", text)
    players_open = {"S": "", "W": "", "N": "", "E": ""}
    players_closed = {"S": "", "W": "", "N": "", "E": ""}

    boards = []
    cur = None

    def flush():
        nonlocal cur
        if cur is not None:
            boards.append(cur)
            cur = None

    for tag, val in tokens:
        t = tag.lower()
        if t == "pn":
            names = [n.strip() for n in val.split(",")]
            if len(names) >= 4:
                players_open = {"S": names[0], "W": names[1], "N": names[2], "E": names[3]}
            if len(names) >= 8:
                players_closed = {"S": names[4], "W": names[5], "N": names[6], "E": names[7]}
            elif len(names) >= 4 and cur is not None:
                if cur["room"] == "c":
                    players_closed = {"S": names[0], "W": names[1], "N": names[2], "E": names[3]}
                    cur["players"] = dict(players_closed)
                else:
                    cur["players"] = dict(players_open)
        elif t == "qx":
            flush()
            head = val.split(",")[0].strip()
            if not head:
                continue
            room = head[0].lower()
            if room not in ("o", "c"):
                continue
            board_no = re.sub(r"\D+", "", head[1:]) or head[1:]
            cur = {
                "room": room,
                "boardNo": board_no,
                "players": dict(players_open if room == "o" else players_closed),
                "md": None,
                "bids": [],
                "cards": [],
                "mc": None,
                "meta": meta,
            }
        elif cur is not None:
            if t == "md":
                cur["md"] = val
            elif t == "mb":
                cur["bids"].append(val)
            elif t == "ub":
                n = int(val) if val.strip().isdigit() else 1
                for _ in range(min(n, len(cur["bids"]))):
                    cur["bids"].pop()
            elif t == "pc":
                cur["cards"].append(val)
            elif t == "up":
                n = int(val) if val.strip().isdigit() else 1
                for _ in range(min(n, len(cur["cards"]))):
                    cur["cards"].pop()
            elif t == "mc":
                if val.strip().isdigit():
                    cur["mc"] = int(val.strip())
    flush()

    records = []
    for b in boards:
        if not b["md"] or not b["bids"] or len(b["cards"]) < 8:
            continue
        parsed_md = parse_lin_md(b["md"])
        if not parsed_md:
            continue
        dealer, hands = parsed_md
        parsed_c = resolve_contract_and_declarer(b["bids"], dealer)
        if not parsed_c:
            continue
        level, trump, dbl, decl, cleaned_bids = parsed_c
        target = 6 + level
        seq, decl_won, def_won = simulate_lin_play(b["cards"], decl, hands, trump)
        if not seq or len(seq) < 8:
            continue

        # Determine final tricks made by declarer
        if b["mc"] is not None:
            result = b["mc"]
            if not (decl_won <= result <= 13 - def_won):
                continue
        elif len(seq) == 52:
            result = decl_won
        else:
            continue

        auc = normalize_auction(cleaned_bids, dealer, decl)
        if not auc:
            continue

        records.append({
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
    return records


def pretty_card(c: str) -> str:
    return f"{SUIT_PRETTY[c[0]]}{c[1]}"


def pretty_contract(level, trump, dbl):
    t = "NT" if trump == "NT" else SUIT_PRETTY[trump]
    return f"{level}{t}{dbl.lower()}"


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
    s1, s2 = winner["seq"], loser["seq"]
    dummy = SEATS[(SEATS.index(decl) + 2) % 4]

    # Method A: exact shared position at trick boundaries (4..10 cards left)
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
        # Prefer 5..10 cards left, earliest divergence
        shared.sort(key=lambda x: (0 if 5 <= x[0] <= 10 else 1, -x[0], x[1]))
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
    if 4 <= div_idx < min_len and div_idx <= 39:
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


def valid_player_name(name: str) -> bool:
    n = name.strip()
    if not n or len(n) < 2:
        return False
    if n.upper() in ("N", "E", "S", "W", "NORTH", "EAST", "SOUTH", "WEST", "?", "-", "UNKNOWN", "TBD"):
        return False
    return True


def verify_candidate(c: dict) -> bool:
    """Strictly verify 13-card N/S hands, no duplicates, valid playedCards & pins."""
    def parse_pbn_hand(pbn):
        suits = pbn.split(".")
        if len(suits) != 4:
            return None
        cards = []
        for si, sstr in enumerate(suits):
            for ch in sstr:
                if ch not in RANK_VAL:
                    return None
                cards.append(SUITS[si] + ch)
        if len(cards) != 13 or len(set(cards)) != 13:
            return None
        return set(cards)

    n_cards = parse_pbn_hand(c["north"])
    s_cards = parse_pbn_hand(c["south"])
    if not n_cards or not s_cards or (n_cards & s_cards):
        return False
    pe = set(c["pinnedEast"])
    pw = set(c["pinnedWest"])
    if (pe & pw) or (pe & n_cards) or (pe & s_cards) or (pw & n_cards) or (pw & s_cards):
        return False
    played = c["playedCards"]
    if len(played) != c["divIdx"] or len(played) != len(set(played)):
        return False
    if not (pe <= set(played) and pw <= set(played)):
        return False
    if not (4 <= c["cardsLeft"] <= 11):
        return False
    if c["divSeat"] not in ("N", "S"):
        return False
    if c["winnerCard"] == c["loserCard"]:
        return False
    if not (valid_player_name(c["winnerName"]) and valid_player_name(c["loserName"])):
        return False
    return True


def main():
    queries = [
        # Prioritize most recent years first
        "Spingold 2025", "Vanderbilt 2025",
        "Spingold 2024", "Vanderbilt 2024", "Reisinger 2024",
        "Spingold 2023", "Vanderbilt 2023",
        "Spingold 2022", "Vanderbilt 2022", "Reisinger 2022",
        "Spingold 2019", "Vanderbilt 2019", "Reisinger 2019",
        "2019 USBC FINAL", "2019 USBC SF", "2019 USBC QF", "2019 USBC R16", "2019-05",
        "Spingold 2018", "Vanderbilt 2018", "Reisinger 2018",
        "2018 USBC FINAL", "2018 USBC SF", "2018 USBC QF", "2018-05",
        "Spingold 2017", "Vanderbilt 2017", "Reisinger 2017",
        "2017 USBC FINAL", "2017 USBC SF", "2017 USBC QF", "2017-05",
        "Spingold 2016", "Vanderbilt 2016", "Reisinger 2016",
        "2016 USBC FINAL", "2016 USBC SF", "2016 USBC QF", "2016-05",
    ]

    print(f"Searching BBO Vugraph Archives across {len(queries)} queries...")
    matches_by_id = {}

    def run_q(q):
        try:
            return q, search_bbo_vugraph(q)
        except Exception as e:
            print(f"  Query '{q}' failed: {e}", file=sys.stderr)
            return q, []

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for q, rows in ex.map(run_q, queries):
            for vid, dt, ev, seg in rows:
                cls = classify_event(ev, dt)
                if not cls:
                    continue
                folder, nice_ev = cls
                if vid not in matches_by_id:
                    matches_by_id[vid] = {
                        "id": vid,
                        "date": dt,
                        "raw_event": ev,
                        "segment": seg,
                        "folder": folder,
                        "event": nice_ev,
                    }

    # Sort newest first and cap to ~450 files so runtime stays fast (~30s)
    match_list = sorted(matches_by_id.values(), key=lambda m: (m["date"], int(m["id"])), reverse=True)
    ev_counts = Counter(m["event"] for m in match_list)
    print(f"Found {len(match_list)} unique 2016–2025 USBC/NABC .lin match files:")
    for ev, cnt in sorted(ev_counts.items(), reverse=True):
        print(f"  {ev}: {cnt} segments")

    # Download and parse all .lin files in parallel
    print(f"\nDownloading & parsing {len(match_list)} .lin files...")

    def load_lin(meta):
        url = f"https://www.bridgebase.com/tools/vugraph_linfetch.php?id={meta['id']}"
        try:
            txt = fetch_url(url, timeout=20)
            return parse_lin_file(txt, meta)
        except Exception:
            return []

    all_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for recs in ex.map(load_lin, match_list):
            all_records.extend(recs)

    print(f"Parsed {len(all_records)} valid board-table records. Grouping by (event, deal, contract, declarer)...")

    groups = {}
    for rec in all_records:
        fp = "|".join(rec["hands"][s]["pbn"] for s in SEATS)
        folder = rec["board"]["meta"]["folder"]
        key = (folder, fp, rec["level"], rec["trump"], rec["decl"])
        groups.setdefault(key, []).append(rec)

    print(f"Formed {len(groups)} deal/contract groups. Mining play divergences...")

    candidates = []
    seen_deal_fp = set()
    seen_ids = set()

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

                # Require real player names on both tables
                if not (
                    valid_player_name(winner["board"]["players"].get(decl, ""))
                    and valid_player_name(loser["board"]["players"].get(decl, ""))
                ):
                    continue

                # Avoid comparing the exact same declarer against themselves (duplicate vugraph broadcast)
                if (
                    winner["board"]["players"].get(decl, "").strip().lower()
                    == loser["board"]["players"].get(decl, "").strip().lower()
                ):
                    continue

                ok_auc, auc_score, auc_label = auction_similarity(winner["auc"], loser["auc"])
                if not ok_auc:
                    continue

                div = find_divergence(winner, loser, decl, trump)
                if not div:
                    continue
                div_idx, div_idx_loser, match_kind = div
                cards_left = 13 - (div_idx // 4)
                if not (4 <= cards_left <= 11):
                    continue
                # For overtrick/undertrick swings (not made-vs-down), only keep crisp <=8-card endings
                if not made_vs_down and cards_left > 8:
                    continue

                at_trick_start = (div_idx % 4 == 0)
                yr = int(winner["board"]["meta"]["date"][:4])
                recency_bonus = max(0, (yr - 2015) * 2)  # +2..+20 for 2016..2025
                score = (
                    (45 if made_vs_down else 15)
                    + (35 if 5 <= cards_left <= 10 else 10)
                    + (30 if auc_label == "identical" else 15 if auc_label == "similar" else 5)
                    + (25 if level >= 6 else 12 if winner["target"] >= 9 else 4)
                    + (18 if at_trick_start else 8)
                    + (15 if match_kind == "exact_position" else 5)
                    + (winner["result"] - loser["result"]) * 5
                    + recency_bonus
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

        def get_rot_players(rec):
            p = rec["board"]["players"]
            out = {}
            for os in SEATS:
                rs = rotate_seat(os, decl)
                nm = p.get(os, "").strip()
                out[rs] = nm if valid_player_name(nm) else rs
            return out

        w_players = get_rot_players(winner)
        l_players = get_rot_players(loser)

        w_meta = winner["board"]["meta"]
        board_no = str(winner["board"]["boardNo"])
        solve_target = winner["target"] if made_vs_down else winner["result"]
        contract_pretty = pretty_contract(winner["level"], winner["trump"], winner["dbl"])
        lead_rot = rotate_seat(SEATS[(SEATS.index(decl) + 1) % 4], decl)

        rot_dealer, auc_bids, _ = winner["auc"]
        l_rot_dealer, l_auc_bids, _ = loser["auc"]

        win_card = winner["seq"][div_idx][1]
        lose_card = loser["seq"][div_idx_loser][1]
        div_seat_rot = rotate_seat(winner["seq"][div_idx][0], decl)
        trick_no = (div_idx // 4) + 1

        base_id = f"div-{folder[:18].lower()}-b{board_no}-{re.sub(r'[^a-z0-9]+', '', w_players['S'].lower())[:14]}"
        cid = base_id
        suffix = 2
        while cid in seen_ids:
            cid = f"{base_id}-{suffix}"
            suffix += 1

        cand = {
            "id": cid,
            "event": w_meta["event"],
            "folder": folder,
            "boardNo": board_no,
            "path": f"bbo-vugraph/{w_meta['id']}.lin",
            "url": f"https://www.bridgebase.com/tools/vugraph_linfetch.php?id={w_meta['id']}",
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

        if not verify_candidate(cand):
            continue

        seen_deal_fp.add(fp)
        seen_ids.add(cid)
        candidates.append(cand)

    candidates.sort(key=lambda c: (-c["pairScore"], c["cardsLeft"]))
    top_candidates = candidates[:120]

    OUT_JSON.write_text(json.dumps(top_candidates, indent=2))
    print(f"\nTOTAL verified divergence deals found: {len(candidates)}")
    print(f"Saved top {len(top_candidates)} deduplicated candidates to {OUT_JSON}")

    by_event = Counter(c["event"] for c in top_candidates)
    print("\nBreakdown by event (saved top 120):")
    for ev, cnt in sorted(by_event.items(), reverse=True):
        print(f"  {ev}: {cnt}")

    made_vs_down_cnt = sum(
        1 for c in top_candidates
        if c["winnerResult"] >= (6 + int(c["contract"][0])) and c["loserResult"] < (6 + int(c["contract"][0]))
    )
    print(f"\nTrue made-vs-down swings: {made_vs_down_cnt}/{len(top_candidates)}")
    print("\nTop 20 candidates:")
    for i, c in enumerate(top_candidates[:20], 1):
        print(
            f"  {i:2d}. [{c['event']} Bd {c['boardNo']}] {c['contract']:4s} T{c['trickNo']} ({c['cardsLeft']} left, auc={c['auctionSimilarity']}) "
            f"{c['winnerName']} played {c['winnerCardPretty']} ({c['winnerResult']}) vs "
            f"{c['loserName']} played {c['loserCardPretty']} ({c['loserResult']})"
        )


if __name__ == "__main__":
    main()
