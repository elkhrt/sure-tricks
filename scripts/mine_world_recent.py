#!/usr/bin/env python3
"""
Mine recent (2017–2025) World Bridge Championships .lin archives from BBO Vugraph:
  - 2017 Lyon: World Bridge Teams Championships (Bermuda Bowl, Venice Cup, d'Orsi)
  - 2019 Wuhan: World Bridge Teams Championships (Bermuda Bowl, Venice Cup, d'Orsi, Wuhan Cup)
  - 2022 Salsomaggiore: World Bridge Teams Championships (Bermuda Bowl, Venice Cup, d'Orsi, Wuhan Cup)
  - 2022 Wroclaw: World Bridge Series (Rosenblum, McConnell, etc.)
  - 2023 Marrakech: World Bridge Teams Championships (Bermuda Bowl, Venice Cup, d'Orsi, Wuhan Cup)
  - 2024 Buenos Aires: World Bridge Games (Open, Women's, Seniors, Mixed)
  - 2025 Herning: World Bridge Teams Championships (Bermuda Bowl, Venice Cup, d'Orsi, Wuhan Cup)

Extracts up to 150 deduplicated, strictly validated play-divergence candidates
in the exact schema of /Users/elkhrt/dev/sure-tricks/data/divergence_candidates.json
and writes them to /Users/elkhrt/dev/sure-tricks/data/mined_world_recent.json.
"""

import concurrent.futures
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/Users/elkhrt/dev/sure-tricks")
OUT_JSON = ROOT / "data/mined_world_recent.json"
MAX_CANDIDATES = 150

SEATS = ["N", "E", "S", "W"]
RANKS = "23456789TJQKA"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}
SUITS = ["S", "H", "D", "C"]
SUIT_PRETTY = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}
FULL_DECK = frozenset(s + r for s in SUITS for r in RANKS)

# BBO md| dealer digit: 1=S, 2=W, 3=N, 4=E
LIN_DEALER = {"1": "S", "2": "W", "3": "N", "4": "E"}

TARGET_MONTHS = [
    "2017-08",  # Lyon 2017 WBTC
    "2019-09",  # Wuhan 2019 WBTC
    "2022-03",  # Salsomaggiore 2022 WTC (part 1)
    "2022-04",  # Salsomaggiore 2022 WTC (part 2)
    "2022-08",  # Wroclaw 2022 WBS
    "2023-08",  # Marrakech 2023 WBTC
    "2024-10",  # Buenos Aires 2024 WBG
    "2025-08",  # Herning 2025 WBTC
]

WBF_EVENT_TOKENS = [
    "2017WBTC",
    "2019WBTC",
    "2022WTC",
    "2022WBS",
    "2023WBTC",
    "2024WBG",
    "2025WBTC",
]


def fetch_url(url: str, data: bytes | None = None, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"User-Agent": "Mozilla/5.0 (compatible; sure-tricks-miner/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                return resp.read().decode("latin-1", errors="replace")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
    return ""


def search_bbo_month(month: str):
    payload = urllib.parse.urlencode({"command": "search", "searchstring": month}).encode()
    html = fetch_url(
        "https://www.bridgebase.com/vugraph_archives/vugraph_archives.php?v3b=",
        data=payload,
    )
    rows = re.findall(
        r"<tr[^>]*><td>.*?id=(\d+).*?</td>\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>",
        html,
        re.S,
    )
    out = []
    for vid, dt, ev, seg in rows:
        ev_s = ev.strip()
        if any(tok in ev_s for tok in WBF_EVENT_TOKENS):
            out.append({
                "id": vid,
                "date": dt.strip(),
                "event_raw": ev_s,
                "segment": seg.strip(),
            })
    return out


def classify_event(event_raw: str, segment: str):
    """Return (event_group_folder, nice_event_name)."""
    ev = event_raw.upper()
    seg = segment.upper()

    def sub_name(base_city: str, year: str, default_name: str):
        if "-BB" in ev or seg.startswith("BB") or "BERMUDA" in ev or "BERMUDA" in seg:
            return f"Bermuda Bowl {year} ({base_city})"
        if "-VC" in ev or seg.startswith("VC") or "VENICE" in ev or "VENICE" in seg:
            return f"Venice Cup {year} ({base_city})"
        if "-DOT" in ev or "-SB" in ev or seg.startswith("SB") or seg.startswith("DOT") or "SENIOR" in ev:
            return f"d'Orsi Senior Bowl {year} ({base_city})"
        if "-WHC" in ev or "-WU" in ev or seg.startswith("WU") or seg.startswith("MIX") or "WUHAN" in ev:
            return f"Wuhan Cup {year} ({base_city})"
        if "-TN" in ev or "-OT" in ev or "TRANSNATIONAL" in ev:
            return f"World Transnational {year} ({base_city})"
        return default_name

    if "2017WBTC" in ev:
        return "2017-WBTC-Lyon", sub_name("Lyon", "2017", "World Bridge Teams 2017 (Lyon)")
    if "2019WBTC" in ev:
        return "2019-WBTC-Wuhan", sub_name("Wuhan", "2019", "World Bridge Teams 2019 (Wuhan)")
    if "2022WTC" in ev:
        return "2022-WTC-Salsomaggiore", sub_name("Salsomaggiore", "2022", "World Bridge Teams 2022 (Salsomaggiore)")
    if "2022WBS" in ev:
        return "2022-WBS-Wroclaw", "World Bridge Series 2022 (Wroclaw)"
    if "2023WBTC" in ev:
        return "2023-WBTC-Marrakech", sub_name("Marrakech", "2023", "World Bridge Teams 2023 (Marrakech)")
    if "2024WBG" in ev:
        if ev.endswith("-O"):
            return "2024-WBG-Buenos_Aires", "World Bridge Games 2024 Open (Buenos Aires)"
        if ev.endswith("-W"):
            return "2024-WBG-Buenos_Aires", "World Bridge Games 2024 Women (Buenos Aires)"
        if ev.endswith("-M"):
            return "2024-WBG-Buenos_Aires", "World Bridge Games 2024 Mixed (Buenos Aires)"
        if ev.endswith("-S"):
            return "2024-WBG-Buenos_Aires", "World Bridge Games 2024 Seniors (Buenos Aires)"
        return "2024-WBG-Buenos_Aires", "World Bridge Games 2024 (Buenos Aires)"
    if "2025WBTC" in ev:
        return "2025-WBTC-Herning", sub_name("Herning", "2025", "World Bridge Teams 2025 (Herning)")
    return "WBF-Recent", event_raw


def clean_player_name(raw: str) -> str:
    s = raw.strip()
    # Fix common UTF-8-as-latin1 mojibake
    try:
        fixed = s.encode("latin-1").decode("utf-8")
        s = fixed
    except Exception:
        pass
    s = s.rstrip("_").strip()
    s = re.sub(r"\s+", " ", s)
    if not s or s.upper() in ("?", "-", "SOUTH", "NORTH", "EAST", "WEST", "PLAYER", "TBD", "TBA", "UNKNOWN"):
        return ""
    # If ALL CAPS (ignoring punctuation/spaces), convert to neat Title Case
    letters = [c for c in s if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        parts = []
        for tok in s.split(" "):
            if len(tok) == 1:
                parts.append(tok.upper())
            elif "-" in tok:
                parts.append("-".join(p.capitalize() for p in tok.split("-")))
            elif "'" in tok:
                parts.append("'".join(p.capitalize() for p in tok.split("'")))
            else:
                parts.append(tok.capitalize())
        s = " ".join(parts)
    return s


def parse_lin_hand(h_str: str):
    """Parse a BBO LIN hand string like 'SQJ972H75DT84CQ87' into (cards_set, pbn_str)."""
    h_str = h_str.strip().upper()
    suit_cards = {s: [] for s in SUITS}
    cur_suit = None
    for ch in h_str:
        if ch in SUITS:
            cur_suit = ch
        elif ch in RANK_VAL and cur_suit is not None:
            suit_cards[cur_suit].append(ch)
        elif ch == "1":
            # Occasionally '10' appears instead of 'T'
            continue
        elif ch == "0" and cur_suit is not None:
            suit_cards[cur_suit].append("T")
        elif ch in (" ", "\t", "\r", "\n"):
            continue
        else:
            return None
    cards = set()
    pbn_parts = []
    for s in SUITS:
        ranks_sorted = sorted(set(suit_cards[s]), key=lambda r: -RANK_VAL[r])
        pbn_parts.append("".join(ranks_sorted))
        for r in ranks_sorted:
            cards.add(s + r)
    return cards, ".".join(pbn_parts)


def cards_to_pbn(cards) -> str:
    by_s = {s: [] for s in SUITS}
    for c in cards:
        by_s[c[0]].append(c[1])
    return ".".join("".join(sorted(by_s[s], key=lambda r: -RANK_VAL[r])) for s in SUITS)


def parse_lin_md(md_str: str):
    """Parse BBO md|D<S>,<W>,<N>[,<E>]| into (dealer, hands_dict)."""
    md_str = md_str.strip()
    if not md_str or md_str[0] not in LIN_DEALER:
        return None
    dealer = LIN_DEALER[md_str[0]]
    parts = md_str[1:].split(",")
    if len(parts) < 3:
        return None
    order = ["S", "W", "N", "E"]
    hands = {}
    used = set()
    for i in range(3):
        parsed = parse_lin_hand(parts[i])
        if not parsed:
            return None
        cards, pbn = parsed
        if len(cards) != 13 or (cards & used):
            return None
        used |= cards
        hands[order[i]] = {"cards": cards, "pbn": pbn}
    if len(parts) >= 4 and parts[3].strip():
        parsed = parse_lin_hand(parts[3])
        if not parsed:
            return None
        cards, pbn = parsed
        if len(cards) != 13 or (cards & used):
            return None
        hands["E"] = {"cards": cards, "pbn": pbn}
    else:
        rem = FULL_DECK - used
        if len(rem) != 13:
            return None
        hands["E"] = {"cards": set(rem), "pbn": cards_to_pbn(rem)}
    if len(hands["N"]["cards"] | hands["E"]["cards"] | hands["S"]["cards"] | hands["W"]["cards"]) != 52:
        return None
    return dealer, hands


def parse_rs_entry(entry: str):
    """Parse an rs| entry like '4HE=', '5SEx-2', '3NN+1', '6DExx+1' -> (level, trump, dbl, decl, result) or None."""
    s = entry.strip()
    if not s or s.upper() in ("PASS", "P", "AP"):
        return None
    m = re.match(r"^([1-7])(N|NT|S|H|D|C)([NESW])(x{0,2})(=|[+-]\d+)$", s, re.I)
    if not m:
        return None
    level = int(m.group(1))
    tr = m.group(2).upper()
    trump = "NT" if tr in ("N", "NT") else tr
    decl = m.group(3).upper()
    dbl = m.group(4).upper()
    res_tok = m.group(5)
    target = 6 + level
    if res_tok == "=":
        result = target
    else:
        result = target + int(res_tok)
    if not (0 <= result <= 13):
        return None
    return level, trump, dbl, decl, result


def normalize_lin_bid(b: str) -> str | None:
    b = b.strip().rstrip("!").strip().upper()
    if not b:
        return None
    if b in ("P", "PASS", "-"):
        return "Pass"
    if b in ("D", "X", "DBL"):
        return "X"
    if b in ("R", "XX", "RDBL"):
        return "XX"
    m = re.match(r"^([1-7])(N|NT|S|H|D|C)$", b)
    if m:
        lv = m.group(1)
        st = m.group(2)
        if st in ("N", "NT"):
            return f"{lv}NT"
        return f"{lv}{st}"
    return None


def parse_auction_contract(raw_bids, dealer: str):
    """
    Walk BBO bids starting at dealer.
    Returns (cleaned_bids, level, trump, dbl, decl) or None.
    """
    if dealer not in SEATS or not raw_bids:
        return None
    cleaned = []
    for rb in raw_bids:
        nb = normalize_lin_bid(rb)
        if nb is None:
            return None
        cleaned.append(nb)

    # Walk bids tracking contract and first bidder of each strain per side
    d_idx = SEATS.index(dealer)
    last_contract = None  # (level, trump, side, idx)
    dbl = ""
    first_bidder = {}  # (side, trump) -> seat
    trailing_passes = 0
    end_idx = None

    for i, b in enumerate(cleaned):
        seat = SEATS[(d_idx + i) % 4]
        side = "NS" if seat in ("N", "S") else "EW"
        if b == "Pass":
            trailing_passes += 1
            if last_contract is not None and trailing_passes == 3:
                end_idx = i + 1
                break
            if last_contract is None and trailing_passes == 4:
                return None  # Passed out
        elif b == "X":
            if last_contract is None or last_contract[2] == side or dbl != "":
                return None
            dbl = "X"
            trailing_passes = 0
        elif b == "XX":
            if last_contract is None or last_contract[2] != side or dbl != "X":
                return None
            dbl = "XX"
            trailing_passes = 0
        else:
            m = re.match(r"^([1-7])(NT|S|H|D|C)$", b)
            if not m:
                return None
            lv = int(m.group(1))
            tr = m.group(2)
            last_contract = (lv, tr, side, i)
            dbl = ""
            trailing_passes = 0
            if (side, tr) not in first_bidder:
                first_bidder[(side, tr)] = seat

    if last_contract is None:
        return None
    if end_idx is not None:
        cleaned = cleaned[:end_idx]
    elif trailing_passes < 3:
        # Incomplete auction
        return None

    lv, tr, side, _ = last_contract
    decl = first_bidder[(side, tr)]
    return cleaned, lv, tr, dbl, decl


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


def simulate_lin_play(pc_cards, decl: str, hands, trump: str):
    """
    Strictly simulate chronological BBO pc| cards starting from decl's LHO.
    Validates card ownership AND follow-suit legality on every single card!
    Returns (seq, decl_tricks_won_so_far, had_error).
    """
    rem = {s: set(hands[s]["cards"]) for s in SEATS}
    cur_lead = SEATS[(SEATS.index(decl) + 1) % 4]
    seq = []
    decl_side = {"N", "S"} if decl in ("N", "S") else {"E", "W"}
    decl_tricks = 0
    had_error = False

    trick_plays = []
    for raw_c in pc_cards:
        c = raw_c.strip().upper()
        if len(c) == 3 and c[1:] == "10":
            c = c[0] + "T"
        if len(c) != 2 or c[0] not in SUITS or c[1] not in RANK_VAL:
            had_error = True
            break
        offset = len(trick_plays)
        seat = SEATS[(SEATS.index(cur_lead) + offset) % 4]
        if c not in rem[seat]:
            had_error = True
            break
        # Follow-suit legality check!
        if offset > 0:
            led_suit = trick_plays[0][1][0]
            if c[0] != led_suit and any(x[0] == led_suit for x in rem[seat]):
                had_error = True
                break
        rem[seat].remove(c)
        trick_plays.append((seat, c))
        seq.append((seat, c))
        if len(trick_plays) == 4:
            w = trick_winner(trick_plays, trump)
            if w in decl_side:
                decl_tricks += 1
            cur_lead = w
            trick_plays = []

    return seq, decl_tricks, had_error


def tokenize_lin(text: str):
    """Split LIN text into (tag, value) pairs."""
    tokens = []
    # LIN is tag|value|tag|value|...
    parts = text.split("|")
    i = 0
    n = len(parts)
    while i + 1 < n:
        tag = parts[i].strip()
        val = parts[i + 1]
        # Strip leading newlines/spaces from tag
        if "\n" in tag:
            tag = tag.splitlines()[-1].strip()
        tokens.append((tag.lower(), val))
        i += 2
    return tokens


def parse_lin_file(text: str, meta: dict):
    """Parse all Open/Closed room boards from a BBO .lin file."""
    tokens = tokenize_lin(text)
    vg_start_bd = 1
    rs_list = []
    # pn order: open S,W,N,E (0..3), closed S,W,N,E (4..7)
    pn_open = {"S": "", "W": "", "N": "", "E": ""}
    pn_closed = {"S": "", "W": "", "N": "", "E": ""}

    boards = []
    cur = None

    def flush():
        nonlocal cur
        if cur is not None:
            boards.append(cur)
            cur = None

    for tag, val in tokens:
        if tag == "vg":
            vg_parts = val.split(",")
            if len(vg_parts) >= 4 and vg_parts[3].strip().isdigit():
                vg_start_bd = int(vg_parts[3].strip())
        elif tag == "rs":
            rs_list = [x.strip() for x in val.split(",")]
        elif tag == "pn":
            names = [clean_player_name(x) for x in val.split(",")]
            if len(names) >= 4:
                for idx, seat in enumerate(["S", "W", "N", "E"]):
                    if names[idx]:
                        pn_open[seat] = names[idx]
            if len(names) >= 8:
                for idx, seat in enumerate(["S", "W", "N", "E"]):
                    if names[4 + idx]:
                        pn_closed[seat] = names[4 + idx]
        elif tag == "qx":
            flush()
            m = re.match(r"^([oc])(\d+)", val.strip(), re.I)
            if m:
                room = m.group(1).lower()
                bd_no = int(m.group(2))
                players = dict(pn_open if room == "o" else pn_closed)
                cur = {
                    "room": room,
                    "board_no": bd_no,
                    "players": players,
                    "md": None,
                    "bids": [],
                    "pcs": [],
                    "mc": None,
                    "lost_play_idx": None,
                }
        elif cur is not None:
            if tag == "md":
                cur["md"] = val
            elif tag == "mb":
                cur["bids"].append(val)
            elif tag == "pc":
                cur["pcs"].append(val)
            elif tag == "mc":
                v = val.strip()
                if v.isdigit():
                    cur["mc"] = int(v)
            elif tag == "nt":
                low = val.lower()
                if any(p in low for p in ("lost the play", "lost play", "lost the end", "missed the play")):
                    if cur["lost_play_idx"] is None:
                        cur["lost_play_idx"] = len(cur["pcs"])

    flush()

    # Validate and convert each board into a clean record
    folder, event_nice = classify_event(meta["event_raw"], meta["segment"])
    vid = meta["id"]
    records = []

    for b in boards:
        if not b["md"] or not b["bids"] or len(b["pcs"]) < 8:
            continue
        # Require all 4 real player names
        if any(not b["players"][s] for s in SEATS):
            continue

        md_parsed = parse_lin_md(b["md"])
        if not md_parsed:
            continue
        dealer, hands = md_parsed

        auc_parsed = parse_auction_contract(b["bids"], dealer)
        if not auc_parsed:
            continue
        cleaned_bids, level, trump, dbl, decl = auc_parsed
        target = 6 + level

        # Truncate play at operator "lost play" note if any
        pcs = b["pcs"]
        if b["lost_play_idx"] is not None:
            pcs = pcs[: b["lost_play_idx"]]
        if len(pcs) < 8:
            continue

        seq, decl_tricks_played, had_error = simulate_lin_play(pcs, decl, hands, trump)
        if len(seq) < 8:
            continue

        # Determine result: prefer mc|, else full 52-card play, and cross-check rs|
        result = None
        if b["mc"] is not None and 0 <= b["mc"] <= 13:
            result = b["mc"]
        elif len(seq) == 52 and not had_error:
            result = decl_tricks_played

        # Cross-check with rs| if present
        rs_idx = (b["board_no"] - vg_start_bd) * 2 + (0 if b["room"] == "o" else 1)
        rs_entry = None
        if 0 <= rs_idx < len(rs_list) and rs_list[rs_idx]:
            rs_entry = parse_rs_entry(rs_list[rs_idx])
        if rs_entry is not None:
            r_lv, r_tr, r_dbl, r_decl, r_res = rs_entry
            if (r_lv, r_tr, r_decl) != (level, trump, decl):
                # Auction/rs mismatch (e.g. operator undo/re-entry) -> skip!
                continue
            if result is None:
                result = r_res
            elif result != r_res:
                # Claim/rs mismatch -> skip!
                continue

        if result is None:
            continue

        # Sanity check: tricks won so far cannot exceed final result, and remaining tricks must suffice
        tricks_done = len(seq) // 4
        if decl_tricks_played > result:
            continue
        if decl_tricks_played + (13 - tricks_done) < result:
            continue

        auc = normalize_auction(cleaned_bids, dealer, decl)
        if not auc:
            continue

        records.append({
            "vid": vid,
            "room": b["room"],
            "board_no": str(b["board_no"]),
            "date": meta["date"],
            "event_raw": meta["event_raw"],
            "segment": meta["segment"],
            "folder": folder,
            "event_nice": event_nice,
            "players_orig": b["players"],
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


def rotate_seat(orig: str, declarer: str) -> str:
    d_idx = SEATS.index(declarer)
    o_idx = SEATS.index(orig)
    return SEATS[(o_idx + (2 - d_idx)) % 4]


def format_bid(b: str) -> str:
    up = b.strip().upper()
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
    if dealer not in SEATS or not bids:
        return None
    rot_dealer = rotate_seat(dealer, declarer)
    cleaned = [format_bid(b) for b in bids]
    opp_bids = []
    d_idx = SEATS.index(rot_dealer)
    for i, b in enumerate(cleaned):
        seat = SEATS[(d_idx + i) % 4]
        if seat in ("E", "W") and b not in ("Pass", ""):
            opp_bids.append((seat, b))
    return rot_dealer, cleaned, opp_bids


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
    """
    Find the best declarer-side divergence point where both tables played
    identically up to the decision point (preferring 5–10 cards remaining).
    """
    s1, s2 = winner["seq"], loser["seq"]
    dummy = SEATS[(SEATS.index(decl) + 2) % 4]

    # Method A: strict prefix match from Trick 1 (allowing inconsequential spot-card diffs < 9 on non-leads)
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

    if 4 <= div_idx < min_len and div_idx <= 36:
        seat1, c1 = s1[div_idx]
        seat2, c2 = s2[div_idx]
        if seat1 == seat2 and seat1 in (decl, dummy) and c1 != c2:
            if not (
                c1[0] == c2[0]
                and RANK_VAL[c1[1]] < RANK_VAL["9"]
                and RANK_VAL[c2[1]] < RANK_VAL["9"]
            ):
                # Ensure loser's card is also still in hand in winner's played prefix!
                played_set = {c for _, c in s1[:div_idx]}
                if c2 not in played_set and c2 in winner["hands"][seat1]["cards"]:
                    return div_idx, div_idx, "prefix"

    # Method B: exact shared position at trick boundary (e.g. minor transposition earlier)
    snaps1 = position_snapshots(s1, winner["hands"], trump)
    snaps2 = position_snapshots(s2, loser["hands"], trump)
    shared = []
    for sig, idx1 in snaps1.items():
        if sig in snaps2:
            idx2 = snaps2[sig]
            t_done = sig[0]
            cards_left = 13 - t_done
            if not (5 <= cards_left <= 10):
                continue
            played_set = {c for _, c in s1[:idx1]}
            for off in range(4):
                p1, p2 = idx1 + off, idx2 + off
                if p1 >= len(s1) or p2 >= len(s2):
                    break
                seat1, c1 = s1[p1]
                seat2, c2 = s2[p2]
                if seat1 != seat2:
                    break
                if c1 == c2:
                    played_set.add(c1)
                    continue
                if (
                    c1[0] == c2[0]
                    and RANK_VAL[c1[1]] < RANK_VAL["9"]
                    and RANK_VAL[c2[1]] < RANK_VAL["9"]
                ):
                    played_set.add(c1)
                    continue
                if seat1 in (decl, dummy):
                    if c2 not in played_set and c2 in winner["hands"][seat1]["cards"]:
                        shared.append((cards_left, p1, p2))
                break
    if shared:
        shared.sort(key=lambda x: (-x[0], x[1]))
        _, idx1, idx2 = shared[0]
        return idx1, idx2, "exact_position"

    return None


def main():
    print("Querying BBO Vugraph Archives for 2017–2025 World Championships...")
    all_matches = []
    seen_vids = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for month, rows in zip(TARGET_MONTHS, ex.map(search_bbo_month, TARGET_MONTHS)):
            print(f"  {month}: {len(rows)} WBF matches")
            for r in rows:
                if r["id"] not in seen_vids:
                    seen_vids.add(r["id"])
                    all_matches.append(r)

    print(f"Total unique WBF World Championship .lin files: {len(all_matches)}")
    print("Downloading and parsing .lin files in parallel...")

    def download_and_parse(meta):
        url = f"https://www.bridgebase.com/tools/vugraph_linfetch.php?id={meta['id']}"
        try:
            txt = fetch_url(url)
            return parse_lin_file(txt, meta)
        except Exception:
            return []

    all_records = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for recs in ex.map(download_and_parse, all_matches):
            all_records.extend(recs)
            done += 1
            if done % 250 == 0 or done == len(all_matches):
                print(f"  Processed {done}/{len(all_matches)} files -> {len(all_records)} valid board plays")

    print(f"Grouping {len(all_records)} valid board plays by (event_folder, deal, contract, declarer)...")
    groups = defaultdict(list)
    for r in all_records:
        fp = "|".join(r["hands"][s]["pbn"] for s in SEATS)
        key = (r["folder"], fp, r["level"], r["trump"], r["decl"])
        groups[key].append(r)

    print(f"Formed {len(groups)} groups. Mining divergence pairs...")
    raw_candidates = []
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
                # Must be distinct declarers (not duplicate upload of same table)
                if r1["players_orig"][decl] == r2["players_orig"][decl]:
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
                if not (4 <= cards_left <= 11):
                    continue
                if not made_vs_down and not (5 <= cards_left <= 8):
                    continue

                # Also verify loserCard is legal to play at div_idx in winner's prefix (follow-suit check!)
                lose_card = loser["seq"][div_idx_loser][1]
                div_seat_orig = winner["seq"][div_idx][0]
                if div_idx % 4 != 0:
                    trick_start = (div_idx // 4) * 4
                    led_suit = winner["seq"][trick_start][1][0]
                    played_by_seat = {c for s, c in winner["seq"][:div_idx] if s == div_seat_orig}
                    rem_seat = winner["hands"][div_seat_orig]["cards"] - played_by_seat
                    if lose_card not in rem_seat:
                        continue
                    if lose_card[0] != led_suit and any(c[0] == led_suit for c in rem_seat):
                        continue

                same_match = (winner["vid"] == loser["vid"])
                at_trick_start = (div_idx % 4 == 0)
                score = (
                    (55 if made_vs_down else 15)
                    + (35 if 5 <= cards_left <= 10 else 10)
                    + (10 if 5 <= cards_left <= 8 else 0)
                    + (25 if auc_label == "identical" else 15 if auc_label == "similar" else 5)
                    + (25 if level >= 6 else 14 if winner["target"] >= 9 else 4)
                    + (16 if at_trick_start else 8)
                    + (14 if match_kind == "prefix" else 8)
                    + (12 if same_match else 0)
                    + (winner["result"] - loser["result"]) * 5
                )
                if score > best_pair_score:
                    best_pair_score = score
                    best_pair = (winner, loser, div_idx, div_idx_loser, auc_label, score, made_vs_down)

        if not best_pair:
            continue

        seen_deal_fp.add(fp)
        winner, loser, div_idx, div_idx_loser, auc_label, pair_score, made_vs_down = best_pair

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
            return {rotate_seat(os, decl): rec["players_orig"][os] for os in SEATS}

        w_players = rot_players(winner)
        l_players = rot_players(loser)

        solve_target = winner["target"] if made_vs_down else winner["result"]
        contract_pretty = pretty_contract(winner["level"], winner["trump"], winner["dbl"])
        rot_dealer, auc_bids, _ = winner["auc"]
        l_rot_dealer, l_auc_bids, _ = loser["auc"]

        win_card = winner["seq"][div_idx][1]
        lose_card = loser["seq"][div_idx_loser][1]
        div_seat_rot = rotate_seat(winner["seq"][div_idx][0], decl)
        trick_no = (div_idx // 4) + 1
        cards_left = 13 - (div_idx // 4)

        w_slug = re.sub(r"[^a-z0-9]+", "", w_players["S"].lower())[:14] or "decl"
        cid = f"div-{folder[:18].lower()}-b{winner['board_no']}-{winner['vid']}-{w_slug}"
        url = f"https://www.bridgebase.com/tools/vugraph_linfetch.php?id={winner['vid']}"
        path_str = f"{folder}/bbo_{winner['vid']}_{winner['room']}{winner['board_no']}.lin"

        raw_candidates.append({
            "id": cid,
            "event": winner["event_nice"],
            "folder": folder,
            "boardNo": winner["board_no"],
            "path": path_str,
            "url": url,
            "contract": contract_pretty,
            "target": solve_target,
            "trump": winner["trump"],
            "isDoubled": bool(winner["dbl"]),
            "lead": "W",
            "north": north_pbn,
            "south": south_pbn,
            "pinnedEast": sorted(set(pinned_e)),
            "pinnedWest": sorted(set(pinned_w)),
            "playedCards": played_cards,
            "divIdx": div_idx,
            "trickNo": trick_no,
            "cardsLeft": cards_left,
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

    print(f"Found {len(raw_candidates)} total deduplicated divergence candidates!")

    # Select top MAX_CANDIDATES while ensuring balanced coverage across all championships
    raw_candidates.sort(key=lambda c: (-c["pairScore"], c["cardsLeft"], c["id"]))

    if len(raw_candidates) > MAX_CANDIDATES:
        by_folder = defaultdict(list)
        for c in raw_candidates:
            by_folder[c["folder"]].append(c)

        selected = []
        selected_ids = set()
        # First pass: guarantee up to 22 top deals per championship folder (7 folders * ~21 = ~150)
        quota = max(15, MAX_CANDIDATES // max(1, len(by_folder)))
        for fl in sorted(by_folder.keys()):
            for c in by_folder[fl][:quota]:
                selected.append(c)
                selected_ids.add(c["id"])
        # Second pass: fill remaining slots by highest pairScore overall
        for c in raw_candidates:
            if len(selected) >= MAX_CANDIDATES:
                break
            if c["id"] not in selected_ids:
                selected.append(c)
                selected_ids.add(c["id"])
        selected.sort(key=lambda c: (-c["pairScore"], c["cardsLeft"], c["id"]))
        candidates = selected[:MAX_CANDIDATES]
    else:
        candidates = raw_candidates

    # Deduplicate IDs if any collision
    seen_ids = set()
    for c in candidates:
        base_id = c["id"]
        k = 2
        while c["id"] in seen_ids:
            c["id"] = f"{base_id}-{k}"
            k += 1
        seen_ids.add(c["id"])

    OUT_JSON.write_text(json.dumps(candidates, indent=2))
    print(f"\nWrote {len(candidates)} candidates to {OUT_JSON}")

    ev_counts = Counter(c["event"] for c in candidates)
    print("\nBreakdown by Event:")
    for ev, cnt in ev_counts.most_common():
        print(f"  {cnt:3d}  {ev}")

    made_down = sum(1 for c in candidates if c["winnerResult"] >= c["target"] and c["loserResult"] < c["target"])
    in_5_10 = sum(1 for c in candidates if 5 <= c["cardsLeft"] <= 10)
    print(f"\nMake-vs-down swings: {made_down}/{len(candidates)}")
    print(f"5–10 cards left:     {in_5_10}/{len(candidates)}")
    print("\nTop 15 candidates:")
    for i, c in enumerate(candidates[:15], 1):
        print(
            f"  {i:2d}. [{c['event']} Bd {c['boardNo']}] {c['contract']:4s} T{c['trickNo']} ({c['cardsLeft']} left, {c['auctionSimilarity']}) "
            f"{c['winnerName']} {c['winnerCardPretty']} ({c['winnerResult']}) vs "
            f"{c['loserName']} {c['loserCardPretty']} ({c['loserResult']}) [score={c['pairScore']}]"
        )


if __name__ == "__main__":
    main()
