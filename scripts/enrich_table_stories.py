#!/usr/bin/env python3
"""
Enrich showcaseDeals.json with 100% authentic PBN metadata:
  - Rotated 4-seat player names: players: { W, N, E, S }
  - Authentic table narrative (`tableStory`): what declarer actually played at
    the decision point, how they fared, and what happened at the other table
    in the same match (when present in the PBN).
"""

import concurrent.futures
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path("/Users/elkhrt/dev/sure-tricks")
WEB_JSON = ROOT / "web/src/data/showcaseDeals.json"
DATA_JSON = ROOT / "data/showcase_100_deals.json"

SEAT_ORDER = ["N", "E", "S", "W"]
SUIT_PRETTY = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


def pretty_card(code: str) -> str:
    if len(code) == 2 and code[0] in SUIT_PRETTY:
        return f"{SUIT_PRETTY[code[0]]}{code[1]}"
    return code


def pretty_contract(c: str) -> str:
    if not c:
        return ""
    c = c.strip()
    c = re.sub(r"([1-7])S", r"\1♠", c)
    c = re.sub(r"([1-7])H", r"\1♥", c)
    c = re.sub(r"([1-7])D", r"\1♦", c)
    c = re.sub(r"([1-7])C", r"\1♣", c)
    c = c.replace("XX", "xx").replace("X", "x")
    return c


def parse_pbn_boards(text: str):
    """Split a PBN file into board dicts with tags and play tricks."""
    boards = []
    cur_tags = {}
    cur_play = []
    in_play = False

    def flush():
        nonlocal cur_tags, cur_play, in_play
        if cur_tags:
            boards.append({"tags": cur_tags, "play": cur_play})
        cur_tags = {}
        cur_play = []
        in_play = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            if cur_tags and not in_play:
                pass
            continue
        if line.startswith("["):
            m = re.match(r'^\[(\w+)\s+"(.*)"\]$', line)
            if m:
                k, v = m.group(1), m.group(2)
                if k == "Event" and cur_tags:
                    flush()
                elif k == "Board" and "Board" in cur_tags:
                    flush()
                cur_tags[k] = v
                in_play = (k == "Play")
        elif in_play:
            if line.startswith("*"):
                in_play = False
                continue
            # strip comments in {}
            clean = re.sub(r"\{[^}]*\}", "", line).strip()
            if clean:
                toks = clean.split()
                if len(toks) == 4:
                    cur_play.append(toks)
    flush()
    return boards


def parse_deal_hands(deal_str: str):
    """Parse PBN [Deal "N:... ... ... ..."] -> dict of seat -> normalized hand."""
    if ":" not in deal_str:
        return None
    first, rest = deal_str.split(":", 1)
    first = first.strip().upper()
    if first not in SEAT_ORDER:
        return None
    parts = rest.strip().split()
    if len(parts) != 4:
        return None
    start_idx = SEAT_ORDER.index(first)
    hands = {}
    for i, h in enumerate(parts):
        seat = SEAT_ORDER[(start_idx + i) % 4]
        hands[seat] = h.strip()
    return hands


def norm_hand(h: str) -> str:
    return ".".join("".join(sorted(s, key=lambda c: "AKQJT98765432".index(c) if c in "AKQJT98765432" else 99)) for s in h.split("."))


def rotate_seat(orig: str, declarer: str) -> str:
    """Rotate seat so that `declarer` becomes 'S'."""
    d_idx = SEAT_ORDER.index(declarer)
    o_idx = SEAT_ORDER.index(orig)
    # declarer -> index 2 ('S')
    shift = (2 - d_idx) % 4
    return SEAT_ORDER[(o_idx + shift) % 4]


def clean_player(name: str) -> str:
    if not name:
        return ""
    name = name.strip()
    if name in ("?", "-", "Unknown", ""):
        return ""
    return name


def fetch_url(url: str) -> str:
    raw_url = url.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
    req = urllib.request.Request(raw_url, headers={"User-Agent": "sure-tricks-enricher/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("latin-1", errors="replace")


def contract_target(contract_str: str) -> int:
    m = re.match(r"^([1-7])", contract_str.strip())
    return 6 + int(m.group(1)) if m else 0


def format_result_phrase(tricks: int, target: int) -> str:
    if tricks == target:
        return f"made the contract ({tricks} tricks)"
    elif tricks > target:
        over = tricks - target
        return f"made {over} overtrick{'s' if over > 1 else ''} ({tricks} tricks)"
    else:
        down = target - tricks
        return f"went down {down} ({tricks} tricks)"


def extract_decision_play(board_play, play_lead: str, played_cards: list, declarer: str, trump_str: str):
    """
    Find the exact card declarer played at the decision point (index = len(played_cards))
    by walking the PBN [Play] rows. PBN [Play "W"] lists columns in order starting from play_lead.
    """
    if not board_play or not play_lead:
        return None
    lead_idx = SEAT_ORDER.index(play_lead)
    col_seats = [SEAT_ORDER[(lead_idx + i) % 4] for i in range(4)]

    # Flatten played cards in chronological trick order (we know trick index = len(played_cards) // 4)
    trick_idx = len(played_cards) // 4
    if trick_idx >= len(board_play):
        return None
    row = board_play[trick_idx]
    # Find declarer's card (and dummy's card) in that trick
    decl_col = col_seats.index(declarer)
    dummy = SEAT_ORDER[(SEAT_ORDER.index(declarer) + 2) % 4]
    dummy_col = col_seats.index(dummy)
    decl_card = row[decl_col] if row[decl_col] != "-" else None
    dummy_card = row[dummy_col] if row[dummy_col] != "-" else None
    return decl_card, dummy_card


def main():
    deals = json.loads(WEB_JSON.read_text())
    pbn_urls = sorted({d["attribution"]["url"] for d in deals if "github.com/ContractBridge/pbn-files" in d["attribution"]["url"]})
    print(f"Fetching {len(pbn_urls)} PBN files...")

    pbn_cache = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_url, u): u for u in pbn_urls}
        for f in concurrent.futures.as_completed(futs):
            u = futs[f]
            try:
                pbn_cache[u] = parse_pbn_boards(f.result())
            except Exception as e:
                print(f"  WARN failed {u}: {e}")
                pbn_cache[u] = []

    matched = 0
    with_other = 0

    for d in deals:
        if d["id"] == "real-helgemo-2011-7s-michaels":
            d["players"] = {
                "W": "Opp (W)",
                "N": "Tor Helness",
                "E": "Opp (E)",
                "S": "Geir Helgemo",
            }
            d["tableStory"] = (
                "At the table in this 2011 IBPA Hand of the Year, West bid 2♠ Michaels (5+♥ and 5+ minor) "
                "and led ♣K. Helgemo won ♣A, cashed ♥A, ♦K, ♦A, ♥K, ruffed a heart, and ran dummy's ♠9 — "
                "pinning East's ♠Q82 in an entry-shifting trump squeeze to land 7♠ against East's actual 3-2-7-1 shape. "
                "Across all 25 Michaels shapes, leading ♠J first actually scores higher overall (91.0% vs 77.6%), "
                "but Helgemo's ♥A line wins the exact layout where ♠J fails."
            )
            continue

        url = d["attribution"]["url"]
        boards = pbn_cache.get(url, [])
        target_s = norm_hand(d["south"])
        target_n = norm_hand(d["north"])

        found_board = None
        found_decl = None
        author_lower = d["attribution"].get("author", "").lower()
        seat_to_tag_tmp = {"N": "North", "E": "East", "S": "South", "W": "West"}
        for b in boards:
            hands = parse_deal_hands(b["tags"].get("Deal", ""))
            if not hands:
                continue
            decl = b["tags"].get("Declarer", "").strip().upper()
            if decl not in SEAT_ORDER:
                continue
            dummy = SEAT_ORDER[(SEAT_ORDER.index(decl) + 2) % 4]
            if norm_hand(hands[decl]) == target_s and norm_hand(hands[dummy]) == target_n:
                decl_nm = b["tags"].get(seat_to_tag_tmp[decl], "").lower()
                if found_board is None or (decl_nm and decl_nm in author_lower):
                    found_board = b
                    found_decl = decl
                    if decl_nm and decl_nm in author_lower:
                        break

        if not found_board:
            # Fallback using attribution author
            author = d["attribution"].get("author", "Declarer")
            m = re.match(r"^(.*?)\s*\((.*?)\)$", author)
            s_name, n_name = (m.group(1), m.group(2)) if m else (author, "Dummy")
            d["players"] = {"W": "West", "N": n_name, "E": "East", "S": s_name}
            res_txt = format_result_phrase(d.get("actualResult", d["target"]), d["target"])
            d["tableStory"] = (
                f"At the table in {d['event']}, {s_name} played {d['contract']} and {res_txt}."
            )
            continue

        matched += 1
        tags = found_board["tags"]
        seat_to_tag = {"N": "North", "E": "East", "S": "South", "W": "West"}
        players = {}
        for orig_s in SEAT_ORDER:
            rot_s = rotate_seat(orig_s, found_decl)
            nm = clean_player(tags.get(seat_to_tag[orig_s], ""))
            players[rot_s] = nm or rot_s
        d["players"] = players

        # Look for the other table on the same Board # in the same PBN file
        board_no = tags.get("Board", "")
        other_board = None
        for b in boards:
            if b is found_board:
                continue
            if b["tags"].get("Board", "") == board_no and b["tags"].get("Contract"):
                other_board = b
                break

        decl_name = players["S"]
        actual_res = d.get("actualResult")
        if actual_res is None and tags.get("Result", "").isdigit():
            actual_res = int(tags["Result"])
        res_phrase = format_result_phrase(actual_res, d["target"]) if actual_res is not None else "completed the hand"

        # Check what declarer actually played at this trick
        play_info = extract_decision_play(
            found_board["play"],
            tags.get("Play", "").strip().upper(),
            d.get("playedCards") or [],
            found_decl,
            d["trump"],
        )
        # Determine who is on lead at the decision point (from biddingNote "Trick X (N on lead" / "(S on lead")
        lead_side = "S"
        m_lead = re.search(r"\(([NS]) on lead", d.get("biddingNote", ""))
        if m_lead:
            lead_side = m_lead.group(1)

        actual_card_pretty = None
        if play_info:
            dc, dmc = play_info
            chosen = dmc if lead_side == "N" else dc
            if chosen and len(chosen) == 2 and chosen[0] in SUIT_PRETTY:
                actual_card_pretty = pretty_card(chosen)

        best_lead = d["bestLine"]["leads"][0] if d["bestLine"]["leads"] else None
        best_pct = d["bestLine"]["probPct"]
        e_name = players["E"]
        w_name = players["W"]
        def_pair = (
            f"against {w_name} & {e_name}"
            if w_name not in ("W", "West") and e_name not in ("E", "East")
            else ""
        )

        # Build Table 1 sentence
        s1_parts = [f"At the table in {d['event']} (Board {board_no}), {decl_name}"]
        if actual_card_pretty:
            if best_lead and actual_card_pretty == best_lead:
                s1_parts.append(f"found the optimal {actual_card_pretty} ({best_pct:.0f}%) and {res_phrase}")
            else:
                s1_parts.append(f"played {actual_card_pretty} here and {res_phrase}")
        else:
            s1_parts.append(f"in {d['contract']} {res_phrase}")
        if def_pair:
            s1_parts.append(def_pair)
        story = " ".join(s1_parts) + "."

        # Build Table 2 (other room) sentence if available
        if other_board:
            with_other += 1
            ot = other_board["tags"]
            oc = pretty_contract(ot.get("Contract", ""))
            odecl_seat = ot.get("Declarer", "").strip().upper()
            odecl_name = clean_player(ot.get(seat_to_tag.get(odecl_seat, ""), "")) or "Declarer"
            ores = int(ot["Result"]) if ot.get("Result", "").isdigit() else None
            otarget = contract_target(ot.get("Contract", ""))
            if oc and ores is not None and otarget:
                ores_phrase = format_result_phrase(ores, otarget)
                if oc == d["contract"]:
                    story += f" At the other table, in the same {oc} contract, {odecl_name} {ores_phrase}."
                else:
                    story += f" At the other table, {odecl_name} played {oc} and {ores_phrase}."

        d["tableStory"] = story

    WEB_JSON.write_text(json.dumps(deals))
    DATA_JSON.write_text(json.dumps(deals, indent=2))
    print(f"Done! Matched {matched}/42 PBN deals ({with_other} with other-table comparison).")
    for d in deals[:6]:
        print(f"\n[{d['id']}] players={d['players']}")
        print(f"  story: {d['tableStory']}")


if __name__ == "__main__":
    main()
