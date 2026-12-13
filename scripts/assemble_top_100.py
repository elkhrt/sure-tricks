#!/usr/bin/env python3
"""
Assembles the top 100 world-class showcase deals for Sure Tricks:
- Preserves our hand-crafted flagship deals (Helgemo 2011 7S, Saelensminde 5C, etc.)
- Selects the sharpest Pareto-optimal & strictly-suboptimal (with exact overtrick analysis)
  deals from data/batch_100_solved.json, strongly featuring 2016-2025 championships.
- Writes web/src/data/showcaseDeals.json and data/showcase_100_deals.json.
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/Users/elkhrt/dev/sure-tricks")
SUIT_SYM = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


def pretty_card(code: str) -> str:
    if not code or len(code) != 2:
        return code or ""
    return f"{SUIT_SYM.get(code[0], code[0])}{code[1]}"


def clean_player(name: str) -> str:
    s = (name or "").strip()
    if not s:
        return "Declarer"
    # Fix ALL-CAPS BBO handles like WOLFSON, HURD
    if s.isupper() and len(s) >= 3:
        s = s.title()
    return s


def deal_category(contract: str) -> str:
    m = re.match(r"^([1-7])(NT|♠|♥|♦|♣|S|H|D|C)", contract or "")
    if not m:
        return "3NT Contracts"
    lvl = int(m.group(1))
    strain = m.group(2)
    if lvl >= 6:
        return "Slams"
    if strain == "NT":
        return "3NT Contracts" if lvl >= 3 else "Partscores"
    if strain in ("♠", "♥", "S", "H"):
        return "Major-Suit Games" if lvl >= 4 else "Partscores"
    return "Minor-Suit Games" if lvl >= 5 else "Partscores"


def is_recent_event(event: str) -> bool:
    return any(str(y) in (event or "") for y in range(2016, 2028))


def format_clause_natural(clause: str, trump: str) -> str:
    s = (clause or "").strip()
    if not s or s == "always":
        return "every legal distribution"
    if trump in SUIT_SYM:
        t = SUIT_SYM[trump]
        s = re.sub(rf"{t}\s+(\d+-\d+(?:\s+or\s+\d+-\d+)*)", r"trumps \1", s)
    s = s.replace(" and ", ", ").replace(" or ", "/").replace("not (", "not ")
    s = s.replace(")", "")
    return s


def build_short_summary(line: dict, is_best: bool, trump: str, is_sure: bool) -> str:
    leads = line.get("leads") or []
    lead_str = ", ".join(leads[:2]) if leads else "Optimal line"
    prob = float(line.get("probPct", 0.0))
    clauses = line.get("clauses") or []
    if is_best:
        if is_sure or prob >= 99.95:
            return f"Plays {lead_str} — 100% guaranteed against every legal distribution."
        if clauses and clauses[0] != "always":
            c0 = format_clause_natural(clauses[0], trump)
            if len(c0) <= 85:
                return f"Plays {lead_str} ({prob:.1f}%) — wins on {c0}."
        return f"Highest-odds single-dummy line ({prob:.1f}%): {lead_str}."
    else:
        gains = line.get("gainsOverBestPct")
        gives = line.get("givesUpVsBestPct")
        if gains is not None and gives is not None and (gains > 0.05 or gives > 0.05):
            return f"Pareto alternative ({prob:.1f}%): gains +{gains:.1f}% over Best; gives up {gives:.1f}%."
        return f"Pareto alternative ({prob:.1f}%): {lead_str}."


def build_table_story(entry: dict) -> str:
    c = entry["candidate"]
    event = c.get("event") or "Championship Match"
    board = c.get("board")
    bd_part = f" (Board {board})" if board else ""
    contract = c.get("contract") or ""
    target = c.get("target", 9)
    div_trick = len(c.get("playedCards") or []) // 4 + 1
    w_name = clean_player(c.get("winnerName", "Declarer A"))
    l_name = clean_player(c.get("loserName", "Declarer B"))
    w_card = pretty_card(c.get("winnerCard", ""))
    l_card = pretty_card(c.get("loserCard", ""))
    w_res = c.get("winnerResult")
    l_res = c.get("loserResult")

    m_lvl = re.match(r"^([1-7])", contract)
    contract_tricks = int(m_lvl.group(1)) + 6 if m_lvl else target

    def res_str(r):
        if r is None:
            return ""
        diff = r - contract_tricks
        if diff == 0:
            return f"made {contract} ({r} tricks)"
        if diff > 0:
            return f"made {contract} +{diff} ({r} tricks)"
        return f"went down {-diff} ({r} tricks)"

    base = (
        f"In {event}{bd_part}, both tables reached {contract} and arrived at the same position at Trick {div_trick}. "
        f"{w_name} played {w_card} and {res_str(w_res)}, while {l_name} played {l_card} and {res_str(l_res)}."
    )

    cat = entry.get("category", "")
    wt = entry.get("winnerT")
    lt = entry.get("loserT")
    wt1 = entry.get("winnerT1")
    lt1 = entry.get("loserT1")
    best = entry["bestLine"]
    alts = entry.get("altLines") or []

    if cat == "pareto_both_table":
        alt_list = ", ".join(f"{(a['leads'][0] if a['leads'] else '?')} ({a['probPct']:.1f}%)" for a in alts[:2])
        return (
            f"{base} Both table plays sit on the single-dummy Pareto frontier: "
            f"the solver's top line is {best['leads'][0] if best['leads'] else '?'} ({best['probPct']:.1f}%), "
            f"with Pareto alternatives {alt_list}."
        )
    if cat == "pareto_multi":
        alt_list = ", ".join(f"{(a['leads'][0] if a['leads'] else '?')} ({a['probPct']:.1f}%)" for a in alts[:2])
        return (
            f"{base} Single-dummy analysis reveals genuine Pareto-optimal choices here: "
            f"{best['leads'][0] if best['leads'] else '?'} ({best['probPct']:.1f}%) vs {alt_list}."
        )
    if cat == "sure_tricks_miss":
        extra = ""
        if wt is not None and lt is not None and lt > 0:
            extra = f" {w_card} is 100% guaranteed for {target} tricks, whereas {l_card} scores {lt:.1f}% under uniform layout weights."
        else:
            extra = f" {w_card} is 100% guaranteed for {target} tricks against every legal distribution."
        if wt1 is not None and lt1 is not None:
            if lt1 == 0.0:
                extra += f" At {target + 1} tricks, {l_card} has 0.0% chance (vs {wt1:.1f}% for {w_card}), so {l_card} is genuinely strictly dominated here."
            elif lt1 > wt1 + 0.5:
                extra += f" Overtrick check: {l_card} did offer higher uniform odds of {target + 1} tricks ({lt1:.1f}% vs {wt1:.1f}%), trading guaranteed {target} tricks for an extra trick."
            elif lt1 < wt1 - 0.5:
                extra += f" Overtrick check: under uniform layout weights, {w_card} also scores higher for {target + 1} tricks ({wt1:.1f}% vs {lt1:.1f}%), though {l_card} could still win an extra trick on specific layouts."
            else:
                extra += f" Overtrick check: both lines score similarly for {target + 1} tricks ({wt1:.1f}% vs {lt1:.1f}%) under uniform weights."
        return base + extra
    if cat in ("strict_swing", "overtrick_tradeoff"):
        extra = ""
        if wt is not None and lt is not None and wt > 0 and lt > 0:
            extra = f" Under uniform layout weights at Target {target}, {w_card} scores {wt:.1f}% vs {l_card}'s {lt:.1f}%."
        if wt1 is not None and lt1 is not None:
            if lt1 > wt1 + 0.5:
                extra += f" Overtrick check: {l_card} offered higher uniform odds of {target + 1} tricks ({lt1:.1f}% vs {wt1:.1f}%)."
            elif wt1 > lt1 + 0.5:
                extra += f" Overtrick check: {w_card} also scored higher for {target + 1} tricks ({wt1:.1f}% vs {lt1:.1f}%) under uniform weights."
            elif wt1 == 0.0 and lt1 == 0.0:
                extra += f" Neither line has any single-dummy chance for {target + 1} tricks (0.0%)."
        return base + extra
    return base


def convert_solved_entry(entry: dict) -> dict:
    c = entry["candidate"]
    event = c.get("event") or "Championship Match"
    board = c.get("board")
    bd_suffix = f", Bd {board}" if board else ""
    w_name = clean_player(c.get("winnerName", "Declarer"))
    l_name = clean_player(c.get("loserName", "Opponent"))
    contract = c.get("contract") or ""
    trump = c.get("trump") or "NT"
    played = c.get("playedCards") or []
    cards_left = 13 - len(played) // 4
    trick_num = len(played) // 4 + 1
    is_sure = bool(entry.get("isSureTricks"))

    best_raw = entry["bestLine"]
    best_line = {
        "probPct": round(float(best_raw.get("probPct", 0.0)), 2),
        "layouts": str(best_raw.get("layouts", "0")),
        "leads": best_raw.get("leads") or [],
        "clauses": best_raw.get("clauses") or [],
        "failClauses": best_raw.get("failClauses") or [],
        "phoneNarrative": {
            "headline": f"{(best_raw.get('leads') or ['Optimal'])[0]} — 100% Sure"
            if is_sure
            else f"{(best_raw.get('leads') or ['Optimal'])[0]} ({float(best_raw.get('probPct', 0.0)):.1f}%)",
            "shortSummary": build_short_summary(best_raw, True, trump, is_sure),
            "contrast": f"{w_name} chose {pretty_card(c.get('winnerCard', ''))} ({c.get('winnerResult')} tricks) vs {l_name}'s {pretty_card(c.get('loserCard', ''))} ({c.get('loserResult')} tricks)",
            "plan": f"Play {', '.join((best_raw.get('leads') or [])[:3])}.",
            "whenItMakes": format_clause_natural((best_raw.get("clauses") or ["always"])[0], trump),
            "watchOut": f"At the table: {w_name} ({pretty_card(c.get('winnerCard', ''))}) vs {l_name} ({pretty_card(c.get('loserCard', ''))}).",
        },
    }

    alt_lines = []
    for a in (entry.get("altLines") or [])[:2]:
        al = a.get("leads") or []
        alt_lines.append({
            "probPct": round(float(a.get("probPct", 0.0)), 2),
            "layouts": str(a.get("layouts", "0")),
            "leads": al,
            "clauses": a.get("clauses") or [],
            "failClauses": a.get("failClauses") or [],
            "phoneNarrative": {
                "headline": f"{al[0] if al else 'Alt'} ({float(a.get('probPct', 0.0)):.1f}%)",
                "shortSummary": build_short_summary(a, False, trump, False),
                "contrast": f"Alternative ({float(a.get('probPct', 0.0)):.1f}%) vs Best ({best_line['probPct']:.1f}%)",
                "plan": f"Play {', '.join(al[:3])}.",
                "whenItMakes": format_clause_natural((a.get("clauses") or [""])[0], trump),
                "watchOut": "",
            },
        })

    players_raw = c.get("players") or {}
    players = {
        "W": clean_player(players_raw.get("W", "West")),
        "N": clean_player(players_raw.get("N", "North")),
        "E": clean_player(players_raw.get("E", "East")),
        "S": clean_player(players_raw.get("S", w_name)),
    }

    return {
        "id": c["id"],
        "title": f"{contract} — {w_name} vs {l_name} ({event}{bd_suffix})",
        "category": deal_category(contract),
        "event": event,
        "difficulty": "World Class",
        "contract": contract,
        "target": int(c["target"]),
        "sureTricks": int(entry.get("sureTricks", 0)),
        "north": c["north"],
        "south": c["south"],
        "oppCards": "",
        "trump": trump,
        "lead": c["lead"],
        "pinnedEast": c.get("pinnedEast") or [],
        "pinnedWest": c.get("pinnedWest") or [],
        "allowedEastShapes": None,
        "playedCards": played,
        "auction": c.get("auction"),
        "players": players,
        "tableStory": build_table_story(entry),
        "isSwing": bool(c.get("isSwing", True)),
        "isDoubled": "x" in contract.lower(),
        "actualResult": c.get("winnerResult"),
        "biddingNote": f"{event}{bd_suffix}. Trick {trick_num} ({cards_left} cards left).",
        "concept": "",
        "attribution": {
            "author": f"{w_name} vs {l_name}",
            "source": f"{event}{bd_suffix}",
            "url": c.get("sourceUrl") or "https://www.bridgebase.com/vugraph_archives/vugraph_archives.php",
        },
        "totalLayouts": str(entry.get("totalLayouts", "0")),
        "ddWinPct": round(float(entry.get("ddWinPct", 100.0)), 2),
        "ddDeadPct": round(float(entry.get("ddDeadPct", 0.0)), 2),
        "ddUnknownPct": round(float(entry.get("ddUnknownPct", 0.0)), 2),
        "isSureTricks": is_sure,
        "elapsedMs": int(entry.get("elapsedMs", 0)),
        "bestLine": best_line,
        "altLines": alt_lines,
    }


def main():
    with open(ROOT / "web/src/data/showcaseDeals.json") as f:
        existing = json.load(f)
    with open(ROOT / "data/batch_100_solved.json") as f:
        solved = json.load(f)

    # Start with our 11 hand-polished flagship deals (keep their hand-crafted narratives!)
    final_deals = []
    seen_hands = set()
    seen_ids = set()

    for d in existing[:11]:
        hk = (d["north"], d["south"])
        if hk in seen_hands:
            continue
        seen_hands.add(hk)
        seen_ids.add(d["id"])
        final_deals.append(d)

    # Filter solved pool for high-quality deals
    eligible = []
    for entry in solved:
        if entry.get("error"):
            continue
        cat = entry.get("category", "")
        if cat not in ("pareto_both_table", "pareto_multi", "sure_tricks_miss", "strict_swing", "overtrick_tradeoff"):
            continue
        c = entry["candidate"]
        hk = (c["north"], c["south"])
        if hk in seen_hands or c["id"] in seen_ids:
            continue
        # Require sensible bestLine prob (> 5%) and low DD unknown (< 30%)
        best_p = float(entry["bestLine"].get("probPct", 0.0))
        if best_p < 10.0 or float(entry.get("ddUnknownPct", 0.0)) > 30.0:
            continue
        # Score to prioritize recent (2016-2025), pareto_both_table, sure_tricks_miss, fast solve, and game/slam contracts
        recent_bonus = 40.0 if is_recent_event(c.get("event", "")) else 0.0
        cat_bonus = {
            "sure_tricks_miss": 300.0,
            "overtrick_tradeoff": 260.0,
            "pareto_both_table": 220.0,
            "strict_swing": 180.0,
            "pareto_multi": 100.0,
        }.get(cat, 0.0)
        exact_bonus = 25.0 if float(entry.get("ddUnknownPct", 0.0)) < 1.0 else (10.0 if float(entry.get("ddUnknownPct", 0.0)) < 10.0 else 0.0)
        swing_bonus = 20.0 if c.get("isSwing") else 0.0
        speed_bonus = 15.0 if int(entry.get("elapsedMs", 99999)) <= 3000 else (5.0 if int(entry.get("elapsedMs", 99999)) <= 12000 else 0.0)
        score = cat_bonus + recent_bonus + exact_bonus + swing_bonus + speed_bonus
        eligible.append((score, entry))

    eligible.sort(key=lambda x: -x[0])

    # Cap per-event count at 10 so we get rich tournament diversity across all 100 deals
    event_counts = Counter(d.get("event", "") for d in final_deals)
    for score, entry in eligible:
        if len(final_deals) >= 100:
            break
        c = entry["candidate"]
        hk = (c["north"], c["south"])
        if hk in seen_hands or c["id"] in seen_ids:
            continue
        ev = c.get("event", "")
        if event_counts[ev] >= 10:
            continue
        seen_hands.add(hk)
        seen_ids.add(c["id"])
        event_counts[ev] += 1
        final_deals.append(convert_solved_entry(entry))

    # If still under 100 (due to per-event cap), relax cap
    if len(final_deals) < 100:
        for score, entry in eligible:
            if len(final_deals) >= 100:
                break
            c = entry["candidate"]
            hk = (c["north"], c["south"])
            if hk in seen_hands or c["id"] in seen_ids:
                continue
            seen_hands.add(hk)
            seen_ids.add(c["id"])
            final_deals.append(convert_solved_entry(entry))

    for out_path in [ROOT / "web/src/data/showcaseDeals.json", ROOT / "data/showcase_100_deals.json"]:
        with open(out_path, "w") as f:
            json.dump(final_deals, f, ensure_ascii=False)

    pareto_n = sum(1 for d in final_deals if len(d.get("altLines") or []) > 0)
    sure_n = sum(1 for d in final_deals if d.get("isSureTricks"))
    recent_n = sum(1 for d in final_deals if is_recent_event(d.get("event", "")))
    print(f"Assembled {len(final_deals)} showcase deals:")
    print(f"  Pareto multi-line deals: {pareto_n}")
    print(f"  100% Sure-tricks misses: {sure_n}")
    print(f"  Recent (2016-2025):      {recent_n}")
    print(f"  By category:             {dict(Counter(d['category'] for d in final_deals))}")
    print(f"  Top events:              {Counter(d['event'] for d in final_deals).most_common(15)}")


if __name__ == "__main__":
    main()
