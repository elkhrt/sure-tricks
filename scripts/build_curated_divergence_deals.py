#!/usr/bin/env python3
"""
Build the curated showcaseDeals.json from:
  1. Helgemo's 2011 7♠ IBPA Hand of the Year (classic showcase centerpiece)
  2. Verified world-class championship play-divergence deals from data/divergence_solved.json
     where two tables reached the same contract after an identical/similar auction,
     reached the exact same position, and diverged on a crucial declarer decision
     with different results — verified by our exact single-dummy solver.
"""

import json
import re
from pathlib import Path

ROOT = Path("/Users/elkhrt/dev/sure-tricks")
SOLVED_JSON = ROOT / "data/divergence_solved.json"
WEB_JSON = ROOT / "web/src/data/showcaseDeals.json"
DATA_JSON = ROOT / "data/showcase_100_deals.json"


def contract_target(contract_str: str) -> int:
    m = re.match(r"^([1-7])", contract_str.strip())
    return 6 + int(m.group(1)) if m else 0


def result_phrase(tricks: int, c_target: int) -> str:
    if tricks == c_target:
        return f"made the contract ({tricks} tricks)"
    elif tricks > c_target:
        ov = tricks - c_target
        return f"made {ov} overtrick{'s' if ov > 1 else ''} ({tricks} tricks)"
    else:
        dn = c_target - tricks
        return f"went down {dn} ({tricks} tricks)"


def nice_event(ev: str) -> str:
    ev = ev.replace("2000-CHINA CUP International Bridge Championship", "China Cup 2000")
    ev = ev.replace("1997-5th Forbo-Krommenie International Bridge Tournament", "Forbo-Krommenie 1997")
    return ev


def summarize_clauses(clauses: list[str], leads: list[str], prob_pct: float, is_sure: bool) -> str:
    lead_str = " → ".join(leads[:2]) if leads else "Optimal line"
    if is_sure:
        return f"Lead {lead_str} — 100% guaranteed against every legal distribution"
    if not clauses:
        return f"Play {lead_str} ({prob_pct:.1f}%)"
    # Clean compact summary from top 2 clauses
    c0 = clauses[0]
    if len(clauses) == 1:
        return f"Makes when {c0}"
    return f"Makes on {c0}; or {clauses[1]}"


def build_category(contract: str, target: int) -> str:
    if contract_target(contract) >= 12:
        return "Slams"
    if "NT" in contract:
        return "3NT Contracts"
    if "♠" in contract or "♥" in contract:
        return "Major Games"
    return "Minor Games"


# Authentic, PBN-verified "At the table" writeups explaining WHY each declarer's play
# succeeded or failed (actual E/W cards, breaks, over-ruffs, and bidding inferences).
CURATED_STORIES = {
    "div-1997-european_team-b2-seelensmindee": (
        "At both tables in European Champs 1997 (Board 2), West preempted 3♥ holding ♠A7 ♥QJ987654 ♦Q6 ♣T "
        "(only 2 spades and singleton ♣T) and led ♠A, ♠7 to East's ♠K, ♠J. "
        "Here at Trick 3, Sælensminde ruffed high with ♣Q, drew trumps, and dropped ♦Q6 doubleton to make 5♣. "
        "At the other table, Slipcevic ruffed low with ♣9 and ran straight into Lanzarotti's ♣T over-ruff for down 1. "
        "Note: without taking the 3♥ preempt into account, our solver's unconstrained best-odds line (pitching ♦T to ruff in dummy) "
        "actually fails at the table for the same reason — West is void in spades and over-ruffs dummy! "
        "Try setting East ♥ ≤ 3 in Constraints to reflect West's 3♥ preempt and watch ♣A take over."
    ),
    "div-1997-european_team-b23-gotheh": (
        "At both tables in European Champs 1997 (Board 23), West held ♣A932 and East held ♣T6, "
        "and the play reached the exact same 9-card position at Trick 5. "
        "Here, Hans Göthe led ♣K from dummy (establishing clubs cleanly without surrendering a cheap trick to East's ♣T) "
        "and made 3NT against S. & G. Tredinnick. "
        "At the other table, Antonio Francés led low ♣8 from dummy, losing tempo and going down 1."
    ),
    "div-2001-spring_nabc_-b31-mrosenberg": (
        "At both tables in Vanderbilt 2001 (Board 31), diamonds split 4-1 (♦Q singleton in West, ♦J753 in East) "
        "and clubs were ♣T65 in West vs ♣J843 in East. "
        "At Trick 6, Michael Rosenberg led ♣9 — preserving ♣Q as a flexible entry to cope with the 4-1 diamond break — "
        "and came home with 10 tricks against Balicki & Zmudzinski. "
        "At the other table, A. Petrunin led ♣Q, tangling his entries against the bad diamond split and collapsing to 7 tricks (-2)."
    ),
    "div-2001-european_team-b6-libermanr": (
        "At both tables in European Champs 2001 (Board 6), trumps split 3-2 with ♥KJ4 sitting offside in West (♥52 in East). "
        "At Trick 7, R. Liberman cashed ♥A (avoiding a cheap loss to West's ♥J and keeping trump control) to make 4♥. "
        "At the other table, A. Simons played low ♥6 into West's ♥KJ4, losing trump control and going down 1."
    ),
    "div-1997-11th_cap_gemi-b16-wang": (
        "At both tables in Cap Gemini 1997 (Board 16), trumps split 4-0 with ♦JT85 all in West (East void in diamonds) and ♥A74 in West. "
        "At Trick 7, Wang led ♦Q directly to tackle the 4-0 trump break and made 3♦ against Gitelman & Kokish. "
        "At the other table, Andrea Buratti exited ♥5 into West's ♥A and trump length, going down 1."
    ),
    "div-2001-european_team-b19-gromovandrei": (
        "At both tables in European Champs 2001 (Board 19), trumps split 4-1 (♥Q986 in West, singleton ♥4 in East) with ♦K97 in West. "
        "At Trick 7, Andrei Gromov cashed ♣A — the 100% sure-tricks play securing his club winners before touching diamonds — "
        "and made 4♥ against I. & D. Yadlin. "
        "At the other table, L. Andersson led ♦4, losing control against the 4-1 trump break and going down 2."
    ),
    "div-2000-china_cup_int-b10-lixin": (
        "At both tables in China Cup 2000 (Board 10), East held ♥Q4 doubleton while West held ♥T8732. "
        "In the 4-card ending at Trick 10, Janice Seamon-Molson took the higher-percentage heart finesse (♥J, 60%) "
        "and ran into East's offside ♥Q for down 2. "
        "At the other table, Li Xin played ♥K (the 40% drop) and felled East's ♥Q to bring home 4♠."
    ),
    "div-2001-15th_cap_gemi-b22-muller": (
        "At both tables in Cap Gemini 2001 (Board 22), spades split 5-1 (♠Q9865 in West, singleton ♠T in East) "
        "with ♣AT985 in West, dooming 3NT. "
        "At Trick 6, Bauke Muller switched to ♣4 to salvage 7 tricks (-2) against Lucena & Lambardi, "
        "while Geoff Hampson persisted with ♠3 into West's spade stack and went down 3 (6 tricks)."
    ),
    "div-2001-european_team-b14-teylounif": (
        "At both tables in European Champs 2001 (Board 14), West held ♣KQ98 and East held ♦K6 doubleton. "
        "At Trick 7, F. Teylouni led ♣2 from dummy to establish an extra club trick and made 11 tricks (+2) "
        "against Baldursson & Sigurhjartarson, while J. Pesonen played ♥T and settled for 10 tricks (+1)."
    ),
    "div-2000-11th_world_br-b21-jorgensen": (
        "At both tables in World Olympiad 2000 (Board 21), clubs split 3-1 with ♣Q63 in West and singleton ♣5 in East. "
        "At Trick 8, Jørgensen cashed ♣A (guaranteeing 6 sure tricks, -3) against Muller & De Boer, "
        "while Johan Sylvan finessed ♣J into West's ♣Q63 and dropped an extra trick to -4 (5 tricks)."
    ),
    "div-1998-acbl_open_int-b23-cayne": (
        "At both tables in USBC Trials 1998 (Board 23), East held ♦AT862 and West held ♦Q9 and ♣K952. "
        "At Trick 9, Jimmy Cayne led ♣8 to set up an endplay against East's ♦A for an overtrick (10 tricks) "
        "against Garner & Weinstein, while Dick Freeman exited ♦3 and settled for 9 tricks."
    ),
}


def main():
    existing = json.loads(WEB_JSON.read_text())
    helgemo = next((d for d in existing if d["id"] == "real-helgemo-2011-7s-michaels"), None)

    solved = json.loads(SOLVED_JSON.read_text())

    # Select only clean, verified divergence deals where the solver illuminates the exact decision
    selected = []
    for r in solved:
        if r.get("error"):
            continue
        c = r["candidate"]
        b = r["bestLine"]
        if b["probPct"] <= 0 or r["ddUnknownPct"] > 15.0:
            continue
        # Skip non-meaningful deals where winner played a different card than best AND no alts AND both equal sure tricks
        ev = nice_event(c["event"])
        b0 = b["leads"][0] if b["leads"] else ""
        w_card = c["winnerCardPretty"]
        l_card = c["loserCardPretty"]
        alts = r["altLines"]
        # Deduplicate altLines with same 2-card prefix as best or earlier alt
        dedup_alts = []
        seen_p = {tuple(b["leads"][:2])}
        for a in alts:
            p = tuple(a["leads"][:2])
            if p in seen_p:
                continue
            seen_p.add(p)
            dedup_alts.append(a)
        alt_firsts = {a["leads"][0] for a in dedup_alts if a.get("leads")}

        # Check equivalence (not just exact card string!) against best & alt leads
        # e.g. ♣Q and ♣A are touching equivalents in ♣AKQ94, so Bd 2 matches cleanly.
        all_line_leads = ([b0] if b0 else []) + list(alt_firsts)
        def matches_any_lead(card_pretty: str) -> bool:
            if not card_pretty:
                return False
            return any(
                ln_c == card_pretty or (ln_c and card_pretty[0] == ln_c[0])
                for ln_c in all_line_leads
            )

        direct_match = (
            matches_any_lead(w_card)
            or matches_any_lead(l_card)
            or (r["winnerSure"] is not None and r["loserSure"] is not None and r["winnerSure"] > r["loserSure"])
        )
        if not direct_match:
            continue

        c_target = contract_target(c["contract"])
        made_vs_down = (c["winnerResult"] >= c_target) and (c["loserResult"] < c_target)

        # Build crisp table-vs-table narrative
        auc_phrase = (
            "after an identical auction"
            if c["auctionSimilarity"] == "identical"
            else "after a similar auction"
        )
        w_res_str = result_phrase(c["winnerResult"], c_target)
        l_res_str = result_phrase(c["loserResult"], c_target)

        # Keep the table narrative grounded in the authentic historical plays & results
        # (without hardcoding static % numbers that could differ from live WASM or user constraint edits)
        w_e = c["players"].get("E", "East")
        w_w = c["players"].get("W", "West")
        def_str = (
            f" against {w_w} & {w_e}"
            if w_w not in ("W", "West") and w_e not in ("E", "East")
            else ""
        )

        story = CURATED_STORIES.get(
            c["id"],
            f"At both tables in {ev} (Board {c['boardNo']}), declarer reached {c['contract']} {auc_phrase} "
            f"and the play reached the exact same {c['cardsLeft']}-card position at Trick {c['trickNo']}. "
            f"Here, {c['winnerName']} played {w_card} and {w_res_str}{def_str}. "
            f"At the other table, {c['loserName']} played {l_card} and {l_res_str}.",
        )

        best_summary = summarize_clauses(b["clauses"], b["leads"], b["probPct"], r["isSureTricks"])
        best_line_obj = {
            "probPct": b["probPct"],
            "layouts": b["layouts"],
            "leads": b["leads"],
            "clauses": b["clauses"],
            "failClauses": b.get("failClauses", []),
            "phoneNarrative": {
                "headline": f"{b0} — 100% Sure" if r["isSureTricks"] else f"{b0} ({b['probPct']:.1f}%)",
                "shortSummary": best_summary,
                "contrast": (
                    f"{c['winnerName']} chose {w_card} ({c['winnerResult']} tricks) vs {c['loserName']}'s {l_card} ({c['loserResult']} tricks)"
                ),
                "plan": f"Play {' → '.join(b['leads'][:3])}. {best_summary}.",
                "whenItMakes": best_summary,
                "watchOut": f"At the table: {c['winnerName']} ({w_card}) vs {c['loserName']} ({l_card}).",
            },
        }

        alt_objs = []
        for a in dedup_alts[:2]:
            a0 = a["leads"][0] if a["leads"] else "Alt"
            asum = summarize_clauses(a["clauses"], a["leads"], a["probPct"], False)
            alt_objs.append({
                "probPct": a["probPct"],
                "layouts": a["layouts"],
                "leads": a["leads"],
                "clauses": a["clauses"],
                "failClauses": a.get("failClauses", []),
                "phoneNarrative": {
                    "headline": f"{a0} ({a['probPct']:.1f}%)",
                    "shortSummary": asum,
                    "contrast": f"Alternative line ({a['probPct']:.1f}%) vs {b0} ({b['probPct']:.1f}%)",
                    "plan": f"Play {' → '.join(a['leads'][:3])}. {asum}.",
                    "whenItMakes": asum,
                    "watchOut": "",
                },
            })

        title = f"{c['contract']} — {c['winnerName']} vs {c['loserName']} ({ev}, Bd {c['boardNo']})"
        # Bias strongly toward early divergence (fewer tricks played / more cards left) + made-vs-down swings
        rank_key = (
            1 if made_vs_down else 0,
            c["cardsLeft"],
            1 if len(alt_objs) > 0 else 0,
            1 if w_card == b0 else 0,
            c["pairScore"],
        )

        deal_obj = {
            "id": c["id"],
            "title": title,
            "category": "Match Swings" if made_vs_down else build_category(c["contract"], c["target"]),
            "event": ev,
            "difficulty": "World Class",
            "contract": c["contract"],
            "target": c["target"],
            "sureTricks": r["sureTricks"],
            "north": c["north"],
            "south": c["south"],
            "oppCards": "",
            "trump": c["trump"],
            "lead": c["lead"],
            "pinnedEast": c["pinnedEast"],
            "pinnedWest": c["pinnedWest"],
            "allowedEastShapes": None,
            "playedCards": c["playedCards"],
            "auction": c["auction"],
            "players": c["players"],
            "tableStory": story,
            "isSwing": made_vs_down,
            "isDoubled": c["isDoubled"],
            "actualResult": c["winnerResult"],
            "biddingNote": f"{ev}, Board {c['boardNo']}. Trick {c['trickNo']} ({c['divSeat']} to play; {c['cardsLeft']} cards left).",
            "concept": "",
            "attribution": {
                "author": f"{c['winnerName']} ({c['winnerPartner']}) vs {c['loserName']}",
                "source": f"{ev} · Board {c['boardNo']}",
                "url": c["url"],
            },
            "totalLayouts": r["totalLayouts"],
            "ddWinPct": r["ddWinPct"],
            "ddDeadPct": r["ddDeadPct"],
            "ddUnknownPct": r["ddUnknownPct"],
            "isSureTricks": r["isSureTricks"],
            "elapsedMs": r["elapsedMs"],
            "bestLine": best_line_obj,
            "altLines": alt_objs,
        }
        selected.append((rank_key, deal_obj))

    selected.sort(key=lambda x: x[0], reverse=True)
    final_deals = ([helgemo] if helgemo else []) + [d for _, d in selected]

    WEB_JSON.write_text(json.dumps(final_deals))
    DATA_JSON.write_text(json.dumps(final_deals, indent=2))
    print(f"Built {len(final_deals)} ultra-curated world-class divergence deals:")
    for i, d in enumerate(final_deals, 1):
        print(f"  {i:2d}. {d['title']} | best={d['bestLine']['leads'][:1]} {d['bestLine']['probPct']}% | alts={len(d['altLines'])}")
        print(f"      {d['tableStory']}")


if __name__ == "__main__":
    main()
