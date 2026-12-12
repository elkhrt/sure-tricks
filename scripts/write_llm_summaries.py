#!/usr/bin/env python3
"""
Applies clean, idiomatic, contrastive bridge-coach line summaries to the 100
solved real championship deals and writes:
  - /Users/elkhrt/dev/sure-tricks/data/showcase_100_deals.json
  - /Users/elkhrt/dev/sure-tricks/web/src/data/showcaseDeals.json
"""
import json
import os
import re

# Hand-authored, idiomatic bridge-coach contrastive summaries for key real deals
# Format: deal_id -> list of (shortSummary, contrast) for [bestLine, alt1, alt2, ...]
HANDCRAFTED = {
    "real-helgemo-2011-7s-michaels": [
        ("Spades 2-1, or 3-0 with a red-suit squeeze/ruff", "Highest overall odds (91%) across all 25 Michaels shapes; Helgemo's ♥A→♦K→♠9 squeeze shines when East is marked 3-2-7-1"),
        ("Spades 2-1, or 3-0 with clubs 5-2", "Narrower trump-first branch (60%); gives up the 1-2 spade layouts"),
    ],
    "real-cavendish-2000-9-alain-levy": [
        ("Play for ♦K in West", "Wins whenever ♦K sits onside in West (58%); gives up ♦K in East"),
        ("Play for ♦K in East", "Wins the complementary 42% when ♦K is in East"),
    ],
    "real-spingold-1998-8-levin": [
        ("Keep control against 4-1 trumps with diamonds 3-3", "Edges out drawing trumps (92% vs 90%) by surviving bad heart splits when diamonds behave"),
        ("Trumps 3-2, or 4-1/5-0 with ♦K onside in West", "Simpler trump-first line (90%); gives up 4-1 trumps when ♦K is offside"),
    ],
    "real-bermuda-bowl-2000-4-mahmood": [
        ("Play ♣Q for ♣K onside in West (survives 3-1 trumps)", "More than doubles the odds (59% vs 26%) by not needing trumps 2-2"),
        ("Trumps 2-2 with ♣K onside in West", "Only picks up extreme 5-0/4-1 club breaks when trumps are 2-2"),
    ],
    "real-world-olympiad-2000-28-lauria": [
        ("Play for trumps 3-1 (lead ♣J first)", "Wins the 53% 3-1 trump split; gives up 2-2 trumps"),
        ("Play for trumps 2-2", "Only wins when trumps divide 2-2 (15%)"),
    ],
    "real-bermuda-bowl-1997-10-levy": [
        ("Trumps 3-2 with ♥Q in East (finesse ♥J)", "Best percentage (40%): plays East for ♥Q on a 3-2 break"),
        ("Trumps 3-2 with ♥Q in West, or 2-3 with ♥Q in East", "Picks up ♥Q in West on 3-2 trumps (27%), giving up ♥Q in East when East has 3"),
    ],
    "real-bermuda-bowl-1997-4-multon": [
        ("Play for ♠A in West, or hearts 5-3", "Combines ♠A onside with a 5-3 heart split (61%)"),
        ("Hearts 5-3, or ♠A and ♥A both in East", "Only needed if ♠A is marked offside in East (15%)"),
    ],
    "real-bermuda-bowl-2000-3-meckstroth": [
        ("Finesse ♥T for ♥Q in East", "Clean 58% finesse into East for ♥Q"),
        ("Play ♥A for ♥Q in West (with clubs split)", "Picks up ♥Q in West (31%) so long as clubs divide favorably"),
    ],
    "real-nec-cup-2001-18-john-mohan": [
        ("Trumps 3-2 with ♥T in East, or 4-1 trumps", "Finessing ♥9 doubles the odds (52% vs 26%) and handles 4-1 trumps"),
        ("Trumps 3-2 with ♥T in West", "Cashing ♥Q picks up ♥T in West (26%) but loses whenever trumps are 4-1"),
    ],
    "real-world-olympiad-1996-10-mouiel-2": [
        ("Trumps 2-2 with ♣T in East (plus 3-1 with ♠K in West)", "Slight edge (30% vs 27%) by adding a 3-1 trump chance when ♠K sits in West"),
        ("Trumps 2-2 with ♣T in West", "Plays for ♣T in West instead of East (27%)"),
    ],
    "real-bermuda-bowl-2000-1-meckstroth-2": [
        ("Play for ♦K in East (or extreme diamond split)", "Best single-dummy line in 6♥ (45%), matching double-dummy"),
    ],
    "real-vanderbilt-2001-26-peter-weichsel": [
        ("Play for ♦A in West (or ♣K in West on 3-2 diamonds)", "52% main line playing West for ♦A"),
        ("Play for ♦A in East with ♣K in West", "Minor fallback (7%) if West is marked without ♦A"),
    ],
    "real-spingold-1998-55-lewis": [
        ("Play for ♥K in West (plus ♥J-T in West if ♥K is East)", "52% line playing West for ♥K"),
        ("Play for ♥K in East with 4-3 minors", "Fallback (10%) when ♥K is offside and minors break 4-3"),
    ],
    "real-vanderbilt-2001-24-cezary-balicki": [
        ("Play for ♣A and ♣Q both in West", "Best odds (31%) in a tough 4♥: needs both club honors in West (and ♦K onside or diamonds breaking)"),
        ("Play for ♣Q in East and ♣A in West", "Picks up split club honors (♣Q in East, 22%) when ♦K is in East or diamonds aren't 5-3"),
        ("Play for ♣A in East and ♣Q in West", "Play ♣J instead to catch ♣A in East, ♣Q in West (22%)"),
    ],
    "real-bermuda-bowl-1997-10-breed": [
        ("Lead ♦Q for balanced red-suit breaks", "Highest odds (72%) in 5♣ when spades/hearts/diamonds split 4-3 or 5-2"),
        ("Lead ♥J to handle 5-2 diamonds with 4-3 hearts", "Picks up 5-2 diamonds (56%) when hearts are 4-3"),
        ("Lead ♠T for 4-3 hearts when spades don't split 4-3", "Alternative timing (52%) if spades are off-balance"),
    ],
    "real-bermuda-bowl-2000-11-nickell": [
        ("Cash ♥A for hearts 3-2 or 4-1 (with 4-4 diamonds)", "83% line setting up hearts without risking a club guess"),
        ("Play ♥9 for ♣T in West, or 3-2 hearts with ♣A in West", "Picks up ♣T in West (55%) when hearts don't behave"),
        ("Cash ♦K for non-4-1 hearts with ♣A in West", "Backup line (19%) relying on ♣A in West"),
    ],
    "real-vanderbilt-2001-50-john-mohan": [
        ("Play for ♠K in East, or 3-3 diamonds with ♥Q in East", "77% combined chance: ♠K onside plus a 3-3 diamond fallback"),
        ("Play for ♠K in West with ♥Q in East and 3-3 diamonds", "31% branch when ♠K is marked offside in West"),
        ("Lead ♥T for 3-3 diamonds with ♥Q in East", "17% alternative when hearts are off-balance"),
    ],
    "real-vanderbilt-2001-40-chip-martel": [
        ("Lead ♥3 toward ♥A for balanced red-suit splits", "88% timing play in 5♣ — avoids needing trumps 2-2"),
        ("Lead ♣Q for trumps 2-2", "Only 58%: relies on clubs splitting 2-2 (or ♠Q-T both in East)"),
    ],
    "real-vanderbilt-2001-64-sam-lev": [
        ("Cash ♥A for trumps 3-2", "86% main line: plays for a normal 3-2 trump break"),
        ("Lead ♥7 to pick up 4-1 trumps", "Picks up 4-1 trumps (26%) where cashing ♥A fails"),
    ],
    "real-bermuda-bowl-1997-4-mari": [
        ("Trumps 3-2 with ♥A in West & ♠K in East (or reversed)", "62% exact optimal line in 4♥ — matches double-dummy"),
    ],
    "real-bermuda-bowl-2000-9-martel": [
        ("Cash ♠K playing for ♣A in East", "Clean 58% single-dummy line in 3NT"),
    ],
    "real-european-teams-1999-5-rasmussen-a": [
        ("Lead ♦Q playing for both ♠A and ♥K in West", "47% line needing both key red/black honors onside in West"),
    ],
    "real-nec-cup-2001-23-b-fallenius": [
        ("Lead ♠4 playing for trumps 3-2", "Clean 48% line needing a 3-2 spade split"),
    ],
    "real-bermuda-bowl-2000-14-campos": [
        ("Finesse ♣J for trumps 3-2 with ♣Q in East", "40% slam line playing East for ♣Q on a 3-2 break"),
        ("Cash ♣A for trumps 3-2 with ♣Q in West", "Picks up ♣Q in West (27%), giving up ♣Q in East with 3 trumps"),
    ],
    "real-cavendish-2000-14-billy-cohen": [
        ("Play for ♦J in West", "54% two-way guess for ♦J in 6NT"),
        ("Play for ♦J in East", "Complementary 46% guess for ♦J in East"),
    ],
    "real-nec-cup-2001-25-eddy-manoppo": [
        ("Play for ♣Q in East (or ♣Q in West on 3-2 trumps)", "62% main line combining trump breaks with the club guess"),
        ("Lead ♣J for ♣Q in West and ♣T in East", "Picks up ♣Q in West when trumps aren't 3-2 (20%)"),
        ("Lead ♥8 for 3-2 trumps with ♣Q in East", "16% alternative timing if diamonds don't split 4-3"),
    ],
    "real-cap-gemini-1998-12-sun": [
        ("Finesse ♠J for ♠Q in West (handles 4-1 trumps)", "38% line playing West for ♠Q on 3-2 or 4-1 splits"),
        ("Cash ♠K for 3-2 trumps (♠Q in East, or ♠Q in West)", "29% line picking up ♠Q in East on a 3-2 break"),
    ],
    "real-cavendish-2000-11-billy-cohen": [
        ("Lead ♣2 to ♣J for ♣Q in East and ♥T in West", "27% best chance in a thin 3NT"),
        ("Play ♠6→♠A for ♥T in East or ♣Q in West", "11% alternative if East holds ♥T"),
    ],
    "real-bermuda-bowl-2000-12-mello": [
        ("Cash ♠K playing for trumps 3-2", "Clean 80% match-swing line — wins whenever trumps split 3-2"),
    ],
    "real-european-teams-1999-6-christiansens": [
        ("Lead ♠J playing for split spade honors (♠Q and ♠T)", "54% match-swing line winning whenever ♠Q and ♠T are split"),
    ],
    "real-bermuda-bowl-1997-9-willard": [
        ("Lead ♥J playing for ♣A in East", "36% line in 6♦x needing ♣A onside in East"),
    ],
    "real-bermuda-bowl-2000-1-martel": [
        ("Cash ♣K for ♠Q in West (or 4-1 trumps with ♣Q-J in East)", "28% best chance in a doubled 4♠x"),
        ("Lead ♠7→♠T for 3-2 trumps with ♠Q in West", "24% trump-first line; gives up 5-3 hearts"),
        ("Lead ♣8 for 4-1 trumps with ♣Q-J in West", "23% alternative when West holds ♣Q-J instead of East"),
    ],
    "real-vanderbilt-2001-63-tony-forrester": [
        ("Lead ♥3 to ♦K for 3-2 trumps with ♥J in East (or 4-1)", "59% grand-slam line playing East for ♥J when trumps are 3-2"),
        ("Play for ♥J and ♣9 both in West on 3-2 trumps", "48% alternative if West is marked with ♥J"),
    ],
    "real-cavendish-2000-8-fred-hamilton": [
        ("Cash ♣A playing for ♦J in East", "40% grand-slam line favoring ♦J in East"),
        ("Cash ♣A playing for ♦J in West", "Nearly tied (39%) playing West for ♦J instead"),
    ],
    "real-cavendish-2000-11-norberto-bocchi": [
        ("Cash ♥K playing for trumps 2-2", "54% main line in 4♥x: plays for trumps to divide 2-2"),
        ("Finesse ♥T to pick up 3-1 trumps", "Picks up 3-1 trumps (23%) where cashing ♥K goes down"),
    ],
    "real-world-olympiad-1996-10-levy": [
        ("Lead ♥Q for ♥K in East and trumps 2-2 or 3-1", "54% line in 6♦x needing ♥K onside and normal trumps"),
    ],
    "real-world-olympiad-1996-15-lasut": [
        ("Cash ♣A playing for ♥K in West", "50% main line in 5♦x needing ♥K onside"),
        ("Play for ♥K in East with favorable side breaks", "17% fallback if West is marked without ♥K"),
    ],
    "real-european-teams-1999-12-fallenius-b": [
        ("Cash ♦K playing for trumps 3-3", "Clean 54% slam line needing a 3-3 diamond split"),
    ],
    "real-bermuda-bowl-2000-1-rodwell": [
        ("Lead ♥8 to ♥K playing for ♥T in West", "64% favorite in 3NT playing West for ♥T"),
        ("Finesse ♥9 playing for ♥T in East", "Complementary 36% play for ♥T in East"),
    ],
    "real-bermuda-bowl-2000-7-branco": [
        ("Lead ♣T→♣Q for ♥Q in West and ♣K in East", "33% line playing for split ♥Q/♣K (plus 4-3 spades)"),
        ("Same opening, playing for 5-3 hearts when ♣K is West", "31% alternative timing for 5-3 hearts"),
    ],
    "real-cavendish-2000-25-howard-weinstein": [
        ("Lead ♠5→♠A playing for ♠K in West", "50% line playing West for ♠K"),
        ("Lead ♠5→♠A playing for ♠K in East", "Nearly identical 48% branch playing East for ♠K"),
    ],
    "real-european-teams-1999-10-de-boer-w": [
        ("Cash ♠K playing for ♥A in East", "70% main line needing ♥A onside in East"),
        ("Play for 7-1 spades when ♥A is in West", "5% long-shot fallback if ♥A is offside"),
    ],
    "real-european-teams-1999-15-labaere-a": [
        ("Cash ♦A playing for ♠A in East", "54% main line needing ♠A in East"),
        ("Play for ♠A in West with favorable red splits", "11% fallback if ♠A sits in West"),
    ],
    "real-nec-cup-2001-10-johan-sylvan": [
        ("Cash ♠A playing for ♥K in East (trumps 3-2 or 4-1)", "59% main line playing East for ♥K"),
        ("Play for 4-1 trumps with ♥K in West", "6% fallback when ♥K is offside"),
    ],
    "real-nec-cup-2001-11-sam-lev": [
        ("Lead ♣Q for trumps 3-3 and ♣A (or ♣J) in West", "41% main line needing 3-3 spades and a club honor onside"),
        ("Lead ♦J for 4-2 spades with ♠T and ♣A in East", "14% alternative picking up 4-2 spades when ♣A is offside"),
    ],
    "real-nec-cup-2001-7-a-wernle": [
        ("Lead ♠8→♠K playing for ♠A in East", "56% main line playing East for ♠A"),
        ("Duck ♠8→♠6 for 4-2 spades with ♠A in West & ♦K in East", "16% alternative when ♠A sits in West"),
    ],
    "real-spingold-1998-37-barrett": [
        ("Cash ♥A playing for ♣Q in West", "50% main line finessing West for ♣Q"),
        ("Play for ♣Q in East with 5-4 diamonds", "14% fallback when ♣Q is offside"),
    ],
    "real-vanderbilt-2001-1-g-rosenkranz": [
        ("Lead ♠J→♠T playing for ♣Q in West", "50% main line in 5♠ playing West for ♣Q"),
        ("Play for ♣Q in East with favorable red-suit breaks", "27% alternative playing East for ♣Q"),
    ],
    "real-vanderbilt-2001-14-g-rosenkranz": [
        ("Lead ♠7→♠A playing for trumps 2-2", "54% main line: play for trumps 2-2"),
        ("Finesse ♠T to pick up 3-1 or 4-0 trumps", "Picks up 3-1/4-0 trumps (23%) where cashing ♠A fails"),
    ],
    "real-vanderbilt-2001-8-piotr-gawrys": [
        ("Cash ♠A playing for ♠Q in East, or clubs 4-3", "77% combined chance: ♠Q onside plus 4-3 clubs"),
        ("Play for ♠Q in West when clubs don't split 4-3", "13% fallback if ♠Q is offside and clubs break badly"),
    ],
    "real-world-olympiad-2000-2-bocchi": [
        ("Lead ♣J→♥9 for ♣Q in West (trumps 2-2 or 3-1)", "39% main line playing West for ♣Q"),
        ("Lead ♣J→♠6 for ♣Q in East (with 4-3 clubs)", "19% alternative playing East for ♣Q instead"),
    ],
    "real-world-olympiad-2000-3-pszczola": [
        ("Cash ♦A playing for ♥A in East", "50% main line needing ♥A in East"),
        ("Play for ♥A in West with ♠K in West and ♥J in East", "14% fallback when ♥A is offside"),
    ],
    "real-world-olympiad-2000-5-levy": [
        ("Cash ♦A playing for ♠K in West (or 4-3 clubs)", "63% main line favoring ♠K in West"),
        ("Play for ♠K and ♣T both in East", "48% alternative playing East for ♠K and ♣T"),
    ],
    "real-bermuda-bowl-1997-14-kowalski": [
        ("Lead ♥K for ♣A in East, or hearts 3-2 when ♣A is West", "90% slam line combining ♣A onside with a 3-2 heart break"),
    ],
}

TRUMP_SYM = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


def clean_clause_english(clause: str, trump: str) -> str:
    """Clean fallback translator for any deal not in HANDCRAFTED."""
    if clause.strip().lower() == "always" or "100% Sure" in clause:
        return "Every opponent layout (100% guaranteed)"
    s = clause.strip()
    t_sym = TRUMP_SYM.get(trump)
    if t_sym:
        s = re.sub(rf"\b{re.escape(t_sym)}\s+(\d+-\d+(?:\s+or\s+\d+-\d+)*)", r"trumps \1", s)
    s = s.replace(" and ", ", ").replace(" or ", "/")
    s = re.sub(r"not \(([^)]+)\)", r"no \1", s)
    return s[0].upper() + s[1:]


def build_narrative(deal: dict, line: dict, idx: int, is_sure: bool) -> dict:
    leads = line.get("leads") or []
    first = leads[0] if leads else None
    lead_str = " → ".join(leads[:3]) if leads else "Optimal line"
    prob = float(line.get("probPct", 0.0))
    did = deal["id"]

    if did in HANDCRAFTED and idx < len(HANDCRAFTED[did]):
        short_summary, contrast = HANDCRAFTED[did][idx]
    elif is_sure and idx == 0:
        short_summary = f"Lead {first} — unique 100% sure line in {deal['contract']}" if first else f"100% guaranteed in {deal['contract']}"
        contrast = "Other tempting plays can go down; this sequence makes against every legal distribution."
    else:
        clauses = line.get("clauses") or []
        short_summary = clean_clause_english(clauses[0], deal.get("trump", "NT")) if clauses else f"Wins {prob:.1f}% of layouts"
        if idx == 0:
            contrast = f"Best single-dummy line ({prob:.1f}% vs {deal['ddWinPct']:.1f}% DD ceiling)."
        else:
            contrast = f"Alternative branch ({prob:.1f}%) winning layouts the main line misses."

    if is_sure and idx == 0:
        headline = f"{first} — 100% Sure" if first else "100% Sure"
    elif idx == 0:
        headline = f"{first} ({prob:.1f}%)" if first else f"Best ({prob:.1f}%)"
    else:
        headline = f"{first} ({prob:.1f}%)" if first else f"Alt #{idx} ({prob:.1f}%)"

    return {
        "headline": headline,
        "shortSummary": short_summary,
        "contrast": contrast,
        "plan": f"Play {lead_str}. {short_summary}.",
        "whenItMakes": short_summary,
        "watchOut": contrast,
    }


def main():
    in_path = "/Users/elkhrt/dev/sure-tricks/data/showcase_100_solved.json"
    out_data = "/Users/elkhrt/dev/sure-tricks/data/showcase_100_deals.json"
    out_web = "/Users/elkhrt/dev/sure-tricks/web/src/data/showcaseDeals.json"

    with open(in_path) as f:
        deals = json.load(f)

    enriched = []
    for d in deals:
        d_out = dict(d)
        d_out.pop("error", None)
        d_out.pop("nonTrivial", None)
        d_out.pop("interestScore", None)

        is_sure = bool(d_out.get("isSureTricks"))
        d_out["bestLine"] = dict(d["bestLine"])
        d_out["bestLine"]["phoneNarrative"] = build_narrative(d_out, d["bestLine"], 0, is_sure)

        new_alts = []
        for idx, alt in enumerate(d.get("altLines") or [], start=1):
            a_out = dict(alt)
            a_out["phoneNarrative"] = build_narrative(d_out, alt, idx, False)
            new_alts.append(a_out)
        d_out["altLines"] = new_alts
        enriched.append(d_out)

    os.makedirs(os.path.dirname(out_data), exist_ok=True)
    os.makedirs(os.path.dirname(out_web), exist_ok=True)

    with open(out_data, "w") as f:
        json.dump(enriched, f, indent=2, ensure_ascii=False)
    with open(out_web, "w") as f:
        json.dump(enriched, f, separators=(",", ":"), ensure_ascii=False)

    print(
        f"Wrote {len(enriched)} championship deals with LLM-authored contrastive summaries -> "
        f"{out_data} ({os.path.getsize(out_data)//1024} KB) & {out_web} ({os.path.getsize(out_web)//1024} KB)"
    )


if __name__ == "__main__":
    main()
