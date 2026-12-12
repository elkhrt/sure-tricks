#!/usr/bin/env python3
"""
Enriches the 100 Rust-verified real championship deals (`data/showcase_100_solved.json`)
with ultra-tight, contrastive phone-UI line descriptions (`shortSummary`, `contrast`,
`headline`, `plan`, `whenItMakes`, `watchOut`) and writes:
  - /Users/elkhrt/dev/sure-tricks/data/showcase_100_deals.json
  - /Users/elkhrt/dev/sure-tricks/web/src/data/showcaseDeals.json
"""
import json
import os
import re

TRUMP_SYM = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


def split_atoms(clause: str) -> list[str]:
    """Split a FlatClause on top-level ' and '."""
    return [a.strip() for a in re.split(r"\s+and\s+", clause.strip()) if a.strip()]


def tighten_atom(atom: str, trump: str) -> str:
    """Turn a single clause atom into razor-sharp bridge shorthand."""
    s = atom.strip()
    t_sym = TRUMP_SYM.get(trump)
    if t_sym:
        # e.g. "♠ 3-2" -> "trumps 3-2", "♠ 2-1 or 3-0" -> "trumps 2-1/3-0"
        s = re.sub(rf"^{re.escape(t_sym)}\s+(\d+-\d+(?:\s+or\s+\d+-\d+)*)$", r"trumps \1", s)
        s = re.sub(rf"not \({re.escape(t_sym)}\s+([^)]+)\)", r"not trumps \1", s)
    s = re.sub(r"\s+or\s+", "/", s)
    s = re.sub(r"not \(([^)]+)\)", r"not \1", s)
    s = s.replace(" in West", " in W").replace(" in East", " in E")
    return s


def summarize_clauses_tight(clauses: list[str], trump: str, is_sure: bool) -> str:
    """Distill a list of FlatClauses into a punchy 1-line bridge condition."""
    if is_sure:
        return "All layouts (100% sure)"
    if not clauses:
        return "Verified winning layouts"

    atom_lists = [split_atoms(c) for c in clauses]
    # Factor out atoms common to ALL clauses
    common = []
    if atom_lists:
        first = atom_lists[0]
        for a in first:
            if all(a in lst for lst in atom_lists[1:]):
                common.append(a)

    # Simplify remaining clauses after removing common atoms
    rem_strs = []
    for lst in atom_lists:
        rem = [tighten_atom(a, trump) for a in lst if a not in common]
        if rem:
            rem_strs.append(" & ".join(rem[:3]))

    common_tight = [tighten_atom(a, trump) for a in common]
    # Deduplicate rem_strs preserving order
    seen = set()
    uniq_rem = []
    for r in rem_strs:
        if r not in seen:
            seen.add(r)
            uniq_rem.append(r)

    if common_tight:
        head = ", ".join(common_tight[:3])
        if not uniq_rem:
            return head
        if len(uniq_rem) == 1:
            return f"{head} (with {uniq_rem[0]})"
        if len(uniq_rem) == 2:
            return f"{head} — if {uniq_rem[0]}, or {uniq_rem[1]}"
        return f"{head} (e.g. {uniq_rem[0]}, +{len(uniq_rem) - 1} more)"

    # No universal common atom: show top 1-2 sharpest clauses
    top = []
    for lst in atom_lists[:2]:
        tight = [tighten_atom(a, trump) for a in lst[:3]]
        top.append(" & ".join(tight))
    if len(clauses) == 1:
        return top[0]
    if len(clauses) == 2:
        return f"{top[0]}; or {top[1]}"
    return f"{top[0]}; or {top[1]} (+{len(clauses) - 2} more)"


def build_contrast(deal: dict, line: dict, other: dict | None, is_best: bool) -> str:
    """Contrast `line` directly against `other` using exact clause atom differences."""
    if not other:
        if deal.get("isSureTricks") and is_best:
            return "100% guaranteed — beats tempting alternatives that can fail."
        gap = max(0.0, float(deal.get("ddWinPct", 0.0)) - float(line.get("probPct", 0.0)))
        if gap < 0.05:
            return "Matches the double-dummy ceiling — no competing line wins more."
        return f"Best single-dummy line ({line['probPct']:.1f}% vs {deal['ddWinPct']:.1f}% DD)."

    trump = deal.get("trump", "NT")
    my_atoms = {tighten_atom(a, trump) for c in (line.get("clauses") or []) for a in split_atoms(c)}
    oth_atoms = {tighten_atom(a, trump) for c in (other.get("clauses") or []) for a in split_atoms(c)}

    # Prioritize honor location atoms ("in W"/"in E") and trump splits in the contrast!
    def atom_priority(a: str) -> tuple:
        is_honor = 0 if (" in W" in a or " in E" in a) else 1
        is_trump = 0 if "trumps" in a else 1
        is_not = 1 if a.startswith("not ") else 0
        return (is_honor, is_trump, is_not, len(a))

    only_mine = sorted(my_atoms - oth_atoms, key=atom_priority)
    only_other = sorted(oth_atoms - my_atoms, key=atom_priority)
    other_lead = "→".join((other.get("leads") or [])[:2]) or ("Alt #1" if is_best else "Best")

    if is_best:
        if only_mine and only_other:
            return f"vs {other_lead}: picks up {only_mine[0]}; gives up {only_other[0]}"
        if only_mine:
            return f"vs {other_lead}: adds {only_mine[0]}"
        if only_other:
            return f"vs {other_lead}: higher overall odds; gives up {only_other[0]}"
        return f"Outscores {other_lead} ({line['probPct']:.1f}% vs {other['probPct']:.1f}%)"
    else:
        if only_mine:
            # Find a real clause in `line` that contains `only_mine[0]` and pair it with a co-occurring atom (if any)
            primary = only_mine[0]
            cond = primary
            for c in (line.get("clauses") or []):
                atoms_c = [tighten_atom(a, trump) for a in split_atoms(c)]
                if primary in atoms_c:
                    co = [a for a in atoms_c if a != primary and a not in oth_atoms]
                    if not co:
                        co = [a for a in atoms_c if a != primary]
                    if co and len(primary) + len(co[0]) < 36:
                        cond = f"{primary}, so long as {co[0]}"
                    break
            return f"Pick up {cond} (where {other_lead} fails)"
        return f"Alternative branch ({line['probPct']:.1f}% vs {other['probPct']:.1f}%)"


def build_narrative(deal: dict, line: dict, rank_idx: int, compare_line: dict | None) -> dict:
    leads = line.get("leads") or []
    prob = float(line.get("probPct", 0.0))
    dd_pct = float(deal.get("ddWinPct", 0.0))
    is_sure = bool(deal.get("isSureTricks")) and rank_idx == 0
    trump = deal.get("trump", "NT")
    lead_str = " → ".join(leads[:3]) if leads else "Optimal line"
    first_lead = leads[0] if leads else None

    short_summary = summarize_clauses_tight(line.get("clauses") or [], trump, is_sure)
    contrast = build_contrast(deal, line, compare_line, rank_idx == 0)

    if is_sure:
        headline = f"{first_lead} — 100% Sure" if first_lead else "100% Sure"
    elif rank_idx == 0:
        headline = f"{first_lead} ({prob:.1f}%)" if first_lead else f"Best Line ({prob:.1f}%)"
    else:
        headline = f"{first_lead} ({prob:.1f}%)" if first_lead else f"Alt #{rank_idx} ({prob:.1f}%)"

    plan = f"Play {lead_str}. Wins on: {short_summary}."
    when_it_makes = short_summary
    watch_out = contrast

    return {
        "headline": headline,
        "shortSummary": short_summary,
        "contrast": contrast,
        "plan": plan,
        "whenItMakes": when_it_makes,
        "watchOut": watch_out,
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

        alts_raw = d.get("altLines") or []
        first_alt = alts_raw[0] if alts_raw else None

        d_out["bestLine"] = dict(d["bestLine"])
        d_out["bestLine"]["phoneNarrative"] = build_narrative(d, d["bestLine"], 0, first_alt)

        new_alts = []
        for idx, alt in enumerate(alts_raw, start=1):
            a_out = dict(alt)
            a_out["phoneNarrative"] = build_narrative(d, alt, idx, d["bestLine"])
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
        f"Enriched {len(enriched)} real championship deals -> {out_data} ({os.path.getsize(out_data)//1024} KB) "
        f"& {out_web} ({os.path.getsize(out_web)//1024} KB)"
    )
    print("\nSample tight contrastive descriptions:")
    shown = 0
    for d in enriched:
        if d["altLines"]:
            print(f"  [{d['title']}]")
            print(f"    BEST {d['bestLine']['phoneNarrative']['headline']}: {d['bestLine']['phoneNarrative']['shortSummary']}")
            print(f"      -> {d['bestLine']['phoneNarrative']['contrast']}")
            for a in d["altLines"][:2]:
                print(f"    ALT  {a['phoneNarrative']['headline']}: {a['phoneNarrative']['shortSummary']}")
                print(f"      -> {a['phoneNarrative']['contrast']}")
            shown += 1
            if shown >= 5:
                break


if __name__ == "__main__":
    main()
