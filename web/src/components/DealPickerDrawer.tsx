import React, { useEffect, useMemo, useState } from 'react';
import { BookOpen, Search, ShieldCheck, X } from 'lucide-react';
import rawDeals from '../data/showcaseDeals.json';
import type { ShowcaseDeal } from '../types';

export const SHOWCASE_DEALS = rawDeals as unknown as ShowcaseDeal[];

interface DealPickerDrawerProps {
  isOpen: boolean;
  activeDealId: string | null;
  onSelectDeal: (deal: ShowcaseDeal) => void;
  onClose: () => void;
  embedded?: boolean;
}

export const DealPickerDrawer: React.FC<DealPickerDrawerProps> = ({
  isOpen,
  activeDealId,
  onSelectDeal,
  onClose,
  embedded = false,
}) => {
  const [search, setSearch] = useState('');
  const [category, setCategory] = useState<string>('All');
  const [sureOnly, setSureOnly] = useState(false);

  // Clear stale search filter when reopening the drawer
  useEffect(() => {
    if (isOpen) {
      setSearch('');
    }
  }, [isOpen]);

  const categories = useMemo(() => {
    const set = new Set<string>();
    for (const d of SHOWCASE_DEALS) set.add(d.category);
    return ['All', ...Array.from(set)];
  }, []);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return SHOWCASE_DEALS.filter((d, idx) => {
      if (category !== 'All' && d.category !== category) return false;
      if (sureOnly && !d.isSureTricks) return false;
      if (!q) return true;
      const numStr = String(idx + 1);
      return (
        numStr === q ||
        `#${numStr}` === q ||
        d.title.toLowerCase().includes(q) ||
        d.contract.toLowerCase().includes(q) ||
        d.category.toLowerCase().includes(q) ||
        d.attribution.author.toLowerCase().includes(q) ||
        d.attribution.source.toLowerCase().includes(q) ||
        (d.bestLine.phoneNarrative?.shortSummary || d.biddingNote || '').toLowerCase().includes(q)
      );
    });
  }, [search, category, sureOnly]);

  if (!isOpen && !embedded) return null;

  const content = (
    <>
      {!embedded && (
        <div className="dp-header">
          <div className="dp-title">
            <BookOpen size={17} />
            <h3>{SHOWCASE_DEALS.length} Championship Deals</h3>
          </div>
          <button type="button" className="dp-close-btn" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>
      )}

      <div className="dp-controls">
          <div className="sc-search-wrap">
            <Search size={14} className="sc-search-icon" />
            <input
              type="text"
              className="sc-search-input"
              placeholder="Search Helgemo, Rosenberg, 3NT, slam..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            {search && (
              <button
                type="button"
                className="sc-search-clear"
                onClick={() => setSearch('')}
                aria-label="Clear search"
              >
                <X size={13} />
              </button>
            )}
          </div>
          <button
            type="button"
            className={`sc-sure-toggle ${sureOnly ? 'active' : ''}`}
            onClick={() => setSureOnly((v) => !v)}
          >
            <ShieldCheck size={13} />
            <span>Sure</span>
          </button>
        </div>

        <div className="sc-cat-strip">
          {categories.map((cat) => (
            <button
              key={cat}
              type="button"
              className={`sc-cat-chip ${category === cat ? 'active' : ''}`}
              onClick={() => setCategory(cat)}
            >
              {cat}
            </button>
          ))}
        </div>

        <div className="dp-list">
          {filtered.map((d) => {
            const dealNum = SHOWCASE_DEALS.findIndex((x) => x.id === d.id) + 1;
            const isSelected = d.id === activeDealId;
            return (
              <button
                key={d.id}
                type="button"
                className={`sc-card ${isSelected ? 'selected' : ''}`}
                onClick={() => {
                  onSelectDeal(d);
                  onClose();
                }}
              >
                <div className="sc-card-top">
                  <span className="dp-num-tag">#{dealNum}</span>
                  <span className="sc-contract-badge">{d.contract}</span>
                  <span className="sc-cat-tag">{d.category}</span>
                  {d.isSwing && <span className="dp-swing-tag">Swing</span>}
                  {d.isSureTricks ? (
                    <span className="sc-sure-badge">100% SURE</span>
                  ) : (
                    <span className="sc-pct-badge">{d.bestLine.probPct.toFixed(0)}%</span>
                  )}
                </div>
                <div className="sc-card-title">{d.title}</div>
                <div className="dp-summary-preview">
                  {d.bestLine.phoneNarrative?.shortSummary ||
                    d.bestLine.phoneNarrative?.whenItMakes ||
                    d.biddingNote}
                </div>
                <div className="sc-card-foot">
                  <span className="sc-card-author">{d.attribution.source}</span>
                  <span className="sc-card-dd-lbl">
                    {d.altLines.length > 0 ? `${d.altLines.length + 1} lines` : `DD ${d.ddWinPct.toFixed(0)}%`}
                  </span>
                </div>
              </button>
            );
          })}
          {filtered.length === 0 && (
            <div className="sc-empty">No matching championship deals.</div>
          )}
        </div>
    </>
  );

  if (embedded) {
    return <div className="mobile-embedded-deals">{content}</div>;
  }

  return (
    <div className="dp-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Choose Championship Deal">
      <div className="dp-drawer" onClick={(e) => e.stopPropagation()}>
        {content}
      </div>
    </div>
  );
};
