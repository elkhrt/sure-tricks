import React, { useMemo, useState } from 'react';
import { SlidersHorizontal, RotateCcw } from 'lucide-react';
import {
  DealValidation,
  isRedSuit,
  PossibleShape,
  SUITS,
  SUIT_SYMBOL,
} from '../bridge';
import type { PinOwner, TrumpName } from '../types';
import { CardChip } from './CardChip';

const INITIAL_SHAPES_LIMIT = 36;
const WEIGHT_STEPS = [0.1, 0.25, 0.5, 1, 2, 3, 5, 10];

function stepWeight(cur: number, dir: -1 | 1): number {
  let idx = WEIGHT_STEPS.findIndex((v) => Math.abs(v - cur) < 1e-6);
  if (idx === -1) {
    idx = WEIGHT_STEPS.findIndex((v) => v > cur);
    if (idx === -1) idx = WEIGHT_STEPS.length - 1;
  }
  const nextIdx = Math.max(0, Math.min(WEIGHT_STEPS.length - 1, idx + dir));
  return WEIGHT_STEPS[nextIdx];
}

function formatWeightLabel(w: number): string {
  if (w === 1) return '1×';
  return `${w}×`;
}

function formatShapeTuple(shape: [number, number, number, number]): string {
  return `${shape[0]}-${shape[1]}-${shape[2]}-${shape[3]}`;
}

function formatShapePct(pct: number): string {
  if (pct >= 0.95) return `${Math.round(pct)}%`;
  if (pct >= 0.05) return `${pct.toFixed(1)}%`;
  return '<0.1%';
}

interface ConstraintsPanelProps {
  validation: DealValidation;
  trump: TrumpName;
  pins: Record<string, PinOwner>;
  onCyclePin: (card: string) => void;
  onClearPins: () => void;
  eastSuitMin: [number, number, number, number];
  eastSuitMax: [number, number, number, number];
  onChangeEastSuitMin: (index: number, value: number) => void;
  onChangeEastSuitMax: (index: number, value: number) => void;
  onApplyShapePreset: (preset: 'clear' | 'balanced' | 'no-5-0-trump') => void;
  possibleShapes: PossibleShape[];
  excludedShapes: string[];
  shapeWeights: Record<string, number>;
  onToggleShape: (key: string) => void;
  onSetShapeWeight: (key: string, weight: number) => void;
  onResetShapeWeights: () => void;
  onIncludeAllShapes: () => void;
  onExcludeAllShapes: () => void;
  eastHcpMin: number;
  eastHcpMax: number;
  onChangeEastHcpMin: (val: number) => void;
  onChangeEastHcpMax: (val: number) => void;
}

export const ConstraintsPanel: React.FC<ConstraintsPanelProps> = ({
  validation,
  trump,
  pins,
  onCyclePin,
  onClearPins,
  eastSuitMin,
  eastSuitMax,
  onChangeEastSuitMin,
  onChangeEastSuitMax,
  onApplyShapePreset,
  possibleShapes,
  excludedShapes,
  shapeWeights,
  onToggleShape,
  onSetShapeWeight,
  onResetShapeWeights,
  onIncludeAllShapes,
  onExcludeAllShapes,
  eastHcpMin,
  eastHcpMax,
  onChangeEastHcpMin,
  onChangeEastHcpMax,
}) => {
  const [showAllShapes, setShowAllShapes] = useState(false);

  const excludedSet = useMemo(() => new Set(excludedShapes), [excludedShapes]);
  const allowedShapes = useMemo(
    () => possibleShapes.reduce((acc, s) => acc + (excludedSet.has(s.key) ? 0 : 1), 0),
    [possibleShapes, excludedSet],
  );
  const totalShapes = possibleShapes.length;
  const hasExcluded = allowedShapes < totalShapes;
  const hasCustomWeights = Object.keys(shapeWeights).length > 0;
  const weightedTotalMass = useMemo(
    () =>
      possibleShapes.reduce(
        (acc, s) => acc + (excludedSet.has(s.key) ? 0 : s.weight * (shapeWeights[s.key] ?? 1)),
        0,
      ),
    [possibleShapes, excludedSet, shapeWeights],
  );
  const visibleShapes =
    showAllShapes || totalShapes <= INITIAL_SHAPES_LIMIT
      ? possibleShapes
      : possibleShapes.slice(0, INITIAL_SHAPES_LIMIT);

  let eastPinCount = 0;
  let westPinCount = 0;
  for (const c of validation.oppCards) {
    if (pins[c] === 'E') eastPinCount++;
    else if (pins[c] === 'W') westPinCount++;
  }

  const totalOppHcp = validation.oppHcp;
  const clampedEastMin = Math.max(0, Math.min(eastHcpMin, 40));
  const clampedEastMax = Math.max(clampedEastMin, Math.min(eastHcpMax, 40));
  const westHcpMin = Math.max(0, totalOppHcp - clampedEastMax);
  const westHcpMax = Math.max(0, totalOppHcp - clampedEastMin);

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <SlidersHorizontal size={15} />
          Defender Constraints
        </h2>
        <span className={`badge ${allowedShapes > 0 ? 'badge-emerald' : 'badge-danger'}`}>
          {allowedShapes} {allowedShapes === 1 ? 'shape' : 'shapes'} allowed
        </span>
      </div>

      {/* (a) Pinned Cards */}
      <div className="constraint-block">
        <div className="constraint-subhead">
          <h3>Pinned Cards</h3>
          {(eastPinCount > 0 || westPinCount > 0) && (
            <button type="button" className="btn btn-sm btn-ghost" onClick={onClearPins}>
              <RotateCcw size={12} />
              Clear pins
            </button>
          )}
        </div>

        <div className="pin-legend">
          <span>Click to cycle:</span>
          <span>
            <span className="legend-dot" style={{ background: '#64748b' }} />
            Floating
          </span>
          <span style={{ color: 'var(--east-color)' }}>
            <span className="legend-dot" style={{ background: 'var(--east-color)' }} />
            East ({eastPinCount})
          </span>
          <span style={{ color: 'var(--west-color)' }}>
            <span className="legend-dot" style={{ background: 'var(--west-color)' }} />
            West ({westPinCount})
          </span>
        </div>

        {validation.valid ? (
          <div>
            {SUITS.map((suit) => {
              const cards = validation.oppBySuit[suit];
              if (cards.length === 0) return null;
              return (
                <div key={suit} className="pin-suit-row">
                  <span
                    className={`pin-suit-label ${isRedSuit(suit) ? 'suit-red' : 'suit-black'}`}
                  >
                    {SUIT_SYMBOL[suit]}
                  </span>
                  <div className="pin-cards-wrap">
                    {cards.map((card) => {
                      const owner = pins[card] ?? 'unknown';
                      const nextLabel =
                        owner === 'unknown' ? 'East' : owner === 'E' ? 'West' : 'Floating';
                      return (
                        <CardChip
                          key={card}
                          card={card}
                          pinOwner={owner}
                          onClick={() => onCyclePin(card)}
                          title={`Currently ${owner === 'unknown' ? 'Floating' : owner === 'E' ? 'East' : 'West'} — click to assign to ${nextLabel}`}
                        />
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <p style={{ fontSize: 12, color: 'var(--text-muted)', margin: 0 }}>
            Fix deal validation errors to pin opposing cards.
          </p>
        )}
      </div>

      {/* (b) Distribution / Shape Constraints */}
      <div className="constraint-block">
        <div className="constraint-subhead">
          <h3>East Suit Length Constraints</h3>
        </div>

        <div className="shape-presets">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onApplyShapePreset('clear')}
          >
            Clear shape filters
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onApplyShapePreset('balanced')}
          >
            East balanced
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onApplyShapePreset('no-5-0-trump')}
            disabled={trump === 'NT'}
            title={
              trump === 'NT'
                ? 'Select a trump suit to filter extreme trump splits'
                : 'Prevent East or West from holding 5+ cards with partner void in trump'
            }
          >
            No 5-0+ trump split
          </button>
        </div>

        <div className="shape-grid">
          {SUITS.map((suit, idx) => {
            const avail = validation.oppBySuit[suit].length;
            const minVal = eastSuitMin[idx];
            const maxVal = eastSuitMax[idx];
            const denom = Math.max(avail, 1);
            const leftPct = Math.min(100, (minVal / denom) * 100);
            const widthPct = Math.max(0, Math.min(100 - leftPct, ((maxVal - minVal) / denom) * 100));

            return (
              <div key={suit} className="shape-row">
                <span
                  className={isRedSuit(suit) ? 'suit-red' : 'suit-black'}
                  style={{ fontSize: 16, textAlign: 'center' }}
                >
                  {SUIT_SYMBOL[suit]}
                </span>
                <input
                  type="number"
                  className="num-input"
                  min={0}
                  max={avail}
                  value={minVal}
                  aria-label={`East minimum ${suit}`}
                  onChange={(e) => {
                    const v = Math.max(0, Math.min(avail, Number(e.target.value) || 0));
                    onChangeEastSuitMin(idx, v);
                  }}
                />
                <div className="range-bar-wrap" title={`East ${SUIT_SYMBOL[suit]}: ${minVal}..${maxVal} (of ${avail} available)`}>
                  <div
                    className="range-bar-fill"
                    style={{
                      left: `${leftPct}%`,
                      width: `${avail === 0 ? 0 : Math.max(widthPct, 4)}%`,
                    }}
                  />
                </div>
                <input
                  type="number"
                  className="num-input"
                  min={0}
                  max={avail}
                  value={maxVal}
                  aria-label={`East maximum ${suit}`}
                  onChange={(e) => {
                    const v = Math.max(0, Math.min(avail, Number(e.target.value) || 0));
                    onChangeEastSuitMax(idx, v);
                  }}
                />
                <span className="shape-max-cap">/{avail}</span>
              </div>
            );
          })}
        </div>

        {/* Possible Shapes Individual Toggles */}
        {validation.valid && (
          <div className="possible-shapes-section">
            <div className="possible-shapes-head">
              <div className="possible-shapes-title">
                <span>Possible Shapes</span>
                <span className="possible-shapes-count">
                  {allowedShapes} of {totalShapes} {totalShapes === 1 ? 'shape' : 'shapes'} active
                </span>
              </div>
              {totalShapes > 0 && (
                <div className="possible-shapes-actions">
                  {hasCustomWeights && (
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost possible-shapes-action-btn"
                      onClick={onResetShapeWeights}
                      title="Reset all shape frequency weights to 1×"
                    >
                      Reset 1×
                    </button>
                  )}
                  {hasExcluded && (
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost possible-shapes-action-btn"
                      onClick={onIncludeAllShapes}
                      title="Include all possible shapes"
                    >
                      All
                    </button>
                  )}
                  {allowedShapes > 0 && (
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost possible-shapes-action-btn"
                      onClick={onExcludeAllShapes}
                      title="Exclude all shapes to pick specific ones"
                    >
                      Clear
                    </button>
                  )}
                </div>
              )}
            </div>

            {totalShapes === 0 ? (
              <p className="possible-shapes-empty">
                No shapes match the current pins and suit-length limits.
              </p>
            ) : (
              <>
                <div className="possible-shapes-grid">
                  {visibleShapes.map((shape) => {
                    const isExcluded = excludedSet.has(shape.key);
                    const mult = shapeWeights[shape.key] ?? 1;
                    const westStr = formatShapeTuple(shape.west);
                    const eastStr = formatShapeTuple(shape.east);
                    const effPct =
                      !isExcluded && weightedTotalMass > 0
                        ? ((shape.weight * mult) / weightedTotalMass) * 100
                        : shape.probabilityPct;
                    const pctStr = formatShapePct(effPct);
                    return (
                      <div
                        key={shape.key}
                        className={`shape-chip ${isExcluded ? 'is-excluded' : 'is-included'} ${!isExcluded && mult !== 1 ? 'is-weighted' : ''}`}
                      >
                        <button
                          type="button"
                          className="shape-chip-main"
                          aria-pressed={!isExcluded}
                          onClick={() => onToggleShape(shape.key)}
                          title={`West ${westStr}, East ${eastStr} (${effPct.toFixed(1)}%) — click to ${isExcluded ? 'include' : 'exclude'}`}
                        >
                          <span className="shape-chip-west">W {westStr}</span>
                          <span className="shape-chip-east">
                            E {eastStr} · {pctStr}
                          </span>
                        </button>
                        {!isExcluded && (
                          <div
                            className="shape-weight-ctrl"
                            title="Adjust relative frequency weight of this layout"
                          >
                            <button
                              type="button"
                              className="shape-weight-btn"
                              disabled={mult <= WEIGHT_STEPS[0]}
                              onClick={() => onSetShapeWeight(shape.key, stepWeight(mult, -1))}
                              aria-label={`Decrease frequency of W ${westStr}`}
                            >
                              −
                            </button>
                            <span
                              className={`shape-weight-val ${mult !== 1 ? 'is-custom' : ''}`}
                            >
                              {formatWeightLabel(mult)}
                            </span>
                            <button
                              type="button"
                              className="shape-weight-btn"
                              disabled={mult >= WEIGHT_STEPS[WEIGHT_STEPS.length - 1]}
                              onClick={() => onSetShapeWeight(shape.key, stepWeight(mult, 1))}
                              aria-label={`Increase frequency of W ${westStr}`}
                            >
                              +
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                {totalShapes > INITIAL_SHAPES_LIMIT && (
                  <button
                    type="button"
                    className="btn btn-sm possible-shapes-expand-btn"
                    onClick={() => setShowAllShapes((prev) => !prev)}
                  >
                    {showAllShapes
                      ? `Show top ${INITIAL_SHAPES_LIMIT} shapes`
                      : `Show all ${totalShapes} shapes`}
                  </button>
                )}
              </>
            )}
          </div>
        )}
      </div>

      {/* (c) East HCP Range */}
      <div className="constraint-block">
        <div className="constraint-subhead">
          <h3>HCP Range</h3>
          <span style={{ fontSize: 11.5, color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>
            Total E+W: {totalOppHcp} HCP
          </span>
        </div>

        <div className="hcp-grid">
          <div className="hcp-box">
            <div className="hcp-box-title" style={{ color: 'var(--east-color)' }}>
              <span>East HCP</span>
              <span style={{ fontFamily: 'var(--font-mono)' }}>0–40</span>
            </div>
            <div className="hcp-inputs">
              <input
                type="number"
                className="num-input"
                min={0}
                max={40}
                value={eastHcpMin}
                aria-label="East minimum HCP"
                onChange={(e) =>
                  onChangeEastHcpMin(Math.max(0, Math.min(40, Number(e.target.value) || 0)))
                }
              />
              <span style={{ color: 'var(--text-muted)' }}>to</span>
              <input
                type="number"
                className="num-input"
                min={0}
                max={40}
                value={eastHcpMax}
                aria-label="East maximum HCP"
                onChange={(e) =>
                  onChangeEastHcpMax(Math.max(0, Math.min(40, Number(e.target.value) || 0)))
                }
              />
            </div>
          </div>

          <div className="hcp-box">
            <div className="hcp-box-title" style={{ color: 'var(--west-color)' }}>
              <span>West HCP (Mirrored)</span>
            </div>
            <div className="hcp-mirror-val">
              {westHcpMin} – {westHcpMax} HCP
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
