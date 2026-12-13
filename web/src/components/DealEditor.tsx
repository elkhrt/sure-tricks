import React from 'react';
import { AlertTriangle, Layers, Sparkles } from 'lucide-react';
import {
  DealValidation,
  isRedSuit,
  PLAYERS,
  PLAYER_SHORT,
  SUITS,
  SUIT_SYMBOL,
} from '../bridge';
import { PRESET_DEALS } from '../presets';
import type { PlayerName, TrumpName } from '../types';

interface DealEditorProps {
  selectedPresetId: string;
  onSelectPreset: (presetId: string) => void;
  north: string;
  south: string;
  oppCards: string;
  trump: TrumpName;
  lead: PlayerName;
  onChangeNorth: (val: string) => void;
  onChangeSouth: (val: string) => void;
  onChangeOppCards: (val: string) => void;
  onChangeTrump: (val: TrumpName) => void;
  onChangeLead: (val: PlayerName) => void;
  validation: DealValidation;
}

const TRUMPS: { value: TrumpName; label: string; red?: boolean }[] = [
  { value: 'NT', label: 'NT' },
  { value: 'S', label: '♠' },
  { value: 'H', label: '♥', red: true },
  { value: 'D', label: '♦', red: true },
  { value: 'C', label: '♣' },
];

export const DealEditor: React.FC<DealEditorProps> = ({
  selectedPresetId,
  onSelectPreset,
  north,
  south,
  oppCards,
  trump,
  lead,
  onChangeNorth,
  onChangeSouth,
  onChangeOppCards,
  onChangeTrump,
  onChangeLead,
  validation,
}) => {
  const activePreset = PRESET_DEALS.find((p) => p.id === selectedPresetId);
  const showOppPool = validation.handSize > 0 && validation.handSize < 13 || oppCards.trim().length > 0;

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Layers size={15} />
          Deal &amp; Contract
        </h2>
        <span className="badge">
          {validation.valid ? `${validation.handSize}-card deal` : 'Invalid'}
        </span>
      </div>

      {/* Preset Dropdown */}
      <div>
        <label className="field-label" htmlFor="preset-select">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
            <Sparkles size={13} color="var(--emerald-400)" />
            Preset Deals
          </span>
        </label>
        <select
          id="preset-select"
          className="select-input"
          value={selectedPresetId}
          onChange={(e) => onSelectPreset(e.target.value)}
        >
          {PRESET_DEALS.map((preset) => (
            <option key={preset.id} value={preset.id}>
              {preset.name} — {preset.subtitle}
            </option>
          ))}
          {selectedPresetId === 'custom' && (
            <option value="custom">Custom Deal (Edited)</option>
          )}
        </select>
        {activePreset && (
          <p className="preset-description">{activePreset.description}</p>
        )}
      </div>

      {/* North Hand */}
      <div className="hand-section">
        <label className="field-label" htmlFor="north-input">
          <span>North (Dummy) — PBN</span>
          <span>
            {validation.north.cards.length} cards · {validation.north.hcp} HCP
          </span>
        </label>
        <input
          id="north-input"
          type="text"
          className="text-input mono"
          value={north}
          onChange={(e) => onChangeNorth(e.target.value)}
          placeholder="AKQ2.JT9.876.543"
          spellCheck={false}
          autoCapitalize="characters"
          autoCorrect="off"
          autoComplete="off"
        />
        <div className="hand-preview" aria-label="North hand visual preview">
          {SUITS.map((s) => {
            const ranks = validation.north.suits[s];
            return (
              <div key={s} className="hand-preview-suit">
                <span className={`suit-sym ${isRedSuit(s) ? 'suit-red' : 'suit-black'}`}>
                  {SUIT_SYMBOL[s]}
                </span>
                <span className={ranks.length ? 'hand-preview-ranks' : 'hand-preview-void'}>
                  {ranks.length ? ranks.join('') : '—'}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* South Hand */}
      <div className="hand-section">
        <label className="field-label" htmlFor="south-input">
          <span>South (Declarer) — PBN</span>
          <span>
            {validation.south.cards.length} cards · {validation.south.hcp} HCP
          </span>
        </label>
        <input
          id="south-input"
          type="text"
          className="text-input mono"
          value={south}
          onChange={(e) => onChangeSouth(e.target.value)}
          placeholder="543.AK2.KQ2.AK2"
          spellCheck={false}
          autoCapitalize="characters"
          autoCorrect="off"
          autoComplete="off"
        />
        <div className="hand-preview" aria-label="South hand visual preview">
          {SUITS.map((s) => {
            const ranks = validation.south.suits[s];
            return (
              <div key={s} className="hand-preview-suit">
                <span className={`suit-sym ${isRedSuit(s) ? 'suit-red' : 'suit-black'}`}>
                  {SUIT_SYMBOL[s]}
                </span>
                <span className={ranks.length ? 'hand-preview-ranks' : 'hand-preview-void'}>
                  {ranks.length ? ranks.join('') : '—'}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Endgame Opponents Pool */}
      {showOppPool && (
        <div className="hand-section">
          <label className="field-label" htmlFor="opp-input">
            <span>Opponents Card Pool (Endgame PBN)</span>
            <span>
              {validation.oppCards.length} / {validation.handSize * 2} cards
            </span>
          </label>
          <input
            id="opp-input"
            type="text"
            className="text-input mono"
            value={oppCards}
            onChange={(e) => onChangeOppCards(e.target.value)}
            placeholder="QT765.QJT98.32."
            spellCheck={false}
          />
        </div>
      )}

      {/* Trump & Lead */}
      <div className="contract-row">
        <div>
          <div className="field-label">
            <span>Trump Suit</span>
          </div>
          <div className="segmented" role="group" aria-label="Trump suit">
            {TRUMPS.map((t) => (
              <button
                key={t.value}
                type="button"
                className={`seg-btn ${trump === t.value ? 'active' : ''} ${t.red ? 'suit-red' : ''}`}
                onClick={() => onChangeTrump(t.value)}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="field-label">
            <span>Opening Lead</span>
          </div>
          <div className="segmented" role="group" aria-label="Opening lead">
            {PLAYERS.map((p) => (
              <button
                key={p}
                type="button"
                className={`seg-btn ${lead === p ? 'active' : ''}`}
                onClick={() => onChangeLead(p)}
                title={`Opening lead by ${PLAYER_SHORT[p]}`}
              >
                {p}
              </button>
            ))}
          </div>
        </div>
      </div>

      {!validation.valid && validation.error && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>{validation.error}</span>
        </div>
      )}
    </section>
  );
};
