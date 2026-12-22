#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Suit index: Spades = 0, Hearts = 1, Diamonds = 2, Clubs = 3.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[repr(u8)]
pub enum Suit {
    Spades = 0,
    Hearts = 1,
    Diamonds = 2,
    Clubs = 3,
}

impl Suit {
    pub const ALL: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_usize(i: usize) -> Self {
        match i {
            0 => Suit::Spades,
            1 => Suit::Hearts,
            2 => Suit::Diamonds,
            _ => Suit::Clubs,
        }
    }

    pub fn from_char(c: char) -> Option<Self> {
        match c.to_ascii_uppercase() {
            'S' | '♠' => Some(Suit::Spades),
            'H' | '♥' => Some(Suit::Hearts),
            'D' | '♦' => Some(Suit::Diamonds),
            'C' | '♣' => Some(Suit::Clubs),
            _ => None,
        }
    }

    pub const fn symbol(self) -> char {
        match self {
            Suit::Spades => '♠',
            Suit::Hearts => '♥',
            Suit::Diamonds => '♦',
            Suit::Clubs => '♣',
        }
    }
}

/// Player around the table in clockwise order: North = 0, East = 1, South = 2, West = 3.
/// North & South are the declaring side; East & West are the defending side.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[repr(u8)]
pub enum Player {
    North = 0,
    East = 1,
    South = 2,
    West = 3,
}

impl Player {
    pub const ALL: [Player; 4] = [Player::North, Player::East, Player::South, Player::West];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_usize(i: usize) -> Self {
        match i & 3 {
            0 => Player::North,
            1 => Player::East,
            2 => Player::South,
            _ => Player::West,
        }
    }

    #[inline]
    pub const fn next(self) -> Self {
        Self::from_usize((self as usize) + 1)
    }

    #[inline]
    pub const fn partner(self) -> Self {
        Self::from_usize((self as usize) + 2)
    }

    #[inline]
    pub const fn is_declarer_side(self) -> bool {
        matches!(self, Player::North | Player::South)
    }

    #[inline]
    pub const fn is_defender(self) -> bool {
        matches!(self, Player::East | Player::West)
    }

    /// 0 for North, 1 for South. Panics if called on a defender.
    #[inline]
    pub const fn ns_index(self) -> usize {
        match self {
            Player::North => 0,
            Player::South => 1,
            _ => panic!("ns_index called on defender"),
        }
    }
}

/// Packed card: `suit * 13 + rank`, where rank 0 = '2', ..., 8 = 'T', 9 = 'J', 10 = 'Q', 11 = 'K', 12 = 'A'.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Card(pub u8);

impl Card {
    #[inline]
    pub const fn new(suit: Suit, rank: u8) -> Self {
        debug_assert!(rank < 13);
        Card((suit as u8) * 13 + rank)
    }

    #[inline]
    pub const fn suit(self) -> Suit {
        Suit::from_usize((self.0 / 13) as usize)
    }

    #[inline]
    pub const fn suit_idx(self) -> usize {
        (self.0 / 13) as usize
    }

    #[inline]
    pub const fn rank(self) -> u8 {
        self.0 % 13
    }

    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self.0 % 13)
    }

    pub fn parse(s: &str) -> Option<Self> {
        let mut chars = s.trim().chars();
        let c1 = chars.next()?;
        let c2 = chars.next()?;
        if chars.next().is_some() {
            return None;
        }
        if let (Some(suit), Some(rank)) = (Suit::from_char(c1), parse_rank(c2)) {
            return Some(Card::new(suit, rank));
        }
        if let (Some(rank), Some(suit)) = (parse_rank(c1), Suit::from_char(c2)) {
            return Some(Card::new(suit, rank));
        }
        None
    }
}

impl std::fmt::Display for Card {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.suit().symbol(), rank_char(self.rank()))
    }
}

pub fn parse_rank(c: char) -> Option<u8> {
    match c.to_ascii_uppercase() {
        '2' => Some(0),
        '3' => Some(1),
        '4' => Some(2),
        '5' => Some(3),
        '6' => Some(4),
        '7' => Some(5),
        '8' => Some(6),
        '9' => Some(7),
        'T' => Some(8),
        'J' => Some(9),
        'Q' => Some(10),
        'K' => Some(11),
        'A' => Some(12),
        _ => None,
    }
}

pub const fn rank_char(rank: u8) -> char {
    const CHARS: [char; 13] = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A'];
    CHARS[rank as usize]
}

/// 13-bit mask of ranks in a single suit (bit 0 = 2 .. bit 12 = A).
pub type SuitMask = u16;

pub const FULL_SUIT_MASK: SuitMask = 0x1FFF;

#[inline]
pub const fn top_rank(m: SuitMask) -> u8 {
    debug_assert!(m != 0);
    (15 - m.leading_zeros()) as u8
}

#[inline]
pub const fn low_rank(m: SuitMask) -> u8 {
    debug_assert!(m != 0);
    m.trailing_zeros() as u8
}

/// Parse a hand string like "AKQ2.JT9.876.543" (S.H.D.C) into `[SuitMask; 4]`.
pub fn parse_hand(s: &str) -> Result<[SuitMask; 4], String> {
    let parts: Vec<&str> = s.trim().split('.').collect();
    if parts.len() != 4 {
        return Err(format!("Expected 4 dot-separated suits, got '{}'", s));
    }
    let mut suits = [0u16; 4];
    for (i, part) in parts.iter().enumerate() {
        let p = part.trim();
        if p == "-" || p.is_empty() {
            continue;
        }
        for ch in p.chars() {
            let r = parse_rank(ch).ok_or_else(|| format!("Invalid rank '{}' in '{}'", ch, s))?;
            let bit = 1u16 << r;
            if suits[i] & bit != 0 {
                return Err(format!("Duplicate rank '{}' in suit {}", ch, i));
            }
            suits[i] |= bit;
        }
    }
    Ok(suits)
}

/// 320-bit bitset of valid East original shapes (max 280 possible shapes in any 52-card deal).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default)]
pub struct ShapeSet(pub [u64; 5]);

impl ShapeSet {
    pub const EMPTY: ShapeSet = ShapeSet([0; 5]);
    pub const MAX_SHAPES: usize = 320;

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3] | self.0[4]) == 0
    }

    /// If `self` has exactly one set bit, returns its shape index in O(1) (5-word register scan).
    #[inline(always)]
    pub const fn single_index(&self) -> Option<usize> {
        let mut word = 0u64;
        let mut base = 0usize;
        let mut i = 0usize;
        while i < 5 {
            let w = self.0[i];
            if w != 0 {
                if word != 0 {
                    return None;
                }
                word = w;
                base = i << 6;
            }
            i += 1;
        }
        if word != 0 && (word & word.wrapping_sub(1)) == 0 {
            Some(base + word.trailing_zeros() as usize)
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn is_disjoint(&self, other: &Self) -> bool {
        ((self.0[0] & other.0[0])
            | (self.0[1] & other.0[1])
            | (self.0[2] & other.0[2])
            | (self.0[3] & other.0[3])
            | (self.0[4] & other.0[4]))
            == 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < Self::MAX_SHAPES);
        self.0[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        debug_assert!(idx < Self::MAX_SHAPES);
        self.0[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    pub const fn contains(&self, idx: usize) -> bool {
        (self.0[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub const fn and(self, other: Self) -> Self {
        ShapeSet([
            self.0[0] & other.0[0],
            self.0[1] & other.0[1],
            self.0[2] & other.0[2],
            self.0[3] & other.0[3],
            self.0[4] & other.0[4],
        ])
    }

    #[inline]
    pub const fn or(self, other: Self) -> Self {
        ShapeSet([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
            self.0[4] | other.0[4],
        ])
    }

    #[inline]
    pub const fn and_not(self, other: Self) -> Self {
        ShapeSet([
            self.0[0] & !other.0[0],
            self.0[1] & !other.0[1],
            self.0[2] & !other.0[2],
            self.0[3] & !other.0[3],
            self.0[4] & !other.0[4],
        ])
    }

    #[inline]
    pub const fn count_ones(&self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
            + self.0[4].count_ones()
    }

    #[inline]
    pub fn iter_ones(&self) -> ShapeSetIter {
        ShapeSetIter {
            words: self.0,
            word_idx: 0,
        }
    }
}

pub struct ShapeSetIter {
    words: [u64; 5],
    word_idx: usize,
}

impl Iterator for ShapeSetIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.word_idx < 5 {
            let w = self.words[self.word_idx];
            if w != 0 {
                let tz = w.trailing_zeros() as usize;
                self.words[self.word_idx] = w & (w - 1);
                return Some((self.word_idx << 6) + tz);
            }
            self.word_idx += 1;
        }
        None
    }
}

/// Complete problem definition for the Sure Tricks Analyzer.
/// Supports both full 13-card deals and N-card endgames (1 <= N <= 13).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DealProblem {
    pub north: [SuitMask; 4],
    pub south: [SuitMask; 4],
    /// All opposing cards (East + West combined). For a full 13-card deal,
    /// this is `FULL_SUIT_MASK & !(north[i] | south[i])`.
    /// Specifying it explicitly allows arbitrary N-card endgames too.
    pub opp_cards: [SuitMask; 4],
    pub trump: Option<Suit>,
    pub lead: Player,
    /// Constraint (a): cards known to be held by East.
    pub pinned_east: [SuitMask; 4],
    /// Constraint (a): cards known to be held by West.
    pub pinned_west: [SuitMask; 4],
    /// Constraint (b): optional explicit list of allowed East suit-length tuples `[S, H, D, C]`.
    /// `None` means all mathematically possible shapes for East are allowed.
    pub allowed_east_shapes: Option<Vec<[u8; 4]>>,
}

impl DealProblem {
    /// Convenience constructor for a full 13-card deal with no constraints yet.
    pub fn full_deal(
        north: [SuitMask; 4],
        south: [SuitMask; 4],
        trump: Option<Suit>,
        lead: Player,
    ) -> Self {
        let mut opp_cards = [0u16; 4];
        for i in 0..4 {
            opp_cards[i] = FULL_SUIT_MASK & !(north[i] | south[i]);
        }
        Self {
            north,
            south,
            opp_cards,
            trump,
            lead,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        }
    }

    pub fn cards_per_hand(&self) -> u8 {
        self.north.iter().map(|m| m.count_ones() as u8).sum()
    }
}
