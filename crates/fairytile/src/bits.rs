//! Lane-independent layout for a vertical packed block.

/// Position of one field inside its packed column.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackedField {
    pub row: usize,
    pub offset: u32,
    pub crosses_word: bool,
}

/// A full block of WORD_BITS source rows and field_bits packed rows.
///
/// Each column is an independent bitstream. SIMD backends may process
/// columns together without changing this layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerticalBits {
    word_bits: usize,
    field_bits: usize,
}

impl VerticalBits {
    pub const fn new(word_bits: usize, field_bits: usize) -> Option<Self> {
        if !matches!(word_bits, 8 | 16 | 32 | 64) || field_bits == 0 || field_bits > word_bits {
            return None;
        }
        Some(Self {
            word_bits,
            field_bits,
        })
    }

    pub const fn word_bits(self) -> usize {
        self.word_bits
    }

    pub const fn field_bits(self) -> usize {
        self.field_bits
    }

    /// Map a source row to the packed word and offset for the start of its field.
    pub const fn field(self, source_row: usize) -> Option<PackedField> {
        if source_row >= self.word_bits {
            return None;
        }
        let position = source_row * self.field_bits;
        let offset = position % self.word_bits;
        Some(PackedField {
            row: position / self.word_bits,
            offset: offset as u32,
            crosses_word: offset + self.field_bits > self.word_bits,
        })
    }
}
