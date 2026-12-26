//! Protocol buffers as they are stored: a message is a row of numbered fields.

use crate::onnx::{Budget, Result, error};

/// One field's value. What it means depends on the message it is in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Field<'a> {
    Varint(u64),
    Fixed64([u8; 8]),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
}

/// Goes through the fields of a message.
pub struct Fields<'a> {
    rest: &'a [u8],
    len: usize,
    start: usize,
}

impl<'a> Fields<'a> {
    pub fn of(message: &'a [u8]) -> Self {
        Self {
            rest: message,
            len: message.len(),
            start: 0,
        }
    }

    /// The number and value of the next field, or `None` at the end.
    pub fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.rest.is_empty() {
            return Ok(None);
        }
        self.start = self.len - self.rest.len();
        let key = varint(&mut self.rest).map_err(|mut error| {
            error.offset = Some(self.start);
            error
        })?;
        let field = self.read_value(key).map_err(|mut error| {
            error.offset = Some(self.start);
            error.field_path.push(key >> 3);
            error
        })?;
        Ok(Some((key >> 3, field)))
    }

    pub fn read(
        &self,
        number: u64,
        field: Field<'a>,
        parse: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        parse().map_err(|mut error| {
            let offset = match (error.offset, field) {
                (Some(offset), Field::Bytes(bytes)) => {
                    self.len - self.rest.len() - bytes.len() + offset
                }
                _ => self.start,
            };
            error.offset = Some(offset);
            error.field_path.insert(0, number);
            error
        })
    }

    fn read_value(&mut self, key: u64) -> Result<Field<'a>> {
        let number = key >> 3;
        if !(1..(1 << 29)).contains(&number) {
            return error(format!("invalid protobuf field number {number}"));
        }
        let field = match key & 7 {
            0 => Field::Varint(varint(&mut self.rest)?),
            1 => Field::Fixed64(self.array()?),
            2 => {
                let len = varint(&mut self.rest)?;
                let taken = usize::try_from(len)
                    .ok()
                    .and_then(|len| self.rest.split_at_checked(len));
                let Some((bytes, rest)) = taken else {
                    return error("the file ends in the middle of a field");
                };
                self.rest = rest;
                Field::Bytes(bytes)
            }
            5 => Field::Fixed32(self.array()?),
            other => return error(format!("this is not an ONNX file (wire type {other})")),
        };
        Ok(field)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let Some((bytes, rest)) = self.rest.split_first_chunk() else {
            return error("the file ends in the middle of a number");
        };
        self.rest = rest;
        Ok(*bytes)
    }
}

fn varint(rest: &mut &[u8]) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let Some((&byte, tail)) = rest.split_first() else {
            return error("the file ends in the middle of a number");
        };
        *rest = tail;
        // The tenth byte has room for one bit.
        if shift == 63 && byte > 1 {
            break;
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Ok(value);
        }
    }
    error("a number in the file is too long")
}

impl<'a> Field<'a> {
    pub fn bytes(self) -> Result<&'a [u8]> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            _ => error("a field has the wrong type"),
        }
    }

    pub fn text(self) -> Result<&'a str> {
        match std::str::from_utf8(self.bytes()?) {
            Ok(text) => Ok(text),
            Err(_) => error("a name in the file is not UTF-8"),
        }
    }

    pub fn int(self) -> Result<i64> {
        match self {
            Self::Varint(value) => Ok(value.cast_signed()),
            _ => error("a field has the wrong type"),
        }
    }

    pub fn float(self) -> Result<f32> {
        match self {
            Self::Fixed32(bytes) => Ok(f32::from_le_bytes(bytes)),
            _ => error("a field has the wrong type"),
        }
    }

    /// Adds the integers of a repeated field, which come one by one or packed together.
    pub(super) fn ints(self, to: &mut Vec<i64>, budget: &mut Budget) -> Result<()> {
        self.each_int(|value| budget.push(to, value))
    }

    pub(super) fn each_int(self, mut add: impl FnMut(i64) -> Result<()>) -> Result<()> {
        if let Self::Bytes(mut packed) = self {
            while !packed.is_empty() {
                add(varint(&mut packed)?.cast_signed())?;
            }
        } else {
            add(self.int()?)?;
        }
        Ok(())
    }

    /// Adds the floats of a repeated field, which come one by one or packed together.
    pub(super) fn floats(self, to: &mut Vec<f32>, budget: &mut Budget) -> Result<()> {
        if let Self::Bytes(packed) = self {
            let (values, []) = packed.as_chunks() else {
                return error("a list of floats ends in the middle of one");
            };
            for &value in values {
                budget.push(to, f32::from_le_bytes(value))?;
            }
        } else {
            budget.push(to, self.float()?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(message: &[u8]) -> Result<Vec<(u64, Field<'_>)>> {
        let mut fields = Fields::of(message);
        let mut found = Vec::new();
        while let Some(field) = fields.next()? {
            found.push(field);
        }
        Ok(found)
    }

    #[test]
    fn field_numbers_have_29_bits_and_start_at_one() {
        let legal = [0x08, 0, 0xf8, 0xff, 0xff, 0xff, 0x0f, 0];
        assert_eq!(
            all(&legal),
            Ok(vec![
                (1, Field::Varint(0)),
                ((1 << 29) - 1, Field::Varint(0))
            ])
        );
        for (key, number) in [
            (&[0, 0][..], 0),
            (&[0x80, 0x80, 0x80, 0x80, 0x10, 0][..], 1 << 29),
        ] {
            let error = all(&[&legal[..], key].concat()).expect_err("invalid number");
            assert_eq!(error.offset, Some(legal.len()));
            assert_eq!(error.field_path, [number]);
        }
    }

    #[test]
    fn every_wire_type_is_read() {
        let message = [
            0x08, 0x96, 0x01, 0x11, 1, 2, 3, 4, 5, 6, 7, 8, 0x1a, 2, b'h', b'i', 0x25, 0, 0, 0x80,
            0x3f,
        ];
        let expected = [
            (1, Field::Varint(150)),
            (2, Field::Fixed64([1, 2, 3, 4, 5, 6, 7, 8])),
            (3, Field::Bytes(b"hi")),
            (4, Field::Fixed32([0, 0, 0x80, 0x3f])),
        ];
        assert_eq!(all(&message), Ok(expected.to_vec()));
        assert_eq!(expected[3].1.float(), Ok(1.0));
        // Cut anywhere but between two fields, it is damaged.
        let between = [0, 3, 12, 16, 21];
        for end in 0..=message.len() {
            assert_eq!(all(&message[..end]).is_ok(), between.contains(&end));
        }
    }

    #[test]
    fn numbers_have_at_most_64_bits() {
        let minus_one = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01];
        let mut ints = Vec::new();
        Field::Bytes(&minus_one)
            .ints(&mut ints, &mut Budget::new(&[]))
            .expect("a number");
        assert_eq!(ints, [-1]);
        let mut too_many = minus_one;
        too_many[9] = 0x02;
        assert!(
            Field::Bytes(&too_many)
                .ints(&mut ints, &mut Budget::new(&[]))
                .is_err()
        );
        too_many[9] = 0x80;
        assert!(
            Field::Bytes(&too_many)
                .ints(&mut ints, &mut Budget::new(&[]))
                .is_err()
        );
        assert!(
            Field::Bytes(&[0x80; 11])
                .ints(&mut ints, &mut Budget::new(&[]))
                .is_err()
        );
    }

    #[test]
    fn a_packed_list_must_come_out_even() {
        let mut floats = Vec::new();
        assert!(
            Field::Bytes(&[0; 8])
                .floats(&mut floats, &mut Budget::new(&[]))
                .is_ok()
        );
        assert_eq!(floats, [0.0, 0.0]);
        assert!(
            Field::Bytes(&[0; 7])
                .floats(&mut floats, &mut Budget::new(&[]))
                .is_err()
        );
    }

    #[test]
    fn a_length_past_the_end_is_damage() {
        assert!(all(&[0x0a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, 0]).is_err());
    }
}
