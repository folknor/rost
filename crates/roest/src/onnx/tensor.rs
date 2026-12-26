use crate::onnx::wire::Fields;
use crate::onnx::{Budget, MAX_RANK, Result, error};

/// ONNX's numbers for the types of a tensor's elements that can be read here.
pub mod data_type {
    pub const FLOAT: i64 = 1;
    pub const INT64: i64 = 7;
}

/// Constant values in a file.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor<'a> {
    pub offset: usize,
    /// The tensor's own name. For the value of a `Constant` node, the name that counts in the graph
    /// is that of the node's output, and this one is often empty.
    pub name: &'a str,
    /// Empty for a single value.
    pub shape: Vec<usize>,
    /// One of the numbers in [`data_type`], or another that only [`Data::Raw`] shows.
    pub data_type: i64,
    pub data: Data<'a>,
}

/// How a tensor's elements are stored.
#[derive(Clone, Debug, PartialEq)]
pub enum Data<'a> {
    /// Little endian, one after the other. This points into the bytes the file was read from.
    Raw(&'a [u8]),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    /// No values were stored. Valid for a tensor with zero elements.
    Missing,
    /// In another file, or in a form that is not read here.
    Unsupported,
}

impl<'a> Tensor<'a> {
    #[cfg(test)]
    fn read(message: &'a [u8]) -> Result<Self> {
        Self::decode(message, &mut Budget::new(message))
    }

    pub(super) fn decode(message: &'a [u8], budget: &mut Budget) -> Result<Self> {
        let mut name = "";
        let mut shape = Vec::new();
        let mut data_type = 0;
        let (mut raw, mut floats, mut ints) = (None, Vec::new(), Vec::new());
        let mut unsupported = false;
        let mut fields = Fields::of(message);
        while let Some((number, field)) = fields.next()? {
            fields.read(number, field, || {
                match number {
                    1 => field.each_int(|dim| {
                        if shape.len() == MAX_RANK {
                            return error("too many ONNX dimensions");
                        }
                        let Ok(size) = usize::try_from(dim) else {
                            return error("negative or oversized tensor dimension");
                        };
                        budget.push(&mut shape, size)
                    })?,
                    2 => data_type = field.int()?,
                    4 => field.floats(&mut floats, budget)?,
                    7 => field.ints(&mut ints, budget)?,
                    8 => name = field.text()?,
                    9 => raw = Some(field.bytes()?),
                    14 => unsupported |= field.int()? != 0,
                    // A segment, the lists of other types, and where external data is.
                    3 | 5 | 6 | 10 | 11 | 13 => unsupported = true,
                    _ => {}
                }
                Ok(())
            })?;
        }
        let stored = [raw.is_some(), !floats.is_empty(), !ints.is_empty()];
        if stored.into_iter().filter(|&is| is).count() > 1 {
            return error(format!(
                "the tensor {} is stored twice",
                crate::diagnostic::name(name)
            ));
        }
        let data = if unsupported {
            Data::Unsupported
        } else if let Some(raw) = raw {
            Data::Raw(raw)
        } else if !floats.is_empty() && data_type == data_type::FLOAT {
            Data::Floats(floats)
        } else if !ints.is_empty() && data_type == data_type::INT64 {
            Data::Ints(ints)
        } else if matches!(data_type, data_type::FLOAT | data_type::INT64) {
            Data::Missing
        } else {
            Data::Unsupported
        };
        Ok(Self {
            offset: message.as_ptr().addr() - budget.base,
            name,
            shape,
            data_type,
            data,
        })
    }

    /// The elements of a tensor of floats, in row-major order.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        self.elements(
            name,
            data_type::FLOAT,
            f32::from_le_bytes,
            |data| match data {
                Data::Floats(values) => Some(values),
                _ => None,
            },
        )
    }

    /// The elements of a tensor of 64-bit integers, in row-major order.
    pub fn ints(&self, name: &str) -> Result<Vec<i64>> {
        self.elements(
            name,
            data_type::INT64,
            i64::from_le_bytes,
            |data| match data {
                Data::Ints(values) => Some(values),
                _ => None,
            },
        )
    }

    fn elements<T: Clone, const N: usize>(
        &self,
        name: &str,
        data_type: i64,
        from_bytes: fn([u8; N]) -> T,
        listed: for<'d> fn(&'d Data<'a>) -> Option<&'d Vec<T>>,
    ) -> Result<Vec<T>> {
        let fail = |what: &str| super::Error {
            message: format!("tensor {} {what}", crate::diagnostic::name(name)),
            offset: Some(self.offset),
            field_path: Vec::new(),
        };
        if self.data_type != data_type {
            return Err(fail(&format!(
                "has type {}, expected {data_type}",
                self.data_type
            )));
        }
        let shape = &self.shape;
        let mut values = Vec::new();
        let mut reserve = |found| {
            let wanted = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
            if wanted != Some(found) {
                return Err(fail(&format!("has {found} elements for shape {shape:?}")));
            }
            values
                .try_reserve_exact(found)
                .map_err(|_| fail("is too large to decode"))
        };
        match &self.data {
            Data::Raw(raw) => {
                let (chunks, []) = raw.as_chunks::<N>() else {
                    return Err(fail("ends in the middle of an element"));
                };
                reserve(chunks.len())?;
                values.extend(chunks.iter().map(|&value| from_bytes(value)));
            }
            Data::Missing if shape.contains(&0) => {}
            Data::Missing => return Err(fail("has no data")),
            data => {
                let list = listed(data).ok_or_else(|| fail("has unsupported storage"))?;
                reserve(list.len())?;
                values.extend_from_slice(list);
            }
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[1, 2]` as raw bytes, for the given shape and type.
    fn raw(dims: &[u8], data_type: u8, elements: &[u8]) -> Vec<u8> {
        let mut message = vec![0x42, 1, b'w', 0x10, data_type];
        message.extend(dims.iter().flat_map(|&d| [0x08, d]));
        message.extend([0x4a, u8::try_from(elements.len()).expect("short")]);
        message.extend(elements);
        message
    }

    #[test]
    fn floats_are_read_however_they_are_stored() {
        let stored: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let message = raw(&[1, 2], 1, &stored);
        let tensor = Tensor::read(&message).expect("a tensor");
        assert_eq!((tensor.name, &tensor.shape[..]), ("w", &[1, 2][..]));
        assert_eq!(tensor.floats("w"), Ok(vec![1.5, -2.0]));
        assert!(tensor.ints("w").is_err());

        let mut packed = vec![0x0a, 1, 2, 0x10, 1, 0x22, 8];
        packed.extend(&stored);
        let tensor = Tensor::read(&packed).expect("a tensor");
        assert_eq!(tensor.floats("w"), Ok(vec![1.5, -2.0]));

        // Both at once.
        packed.extend([0x4a, 0]);
        assert!(Tensor::read(&packed).is_err());
    }

    #[test]
    fn integers_keep_their_exact_value() {
        // A scalar without dimensions, as a list of one, and the end of a slice that has none.
        let tensor = Tensor::read(&[0x10, 7, 0x38, 2]).expect("a tensor");
        assert_eq!(tensor.ints("w"), Ok(vec![2]));
        let message = raw(&[1], 7, &i64::MAX.to_le_bytes());
        let tensor = Tensor::read(&message).expect("a tensor");
        assert_eq!(tensor.ints("w"), Ok(vec![i64::MAX]));
    }

    #[test]
    fn rank_is_checked_inside_packed_lists() {
        let message = [&[0x0a, 33][..], &[1; 33]].concat();
        let error = Tensor::read(&message).expect_err("rank");
        assert_eq!(error.offset, Some(0));
        assert_eq!(error.field_path, [1]);
    }

    #[test]
    fn a_size_that_is_not_there_is_an_error() {
        for dims in [&[3][..], &[2, 2], &[127; 12], &[0]] {
            let message = raw(dims, 1, &[0; 8]);
            let tensor = Tensor::read(&message).expect("a tensor");
            assert!(tensor.floats("w").is_err(), "{dims:?}");
        }
        let message = raw(&[2], 1, &[0; 7]);
        assert!(
            Tensor::read(&message)
                .expect("a tensor")
                .floats("w")
                .is_err()
        );
    }

    #[test]
    fn what_cannot_be_read_is_not_mistaken_for_empty() {
        // External data, and a half-precision tensor in a list of integers.
        for message in [&[0x10, 1, 0x08, 0, 0x70, 1][..], &[0x10, 10, 0x28, 5]] {
            let tensor = Tensor::read(message).expect("a tensor");
            assert_eq!(tensor.data, Data::Unsupported);
            assert!(tensor.floats("w").is_err());
        }
    }
}
