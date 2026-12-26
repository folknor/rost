//! Tensor declarations on graph inputs and outputs.

use super::wire::{Field, Fields};
use super::{Budget, MAX_RANK, Result, error};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ValueInfo<'a> {
    pub name: &'a str,
    pub tensor: Option<TensorType>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TensorType {
    pub element: i64,
    /// Unknown rank differs from a scalar. An unknown axis can be symbolic.
    pub shape: Option<Vec<Option<i64>>>,
}

fn visit<'a>(message: &'a [u8], mut read: impl FnMut(u64, Field<'a>) -> Result<()>) -> Result<()> {
    let mut fields = Fields::of(message);
    while let Some((number, field)) = fields.next()? {
        fields.read(number, field, || read(number, field))?;
    }
    Ok(())
}

impl<'a> ValueInfo<'a> {
    pub(super) fn read(message: &'a [u8], budget: &mut Budget) -> Result<Self> {
        let mut info = Self::default();
        visit(message, |number, field| {
            match number {
                1 => info.name = field.text()?,
                2 => visit(field.bytes()?, |kind, value| {
                    match kind {
                        1 if info.tensor.is_none() => {
                            info.tensor = Some(TensorType::read(value.bytes()?, budget)?);
                        }
                        1 => return error("duplicate tensor type"),
                        4 | 5 | 7 | 8 | 9 => return error("unsupported graph interface type"),
                        _ => {}
                    }
                    Ok(())
                })?,
                _ => {}
            }
            Ok(())
        })?;
        Ok(info)
    }
}

impl TensorType {
    fn read(message: &[u8], budget: &mut Budget) -> Result<Self> {
        let mut tensor = Self::default();
        visit(message, |number, field| {
            match number {
                1 => tensor.element = field.int()?,
                2 if tensor.shape.is_some() => return error("duplicate tensor shape"),
                2 => {
                    let mut shape = Vec::new();
                    visit(field.bytes()?, |axis, dim| {
                        if axis == 1 {
                            if shape.len() >= MAX_RANK {
                                return error("too many ONNX dimensions");
                            }
                            budget.push(&mut shape, dimension(dim.bytes()?)?)?;
                        }
                        Ok(())
                    })?;
                    tensor.shape = Some(shape);
                }
                _ => {}
            }
            Ok(())
        })?;
        Ok(tensor)
    }
}

fn dimension(message: &[u8]) -> Result<Option<i64>> {
    let mut dimension = None;
    visit(message, |number, field| {
        let size = match number {
            1 => Some(field.int()?),
            2 => {
                field.text()?;
                None
            }
            _ => return Ok(()),
        };
        if dimension.replace(size).is_some() {
            return error("duplicate tensor dimension value");
        }
        Ok(())
    })?;
    Ok(dimension.flatten())
}
