/// Row spacing and lengths in f32 values. A stride smaller than the
/// width makes adjacent rows overlap, as in a convolution.
#[derive(Clone, Copy, Debug)]
pub struct RowLayout {
    pub count: usize,
    pub width: usize,
    pub stride: usize,
}

/// Rows of activations, not necessarily next to each other in memory. They can be parts of longer
/// rows, or overlap, as the windows of a convolution do.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    data: &'a [f32],
    layout: RowLayout,
}

impl std::fmt::Debug for Rows<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rows").finish_non_exhaustive()
    }
}

impl<'a> Rows<'a> {
    /// `count` rows of `width` values, each starting `stride` values after the one before.
    #[inline(always)]
    pub(crate) fn strided(data: &'a [f32], layout: RowLayout) -> Self {
        let RowLayout {
            count,
            width,
            stride,
        } = layout;
        assert!(count > 0 && width > 0);
        // Kernels rely on this for safety, so it must hold for any numbers.
        let end = (count - 1)
            .checked_mul(stride)
            .and_then(|last| last.checked_add(width));
        assert!(
            end.is_some_and(|end| end <= data.len()),
            "{count} rows of {width} every {stride} do not fit in {}",
            data.len()
        );
        Self { data, layout }
    }

    /// All of `data` as rows of `width` values with nothing between them.
    #[inline(always)]
    pub fn dense(data: &'a [f32], width: usize) -> Self {
        assert!(width > 0 && data.len().is_multiple_of(width));
        Self::strided(
            data,
            RowLayout {
                count: data.len() / width,
                width,
                stride: width,
            },
        )
    }

    pub fn count(&self) -> usize {
        self.layout.count
    }

    pub fn width(&self) -> usize {
        self.layout.width
    }

    /// `count` of the rows, from `first` on.
    #[inline(always)]
    pub(crate) fn slice(&self, first: usize, count: usize) -> Self {
        assert!(first < self.layout.count && count <= self.layout.count - first);
        let data = &self.data[first * self.layout.stride..];
        Self::strided(
            data,
            RowLayout {
                count,
                ..self.layout
            },
        )
    }

    /// `width` values of every row, from `first` on.
    #[inline(always)]
    pub(crate) fn columns(&self, first: usize, width: usize) -> Self {
        assert!(first < self.layout.width && width <= self.layout.width - first);
        Self::strided(
            &self.data[first..],
            RowLayout {
                width,
                ..self.layout
            },
        )
    }

    #[inline(always)]
    pub fn row(&self, i: usize) -> &'a [f32] {
        assert!(i < self.layout.count);
        &self.data[i * self.layout.stride..][..self.layout.width]
    }
}

#[test]
#[should_panic(expected = "count <= self.layout.count - first")]
fn a_slice_cannot_restore_discarded_rows() {
    Rows::dense(&[0.0; 6], 2).slice(0, 1).slice(0, 2);
}
