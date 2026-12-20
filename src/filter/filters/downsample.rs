use std::collections::HashMap;

use num_traits::{AsPrimitive, FromPrimitive};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use rayon_iter_concurrent_limit::ConcurrentLimit;
use serde::{Deserialize, Serialize};
use zarrs::{
    array::{data_type, Array, ArrayIndicesTinyVec, ArraySubset, DataType},
    filesystem::FilesystemStore,
};

use crate::{
    filter::{
        calculate_chunk_limit,
        filter_error::FilterError,
        filter_traits::{ChunkInfo, FilterTraits},
        FilterArguments, FilterCommonArguments,
    },
    progress::{Progress, ProgressCallback},
    type_dispatch::{retrieve_ndarray_as, store_ndarray_from, IntermediateType},
    UnsupportedDataTypeError,
};

#[derive(Debug, Clone, usage_rs::Args, Serialize, Deserialize)]
pub struct DownsampleArguments {
    /// Downsample stride, comma delimited.
    #[usage(required, delimiter = ',')]
    pub stride: Vec<u64>,
    #[serde(default)]
    /// Perform majority filtering (mode downsampling).
    #[usage(long)]
    pub discrete: bool,
}

impl FilterArguments for DownsampleArguments {
    fn name(&self) -> String {
        "downsample".to_string()
    }

    fn init(
        &self,
        common_args: &FilterCommonArguments,
    ) -> Result<Box<dyn FilterTraits>, FilterError> {
        Ok(Box::new(Downsample::new(
            self.stride.clone(),
            self.discrete,
            *common_args.chunk_limit(),
        )))
    }
}

pub struct Downsample {
    stride: Vec<u64>,
    discrete: bool,
    chunk_limit: Option<usize>,
}

impl Downsample {
    pub fn new(stride: Vec<u64>, discrete: bool, chunk_limit: Option<usize>) -> Self {
        Self {
            stride,
            discrete,
            chunk_limit,
        }
    }

    pub fn input_subset(&self, input_shape: &[u64], output_subset: &ArraySubset) -> ArraySubset {
        let input_start = std::iter::zip(output_subset.start(), &self.stride)
            .map(|(start, stride)| start * stride);
        let input_end = itertools::izip!(output_subset.end_exc(), &self.stride, input_shape)
            .map(|(end, stride, shape)| std::cmp::min(end * stride, *shape));
        ArraySubset::new_with_start_end_exc(input_start.collect(), input_end.collect()).unwrap()
    }

    pub fn apply_ndarray_continuous<TIn, TOut>(
        &self,
        input: ndarray::ArrayD<TIn>,
        progress: &Progress,
    ) -> ndarray::ArrayD<TOut>
    where
        TIn: Copy + Send + Sync + AsPrimitive<f64>,
        TOut: Copy + Send + Sync + std::iter::Sum + 'static,
        f64: AsPrimitive<TOut>,
    {
        progress.process(|| {
            let chunk_size: Vec<usize> = std::iter::zip(&self.stride, input.shape())
                .map(|(stride, shape)| std::cmp::min(usize::try_from(*stride).unwrap(), *shape))
                .collect();
            ndarray::Zip::from(input.exact_chunks(chunk_size)).par_map_collect(|chunk| {
                (chunk
                    .iter()
                    .map(|v| AsPrimitive::<f64>::as_(*v))
                    .sum::<f64>()
                    / f64::from_usize(chunk.len()).unwrap())
                .as_()
                // chunk.map(|v| AsPrimitive::<TOut>::as_(*v)).mean().unwrap()
                // chunk.mean().unwrap().as_()
            })
        })
    }

    /// Downsample by taking the most common value (mode) in each window.
    ///
    /// If several values are equally common, the smallest of them is chosen, so the output is deterministic.
    pub fn apply_ndarray_discrete<TIn, TOut>(
        &self,
        input: ndarray::ArrayD<TIn>,
        progress: &Progress,
    ) -> ndarray::ArrayD<TOut>
    where
        TIn: Copy + Send + Sync + Ord + core::hash::Hash + AsPrimitive<TOut>,
        TOut: Copy + Send + Sync + 'static,
    {
        progress.process(|| {
            let chunk_size: Vec<usize> = std::iter::zip(&self.stride, input.shape())
                .map(|(stride, shape)| std::cmp::min(usize::try_from(*stride).unwrap(), *shape))
                .collect();
            ndarray::Zip::from(input.exact_chunks(chunk_size)).par_map_collect(|chunk| {
                let mut map = HashMap::<TIn, usize>::new();
                for element in &chunk {
                    *map.entry(*element).or_insert(0) += 1;
                }
                // HashMap iteration order is random, so break count ties by preferring the smaller value
                map.iter()
                    .max_by(|(value_a, count_a), (value_b, count_b)| {
                        count_a.cmp(count_b).then_with(|| value_b.cmp(value_a))
                    })
                    .unwrap()
                    .0
                    .as_()
            })
        })
    }

    /// Apply continuous downsampling using type T as intermediate.
    fn apply_continuous<T>(
        &self,
        input: &Array<FilesystemStore>,
        output: &Array<FilesystemStore>,
        input_subset: &ArraySubset,
        output_subset: &ArraySubset,
        progress: &Progress,
    ) -> Result<(), FilterError>
    where
        T: Copy + Send + Sync + AsPrimitive<f64> + std::iter::Sum + 'static,
        f64: AsPrimitive<T>,
        u8: AsPrimitive<T>,
        i8: AsPrimitive<T>,
        i16: AsPrimitive<T>,
        i32: AsPrimitive<T>,
        i64: AsPrimitive<T>,
        u16: AsPrimitive<T>,
        u32: AsPrimitive<T>,
        u64: AsPrimitive<T>,
        half::f16: AsPrimitive<T>,
        half::bf16: AsPrimitive<T>,
        f32: AsPrimitive<T>,
        T: AsPrimitive<u8>,
        T: AsPrimitive<i8>,
        T: AsPrimitive<i16>,
        T: AsPrimitive<i32>,
        T: AsPrimitive<i64>,
        T: AsPrimitive<u16>,
        T: AsPrimitive<u32>,
        T: AsPrimitive<u64>,
        T: AsPrimitive<half::f16>,
        T: AsPrimitive<half::bf16>,
        T: AsPrimitive<f32>,
        T: AsPrimitive<f64>,
    {
        let (input_array, retrieve_timing) = retrieve_ndarray_as::<T, _>(input, input_subset)?;
        progress.add_retrieve_timing(retrieve_timing);
        let output_array: ndarray::ArrayD<T> = self.apply_ndarray_continuous(input_array, progress);
        let store_timing = store_ndarray_from::<T, _>(output, output_subset, output_array)?;
        progress.add_store_timing(store_timing);
        Ok(())
    }

    /// Apply discrete downsampling using type T as intermediate.
    fn apply_discrete<T>(
        &self,
        input: &Array<FilesystemStore>,
        output: &Array<FilesystemStore>,
        input_subset: &ArraySubset,
        output_subset: &ArraySubset,
        progress: &Progress,
    ) -> Result<(), FilterError>
    where
        T: Copy + Send + Sync + Ord + core::hash::Hash + AsPrimitive<T> + 'static,
        u8: AsPrimitive<T>,
        i8: AsPrimitive<T>,
        i16: AsPrimitive<T>,
        i32: AsPrimitive<T>,
        i64: AsPrimitive<T>,
        u16: AsPrimitive<T>,
        u32: AsPrimitive<T>,
        u64: AsPrimitive<T>,
        half::f16: AsPrimitive<T>,
        half::bf16: AsPrimitive<T>,
        f32: AsPrimitive<T>,
        f64: AsPrimitive<T>,
        T: AsPrimitive<u8>,
        T: AsPrimitive<i8>,
        T: AsPrimitive<i16>,
        T: AsPrimitive<i32>,
        T: AsPrimitive<i64>,
        T: AsPrimitive<u16>,
        T: AsPrimitive<u32>,
        T: AsPrimitive<u64>,
        T: AsPrimitive<half::f16>,
        T: AsPrimitive<half::bf16>,
        T: AsPrimitive<f32>,
        T: AsPrimitive<f64>,
    {
        let (input_array, retrieve_timing) = retrieve_ndarray_as::<T, _>(input, input_subset)?;
        progress.add_retrieve_timing(retrieve_timing);
        let output_array: ndarray::ArrayD<T> = self.apply_ndarray_discrete(input_array, progress);
        let store_timing = store_ndarray_from::<T, _>(output, output_subset, output_array)?;
        progress.add_store_timing(store_timing);
        Ok(())
    }

    pub fn apply_chunk(
        &self,
        input: &Array<FilesystemStore>,
        output: &Array<FilesystemStore>,
        input_subset: &ArraySubset,
        output_subset: &ArraySubset,
        progress: &Progress,
    ) -> Result<(), FilterError> {
        if self.discrete {
            // For discrete mode, use integer intermediates based on input type
            match IntermediateType::for_data_type(input.data_type()) {
                IntermediateType::I32 => {
                    self.apply_discrete::<i32>(input, output, input_subset, output_subset, progress)
                }
                IntermediateType::I64 => {
                    self.apply_discrete::<i64>(input, output, input_subset, output_subset, progress)
                }
                IntermediateType::U32 => {
                    self.apply_discrete::<u32>(input, output, input_subset, output_subset, progress)
                }
                IntermediateType::U64 => {
                    self.apply_discrete::<u64>(input, output, input_subset, output_subset, progress)
                }
                // Float types: fall back to continuous (discrete doesn't make sense for floats)
                IntermediateType::F32 => self.apply_continuous::<f32>(
                    input,
                    output,
                    input_subset,
                    output_subset,
                    progress,
                ),
                IntermediateType::F64 => self.apply_continuous::<f64>(
                    input,
                    output,
                    input_subset,
                    output_subset,
                    progress,
                ),
            }
        } else {
            // For continuous mode, use float intermediate based on input type
            match IntermediateType::for_data_type(input.data_type()) {
                // Use f32 for small types where f32 precision is sufficient
                IntermediateType::F32 => self.apply_continuous::<f32>(
                    input,
                    output,
                    input_subset,
                    output_subset,
                    progress,
                ),
                // Use f64 for f64 and all other intermediate types
                IntermediateType::F64
                | IntermediateType::I32
                | IntermediateType::I64
                | IntermediateType::U32
                | IntermediateType::U64 => self.apply_continuous::<f64>(
                    input,
                    output,
                    input_subset,
                    output_subset,
                    progress,
                ),
            }
        }
    }
}

fn is_supported_type(dt: &DataType) -> bool {
    dt.is::<data_type::BoolDataType>()
        || dt.is::<data_type::Int8DataType>()
        || dt.is::<data_type::Int16DataType>()
        || dt.is::<data_type::Int32DataType>()
        || dt.is::<data_type::Int64DataType>()
        || dt.is::<data_type::UInt8DataType>()
        || dt.is::<data_type::UInt16DataType>()
        || dt.is::<data_type::UInt32DataType>()
        || dt.is::<data_type::UInt64DataType>()
        || dt.is::<data_type::Float16DataType>()
        || dt.is::<data_type::Float32DataType>()
        || dt.is::<data_type::Float64DataType>()
        || dt.is::<data_type::BFloat16DataType>()
}

impl FilterTraits for Downsample {
    fn is_compatible(
        &self,
        chunk_input: ChunkInfo,
        chunk_output: ChunkInfo,
    ) -> Result<(), FilterError> {
        for dt in [chunk_input.1, chunk_output.1] {
            if !is_supported_type(dt) {
                Err(UnsupportedDataTypeError::from(format!("{:?}", dt)))?;
            }
        }
        Ok(())
    }

    fn memory_per_chunk(&self, chunk_input: ChunkInfo, chunk_output: ChunkInfo) -> usize {
        let input = chunk_input.1.fixed_size().unwrap()
            * usize::try_from(self.stride.iter().product::<u64>()).unwrap();
        let output = chunk_output.1.fixed_size().unwrap();
        input + output
    }

    fn output_shape(&self, input: &Array<FilesystemStore>) -> Option<Vec<u64>> {
        Some(
            std::iter::zip(input.shape(), &self.stride)
                .map(|(shape, stride)| std::cmp::max(shape / stride, 1))
                .collect(),
        )
    }

    fn apply(
        &self,
        input: &Array<FilesystemStore>,
        output: &mut Array<FilesystemStore>,
        progress_callback: &ProgressCallback,
    ) -> Result<(), FilterError> {
        assert_eq!(output.shape(), self.output_shape(input).unwrap());

        let chunks = ArraySubset::new_with_shape(output.chunk_grid_shape().to_vec());
        let progress = Progress::new(chunks.num_elements_usize(), progress_callback);

        let chunk_limit = if let Some(chunk_limit) = self.chunk_limit {
            chunk_limit
        } else {
            let input_chunk_shape = input.chunk_shape(&vec![0; input.dimensionality()])?;
            let output_chunk_shape = output.chunk_shape(&vec![0; input.dimensionality()])?;
            calculate_chunk_limit(self.memory_per_chunk(
                (&input_chunk_shape, input.data_type(), input.fill_value()),
                (&output_chunk_shape, output.data_type(), output.fill_value()),
            ))?
        };

        let indices = chunks.indices();
        indices
            .into_par_iter()
            .concurrent_limit(chunk_limit)
            .try_for_each(|chunk_indices: ArrayIndicesTinyVec| {
                let output_subset = output.chunk_subset_bounded(&chunk_indices).unwrap();
                let input_subset = self.input_subset(input.shape(), &output_subset);
                self.apply_chunk(input, output, &input_subset, &output_subset, &progress)?;
                progress.next();
                Ok::<_, FilterError>(())
            })?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::{ProgressCallback, ProgressStats};

    #[test]
    fn downsample_discrete_ties_choose_smallest_value() {
        let progress_callback = |_stats: ProgressStats| {};
        let progress_callback = ProgressCallback::new(&progress_callback);
        let progress = Progress::new(1, &progress_callback);
        let downsample = Downsample::new(vec![2, 2], true, None);
        // Each 2x2 window holds two values twice each, in different orders.
        let input =
            ndarray::array![[7u8, 3, 9, 9], [3, 7, 4, 4], [5, 2, 1, 6], [2, 5, 6, 1]].into_dyn();
        for _ in 0..16 {
            let output: ndarray::ArrayD<u8> =
                downsample.apply_ndarray_discrete(input.clone(), &progress);
            assert_eq!(output, ndarray::array![[3u8, 4], [2, 1]].into_dyn());
        }
    }

    #[test]
    fn downsample_memory_per_chunk_with_data_type_change() {
        use std::num::NonZeroU64;
        use zarrs::array::FillValue;

        let downsample = Downsample::new(vec![2, 2], false, None);
        let shape = [NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()];
        let (uint8, float32) = (data_type::uint8(), data_type::float32());
        let (fill_uint8, fill_float32) = (FillValue::from(0u8), FillValue::from(0.0f32));
        let memory = downsample.memory_per_chunk(
            (&shape, &uint8, &fill_uint8),
            (&shape, &float32, &fill_float32),
        );
        // 4 input elements (1 byte each) per output element (4 bytes)
        assert_eq!(memory, 4 + 4);
    }
}
