use enum_dispatch::enum_dispatch;
use serde::Deserialize;

use super::{
    filter_error::FilterError, filter_traits::FilterTraits, filters, FilterArguments,
    FilterCommonArguments, FilterInputOutputArguments,
};

#[enum_dispatch]
pub trait FilterCommandTraits {
    fn name(&self) -> String;
    fn args_str(&self) -> String;
    fn reencode_str(&self) -> String {
        serde_json::to_string(&self.common_args().reencode()).unwrap()
    }
    fn io_args(&self) -> &FilterInputOutputArguments;
    fn common_args(&self) -> &FilterCommonArguments;
    fn common_args_mut(&mut self) -> &mut FilterCommonArguments;
    fn init(&self) -> Result<Box<dyn FilterTraits>, FilterError>;
}

/// Define one command struct per filter.
///
/// Each holds the filter input and output, the filter arguments and the common arguments.
/// The usage-rs derives do not accept generic types, so this replaces a generic struct.
macro_rules! filter_commands {
    ($($command:ident($args:ty)),* $(,)?) => {
        $(
            #[derive(Debug, Clone, usage_rs::Args, Deserialize)]
            pub struct $command {
                #[usage(flatten)]
                #[serde(flatten)]
                input_output: FilterInputOutputArguments,
                #[usage(flatten)]
                #[serde(flatten)]
                args: $args,
                #[usage(flatten)]
                #[serde(flatten)]
                common_args: FilterCommonArguments,
            }

            impl FilterCommandTraits for $command {
                fn name(&self) -> String {
                    self.args.name()
                }

                fn args_str(&self) -> String {
                    serde_json::to_string(&self.args).unwrap()
                }

                fn io_args(&self) -> &FilterInputOutputArguments {
                    &self.input_output
                }

                fn common_args(&self) -> &FilterCommonArguments {
                    &self.common_args
                }

                fn common_args_mut(&mut self) -> &mut FilterCommonArguments {
                    &mut self.common_args
                }

                fn init(&self) -> Result<Box<dyn FilterTraits>, FilterError> {
                    self.args.init(&self.common_args)
                }
            }
        )*
    };
}

filter_commands!(
    ReencodeCommand(filters::reencode::ReencodeArguments),
    CropCommand(filters::crop::CropArguments),
    RescaleCommand(filters::rescale::RescaleArguments),
    ClampCommand(filters::clamp::ClampArguments),
    EqualCommand(filters::equal::EqualArguments),
    DownsampleCommand(filters::downsample::DownsampleArguments),
    GradientMagnitudeCommand(filters::gradient_magnitude::GradientMagnitudeArguments),
    GaussianCommand(filters::gaussian::GaussianArguments),
    SummedAreaTableCommand(filters::summed_area_table::SummedAreaTableArguments),
    GuidedFilterCommand(filters::guided_filter::GuidedFilterArguments),
    ReplaceValueCommand(filters::replace_value::ReplaceValueArguments),
);

#[derive(Debug, Clone, usage_rs::Subcommands, Deserialize)]
#[serde(tag = "filter", rename_all = "snake_case")]
#[enum_dispatch(FilterCommandTraits)]
pub enum FilterCommand {
    /// Reencode an array.
    Reencode(ReencodeCommand),
    /// Crop an array given an offset and shape.
    Crop(CropCommand),
    /// Rescale array values given a multiplier and offset.
    Rescale(RescaleCommand),
    /// Clamp values between a minimum and maximum.
    Clamp(ClampCommand),
    /// Return a binary image where the input is equal to some value.
    Equal(EqualCommand),
    /// Downsample an image given a stride.
    Downsample(DownsampleCommand),
    /// Compute the gradient magnitude.
    GradientMagnitude(GradientMagnitudeCommand),
    /// Apply a Gaussian kernel.
    Gaussian(GaussianCommand),
    /// Compute a summed area table (integral image).
    SummedAreaTable(SummedAreaTableCommand),
    /// Apply a guided filter (edge-preserving noise filter).
    GuidedFilter(GuidedFilterCommand),
    /// Replace a value with another value.
    ReplaceValue(ReplaceValueCommand),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_command_deserialize_defaults() {
        // Optional fields can be omitted from a run configuration, including the input and output
        let commands: Vec<FilterCommand> = serde_json::from_str(
            r#"[
                {"filter": "reencode", "input": "in.zarr", "chunk_shape": [32, 32]},
                {"filter": "gradient_magnitude"},
                {"filter": "downsample", "stride": [2, 2]}
            ]"#,
        )
        .unwrap();
        assert!(commands[0].io_args().output().is_none());
        assert!(!commands[0].common_args().reencode().ignore_input_sharding);
        assert!(commands[1].io_args().input().is_none());
        assert_eq!(
            commands[2].args_str(),
            r#"{"stride":[2,2],"discrete":false}"#
        );
    }
}
