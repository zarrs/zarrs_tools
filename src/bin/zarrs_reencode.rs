use std::num::NonZeroU64;
use std::path::Path;
use std::sync::Arc;

use indicatif::{ProgressBar, ProgressStyle};
use zarrs::filesystem::{FilesystemStore, FilesystemStoreOptions};
use zarrs::storage::{
    ListableStorageTraits, ReadableListableStorage, ReadableWritableListableStorageTraits,
};
use zarrs_tools::{
    do_reencode, get_array_builder_reencode,
    progress::{ProgressCallback, ProgressStats},
    CacheSize, ZarrReencodingArgs,
};

#[cfg(feature = "async")]
use zarrs::storage::{
    storage_adapter::async_to_sync::{AsyncToSyncBlockOn, AsyncToSyncStorageAdapter},
    AsyncReadableListableStorage,
};

#[cfg(feature = "async")]
use zarrs_opendal::AsyncOpendalStore;

mod paths;

/// Reencode a Zarr array.
#[derive(usage_rs::Cli, Debug)]
#[usage(bin = "zarrs_reencode")]
#[usage(author = env!("CARGO_PKG_AUTHORS"), version = zarrs_tools::ZARRS_TOOLS_VERSION_WITH_ZARRS, unknown_flags = "error")]
struct Args {
    #[usage(flatten)]
    encoding: ZarrReencodingArgs,

    /// The zarr array input path or URL.
    path_in: String,

    /// The zarr array output directory.
    path_out: String,

    /// Number of concurrent chunks.
    #[usage(long)]
    concurrent_chunks: Option<usize>,

    /// Ignore checksums.
    ///
    /// If set, checksum validation in codecs (e.g. crc32c) is skipped.
    #[usage(long)]
    ignore_checksums: bool,

    /// Validate written data.
    #[usage(long)]
    validate: bool,

    /// Print verbose information, such as the array header.
    #[usage(long, short)]
    verbose: bool,

    /// An optional chunk cache size (in bytes).
    #[usage(long)]
    cache_size: Option<u64>,

    /// An optional chunk cache size (in chunks).
    #[usage(long)]
    cache_chunks: Option<u64>,

    /// An optional per-thread chunk cache size (in bytes).
    #[usage(long)]
    cache_size_thread: Option<u64>,

    /// An optional per-thread chunk cache size (in chunks).
    #[usage(long)]
    cache_chunks_thread: Option<u64>,

    /// Write shape (optional). A comma separated list of the write size along each array dimension.
    ///
    /// Use this parameter to incrementally write shards in batches of chunks of the specified write shape.
    /// The write shape defaults to the shard shape for sharded arrays.
    /// This parameter is ignored for unsharded arrays (the write shape is the chunk shape).
    ///
    /// Prefer to set the write shape to an integer multiple of the chunk shape to avoid unnecessary reads.
    ///
    #[usage(long, verbatim_doc_comment, delimiter = ',')]
    write_shape: Option<Vec<NonZeroU64>>,

    /// Enable direct I/O for filesystem operations.
    ///
    /// If set, filesystem operations will use direct I/O bypassing the page cache.
    #[usage(long)]
    direct_io: bool,
}

fn bar_style_run() -> ProgressStyle {
    ProgressStyle::with_template(
        "[{elapsed_precise}/{duration_precise}] {bar:40.black/bold} {pos}/{len} ({percent}%) {prefix} {msg}",
    )
    .unwrap_or(ProgressStyle::default_bar())
}

fn bar_style_finish() -> ProgressStyle {
    ProgressStyle::with_template("[{elapsed_precise}/{elapsed_precise}] {prefix} {msg}")
        .unwrap_or(ProgressStyle::default_bar())
}

fn progress_callback(stats: ProgressStats, bar: &ProgressBar) {
    bar.set_length(stats.num_steps as u64);
    bar.set_position(stats.step as u64);
    if stats.process_steps.is_empty() {
        bar.set_message(format!(
            "rw:{:.2}/{:.2} p:{:.2}",
            stats.read.as_secs_f32(),
            stats.write.as_secs_f32(),
            stats.process.as_secs_f32(),
        ));
    } else {
        bar.set_message(format!(
            "rw:{:.2}/{:.2} p:{:.2} {:.2?}",
            stats.read.as_secs_f32(),
            stats.write.as_secs_f32(),
            stats.process.as_secs_f32(),
            stats
                .process_steps
                .iter()
                .map(|t| t.as_secs_f32())
                .collect::<Vec<_>>(),
        ));
    }
}

#[cfg(feature = "async")]
struct TokioBlockOn(tokio::runtime::Runtime);

#[cfg(feature = "async")]
impl AsyncToSyncBlockOn for TokioBlockOn {
    fn block_on<F: core::future::Future>(&self, future: F) -> F::Output {
        self.0.block_on(future)
    }
}

fn is_http(path: &str) -> bool {
    path.starts_with("http://") || path.starts_with("https://")
}

fn get_storage(path: &str, direct_io: bool) -> anyhow::Result<ReadableListableStorage> {
    if is_http(path) {
        #[cfg(feature = "async")]
        {
            let builder = opendal::services::Http::default().endpoint(path);
            let operator = opendal::Operator::new(builder)?;
            let storage: AsyncReadableListableStorage = Arc::new(AsyncOpendalStore::new(operator));
            let block_on = TokioBlockOn(tokio::runtime::Runtime::new()?);
            Ok(Arc::new(AsyncToSyncStorageAdapter::new(storage, block_on)))
        }
        #[cfg(not(feature = "async"))]
        anyhow::bail!("zarrs_tools has not been compiled with the async feature for HTTP stores")
    // } else if path.starts_with("s3://") {
    //     let endpoint = "";
    //     let bucket = "";
    //     let root = "";
    //     let region = "auto";
    //     let builder = opendal::services::S3::default()
    //         .endpoint(&endpoint)
    //         .region(&region)
    //         .root(path)
    //         .allow_anonymous()
    //         .bucket(&bucket);
    //     let operator = opendal::Operator::new(builder)?;
    //     Arc::new(AsyncOpendalStore::new(operator))
    } else {
        Ok(Arc::new(FilesystemStore::new_with_options(
            path,
            FilesystemStoreOptions::default()
                .direct_io(direct_io)
                .clone(),
        )?))
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let path_in = if is_http(&args.path_in) {
        args.path_in.clone()
    } else {
        paths::check([(Path::new(&args.path_in), Path::new(&args.path_out))])?
            .remove(0)
            .into_os_string()
            .into_string()
            .map_err(|path| anyhow::anyhow!("input path {path:?} is not valid UTF-8"))?
    };

    zarrs::config::global_config_mut().set_validate_checksums(!args.ignore_checksums);

    let storage_in = get_storage(&path_in, args.direct_io)?;
    let array_in = Arc::new(zarrs::array::Array::open(storage_in.clone().readable(), "/").unwrap());
    if args.verbose {
        println!(
            "{}",
            serde_json::to_string_pretty(&array_in.metadata()).unwrap()
        );
    }

    let bar = ProgressBar::new(0);
    bar.set_style(bar_style_run());
    let progress_callback = |stats: ProgressStats| progress_callback(stats, &bar);
    let progress_callback = ProgressCallback::new(&progress_callback);

    let mut options = FilesystemStoreOptions::default();
    options.direct_io(args.direct_io);
    let storage_out: Arc<dyn ReadableWritableListableStorageTraits> =
        Arc::new(FilesystemStore::new_with_options(args.path_out.clone(), options).unwrap());
    paths::erase_contents(Path::new(&args.path_out))?;
    let builder = get_array_builder_reencode(&args.encoding, &array_in, None);
    let array_out = builder.build(storage_out.clone(), "/").unwrap();
    array_out.store_metadata().unwrap();

    let cache_size = if let Some(cache_size_thread) = args.cache_size_thread {
        CacheSize::SizePerThread(cache_size_thread)
    } else if let Some(cache_size) = args.cache_size {
        CacheSize::SizeTotal(cache_size)
    } else if let Some(cache_chunks_thread) = args.cache_chunks_thread {
        CacheSize::ChunksPerThread(cache_chunks_thread)
    } else if let Some(cache_chunks) = args.cache_chunks {
        CacheSize::ChunksTotal(cache_chunks)
    } else {
        CacheSize::None
    };

    let (duration, duration_read, duration_write, bytes_decoded) = do_reencode(
        array_in,
        &array_out,
        args.validate,
        args.concurrent_chunks,
        &progress_callback,
        cache_size,
        args.write_shape,
    )?;
    bar.set_style(bar_style_finish());
    bar.finish_and_clear();
    let size_in = storage_in
        .size()
        .map(|size| size as f32)
        .unwrap_or(f32::NAN);
    let size_out = storage_out.size().unwrap_or_default() as f32;
    let bytes_decoded = bytes_decoded as f32;
    println!(
        "Reencode {} to {}\n\tread:  ~{:.2}ms @ {:.2}GB/s\n\twrite: ~{:.2}ms @ {:.2}GB/s\n\ttotal: {:.2}ms\n\tsize:  {:.2}MB to {:.2}MB ({:.2}MB uncompressed)",
        args.path_in,
        args.path_out,
        duration_read * 1e3, // ms
        size_in / 1e9 / duration_read, // GB/s
        duration_write * 1e3, // ms
        size_out / 1e9 / duration_write, // GB/s
        duration * 1e3, // ms
        size_in / 1e6, // MB
        size_out / 1e6, // MB
        bytes_decoded / 1e6, // MB
    );
    Ok(())
}
