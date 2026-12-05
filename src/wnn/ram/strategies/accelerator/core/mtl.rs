//! The workspace's Metal API, backed by `objc2-metal` (WNN-10, 04/12/2026).
//!
//! Every Metal call in ram_core, ram_accelerator and ram_controller goes through
//! this module. It replaced the `metal` 0.33 crate, whose `block` 0.1.6 dependency
//! carries a future-incompatibility warning that a later Rust will turn into an
//! error. The surface deliberately mirrors the subset of the metal-rs API the
//! workspace used (same type names, method names, argument types and `Result<_,
//! String>` error strings), so the migration changed only `use` lines at the call
//! sites and every Objective-C message sent is the same selector as before:
//!
//! | here                                      | selector                                          |
//! |-------------------------------------------|---------------------------------------------------|
//! | `Device::system_default`                  | `MTLCreateSystemDefaultDevice()`                  |
//! | `Device::new_buffer`                      | `newBufferWithLength:options:`                    |
//! | `Device::new_buffer_with_data`            | `newBufferWithBytes:length:options:`              |
//! | `Device::new_buffer_with_bytes_no_copy`   | `newBufferWithBytesNoCopy:length:options:deallocator:` (nil) |
//! | `Device::new_command_queue`               | `newCommandQueue`                                 |
//! | `Device::new_library_with_source`         | `newLibraryWithSource:options:error:`             |
//! | `Device::new_compute_pipeline_state_with_function` | `newComputePipelineStateWithFunction:error:` |
//! | `CommandQueue::new_command_buffer`        | `commandBuffer`                                   |
//! | `CommandBuffer::new_compute_command_encoder` | `computeCommandEncoder`                        |
//! | `ComputeCommandEncoder::set_buffer`       | `setBuffer:offset:atIndex:`                       |
//! | `ComputeCommandEncoder::dispatch_threads` | `dispatchThreads:threadsPerThreadgroup:`          |
//! | `Library::get_function`                   | `newFunctionWithName:` / `...:constantValues:error:` |
//!
//! Differences from metal-rs, all strictly safer and none observable in results:
//! - Objects are `Retained` (released on drop). metal-rs returned command buffers
//!   and encoders as autoreleased borrows, which on a thread without an
//!   autorelease pool (every rayon worker) were never released.
//! - A nil buffer from `newBuffer*` panics with a message here; metal-rs wrapped
//!   the null pointer and crashed later (see `metal_buffer.rs`).
//!
//! All wrapper types are `Send + Sync`, as metal-rs declared them: Metal objects
//! are thread-safe except encoders/command buffers, which the callers already use
//! from one thread at a time.
#![allow(unused_unsafe)]

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
	MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _, MTLComputeCommandEncoder as _,
	MTLComputePipelineState as _, MTLDevice as _, MTLLibrary as _,
};

/// Metal's `NSUInteger` (64-bit on every Apple Silicon / x86_64 target).
pub type NSUInteger = u64;

/// Resource options (storage / cache / hazard-tracking bit flags) — objc2's bitflags
/// type, with the same associated constants (`StorageModeShared`, ...) metal-rs had.
pub use objc2_metal::MTLResourceOptions;

/// `MTLSize` with `u64` fields, as metal-rs exposed it.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MTLSize
{
	pub width: NSUInteger,
	pub height: NSUInteger,
	pub depth: NSUInteger,
}

impl MTLSize
{
	pub fn new(width: NSUInteger, height: NSUInteger, depth: NSUInteger) -> Self
	{
		Self { width, height, depth }
	}

	fn raw(self) -> objc2_metal::MTLSize
	{
		objc2_metal::MTLSize {
			width: self.width as usize,
			height: self.height as usize,
			depth: self.depth as usize,
		}
	}

	fn from_raw(s: objc2_metal::MTLSize) -> Self
	{
		Self::new(s.width as u64, s.height as u64, s.depth as u64)
	}
}

/// Command-buffer status (same variants, values and `Debug` text as metal-rs).
#[repr(u32)]
#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MTLCommandBufferStatus
{
	NotEnqueued = 0,
	Enqueued = 1,
	Committed = 2,
	Scheduled = 3,
	Completed = 4,
	Error = 5,
}

impl MTLCommandBufferStatus
{
	fn from_raw(s: objc2_metal::MTLCommandBufferStatus) -> Self
	{
		match s.0
		{
			0 => Self::NotEnqueued,
			1 => Self::Enqueued,
			2 => Self::Committed,
			3 => Self::Scheduled,
			4 => Self::Completed,
			5 => Self::Error,
			other => panic!("MTLCommandBufferStatus: unknown raw value {other}"),
		}
	}
}

/// Function-constant data types the kernels specialise on (metal-rs values).
#[repr(u64)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MTLDataType
{
	UInt = 33,
	Bool = 53,
}

/// Metal Shading Language versions the workspace pins (metal-rs names).
#[repr(u64)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MTLLanguageVersion
{
	V3_0 = 0x30000,
	V3_1 = 0x30001,
}

fn ns_error_text(err: &NSError) -> String
{
	err.localizedDescription().to_string()
}

macro_rules! wrapper
{
	($(#[$m:meta])* $name:ident, $alias:ident, $inner:ty) => {
		$(#[$m])*
		#[derive(Clone, Debug)]
		pub struct $name($inner);
		// SAFETY: as metal-rs declared for the same objects; Metal device,
		// buffer, queue, library and pipeline objects are thread-safe, and the
		// callers never share an in-flight command buffer/encoder across threads.
		unsafe impl Send for $name {}
		unsafe impl Sync for $name {}
		/// metal-rs borrowed-reference name; here the owned type itself.
		pub type $alias = $name;
	};
}

wrapper!(
	/// A Metal GPU device.
	Device, DeviceRef, Retained<ProtocolObject<dyn objc2_metal::MTLDevice>>
);
wrapper!(
	/// A Metal buffer.
	Buffer, BufferRef, Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>
);
wrapper!(
	/// A Metal command queue.
	CommandQueue, CommandQueueRef, Retained<ProtocolObject<dyn objc2_metal::MTLCommandQueue>>
);
wrapper!(
	/// A Metal command buffer.
	CommandBuffer, CommandBufferRef, Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>
);
wrapper!(
	/// A Metal compute command encoder.
	ComputeCommandEncoder, ComputeCommandEncoderRef, Retained<ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>>
);
wrapper!(
	/// A compiled compute pipeline.
	ComputePipelineState, ComputePipelineStateRef, Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>
);
wrapper!(
	/// A compiled shader library.
	Library, LibraryRef, Retained<ProtocolObject<dyn objc2_metal::MTLLibrary>>
);
wrapper!(
	/// A shader function from a library.
	Function, FunctionRef, Retained<ProtocolObject<dyn objc2_metal::MTLFunction>>
);
wrapper!(
	/// Shader compile options.
	CompileOptions, CompileOptionsRef, Retained<objc2_metal::MTLCompileOptions>
);
wrapper!(
	/// Function-constant values for kernel specialisation.
	FunctionConstantValues, FunctionConstantValuesRef, Retained<objc2_metal::MTLFunctionConstantValues>
);

fn expect_buffer(buffer: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>, what: &str, length: NSUInteger) -> Buffer
{
	Buffer(buffer.unwrap_or_else(|| panic!("Metal {what}: device returned nil for a {length}-byte buffer")))
}

fn non_null(ptr: *const c_void, what: &str) -> NonNull<c_void>
{
	NonNull::new(ptr as *mut c_void).unwrap_or_else(|| panic!("Metal {what}: null host pointer"))
}

impl Device
{
	/// `MTLCreateSystemDefaultDevice()`; `None` when Metal is unavailable.
	pub fn system_default() -> Option<Self>
	{
		objc2_metal::MTLCreateSystemDefaultDevice().map(Self)
	}

	pub fn name(&self) -> String
	{
		self.0.name().to_string()
	}

	pub fn has_unified_memory(&self) -> bool
	{
		self.0.hasUnifiedMemory()
	}

	pub fn max_threads_per_threadgroup(&self) -> MTLSize
	{
		MTLSize::from_raw(self.0.maxThreadsPerThreadgroup())
	}

	pub fn recommended_max_working_set_size(&self) -> u64
	{
		self.0.recommendedMaxWorkingSetSize()
	}

	pub fn new_buffer(&self, length: NSUInteger, options: MTLResourceOptions) -> Buffer
	{
		expect_buffer(self.0.newBufferWithLength_options(length as usize, options), "new_buffer", length)
	}

	pub fn new_buffer_with_data(&self, bytes: *const c_void, length: NSUInteger, options: MTLResourceOptions) -> Buffer
	{
		let ptr = non_null(bytes, "new_buffer_with_data");
		// SAFETY: the caller passes `length` readable bytes at `bytes`; Metal copies them.
		let buffer = unsafe { self.0.newBufferWithBytes_length_options(ptr, length as usize, options) };
		expect_buffer(buffer, "new_buffer_with_data", length)
	}

	/// Alias host memory (page-aligned, page-multiple) without copying. Only a
	/// nil deallocator is supported (the host allocation owns the memory), which
	/// is the only form the workspace uses: pass `None`.
	pub fn new_buffer_with_bytes_no_copy(
		&self,
		bytes: *const c_void,
		length: NSUInteger,
		options: MTLResourceOptions,
		deallocator: Option<&NoDeallocator>,
	) -> Buffer
	{
		let _ = deallocator;
		let ptr = non_null(bytes, "new_buffer_with_bytes_no_copy");
		// SAFETY: the caller keeps the aliased allocation alive and unmoved for
		// the buffer's lifetime (see `metal_input_buffer.rs`).
		let buffer = unsafe { self.0.newBufferWithBytesNoCopy_length_options_deallocator(ptr, length as usize, options, None) };
		expect_buffer(buffer, "new_buffer_with_bytes_no_copy", length)
	}

	pub fn new_command_queue(&self) -> CommandQueue
	{
		CommandQueue(self.0.newCommandQueue().expect("Metal newCommandQueue returned nil"))
	}

	/// Compile `src`. Like metal-rs, an error is returned only when no library was
	/// produced (warnings alone still yield the library).
	pub fn new_library_with_source(&self, src: &str, options: &CompileOptions) -> Result<Library, String>
	{
		let source = NSString::from_str(src);
		self.0.newLibraryWithSource_options_error(&source, Some(&options.0)).map(Library).map_err(|e| ns_error_text(&e))
	}

	pub fn new_compute_pipeline_state_with_function(&self, function: &Function) -> Result<ComputePipelineState, String>
	{
		self.0.newComputePipelineStateWithFunction_error(&function.0).map(ComputePipelineState).map_err(|e| ns_error_text(&e))
	}
}

/// Uninhabited: `new_buffer_with_bytes_no_copy` takes only a `None` deallocator.
pub enum NoDeallocator {}

impl Buffer
{
	pub fn contents(&self) -> *mut c_void
	{
		self.0.contents().as_ptr()
	}

	pub fn length(&self) -> NSUInteger
	{
		self.0.length() as u64
	}
}

impl CommandQueue
{
	pub fn new_command_buffer(&self) -> CommandBuffer
	{
		CommandBuffer(self.0.commandBuffer().expect("Metal commandBuffer returned nil"))
	}
}

impl CommandBuffer
{
	pub fn new_compute_command_encoder(&self) -> ComputeCommandEncoder
	{
		ComputeCommandEncoder(self.0.computeCommandEncoder().expect("Metal computeCommandEncoder returned nil"))
	}

	pub fn commit(&self)
	{
		self.0.commit()
	}

	pub fn wait_until_completed(&self)
	{
		self.0.waitUntilCompleted()
	}

	pub fn status(&self) -> MTLCommandBufferStatus
	{
		MTLCommandBufferStatus::from_raw(self.0.status())
	}
}

impl ComputeCommandEncoder
{
	pub fn set_compute_pipeline_state(&self, state: &ComputePipelineState)
	{
		self.0.setComputePipelineState(&state.0)
	}

	pub fn set_buffer(&self, index: NSUInteger, buffer: Option<&Buffer>, offset: NSUInteger)
	{
		// SAFETY: the bound buffer is retained by the command buffer until it completes.
		unsafe { self.0.setBuffer_offset_atIndex(buffer.map(|b| &*b.0), offset as usize, index as usize) }
	}

	pub fn dispatch_threads(&self, threads_per_grid: MTLSize, threads_per_threadgroup: MTLSize)
	{
		self.0.dispatchThreads_threadsPerThreadgroup(threads_per_grid.raw(), threads_per_threadgroup.raw())
	}

	pub fn dispatch_thread_groups(&self, threadgroups_per_grid: MTLSize, threads_per_threadgroup: MTLSize)
	{
		self.0.dispatchThreadgroups_threadsPerThreadgroup(threadgroups_per_grid.raw(), threads_per_threadgroup.raw())
	}

	pub fn end_encoding(&self)
	{
		self.0.endEncoding()
	}
}

impl ComputePipelineState
{
	pub fn max_total_threads_per_threadgroup(&self) -> NSUInteger
	{
		self.0.maxTotalThreadsPerThreadgroup() as u64
	}

	pub fn thread_execution_width(&self) -> NSUInteger
	{
		self.0.threadExecutionWidth() as u64
	}
}

impl Library
{
	/// `newFunctionWithName:` (no constants) or `newFunctionWithName:constantValues:error:`.
	/// Error text matches metal-rs: the NSError description, or "Function 'x' does not exist".
	pub fn get_function(&self, name: &str, constants: Option<FunctionConstantValues>) -> Result<Function, String>
	{
		let ns_name = NSString::from_str(name);
		let function = match constants
		{
			Some(c) => self.0.newFunctionWithName_constantValues_error(&ns_name, &c.0).map_err(|e| ns_error_text(&e))?,
			None => self.0.newFunctionWithName(&ns_name).ok_or_else(|| format!("Function '{}' does not exist", name))?,
		};
		Ok(Function(function))
	}
}

impl Default for CompileOptions
{
	fn default() -> Self
	{
		Self::new()
	}
}

impl CompileOptions
{
	pub fn new() -> Self
	{
		Self(objc2_metal::MTLCompileOptions::new())
	}

	pub fn set_language_version(&self, version: MTLLanguageVersion)
	{
		self.0.setLanguageVersion(objc2_metal::MTLLanguageVersion(version as usize))
	}

	/// `setFastMathEnabled:` — the same (deprecated-in-SDK) selector metal-rs sent,
	/// kept so the strict-math pipelines compile exactly as before.
	#[allow(deprecated)]
	pub fn set_fast_math_enabled(&self, enabled: bool)
	{
		self.0.setFastMathEnabled(enabled)
	}
}

impl Default for FunctionConstantValues
{
	fn default() -> Self
	{
		Self::new()
	}
}

impl FunctionConstantValues
{
	pub fn new() -> Self
	{
		Self(objc2_metal::MTLFunctionConstantValues::new())
	}

	/// `setConstantValue:type:atIndex:` — Metal copies the value immediately.
	pub fn set_constant_value_at_index(&self, value: *const c_void, ty: MTLDataType, index: NSUInteger)
	{
		let ptr = non_null(value, "set_constant_value_at_index");
		// SAFETY: `value` points at a live value of type `ty` (caller contract, as in metal-rs).
		unsafe { self.0.setConstantValue_type_atIndex(ptr, objc2_metal::MTLDataType(ty as usize), index as usize) }
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// The enums carry the exact Metal ABI values (a mismatch would silently
	/// specialise the wrong constant type or language version).
	#[test]
	fn enum_values_match_objc2_metal()
	{
		assert_eq!(MTLDataType::Bool as usize, objc2_metal::MTLDataType::Bool.0);
		assert_eq!(MTLDataType::UInt as usize, objc2_metal::MTLDataType::UInt.0);
		assert_eq!(MTLLanguageVersion::V3_0 as usize, objc2_metal::MTLLanguageVersion::Version3_0.0);
		assert_eq!(MTLLanguageVersion::V3_1 as usize, objc2_metal::MTLLanguageVersion::Version3_1.0);
		assert_eq!(MTLCommandBufferStatus::from_raw(objc2_metal::MTLCommandBufferStatus::Completed), MTLCommandBufferStatus::Completed);
		assert_eq!(MTLCommandBufferStatus::from_raw(objc2_metal::MTLCommandBufferStatus::Error), MTLCommandBufferStatus::Error);
	}

	/// Round trip: compile, specialise, dispatch, read back.
	#[test]
	fn compile_dispatch_read_back()
	{
		let Some(device) = Device::system_default() else { return };
		let src = "#include <metal_stdlib>\nusing namespace metal;\nconstant uint K [[function_constant(0)]];\n\
			kernel void add_k(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = out[i] + K; }\n";
		let opts = CompileOptions::new();
		opts.set_language_version(MTLLanguageVersion::V3_1);
		let lib = device.new_library_with_source(src, &opts).expect("compile");
		assert!(lib.get_function("missing", None).unwrap_err().contains("does not exist"));
		let fcv = FunctionConstantValues::new();
		let k: u32 = 5;
		fcv.set_constant_value_at_index(&k as *const u32 as *const _, MTLDataType::UInt, 0);
		let func = lib.get_function("add_k", Some(fcv)).expect("specialise");
		let pso = device.new_compute_pipeline_state_with_function(&func).expect("pipeline");
		assert!(pso.max_total_threads_per_threadgroup() >= 32 && pso.thread_execution_width() >= 1);
		let host: Vec<u32> = (0..64).collect();
		let buf = device.new_buffer_with_data(host.as_ptr() as *const _, 256, MTLResourceOptions::StorageModeShared);
		assert_eq!(buf.length(), 256);
		let queue = device.new_command_queue();
		let cmd = queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&pso);
		enc.set_buffer(0, Some(&buf), 0);
		enc.dispatch_threads(MTLSize::new(64, 1, 1), MTLSize::new(32, 1, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();
		assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
		let out = unsafe { std::slice::from_raw_parts(buf.contents() as *const u32, 64) };
		assert!(out.iter().enumerate().all(|(i, &v)| v == i as u32 + 5));
		assert!(device.new_library_with_source("kernel void broken(", &opts).is_err());
	}
}
