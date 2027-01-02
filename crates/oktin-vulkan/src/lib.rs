//! Optional Vulkan 1.3 FP64-free GPU compute backend for Oktin.
//!
//! Dynamically loads `libvulkan.so.1` / `vulkan-1.dll` via `ash` (`loaded` feature) and
//! dispatches `backends/vulkan/{q4_gemv,rmsnorm,residual_add_rmsnorm,swiglu_fused}.comp`
//! compiled to SPIR-V at build time.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VulkanError {
    NotCompiledWithVulkan,
    LoaderError(String),
    NoDeviceFound,
    NoComputeQueue,
    NoMemoryType,
    DriverError(String),
}

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompiledWithVulkan => write!(
                f,
                "Oktin was built without '--features vulkan'. Rebuild with: cargo build --release -p oktin-daemon --features vulkan"
            ),
            Self::LoaderError(m) => write!(f, "Vulkan loader error: {m}"),
            Self::NoDeviceFound => write!(f, "no compatible Vulkan 1.3 GPU device found"),
            Self::NoComputeQueue => write!(f, "Vulkan GPU exposes no compute queue family"),
            Self::NoMemoryType => write!(f, "no host-visible coherent Vulkan memory type found"),
            Self::DriverError(m) => write!(f, "Vulkan driver error: {m}"),
        }
    }
}

impl std::error::Error for VulkanError {}

pub fn is_compiled() -> bool {
    cfg!(feature = "vulkan")
}

/// Lightweight physical device metadata probed directly via the Vulkan loader
/// (without allocating compute queues or compiling shader pipelines).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VulkanDeviceSummary {
    pub device_name: String,
    pub api_version: String,
    pub driver_version: String,
    pub device_local_mb: u64,
    pub is_integrated: bool,
    pub is_unified_memory: bool,
}

/// Decodes vendor-specific Vulkan `VkPhysicalDeviceProperties::driverVersion` bit encodings.
pub fn decode_driver_version(vendor_id: u32, raw: u32) -> String {
    match vendor_id {
        // NVIDIA (0x10DE): 10-bit major, 8-bit minor, 8-bit secondary, 6-bit tertiary
        0x10DE => format!(
            "{}.{}.{}.{}",
            (raw >> 22) & 0x3FF,
            (raw >> 14) & 0xFF,
            (raw >> 6) & 0xFF,
            raw & 0x3F
        ),
        // Intel Windows (0x8086): 18-bit major, 14-bit minor
        0x8086 if cfg!(target_os = "windows") => format!("{}.{}", raw >> 14, raw & 0x3FFF),
        // Standard Khronos encoding (ARM Mali, AMD, Mesa/RADV/ANV, Qualcomm, etc.): 10/10/12 bits
        _ => format!(
            "{}.{}.{}",
            (raw >> 22) & 0x3FF,
            (raw >> 12) & 0x3FF,
            raw & 0xFFF
        ),
    }
}

#[cfg(feature = "vulkan")]
pub fn probe_device_summary() -> Option<VulkanDeviceSummary> {
    use ash::vk;
    use std::sync::OnceLock;

    // Keep the loaded `ash::Entry` alive for process lifetime (avoiding ICD `dlclose` crashes)
    // and cache the probed metadata so repeated `doctor` calls incur zero loader overhead.
    static CACHE: OnceLock<(Option<ash::Entry>, Option<VulkanDeviceSummary>)> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            // SAFETY: dynamically loads the system Vulkan loader (libvulkan.so / libvulkan.so.1 / vulkan-1.dll).
            let Ok(entry) = (unsafe { ash::Entry::load() }) else {
                return (None, None);
            };
            let app_name = c"oktin";
            let app_info = vk::ApplicationInfo::default()
                .application_name(app_name)
                .application_version(vk::make_api_version(0, 0, 1, 4))
                .api_version(vk::API_VERSION_1_3);
            let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let Ok(instance) = (unsafe { entry.create_instance(&create_info, None) }) else {
                return (Some(entry), None);
            };

            let pdevs = unsafe { instance.enumerate_physical_devices() }.ok();
            let mut best: Option<(u32, VulkanDeviceSummary)> = None;
            if let Some(pdevs) = pdevs {
                for pdev in pdevs {
                    let props = unsafe { instance.get_physical_device_properties(pdev) };
                    if props.device_type == vk::PhysicalDeviceType::CPU {
                        continue;
                    }
                    let device_name = props
                        .device_name_as_c_str()
                        .map(|c| c.to_string_lossy().to_string())
                        .unwrap_or_default();
                    let lower_name = device_name.to_ascii_lowercase();
                    if lower_name.contains("llvmpipe")
                        || lower_name.contains("lavapipe")
                        || lower_name.contains("swiftshader")
                    {
                        continue;
                    }
                    let qfams =
                        unsafe { instance.get_physical_device_queue_family_properties(pdev) };
                    if !qfams
                        .iter()
                        .any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    {
                        continue;
                    }
                    let score = match props.device_type {
                        vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                        vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                        vk::PhysicalDeviceType::OTHER => 1,
                        _ => 0,
                    };
                    if best.as_ref().is_some_and(|b| score <= b.0) {
                        continue;
                    }
                    let api_version = format!(
                        "{}.{}.{}",
                        vk::api_version_major(props.api_version),
                        vk::api_version_minor(props.api_version),
                        vk::api_version_patch(props.api_version),
                    );
                    let driver_version =
                        decode_driver_version(props.vendor_id, props.driver_version);
                    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
                    let heap_count =
                        (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
                    let heaps = &mem_props.memory_heaps[..heap_count];
                    let device_local_bytes = heaps
                        .iter()
                        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                        .map(|h| h.size)
                        .max()
                        .unwrap_or(0);
                    let all_heaps_device_local = heap_count > 0
                        && heaps
                            .iter()
                            .all(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
                    let is_integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
                    // Discrete PCIe GPUs expose DEVICE_LOCAL|HOST_VISIBLE BAR1/ReBAR memory types
                    // alongside a separate host heap; never classify DISCRETE_GPU as unified.
                    let is_unified_memory = is_integrated
                        || (props.device_type != vk::PhysicalDeviceType::DISCRETE_GPU
                            && all_heaps_device_local);
                    best = Some((
                        score,
                        VulkanDeviceSummary {
                            device_name,
                            api_version,
                            driver_version,
                            device_local_mb: device_local_bytes / (1024 * 1024),
                            is_integrated,
                            is_unified_memory,
                        },
                    ));
                }
            }
            unsafe { instance.destroy_instance(None) };
            (Some(entry), best.map(|(_, s)| s))
        })
        .1
        .clone()
}

#[cfg(not(feature = "vulkan"))]
pub fn probe_device_summary() -> Option<VulkanDeviceSummary> {
    None
}

#[cfg(feature = "vulkan")]
mod runtime {
    use super::VulkanError;
    use ash::vk;
    use std::ffi::CStr;
    use std::sync::Mutex;

    const Q4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/q4_gemv.spv"));
    const RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));
    const RESIDUAL_ADD_RMSNORM_SPV: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/residual_add_rmsnorm.spv"));
    const SWIGLU_FUSED_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/swiglu_fused.spv"));

    /// All 18 compiled Vulkan 1.3 FP64-free SPIR-V shader modules (canonical op parity).
    pub const ALL_SPIRV_MODULES: &[(&str, &[u8])] = &[
        ("q4_gemv", Q4_GEMV_SPV),
        ("rmsnorm", RMSNORM_SPV),
        (
            "embed_lookup",
            include_bytes!(concat!(env!("OUT_DIR"), "/embed_lookup.spv")),
        ),
        ("residual_add_rmsnorm", RESIDUAL_ADD_RMSNORM_SPV),
        (
            "quantize_act_q8",
            include_bytes!(concat!(env!("OUT_DIR"), "/quantize_act_q8.spv")),
        ),
        (
            "gemm_prefill",
            include_bytes!(concat!(env!("OUT_DIR"), "/gemm_prefill.spv")),
        ),
        (
            "qkv_proj_fused",
            include_bytes!(concat!(env!("OUT_DIR"), "/qkv_proj_fused.spv")),
        ),
        ("swiglu_fused", SWIGLU_FUSED_SPV),
        (
            "rope_apply",
            include_bytes!(concat!(env!("OUT_DIR"), "/rope_apply.spv")),
        ),
        (
            "kv_append",
            include_bytes!(concat!(env!("OUT_DIR"), "/kv_append.spv")),
        ),
        (
            "attention_decode",
            include_bytes!(concat!(env!("OUT_DIR"), "/attention_decode.spv")),
        ),
        (
            "attention_prefill",
            include_bytes!(concat!(env!("OUT_DIR"), "/attention_prefill.spv")),
        ),
        (
            "mla_absorb_kv",
            include_bytes!(concat!(env!("OUT_DIR"), "/mla_absorb_kv.spv")),
        ),
        (
            "moe_route_gather",
            include_bytes!(concat!(env!("OUT_DIR"), "/moe_route_gather.spv")),
        ),
        (
            "logits_proj",
            include_bytes!(concat!(env!("OUT_DIR"), "/logits_proj.spv")),
        ),
        (
            "rep_penalty",
            include_bytes!(concat!(env!("OUT_DIR"), "/rep_penalty.spv")),
        ),
        (
            "argmax_sample",
            include_bytes!(concat!(env!("OUT_DIR"), "/argmax_sample.spv")),
        ),
        (
            "device_sync_and_mem",
            include_bytes!(concat!(env!("OUT_DIR"), "/device_sync_and_mem.spv")),
        ),
    ];

    /// Computes device-resident KV cache byte budget across all layers for a given [`oktin_protocol::KvMode`].
    pub fn kv_bytes_for_mode(
        n_layers: usize,
        seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        mode: oktin_protocol::KvMode,
    ) -> usize {
        let kv_dim = num_kv_heads * head_dim;
        let per_layer = match mode {
            oktin_protocol::KvMode::Bf16 => seq_len * kv_dim * 4,
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                seq_len * kv_dim * 2 + seq_len * num_kv_heads * 8
            }
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => {
                seq_len * kv_dim + seq_len * (kv_dim / 2) + seq_len * num_kv_heads * 8
            }
        };
        n_layers * per_layer
    }

    fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    struct MappedScratchBuf {
        buf: vk::Buffer,
        mem: vk::DeviceMemory,
        ptr: *mut u8,
        capacity: usize,
    }

    // SAFETY: Access to `MappedScratchBuf` is serialized behind `Mutex<VulkanScratch>`.
    unsafe impl Send for MappedScratchBuf {}

    impl MappedScratchBuf {
        const fn empty() -> Self {
            Self {
                buf: vk::Buffer::null(),
                mem: vk::DeviceMemory::null(),
                ptr: std::ptr::null_mut(),
                capacity: 0,
            }
        }

        fn ensure(
            &mut self,
            device: &ash::Device,
            mem_props: &vk::PhysicalDeviceMemoryProperties,
            prefer_uma: bool,
            host_cached_read: bool,
            needed_bytes: usize,
        ) -> Result<(), VulkanError> {
            let req_cap = needed_bytes.max(16);
            if self.capacity >= req_cap && self.buf != vk::Buffer::null() {
                return Ok(());
            }
            // Release old allocation first so large scratch growth never causes a 2x-3x RAM spike.
            self.destroy(device);
            let alloc_cap = if req_cap <= (1 << 20) {
                req_cap
                    .checked_next_power_of_two()
                    .unwrap_or(req_cap)
                    .max(4096)
            } else {
                req_cap
                    .checked_add(65_535)
                    .map(|v| v & !65_535)
                    .unwrap_or(req_cap)
            };
            let bci = vk::BufferCreateInfo::default()
                .size(alloc_cap as u64)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { device.create_buffer(&bci, None) }
                .map_err(|e| VulkanError::DriverError(format!("scratch create_buffer: {e}")))?;
            let req = unsafe { device.get_buffer_memory_requirements(buf) };
            let hc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let hcc = hc | vk::MemoryPropertyFlags::HOST_CACHED;
            let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let mem_idx = if prefer_uma {
                if host_cached_read {
                    // Prefer cached coherent UMA RAM for fast CPU readback (logits / residual).
                    find_mem_type_filtered(
                        mem_props,
                        req.memory_type_bits,
                        dl | hcc,
                        vk::MemoryPropertyFlags::empty(),
                    )
                    .or_else(|_| {
                        find_mem_type_filtered(
                            mem_props,
                            req.memory_type_bits,
                            dl | hc,
                            vk::MemoryPropertyFlags::empty(),
                        )
                    })
                    .or_else(|_| {
                        find_mem_type_filtered(
                            mem_props,
                            req.memory_type_bits,
                            hcc,
                            vk::MemoryPropertyFlags::empty(),
                        )
                    })
                    .or_else(|_| {
                        find_mem_type_filtered(
                            mem_props,
                            req.memory_type_bits,
                            hc,
                            vk::MemoryPropertyFlags::empty(),
                        )
                    })
                } else {
                    find_mem_type_filtered(
                        mem_props,
                        req.memory_type_bits,
                        dl | hc,
                        vk::MemoryPropertyFlags::empty(),
                    )
                    .or_else(|_| {
                        find_mem_type_filtered(
                            mem_props,
                            req.memory_type_bits,
                            hc,
                            vk::MemoryPropertyFlags::empty(),
                        )
                    })
                }
            } else if host_cached_read {
                // On discrete GPUs, keep scratch in host RAM (excluding DEVICE_LOCAL PCIe BAR).
                find_mem_type_filtered(mem_props, req.memory_type_bits, hcc, dl)
                    .or_else(|_| find_mem_type_filtered(mem_props, req.memory_type_bits, hc, dl))
                    .or_else(|_| {
                        find_mem_type_filtered(
                            mem_props,
                            req.memory_type_bits,
                            hc,
                            vk::MemoryPropertyFlags::empty(),
                        )
                    })
            } else {
                find_mem_type_filtered(mem_props, req.memory_type_bits, hc, dl).or_else(|_| {
                    find_mem_type_filtered(
                        mem_props,
                        req.memory_type_bits,
                        hc,
                        vk::MemoryPropertyFlags::empty(),
                    )
                })
            };
            let mem_idx = match mem_idx {
                Ok(i) => i,
                Err(e) => {
                    unsafe { device.destroy_buffer(buf, None) };
                    return Err(e);
                }
            };
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_idx);
            let mem = match unsafe { device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { device.destroy_buffer(buf, None) };
                    return Err(VulkanError::DriverError(format!(
                        "scratch allocate_memory: {e}"
                    )));
                }
            };
            if let Err(e) = unsafe { device.bind_buffer_memory(buf, mem, 0) } {
                unsafe {
                    device.destroy_buffer(buf, None);
                    device.free_memory(mem, None);
                }
                return Err(VulkanError::DriverError(format!(
                    "scratch bind_buffer_memory: {e}"
                )));
            }
            let ptr = match unsafe {
                device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => p as *mut u8,
                Err(e) => {
                    unsafe {
                        device.destroy_buffer(buf, None);
                        device.free_memory(mem, None);
                    }
                    return Err(VulkanError::DriverError(format!("scratch map_memory: {e}")));
                }
            };
            self.buf = buf;
            self.mem = mem;
            self.ptr = ptr;
            self.capacity = alloc_cap;
            Ok(())
        }

        fn write_bytes(&mut self, src: &[u8]) {
            debug_assert!(src.len() <= self.capacity);
            if !src.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr, src.len());
                }
            }
        }

        fn write_f32(&mut self, src: &[f32]) {
            let bytes = unsafe {
                std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
            };
            self.write_bytes(bytes);
        }

        fn read_f32(&self, count: usize) -> Vec<f32> {
            debug_assert!(count * 4 <= self.capacity);
            let mut out = vec![0.0f32; count];
            if count > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr, out.as_mut_ptr() as *mut u8, count * 4);
                }
            }
            out
        }

        fn read_f32_into(&self, dst: &mut [f32]) {
            let byte_len = std::mem::size_of_val(dst);
            debug_assert!(byte_len <= self.capacity);
            if byte_len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr, dst.as_mut_ptr() as *mut u8, byte_len);
                }
            }
        }

        fn add_f32_into(&self, dst: &mut [f32]) {
            debug_assert!(dst.len() * 4 <= self.capacity);
            if (self.ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                // SAFETY: Vulkan mapped memory satisfies f32 alignment and `dst.len() * 4 <= self.capacity`.
                let src = unsafe { std::slice::from_raw_parts(self.ptr as *const f32, dst.len()) };
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            } else {
                for (i, d) in dst.iter_mut().enumerate() {
                    // SAFETY: `i * 4 + 4 <= self.capacity` and `read_unaligned` requires no alignment.
                    let val =
                        unsafe { std::ptr::read_unaligned(self.ptr.add(i * 4) as *const f32) };
                    *d += val;
                }
            }
        }

        fn destroy(&mut self, device: &ash::Device) {
            if self.buf != vk::Buffer::null() {
                unsafe {
                    device.unmap_memory(self.mem);
                    device.destroy_buffer(self.buf, None);
                    device.free_memory(self.mem, None);
                }
                self.buf = vk::Buffer::null();
                self.mem = vk::DeviceMemory::null();
                self.ptr = std::ptr::null_mut();
                self.capacity = 0;
            }
        }
    }

    struct VulkanScratch {
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        desc_pool: vk::DescriptorPool,
        needs_drain: bool,
        w_tmp: MappedScratchBuf,
        s_tmp: MappedScratchBuf,
        x_in: MappedScratchBuf,
        h: MappedScratchBuf,
        norm_w: MappedScratchBuf,
        normed: MappedScratchBuf,
        out0: MappedScratchBuf,
        out1: MappedScratchBuf,
        out2: MappedScratchBuf,
    }

    // SAFETY: `VulkanScratch` is only accessed through `Mutex<VulkanScratch>`.
    unsafe impl Send for VulkanScratch {}

    impl VulkanScratch {
        fn new(device: &ash::Device, cmd_pool: vk::CommandPool) -> Result<Self, VulkanError> {
            let cb_ai = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = unsafe { device.allocate_command_buffers(&cb_ai) }
                .map_err(|e| VulkanError::DriverError(format!("scratch alloc_cmd: {e}")))?[0];
            let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            {
                Ok(f) => f,
                Err(e) => {
                    unsafe { device.free_command_buffers(cmd_pool, &[cmd]) };
                    return Err(VulkanError::DriverError(format!(
                        "scratch create_fence: {e}"
                    )));
                }
            };
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(64)];
            let dp_ci = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&pool_sizes)
                .max_sets(16);
            let desc_pool = match unsafe { device.create_descriptor_pool(&dp_ci, None) } {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        device.destroy_fence(fence, None);
                        device.free_command_buffers(cmd_pool, &[cmd]);
                    }
                    return Err(VulkanError::DriverError(format!(
                        "scratch create_descriptor_pool: {e}"
                    )));
                }
            };
            Ok(Self {
                cmd,
                fence,
                desc_pool,
                needs_drain: false,
                w_tmp: MappedScratchBuf::empty(),
                s_tmp: MappedScratchBuf::empty(),
                x_in: MappedScratchBuf::empty(),
                h: MappedScratchBuf::empty(),
                norm_w: MappedScratchBuf::empty(),
                normed: MappedScratchBuf::empty(),
                out0: MappedScratchBuf::empty(),
                out1: MappedScratchBuf::empty(),
                out2: MappedScratchBuf::empty(),
            })
        }

        fn ensure_idle(
            &mut self,
            device: &ash::Device,
            queue: vk::Queue,
        ) -> Result<(), VulkanError> {
            if self.needs_drain {
                unsafe { device.queue_wait_idle(queue) }
                    .map_err(|e| VulkanError::DriverError(format!("queue_wait_idle: {e}")))?;
                self.needs_drain = false;
            }
            Ok(())
        }

        fn begin_batch(
            &mut self,
            device: &ash::Device,
            queue: vk::Queue,
        ) -> Result<(), VulkanError> {
            self.ensure_idle(device, queue)?;
            unsafe {
                device
                    .reset_descriptor_pool(self.desc_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| VulkanError::DriverError(format!("reset_descriptor_pool: {e}")))?;
                device
                    .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| VulkanError::DriverError(format!("reset_command_buffer: {e}")))?;
                let bi = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                device
                    .begin_command_buffer(self.cmd, &bi)
                    .map_err(|e| VulkanError::DriverError(format!("begin_cmd: {e}")))?;
            }
            Ok(())
        }

        fn copy_buffer_sync(
            &mut self,
            device: &ash::Device,
            queue: vk::Queue,
            src: vk::Buffer,
            dst: vk::Buffer,
            size: u64,
        ) -> Result<(), VulkanError> {
            self.ensure_idle(device, queue)?;
            unsafe {
                device
                    .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| VulkanError::DriverError(format!("reset_copy_cmd: {e}")))?;
                let bi = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                device
                    .begin_command_buffer(self.cmd, &bi)
                    .map_err(|e| VulkanError::DriverError(format!("begin_copy_cmd: {e}")))?;
                let region = [vk::BufferCopy::default().size(size)];
                device.cmd_copy_buffer(self.cmd, src, dst, &region);
                device
                    .end_command_buffer(self.cmd)
                    .map_err(|e| VulkanError::DriverError(format!("end_copy_cmd: {e}")))?;
                device
                    .reset_fences(&[self.fence])
                    .map_err(|e| VulkanError::DriverError(format!("reset_copy_fence: {e}")))?;
                let submits =
                    [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd))];
                device
                    .queue_submit(queue, &submits, self.fence)
                    .map_err(|e| VulkanError::DriverError(format!("stage_copy_submit: {e}")))?;
                if let Err(e) = device.wait_for_fences(&[self.fence], true, u64::MAX) {
                    self.needs_drain = device.queue_wait_idle(queue).is_err();
                    return Err(VulkanError::DriverError(format!("stage_copy_wait: {e}")));
                }
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn record_dispatch(
            &self,
            device: &ash::Device,
            dsl: vk::DescriptorSetLayout,
            pl: vk::PipelineLayout,
            pipe: vk::Pipeline,
            bufs: &[(vk::Buffer, u64)],
            push_consts: &[u8],
            groups_x: u32,
        ) -> Result<(), VulkanError> {
            debug_assert!(bufs.len() <= 4);
            let set_layouts = [dsl];
            let ds_ai = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.desc_pool)
                .set_layouts(&set_layouts);
            let dset = unsafe { device.allocate_descriptor_sets(&ds_ai) }
                .map_err(|e| VulkanError::DriverError(format!("allocate_descriptor_sets: {e}")))?
                [0];

            let mut infos = [vk::DescriptorBufferInfo::default(); 4];
            for (i, &(b, r)) in bufs.iter().enumerate() {
                infos[i] = vk::DescriptorBufferInfo::default()
                    .buffer(b)
                    .offset(0)
                    .range(r);
            }
            let mut writes = [vk::WriteDescriptorSet::default(); 4];
            for i in 0..bufs.len() {
                writes[i] = vk::WriteDescriptorSet::default()
                    .dst_set(dset)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&infos[i]));
            }
            unsafe {
                device.update_descriptor_sets(&writes[..bufs.len()], &[]);
                device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                device.cmd_bind_descriptor_sets(
                    self.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pl,
                    0,
                    &[dset],
                    &[],
                );
                device.cmd_push_constants(
                    self.cmd,
                    pl,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_consts,
                );
                device.cmd_dispatch(self.cmd, groups_x, 1, 1);
            }
            Ok(())
        }

        fn cmd_compute_barrier(&self, device: &ash::Device) {
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            unsafe {
                device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }
        }

        fn submit_and_wait(
            &mut self,
            device: &ash::Device,
            queue: vk::Queue,
        ) -> Result<(), VulkanError> {
            // Flush GPU compute writes into the host-coherent domain (critical on mobile UMA/Mali L2).
            let host_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            unsafe {
                device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host_barrier,
                    &[],
                    &[],
                );
                device
                    .end_command_buffer(self.cmd)
                    .map_err(|e| VulkanError::DriverError(format!("end_cmd: {e}")))?;
                device
                    .reset_fences(&[self.fence])
                    .map_err(|e| VulkanError::DriverError(format!("reset_fences: {e}")))?;
                let submits =
                    [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd))];
                device
                    .queue_submit(queue, &submits, self.fence)
                    .map_err(|e| VulkanError::DriverError(format!("queue_submit: {e}")))?;
                if let Err(e) = device.wait_for_fences(&[self.fence], true, u64::MAX) {
                    self.needs_drain = device.queue_wait_idle(queue).is_err();
                    return Err(VulkanError::DriverError(format!("wait_for_fences: {e}")));
                }
            }
            Ok(())
        }

        fn destroy(&mut self, device: &ash::Device, cmd_pool: vk::CommandPool) {
            self.w_tmp.destroy(device);
            self.s_tmp.destroy(device);
            self.x_in.destroy(device);
            self.h.destroy(device);
            self.norm_w.destroy(device);
            self.normed.destroy(device);
            self.out0.destroy(device);
            self.out1.destroy(device);
            self.out2.destroy(device);
            unsafe {
                if self.desc_pool != vk::DescriptorPool::null() {
                    device.destroy_descriptor_pool(self.desc_pool, None);
                    self.desc_pool = vk::DescriptorPool::null();
                }
                if self.fence != vk::Fence::null() {
                    device.destroy_fence(self.fence, None);
                    self.fence = vk::Fence::null();
                }
                if self.cmd != vk::CommandBuffer::null() {
                    device.free_command_buffers(cmd_pool, &[self.cmd]);
                    self.cmd = vk::CommandBuffer::null();
                }
            }
        }
    }

    fn find_mem_type_filtered(
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        forbidden: vk::MemoryPropertyFlags,
    ) -> Result<u32, VulkanError> {
        for i in 0..mem_props.memory_type_count {
            let flags = mem_props.memory_types[i as usize].property_flags;
            if (type_bits & (1 << i)) != 0
                && flags.contains(required)
                && !flags.intersects(forbidden)
            {
                return Ok(i);
            }
        }
        Err(VulkanError::NoMemoryType)
    }

    fn find_mem_type(
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
    ) -> Result<u32, VulkanError> {
        find_mem_type_filtered(
            mem_props,
            type_bits,
            required,
            vk::MemoryPropertyFlags::empty(),
        )
    }

    fn destroy_pipeline_triple(
        device: &ash::Device,
        dsl: vk::DescriptorSetLayout,
        pl: vk::PipelineLayout,
        pipe: vk::Pipeline,
    ) {
        unsafe {
            device.destroy_pipeline(pipe, None);
            device.destroy_pipeline_layout(pl, None);
            device.destroy_descriptor_set_layout(dsl, None);
        }
    }

    #[inline]
    fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
        debug_assert_eq!(x.len(), w.len());
        let n = x.len().min(w.len());
        if n == 0 {
            return;
        }
        let mut sum_sq = 0.0f32;
        for &v in &x[..n] {
            sum_sq = v.mul_add(v, sum_sq);
        }
        let inv_rms = 1.0f32 / (sum_sq / (n as f32) + eps).sqrt();
        for (xi, &wi) in x[..n].iter_mut().zip(&w[..n]) {
            *xi = *xi * inv_rms * wi;
        }
    }

    /// Cap retained scratch capacity for one-off non-resident weight uploads on UMA devices.
    const MAX_RETAINED_WEIGHT_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
    /// Output rows computed per workgroup by `backends/vulkan/q4_gemv.comp` (`local_size = 16x4`).
    const Q4_GEMV_ROWS_PER_WG: u32 = 16;

    pub struct VulkanComputeDevice {
        _entry: ash::Entry,
        instance: ash::Instance,
        device: ash::Device,
        queue: vk::Queue,
        queue_family_index: u32,
        mem_props: vk::PhysicalDeviceMemoryProperties,
        is_unified_memory: bool,
        max_storage_buffer_range: u64,
        max_compute_work_group_count_x: u32,
        cmd_pool: vk::CommandPool,
        q4_dsl: vk::DescriptorSetLayout,
        q4_pl: vk::PipelineLayout,
        q4_pipe: vk::Pipeline,
        rms_dsl: vk::DescriptorSetLayout,
        rms_pl: vk::PipelineLayout,
        rms_pipe: vk::Pipeline,
        res_rms_dsl: vk::DescriptorSetLayout,
        res_rms_pl: vk::PipelineLayout,
        res_rms_pipe: vk::Pipeline,
        swiglu_dsl: vk::DescriptorSetLayout,
        swiglu_pl: vk::PipelineLayout,
        swiglu_pipe: vk::Pipeline,
        scratch: Mutex<VulkanScratch>,
        pub device_name: String,
    }

    impl VulkanComputeDevice {
        pub fn new() -> Result<Self, VulkanError> {
            // SAFETY: dynamically loads the system Vulkan loader (libvulkan.so.1 / vulkan-1.dll).
            let entry = unsafe { ash::Entry::load() }
                .map_err(|e| VulkanError::LoaderError(e.to_string()))?;
            let app_name = c"oktin";
            let app_info = vk::ApplicationInfo::default()
                .application_name(app_name)
                .application_version(vk::make_api_version(0, 0, 1, 2))
                .api_version(vk::API_VERSION_1_3);
            let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = unsafe { entry.create_instance(&create_info, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_instance: {e}")))?;

            let pdevs = match unsafe { instance.enumerate_physical_devices() } {
                Ok(p) => p,
                Err(e) => {
                    unsafe { instance.destroy_instance(None) };
                    return Err(VulkanError::DriverError(format!(
                        "enumerate_physical_devices: {e}"
                    )));
                }
            };
            if pdevs.is_empty() {
                unsafe { instance.destroy_instance(None) };
                return Err(VulkanError::NoDeviceFound);
            }

            // Pick best hardware GPU: discrete > integrated > other > CPU (llvmpipe/lavapipe).
            #[allow(clippy::type_complexity)]
            let mut best: Option<(
                u32,
                vk::PhysicalDevice,
                vk::PhysicalDeviceType,
                u64,
                u32,
                u32,
                String,
            )> = None;
            for pdev in pdevs {
                let props = unsafe { instance.get_physical_device_properties(pdev) };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .to_string();
                let qfams = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
                // Prefer a dedicated async COMPUTE queue family (no GRAPHICS bit) when exposed
                // (e.g. Intel Arc A750 qfam[1]); fall back to any COMPUTE-capable family.
                let Some(qfi) = qfams
                    .iter()
                    .position(|q| {
                        q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    })
                    .or_else(|| {
                        qfams
                            .iter()
                            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    })
                else {
                    continue;
                };
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    vk::PhysicalDeviceType::OTHER => 1,
                    _ => 0,
                };
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((
                        score,
                        pdev,
                        props.device_type,
                        props.limits.max_storage_buffer_range as u64,
                        props.limits.max_compute_work_group_count[0],
                        qfi as u32,
                        name,
                    ));
                }
            }
            let Some((
                _,
                pdev,
                device_type,
                max_storage_buffer_range,
                max_compute_work_group_count_x,
                queue_family_index,
                device_name,
            )) = best
            else {
                unsafe { instance.destroy_instance(None) };
                return Err(VulkanError::NoComputeQueue);
            };

            let priorities = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities)];
            let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci);
            let device = match unsafe { instance.create_device(pdev, &dci, None) } {
                Ok(d) => d,
                Err(e) => {
                    unsafe { instance.destroy_instance(None) };
                    return Err(VulkanError::DriverError(format!("create_device: {e}")));
                }
            };
            let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
            let heap_count =
                (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
            let all_heaps_device_local = heap_count > 0
                && mem_props.memory_heaps[..heap_count]
                    .iter()
                    .all(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
            let is_unified_memory = device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
                || (device_type != vk::PhysicalDeviceType::DISCRETE_GPU && all_heaps_device_local);

            let pool_ci = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = match unsafe { device.create_command_pool(&pool_ci, None) } {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(VulkanError::DriverError(format!(
                        "create_command_pool: {e}"
                    )));
                }
            };

            let (q4_dsl, q4_pl, q4_pipe) = match Self::build_pipeline(&device, Q4_GEMV_SPV, 4, 8) {
                Ok(t) => t,
                Err(e) => {
                    unsafe {
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(e);
                }
            };
            let (rms_dsl, rms_pl, rms_pipe) = match Self::build_pipeline(&device, RMSNORM_SPV, 3, 8)
            {
                Ok(t) => t,
                Err(e) => {
                    destroy_pipeline_triple(&device, q4_dsl, q4_pl, q4_pipe);
                    unsafe {
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(e);
                }
            };
            let (res_rms_dsl, res_rms_pl, res_rms_pipe) =
                match Self::build_pipeline(&device, RESIDUAL_ADD_RMSNORM_SPV, 4, 8) {
                    Ok(t) => t,
                    Err(e) => {
                        destroy_pipeline_triple(&device, rms_dsl, rms_pl, rms_pipe);
                        destroy_pipeline_triple(&device, q4_dsl, q4_pl, q4_pipe);
                        unsafe {
                            device.destroy_command_pool(cmd_pool, None);
                            device.destroy_device(None);
                            instance.destroy_instance(None);
                        }
                        return Err(e);
                    }
                };
            let (swiglu_dsl, swiglu_pl, swiglu_pipe) =
                match Self::build_pipeline(&device, SWIGLU_FUSED_SPV, 3, 4) {
                    Ok(t) => t,
                    Err(e) => {
                        destroy_pipeline_triple(&device, res_rms_dsl, res_rms_pl, res_rms_pipe);
                        destroy_pipeline_triple(&device, rms_dsl, rms_pl, rms_pipe);
                        destroy_pipeline_triple(&device, q4_dsl, q4_pl, q4_pipe);
                        unsafe {
                            device.destroy_command_pool(cmd_pool, None);
                            device.destroy_device(None);
                            instance.destroy_instance(None);
                        }
                        return Err(e);
                    }
                };
            let scratch = match VulkanScratch::new(&device, cmd_pool) {
                Ok(s) => s,
                Err(e) => {
                    destroy_pipeline_triple(&device, swiglu_dsl, swiglu_pl, swiglu_pipe);
                    destroy_pipeline_triple(&device, res_rms_dsl, res_rms_pl, res_rms_pipe);
                    destroy_pipeline_triple(&device, rms_dsl, rms_pl, rms_pipe);
                    destroy_pipeline_triple(&device, q4_dsl, q4_pl, q4_pipe);
                    unsafe {
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(e);
                }
            };

            Ok(Self {
                _entry: entry,
                instance,
                device,
                queue,
                queue_family_index,
                mem_props,
                is_unified_memory,
                max_storage_buffer_range,
                max_compute_work_group_count_x,
                cmd_pool,
                q4_dsl,
                q4_pl,
                q4_pipe,
                rms_dsl,
                rms_pl,
                rms_pipe,
                res_rms_dsl,
                res_rms_pl,
                res_rms_pipe,
                swiglu_dsl,
                swiglu_pl,
                swiglu_pipe,
                scratch: Mutex::new(scratch),
                device_name,
            })
        }

        fn build_pipeline(
            device: &ash::Device,
            spv_bytes: &[u8],
            num_bindings: u32,
            push_const_bytes: u32,
        ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), VulkanError>
        {
            let words = bytes_to_words(spv_bytes);
            let sm_ci = vk::ShaderModuleCreateInfo::default().code(&words);
            let sm = unsafe { device.create_shader_module(&sm_ci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_shader_module: {e}")))?;

            let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..num_bindings)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let dsl = match unsafe { device.create_descriptor_set_layout(&dsl_ci, None) } {
                Ok(d) => d,
                Err(e) => {
                    unsafe { device.destroy_shader_module(sm, None) };
                    return Err(VulkanError::DriverError(format!("create_dsl: {e}")));
                }
            };

            let pc_ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_const_bytes)];
            let set_layouts = [dsl];
            let pl_ci = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&pc_ranges);
            let pl = match unsafe { device.create_pipeline_layout(&pl_ci, None) } {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        device.destroy_descriptor_set_layout(dsl, None);
                        device.destroy_shader_module(sm, None);
                    }
                    return Err(VulkanError::DriverError(format!(
                        "create_pipeline_layout: {e}"
                    )));
                }
            };

            let entry_name = c"main";
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(sm)
                .name(entry_name);
            let cp_ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(pl)];
            let pipe = match unsafe {
                device.create_compute_pipelines(vk::PipelineCache::null(), &cp_ci, None)
            } {
                Ok(pipes) => pipes[0],
                Err((_, e)) => {
                    unsafe {
                        device.destroy_pipeline_layout(pl, None);
                        device.destroy_descriptor_set_layout(dsl, None);
                        device.destroy_shader_module(sm, None);
                    }
                    return Err(VulkanError::DriverError(format!(
                        "create_compute_pipeline: {e}"
                    )));
                }
            };
            unsafe { device.destroy_shader_module(sm, None) };
            Ok((dsl, pl, pipe))
        }

        fn find_host_coherent_mem(&self, type_bits: u32) -> Result<u32, VulkanError> {
            let hc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            if !self.is_unified_memory {
                // Keep discrete GPU staging off small DEVICE_LOCAL PCIe BAR heaps.
                if let Ok(idx) = find_mem_type_filtered(
                    &self.mem_props,
                    type_bits,
                    hc,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                ) {
                    return Ok(idx);
                }
            }
            find_mem_type(&self.mem_props, type_bits, hc)
        }

        fn find_device_local_mem(&self, type_bits: u32) -> Result<u32, VulkanError> {
            find_mem_type(
                &self.mem_props,
                type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
        }

        fn find_uma_direct_mem(&self, type_bits: u32) -> Result<u32, VulkanError> {
            find_mem_type(
                &self.mem_props,
                type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        }

        fn create_buffer_with_mem(
            &self,
            size: usize,
            usage: vk::BufferUsageFlags,
            device_local: bool,
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = size.max(16) as u64;
            let bci = vk::BufferCreateInfo::default()
                .size(alloc_size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { self.device.create_buffer(&bci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_buffer: {e}")))?;
            let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
            let mem_idx = if device_local {
                self.find_device_local_mem(req.memory_type_bits)
            } else {
                self.find_host_coherent_mem(req.memory_type_bits)
            };
            let mem_idx = match mem_idx {
                Ok(i) => i,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    return Err(e);
                }
            };
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_idx);
            let mem = match unsafe { self.device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    return Err(VulkanError::DriverError(format!("allocate_memory: {e}")));
                }
            };
            if let Err(e) = unsafe { self.device.bind_buffer_memory(buf, mem, 0) } {
                unsafe {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
                return Err(VulkanError::DriverError(format!("bind_buffer_memory: {e}")));
            }
            Ok((buf, mem))
        }

        fn create_host_buffer(
            &self,
            size: usize,
            init: Option<&[u8]>,
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = size.max(16) as u64;
            let (buf, mem) = self.create_buffer_with_mem(
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            )?;
            if let Some(src) = init {
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(mem, 0, alloc_size, vk::MemoryMapFlags::empty())
                        .map_err(|e| VulkanError::DriverError(format!("map_memory: {e}")))?;
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr as *mut u8, src.len());
                    self.device.unmap_memory(mem);
                }
            }
            Ok((buf, mem))
        }

        /// Stages immutable weights into `DEVICE_LOCAL` Vulkan memory.
        ///
        /// On unified-memory GPUs (e.g. ARM Mali, mobile/iGPU), maps `DEVICE_LOCAL | HOST_VISIBLE
        /// | HOST_COHERENT` directly without a redundant staging copy or queue submit. On discrete
        /// GPUs, stages through a temporary host-visible buffer into `DEVICE_LOCAL` VRAM.
        fn create_device_buffer_staged(
            &self,
            src: &[u8],
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = src.len().max(16) as u64;
            if self.is_unified_memory {
                let bci = vk::BufferCreateInfo::default()
                    .size(alloc_size)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                if let Ok(buf) = unsafe { self.device.create_buffer(&bci, None) } {
                    let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
                    if let Ok(mem_idx) = self.find_uma_direct_mem(req.memory_type_bits) {
                        let ai = vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(mem_idx);
                        if let Ok(mem) = unsafe { self.device.allocate_memory(&ai, None) } {
                            let bind_and_copy = (|| -> Result<(), VulkanError> {
                                unsafe {
                                    self.device.bind_buffer_memory(buf, mem, 0).map_err(|e| {
                                        VulkanError::DriverError(format!("uma bind: {e}"))
                                    })?;
                                    let ptr = self
                                        .device
                                        .map_memory(mem, 0, alloc_size, vk::MemoryMapFlags::empty())
                                        .map_err(|e| {
                                            VulkanError::DriverError(format!("uma map: {e}"))
                                        })?;
                                    if !src.is_empty() {
                                        std::ptr::copy_nonoverlapping(
                                            src.as_ptr(),
                                            ptr as *mut u8,
                                            src.len(),
                                        );
                                    }
                                    self.device.unmap_memory(mem);
                                }
                                Ok(())
                            })();
                            if bind_and_copy.is_ok() {
                                return Ok((buf, mem));
                            }
                            unsafe {
                                self.device.destroy_buffer(buf, None);
                                self.device.free_memory(mem, None);
                            }
                        } else {
                            unsafe { self.device.destroy_buffer(buf, None) };
                        }
                    } else {
                        unsafe { self.device.destroy_buffer(buf, None) };
                    }
                }
            }
            let Ok((dst_buf, dst_mem)) = self.create_buffer_with_mem(
                src.len(),
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                true,
            ) else {
                return self.create_host_buffer(src.len(), Some(src));
            };
            let (stg_buf, stg_mem) = match self.create_buffer_with_mem(
                src.len(),
                vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        self.device.destroy_buffer(dst_buf, None);
                        self.device.free_memory(dst_mem, None);
                    }
                    return Err(e);
                }
            };
            let copy_res = (|| -> Result<(), VulkanError> {
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(stg_mem, 0, alloc_size, vk::MemoryMapFlags::empty())
                        .map_err(|e| VulkanError::DriverError(format!("map_staging: {e}")))?;
                    if !src.is_empty() {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), ptr as *mut u8, src.len());
                    }
                    self.device.unmap_memory(stg_mem);
                }
                // Serialize `cmd_pool`, `sc.cmd`, `sc.fence`, and `self.queue` behind `self.scratch`
                // so concurrent `upload_q4_weight` and compute dispatches obey Vulkan sync rules.
                let mut sc = self.lock_scratch()?;
                sc.copy_buffer_sync(&self.device, self.queue, stg_buf, dst_buf, alloc_size)
            })();
            unsafe {
                self.device.destroy_buffer(stg_buf, None);
                self.device.free_memory(stg_mem, None);
            }
            if let Err(e) = copy_res {
                unsafe {
                    self.device.destroy_buffer(dst_buf, None);
                    self.device.free_memory(dst_mem, None);
                }
                return Err(e);
            }
            Ok((dst_buf, dst_mem))
        }

        fn lock_scratch(&self) -> Result<std::sync::MutexGuard<'_, VulkanScratch>, VulkanError> {
            self.scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("Vulkan scratch mutex poisoned".to_string()))
        }

        fn check_storage_range(&self, byte_len: usize) -> Result<u64, VulkanError> {
            let range = byte_len.max(16) as u64;
            if range > self.max_storage_buffer_range {
                return Err(VulkanError::DriverError(format!(
                    "storage buffer range {range} exceeds device maxStorageBufferRange {}",
                    self.max_storage_buffer_range
                )));
            }
            Ok(range)
        }

        fn validate_q4_dispatch(
            &self,
            out_dim: usize,
            in_dim: usize,
        ) -> Result<(u32, u32, u32), VulkanError> {
            if !in_dim.is_multiple_of(64) {
                return Err(VulkanError::DriverError(format!(
                    "q4_g64_gemv requires in_dim multiple of 64, got {in_dim}"
                )));
            }
            let out_u32 = u32::try_from(out_dim).map_err(|_| {
                VulkanError::DriverError(format!("out_dim {out_dim} exceeds u32::MAX"))
            })?;
            let in_u32 = u32::try_from(in_dim).map_err(|_| {
                VulkanError::DriverError(format!("in_dim {in_dim} exceeds u32::MAX"))
            })?;
            let groups_x = out_u32.div_ceil(Q4_GEMV_ROWS_PER_WG);
            if groups_x > self.max_compute_work_group_count_x {
                return Err(VulkanError::DriverError(format!(
                    "q4_g64_gemv groups_x {groups_x} exceeds device maxComputeWorkGroupCount[0] {}",
                    self.max_compute_work_group_count_x
                )));
            }
            Ok((out_u32, in_u32, groups_x))
        }

        pub fn q4_g64_gemv(
            &self,
            packed: &[u8],
            scales: &[f32],
            x: &[f32],
            out_dim: usize,
            in_dim: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            if out_dim == 0 {
                return Ok(Vec::new());
            }
            if in_dim == 0 {
                return Ok(vec![0.0; out_dim]);
            }
            let (out_u32, in_u32, groups_x) = self.validate_q4_dispatch(out_dim, in_dim)?;
            let need_packed = out_dim
                .checked_mul(in_dim / 2)
                .ok_or_else(|| VulkanError::DriverError("packed size overflow".to_string()))?;
            let need_scales = out_dim
                .checked_mul(in_dim / 64)
                .ok_or_else(|| VulkanError::DriverError("scales size overflow".to_string()))?;
            let x_bytes = in_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("x size overflow".to_string()))?;
            let y_len = out_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("y size overflow".to_string()))?;
            let s_bytes_len = need_scales
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("scales bytes overflow".to_string()))?;
            if x.len() < in_dim || packed.len() < need_packed || scales.len() < need_scales {
                return Err(VulkanError::DriverError(
                    "q4_g64_gemv input slice shorter than matrix dimensions".to_string(),
                ));
            }
            let w_range = self.check_storage_range(need_packed)?;
            let s_range = self.check_storage_range(s_bytes_len)?;
            let x_range = self.check_storage_range(x_bytes)?;
            let y_range = self.check_storage_range(y_len)?;
            let s_bytes =
                unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, s_bytes_len) };
            let mut sc = self.lock_scratch()?;
            sc.ensure_idle(&self.device, self.queue)?;
            let dispatch_res = (|| -> Result<Vec<f32>, VulkanError> {
                sc.w_tmp.ensure(
                    &self.device,
                    &self.mem_props,
                    self.is_unified_memory,
                    false,
                    need_packed,
                )?;
                sc.s_tmp.ensure(
                    &self.device,
                    &self.mem_props,
                    self.is_unified_memory,
                    false,
                    s_bytes_len,
                )?;
                sc.x_in.ensure(
                    &self.device,
                    &self.mem_props,
                    self.is_unified_memory,
                    false,
                    x_bytes,
                )?;
                sc.out0.ensure(
                    &self.device,
                    &self.mem_props,
                    self.is_unified_memory,
                    true,
                    y_len,
                )?;
                sc.w_tmp.write_bytes(&packed[..need_packed]);
                sc.s_tmp.write_bytes(s_bytes);
                sc.x_in.write_f32(&x[..in_dim]);

                let mut pc = [0u8; 8];
                pc[0..4].copy_from_slice(&out_u32.to_le_bytes());
                pc[4..8].copy_from_slice(&in_u32.to_le_bytes());

                sc.begin_batch(&self.device, self.queue)?;
                sc.record_dispatch(
                    &self.device,
                    self.q4_dsl,
                    self.q4_pl,
                    self.q4_pipe,
                    &[
                        (sc.w_tmp.buf, w_range),
                        (sc.s_tmp.buf, s_range),
                        (sc.x_in.buf, x_range),
                        (sc.out0.buf, y_range),
                    ],
                    &pc,
                    groups_x,
                )?;
                sc.submit_and_wait(&self.device, self.queue)?;
                Ok(sc.out0.read_f32(out_dim))
            })();
            // Never permanently pin oversized one-off weight scratch on mobile UMA devices,
            // and never destroy buffers while the queue still needs draining.
            if !sc.needs_drain {
                if sc.w_tmp.capacity > MAX_RETAINED_WEIGHT_SCRATCH_BYTES {
                    sc.w_tmp.destroy(&self.device);
                }
                if sc.s_tmp.capacity > MAX_RETAINED_WEIGHT_SCRATCH_BYTES {
                    sc.s_tmp.destroy(&self.device);
                }
            }
            dispatch_res
        }

        pub fn rmsnorm_f32(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, VulkanError> {
            let n = x.len().min(w.len());
            if n == 0 {
                return Ok(Vec::new());
            }
            let n_u32 = u32::try_from(n)
                .map_err(|_| VulkanError::DriverError(format!("rmsnorm n {n} exceeds u32::MAX")))?;
            let byte_len = n
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("rmsnorm byte_len overflow".to_string()))?;
            let range = self.check_storage_range(byte_len)?;
            let mut sc = self.lock_scratch()?;
            sc.ensure_idle(&self.device, self.queue)?;
            sc.h.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                byte_len,
            )?;
            sc.norm_w.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                false,
                byte_len,
            )?;
            sc.normed.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                byte_len,
            )?;
            sc.h.write_f32(&x[..n]);
            sc.norm_w.write_f32(&w[..n]);

            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&n_u32.to_le_bytes());
            pc[4..8].copy_from_slice(&eps.to_le_bytes());

            sc.begin_batch(&self.device, self.queue)?;
            sc.record_dispatch(
                &self.device,
                self.rms_dsl,
                self.rms_pl,
                self.rms_pipe,
                &[
                    (sc.h.buf, range),
                    (sc.norm_w.buf, range),
                    (sc.normed.buf, range),
                ],
                &pc,
                1,
            )?;
            sc.submit_and_wait(&self.device, self.queue)?;
            Ok(sc.normed.read_f32(n))
        }

        pub fn queue_family_index(&self) -> u32 {
            self.queue_family_index
        }

        /// Uploads a Q4_G64 weight matrix once and stages it into `DEVICE_LOCAL` Vulkan VRAM
        /// (falling back to host-coherent memory if no `DEVICE_LOCAL` heap is exposed).
        pub fn upload_q4_weight(
            &self,
            packed: &[u8],
            scales: &[f32],
            out_dim: usize,
            in_dim: usize,
        ) -> Result<VulkanResidentWeight, VulkanError> {
            let (packed_slice, s_bytes_len) = if out_dim > 0 && in_dim > 0 {
                let _ = self.validate_q4_dispatch(out_dim, in_dim)?;
                let need_packed = out_dim
                    .checked_mul(in_dim / 2)
                    .ok_or_else(|| VulkanError::DriverError("packed size overflow".to_string()))?;
                let need_scales = out_dim
                    .checked_mul(in_dim / 64)
                    .ok_or_else(|| VulkanError::DriverError("scales size overflow".to_string()))?;
                let need_scales_bytes = need_scales
                    .checked_mul(4)
                    .ok_or_else(|| VulkanError::DriverError("scales bytes overflow".to_string()))?;
                if packed.len() < need_packed || scales.len() < need_scales {
                    return Err(VulkanError::DriverError(
                        "upload_q4_weight input slice shorter than matrix dimensions".to_string(),
                    ));
                }
                let _ = self.check_storage_range(need_packed)?;
                let _ = self.check_storage_range(need_scales_bytes)?;
                (&packed[..need_packed], need_scales_bytes)
            } else {
                (packed, std::mem::size_of_val(scales))
            };
            let s_bytes =
                unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, s_bytes_len) };
            let (bw, mw) = self.create_device_buffer_staged(packed_slice)?;
            let (bs, ms) = match self.create_device_buffer_staged(s_bytes) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        self.device.destroy_buffer(bw, None);
                        self.device.free_memory(mw, None);
                    }
                    return Err(e);
                }
            };
            Ok(VulkanResidentWeight {
                buf_w: bw,
                mem_w: mw,
                w_bytes: packed_slice.len().max(16) as u64,
                buf_s: bs,
                mem_s: ms,
                s_bytes: s_bytes.len().max(16) as u64,
                out_dim,
                in_dim,
            })
        }

        /// Executes Q4_G64 GEMV directly against a resident Vulkan weight using persistent
        /// mapped scratch buffers (zero per-dispatch buffer/memory/fence allocations).
        pub fn q4_g64_gemv_resident(
            &self,
            w: &VulkanResidentWeight,
            x: &[f32],
        ) -> Result<Vec<f32>, VulkanError> {
            if w.out_dim == 0 {
                return Ok(Vec::new());
            }
            if w.in_dim == 0 {
                return Ok(vec![0.0; w.out_dim]);
            }
            let (out_u32, in_u32, groups_x) = self.validate_q4_dispatch(w.out_dim, w.in_dim)?;
            if x.len() < w.in_dim {
                return Err(VulkanError::DriverError(
                    "q4_g64_gemv_resident input shorter than weight in_dim".to_string(),
                ));
            }
            let x_bytes = w
                .in_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("x size overflow".to_string()))?;
            let y_len = w
                .out_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("y size overflow".to_string()))?;
            let x_range = self.check_storage_range(x_bytes)?;
            let y_range = self.check_storage_range(y_len)?;
            let mut sc = self.lock_scratch()?;
            sc.ensure_idle(&self.device, self.queue)?;
            sc.x_in.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                false,
                x_bytes,
            )?;
            sc.out0.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                y_len,
            )?;
            sc.x_in.write_f32(&x[..w.in_dim]);

            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&out_u32.to_le_bytes());
            pc[4..8].copy_from_slice(&in_u32.to_le_bytes());

            sc.begin_batch(&self.device, self.queue)?;
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (w.buf_w, w.w_bytes),
                    (w.buf_s, w.s_bytes),
                    (sc.x_in.buf, x_range),
                    (sc.out0.buf, y_range),
                ],
                &pc,
                groups_x,
            )?;
            sc.submit_and_wait(&self.device, self.queue)?;
            Ok(sc.out0.read_f32(w.out_dim))
        }

        /// Executes `RMSNorm(x, norm_w, eps) -> Q4_G64 GEMV(proj)` in a single command buffer
        /// submission with an in-GPU compute barrier (zero intermediate host round-trips).
        pub fn rmsnorm_gemv_resident(
            &self,
            x: &[f32],
            norm_w: &[f32],
            eps: f32,
            proj: &VulkanResidentWeight,
        ) -> Result<Vec<f32>, VulkanError> {
            let n = x.len().min(norm_w.len());
            if proj.out_dim == 0 {
                return Ok(Vec::new());
            }
            if n < proj.in_dim || proj.in_dim < 64 {
                return Err(VulkanError::DriverError(
                    "rmsnorm_gemv_resident dimension mismatch".to_string(),
                ));
            }
            let (out_u32, in_u32, groups_x) =
                self.validate_q4_dispatch(proj.out_dim, proj.in_dim)?;
            let n_u32 = u32::try_from(n)
                .map_err(|_| VulkanError::DriverError(format!("rmsnorm n {n} exceeds u32::MAX")))?;
            let hidden_bytes = n
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("hidden bytes overflow".to_string()))?;
            let out_bytes = proj
                .out_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("out bytes overflow".to_string()))?;
            let hidden_range = self.check_storage_range(hidden_bytes)?;
            let out_range = self.check_storage_range(out_bytes)?;
            let mut sc = self.lock_scratch()?;
            sc.ensure_idle(&self.device, self.queue)?;
            sc.h.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                hidden_bytes,
            )?;
            sc.norm_w.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                false,
                hidden_bytes,
            )?;
            sc.normed.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                hidden_bytes,
            )?;
            sc.out0.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                out_bytes,
            )?;
            sc.h.write_f32(&x[..n]);
            sc.norm_w.write_f32(&norm_w[..n]);

            let mut rms_pc = [0u8; 8];
            rms_pc[0..4].copy_from_slice(&n_u32.to_le_bytes());
            rms_pc[4..8].copy_from_slice(&eps.to_le_bytes());
            let mut q4_pc = [0u8; 8];
            q4_pc[0..4].copy_from_slice(&out_u32.to_le_bytes());
            q4_pc[4..8].copy_from_slice(&in_u32.to_le_bytes());

            sc.begin_batch(&self.device, self.queue)?;
            sc.record_dispatch(
                &self.device,
                self.rms_dsl,
                self.rms_pl,
                self.rms_pipe,
                &[
                    (sc.h.buf, hidden_range),
                    (sc.norm_w.buf, hidden_range),
                    (sc.normed.buf, hidden_range),
                ],
                &rms_pc,
                1,
            )?;
            sc.cmd_compute_barrier(&self.device);
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (proj.buf_w, proj.w_bytes),
                    (proj.buf_s, proj.s_bytes),
                    (sc.normed.buf, hidden_range),
                    (sc.out0.buf, out_range),
                ],
                &q4_pc,
                groups_x,
            )?;
            sc.submit_and_wait(&self.device, self.queue)?;
            Ok(sc.out0.read_f32(proj.out_dim))
        }

        /// Executes `RMSNorm -> {Q, K, V} Q4_G64 GEMV` in a single Vulkan command buffer submission.
        #[allow(clippy::type_complexity, clippy::too_many_arguments)]
        pub fn rmsnorm_qkv_resident(
            &self,
            h: &[f32],
            attn_norm: &[f32],
            eps: f32,
            q_w: &VulkanResidentWeight,
            k_w: &VulkanResidentWeight,
            v_w: &VulkanResidentWeight,
        ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), VulkanError> {
            let hidden = h.len().min(attn_norm.len());
            if hidden < q_w.in_dim
                || hidden < k_w.in_dim
                || hidden < v_w.in_dim
                || q_w.in_dim < 64
                || k_w.in_dim < 64
                || v_w.in_dim < 64
                || q_w.out_dim == 0
                || k_w.out_dim == 0
                || v_w.out_dim == 0
            {
                return Err(VulkanError::DriverError(
                    "rmsnorm_qkv_resident dimension mismatch".to_string(),
                ));
            }
            let (q_out_u32, q_in_u32, q_gx) = self.validate_q4_dispatch(q_w.out_dim, q_w.in_dim)?;
            let (k_out_u32, k_in_u32, k_gx) = self.validate_q4_dispatch(k_w.out_dim, k_w.in_dim)?;
            let (v_out_u32, v_in_u32, v_gx) = self.validate_q4_dispatch(v_w.out_dim, v_w.in_dim)?;
            let hidden_u32 = u32::try_from(hidden).map_err(|_| {
                VulkanError::DriverError(format!("hidden {hidden} exceeds u32::MAX"))
            })?;
            let hidden_bytes = hidden
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("hidden bytes overflow".to_string()))?;
            let q_bytes = q_w
                .out_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("q bytes overflow".to_string()))?;
            let k_bytes = k_w
                .out_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("k bytes overflow".to_string()))?;
            let v_bytes = v_w
                .out_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("v bytes overflow".to_string()))?;
            let hidden_range = self.check_storage_range(hidden_bytes)?;
            let q_range = self.check_storage_range(q_bytes)?;
            let k_range = self.check_storage_range(k_bytes)?;
            let v_range = self.check_storage_range(v_bytes)?;

            let mut sc = self.lock_scratch()?;
            sc.ensure_idle(&self.device, self.queue)?;
            sc.h.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                hidden_bytes,
            )?;
            sc.norm_w.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                false,
                hidden_bytes,
            )?;
            sc.normed.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                hidden_bytes,
            )?;
            sc.out0.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                q_bytes,
            )?;
            sc.out1.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                k_bytes,
            )?;
            sc.out2.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                v_bytes,
            )?;
            sc.h.write_f32(&h[..hidden]);
            sc.norm_w.write_f32(&attn_norm[..hidden]);

            let mut rms_pc = [0u8; 8];
            rms_pc[0..4].copy_from_slice(&hidden_u32.to_le_bytes());
            rms_pc[4..8].copy_from_slice(&eps.to_le_bytes());
            let pack_pc = |o: u32, i: u32| {
                let mut pc = [0u8; 8];
                pc[0..4].copy_from_slice(&o.to_le_bytes());
                pc[4..8].copy_from_slice(&i.to_le_bytes());
                pc
            };
            let q_pc = pack_pc(q_out_u32, q_in_u32);
            let k_pc = pack_pc(k_out_u32, k_in_u32);
            let v_pc = pack_pc(v_out_u32, v_in_u32);

            sc.begin_batch(&self.device, self.queue)?;
            sc.record_dispatch(
                &self.device,
                self.rms_dsl,
                self.rms_pl,
                self.rms_pipe,
                &[
                    (sc.h.buf, hidden_range),
                    (sc.norm_w.buf, hidden_range),
                    (sc.normed.buf, hidden_range),
                ],
                &rms_pc,
                1,
            )?;
            sc.cmd_compute_barrier(&self.device);
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (q_w.buf_w, q_w.w_bytes),
                    (q_w.buf_s, q_w.s_bytes),
                    (sc.normed.buf, hidden_range),
                    (sc.out0.buf, q_range),
                ],
                &q_pc,
                q_gx,
            )?;
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (k_w.buf_w, k_w.w_bytes),
                    (k_w.buf_s, k_w.s_bytes),
                    (sc.normed.buf, hidden_range),
                    (sc.out1.buf, k_range),
                ],
                &k_pc,
                k_gx,
            )?;
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (v_w.buf_w, v_w.w_bytes),
                    (v_w.buf_s, v_w.s_bytes),
                    (sc.normed.buf, hidden_range),
                    (sc.out2.buf, v_range),
                ],
                &v_pc,
                v_gx,
            )?;
            sc.submit_and_wait(&self.device, self.queue)?;
            Ok((
                sc.out0.read_f32(q_w.out_dim),
                sc.out1.read_f32(k_w.out_dim),
                sc.out2.read_f32(v_w.out_dim),
            ))
        }

        /// Executes `o_proj -> residual_add + ffn_norm -> {gate, up} -> SwiGLU -> down_proj`
        /// in a single Vulkan command buffer submission and updates `h` in place with both residuals.
        #[allow(clippy::too_many_arguments)]
        pub fn o_proj_ffn_residual_resident(
            &self,
            h: &mut [f32],
            attn: &[f32],
            o_w: &VulkanResidentWeight,
            ffn_norm: &[f32],
            eps: f32,
            gate_w: &VulkanResidentWeight,
            up_w: &VulkanResidentWeight,
            down_w: &VulkanResidentWeight,
        ) -> Result<(), VulkanError> {
            let hidden = h.len();
            let inter_dim = gate_w.out_dim;
            if hidden == 0
                || inter_dim == 0
                || ffn_norm.len() < hidden
                || attn.len() < o_w.in_dim
                || o_w.in_dim < 64
                || o_w.out_dim != hidden
                || gate_w.in_dim != hidden
                || up_w.in_dim != hidden
                || up_w.out_dim != inter_dim
                || down_w.in_dim != inter_dim
                || down_w.out_dim != hidden
                || hidden < 64
                || inter_dim < 64
            {
                return Err(VulkanError::DriverError(
                    "o_proj_ffn_residual_resident dimension mismatch".to_string(),
                ));
            }
            let (o_out_u32, o_in_u32, o_gx) = self.validate_q4_dispatch(o_w.out_dim, o_w.in_dim)?;
            let (g_out_u32, g_in_u32, g_gx) =
                self.validate_q4_dispatch(gate_w.out_dim, gate_w.in_dim)?;
            let (u_out_u32, u_in_u32, u_gx) =
                self.validate_q4_dispatch(up_w.out_dim, up_w.in_dim)?;
            let (d_out_u32, d_in_u32, d_gx) =
                self.validate_q4_dispatch(down_w.out_dim, down_w.in_dim)?;
            let hidden_u32 = u32::try_from(hidden).map_err(|_| {
                VulkanError::DriverError(format!("hidden {hidden} exceeds u32::MAX"))
            })?;
            let inter_u32 = u32::try_from(inter_dim).map_err(|_| {
                VulkanError::DriverError(format!("inter_dim {inter_dim} exceeds u32::MAX"))
            })?;
            let swi_gx = inter_u32.div_ceil(128);
            if swi_gx > self.max_compute_work_group_count_x {
                return Err(VulkanError::DriverError(format!(
                    "swiglu groups_x {swi_gx} exceeds device maxComputeWorkGroupCount[0] {}",
                    self.max_compute_work_group_count_x
                )));
            }
            let hidden_bytes = hidden
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("hidden bytes overflow".to_string()))?;
            let attn_bytes = o_w
                .in_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("attn bytes overflow".to_string()))?;
            let inter_bytes = inter_dim
                .checked_mul(4)
                .ok_or_else(|| VulkanError::DriverError("inter bytes overflow".to_string()))?;
            let hidden_range = self.check_storage_range(hidden_bytes)?;
            let attn_range = self.check_storage_range(attn_bytes)?;
            let inter_range = self.check_storage_range(inter_bytes)?;

            let mut sc = self.lock_scratch()?;
            sc.ensure_idle(&self.device, self.queue)?;
            sc.h.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                hidden_bytes,
            )?;
            sc.x_in.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                false,
                attn_bytes,
            )?;
            sc.norm_w.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                false,
                hidden_bytes,
            )?;
            sc.normed.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                hidden_bytes,
            )?;
            sc.out0.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                hidden_bytes.max(inter_bytes),
            )?;
            sc.out1.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                inter_bytes,
            )?;
            sc.out2.ensure(
                &self.device,
                &self.mem_props,
                self.is_unified_memory,
                true,
                inter_bytes,
            )?;
            sc.h.write_f32(h);
            sc.x_in.write_f32(&attn[..o_w.in_dim]);
            sc.norm_w.write_f32(&ffn_norm[..hidden]);

            let pack_pc = |o: u32, i: u32| {
                let mut pc = [0u8; 8];
                pc[0..4].copy_from_slice(&o.to_le_bytes());
                pc[4..8].copy_from_slice(&i.to_le_bytes());
                pc
            };
            let o_pc = pack_pc(o_out_u32, o_in_u32);
            let mut res_rms_pc = [0u8; 8];
            res_rms_pc[0..4].copy_from_slice(&hidden_u32.to_le_bytes());
            res_rms_pc[4..8].copy_from_slice(&eps.to_le_bytes());
            let gate_pc = pack_pc(g_out_u32, g_in_u32);
            let up_pc = pack_pc(u_out_u32, u_in_u32);
            let swi_pc = inter_u32.to_le_bytes();
            let down_pc = pack_pc(d_out_u32, d_in_u32);

            sc.begin_batch(&self.device, self.queue)?;
            // 1. o_out = o_w * attn -> sc.out0
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (o_w.buf_w, o_w.w_bytes),
                    (o_w.buf_s, o_w.s_bytes),
                    (sc.x_in.buf, attn_range),
                    (sc.out0.buf, hidden_range),
                ],
                &o_pc,
                o_gx,
            )?;
            sc.cmd_compute_barrier(&self.device);
            // 2. sc.h += sc.out0; sc.normed = RMSNorm(sc.h, ffn_norm)
            sc.record_dispatch(
                &self.device,
                self.res_rms_dsl,
                self.res_rms_pl,
                self.res_rms_pipe,
                &[
                    (sc.h.buf, hidden_range),
                    (sc.out0.buf, hidden_range),
                    (sc.norm_w.buf, hidden_range),
                    (sc.normed.buf, hidden_range),
                ],
                &res_rms_pc,
                1,
            )?;
            sc.cmd_compute_barrier(&self.device);
            // 3. gate -> sc.out0, up -> sc.out1 (disjoint outputs, overlap in GPU)
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (gate_w.buf_w, gate_w.w_bytes),
                    (gate_w.buf_s, gate_w.s_bytes),
                    (sc.normed.buf, hidden_range),
                    (sc.out0.buf, inter_range),
                ],
                &gate_pc,
                g_gx,
            )?;
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (up_w.buf_w, up_w.w_bytes),
                    (up_w.buf_s, up_w.s_bytes),
                    (sc.normed.buf, hidden_range),
                    (sc.out1.buf, inter_range),
                ],
                &up_pc,
                u_gx,
            )?;
            sc.cmd_compute_barrier(&self.device);
            // 4. sc.out2 = silu(sc.out0) * sc.out1
            sc.record_dispatch(
                &self.device,
                self.swiglu_dsl,
                self.swiglu_pl,
                self.swiglu_pipe,
                &[
                    (sc.out0.buf, inter_range),
                    (sc.out1.buf, inter_range),
                    (sc.out2.buf, inter_range),
                ],
                &swi_pc,
                swi_gx,
            )?;
            sc.cmd_compute_barrier(&self.device);
            // 5. down -> sc.out0
            sc.record_dispatch(
                &self.device,
                self.q4_dsl,
                self.q4_pl,
                self.q4_pipe,
                &[
                    (down_w.buf_w, down_w.w_bytes),
                    (down_w.buf_s, down_w.s_bytes),
                    (sc.out2.buf, inter_range),
                    (sc.out0.buf, hidden_range),
                ],
                &down_pc,
                d_gx,
            )?;
            sc.submit_and_wait(&self.device, self.queue)?;
            // h = (h + o_out) + down
            sc.h.read_f32_into(h);
            sc.out0.add_f32_into(h);
            Ok(())
        }

        /// Releases a resident weight buffer explicitly (call before dropping `VulkanComputeDevice`).
        pub fn free_resident_weight(&self, w: VulkanResidentWeight) {
            unsafe {
                self.device.destroy_buffer(w.buf_w, None);
                self.device.free_memory(w.mem_w, None);
                self.device.destroy_buffer(w.buf_s, None);
                self.device.free_memory(w.mem_s, None);
            }
        }
    }

    /// Persistent Q4_G64 weight matrix kept resident across decode steps in Vulkan memory.
    pub struct VulkanResidentWeight {
        buf_w: vk::Buffer,
        mem_w: vk::DeviceMemory,
        w_bytes: u64,
        buf_s: vk::Buffer,
        mem_s: vk::DeviceMemory,
        s_bytes: u64,
        pub out_dim: usize,
        pub in_dim: usize,
    }

    /// Minimal resident layer holding input RMSNorm + SwiGLU projection weights on Vulkan.
    pub struct VulkanResidentLayer {
        pub attn_norm: Vec<f32>,
        pub proj: VulkanResidentWeight,
    }

    /// Multi-layer resident decoder container for Vulkan compute.
    pub struct VulkanResidentModel {
        pub device: VulkanComputeDevice,
        pub layers: Vec<VulkanResidentLayer>,
        pub eps: f32,
    }

    impl VulkanResidentModel {
        /// Runs multi-layer `RMSNorm -> Q4_G64 GEMV -> residual` strictly on the Vulkan GPU
        /// with a single command buffer submission per layer.
        pub fn forward_residual(&self, hidden: &[f32]) -> Result<Vec<f32>, VulkanError> {
            let mut h = hidden.to_vec();
            for layer in &self.layers {
                let delta = self.device.rmsnorm_gemv_resident(
                    &h,
                    &layer.attn_norm,
                    self.eps,
                    &layer.proj,
                )?;
                for (dst, d) in h.iter_mut().zip(delta.iter()) {
                    *dst += *d;
                }
            }
            Ok(h)
        }
    }

    impl Drop for VulkanResidentModel {
        fn drop(&mut self) {
            for layer in self.layers.drain(..) {
                self.device.free_resident_weight(layer.proj);
            }
        }
    }

    /// Full transformer layer weights resident on Vulkan GPU memory.
    pub struct VulkanTransformerLayer {
        pub attn_norm: Vec<f32>,
        pub q_w: VulkanResidentWeight,
        pub k_w: VulkanResidentWeight,
        pub v_w: VulkanResidentWeight,
        pub o_w: VulkanResidentWeight,
        pub q_norm: Option<Vec<f32>>,
        pub k_norm: Option<Vec<f32>>,
        pub ffn_norm: Vec<f32>,
        pub gate_w: VulkanResidentWeight,
        pub up_w: VulkanResidentWeight,
        pub down_w: VulkanResidentWeight,
    }

    /// Full autoregressive transformer decoder on Vulkan 1.3 compute implementing `ComputeBackend`.
    pub struct VulkanTransformerModel {
        pub device: VulkanComputeDevice,
        pub embed_table: Vec<Vec<f32>>,
        pub layers: Vec<VulkanTransformerLayer>,
        pub final_norm: Vec<f32>,
        pub lm_head: Option<VulkanResidentWeight>,
        pub num_heads: usize,
        pub num_kv_heads: usize,
        pub head_dim: usize,
        pub rms_eps: f32,
        pub rope_theta: f32,
        pub max_seq: usize,
        pub k_caches: Vec<Vec<f32>>,
        pub v_caches: Vec<Vec<f32>>,
        pub seq_pos: usize,
    }

    impl VulkanTransformerModel {
        fn kv_geometry(&self) -> Result<oktin_backend::host_kv::KvGeometry, String> {
            oktin_backend::host_kv::KvGeometry::new(
                self.layers.len(),
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            )
        }

        fn synchronize_kv(&self) -> Result<(), String> {
            // SAFETY: the model exclusively owns this live Vulkan device; all
            // dispatches have returned before a mutable snapshot is requested.
            unsafe { self.device.device.device_wait_idle() }
                .map_err(|e| format!("Vulkan KV synchronization failed: {e}"))
        }

        pub fn forward_token(
            &mut self,
            token_id: u32,
            pos: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let mut h = self
                .embed_table
                .get(token_id as usize)
                .cloned()
                .ok_or_else(|| VulkanError::DriverError(format!("token_id {token_id} OOB")))?;
            let kv_dim = self.num_kv_heads * self.head_dim;
            let seq_len = pos + 1;
            if self.k_caches.len() != self.layers.len() {
                self.k_caches = vec![Vec::new(); self.layers.len()];
                self.v_caches = vec![Vec::new(); self.layers.len()];
            }
            for (li, layer) in self.layers.iter().enumerate() {
                let (mut q, mut k, v) = self.device.rmsnorm_qkv_resident(
                    &h,
                    &layer.attn_norm,
                    self.rms_eps,
                    &layer.q_w,
                    &layer.k_w,
                    &layer.v_w,
                )?;
                if let Some(qn) = &layer.q_norm {
                    for head in q.chunks_exact_mut(self.head_dim) {
                        rmsnorm_inplace(head, qn, self.rms_eps);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    for head in k.chunks_exact_mut(self.head_dim) {
                        rmsnorm_inplace(head, kn, self.rms_eps);
                    }
                }
                oktin_backend::math::rope_apply(
                    &mut q,
                    self.num_heads,
                    self.head_dim,
                    pos,
                    self.rope_theta,
                );
                oktin_backend::math::rope_apply(
                    &mut k,
                    self.num_kv_heads,
                    self.head_dim,
                    pos,
                    self.rope_theta,
                );

                let needed = seq_len * kv_dim;
                if self.k_caches[li].len() < needed {
                    self.k_caches[li].resize(needed, 0.0);
                    self.v_caches[li].resize(needed, 0.0);
                }
                self.k_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&k);
                self.v_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&v);

                let attn = oktin_backend::math::gqa_attention(
                    &q,
                    &self.k_caches[li],
                    &self.v_caches[li],
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    seq_len,
                );
                self.device.o_proj_ffn_residual_resident(
                    &mut h,
                    &attn,
                    &layer.o_w,
                    &layer.ffn_norm,
                    self.rms_eps,
                    &layer.gate_w,
                    &layer.up_w,
                    &layer.down_w,
                )?;
            }
            self.seq_pos = seq_len;
            let lm_head = self
                .lm_head
                .as_ref()
                .ok_or_else(|| VulkanError::DriverError("lm_head freed".to_string()))?;
            self.device
                .rmsnorm_gemv_resident(&h, &self.final_norm, self.rms_eps, lm_head)
        }
    }

    impl oktin_backend::ComputeBackend for VulkanTransformerModel {
        fn backend_name(&self) -> &'static str {
            "vulkan"
        }

        fn kv_transfer(&mut self) -> Option<&mut dyn oktin_backend::KvTransfer> {
            Some(self)
        }

        fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
            let mut last = Vec::new();
            for &tok in tokens {
                let pos = self.seq_pos;
                last = self
                    .forward_token(tok, pos)
                    .map_err(|e| oktin_protocol::EngineError::new("vulkan", e.to_string()))?;
            }
            Ok(last)
        }

        fn decode_step(
            &mut self,
            token_id: u32,
            pos: usize,
        ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
            self.forward_token(token_id, pos)
                .map_err(|e| oktin_protocol::EngineError::new("vulkan", e.to_string()))
        }

        fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
            let kv_dim = self.num_kv_heads * self.head_dim;
            let elems = seq_len * kv_dim;
            self.k_caches = vec![vec![0.0; elems]; self.layers.len()];
            self.v_caches = vec![vec![0.0; elems]; self.layers.len()];
            Ok(self.layers.len() * elems * 8)
        }

        fn trim(&mut self) -> usize {
            let freed: usize = self
                .k_caches
                .iter()
                .chain(self.v_caches.iter())
                .map(|v| v.capacity() * 4)
                .sum();
            self.k_caches.clear();
            self.v_caches.clear();
            self.seq_pos = 0;
            freed
        }

        fn stats(&self) -> oktin_backend::BackendStats {
            let active_kv_bytes: u64 = self
                .k_caches
                .iter()
                .chain(self.v_caches.iter())
                .map(|v| (v.len() * 4) as u64)
                .sum();
            let weights_bytes: u64 = self
                .layers
                .iter()
                .flat_map(|l| {
                    [
                        &l.q_w, &l.k_w, &l.v_w, &l.o_w, &l.gate_w, &l.up_w, &l.down_w,
                    ]
                })
                .chain(self.lm_head.iter())
                .map(|w| w.w_bytes + w.s_bytes)
                .sum();
            oktin_backend::BackendStats {
                active_kv_bytes,
                weights_bytes,
                gpu_layers: self.layers.len(),
                cpu_layers: 0,
            }
        }
    }

    impl oktin_backend::KvTransfer for VulkanTransformerModel {
        fn kv_layout(&self) -> Result<String, String> {
            let norms: String = self
                .layers
                .iter()
                .map(|l| {
                    format!(
                        "{}{}",
                        u8::from(l.q_norm.is_some()),
                        u8::from(l.k_norm.is_some())
                    )
                })
                .collect();
            Ok(self.kv_geometry()?.layout(
                "vulkan",
                &format!(
                    "rope={:08x}:eps={:08x}:qk_norm={norms}",
                    self.rope_theta.to_bits(),
                    self.rms_eps.to_bits()
                ),
            ))
        }

        fn kv_block_bytes(&self, block_size: usize) -> Result<usize, String> {
            if block_size > self.max_seq {
                return Err("KV block exceeds model sequence limit".into());
            }
            self.kv_geometry()?.block_bytes(block_size)
        }

        fn export_kv(&mut self, block_size: usize, blocks: &[usize]) -> Result<Vec<u8>, String> {
            self.synchronize_kv()?;
            self.kv_geometry()?.export_host(
                block_size,
                blocks,
                self.seq_pos,
                &self.k_caches,
                &self.v_caches,
                Some(self.max_seq),
            )
        }

        fn import_kv(
            &mut self,
            block_size: usize,
            blocks: &[usize],
            bytes: &[u8],
        ) -> Result<(), String> {
            let (keys, values, position) =
                self.kv_geometry()?
                    .import_host(block_size, blocks, bytes, Some(self.max_seq))?;
            self.synchronize_kv()?;
            self.k_caches = keys;
            self.v_caches = values;
            self.seq_pos = position;
            Ok(())
        }
    }

    impl Drop for VulkanTransformerModel {
        fn drop(&mut self) {
            if let Some(lm) = self.lm_head.take() {
                self.device.free_resident_weight(lm);
            }
            for layer in self.layers.drain(..) {
                self.device.free_resident_weight(layer.q_w);
                self.device.free_resident_weight(layer.k_w);
                self.device.free_resident_weight(layer.v_w);
                self.device.free_resident_weight(layer.o_w);
                self.device.free_resident_weight(layer.gate_w);
                self.device.free_resident_weight(layer.up_w);
                self.device.free_resident_weight(layer.down_w);
            }
        }
    }

    impl Drop for VulkanComputeDevice {
        fn drop(&mut self) {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            let sc = self.scratch.get_mut().unwrap_or_else(|e| e.into_inner());
            sc.destroy(&self.device, self.cmd_pool);
            destroy_pipeline_triple(
                &self.device,
                self.swiglu_dsl,
                self.swiglu_pl,
                self.swiglu_pipe,
            );
            destroy_pipeline_triple(
                &self.device,
                self.res_rms_dsl,
                self.res_rms_pl,
                self.res_rms_pipe,
            );
            destroy_pipeline_triple(&self.device, self.rms_dsl, self.rms_pl, self.rms_pipe);
            destroy_pipeline_triple(&self.device, self.q4_dsl, self.q4_pl, self.q4_pipe);
            unsafe {
                self.device.destroy_command_pool(self.cmd_pool, None);
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }
}

#[cfg(feature = "vulkan")]
pub fn run_live_vulkan_parity() -> Result<Vec<(&'static str, f32)>, VulkanError> {
    let dev = VulkanComputeDevice::new()?;
    let (out_dim, in_dim) = (8usize, 128usize);
    let groups = in_dim / 64;
    let packed: Vec<u8> = (0..(out_dim * (in_dim / 2)))
        .map(|i| {
            let q0 = ((i * 7 + 3) % 15) as u8;
            let q1 = ((i * 5 + 11) % 15) as u8;
            q0 | (q1 << 4)
        })
        .collect();
    let scales: Vec<f32> = (0..(out_dim * groups))
        .map(|i| 0.01 + ((i as f32) * 0.17).sin().abs() * 0.05)
        .collect();
    let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.11).cos()).collect();
    let mut cpu_y = vec![0.0f32; out_dim];
    for (r, out) in cpu_y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for g in 0..groups {
            let sc = scales[r * groups + g];
            let p_base = r * (in_dim / 2) + g * 32;
            let x_base = g * 64;
            let mut gsum = 0.0f32;
            for p in 0..32 {
                let b = packed[p_base + p];
                let q0 = ((b & 0x0F) as i32 - 8) as f32;
                let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                gsum += q0 * x[x_base + p * 2] + q1 * x[x_base + p * 2 + 1];
            }
            acc += gsum * sc;
        }
        *out = acc;
    }
    let res_w = dev.upload_q4_weight(&packed, &scales, out_dim, in_dim)?;
    let gpu_y = dev.q4_g64_gemv_resident(&res_w, &x);
    dev.free_resident_weight(res_w);
    let gpu_y = gpu_y?;
    let q4_err = cpu_y
        .iter()
        .zip(gpu_y.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    if !q4_err.is_finite() || q4_err >= 1e-3 {
        return Err(VulkanError::DriverError(format!(
            "q4_g64_gemv_resident parity failed: max_abs={q4_err:.2e}"
        )));
    }

    let hidden = 128usize;
    let xr: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.07).sin()).collect();
    let wr: Vec<f32> = (0..hidden)
        .map(|i| 0.5 + ((i as f32) * 0.05).cos() * 0.3)
        .collect();
    let mean_sq = xr.iter().map(|v| v * v).sum::<f32>() / (hidden as f32);
    let inv_rms = 1.0f32 / (mean_sq + 1e-6).sqrt();
    let gpu_rms = dev.rmsnorm_f32(&xr, &wr, 1e-6)?;
    let rms_err = gpu_rms
        .iter()
        .zip(xr.iter().zip(wr.iter()))
        .map(|(&g, (&av, &wv))| (g - av * inv_rms * wv).abs())
        .fold(0.0f32, f32::max);
    if !rms_err.is_finite() || rms_err >= 1e-4 {
        return Err(VulkanError::DriverError(format!(
            "rmsnorm_f32 parity failed: max_abs={rms_err:.2e}"
        )));
    }
    Ok(vec![
        ("vulkan_q4_g64_gemv", q4_err),
        ("vulkan_rmsnorm_f32", rms_err),
    ])
}

#[cfg(not(feature = "vulkan"))]
pub fn run_live_vulkan_parity() -> Result<Vec<(&'static str, f32)>, VulkanError> {
    Err(VulkanError::NotCompiledWithVulkan)
}

#[cfg(feature = "vulkan")]
pub use runtime::{
    ALL_SPIRV_MODULES, VulkanComputeDevice, VulkanResidentLayer, VulkanResidentModel,
    VulkanResidentWeight, VulkanTransformerLayer, VulkanTransformerModel, kv_bytes_for_mode,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_vulkan_driver_version_vendors() {
        // ARM Mali 38.1.0 (real Galaxy A54 Mali-G68 hardware value: 0x09801000, Khronos 10/10/12)
        assert_eq!(decode_driver_version(0x13B5, 0x0980_1000), "38.1.0");
        // NVIDIA 560.35.03.00
        let nv = (560u32 << 22) | (35u32 << 14) | (3u32 << 6);
        assert_eq!(decode_driver_version(0x10DE, nv), "560.35.3.0");
        // Khronos standard (AMD/Mesa 24.2.1)
        let mesa = (24u32 << 22) | (2u32 << 12) | 1u32;
        assert_eq!(decode_driver_version(0x1002, mesa), "24.2.1");
    }

    #[test]
    fn test_vulkan_feature_gate_and_live_parity() {
        #[cfg(not(feature = "vulkan"))]
        assert!(!is_compiled());

        #[cfg(feature = "vulkan")]
        {
            assert!(is_compiled());
            let Ok(dev) = VulkanComputeDevice::new() else {
                oktin_protocol::oktin_log!(
                    oktin_protocol::LogLevel::Warn,
                    "oktin-vulkan",
                    "no_device",
                    "No Vulkan 1.3 compute GPU present on this runner; skipping live parity."
                );
                return;
            };
            oktin_protocol::oktin_log!(
                oktin_protocol::LogLevel::Info,
                "oktin-vulkan",
                "device_detected",
                "Testing live Vulkan 1.3 compute on: {} (queue_family={})",
                dev.device_name,
                dev.queue_family_index()
            );

            // Q4_G64 GEMV parity against CPU reference
            let (out_dim, in_dim) = (8usize, 128usize);
            let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
            for i in 0..(out_dim * in_dim) {
                let v = ((i as f32) * 0.09).sin() * 0.7;
                let bf = (v.to_bits() >> 16) as u16;
                raw_bf16.extend_from_slice(&bf.to_le_bytes());
            }
            let mat = oktin_quant::quant::Q4Matrix::from_bf16_bytes(&raw_bf16, out_dim, in_dim)
                .expect("Q4Matrix");
            let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.11).cos()).collect();
            // Compare Vulkan FP32 Q4_G64 GEMV against exact FP32 dequant reference
            // (`mat.matvec(&x)` quantizes activations to Q8 on ARM64 `dotprod`).
            let ref_q4_g64_matvec = |m: &oktin_quant::quant::Q4Matrix, inp: &[f32]| -> Vec<f32> {
                assert!(
                    !m.tiled_4row,
                    "Vulkan shader and FP32 reference expect row-major Q4Matrix"
                );
                let groups = m.in_dim / 64;
                let row_bytes = m.in_dim / 2;
                let mut out = vec![0.0f32; m.out_dim];
                for (r, dst) in out.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for g in 0..groups {
                        let sc = m.scales[r * groups + g];
                        let p_base = r * row_bytes + g * 32;
                        let x_base = g * 64;
                        let mut gsum = 0.0f32;
                        for p in 0..32 {
                            let b = m.packed[p_base + p];
                            let q0 = ((b & 0x0F) as i32 - 8) as f32;
                            let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                            gsum += q0 * inp[x_base + p * 2] + q1 * inp[x_base + p * 2 + 1];
                        }
                        acc += gsum * sc;
                    }
                    *dst = acc;
                }
                out
            };
            let ref_y = ref_q4_g64_matvec(&mat, &x);
            let cpu_y = mat.matvec(&x);
            let gpu_y = dev
                .q4_g64_gemv(&mat.packed, &mat.scales, &x, out_dim, in_dim)
                .expect("vulkan q4_g64_gemv");
            for (r, (&ref_v, &g)) in ref_y.iter().zip(gpu_y.iter()).enumerate() {
                assert!(
                    (ref_v - g).abs() < 1e-3,
                    "q4_g64_gemv row {r} FP32 mismatch: ref={ref_v} gpu={g}"
                );
                assert!(
                    (cpu_y[r] - g).abs() < 5e-2,
                    "q4_g64_gemv row {r} Q8 matvec mismatch: cpu={} gpu={g}",
                    cpu_y[r]
                );
            }

            // Verify 16-row (4x4 Valhall) vectorized q4_gemv tail handling across workgroup boundaries.
            fn assert_send_sync<T: Send + Sync>() {}
            assert_send_sync::<VulkanComputeDevice>();
            for odd_out in [1usize, 3, 5, 7, 13, 17, 19, 31, 33] {
                let mut odd_bf16 = Vec::with_capacity(odd_out * in_dim * 2);
                for i in 0..(odd_out * in_dim) {
                    let v = (((i + odd_out * 13) as f32) * 0.08).sin() * 0.6;
                    let bf = (v.to_bits() >> 16) as u16;
                    odd_bf16.extend_from_slice(&bf.to_le_bytes());
                }
                let omat =
                    oktin_quant::quant::Q4Matrix::from_bf16_bytes(&odd_bf16, odd_out, in_dim)
                        .expect("odd Q4Matrix");
                let oref = ref_q4_g64_matvec(&omat, &x);
                let ogpu = dev
                    .q4_g64_gemv(&omat.packed, &omat.scales, &x, odd_out, in_dim)
                    .expect("odd q4_g64_gemv");
                assert_eq!(ogpu.len(), odd_out);
                for (r, (&rv, &gv)) in oref.iter().zip(ogpu.iter()).enumerate() {
                    assert!(
                        (rv - gv).abs() < 1e-3,
                        "q4_g64_gemv odd out_dim={odd_out} row={r}: ref={rv} gpu={gv}"
                    );
                }
            }

            // Verify batched single-submit `rmsnorm_qkv_resident` and `o_proj_ffn_residual_resident`.
            {
                let h_dim = 128usize;
                let inter = 256usize;
                let make_q4 = |rows: usize, cols: usize, seed: usize| {
                    let mut buf = Vec::with_capacity(rows * cols * 2);
                    for i in 0..(rows * cols) {
                        let v = (((i + seed * 31) as f32) * 0.04).sin() * 0.25;
                        let bf = (v.to_bits() >> 16) as u16;
                        buf.extend_from_slice(&bf.to_le_bytes());
                    }
                    oktin_quant::quant::Q4Matrix::from_bf16_bytes(&buf, rows, cols)
                        .expect("batched Q4Matrix")
                };
                let q_m = make_q4(h_dim, h_dim, 1);
                let k_m = make_q4(64, h_dim, 2);
                let v_m = make_q4(64, h_dim, 3);
                let o_m = make_q4(h_dim, h_dim, 4);
                let gate_m = make_q4(inter, h_dim, 5);
                let up_m = make_q4(inter, h_dim, 6);
                let down_m = make_q4(h_dim, inter, 7);

                let q_w = dev
                    .upload_q4_weight(&q_m.packed, &q_m.scales, h_dim, h_dim)
                    .unwrap();
                let k_w = dev
                    .upload_q4_weight(&k_m.packed, &k_m.scales, 64, h_dim)
                    .unwrap();
                let v_w = dev
                    .upload_q4_weight(&v_m.packed, &v_m.scales, 64, h_dim)
                    .unwrap();
                let o_w = dev
                    .upload_q4_weight(&o_m.packed, &o_m.scales, h_dim, h_dim)
                    .unwrap();
                let gate_w = dev
                    .upload_q4_weight(&gate_m.packed, &gate_m.scales, inter, h_dim)
                    .unwrap();
                let up_w = dev
                    .upload_q4_weight(&up_m.packed, &up_m.scales, inter, h_dim)
                    .unwrap();
                let down_w = dev
                    .upload_q4_weight(&down_m.packed, &down_m.scales, h_dim, inter)
                    .unwrap();

                let h_in: Vec<f32> = (0..h_dim).map(|i| ((i as f32) * 0.05).sin()).collect();
                let attn_in: Vec<f32> = (0..h_dim)
                    .map(|i| ((i as f32) * 0.09).cos() * 0.5)
                    .collect();
                let norm_a: Vec<f32> = (0..h_dim)
                    .map(|i| 0.7 + ((i as f32) * 0.03).cos() * 0.2)
                    .collect();
                let norm_f: Vec<f32> = (0..h_dim)
                    .map(|i| 0.9 + ((i as f32) * 0.06).sin() * 0.2)
                    .collect();

                let (gq, gk, gv) = dev
                    .rmsnorm_qkv_resident(&h_in, &norm_a, 1e-6, &q_w, &k_w, &v_w)
                    .expect("rmsnorm_qkv_resident");
                let ref_normed = oktin_core::rms_norm_weighted(&h_in, &norm_a, 1e-6);
                for (name, got, want) in [
                    ("q", &gq, &ref_q4_g64_matvec(&q_m, &ref_normed)),
                    ("k", &gk, &ref_q4_g64_matvec(&k_m, &ref_normed)),
                    ("v", &gv, &ref_q4_g64_matvec(&v_m, &ref_normed)),
                ] {
                    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (g - w).abs() < 1e-3,
                            "rmsnorm_qkv_resident {name}[{i}]: got={g} ref={w}"
                        );
                    }
                }

                let mut h_gpu = h_in.clone();
                dev.o_proj_ffn_residual_resident(
                    &mut h_gpu, &attn_in, &o_w, &norm_f, 1e-6, &gate_w, &up_w, &down_w,
                )
                .expect("o_proj_ffn_residual_resident");

                let mut h_ref = h_in;
                let o_ref = ref_q4_g64_matvec(&o_m, &attn_in);
                for (d, o) in h_ref.iter_mut().zip(o_ref.iter()) {
                    *d += *o;
                }
                let ffn_in_ref = oktin_core::rms_norm_weighted(&h_ref, &norm_f, 1e-6);
                let gate_ref = ref_q4_g64_matvec(&gate_m, &ffn_in_ref);
                let up_ref = ref_q4_g64_matvec(&up_m, &ffn_in_ref);
                let swi_ref = oktin_backend::math::swiglu_mul(&gate_ref, &up_ref);
                let down_ref = ref_q4_g64_matvec(&down_m, &swi_ref);
                for (d, dn) in h_ref.iter_mut().zip(down_ref.iter()) {
                    *d += *dn;
                }
                for (i, (&g, &r)) in h_gpu.iter().zip(h_ref.iter()).enumerate() {
                    assert!(
                        (g - r).abs() < 2e-3,
                        "o_proj_ffn_residual_resident[{i}]: got={g} ref={r}"
                    );
                }

                for rw in [q_w, k_w, v_w, o_w, gate_w, up_w, down_w] {
                    dev.free_resident_weight(rw);
                }
            }

            // RMSNorm parity against CPU reference
            let hidden = 128usize;
            let xr: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.07).sin()).collect();
            let wr: Vec<f32> = (0..hidden)
                .map(|i| 0.5 + ((i as f32) * 0.05).cos() * 0.3)
                .collect();
            let cpu_rms = oktin_core::rms_norm_weighted(&xr, &wr, 1e-6);
            let gpu_rms = dev.rmsnorm_f32(&xr, &wr, 1e-6).expect("vulkan rmsnorm");
            for (i, (&c, &g)) in cpu_rms.iter().zip(gpu_rms.iter()).enumerate() {
                assert!(
                    (c - g).abs() < 1e-4,
                    "rmsnorm[{i}] mismatch: cpu={c} gpu={g}"
                );
            }

            // Multi-layer resident decode parity on Vulkan device
            let mut layers = Vec::new();
            let mut cpu_layers = Vec::new();
            for li in 0..2usize {
                let mut layer_bf16 = Vec::with_capacity(hidden * hidden * 2);
                for i in 0..(hidden * hidden) {
                    let v = (((i + li * 17) as f32) * 0.03).sin() * 0.1;
                    let bf = (v.to_bits() >> 16) as u16;
                    layer_bf16.extend_from_slice(&bf.to_le_bytes());
                }
                let lmat =
                    oktin_quant::quant::Q4Matrix::from_bf16_bytes(&layer_bf16, hidden, hidden)
                        .expect("layer Q4Matrix");
                let lnorm: Vec<f32> = (0..hidden)
                    .map(|i| 0.8 + ((i + li) as f32 * 0.04).cos() * 0.15)
                    .collect();
                let res_w = dev
                    .upload_q4_weight(&lmat.packed, &lmat.scales, hidden, hidden)
                    .expect("upload_q4_weight");
                layers.push(VulkanResidentLayer {
                    attn_norm: lnorm.clone(),
                    proj: res_w,
                });
                cpu_layers.push((lnorm, lmat));
            }
            let model = VulkanResidentModel {
                device: dev,
                layers,
                eps: 1e-6,
            };
            let vk_out = model.forward_residual(&xr).expect("vulkan multi-layer");
            let mut ref_out = xr.clone();
            let mut cpu_out = xr.clone();
            for (lnorm, lmat) in &cpu_layers {
                let ref_normed = oktin_core::rms_norm_weighted(&ref_out, lnorm, 1e-6);
                let ref_delta = ref_q4_g64_matvec(lmat, &ref_normed);
                for (dst, d) in ref_out.iter_mut().zip(ref_delta.iter()) {
                    *dst += *d;
                }
                let cpu_normed = oktin_core::rms_norm_weighted(&cpu_out, lnorm, 1e-6);
                let cpu_delta = lmat.matvec(&cpu_normed);
                for (dst, d) in cpu_out.iter_mut().zip(cpu_delta.iter()) {
                    *dst += *d;
                }
            }
            for (i, (&r, &g)) in ref_out.iter().zip(vk_out.iter()).enumerate() {
                assert!(
                    (r - g).abs() < 1e-3,
                    "vulkan resident multi-layer[{i}] FP32 mismatch: ref={r} gpu={g}"
                );
                assert!(
                    (cpu_out[i] - g).abs() < 5e-2,
                    "vulkan resident multi-layer[{i}] Q8 matvec mismatch: cpu={} gpu={g}",
                    cpu_out[i]
                );
            }
        }
    }

    #[test]
    fn test_vulkan_18op_parity_oracle() {
        let reports = oktin_backend::parity::run_reference_18op_oracle();
        assert_eq!(reports.len(), 18);
        assert!(reports.iter().all(|r| r.passed));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn test_vulkan_all_18_spirv_shaders_valid() {
        assert_eq!(ALL_SPIRV_MODULES.len(), 18);
        for (name, bytes) in ALL_SPIRV_MODULES {
            assert!(bytes.len() >= 20, "SPIR-V shader '{name}' too small");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(
                magic, 0x0723_0203,
                "SPIR-V shader '{name}' invalid magic: {magic:#x}"
            );
        }
        let bf16 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Bf16);
        let q8 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Q8);
        let k8v4 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::K8V4);
        let turbo = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Turbo);
        assert!(q8 < bf16);
        assert!(k8v4 < q8);
        assert_eq!(turbo, k8v4);
    }
}
