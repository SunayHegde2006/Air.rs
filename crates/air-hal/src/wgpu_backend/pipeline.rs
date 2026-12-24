use air_core::error::{AirError, Result};
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub struct WgpuPipeline {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
}

impl WgpuPipeline {
    pub async fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .ok_or_else(|| AirError::Hal("No suitable WebGPU adapter found".into()))?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|e| AirError::Hal(e.to_string()))?;

        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
        })
    }

    pub fn dispatch_wgsl_shader(
        &self,
        shader_code: &str,
        entry_point: &str,
        workgroups: (u32, u32, u32),
    ) -> Result<()> {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Air.rs WGSL Shader"),
                source: wgpu::ShaderSource::Wgsl(shader_code.into()),
            });

        let compute_pipeline =
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Air.rs WGSL Compute Pipeline"),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Air.rs WGSL Encoder"),
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Air.rs Compute Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&compute_pipeline);
            pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        }

        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        Ok(())
    }

    /// Dispatches a compute shader with bound read-only input storage buffers (`@binding(0..N-1)`)
    /// and one read-write output storage buffer (`@binding(N)`), returning the output bytes.
    pub fn dispatch_compute_with_buffers(
        &self,
        shader_code: &str,
        entry_point: &str,
        inputs: &[&[u8]],
        output_len: usize,
        workgroups: (u32, u32, u32),
    ) -> Result<Vec<u8>> {
        if output_len == 0 {
            return Err(AirError::Hal(
                "WGSL output buffer length must be > 0".into(),
            ));
        }

        let mut input_buffers = Vec::with_capacity(inputs.len());
        let mut layout_entries = Vec::with_capacity(inputs.len() + 1);

        for (idx, bytes) in inputs.iter().enumerate() {
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Air.rs WGSL Input Storage"),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            input_buffers.push(buf);
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: idx as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }

        let output_binding = inputs.len() as u32;
        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Air.rs WGSL Output Storage"),
            size: output_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Air.rs WGSL Staging Readback"),
            size: output_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        layout_entries.push(wgpu::BindGroupLayoutEntry {
            binding: output_binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });

        let bind_group_layout =
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("Air.rs WGSL BindGroupLayout"),
                    entries: &layout_entries,
                });

        let mut bind_entries: Vec<wgpu::BindGroupEntry<'_>> = input_buffers
            .iter()
            .enumerate()
            .map(|(idx, buf)| wgpu::BindGroupEntry {
                binding: idx as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();
        bind_entries.push(wgpu::BindGroupEntry {
            binding: output_binding,
            resource: output_buffer.as_entire_binding(),
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Air.rs WGSL BindGroup"),
            layout: &bind_group_layout,
            entries: &bind_entries,
        });

        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Air.rs WGSL PipelineLayout"),
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });

        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Air.rs WGSL Shader"),
                source: wgpu::ShaderSource::Wgsl(shader_code.into()),
            });

        let compute_pipeline =
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Air.rs WGSL Compute Pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Air.rs WGSL Encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Air.rs Compute Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&compute_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging_buffer, 0, output_len as u64);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| AirError::Hal(format!("WGSL map channel closed: {e}")))?
            .map_err(|e| AirError::Hal(format!("WGSL staging map failed: {e}")))?;

        let data = slice.get_mapped_range().to_vec();
        staging_buffer.unmap();
        Ok(data)
    }
}
