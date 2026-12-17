use crate::file::LoadFile;
use anyhow::{anyhow, bail, Context, Result};
use bytes::Bytes;
use relative_path::RelativePathBuf;
use std::{path::PathBuf, sync::Arc};
use turbosloth::*;

pub struct CompiledShader {
    pub name: String,
    pub spirv: Bytes,
}

#[derive(Clone, Hash)]
pub struct CompileShader {
    pub path: PathBuf,
    pub profile: String,
}

#[async_trait]
impl LazyWorker for CompileShader {
    type Output = Result<CompiledShader>;

    async fn run(self, ctx: RunContext) -> Self::Output {
        let ext = self
            .path
            .extension()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "".to_string());

        let name = self
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        match ext.as_str() {
            "glsl" => unimplemented!(),
            "spv" => {
                let spirv = LoadFile::new(self.path.clone())?.run(ctx).await?;
                Ok(CompiledShader { name, spirv })
            }
            "hlsl" => {
                let file_path = self.path.to_str().unwrap().to_owned();
                let source = shader_prepper::process_file(
                    &file_path,
                    &mut ShaderIncludeProvider { ctx },
                    String::new(),
                );
                let source = source
                    .map_err(|err| anyhow!("{}", err))
                    .with_context(|| format!("shader path: {:?}", self.path))?;
                let target_profile = format!("{}_6_4", self.profile);
                let spirv = compile_generic_shader_hlsl_impl(&name, &source, &target_profile)?;

                Ok(CompiledShader { name, spirv })
            }
            _ => anyhow::bail!("Unrecognized shader file extension: {}", ext),
        }
    }
}

pub struct RayTracingShader {
    pub name: String,
    pub spirv: Bytes,
}

#[derive(Clone, Hash)]
pub struct CompileRayTracingShader {
    pub path: PathBuf,
}

#[async_trait]
impl LazyWorker for CompileRayTracingShader {
    type Output = Result<RayTracingShader>;

    async fn run(self, ctx: RunContext) -> Self::Output {
        let file_path = self.path.to_str().unwrap().to_owned();
        let source = shader_prepper::process_file(
            &file_path,
            &mut ShaderIncludeProvider { ctx },
            String::new(),
        );
        let source = source.map_err(|err| anyhow!("{}", err))?;

        let ext = self
            .path
            .extension()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "".to_string());

        let name = self
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        match ext.as_str() {
            "glsl" => unimplemented!(),
            "hlsl" => {
                let target_profile = "lib_6_4";
                let spirv = compile_generic_shader_hlsl_impl(&name, &source, target_profile)?;

                Ok(RayTracingShader { name, spirv })
            }
            _ => anyhow::bail!("Unrecognized shader file extension: {}", ext),
        }
    }
}

struct ShaderIncludeProvider {
    ctx: RunContext,
}

impl shader_prepper::IncludeProvider for ShaderIncludeProvider {
    type IncludeContext = String;

    fn get_include(
        &mut self,
        path: &str,
        parent_file: &Self::IncludeContext,
    ) -> std::result::Result<
        (String, Self::IncludeContext),
        shader_prepper::BoxedIncludeProviderError,
    > {
        let resolved_path = if let Some('/') = path.chars().next() {
            path.to_owned()
        } else {
            let mut folder: RelativePathBuf = parent_file.into();
            folder.pop();
            folder.join(path).as_str().to_string()
        };

        let blob: Arc<Bytes> = smol::block_on(
            crate::file::LoadFile::new(&resolved_path)
                .with_context(|| format!("Failed loading shader include {}", path))?
                .into_lazy()
                .eval(&self.ctx),
        )?;

        Ok((String::from_utf8(blob.to_vec())?, resolved_path))
    }
}

pub fn get_cs_local_size_from_spirv(spirv: &[u32]) -> Result<[u32; 3]> {
    let mut loader = rspirv::dr::Loader::new();
    rspirv::binary::parse_words(spirv, &mut loader).unwrap();
    let module = loader.module();

    for inst in module.global_inst_iter() {
        //if spirv_headers::Op::ExecutionMode == inst.class.opcode {
        if inst.class.opcode as u32 == 16 {
            let local_size = &inst.operands[2..5];
            use rspirv::dr::Operand::LiteralInt32;

            if let [LiteralInt32(x), LiteralInt32(y), LiteralInt32(z)] = *local_size {
                return Ok([x, y, z]);
            } else {
                bail!("Could not parse the ExecutionMode SPIR-V op");
            }
        }
    }

    Err(anyhow!("Could not find a ExecutionMode SPIR-V op"))
}

fn compile_generic_shader_hlsl_impl(
    name: &str,
    source: &[shader_prepper::SourceChunk],
    target_profile: &str,
) -> Result<Bytes> {
    let mut source_text = String::new();
    for s in source {
        source_text += &s.source;
    }

    let has_clas_define = if std::env::var_os("KAJIYA_DISABLE_CLAS").is_some() {
        "0"
    } else {
        "1"
    };
    let t0 = std::time::Instant::now();
    #[cfg(windows)]
    let spirv = hassle_rs::compile_hlsl(
        name,
        &source_text,
        "main",
        target_profile,
        &[
            "-spirv",
            //"-enable-16bit-types",
            "-fspv-target-env=vulkan1.2",
            "-WX",      // warnings as errors
            "-Ges",     // strict mode
            "-HV 2021", // HLSL version 2021
        ],
        &[("KAJIYA_HAS_CLAS_NV", Some(has_clas_define))],
    )
    .map_err(|err| anyhow!("{}", err))?;

    #[cfg(not(windows))]
    let spirv = compile_dxc(name, &source_text, target_profile, has_clas_define)?;
    log::trace!("dxc took {:?} for {}", t0.elapsed(), name,);

    Ok(spirv.into())
}

// The old COM binding uses a Win32-only ABI. DXC exposes the same SPIR-V
// compiler as a command-line executable on Linux.
#[cfg(not(windows))]
fn compile_dxc(name: &str, source: &str, profile: &str, clas: &str) -> Result<Vec<u8>> {
    use std::{fs, os::unix::fs::DirBuilderExt, process::Command, sync::atomic::{AtomicU64, Ordering}};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = std::env::temp_dir().join(format!("lithos-dxc-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    fs::DirBuilder::new().mode(0o700).create(&tmp)?;
    let result = (|| {
        let input = tmp.join("shader.hlsl");
        let output = tmp.join("shader.spv");
        fs::write(&input, source)?;
        let result = Command::new(std::env::var_os("DXC").unwrap_or_else(|| "dxc".into()))
            .args(["-T", profile, "-E", "main", "-spirv", "-fspv-target-env=vulkan1.2",
                   "-WX", "-Ges", "-HV", "2021", "-D"])
            .arg(format!("KAJIYA_HAS_CLAS_NV={}",clas))
            .arg("-Fo").arg(&output).arg(&input).output()
            .with_context(|| format!("DXC required for {name}. Set DXC to the compiler path"))?;
        if !result.status.success() {
            bail!("DXC failed for {}: {}", name, String::from_utf8_lossy(&result.stderr));
        }
        Ok(fs::read(output)?)
    })();
    let _ = fs::remove_dir_all(tmp);
    result
}
