# Model licence audit — first evidence pass (2026-11-01)

> **Status: preliminary / not a commercial clearance certificate.** This document
> collects primary-source evidence for ARP's current runtime *model choices*.
> The machine-readable companion is [model-license-inventory.json](model-license-inventory.json).
> It is designed to keep the opt-in Commercial model guard deliberately
> conservative until each deployed model bundle is reviewed.

## What has been verified

### Promising permissive building blocks (NOT yet an approved complete ARP backend)

- **Wan 2.1 VACE 14B:** the [original model](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B)
  and the [exact QuantStack GGUF repository](https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF)
  used by ARP both **declare Apache-2.0**. ARP additionally downloads a
  [Kijai-hosted Lightx2v step-distill LoRA](https://huggingface.co/Kijai/WanVideo_comfy/tree/main/Lightx2v),
  [repackaged UMT5 text encoder and VAE](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged),
  and uses a ComfyUI/custom-node stack. The full, exact-file and
  dependency licence chain has **not** been established. In particular a
  host repository's lack of a licence badge cannot be treated as permission.
- **Qwen-Image-Edit-2511:** the [original checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2511),
  [Unsloth GGUF conversion](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF),
  [lightx2v Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning)
  and [Comfy-Org Qwen component repository](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI)
  declare **Apache-2.0**. This is strong evidence for prioritising an exact-file
  audit, **not** permission to certify the entire configured workflow without
  inspecting revisions, notices, custom nodes and third-party components.
- **DDColor (future optional reference engine):** the
  [code](https://github.com/piddnad/DDColor) and
  [published model repository](https://huggingface.co/piddnad/DDColor-models)
  declare **Apache-2.0**. Not currently an ARP backend: inclusion requires
  dependency review, checkpoint pinning and integration tests.
- **OSI Masked LAB Colorizer (video colorization):** native implementation using
  OpenCV DIS Optical Flow (Apache-2.0), native Guided Filter (He et al.), and SAM 2.1 (Apache-2.0)
  per-shot object tracking masks. 100% OSI-cleared permissive open source.
- **Dust judge (`scripts/dust_judge.onnx`, dust and scratch detection):** ARP's own small network, trained from nothing on
  Tears of Steel, (CC) Blender Foundation, mango.blender.org, CC BY 3.0. Commercial use is allowed with that credit.
  [How it was made](dust-judge.md).

The statuses above intentionally differentiate **declared individual licence**
from **verified commercial deployability of a complete backend**. Even Apache-2.0
requires complying with its terms, e.g. retained copyright/licence notices and
relevant NOTICE files.

### Confirmed restrictions or substantial provenance problems

- **ProPainter:** [NTU S-Lab License 1.0](https://github.com/sczhou/ProPainter);
  ARP's AI DeScratch currently runs this non-commercial model.
- **ColorMNet / CMNET2:** [ColorMNet licences](https://github.com/yyang181/colormnet/blob/main/LICENSES)
  include **CC BY-NC-SA 4.0**; [CMNET2](https://github.com/dan64/cmnet2)
  builds on ColorMNet. The ARP `colour.method=both` mode includes ColorMNet.
- **Qwen-Image-2.1:** ARP installs a
  [Viggle derivative](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo/blob/main/README.md)
  whose authors expressly identify the **Qwen Research License** and
  non-commercial-only use.
- **Qwen3-VL 8B, which describes shots for the LTX Colorizer:** ARP takes it from
  [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1), which is labelled `qwen-research` as a whole.
  The model itself is [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) under **Apache-2.0**: on
  2026-12-24 its 750 tensors had the same names in that pack's `qwen3vl_8b_bf16.safetensors`, and the 24 drawn at random were
  equal in the 4 KB compared of each. ARP loads the int8 file beside it, which cannot be compared this way.
- **LTX-2.3 and LTX-2.5:** Lightricks' community licences
  ([LTX-2.3](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2),
  [LTX-2.5](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x))
  require a separate paid agreement for entities with annual revenues
  of at least **USD 10 million**, and include additional permitted-use
  conditions. This is incompatible with the user's requirement for a
  revenue-independent, unconditional commercial backend. The LoRAs and text
  encoders have terms of their own, see the [third pass](#third-evidence-pass-2026-12-24-ltx-and-its-gemma-text-encoders).
- **Stable Audio Open 1.0:** the
  [model card](https://huggingface.co/stabilityai/stable-audio-open-1.0)
  declares a *Stable Audio Community License*, explicitly redirecting
  commercial users to Stability's licence terms.
- **DART (candidate, not yet integrated):** despite MIT licensing of
  most project code, DART's own
  [third-party licence register](https://github.com/TytanMikJas/DART-Degradation-Aware-Recurrent-Transformer/blob/main/THIRD_PARTY_LICENSES.md)
  identifies adapted RTN code from
  [raywzy/Bringing-Old-Films-Back-to-Life](https://github.com/raywzy/Bringing-Old-Films-Back-to-Life)
  with **no original licence file**. This is a material blocker for
  promising unrestricted commercial reuse without a licence grant or
  a properly independent replacement. RAFT and SwinIR are separately
  listed and must retain notices.
- **Deep Exemplar:** [MIT source code](https://github.com/zhangmozhe/Deep-Exemplar-based-Video-Colorization/blob/main/LICENSE)
  is promising, but a source-code licence alone does not prove that
  every ARP-downloaded checkpoint or adapter is covered.

## Separate code-distribution obligations

- The [ComfyUI repository](https://github.com/comfyanonymous/ComfyUI)
  is **GPL-3.0**. GPL code can be used commercially; it is **not** equivalent
  to an NC model licence. Distribution of a combined application may impose
  copyleft and source-availability obligations, depending on the exact
  integration. Hosting a service and distributing binaries differ legally.
- [FFmpeg](https://ffmpeg.org/legal.html) is LGPL/GPL depending on
  enabled features and build flags. The binaries ARP installs or packages
  require a **build-specific** assessment. No conclusion is drawn from
  `ffmpeg -version` alone.
- Formats of the finished film: ARP writes H.264, HEVC and ProRes with the
  encoders of that FFmpeg (libx264, libx265, prores_ks); it adds and downloads
  none. The commercial guard checks models, **not** codecs. x264 and x265 are
  GPL. H.264 and HEVC are covered by patent pools, and FFmpeg's ProRes encoder
  is not one that Apple has authorized, which some distributors ask for. None
  of this has been assessed for a commercial release.
- Model output rights and film-source rights are independent. A public-domain
  claim for a 1920 film does not automatically clear every surviving score,
  specific digital restoration, transfer or local jurisdictional rights.

## Second evidence pass (2026-12-23): exact files, revisions and hashes

Read from the publishers' repositories. The links point at the revision that was
current on that date; the hashes are the publishers' own LFS SHA-256 values.

**Decision (step 5 below), 2026-12-23:** the project owner cleared **FlashVSR** and
**SeedVR2** for commercial use, limited to the files listed here. The other models in
the table keep the state described in [commercial-model-guard.md](commercial-model-guard.md).

| Stage | Repository (revision) | Declared licence | File | SHA-256 |
| --- | --- | --- | --- | --- |
| Reference stills (Qwen 2511) | [`unsloth/Qwen-Image-Edit-2511-GGUF`](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/tree/52838251db242ddd8e8d0118de36c71006d7c397) | apache-2.0 | `qwen-image-edit-2511-Q4_K_M.gguf` | `07951f61941a81e236cbd4a9b6f250d49626b3ba518f260135bf2e01a87cf1c8` |
| Reference stills (Qwen 2511) | [`unsloth/Qwen-Image-Edit-2511-GGUF`](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/tree/52838251db242ddd8e8d0118de36c71006d7c397) | apache-2.0 | `qwen-image-edit-2511-Q5_K_M.gguf` | `7e5bf7f00b5e219a855641e7a10d5a8b2668423409718e92dfddd6542828f9b6` |
| Reference stills (Qwen 2511) | [`Comfy-Org/Qwen-Image_ComfyUI`](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) | apache-2.0 | `qwen_2.5_vl_7b_fp8_scaled.safetensors` | `cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4` |
| Reference stills (Qwen 2511) | [`Comfy-Org/Qwen-Image_ComfyUI`](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) | apache-2.0 | `qwen_image_vae.safetensors` | `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f` |
| Reference stills (Qwen 2511) | [`lightx2v/Qwen-Image-Edit-2511-Lightning`](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/tree/107d238d68b8387e32843d0b4a2e24ceb0d3ad86) | apache-2.0 | `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` | `22226e8d05d354bb356627d428809f5afd7819399b077238a2b70a82883a904f` |
| Reference stills (DDColor) | [`piddnad/ddcolor_modelscope`](https://huggingface.co/piddnad/ddcolor_modelscope/tree/060f67494e31883a4b13cb27f889f3154847ada4) | apache-2.0 | `pytorch_model.bin` | `d81711971ec59200da26d5e8a1afae8dd3778d495ea8ad7a7dadc769f403f7e7` |
| Reference stills (same colours for like things) | [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) | apache-2.0 | `pytorch_model.bin` | `1051e25b2ed69ddad24f3c41e7b6eed6e7f7d012103ea227e47eb82e87dc2050` |
| Outpainting (Wan VACE) | [`QuantStack/Wan2.1_14B_VACE-GGUF`](https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF/tree/18432c8dcafd3170bc92ba933510b3bad440f3fe) | apache-2.0 | `Wan2.1_14B_VACE-Q4_K_M.gguf` | `d03b2280e996172e55d91e8c41cc8a0c28fd89afc6ddbdb0572caa97fd8cc5a6` |
| Outpainting (Wan VACE) | [`Comfy-Org/Wan_2.1_ComfyUI_repackaged`](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/tree/ddc3310a3aea914622253a6ef0f14b114ef62f3d) | apache-2.0 | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68` |
| Outpainting (Wan VACE) | [`Comfy-Org/Wan_2.1_ComfyUI_repackaged`](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/tree/ddc3310a3aea914622253a6ef0f14b114ef62f3d) | apache-2.0 | `wan_2.1_vae.safetensors` | `2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b` |
| Outpainting (Wan VACE) | [`Kijai/WanVideo_comfy`](https://huggingface.co/Kijai/WanVideo_comfy/tree/8260d429d19fd7a72304cad059160b95d843913f) | **none declared** | `lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors` | `37d49218544b9e0bfb8e831d1399f451fbc5068aff6474f42a90c928363c3573` |
| Upscaling (FlashVSR) | [`JunhaoZhuang/FlashVSR-v1.1`](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/tree/2aa7e1f3ab50e743537d1eca243fb0bff442b336) | apache-2.0 | `LQ_proj_in.ckpt` | `d6d011cdaaba6a52645086caa08fa04124e746f6ca568140a24007591142bfd2` |
| Upscaling (FlashVSR) | [`JunhaoZhuang/FlashVSR-v1.1`](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/tree/2aa7e1f3ab50e743537d1eca243fb0bff442b336) | apache-2.0 | `TCDecoder.ckpt` | `e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161` |
| Upscaling (FlashVSR) | [`JunhaoZhuang/FlashVSR-v1.1`](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/tree/2aa7e1f3ab50e743537d1eca243fb0bff442b336) | apache-2.0 | `Wan2.1_VAE.pth` | `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981` |
| Upscaling (FlashVSR) | [`JunhaoZhuang/FlashVSR-v1.1`](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/tree/2aa7e1f3ab50e743537d1eca243fb0bff442b336) | apache-2.0 | `diffusion_pytorch_model_streaming_dmd.safetensors` | `bd28180edcf3446c028e32fc6b731a80bf7e4da2ab4caac3186b9499964d37be` |
| Upscaling (FlashVSR) | [`JunhaoZhuang/FlashVSR`](https://huggingface.co/JunhaoZhuang/FlashVSR/tree/e66dcfc0e155367370871f6e59fd0805b16093e1) | apache-2.0 | `LQ_proj_in.ckpt` | `7ad76b2cc682d72e9521c5fa6bf15850c974c8aff9a04c92882b49c0517ffb94` |
| Upscaling (FlashVSR) | [`JunhaoZhuang/FlashVSR`](https://huggingface.co/JunhaoZhuang/FlashVSR/tree/e66dcfc0e155367370871f6e59fd0805b16093e1) | apache-2.0 | `TCDecoder.ckpt` | `e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161` |
| Upscaling (FlashVSR) | [`JunhaoZhuang/FlashVSR`](https://huggingface.co/JunhaoZhuang/FlashVSR/tree/e66dcfc0e155367370871f6e59fd0805b16093e1) | apache-2.0 | `Wan2.1_VAE.pth` | `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981` |
| Upscaling (FlashVSR) | [`JunhaoZhuang/FlashVSR`](https://huggingface.co/JunhaoZhuang/FlashVSR/tree/e66dcfc0e155367370871f6e59fd0805b16093e1) | apache-2.0 | `diffusion_pytorch_model_streaming_dmd.safetensors` | `b05be65078a22000d8efdb6ce212133fd043255371c015329e9f3d31645c62c5` |
| Upscaling (SeedVR2) | [`numz/SeedVR2_comfyUI`](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8) | apache-2.0 | `ema_vae_fp16.safetensors` | `20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1` |
| Upscaling (SeedVR2) | [`numz/SeedVR2_comfyUI`](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8) | apache-2.0 | `seedvr2_ema_3b_fp16.safetensors` | `2fd0e03a3dad24e07086750360727ca437de4ecd456f769856e960ae93e2b304` |
| Upscaling (SeedVR2) | [`numz/SeedVR2_comfyUI`](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8) | apache-2.0 | `seedvr2_ema_3b_fp8_e4m3fn.safetensors` | `3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff` |
| Upscaling (SeedVR2) | [`numz/SeedVR2_comfyUI`](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8) | apache-2.0 | `seedvr2_ema_7b_fp16.safetensors` | `7b8241aa957606ab6cfb66edabc96d43234f9819c5392b44d2492d9f0b0bbe4a` |
| Upscaling (SeedVR2) | [`numz/SeedVR2_comfyUI`](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8) | apache-2.0 | `seedvr2_ema_7b_sharp_fp16.safetensors` | `20a93e01ff24beaeebc5de4e4e5be924359606c356c9c51509fba245bd2d77dd` |
| Upscaling (SeedVR2) | [`AInVFX/SeedVR2_comfyUI`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/tree/d815ba1097e3bb6afb121f961545782ae0bbdaa8) | apache-2.0 | `seedvr2_ema_3b-Q4_K_M.gguf` | `e665e3909de1a8c88a69c609bca9d43ff5a134647face2ce4497640cc3597f0e` |
| Upscaling (SeedVR2) | [`AInVFX/SeedVR2_comfyUI`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/tree/d815ba1097e3bb6afb121f961545782ae0bbdaa8) | apache-2.0 | `seedvr2_ema_3b-Q8_0.gguf` | `be0d60083a2051a265eb4b77f28edf494e6db67ffc250216f32b72292e5cbd96` |
| Upscaling (SeedVR2) | [`AInVFX/SeedVR2_comfyUI`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/tree/d815ba1097e3bb6afb121f961545782ae0bbdaa8) | apache-2.0 | `seedvr2_ema_7b-Q4_K_M.gguf` | `db9cb2ad90ebd40d2e8c29da2b3fc6fd03ba87cd58cbadceccca13ad27162789` |
| Upscaling (SeedVR2) | [`AInVFX/SeedVR2_comfyUI`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/tree/d815ba1097e3bb6afb121f961545782ae0bbdaa8) | apache-2.0 | `seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors` | `3d68b5ec0b295ae28092e355c8cad870edd00b817b26587d0cb8f9dd2df19bb2` |
| Upscaling (SeedVR2) | [`AInVFX/SeedVR2_comfyUI`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/tree/d815ba1097e3bb6afb121f961545782ae0bbdaa8) | apache-2.0 | `seedvr2_ema_7b_sharp-Q4_K_M.gguf` | `7aed800ac4eb8e0d18569a954c0ff35f5a1caa3ed5d920e66cc31405f75b6e69` |
| Upscaling (SeedVR2) | [`AInVFX/SeedVR2_comfyUI`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/tree/d815ba1097e3bb6afb121f961545782ae0bbdaa8) | apache-2.0 | `seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors` | `0d2c5b8be0fda94351149c5115da26aef4f4932a7a2a928c6f184dda9186e0be` |

- **SeedVR2:** the original [3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) and
  [7B](https://huggingface.co/ByteDance-Seed/SeedVR2-7B) weights, the
  [upstream code](https://github.com/ByteDance-Seed/SeedVR/blob/main/LICENSE) and the
  [ComfyUI node](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/blob/main/LICENSE)
  are Apache-2.0. The node validates its downloads against the same SHA-256 values.
- **FlashVSR:** weights and [upstream code](https://github.com/OpenImagingLab/FlashVSR/blob/main/LICENSE)
  are Apache-2.0. The vendored node is GPL-3.0, which allows commercial use and
  matters when ARP itself is distributed.
- **Python requirements** of the FlashVSR, SeedVR2 and GGUF nodes are declared under
  permissive licences or MPL-2.0 (`tqdm`) on PyPI. No non-commercial term was found.
- **Wan VACE has one open point:** the step-distill LoRA ARP downloads comes from
  `Kijai/WanVideo_comfy`, which declares no licence. Its README says the file was extracted
  from [lightx2v's distilled model](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v),
  which is Apache-2.0. That repository also offers its own rank-64 LoRA, a different file
  that has not been tested with ARP.
- **LTX-2.3 and LTX-2.5:** see the third pass below.
- **Not enforced at run time:** the guard checks which model is selected. SeedVR2's node
  validates its downloads; FlashVSR's node downloads the current revision without a hash check.
- **Limits of this pass:** licences are taken as the publishers declare them. Training
  data rights were not investigated, and the converted files were not compared with
  the original weights.

## Third evidence pass (2026-12-24): LTX and its Gemma text encoders

This is a reading of the terms, not legal advice. It clears nothing: no LTX file is marked as audited.

| Used by | Repository (revision) | Declared licence | File | SHA-256 |
| --- | --- | --- | --- | --- |
| LTX 2.3: outpainting (Oumoumad, official), Dearchive, LTX Colorizer | [`Comfy-Org/ltx-2`](https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37) | the repository names only the LTX licence; the original [`google/gemma-3-12b-it`](https://huggingface.co/google/gemma-3-12b-it) is under the Gemma Terms of Use | `gemma_3_12B_it_fp8_scaled.safetensors` | `60216ce97c01c3a8753c2dfd0a89fc76e16fbe446d1a32ef8f1b528ac8bae466` |
| LTX 2.5: outpainting, both LTX 2.5 upscalers | [`elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF`](https://huggingface.co/elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF/tree/2a18e836d286eb0570ec9f013c3591eb8c614d57) (gated) | Gemma 4 parts Apache-2.0, LTX parts LTX-2.x Community License; the original [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) is Apache-2.0. The licence link of the GGUF page is dead (404) | `gemma4-12b-with-proj-ltx-2.5-Q5_K_M.gguf` | `1d35d4fbfa34cca1513d8e9fdd77c0573778b21ffdcbe4ca9c906f37a8c502f9` |

Wan VACE uses UMT5 ([`google/umt5-xxl`](https://huggingface.co/google/umt5-xxl), Apache-2.0), so neither the
Gemma terms nor an LTX licence apply to it.

### LTX licences

- **LTX 2.3:** [LTX-2 Community License Agreement](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2), January 5, 2026.
- **LTX 2.5:** [LTX-2.x Community License Agreement](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), August 11, 2026,
  **amended November 11, 2026**. LTX 2.5 outpainting also loads the LTX 2.3 In/Outpainting LoRA, so both licences apply there.
- The file `LICENSE` in the same repository is Apache-2.0 and covers only the code, not the models. Several third-party
  model pages link to it by mistake.
- Both are free for commercial use below **USD 10 million** in annual revenues and need a paid licence from that amount on.
  The revenues of subsidiaries, affiliates and companies under common control count together.
- Both claim no rights in the output. Content must not be published without saying "expressly and intelligibly" that it is
  machine generated (Attachment A, item 5). The default notice in ARP's compliance report says so; it still has to appear with the film.
- Output must not be used to train other models commercially (item 18), and nobody may be impersonated without
  consent, for example by deepfakes (item 7). The LTX-2.x licence also forbids removing watermarks and marks of origin.
- **Content:** the [Acceptable Use Policy](https://static.lightricks.com/legal/ltx-acceptable-use-policy.pdf)
  (last updated November 3, 2026) bars graphic violence, "violent or gory content inspired by real acts of violence", and
  sexual intercourse or sex acts. It names no exception for art, documentaries or old films. Check war, execution and sex
  scenes before an LTX step works on them.

### LoRAs

| LoRA | Declared licence | State |
| --- | --- | --- |
| Lightricks In/Outpainting and Colorization (LTX 2.3) | LTX-2 Community License | as LTX 2.3 |
| Lightricks Pixel Spatial Upscaler (LTX 2.5) | LTX-2.x Community License | as LTX 2.5 |
| [`oumoumad/LTX-2.3-22b-IC-LoRA-Outpaint`](https://huggingface.co/oumoumad/LTX-2.3-22b-IC-LoRA-Outpaint/tree/b747e10700e7460f90d0cb1ceb061f69c719431a) (default outpainting) | names `ltx-2-community-license`, but links to the Apache-2.0 file for the code | ask the author to correct the link |
| [`oumoumad/ltx-2.3-dearchive-lora`](https://huggingface.co/oumoumad/ltx-2.3-dearchive-lora/tree/c106f0fa10519cb9cbb5aedaea2a4c562790c9f2) (Dearchive) | names `ltx-video-license`; the linked file does not exist (404) | **unclear**: ask the author before confirming the LoRA in Settings |
| [`CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs`](https://huggingface.co/CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs/tree/aae40cc5b3137c2bfac35673e5d075c5e0352038) (CQ Enhancer) | **none declared** | **blocked**: without a licence nobody has permission. Reconsider only with a written licence from the author |

### Gemma 3: terms still to be confirmed at the source

Google's own pages ([terms](https://ai.google.dev/gemma/terms),
[prohibited uses](https://ai.google.dev/gemma/prohibited_use_policy)) could **not** be opened for this pass. The terms were read in a
[third-party copy](https://huggingface.co/u3man/shieldgemma-2b-f16.gguf/blob/2ac736b32df8a418c258f0686bd77bcd871cafb1/README.md) marked "Last modified: April 1, 2026",
the prohibited uses in the same copy, marked "February 21, 2024". Compare both with Google's pages before relying on them.
According to that copy:

- Commercial use is allowed, without a revenue limit. "Google claims no rights in Outputs you generate using Gemma." (3.3)
- Whoever passes the **model** on must pass on the terms and the use restrictions, mark changed files and add a `Notice` file (3.1).
  A film made with it is output, not the model. ARP downloads the encoder from its publisher and does not ship it.
- Forbidden are, among others, violating the rights of others, passing generated content off as made by people or impersonating
  someone **in order to deceive**, and sexually explicit content except for scientific, educational, documentary or artistic purposes.
- Google may restrict use that breaks the terms, and may change the list of prohibited uses.

Gemma 4 has a licence of its own (Apache-2.0); these terms do not apply to it.

## Required evidence before allowing any model

1. **Identify exact runtime artifact:** repository, revision, file path,
   model family, LoRA/quantization lineage, declared licence, source of grant.
2. **Pin and fingerprint:** immutable HF/Git revision plus SHA-256 of each
   downloaded checkpoint, LoRA, encoder, VAE and executable custom node.
3. **Review derivative terms:** a quantized derivative cannot convey rights
   absent from its base model; a LoRA may have independent restrictions.
4. **Review software distribution:** the Python packages, ComfyUI nodes,
   FFmpeg builds, CUDA extensions and notices; decide distribution vs SaaS.
5. **Document legal decision:** who checked, date, evidence URL/revision,
   notices and permitted uses. Default guard state stays *blocked* before
   an explicit, tested allowlist change.

## Next engineering work

Done: the file evidence for **Qwen 2511** and **DDColor** reference generation, and the
clearance of **FlashVSR** and **SeedVR2**. Open: a **Wan 2.1 VACE** path without the optional
distillation LoRA whose repository declares no licence, if quality and speed permit.
Keep ProPainter, ColorMNet and Qwen-Image-2.1 restricted in strict mode; LTX needs the
confirmations described in the [commercial model guard](commercial-model-guard.md). Open for LTX: read the Gemma terms on
Google's own page, and get a valid licence for the Dearchive LoRA and any licence for the CQ Enhancer LoRA.
Evaluate a separately implemented temporal defect detector until DART's adapted RTN
provenance is resolved.

**Not assessed in this pass:** exact FFmpeg binaries, local installed ComfyUI
nodes, runtime weights for MMAudio and Deep Exemplar, or downstream film
rights. File hashes and the FlashVSR and SeedVR2 weights are covered by the second pass. These
remain explicitly **pending** in the companion inventory rather than
being silently allowed.
