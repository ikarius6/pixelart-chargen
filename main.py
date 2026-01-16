"""
SOLUTION FOR RTX 5080 (Blackwell Architecture)

First run these commands in your terminal:

pip uninstall torch torchvision torchaudio xformers -y

# Install PyTorch nightly with Blackwell support (sm90)
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Reinstall diffusers and dependencies
pip install --upgrade diffusers transformers accelerate safetensors

# Compatible xformers (optional, for better performance)
pip install xformers --pre --index-url https://download.pytorch.org/whl/nightly/cu128
"""

import sys
import torch
import random
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
from compel import Compel, ReturnedEmbeddingsType
import warnings
import os
from PIL import Image, ImageEnhance

# Force UTF-8 encoding for stdout/stderr to satisfy Windows terminals
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')


def check_gpu_compatibility():
    """Check if PyTorch supports your GPU."""
    if not torch.cuda.is_available():
        print("CUDA not available")
        return False
    
    cc = torch.cuda.get_device_capability()
    gpu_name = torch.cuda.get_device_name()
    pytorch_version = torch.__version__
    
    print(f"GPU: {gpu_name}")
    print(f"Compute Capability: sm{cc[0]}{cc[1]}")
    print(f"PyTorch: {pytorch_version}")
    print(f"CUDA: {torch.version.cuda}")
    
    # Blackwell is sm90+ (but sm120 for RTX 50 series)
    # PyTorch 2.9+ has native support for Blackwell
    if cc[0] >= 9:
        # Extract major version from PyTorch (e.g., "2.9.1+cu128" -> 2.9)
        version_parts = pytorch_version.split('+')[0].split('.')
        major_minor = float(f"{version_parts[0]}.{version_parts[1]}")
        
        if major_minor >= 2.9 or "dev" in pytorch_version or "nightly" in pytorch_version:
            print("Blackwell-compatible PyTorch detected")
        else:
            print(f"\nWARNING: PyTorch {pytorch_version} may not fully support Blackwell")
            print("Consider: pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128")
    
    return True


def process_pixel_art(image, width=768, height=1232, palette_size=256):
    """
    Apply authentic pixel art effects with palette reduction.
    """
    # 1. Initial color adjustment (Saturation and Contrast) for 'pop'
    enhancer = ImageEnhance.Color(image)
    image = enhancer.enhance(1.2)  # +20% saturation
    
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.2)  # +20% contrast
    
    # 2. Resize smoothly first for better color averaging
    # Use BILINEAR so colors blend slightly before quantization
    small_img = image.resize((width, height), Image.BILINEAR)
    
    # 3. Color quantization (Palette reduction)
    # method=1 (FastOctree) usually gives good results for pixel art
    # dither=Image.NONE for clean style, Image.FLOYDSTEINBERG for retro noise style
    pixel_art = small_img.quantize(colors=palette_size, method=1, dither=Image.NONE)
    
    # 4. Convert back to RGB to save and manipulate
    return pixel_art.convert('RGB')


def generate_pixel_art(
    prompt, 
    output_filename="character_pixel.png", 
    width=768, 
    height=1232, 
    seed=None,
    model_path=None,
    lora_path=None,
    lora_weight_name=None
):
    """Optimized generator for RTX 5080 with Pixel Art post-processing.
    
    Args:
        prompt: Descriptive text for the character
        output_filename: Name of the output file
        width: Image width
        height: Image height
        seed: Seed for reproducibility (None = random)
        model_path: Path to the SDXL model (.safetensors file)
        lora_path: Directory where the LoRA is located
        lora_weight_name: Name of the LoRA file inside lora_path
    """
    
    # Check compatibility first
    if not check_gpu_compatibility():
        print("\n⚠️ Continuing in CPU mode (will be slow)")
        device = "cpu"
        dtype = torch.float32
    else:
        device = "cuda"
        # Blackwell natively supports float16 and bfloat16
        dtype = torch.bfloat16  # Better than float16 on Blackwell
    
    # Validate required paths
    if not model_path:
        raise ValueError("model_path is required. Please provide the path to your SDXL model.")
    
    print(f"\nLoading model on {device} with {dtype}...")
    print(f"Model: {model_path}")
    
    pipe = StableDiffusionXLPipeline.from_single_file(
        model_path,
        torch_dtype=dtype,
        use_safetensors=True
    )
    
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    
    # Load LoRA (optional)
    if lora_path and lora_weight_name:
        try:
            pipe.load_lora_weights(
                lora_path, 
                weight_name=lora_weight_name,
                adapter_name="pixel_art_lora"
            )
            print(f"LoRA loaded: {lora_weight_name}")
        except Exception as e:
            print(f"Warning - Error loading LoRA: {e}")
            print("Continuing without LoRA...")
    elif lora_path or lora_weight_name:
        print("Warning: Both lora_path and lora_weight_name are required to load a LoRA")
    
    pipe.to(device)
    
    # OPTIMIZATIONS FOR BLACKWELL RTX 5080
    if device == "cuda":
        # Use SDPA (Scaled Dot-Product Attention) - native in PyTorch 2.0+
        # Equivalent to xformers but integrated into PyTorch
        from diffusers.models.attention_processor import AttnProcessor2_0
        pipe.unet.set_attn_processor(AttnProcessor2_0())
        print("SDPA enabled (PyTorch native Flash Attention)")
        
        # Model compilation - DISABLED due to Blackwell bug
        # (causes "Python int too large to convert to C long")
        # try:
        #     pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=True)
        #     print("UNet compiled with torch.compile")
        # except Exception as e:
        #     print(f"Warning - Could not compile: {e}")
    
    # Configure Compel for handling long prompts in SDXL
    # Suppress deprecation warning (API still works fine)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*passing multiple tokenizers.*")
        compel = Compel(
            tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
            text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
            returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
            requires_pooled=[False, True]
        )
    
    # Optimized prompt - add composition terms to avoid duplication
    enriched_prompt = f"{prompt}, upper body, single character, centered composition, one person only"
    
    # Enhanced negative prompt with weights for Compel
    negative_prompt = "(duplicate:1.5), (multiple views:1.5), (split screen:1.5), (diptych:1.3), (triptych:1.3), (collage:1.3), (multiple heads:1.5), (double head:1.5), (two heads:1.5), (duplicate face:1.5), (multiple faces:1.5), (two faces:1.5), (multiple bodies:1.4), (conjoined:1.4), (siamese:1.4), (split image:1.5), (sequence:1.3), (comic:1.3), (stacked images:1.5), blurry, monochrome, watermark, ugly, deformed, noise, noisy background, low contrast, drab, boring, signature, text, mutated, disfigured, bad anatomy, wrong proportions, extra limbs, missing limbs, floating limbs, disconnected limbs, malformed hands, extra fingers, fused fingers, long neck, low quality, worst quality, jpeg artifacts, cropped"
    
    print(f"\nGenerating: '{prompt}'...")
    
    # Generate embeddings with Compel (supports long prompts)
    conditioning, pooled = compel(enriched_prompt)
    negative_conditioning, negative_pooled = compel(negative_prompt)
    
    # Generate with optimized configuration
    # Generate random seed for variety (or pass a specific seed for reproducibility)
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    print(f"Using seed: {seed}")
    
    with torch.inference_mode():
        image = pipe(
            prompt_embeds=conditioning,
            pooled_prompt_embeds=pooled,
            negative_prompt_embeds=negative_conditioning,
            negative_pooled_prompt_embeds=negative_pooled,
            num_inference_steps=24,  # More steps = better quality
            guidance_scale=4.0,  # SDXL works well with slightly lower guidance
            height=height,  # SDXL native resolution
            width=width,   # SDXL native resolution
            generator=torch.Generator(device=device).manual_seed(seed)
        ).images[0]
    
    # OPTIONAL: Enhanced pixelation process
    # print("Applying pixel art effects...")
    # image = process_pixel_art(image, width=768, height=1232)
    
    # Save image directly
    image.save(output_filename)
    
    print(f"Image saved: {output_filename}")
    print(f"   Internal resolution: {width}x{height}")
    print(f"   Palette: 256 colors")
    
    return image


def benchmark_gpu():
    """Quick performance test."""
    print("\n🔥 RTX 5080 Benchmark...")
    
    if not torch.cuda.is_available():
        print("CUDA not available for benchmark")
        return
    
    device = "cuda"
    
    # Simple speed test
    import time
    x = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    
    # Warmup
    for _ in range(3):
        _ = x @ x
    
    torch.cuda.synchronize()
    start = time.time()
    
    for _ in range(10):
        _ = x @ x
    
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    tflops = (2 * 4096**3 * 10) / (elapsed * 1e12)
    
    print(f"Matrix Multiply: {tflops:.2f} TFLOPS")
    print(f"GPU Memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")


def generate_emotion_set(
    base_prompt, 
    base_name="character", 
    seed=None, 
    width=768, 
    height=1232,
    model_path=None,
    lora_path=None,
    lora_weight_name=None
):
    """
    Generate the same character with different emotions using the same seed.
    
    Args:
        base_prompt: Base character description (without emotional expressions)
        base_name: Base name for files (will append _emotion.png)
        seed: Seed to maintain character consistency (None = generate new)
        width: Image width
        height: Image height
        model_path: Path to the SDXL model (.safetensors file)
        lora_path: Directory where the LoRA is located
        lora_weight_name: Name of the LoRA file inside lora_path
    
    Returns:
        dict: Dictionary with paths to generated images and the seed used
    """
    
    # Define emotions and their associated tags
    emotions = {
        "neutral": "calm expression, neutral face, looking_at_viewer",
        "happy": "smile, open_mouth, happy, sparkle_eyes, cheerful, joyful expression",
        "sad": "sad, tears, crying, watery_eyes, melancholy, downcast expression",
        "angry": "angry, fang, sharp_teeth, intense_glare, furious, furrowed_brows, scowl",
        "shy": "blush, looking_away, embarrassed, flustered, bashful, nervous_smile",
        "surprised": "surprised, wide_eyes, open_mouth, shocked_expression, astonished",
    }
    
    # Generate seed if not provided
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    
    print("\n" + "="*60)
    print(f"GENERATING EMOTION SET - SEED: {seed}")
    print("="*60)
    print(f"Base character: {base_prompt}")
    print(f"Emotions: {', '.join(emotions.keys())}")
    print("="*60 + "\n")
    
    generated_images = {}
    
    # Generate each emotion
    for emotion, emotion_tags in emotions.items():
        print(f"\n[{emotion.upper()}] Generating...")
        
        # Combine base prompt with emotion tags
        full_prompt = f"{base_prompt}, {emotion_tags}"
        filename = f"{base_name}_{emotion}.png"
        
        # Generate image with the same seed
        try:
            image = generate_pixel_art(
                prompt=full_prompt,
                output_filename=filename,
                width=width,
                height=height,
                seed=seed,  # Same seed for consistency
                model_path=model_path,
                lora_path=lora_path,
                lora_weight_name=lora_weight_name
            )
            generated_images[emotion] = filename
            print(f"✓ {emotion.capitalize()} saved: {filename}")
        except Exception as e:
            print(f"✗ Error generating {emotion}: {e}")
            generated_images[emotion] = None
    
    print("\n" + "="*60)
    print("GENERATION COMPLETE")
    print("="*60)
    print(f"Seed used: {seed}")
    print(f"Images generated: {sum(1 for v in generated_images.values() if v is not None)}/{len(emotions)}")
    print(f"\nTo regenerate this same character, use seed={seed}")
    print("="*60 + "\n")
    
    return {
        "images": generated_images,
        "seed": seed
    }
    

if __name__ == "__main__":
    print("="*60)
    print("PIXEL ART GENERATOR - OPTIMIZED FOR RTX 5080 (Blackwell)")
    print("="*60)
    
    # Optional benchmark
    # benchmark_gpu()
    
    # MODE 1: Generate individual image
    # try:
    #     generate_pixel_art(
    #         "pixpix, 8-bit, pixel_art, 1girl, solo, short_hair, blue_eyes, blue_hair, grey_hair, multicolored_hair, virtual_youtuber, swept_bangs, black_background, portrait",
    #         output_filename="girl_pixel_art.png",
    #         width=768,
    #         height=1232
    #     )
    # except Exception as e:
    #     print(f"\nERROR: {e}")
    #     print("\nVerify that you installed PyTorch nightly:")
    #     print("pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128")
    
    # MODE 2: Generate EMOTION SET (same character, different expressions)
    try:
        # Define your base character (without emotional expressions)
        style_character = "long hair, brown hair, red eyes, mole next to the mouth"
        base_character = f"pixpix, 8-bit, pixel_art, 1girl, solo, {style_character}, cute clothes, virtual_youtuber, portrait, three-quarter view pose, looking at the camera, solid background, masterpiece, best quality"
        
        # Generate 6 emotions of the same character
        result = generate_emotion_set(
            base_prompt=base_character,
            base_name="character_emotion",
            model_path=r"./models/plantMilkModelSuite_walnut.safetensors",
            lora_path=r"./loras",
            lora_weight_name="Pixel-Art Style v6.3 (illustrious by Skormino).safetensors",
            # seed=12345,  # Uncomment to use a specific seed
            width=768,
            height=1232
        )
        
        # The result includes the seed used for future reference
        print(f"\n💾 Save this seed to regenerate: {result['seed']}")
        
    except Exception as e:
        print(f"\nERROR: {e}")
        print("\nVerify that you installed PyTorch nightly:")
        print("pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128")