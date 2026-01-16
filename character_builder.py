"""
Character Builder UI
Interactive Gradio app for building pixel art characters with customizable appearance.
"""

import sys
import os

# Force UTF-8 encoding
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import gradio as gr
import random
from PIL import Image
from typing import Optional
import torch

# Import from main.py
from main import generate_pixel_art, generate_emotion_set, check_gpu_compatibility

# ============================================================
# MODEL CONFIGURATION
# ============================================================
# Configure your model and LoRA paths here

MODEL_CONFIG = {
    # Path to your SDXL model (.safetensors file)
    "model_path": r"./models/plantMilkModelSuite_walnut.safetensors",
    
    # Path to the directory containing your LoRA files
    "lora_path": r"./loras",
    
    # Name of the LoRA file to use (set to None to disable LoRA)
    "lora_weight_name": "Pixel-Art Style v6.3 (illustrious by Skormino).safetensors",
}

# ============================================================
# APPEARANCE OPTIONS
# ============================================================

HAIR_LENGTH = ["short", "medium", "long", "very long", "pixie cut", "bob", "shoulder-length"]
HAIR_COLOR = ["black", "brown", "blonde", "red", "pink", "blue", "purple", "silver", "white", "green", "multicolored", "gradient"]
HAIR_STYLE = ["straight", "wavy", "curly", "braided", "ponytail", "twintails", "messy", "spiky", "side swept", "bangs", "hime cut"]

EYE_COLOR = ["brown", "blue", "green", "red", "purple", "gold", "amber", "pink", "heterochromia", "black"]

FEATURES = [
    "mole", "mole under eye", "mole next to mouth", 
    "freckles", "scar", "scar on face",
    "tattoo", "face tattoo",
    "glasses", "round glasses", "sunglasses",
    "earrings", "choker", "necklace",
    "headband", "hair ribbon", "hair ornament", "hair flower",
    "piercing", "lip piercing", "eyebrow piercing"
]

CLOTHING_STYLES = [
    "casual clothes", "school uniform", "formal dress", 
    "hoodie", "sweater", "t-shirt", "blouse",
    "fantasy armor", "maid outfit", "kimono", "gothic dress",
    "cyberpunk outfit", "sportswear", "elegant gown"
]

# Global state to store last generation info
last_generation = {
    "seed": None,
    "description": None
}

# ============================================================
# PROMPT BUILDING
# ============================================================

def build_character_description(
    hair_length: str,
    hair_color: str, 
    hair_style: str,
    eye_color: str,
    features: list,
    clothing: str,
    extra_details: str
) -> str:
    """Build the character description from UI selections."""
    
    parts = []
    
    # Hair
    hair_desc = f"{hair_length} {hair_color} {hair_style} hair"
    parts.append(hair_desc)
    
    # Eyes
    parts.append(f"{eye_color} eyes")
    
    # Features
    if features:
        parts.extend(features)
    
    # Clothing
    if clothing:
        parts.append(clothing)
    
    # Extra details
    if extra_details and extra_details.strip():
        parts.append(extra_details.strip())
    
    description = ", ".join(parts)
    return description

def preview_prompt(
    hair_length: str,
    hair_color: str, 
    hair_style: str,
    eye_color: str,
    features: list,
    clothing: str,
    extra_details: str
) -> str:
    """Generate preview of the full prompt that will be used."""
    
    style_character = build_character_description(
        hair_length, hair_color, hair_style, 
        eye_color, features, clothing, extra_details
    )
    
    full_prompt = f"pixpix, 8-bit, pixel_art, 1girl, solo, {style_character}, virtual_youtuber, portrait, upper body, single character, centered composition, three-quarter view pose, looking at the camera, solid background, masterpiece, best quality"
    
    return full_prompt

# ============================================================
# GENERATION FUNCTIONS
# ============================================================

def generate_neutral(
    hair_length: str,
    hair_color: str, 
    hair_style: str,
    eye_color: str,
    features: list,
    clothing: str,
    extra_details: str,
    seed_input: str,
    model_file: str,
    lora_file: str
) -> tuple:
    """Generate the neutral expression character."""
    
    global last_generation
    
    style_character = build_character_description(
        hair_length, hair_color, hair_style, 
        eye_color, features, clothing, extra_details
    )
    
    base_prompt = f"pixpix, 8-bit, pixel_art, 1girl, solo, {style_character}, virtual_youtuber, portrait, upper body, single character, centered composition, three-quarter view pose, looking at the camera, solid background, masterpiece, best quality"
    neutral_prompt = f"{base_prompt}, calm expression, neutral face, looking_at_viewer"
    
    # Handle seed
    if seed_input and seed_input.strip():
        try:
            seed = int(seed_input.strip())
        except ValueError:
            seed = random.randint(0, 2**32 - 1)
    else:
        seed = random.randint(0, 2**32 - 1)
    
    # Generate the image
    output_path = "character_neutral_preview.png"
    
    # Handle LoRA selection from dropdown
    # Dropdown returns "(None)" or the filename
    lora_path = None
    lora_weight_name = None
    if lora_file and lora_file != "(None)":
        lora_path = "./loras"
        lora_weight_name = lora_file
    
    # Build model path from dropdown selection
    model_path = f"./models/{model_file}" if model_file else None
    
    try:
        image = generate_pixel_art(
            prompt=neutral_prompt,
            output_filename=output_path,
            width=768,
            height=1232,
            seed=seed,
            model_path=model_path,
            lora_path=lora_path,
            lora_weight_name=lora_weight_name
        )
        
        # Store for emotion generation
        last_generation["seed"] = seed
        last_generation["description"] = style_character
        
        return image, str(seed), f"✓ Generated with seed: {seed}\n\nPrompt:\n{neutral_prompt}"
        
    except Exception as e:
        return None, seed_input, f"✗ Error: {str(e)}"


def generate_all_emotions(
    hair_length: str,
    hair_color: str, 
    hair_style: str,
    eye_color: str,
    features: list,
    clothing: str,
    extra_details: str,
    seed_input: str,
    model_file: str,
    lora_file: str
) -> tuple:
    """Generate all 6 emotion variants using the same seed."""
    
    global last_generation
    
    # Use stored seed or input seed
    if seed_input and seed_input.strip():
        try:
            seed = int(seed_input.strip())
        except ValueError:
            if last_generation["seed"]:
                seed = last_generation["seed"]
            else:
                seed = random.randint(0, 2**32 - 1)
    elif last_generation["seed"]:
        seed = last_generation["seed"]
    else:
        seed = random.randint(0, 2**32 - 1)
    
    style_character = build_character_description(
        hair_length, hair_color, hair_style, 
        eye_color, features, clothing, extra_details
    )
    
    base_prompt = f"pixpix, 8-bit, pixel_art, 1girl, solo, {style_character}, virtual_youtuber, portrait, upper body, single character, centered composition, three-quarter view pose, looking at the camera, solid background, masterpiece, best quality"
    
    # Handle LoRA selection from dropdown
    # Dropdown returns "(None)" or the filename
    lora_path = None
    lora_weight_name = None
    if lora_file and lora_file != "(None)":
        lora_path = "./loras"
        lora_weight_name = lora_file
    
    # Build model path from dropdown selection
    model_path = f"./models/{model_file}" if model_file else None
    
    try:
        result = generate_emotion_set(
            base_prompt=base_prompt,
            base_name="character_emotion",
            seed=seed,
            width=768,
            height=1232,
            model_path=model_path,
            lora_path=lora_path,
            lora_weight_name=lora_weight_name
        )
        
        # Collect generated images
        images = []
        emotions_order = ["neutral", "happy", "sad", "angry", "shy", "surprised"]
        
        for emotion in emotions_order:
            img_path = result["images"].get(emotion)
            if img_path and os.path.exists(img_path):
                images.append(Image.open(img_path))
        
        last_generation["seed"] = seed
        last_generation["description"] = style_character
        
        status = f"✓ Generated {len(images)} emotions with seed: {seed}"
        return images, str(seed), status
        
    except Exception as e:
        return [], seed_input, f"✗ Error: {str(e)}"

# ============================================================
# HELPER FUNCTIONS FOR FILE SCANNING
# ============================================================

def get_model_files():
    """Scan the models directory for .safetensors files."""
    models_dir = "./models"
    if not os.path.exists(models_dir):
        return []
    files = [f for f in os.listdir(models_dir) if f.endswith('.safetensors')]
    return files

def get_lora_files():
    """Scan the loras directory for .safetensors files."""
    loras_dir = "./loras"
    if not os.path.exists(loras_dir):
        return []
    files = [f for f in os.listdir(loras_dir) if f.endswith('.safetensors')]
    return files

def refresh_file_lists():
    """Refresh both model and LoRA file lists."""
    return gr.update(choices=get_model_files()), gr.update(choices=["(None)"] + get_lora_files())

# ============================================================
# GRADIO UI
# ============================================================

def create_ui():
    """Create the Gradio interface."""
    
    # Get initial file lists
    model_files = get_model_files()
    lora_files = get_lora_files()
    
    # Determine default selections
    default_model = None
    if MODEL_CONFIG["model_path"]:
        model_basename = os.path.basename(MODEL_CONFIG["model_path"])
        if model_basename in model_files:
            default_model = model_basename
    
    default_lora = "(None)"
    if MODEL_CONFIG["lora_weight_name"] and MODEL_CONFIG["lora_weight_name"] in lora_files:
        default_lora = MODEL_CONFIG["lora_weight_name"]
    
    with gr.Blocks(
        title="Pixel Art Character Builder",
        theme=gr.themes.Soft(
            primary_hue="purple",
            secondary_hue="pink"
        )
    ) as app:
        
        gr.Markdown("""
        # 🎨 Pixel Art Character Builder
        
        Create your custom pixel art character by selecting appearance options below.
        Generate a **neutral** version first, then use the same seed to create all **emotion variants**!
        """)
        
        # ========== MODEL CONFIGURATION (Collapsible) ==========
        with gr.Accordion("⚙️ Model Configuration", open=False):
            gr.Markdown("Select your SDXL model and LoRA files from the dropdowns below.")
            gr.Markdown("*Place your `.safetensors` files in the `models/` and `loras/` folders, then click Refresh.*")
            
            with gr.Row():
                model_dropdown = gr.Dropdown(
                    label="📁 Model File",
                    choices=model_files,
                    value=default_model,
                    info="Select a model from the models/ folder"
                )
                lora_dropdown = gr.Dropdown(
                    label="🎨 LoRA File (optional)",
                    choices=["(None)"] + lora_files,
                    value=default_lora,
                    info="Select a LoRA or choose (None) to disable"
                )
                refresh_btn = gr.Button("🔄 Refresh", scale=0)
        
        with gr.Row():
            # ========== LEFT PANEL: Controls ==========
            with gr.Column(scale=1):
                gr.Markdown("### 💇 Hair")
                hair_length = gr.Dropdown(
                    choices=HAIR_LENGTH,
                    value="long",
                    label="Length"
                )
                hair_color = gr.Dropdown(
                    choices=HAIR_COLOR,
                    value="brown",
                    label="Color"
                )
                hair_style = gr.Dropdown(
                    choices=HAIR_STYLE,
                    value="straight",
                    label="Style"
                )
                
                gr.Markdown("### 👁️ Eyes")
                eye_color = gr.Dropdown(
                    choices=EYE_COLOR,
                    value="brown",
                    label="Color"
                )
                
                gr.Markdown("### ✨ Features & Accessories")
                features = gr.CheckboxGroup(
                    choices=FEATURES,
                    label="Select features",
                    value=[]
                )
                
                gr.Markdown("### 👗 Clothing")
                clothing = gr.Dropdown(
                    choices=CLOTHING_STYLES,
                    value="casual clothes",
                    label="Style"
                )
                
                gr.Markdown("### 📝 Extra Details")
                extra_details = gr.Textbox(
                    label="Custom details (optional)",
                    placeholder="Add any extra details here...",
                    lines=2
                )
            
            # ========== RIGHT PANEL: Preview & Generation ==========
            with gr.Column(scale=2):
                gr.Markdown("### 🔍 Prompt Preview")
                prompt_preview = gr.Textbox(
                    label="Generated Prompt",
                    lines=3,
                    interactive=False
                )
                
                preview_btn = gr.Button("🔄 Update Preview", variant="secondary")
                
                gr.Markdown("### 🎲 Generation")
                with gr.Row():
                    seed_input = gr.Textbox(
                        label="Seed (leave empty for random)",
                        placeholder="e.g., 12345",
                        scale=2
                    )
                    
                with gr.Row():
                    gen_neutral_btn = gr.Button("🎭 Generate Neutral", variant="primary", scale=1)
                    gen_emotions_btn = gr.Button("😊😢😠 Generate All Emotions", variant="primary", scale=1)
                
                status_text = gr.Textbox(
                    label="Status",
                    lines=3,
                    interactive=False
                )
                
                gr.Markdown("### 🖼️ Generated Images")
                
                with gr.Tab("Single Image"):
                    neutral_image = gr.Image(
                        label="Neutral Character",
                        type="pil"
                    )
                
                with gr.Tab("Emotion Gallery"):
                    emotion_gallery = gr.Gallery(
                        label="All Emotions",
                        columns=3,
                        rows=2,
                        height="auto"
                    )
        
        # ========== EVENT HANDLERS ==========
        
        # All input components for prompt preview
        input_components = [
            hair_length, hair_color, hair_style,
            eye_color, features, clothing, extra_details
        ]
        
        # Model config components
        model_config_components = [
            model_dropdown, lora_dropdown
        ]
        
        # Refresh button handler
        refresh_btn.click(
            fn=refresh_file_lists,
            inputs=[],
            outputs=[model_dropdown, lora_dropdown]
        )
        
        # Preview button
        preview_btn.click(
            fn=preview_prompt,
            inputs=input_components,
            outputs=prompt_preview
        )
        
        # Auto-update preview on any change
        for component in input_components:
            component.change(
                fn=preview_prompt,
                inputs=input_components,
                outputs=prompt_preview
            )
        
        # Generate Neutral
        gen_neutral_btn.click(
            fn=generate_neutral,
            inputs=input_components + [seed_input] + model_config_components,
            outputs=[neutral_image, seed_input, status_text]
        )
        
        # Generate All Emotions
        gen_emotions_btn.click(
            fn=generate_all_emotions,
            inputs=input_components + [seed_input] + model_config_components,
            outputs=[emotion_gallery, seed_input, status_text]
        )
    
    return app


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PIXEL ART CHARACTER BUILDER")
    print("=" * 60)
    
    # Verify GPU compatibility
    check_gpu_compatibility()
    
    print("\nStarting Gradio UI...")
    print("=" * 60)
    
    app = create_ui()
    app.launch(
        share=False,
        inbrowser=True
    )
