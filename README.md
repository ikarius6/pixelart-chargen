# 🎨 Pixel Art Character Builder

Generate stunning pixel art characters with customizable appearance using **Plant Milk Model Suite** and an intuitive **Gradio UI**. Create consistent emotion sets for your characters with a single seed!

![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)
![CUDA](https://img.shields.io/badge/CUDA-12.8-green.svg)
![License](https://img.shields.io/badge/license-MIT-purple.svg)

---

## 📸 Preview

![Preview](demo.jpg)

## ✨ Features

- **🎭 Interactive Character Builder** - Customize hair, eyes, clothing, and accessories through a beautiful Gradio UI
- **😊 Emotion Set Generation** - Generate 6 emotion variants (neutral, happy, sad, angry, shy, surprised) with consistent character appearance
- **🎲 Seed Control** - Use seeds for reproducible results and character consistency
- **⚡ GPU Optimized** - Optimized for NVIDIA RTX GPUs including **RTX 50 series (Blackwell architecture)**
- **🎨 Authentic Pixel Art** - Post-processing with color palette reduction for authentic 8-bit aesthetics
- **🔧 LoRA Support** - Load custom LoRA models for specialized pixel art styles

---

## 📸 Example Output

The generator creates high-quality pixel art characters with various emotional expressions:

| Neutral | Happy | Sad |
|:-------:|:-----:|:---:|
| Calm, serene expression | Cheerful, sparkly eyes | Melancholy, teary-eyed |

| Angry | Shy | Surprised |
|:-----:|:---:|:---------:|
| Fierce, intense glare | Blushing, looking away | Wide-eyed, astonished |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (8GB+ VRAM recommended)
- SDXL-compatible model (`.safetensors` format)

### Installation

1. **Clone the repository**
   ```bash
   git clone git@github.com:ikarius6/pixelart-chargen.git
   cd pixelart-chargen
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   .\venv\Scripts\activate
   
   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **For CUDA support** (recommended)
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```

   **For RTX 50 series (Blackwell):**
   ```bash
   pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
   ```

5. **Add your models** ⚠️ **(Required)**
   
   You must place your model files in the correct folders:
   ```
   pixelart/
   ├── models/          ← Place your SDXL model (.safetensors) here
   │   └── plantMilkModelSuite_walnut.safetensors
   └── loras/           ← Place your LoRA files (.safetensors) here (optional)
       └── Pixel-Art Style v6.3 (illustrious by Skormino).safetensors
   ```

   **Recommended downloads:**
   - **Model**: [Plant Milk Model Suite (walnut)](https://civitai.com/models/1162518/plant-milk-model-suite)
   - **LoRA**: [Pixel-Art Style v6.3 (illustrious by Skormino)](https://civitai.com/models/1631459/pixel-art-style-illustrious-by-skormino)

---

## 💻 Usage

### Character Builder UI (Recommended)

Launch the interactive Gradio interface:

```bash
python character_builder.py
```

This opens a web UI where you can:
1. **Configure models** - Expand "⚙️ Model Configuration" to select your model and LoRA from dropdowns
2. **Customize appearance** - Choose hair, eyes, features, and clothing
3. **Preview the prompt** - See the generated prompt before generating
4. **Generate neutral preview** - Create a single character preview
5. **Generate all emotions** - Create 6 emotion variants with consistent appearance

> **💡 Tip:** Click the "🔄 Refresh" button in Model Configuration after adding new model files to update the dropdowns.

### Command Line / Script

For programmatic generation, use `main.py`:

```python
from main import generate_pixel_art, generate_emotion_set

# Generate a single character
generate_pixel_art(
    prompt="pixpix, 8-bit, pixel_art, 1girl, long blue hair, red eyes",
    output_filename="my_character.png",
    width=768,
    height=1232,
    model_path="./models/your_model.safetensors",
    lora_path="./loras",
    lora_weight_name="Your_LoRA.safetensors"
)

# Generate emotion set
result = generate_emotion_set(
    base_prompt="pixpix, 8-bit, pixel_art, 1girl, long blue hair, red eyes",
    base_name="character",
    seed=12345,  # Use same seed for consistency
    model_path="./models/your_model.safetensors",
    lora_path="./loras",
    lora_weight_name="Your_LoRA.safetensors"
)
print(f"Generated with seed: {result['seed']}")
```

---

## ⚙️ Configuration

### Model Configuration

Edit the `MODEL_CONFIG` in `character_builder.py` or configure through the UI:

```python
MODEL_CONFIG = {
    "model_path": "./models/your_model.safetensors",
    "lora_path": "./loras",
    "lora_weight_name": "Your_LoRA.safetensors",  # or None to disable
}
```

### Character Options

The UI provides extensive customization:

| Category | Options |
|----------|---------|
| **Hair Length** | short, medium, long, very long, pixie cut, bob, shoulder-length |
| **Hair Color** | black, brown, blonde, red, pink, blue, purple, silver, white, green, multicolored, gradient |
| **Hair Style** | straight, wavy, curly, braided, ponytail, twintails, messy, spiky, side swept, bangs, hime cut |
| **Eye Color** | brown, blue, green, red, purple, gold, amber, pink, heterochromia, black |
| **Features** | moles, freckles, scars, tattoos, glasses, earrings, choker, headband, hair accessories, piercings |
| **Clothing** | casual, school uniform, formal, hoodie, fantasy armor, maid outfit, kimono, gothic, cyberpunk |

---

## 🏗️ Project Structure

```
pixelart/
├── main.py                 # Core generation functions
├── character_builder.py    # Gradio UI application
├── requirements.txt        # Python dependencies
├── models/                 # Place SDXL models here
│   └── *.safetensors
├── loras/                  # Place LoRA files here
│   └── *.safetensors
└── *.png                   # Generated images
```

---

## 🔧 Technical Details

### Generation Pipeline

1. **Prompt Construction** - Character description + pixel art style tags
2. **SDXL Generation** - Using Stable Diffusion XL with Euler Ancestral scheduler
3. **Compel Processing** - Handles long prompts with proper tokenization
4. **Post-Processing** - Color quantization to 256-color palette for authentic pixel art look

### GPU Optimizations

- **SDPA (Scaled Dot-Product Attention)** - Native PyTorch Flash Attention
- **BFloat16** - Optimal dtype for modern GPUs
- **Blackwell Support** - Full compatibility with RTX 50 series

### Image Specifications

- **Resolution**: 768 × 1232 pixels
- **Color Palette**: 256 colors
- **Format**: PNG

---

## 🛠️ Troubleshooting

### CUDA Not Available

Ensure you have the correct PyTorch version for your GPU:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### RTX 50 Series Issues

Use the nightly build for Blackwell support:
```bash
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

### Out of Memory

- Reduce image resolution in generation parameters
- Close other GPU-intensive applications
- Use a model with lower VRAM requirements

---

## 📝 License

This project is open source. Feel free to modify and distribute.

---

## 🙏 Acknowledgments

- [Plant Milk Model Suite](https://civitai.com/models/1162518/plant-milk-model-suite) - Base image generation model
- [Pixel-Art Style v6.3 (illustrious by Skormino)](https://civitai.com/models/1631459/pixel-art-style-illustrious-by-skormino) - LoRA model
- [Diffusers](https://huggingface.co/docs/diffusers) - Diffusion model library
- [Gradio](https://gradio.app/) - Web UI framework
- [Compel](https://github.com/damian0815/compel) - Prompt weighting library

---

**Made with ❤️ for pixel art enthusiasts**
