"""Strings that identify AI generators or photo editors in Software / CreatorTool /
claim_generator fields. Matching is case-insensitive substring. Keep entries
specific: a generic word like "designer" would flag too many honest files."""

GENERATOR_KEYWORDS = (
    "dall-e", "dall·e", "dalle", "openai", "gpt-image", "chatgpt", "sora",
    "midjourney", "stable diffusion", "stablediffusion", "sdxl", "comfyui",
    "automatic1111", "invokeai", "novelai", "dreamstudio", "firefly",
    "imagen", "gemini", "nano banana", "nano-banana", "google ai", "grok",
    "flux", "black forest labs", "ideogram", "leonardo.ai",
    "qwen", "tongyi", "wanx", "wan2", "kling", "seedream", "jimeng",
    "runway", "bing image creator", "craiyon", "playground ai",
)

EDITOR_KEYWORDS = (
    "photoshop", "lightroom", "gimp", "affinity", "pixelmator", "snapseed",
    "picsart", "facetune", "canva", "paint.net", "krita", "photopea",
    "luminar", "capture one", "darktable", "rawtherapee", "fotor", "meitu",
    "vsco", "polarr", "photoroom", "photodirector", "inpaint",
)

# IPTC DigitalSourceType vocabulary (http://cv.iptc.org/newscodes/digitalsourcetype/)
AI_SOURCE_TYPES = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
)
COMPOSITE_AI_SOURCE_TYPES = ("compositewithtrainedalgorithmicmedia",)
CAPTURE_SOURCE_TYPES = ("digitalcapture", "computationalcapture")

# Keys in PNG tEXt/iTXt chunks or JPEG comments that local generators write.
GENERATOR_PARAM_KEYS = ("parameters", "prompt", "workflow", "negative_prompt", "sd-metadata", "dream", "invokeai_metadata")


def match_any(text: str | None, keywords: tuple[str, ...]) -> str | None:
    if not text:
        return None
    low = text.lower()
    for kw in keywords:
        if kw in low:
            return kw
    return None
