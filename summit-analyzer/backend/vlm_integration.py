"""
VLM Integration Module
Supports multiple VLM backends for technical slide analysis:
- LLaVA (local/open-source)
- GPT-4V (OpenAI API)
- Claude (Anthropic API)
- Custom endpoints
"""

import base64
import json
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
import asyncio
import aiohttp
from pathlib import Path

class VLMBackend(ABC):
    """Abstract base class for VLM backends"""
    
    @abstractmethod
    async def analyze_image(self, image_path: str, prompt: str) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def encode_image(self, image_path: str) -> str:
        pass

class LLaVABackend(VLMBackend):
    """LLaVA model backend (local or via API)"""
    
    def __init__(self, api_url: str = "http://localhost:11434", model_name: str = "llava"):
        self.api_url = api_url
        self.model_name = model_name
    
    def encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    async def analyze_image(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """Send image to LLaVA for analysis"""
        encoded_image = self.encode_image(image_path)
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "images": [encoded_image],
            "stream": False,
            "options": {
                "temperature": 0.2,  # Low temperature for consistent technical extraction
                "top_p": 0.9
            }
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.api_url}/api/generate", json=payload) as response:
                result = await response.json()
                
                # Parse structured output
                raw_text = result.get("response", "")
                parsed = self._parse_vlm_response(raw_text)
                return parsed
    
    def _parse_vlm_response(self, text: str) -> Dict[str, Any]:
        """Parse VLM response into structured format"""
        # Enhanced parsing for technical content
        import re
        
        result = {
            "title": "",
            "description": "",
            "key_concepts": [],
            "technical_terms": [],
            "formulas": [],
            "code_snippets": [],
            "speaker_notes": ""
        }
        
        # Extract title (first line or after "Title:")
        title_match = re.search(r'(?:^|\n)(?:Title:\s*)?([A-Z][^\n]{5,60})', text)
        if title_match:
            result["title"] = title_match.group(1).strip()
        
        # Extract code blocks
        code_pattern = r'```(\w+)?\n(.*?)```'
        code_matches = re.findall(code_pattern, text, re.DOTALL)
        result["code_snippets"] = [code for _, code in code_matches]
        
        # Extract LaTeX formulas
        latex_inline = re.findall(r'\$(.*?)\$', text)
        latex_display = re.findall(r'\$\$(.*?)\$\$', text, re.DOTALL)
        result["formulas"] = latex_inline + latex_display
        
        # Extract bullet points for concepts
        bullet_pattern = r'[-•*]\s*(.+?)(?=\n|$)'
        bullets = re.findall(bullet_pattern, text)
        result["key_concepts"] = [b.strip() for b in bullets[:10]]  # Limit to top 10
        
        # Full description
        result["description"] = text[:2000]  # Truncate if too long
        
        return result

class GPT4VBackend(VLMBackend):
    """OpenAI GPT-4 Vision backend"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.api_url = "https://api.openai.com/v1/chat/completions"
    
    def encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    async def analyze_image(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """Send image to GPT-4V for analysis"""
        encoded_image = self.encode_image(image_path)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "gpt-4-turbo",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{encoded_image}"
                            }
                        }
                    ]
                }
            ],
            "max_tokens": 1500,
            "temperature": 0.2
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(self.api_url, headers=headers, json=payload) as response:
                result = await response.json()
                
                if "choices" in result and len(result["choices"]) > 0:
                    raw_text = result["choices"][0]["message"]["content"]
                    # Use same parsing logic
                    llava = LLaVABackend()
                    return llava._parse_vlm_response(raw_text)
                
                return {}

class VLMMultiplexer:
    """Manages multiple VLM backends and routes requests"""
    
    def __init__(self, backend_type: str = "llava", api_key: Optional[str] = None):
        self.backend = self._create_backend(backend_type, api_key)
    
    def _create_backend(self, backend_type: str, api_key: Optional[str]) -> VLMBackend:
        if backend_type == "llava":
            return LLaVABackend()
        elif backend_type == "gpt4v":
            if not api_key:
                raise ValueError("API key required for GPT-4V")
            return GPT4VBackend(api_key)
        else:
            raise ValueError(f"Unsupported backend: {backend_type}")
    
    async def analyze(self, image_path: str, prompt: str) -> Dict[str, Any]:
        return await self.backend.analyze_image(image_path, prompt)

# Technical Summit Prompt Template
SUMMIT_ANALYSIS_PROMPT = """
Analyze this technical summit presentation slide and extract the following information in JSON format:

**Slide Content:**
1. Title: The main title of the slide
2. Description: Comprehensive summary of what the slide presents
3. Key Concepts: 3-7 main technical concepts or ideas presented
4. Technical Terms: Specific terminology, acronyms, or jargon used
5. Formulas: Any mathematical equations (express in LaTeX)
6. Code: Any code snippets (preserve language and formatting)
7. Diagrams: Description of visual elements (architecture, charts, flowcharts)
8. Claims/Contributions: Research claims, innovations, or contributions mentioned
9. References: Citations or references to other work
10. Context: How this slide fits in a technical presentation narrative

**Special Instructions:**
- Focus on technical depth and precision
- Preserve exact terminology and notation
- Identify relationships to previous/future slides if evident
- Note any questions or discussion points raised
- Distinguish between established facts and proposed ideas

Respond with ONLY valid JSON matching this structure:
{
  "title": "...",
  "description": "...",
  "key_concepts": ["...", "..."],
  "technical_terms": ["...", "..."],
  "formulas": ["...", "..."],
  "code_snippets": ["...", "..."],
  "diagram_description": "...",
  "claims": ["...", "..."],
  "references": ["...", "..."],
  "context_notes": "..."
}
"""

if __name__ == "__main__":
    print("VLM Backend Module Loaded")
    print("Supported backends: LLaVA, GPT-4V")
    print("Usage: Initialize VLMMultiplexer with desired backend type")
