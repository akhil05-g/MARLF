"""Debug: inspect what the Vertex AI response actually looks like."""
import sys, os
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding="utf-8")
from marlf.utils.config import _load_dotenv
_load_dotenv()

from google import genai
from google.genai import types

key = os.environ.get("GOOGLE_CLOUD_API_KEY") or os.environ.get("GOOGLE_API_KEY")
client = genai.Client(vertexai=True, api_key=key)

result = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents='Respond with ONLY this JSON: {"score": 0.5, "confidence": 0.7}',
    config=types.GenerateContentConfig(
        temperature=0.1,
        max_output_tokens=2048,
        response_mime_type="application/json",
    ),
)

print(f"Type: {type(result)}")
print(f"result.text: {repr(result.text)}")
print(f"Has candidates: {hasattr(result, 'candidates')}")
if hasattr(result, 'candidates') and result.candidates:
    for i, c in enumerate(result.candidates):
        print(f"  Candidate {i}: {c}")
        if hasattr(c, 'content') and c.content:
            print(f"    Content: {c.content}")
            if hasattr(c.content, 'parts') and c.content.parts:
                for j, p in enumerate(c.content.parts):
                    print(f"    Part {j}: text={repr(p.text) if hasattr(p,'text') else 'N/A'}")
print(f"\nFull result dir: {[a for a in dir(result) if not a.startswith('_')]}")
