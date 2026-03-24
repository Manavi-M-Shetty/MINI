import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from google import genai
from app.config import settings

client = genai.Client(api_key=settings.google_api_key)

for m in client.models.list():
    # Some objects have different fields depending on version.
    name = getattr(m, "name", None) or str(m)
    print(name)