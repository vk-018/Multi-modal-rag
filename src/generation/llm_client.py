from pathlib import Path

from google import genai
from google.genai import types

from src.core.config import config
from src.core.logger import logger


class LLMClient:
    """
    Generate responses using Gemini with
    optional image inputs.
    """

    def __init__(self):

        if not config.GEMINI_API_KEY:
            raise ValueError("Gemini API key is missing")

        self.client = genai.Client(
            api_key=config.GEMINI_API_KEY
        )

        self.model_name = config.GEMINI_MODEL

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        image_paths: list[str] | None = None
    ) -> str:

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        # Add the textual prompt.
        contents = [
            types.Part.from_text(text=prompt)
        ]

        # Supported image formats.
        mime_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp"
        }

        # Add optional images to the request.
        #
        # for image_path in image_paths or []:
        for index, image_path in enumerate(
            image_paths or [],
            start=1
        ):
            path = Path(image_path)

            mime_type = mime_types.get(
                path.suffix.lower()
            )

            if mime_type is None:
                raise ValueError(
                    f"Unsupported image format: {path.suffix}"
                )

            contents.append(
                types.Part.from_text(
                    text=f"Attached image number: {index}"
                )
            )
            contents.append(
                types.Part.from_bytes(
                    data=path.read_bytes(),
                    mime_type=mime_type
                )
            )

        logger.info(
            "llm_generation_started",
            model=self.model_name,
            image_count=len(image_paths or [])
        )

        # Generate the response.
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                max_output_tokens=2048
            )
        )

        answer = response.text

        if not answer or not answer.strip():
            raise RuntimeError(
                "LLM returned an empty response"
            )

        logger.info(
            "llm_generation_completed",
            model=self.model_name
        )

        return answer.strip()