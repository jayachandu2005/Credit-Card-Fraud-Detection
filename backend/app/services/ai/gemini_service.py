
import logging

from flask import current_app
from google import genai


logger = logging.getLogger(__name__)


class GeminiServiceError(Exception):
    """Raised when the Gemini AI service cannot complete a request."""


class GeminiService:
    """Service responsible for communicating with Google Gemini."""

    def __init__(self):
        self.client = None

    def _get_client(self):
        """Initialize the Gemini client only when needed."""
        if self.client is not None:
            return self.client

        api_key = current_app.config.get("GEMINI_API_KEY", "").strip()

        if not api_key:
            raise GeminiServiceError(
                "Gemini API is not configured. Please add GEMINI_API_KEY."
            )

        try:
            self.client = genai.Client(api_key=api_key)
            return self.client
        except Exception as exc:
            logger.exception("Gemini client initialization failed.")
            raise GeminiServiceError(
                "Unable to initialize the Gemini AI service."
            ) from exc

    def generate_response(self, message, context=None):
        """Generate an AI response for a user message."""

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message must not be empty.")

        if len(message) > 4000:
            raise ValueError("Message cannot exceed 4000 characters.")

        model = current_app.config.get(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        prompt = (
            "You are FraudShield AI, an assistant for a credit card "
            "fraud detection and dataset analysis platform. "
            "Give clear, accurate and beginner-friendly explanations. "
            "Do not invent model metrics, prediction results, or dataset "
            "information. If information is unavailable, say so. "
            "Clearly label verified computed findings separately from "
            "AI-generated suggestions or recommendations.\n\n"
        )

        if context:
            prompt += f"Platform context:\n{context}\n\n"

        prompt += f"User question:\n{message.strip()}"

        try:
            client = self._get_client()

            response = client.models.generate_content(
                model=model,
                contents=prompt
            )

            answer = getattr(response, "text", None)

            if not answer or not answer.strip():
                raise GeminiServiceError(
                    "Gemini returned an empty response."
                )

            return answer.strip()

        except GeminiServiceError:
            raise
        except Exception as exc:
            logger.exception("Gemini response generation failed.")
            raise GeminiServiceError(
                "The AI assistant could not generate a response."
            ) from exc
